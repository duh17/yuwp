import Foundation

/// Model families Yuwp can load. A family fixes the architecture, the prompt
/// format and the capabilities below; it is resolved from the checkpoint's own
/// metadata, never from its path.
public enum ASRModelFamily: String, Sendable, CaseIterable {
    case qwen3ASR = "qwen3-asr"
    /// NetEase Youdao's append-only streaming fine-tune of Qwen3-ASR-1.7B.
    case confucius4R2T2 = "confucius4-r2t2"
    /// NVIDIA's offline speech LM: speech and Sortformer experts with a Nemotron-H decoder.
    case nemotronTranscribe = "nemotron-transcribe"
    /// Cohere Transcribe 2 (2B and Nano): offline FastConformer encoder + Transformer decoder, 14 languages.
    case cohereTranscribe2 = "cohere-transcribe-2"
}

/// Opt-in live roles that are not production defaults yet. Set
/// `YUWP_EXPERIMENTAL_LIVE_COHERE=1` to let Cohere Transcribe 2 fill the live
/// role with its window re-decode loop; without it the server refuses it as
/// `--model`. A loader policy only (`loadLiveTranscriber`): the family's
/// capabilities never change with it.
public enum ASRExperimentalLiveModels {
    public static let cohereEnvironmentKey = "YUWP_EXPERIMENTAL_LIVE_COHERE"

    public static var cohereTranscribe2: Bool {
        ProcessInfo.processInfo.environment[cohereEnvironmentKey] == "1"
    }
}

/// How a model can serve live dictation.
public enum ASRStreamingMode: String, Sendable {
    /// Re-decode with token rollback and batch correction (Qwen3-ASR).
    case rollback
    /// Append-only longest stable prefix (R2T2).
    case stablePrefix = "stable_prefix"
    /// Offline: the family declares no live role (an experimental loader opt-in
    /// can still give Cohere Transcribe 2 one, see `ASRExperimentalLiveModels`).
    case none
}

public struct ASRModelCapabilities: Sendable, Equatable {
    public let streaming: ASRStreamingMode
    /// File transcription, subtitles and the stop-time final pass.
    public let batch: Bool
    /// Vocabulary / contextual-string hints in the prompt.
    public let contextHints: Bool
    public let speakerLabels: Bool
    public let translation: Bool
    /// Word timestamps from the model's own head; subtitles default to them
    /// and otherwise use the forced aligner.
    public let nativeTimestamps: Bool
    /// The model splits long audio itself (at quiet points), so batch
    /// transcription and subtitles hand it the whole audio instead of VAD or
    /// 30 s pre-chunks.
    public let segmentsLongAudio: Bool
    /// Rough resident size: the checkpoint's weight bytes.
    public let approximateMemoryBytes: Int64
}

public extension ASRModelFamily {
    /// What the family can do: fixed data, never a runtime switch.
    /// `timestampHead`: the checkpoint ships the optional timestamp head the
    /// family needs for native timestamps.
    func capabilities(weightBytes: Int64, timestampHead: Bool) -> ASRModelCapabilities {
        switch self {
        case .qwen3ASR:
            return ASRModelCapabilities(
                streaming: .rollback, batch: true, contextHints: true, speakerLabels: false,
                translation: false, nativeTimestamps: false, segmentsLongAudio: false,
                approximateMemoryBytes: weightBytes
            )
        case .confucius4R2T2:
            return ASRModelCapabilities(
                streaming: .stablePrefix, batch: true, contextHints: true, speakerLabels: false,
                translation: false, nativeTimestamps: false, segmentsLongAudio: false,
                approximateMemoryBytes: weightBytes
            )
        case .nemotronTranscribe:
            // The CTC timestamp head is a sidecar: quantized exports drop it.
            return ASRModelCapabilities(
                streaming: .none, batch: true, contextHints: true, speakerLabels: true,
                translation: true, nativeTimestamps: timestampHead, segmentsLongAudio: false,
                approximateMemoryBytes: weightBytes
            )
        case .cohereTranscribe2:
            // An encoder-decoder over the whole utterance: batch only, its own 14
            // languages, no prompt context or speakers, and word timing from its
            // own two heads. Its experimental live role is a loader opt-in, not a
            // capability. It splits audio longer than 35 s at quiet points itself,
            // as the official feature extractor does.
            return ASRModelCapabilities(
                streaming: .none, batch: true, contextHints: false, speakerLabels: false,
                translation: false, nativeTimestamps: timestampHead, segmentsLongAudio: true,
                approximateMemoryBytes: weightBytes
            )
        }
    }
}

/// One loaded (or loadable) ASR checkpoint: its family and what it can do.
public struct ASRModelDescriptor: Sendable, Equatable {
    public let family: ASRModelFamily
    public let directory: URL
    public let weightBytes: Int64
    /// Nemotron's CTC timestamp head sits in `ctc_timestamp/` next to the weights;
    /// Cohere's config declares its `alignment_head_config` and its CTC labels
    /// ship as `alignment_tokenizer/`.
    public let hasTimestampHead: Bool
    /// The languages the checkpoint transcribes, as lowercase ISO codes in its own order.
    public let languages: [String]

    public static let timestampHeadDirectory = "ctc_timestamp"
    public static let cohereAlignmentTokenizerDirectory = "alignment_tokenizer"

    public init(
        family: ASRModelFamily, directory: URL, weightBytes: Int64, hasTimestampHead: Bool = false,
        languages: [String] = []
    ) {
        self.family = family
        self.directory = directory
        self.weightBytes = weightBytes
        self.hasTimestampHead = hasTimestampHead
        self.languages = languages
    }

    /// Directory name; for a Hugging Face cache snapshot, the repo folder
    /// (`org--name`, as Yuwp names managed models) instead of the revision hash.
    public var name: String {
        let components = directory.pathComponents
        if components.count >= 3, components[components.count - 2] == "snapshots",
           components[components.count - 3].hasPrefix("models--") {
            return String(components[components.count - 3].dropFirst("models--".count))
        }
        return directory.lastPathComponent
    }
    public var capabilities: ASRModelCapabilities {
        family.capabilities(weightBytes: weightBytes, timestampHead: hasTimestampHead)
    }

    /// Resolve the family from `config.json`. Qwen3-ASR and its R2T2 fine-tune
    /// ship byte-identical configs, so the R2T2 variant is read from the model
    /// card's declared lineage (`base_model` in README.md front matter).
    public static func resolve(at directory: URL) throws -> ASRModelDescriptor {
        let configURL = directory.appendingPathComponent("config.json")
        guard let data = FileManager.default.contents(atPath: configURL.path) else {
            throw ASRModelDescriptorError.missingConfig(directory)
        }
        guard let config = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else {
            throw ASRModelDescriptorError.unreadableConfig(directory)
        }
        let modelType = config["model_type"] as? String ?? ""
        let family: ASRModelFamily
        switch modelType {
        case "qwen3_asr":
            if let thinker = config["thinker_config"] as? [String: Any], thinker["classify_num"] != nil {
                throw ASRModelDescriptorError.forcedAligner(directory)
            }
            family = declaresR2T2Lineage(directory) ? .confucius4R2T2 : .qwen3ASR
        case "nemotron_transcribe":
            family = .nemotronTranscribe
        case "cohere_asr_v2":
            family = .cohereTranscribe2
        default:
            throw ASRModelDescriptorError.unsupportedModelType(modelType, directory)
        }
        let hasTimestampHead: Bool
        switch family {
        case .nemotronTranscribe:
            let head = directory.appendingPathComponent(timestampHeadDirectory)
            hasTimestampHead = ["ctc_timestamp.safetensors", "tokenizer.json"].allSatisfy {
                FileManager.default.fileExists(atPath: head.appendingPathComponent($0).path)
            }
        case .cohereTranscribe2:
            hasTimestampHead = config["alignment_head_config"] is [String: Any]
                && FileManager.default.fileExists(atPath: directory
                    .appendingPathComponent(cohereAlignmentTokenizerDirectory)
                    .appendingPathComponent("tokenizer.json").path)
        case .qwen3ASR, .confucius4R2T2:
            hasTimestampHead = false
        }
        return ASRModelDescriptor(
            family: family, directory: directory, weightBytes: weightBytes(in: directory),
            hasTimestampHead: hasTimestampHead,
            languages: languages(in: directory, config: config, family: family)
        )
    }

    /// Qwen3-ASR and R2T2 list language names in `support_languages`; Cohere lists
    /// codes in its processor's language slot. The Nemotron MLX export lists none,
    /// so its family carries the language list of NVIDIA's model card.
    static func languages(in directory: URL, config: [String: Any], family: ASRModelFamily) -> [String] {
        let declared: [String]
        if let names = config["support_languages"] as? [String] {
            declared = names
        } else if let data = FileManager.default.contents(
            atPath: directory.appendingPathComponent("processor_config.json").path
        ),
            let processor = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
            let slots = processor["prompt_slots"] as? [String: Any],
            let slot = slots["language"] as? [String: Any],
            let codes = slot["values"] as? [String] {
            declared = codes
        } else if family == .nemotronTranscribe {
            declared = nemotronLanguages
        } else {
            declared = []
        }
        var seen = Set<String>()
        return declared.compactMap { name in
            let lowered = name.trimmingCharacters(in: .whitespaces).lowercased()
            let code = languageNameCodes[lowered] ?? normalizeLanguageCode(lowered)
            guard let code, seen.insert(code).inserted else { return nil }
            return code
        }
    }

    /// Names Qwen3-ASR declares that `normalizeLanguageCode` does not map.
    static let languageNameCodes = [
        "czech": "cs", "danish": "da", "filipino": "fil", "finnish": "fi", "hungarian": "hu",
        "macedonian": "mk", "persian": "fa", "romanian": "ro", "swedish": "sv",
    ]

    /// `language:` of huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B.
    static let nemotronLanguages = [
        "cs", "nl", "en", "fr", "de", "hi", "it", "ko", "pl", "pt", "ru", "sk", "es", "bg", "hr", "da",
        "et", "fi", "hu", "ja", "lv", "lt", "ro", "sl", "sv", "th", "tr", "uk", "ar", "bn", "zh", "el",
        "he", "id", "mt", "mr", "tl", "ta", "te", "vi",
    ]

    static let r2t2BaseModel = "netease-youdao/confucius4-r2t2"

    static func declaresR2T2Lineage(_ directory: URL) -> Bool {
        guard let card = try? String(contentsOf: directory.appendingPathComponent("README.md"), encoding: .utf8) else {
            return false
        }
        return modelCardBaseModels(card).contains { $0.lowercased() == r2t2BaseModel }
    }

    /// `base_model` entries from a Hugging Face model card's YAML front matter,
    /// as a scalar (`base_model: org/name`) or a block list.
    static func modelCardBaseModels(_ card: String) -> [String] {
        let lines = card.split(separator: "\n", omittingEmptySubsequences: false).map {
            $0.trimmingCharacters(in: .whitespaces)
        }
        guard lines.first == "---", let end = lines.dropFirst().firstIndex(of: "---") else { return [] }
        let unquote: (Substring) -> String = {
            $0.trimmingCharacters(in: .whitespaces).trimmingCharacters(in: CharacterSet(charactersIn: "\"'"))
        }
        var result: [String] = []
        var inList = false
        for line in lines[1 ..< end] {
            if inList, line.hasPrefix("- ") {
                result.append(unquote(line.dropFirst(2)))
                continue
            }
            inList = false
            guard line.hasPrefix("base_model:") else { continue }
            let value = unquote(line.dropFirst("base_model:".count))
            if value.isEmpty { inList = true } else { result.append(value) }
        }
        return result
    }

    static func weightBytes(in directory: URL) -> Int64 {
        let files = (try? FileManager.default.contentsOfDirectory(
            at: directory, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles]
        )) ?? []
        return files.filter { $0.pathExtension == "safetensors" }.reduce(0) { total, file in
            // Hugging Face snapshots are symlinks into blobs/.
            let size = (try? FileManager.default.attributesOfItem(atPath: file.resolvingSymlinksInPath().path)[.size])
                as? NSNumber
            return total + (size?.int64Value ?? 0)
        }
    }
}

public enum ASRModelDescriptorError: LocalizedError, Equatable {
    case missingConfig(URL)
    case unreadableConfig(URL)
    case unsupportedModelType(String, URL)
    case forcedAligner(URL)

    public var errorDescription: String? {
        switch self {
        case .missingConfig(let url):
            return "No config.json in \(url.path)"
        case .unreadableConfig(let url):
            return "config.json in \(url.path) is not a JSON object"
        case .unsupportedModelType(let type, let url):
            return "Unsupported ASR model_type '\(type.isEmpty ? "(none)" : type)' in \(url.path)"
        case .forcedAligner(let url):
            return "\(url.path) is a forced aligner, not a transcription model; pass it as --aligner-model"
        }
    }
}

// MARK: - Batch role

/// What a batch request asks the model to produce.
public enum BatchASRTask: Sendable, Equatable {
    case transcribe
    /// Speech translation into the named target language.
    case translate(to: String)
    /// Transcript with the model's own speaker tags.
    case speakerLabels
}

public struct BatchASRRequest: Sendable {
    public var language: String?
    public var temperature: Float
    public var vocabularyHints: [String]
    /// Verbatim system context (realtime `prompt`).
    public var systemContext: String?
    /// Acceleration hint only; families without draft verification ignore it.
    public var draftText: String?
    public var task: BatchASRTask

    public init(
        language: String? = nil,
        temperature: Float = 0,
        vocabularyHints: [String] = [],
        systemContext: String? = nil,
        draftText: String? = nil,
        task: BatchASRTask = .transcribe
    ) {
        self.language = language
        self.temperature = temperature
        self.vocabularyHints = vocabularyHints
        self.systemContext = systemContext
        self.draftText = draftText
        self.task = task
    }
}

/// The batch slot: file transcription, subtitles and the stop-time final pass.
/// Implementations are not thread-safe; callers serialize through their inference lock.
public protocol BatchASRTranscriber: AnyObject, Sendable {
    var descriptor: ASRModelDescriptor { get }
    func transcribe(audio: [Float], request: BatchASRRequest) throws -> TranscriptionResult
    /// Words timed by the model's own timestamp head (`nativeTimestamps`), in
    /// seconds from the start of `audio`. A nil `transcript` transcribes the
    /// audio first and reuses its encoder pass; otherwise `transcript` is aligned.
    func timedTranscription(audio: [Float], request: BatchASRRequest, transcript: String?) throws -> TimedTranscription
    func warmup() throws
}

public struct TimedTranscription: Sendable {
    public let result: TranscriptionResult
    public let items: [ForcedAlignItem]

    public init(result: TranscriptionResult, items: [ForcedAlignItem]) {
        self.result = result
        self.items = items
    }
}

public extension BatchASRTranscriber {
    var modelDirectory: URL { descriptor.directory }

    func timedTranscription(audio: [Float], request: BatchASRRequest, transcript: String?) throws -> TimedTranscription {
        throw BatchASRError.noNativeTimestamps(family: descriptor.family)
    }
}

public enum BatchASRError: LocalizedError, Equatable {
    case unsupportedTask(family: ASRModelFamily)
    case wrongFamily(expected: String, got: ASRModelFamily)
    case noNativeTimestamps(family: ASRModelFamily)

    public var errorDescription: String? {
        switch self {
        case .noNativeTimestamps(let family):
            return "The \(family.rawValue) batch model has no timestamp head of its own"
        case .unsupportedTask(let family):
            return "The \(family.rawValue) family only transcribes"
        case .wrongFamily(let expected, let got):
            return "Expected a \(expected) checkpoint, got \(got.rawValue)"
        }
    }
}
