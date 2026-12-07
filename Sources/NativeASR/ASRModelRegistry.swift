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
    /// Cohere's 2B offline FastConformer encoder + Transformer decoder, 14 languages.
    case cohereTranscribe2 = "cohere-transcribe-2"
}

/// Opt-in live roles that are not production defaults yet. Set
/// `YUWP_EXPERIMENTAL_LIVE_COHERE=1` to let Cohere Transcribe 2 fill the live
/// role with `ASRStreamingMode.windowRedecode`; without it the family stays
/// batch-only and the server still refuses it as `--model`.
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
    /// Re-decode a bounded audio window each step and commit the words two
    /// consecutive decodes agree on (Cohere Transcribe 2, behind an opt-in).
    case windowRedecode = "window_redecode"
    /// Offline only: the model cannot serve the live role.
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
    /// Rough resident size: the checkpoint's weight bytes.
    public let approximateMemoryBytes: Int64
}

public extension ASRModelFamily {
    /// `timestampHead`: the checkpoint ships the optional timestamp head the
    /// family needs for native timestamps. `liveCohereOptIn`: the experimental
    /// Cohere live switch, read from the environment in production and pinned by
    /// callers (tests) that must not depend on it.
    func capabilities(
        weightBytes: Int64,
        timestampHead: Bool,
        liveCohereOptIn: Bool = ASRExperimentalLiveModels.cohereTranscribe2
    ) -> ASRModelCapabilities {
        switch self {
        case .qwen3ASR:
            return ASRModelCapabilities(
                streaming: .rollback, batch: true, contextHints: true, speakerLabels: false,
                translation: false, nativeTimestamps: false, approximateMemoryBytes: weightBytes
            )
        case .confucius4R2T2:
            return ASRModelCapabilities(
                streaming: .stablePrefix, batch: true, contextHints: true, speakerLabels: false,
                translation: false, nativeTimestamps: false, approximateMemoryBytes: weightBytes
            )
        case .nemotronTranscribe:
            // The CTC timestamp head is a sidecar: quantized exports drop it.
            return ASRModelCapabilities(
                streaming: .none, batch: true, contextHints: true, speakerLabels: true,
                translation: true, nativeTimestamps: timestampHead, approximateMemoryBytes: weightBytes
            )
        case .cohereTranscribe2:
            // An encoder-decoder over the whole utterance: batch by default, its
            // own 14 languages, and no prompt context, speakers or word timing.
            // The experimental live path re-encodes a bounded window per step, so
            // it is offered only when the opt-in asks for it.
            return ASRModelCapabilities(
                streaming: liveCohereOptIn ? .windowRedecode : .none,
                batch: true, contextHints: false, speakerLabels: false,
                translation: false, nativeTimestamps: false, approximateMemoryBytes: weightBytes
            )
        }
    }
}

/// One loaded (or loadable) ASR checkpoint: its family and what it can do.
public struct ASRModelDescriptor: Sendable, Equatable {
    public let family: ASRModelFamily
    public let directory: URL
    public let weightBytes: Int64
    /// Nemotron's CTC timestamp head sits in `ctc_timestamp/` next to the weights.
    public let hasTimestampHead: Bool

    public static let timestampHeadDirectory = "ctc_timestamp"

    public init(family: ASRModelFamily, directory: URL, weightBytes: Int64, hasTimestampHead: Bool = false) {
        self.family = family
        self.directory = directory
        self.weightBytes = weightBytes
        self.hasTimestampHead = hasTimestampHead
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
        capabilities(liveCohereOptIn: ASRExperimentalLiveModels.cohereTranscribe2)
    }

    /// The same capabilities with the experimental live opt-in chosen by the caller.
    public func capabilities(liveCohereOptIn: Bool) -> ASRModelCapabilities {
        family.capabilities(
            weightBytes: weightBytes, timestampHead: hasTimestampHead, liveCohereOptIn: liveCohereOptIn
        )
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
        let head = directory.appendingPathComponent(timestampHeadDirectory)
        let hasTimestampHead = family == .nemotronTranscribe
            && ["ctc_timestamp.safetensors", "tokenizer.json"].allSatisfy {
                FileManager.default.fileExists(atPath: head.appendingPathComponent($0).path)
            }
        return ASRModelDescriptor(
            family: family, directory: directory, weightBytes: weightBytes(in: directory),
            hasTimestampHead: hasTimestampHead
        )
    }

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
