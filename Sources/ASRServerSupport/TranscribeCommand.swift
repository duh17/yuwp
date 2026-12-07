import Foundation
import NativeASR

public enum YuwpTranscribeSupport {
    public static func runCLI(arguments: [String], programName: String = "yuwp-asr transcribe") -> Int32 {
        do {
            let config = try parseTranscribeCLI(arguments: arguments)
            try run(config: config)
            return 0
        } catch CLIError.help {
            printUsage(programName: programName)
            return 0
        } catch CLIError.usage {
            printUsage(programName: programName)
            return 1
        } catch let error as CLIError {
            fputs("Error: \(error.localizedDescription)\n\n", stderr)
            printUsage(programName: programName)
            return 1
        } catch {
            fputs("Error: \(error.localizedDescription)\n", stderr)
            return 1
        }
    }
}

enum OutputFormat: String {
    case text
    case json
    case srt
    case vtt
}

/// What times the words. `none` keeps `--format json` on the plain transcription
/// path, so no aligner is loaded and no second model pass runs.
enum TranscribeTimestampSource: String {
    case native
    case aligner
    /// `--timestamp-source none`: transcribe only. Spelled `disabled` in code because a
    /// bare `.none` on an optional of this type means `Optional.none`.
    case disabled = "none"
}

struct CLIConfig {
    let audioPath: String
    let modelSpec: String?
    let format: OutputFormat
    let outputPath: String?
    let language: String?
    let debug: Bool
    /// nil: the model's own timestamps when it has them, else the aligner.
    let timestampSource: TranscribeTimestampSource?
}

private struct JSONSegment: Codable {
    let start: Double
    let end: Double
    let text: String
}

private struct JSONOutput: Codable {
    let text: String
    let language: String?
    let duration: Double
    let processingTime: Double
    let rtf: Double
    let speedMultiplier: Double
    let segments: [JSONSegment]?
    let debug: BatchSubtitleDebug?
}

enum CLIError: LocalizedError {
    case help
    case usage
    case missingModel
    case missingValue(String)
    case invalidFormat
    case unknownOption(String)
    case alignerRequired(format: String)
    case timestampsDisabled(format: String)
    case debugRequiresJSON
    case invalidTimestampSource
    case noNativeTimestamps

    var errorDescription: String? {
        switch self {
        case .help, .usage:
            return nil
        case .missingModel:
            return "Could not resolve a model directory. Pass --model or set Yuwp's transcription model first."
        case .missingValue(let flag):
            return "\(flag) requires a value"
        case .invalidFormat:
            return "--format must be one of: text, json, srt, vtt"
        case .unknownOption(let flag):
            return "Unknown option: \(flag)"
        case .alignerRequired(let format):
            return "\(format) output requires the Qwen3 forced aligner model to be installed locally."
        case .timestampsDisabled(let format):
            return "\(format) output needs word timing; drop --no-timestamps / --timestamp-source none."
        case .debugRequiresJSON:
            return "--debug currently requires --format json"
        case .invalidTimestampSource:
            return "--timestamp-source must be native, aligner or none"
        case .noNativeTimestamps:
            return "--timestamp-source native needs a model with its own timestamp head (Nemotron Transcribe with ctc_timestamp/)."
        }
    }
}

private func printUsage(programName: String) {
    fputs("""
    Usage: \(programName) <audio-file> [options]

    Options:
      --model <path>                Model path or repo id (optional; defaults to Yuwp app config)
      --format <text|json|srt|vtt>  Output format (default: text)
      --output <path>               Write output to a file instead of stdout
      --language <lang>             Language hint
      --debug                       Include chunk/alignment debug metadata in JSON output
      --timestamp-source <native|aligner|none>
                                    Word timing for json/srt/vtt (default: the model's own
                                    timestamp head when it has one, else the forced aligner)
      --no-timestamps               Same as --timestamp-source none: transcribe only, so
                                    no forced aligner is loaded (json or text)

    Examples:
      \(programName) sample.m4a
      \(programName) sample.m4a --model ~/models/Qwen3-ASR-0.6B-4bit
      \(programName) sample.m4a --format json
      \(programName) sample.m4a --format srt --output sample.srt

    """, stderr)
}

func parseTranscribeCLI(arguments: [String]) throws -> CLIConfig {
    var args = arguments
    if args.contains("--help") || args.contains("-h") {
        throw CLIError.help
    }
    guard !args.isEmpty else {
        throw CLIError.usage
    }

    let audioPath = args.removeFirst()
    var modelSpec: String?
    var format: OutputFormat = .text
    var outputPath: String?
    var language: String?
    var debug = false
    var timestampSource: TranscribeTimestampSource?

    while !args.isEmpty {
        let flag = args.removeFirst()
        switch flag {
        case "--model":
            guard !args.isEmpty else { throw CLIError.missingValue(flag) }
            modelSpec = args.removeFirst()
        case "--format":
            guard !args.isEmpty else { throw CLIError.missingValue(flag) }
            guard let parsed = OutputFormat(rawValue: args.removeFirst().lowercased()) else {
                throw CLIError.invalidFormat
            }
            format = parsed
        case "--output", "-o":
            guard !args.isEmpty else { throw CLIError.missingValue(flag) }
            outputPath = args.removeFirst()
        case "--language":
            guard !args.isEmpty else { throw CLIError.missingValue(flag) }
            language = args.removeFirst()
        case "--debug":
            debug = true
        case "--timestamp-source":
            guard !args.isEmpty else { throw CLIError.missingValue(flag) }
            guard let value = TranscribeTimestampSource(rawValue: args.removeFirst().lowercased()) else {
                throw CLIError.invalidTimestampSource
            }
            timestampSource = value
        case "--no-timestamps":
            timestampSource = .disabled
        default:
            throw CLIError.unknownOption(flag)
        }
    }

    if debug, format != .json {
        throw CLIError.debugRequiresJSON
    }
    if timestampSource == .disabled, format == .srt || format == .vtt {
        throw CLIError.timestampsDisabled(format: format.rawValue)
    }

    return CLIConfig(
        audioPath: audioPath,
        modelSpec: modelSpec,
        format: format,
        outputPath: outputPath,
        language: language,
        debug: debug,
        timestampSource: timestampSource
    )
}

private func writeOutput(_ text: String, to outputPath: String?) throws {
    if let outputPath {
        let url = URL(fileURLWithPath: outputPath)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try text.write(to: url, atomically: true, encoding: .utf8)
    } else {
        FileHandle.standardOutput.write(Data(text.utf8))
        if !text.hasSuffix("\n") {
            FileHandle.standardOutput.write(Data("\n".utf8))
        }
    }
}

private func encodeJSON(_ payload: JSONOutput) throws -> String {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    let data = try encoder.encode(payload)
    return String(decoding: data, as: UTF8.self)
}

private func makeJSONOutput(
    transcript: String,
    language: String?,
    duration: Double,
    processingTime: Double,
    subtitles: [Subtitle]? = nil,
    debug: BatchSubtitleDebug? = nil
) -> JSONOutput {
    JSONOutput(
        text: transcript,
        language: normalizeLanguageCode(language),
        duration: duration,
        processingTime: processingTime,
        rtf: processingTime / max(duration, 1e-6),
        speedMultiplier: duration / max(processingTime, 1e-6),
        segments: subtitles?.map { JSONSegment(start: $0.start, end: $0.end, text: $0.text) },
        debug: debug
    )
}

private func validatePathExists(_ path: String, label: String) throws -> URL {
    let url = URL(fileURLWithPath: path).standardizedFileURL
    guard FileManager.default.fileExists(atPath: url.path) else {
        throw NSError(domain: "yuwp-asr", code: 1, userInfo: [NSLocalizedDescriptionKey: "\(label) not found: \(path)"])
    }
    return url
}

private func loadDefaultAligner() throws -> ForcedAligner? {
    guard let alignerURL = YuwpModelSupport.defaultAlignerURL() else { return nil }
    return try ForcedAligner.load(from: alignerURL)
}

private func loadDefaultVAD() -> SileroVAD? {
    try? SileroVAD()
}

private final class LocalBatchTranscriptionService: BatchTranscriptionServing, @unchecked Sendable {
    private let transcriber: any BatchASRTranscriber
    private let inferenceLock = NSLock()

    init(transcriber: any BatchASRTranscriber) {
        self.transcriber = transcriber
    }

    var hasR2T2BatchDelimiter: Bool { transcriber.descriptor.family == .confucius4R2T2 }

    func transcribeChunk(audio: [Float], language: String?, temperature: Float, task: BatchASRTask) throws -> TranscriptionResult {
        inferenceLock.lock()
        defer { inferenceLock.unlock() }
        return try transcriber.transcribe(
            audio: audio,
            request: BatchASRRequest(language: language, temperature: temperature, task: task)
        )
    }

    func subtitleItems(
        audio: [Float],
        transcript: String?,
        language: String?,
        temperature: Float,
        aligner: ForcedAligner
    ) throws -> (transcript: String, language: String, items: [ForcedAlignItem]) {
        let trimmedTranscript = transcript?.trimmingCharacters(in: .whitespacesAndNewlines)

        inferenceLock.lock()
        defer { inferenceLock.unlock() }

        let resolvedTranscript: String
        let resolvedLanguage: String
        if let trimmedTranscript, !trimmedTranscript.isEmpty {
            resolvedTranscript = trimmedTranscript
            resolvedLanguage = language ?? "English"
        } else {
            let result = try transcriber.transcribe(
                audio: audio, request: BatchASRRequest(language: language, temperature: temperature)
            )
            resolvedTranscript = result.text.trimmingCharacters(in: .whitespacesAndNewlines)
            resolvedLanguage = language ?? result.language ?? "English"
        }

        guard !resolvedTranscript.isEmpty else {
            return (resolvedTranscript, resolvedLanguage, [])
        }

        let items = aligner.align(audio: audio, text: resolvedTranscript, language: resolvedLanguage)
        return (resolvedTranscript, resolvedLanguage, items)
    }

    func nativeTimedItems(
        audio: [Float], transcript: String?, language: String?, temperature: Float
    ) throws -> TimedTranscription {
        inferenceLock.lock()
        defer { inferenceLock.unlock() }
        return try transcriber.timedTranscription(
            audio: audio, request: BatchASRRequest(language: language, temperature: temperature), transcript: transcript
        )
    }
}

/// Which mechanism times the words for this invocation. Planning it separately from
/// loading keeps `none` provably off the aligner path: only `.aligner` loads it.
enum SubtitleTimingPlan: Equatable {
    case none
    case native
    case aligner
}

func subtitleTimingPlan(
    format: OutputFormat,
    requested: TranscribeTimestampSource?,
    hasNativeTimestamps: Bool
) -> SubtitleTimingPlan {
    guard format != .text, requested != .disabled else { return .none }
    if requested == .aligner { return .aligner }
    if requested == .native || hasNativeTimestamps { return .native }
    return .aligner
}

private func run(config: CLIConfig) throws {
    let audioURL = try validatePathExists(config.audioPath, label: "Audio file")
    guard let modelURL = YuwpModelSupport.resolveConfiguredModelURL(explicitSpec: config.modelSpec) else {
        throw CLIError.missingModel
    }

    let transcriber = try loadBatchTranscriber(at: modelURL)
    let hasNativeTimestamps = transcriber.descriptor.capabilities.nativeTimestamps
    if config.timestampSource == .native, !hasNativeTimestamps { throw CLIError.noNativeTimestamps }
    // The aligner loads only when it will time the words; `none` never loads it.
    let timestamps: SubtitleTimestampSource?
    switch subtitleTimingPlan(
        format: config.format,
        requested: config.timestampSource,
        hasNativeTimestamps: hasNativeTimestamps
    ) {
    case .none:
        timestamps = nil
    case .native:
        timestamps = .native
    case .aligner:
        timestamps = try loadDefaultAligner().map { .aligner($0) }
    }
    let vad = loadDefaultVAD()
    let service = LocalBatchTranscriptionService(transcriber: transcriber)

    let audio = try loadAudioFile(audioURL)
    let audioDuration = Double(audio.count) / Double(ASRAudio.sampleRate)

    switch config.format {
    case .text:
        let result = try BatchTranscriptionPipeline.transcribe(
            using: service,
            audio: audio,
            language: config.language,
            temperature: 0.0,
            vad: vad
        )
        try writeOutput(result.text, to: config.outputPath)
    case .json:
        if let timestamps {
            let result = try BatchTranscriptionPipeline.subtitle(
                using: service,
                audio: audio,
                transcript: nil,
                language: config.language,
                temperature: 0.0,
                timestamps: timestamps,
                vad: vad
            )
            let subtitles = groupSubtitles(result.items, language: config.language ?? result.language)
            let payload = makeJSONOutput(
                transcript: result.transcript,
                language: config.language ?? result.language,
                duration: audioDuration,
                processingTime: result.processingTime,
                subtitles: subtitles,
                debug: config.debug ? result.debug : nil
            )
            try writeOutput(try encodeJSON(payload), to: config.outputPath)
        } else {
            let result = try BatchTranscriptionPipeline.transcribe(
                using: service,
                audio: audio,
                language: config.language,
                temperature: 0.0,
                vad: vad
            )
            let payload = makeJSONOutput(
                transcript: result.text,
                language: config.language ?? result.language,
                duration: audioDuration,
                processingTime: result.processingTime,
                subtitles: nil,
                debug: nil
            )
            try writeOutput(try encodeJSON(payload), to: config.outputPath)
        }
    case .srt, .vtt:
        guard let timestamps else {
            throw CLIError.alignerRequired(format: config.format.rawValue)
        }
        let result = try BatchTranscriptionPipeline.subtitle(
            using: service,
            audio: audio,
            transcript: nil,
            language: config.language,
            temperature: 0.0,
            timestamps: timestamps,
            vad: vad
        )
        let subtitles = groupSubtitles(result.items, language: config.language ?? result.language)
        switch config.format {
        case .srt:
            try writeOutput(formatSRT(subtitles), to: config.outputPath)
        case .vtt:
            try writeOutput(formatVTT(subtitles), to: config.outputPath)
        case .text, .json:
            break
        }
    }
}
