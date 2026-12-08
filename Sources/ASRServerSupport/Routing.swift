import Foundation
import NativeASR
import YuwpVocabulary

#if YUWP_INTERNAL_DIAGNOSTICS
let internalDiagnosticsEnabled = true
#else
let internalDiagnosticsEnabled = false
#endif

public protocol ASRServing: BatchTranscriptionServing, AnyObject, Sendable {
    /// `endpointingMs` asks for live speech state and `speech_final`; the
    /// manager ignores it when no live VAD is loaded.
    func create(language: String?, contextualStrings: [String], endpointingMs: Int?) -> String
    func feed(_ sid: String, pcmData: Data) -> [String: Any]?
    func stop(_ sid: String) -> [String: Any]?
    /// Drops a stream without the final pass or a saved recording. False if it is gone.
    @discardableResult func discard(_ sid: String) -> Bool
    func transcribeAudio(audio: [Float], language: String?, temperature: Float) throws -> TranscriptionResult
}

public struct ASRRouteContext: Sendable {
    public let manager: any ASRServing
    public let aligner: ForcedAligner?
    /// VAD used by live streaming activity hints.
    public let vad: SileroVAD?
    /// Dedicated VAD used by HTTP batch chunking, when that path needs it.
    /// This is nil for energy-only and stdio configurations.
    public let batchVAD: SileroVAD?
    /// Requested batch policy. Automatic mode resolves per decoded input.
    public let batchChunking: BatchChunkingMode
    public let roles: ASRModelRoles
    public let activeModelID: String?
    public let batchRetranscribeEnabled: Bool
    public let chunkSec: Double
    public let decodeMode: String
    public let loadAudio: @Sendable (URL) throws -> [Float]
    public let log: @Sendable (String) -> Void
    /// The dictionary merged after a stream's own hints; nil when the live model takes no hints.
    public let defaultHints: VocabularyHintSource?

    public init(
        manager: any ASRServing,
        aligner: ForcedAligner?,
        vad: SileroVAD?,
        batchVAD: SileroVAD? = nil,
        batchChunking: BatchChunkingMode = .automatic,
        roles: ASRModelRoles,
        activeModelID: String? = nil,
        batchRetranscribeEnabled: Bool,
        chunkSec: Double = 1.75,
        decodeMode: String = StreamDecodeMode.rollbackBatch.rawValue,
        loadAudio: @escaping @Sendable (URL) throws -> [Float],
        log: @escaping @Sendable (String) -> Void = { _ in },
        defaultHints: VocabularyHintSource? = nil
    ) {
        self.manager = manager
        self.aligner = aligner
        self.vad = vad
        self.batchVAD = batchVAD
        self.batchChunking = batchChunking
        self.roles = roles
        self.activeModelID = activeModelID
        self.batchRetranscribeEnabled = batchRetranscribeEnabled
        self.chunkSec = chunkSec
        self.decodeMode = decodeMode
        self.loadAudio = loadAudio
        self.log = log
        self.defaultHints = defaultHints
    }
}

private let streamRoutePrefix = "/v1/audio/transcriptions/stream"
private let batchRoutePaths = Set(["/v1/audio/transcriptions", "/audio/transcriptions"])

private func normalizedPath(_ rawPath: String) -> String {
    rawPath.split(separator: "?").first.map(String.init) ?? rawPath
}

private func batchChunkingResolution(_ mode: BatchChunkingMode, hasVAD: Bool) -> String {
    switch mode {
    case .automatic:
        return hasVAD ? "duration-dependent" : "energy"
    case .vad:
        return hasVAD ? "vad" : "energy"
    case .energy:
        return "energy"
    }
}

public func routeRequest(_ req: HTTPRequest, context: ASRRouteContext) -> HTTPResponse {
    let path = normalizedPath(req.path)

    if path == "/v1/info" {
        return handleInfoRoute(req, context: context)
    }

    if batchRoutePaths.contains(path) {
        return handleBatchTranscriptionRequest(req, context: context)
    }

    if path == streamRoutePrefix || path.hasPrefix(streamRoutePrefix + "/") {
        return handleStreamRoute(req, path: path, context: context)
    }

    return jsonResponse(status: 404, ["error": "unknown endpoint: \(req.method) \(path)"])
}

// MARK: - Route Handlers

private func handleInfoRoute(_ req: HTTPRequest, context: ASRRouteContext) -> HTTPResponse {
    guard req.method == "GET" else { return jsonResponse(status: 405, ["error": "method not allowed"]) }

    var info: [String: Any] = [
        "model": context.roles.live.name,
        "sample_rate": ASRAudio.sampleRate,
        "chunk_sec": context.chunkSec,
        "decode_mode": context.decodeMode,
        "final_accuracy_pass_enabled": context.batchRetranscribeEnabled,
        "internal_diagnostics": internalDiagnosticsEnabled,
        "status": "ready",
    ]
    if let activeModelID = context.activeModelID {
        info["model_id"] = activeModelID
    }
    if context.roles.hasSeparateBatchModel {
        info["final_accuracy_pass_model"] = context.roles.batch.name
    }
    info["roles"] = [
        "live": roleInfo(context.roles.live),
        "batch": roleInfo(context.roles.batch),
    ]
    info["aligner"] = context.aligner != nil
    // Default word timing for subtitles; requests override it with timestamp_source.
    if context.roles.batch.capabilities.nativeTimestamps {
        info["timestamp_source"] = "native"
    } else {
        info["timestamp_source"] = context.aligner != nil ? "aligner" : NSNull() as Any
    }
    info["vad"] = context.vad != nil
    // Keep batch_chunking as the requested mode for compatibility. Report the
    // actual no-audio-specific resolution separately because automatic mode is
    // duration-dependent and explicit VAD can fall back when unavailable.
    let batchVADAvailable = context.batchVAD != nil
    info["batch_chunking"] = context.batchChunking.rawValue
    info["batch_chunking_requested"] = context.batchChunking.rawValue
    info["batch_chunking_resolution"] = batchChunkingResolution(
        context.batchChunking,
        hasVAD: batchVADAvailable
    )
    info["batch_chunking_vad_available"] = batchVADAvailable
    info["batch_vad"] = batchVADAvailable
    return jsonResponse(status: 200, info)
}

private func handleStreamRoute(_ req: HTTPRequest, path: String, context: ASRRouteContext) -> HTTPResponse {
    if path == streamRoutePrefix {
        guard req.method == "POST" else { return jsonResponse(status: 405, ["error": "method not allowed"]) }
        guard let query = requestQueryParameters(req.path) else {
            return jsonResponse(status: 400, ["error": "malformed query string"])
        }
        let requestedLanguage = effectiveLanguageHint(query["language"])
        switch parseStreamCreateBody(req.body) {
        case .success(let createBody):
            if !createBody.contextualStrings.isEmpty, !context.roles.live.capabilities.contextHints {
                return missingCapabilityResponse(
                    param: "stream_config.contextual_strings", capability: "context hints",
                    role: "live", model: context.roles.live
                )
            }
            let hints = createBody.defaultHints
                ? context.defaultHints?.merged(with: createBody.contextualStrings) ?? createBody.contextualStrings
                : createBody.contextualStrings
            let sid = context.manager.create(
                language: requestedLanguage,
                contextualStrings: hints,
                endpointingMs: createBody.endpointingMs
            )
            return jsonResponse(status: 200, [
                "session_id": sid,
                "context_applied": !hints.isEmpty,
                "endpointing_applied": createBody.endpointingMs != nil && context.vad != nil,
            ])
        case .failure(let error):
            return streamCreateBodyErrorResponse(error)
        }
    }

    let sid = String(path.dropFirst(streamRoutePrefix.count + 1))
    guard !sid.isEmpty else { return jsonResponse(status: 400, ["error": "missing session_id"]) }

    switch req.method {
    case "POST":
        guard let result = context.manager.feed(sid, pcmData: req.body) else {
            return jsonResponse(status: 404, ["error": "session not found"])
        }
        return jsonResponse(status: 200, result)
    case "DELETE":
        guard let query = requestQueryParameters(req.path) else {
            return jsonResponse(status: 400, ["error": "malformed query string"])
        }
        if query["discard"] == "true" {
            guard context.manager.discard(sid) else {
                return jsonResponse(status: 404, ["error": "session not found"])
            }
            return jsonResponse(status: 200, ["session_id": sid, "discarded": true])
        }
        guard let result = context.manager.stop(sid) else {
            return jsonResponse(status: 404, ["error": "session not found"])
        }
        return jsonResponse(status: 200, result)
    default:
        return jsonResponse(status: 405, ["error": "method not allowed"])
    }
}

private func handleBatchTranscriptionRequest(_ req: HTTPRequest, context: ASRRouteContext) -> HTTPResponse {
    guard req.method == "POST" else { return jsonResponse(status: 405, ["error": "method not allowed"]) }

    let fields: [String: String]
    let filePart: MultipartPart
    switch parseMultipartUpload(req) {
    case .success(let parsedFields, let parsedFilePart):
        fields = parsedFields
        filePart = parsedFilePart
    case .failure(let response):
        return response
    }

    let requestedFormat = (fields["response_format"] ?? "json").lowercased()
    if (fields["stream"] ?? "false").lowercased() == "true" {
        return invalidRequestResponse("stream=true is not supported on this endpoint", param: "stream")
    }
    guard ["json", "text", "srt", "vtt"].contains(requestedFormat) else {
        return invalidRequestResponse(
            "Unsupported response_format '\(requestedFormat)'. Supported values: text, json, srt, vtt.",
            param: "response_format"
        )
    }

    if let model = fields["model"]?.trimmingCharacters(in: .whitespacesAndNewlines), !model.isEmpty {
        let requestedModel = model.lowercased()
        guard YuwpModelSupport.isSupportedPublicModelID(requestedModel) else {
            return invalidRequestResponse(
                "Unsupported model '\(model)'. Supported models: \(YuwpModelSupport.supportedPublicModelIDs.joined(separator: ", ")).",
                param: "model"
            )
        }
        if let activeModelID = context.activeModelID, requestedModel != activeModelID.lowercased() {
            return invalidRequestResponse(
                "Model '\(model)' is supported but not loaded on this server. Active model: \(activeModelID).",
                param: "model"
            )
        }
    }

    let language = effectiveLanguageHint(fields["language"])
    let transcript = fields["text"].flatMap {
        let trimmed = $0.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }
    let temperature = Float(fields["temperature"] ?? "0") ?? 0
    let includeDebug = parseDebugFlag(fields["debug"])
    let task: BatchASRTask
    switch parseBatchTask(fields, format: requestedFormat, batchModel: context.roles.batch) {
    case .success(let parsed): task = parsed
    case .failure(let rejection): return rejection.response
    }
    let timestamps: SubtitleTimestampSource?
    switch parseTimestampSource(fields, format: requestedFormat, task: task, context: context) {
    case .success(let parsed): timestamps = parsed
    case .failure(let rejection): return rejection.response
    }

    do {
        let audio = try loadAudio(filePart: filePart, using: context.loadAudio)

        switch requestedFormat {
        case "text":
            let result = try BatchTranscriptionPipeline.transcribe(
                using: context.manager,
                audio: audio,
                language: language,
                temperature: temperature,
                task: task,
                vad: context.batchVAD,
                chunking: context.batchChunking,
                log: context.log
            )
            return textResponse(status: 200, result.text)
        case "srt", "vtt":
            guard let timestamps else {
                return jsonResponse(status: 501, ["error": "aligner model not loaded"])
            }
            let subtitleResult = try BatchTranscriptionPipeline.subtitle(
                using: context.manager,
                audio: audio,
                transcript: transcript,
                language: language,
                temperature: temperature,
                timestamps: timestamps,
                vad: context.batchVAD,
                chunking: context.batchChunking,
                log: context.log
            )
            return makeSubtitleResponse(
                result: subtitleResult,
                format: requestedFormat,
                includeDebug: includeDebug
            )
        default:
            // Translations and speaker-tagged text cannot be force-aligned to the audio.
            if let timestamps, task == .transcribe {
                let subtitleResult = try BatchTranscriptionPipeline.subtitle(
                    using: context.manager,
                    audio: audio,
                    transcript: transcript,
                    language: language,
                    temperature: temperature,
                    timestamps: timestamps,
                    vad: context.batchVAD,
                    chunking: context.batchChunking,
                    log: context.log
                )
                return makeSubtitleResponse(
                    result: subtitleResult,
                    format: "json",
                    includeDebug: includeDebug
                )
            }

            let result = try BatchTranscriptionPipeline.transcribe(
                using: context.manager,
                audio: audio,
                language: language,
                temperature: temperature,
                task: task,
                vad: context.batchVAD,
                chunking: context.batchChunking,
                log: context.log
            )
            var payload: [String: Any] = [
                "text": result.text,
                "duration": result.audioDuration,
            ]
            if let language = result.language {
                payload["language"] = normalizeLanguageCode(language) ?? language
            }
            return jsonResponse(status: 200, payload)
        }
    } catch {
        return jsonResponse(status: 422, ["error": error.localizedDescription])
    }
}

/// A request's or session's language hint. Blank and `auto` mean no hint, like an
/// absent field: every model then detects the language itself.
func effectiveLanguageHint(_ value: String?) -> String? {
    guard let trimmed = value?.trimmingCharacters(in: .whitespacesAndNewlines),
          !trimmed.isEmpty, trimmed.lowercased() != "auto"
    else { return nil }
    return trimmed
}

// MARK: - Model Capabilities

private func roleInfo(_ model: ASRModelDescriptor) -> [String: Any] {
    let capabilities = model.capabilities
    return [
        "model": model.name,
        "family": model.family.rawValue,
        "capabilities": [
            "streaming": capabilities.streaming.rawValue,
            "batch": capabilities.batch,
            "context_hints": capabilities.contextHints,
            "speaker_labels": capabilities.speakerLabels,
            "translation": capabilities.translation,
            "native_timestamps": capabilities.nativeTimestamps,
            "approx_memory_gb": (Double(capabilities.approximateMemoryBytes) / 1e8).rounded() / 10,
        ] as [String: Any],
    ]
}

private func missingCapabilityResponse(
    param: String, capability: String, role: String, model: ASRModelDescriptor
) -> HTTPResponse {
    invalidRequestResponse(
        "\(param) needs \(capability), which the \(role) model \(model.name) (\(model.family.rawValue)) does not support.",
        param: param
    )
}

private struct BatchTaskRejection: Error {
    let response: HTTPResponse
}

/// `speaker_labels` and `translate_to` select a batch task the batch model must declare.
/// Neither output can be force-aligned, so subtitle formats reject them.
private func parseBatchTask(
    _ fields: [String: String],
    format: String,
    batchModel: ASRModelDescriptor
) -> Result<BatchASRTask, BatchTaskRejection> {
    let speakerLabels = parseDebugFlag(fields["speaker_labels"])
    let target = fields["translate_to"]?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
    let reject: (HTTPResponse) -> Result<BatchASRTask, BatchTaskRejection> = { .failure(BatchTaskRejection(response: $0)) }

    if speakerLabels, !target.isEmpty {
        return reject(invalidRequestResponse("speaker_labels cannot be combined with translate_to.", param: "speaker_labels"))
    }
    if speakerLabels {
        guard batchModel.capabilities.speakerLabels else {
            return reject(missingCapabilityResponse(
                param: "speaker_labels", capability: "speaker labels", role: "batch", model: batchModel
            ))
        }
        guard format == "json" || format == "text" else {
            return reject(invalidRequestResponse(
                "speaker_labels supports response_format json or text, not \(format).", param: "speaker_labels"
            ))
        }
        return .success(.speakerLabels)
    }
    if !target.isEmpty {
        guard batchModel.capabilities.translation else {
            return reject(missingCapabilityResponse(
                param: "translate_to", capability: "translation", role: "batch", model: batchModel
            ))
        }
        guard format == "json" || format == "text" else {
            return reject(invalidRequestResponse(
                "translate_to supports response_format json or text, not \(format).", param: "translate_to"
            ))
        }
        return .success(.translate(to: target))
    }
    return .success(.transcribe)
}

/// `timestamp_source` (`native` or `aligner`) picks what times subtitle words.
/// By default a batch model with its own timestamp head times them, otherwise
/// the forced aligner when loaded; nil means no timing is available.
private func parseTimestampSource(
    _ fields: [String: String],
    format: String,
    task: BatchASRTask,
    context: ASRRouteContext
) -> Result<SubtitleTimestampSource?, BatchTaskRejection> {
    let batchModel = context.roles.batch
    let native = batchModel.capabilities.nativeTimestamps
    let aligner = context.aligner.map { SubtitleTimestampSource.aligner($0) }
    let raw = fields["timestamp_source"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
    let reject: (HTTPResponse) -> Result<SubtitleTimestampSource?, BatchTaskRejection> = {
        .failure(BatchTaskRejection(response: $0))
    }
    guard !raw.isEmpty else { return .success(native ? .native : aligner) }
    guard raw == "native" || raw == "aligner" else {
        return reject(invalidRequestResponse(
            "Unsupported timestamp_source '\(raw)'. Supported values: native, aligner.", param: "timestamp_source"
        ))
    }
    guard task == .transcribe else {
        return reject(invalidRequestResponse(
            "timestamp_source cannot be combined with speaker_labels or translate_to.", param: "timestamp_source"
        ))
    }
    guard format != "text" else {
        return reject(invalidRequestResponse(
            "timestamp_source needs response_format json, srt or vtt, not text.", param: "timestamp_source"
        ))
    }
    if raw == "native" {
        guard native else {
            return reject(missingCapabilityResponse(
                param: "timestamp_source", capability: "native timestamps", role: "batch", model: batchModel
            ))
        }
        return .success(.native)
    }
    guard let aligner else {
        return reject(invalidRequestResponse(
            "timestamp_source=aligner needs the forced aligner, which this server did not load (--aligner-model).",
            param: "timestamp_source"
        ))
    }
    return .success(aligner)
}

private enum MultipartUploadParseResult {
    case success(fields: [String: String], filePart: MultipartPart)
    case failure(HTTPResponse)
}

private func parseMultipartUpload(_ req: HTTPRequest) -> MultipartUploadParseResult {
    guard let contentType = req.headers["content-type"],
          contentType.lowercased().contains("multipart/form-data"),
          let parts = parseMultipartBody(body: req.body, contentTypeHeader: contentType)
    else {
        return .failure(jsonResponse(status: 415, ["error": "expected multipart/form-data upload"]))
    }

    let fields = formFields(parts)
    guard let filePart = parts.first(where: { $0.name == "file" }) else {
        return .failure(jsonResponse(status: 400, ["error": "missing file field"]))
    }

    return .success(fields: fields, filePart: filePart)
}

private func formFields(_ parts: [MultipartPart]) -> [String: String] {
    var fields: [String: String] = [:]
    for part in parts where part.filename == nil {
        if let value = part.textValue {
            fields[part.name] = value
        }
    }
    return fields
}

private func invalidRequestResponse(_ message: String, param: String? = nil, status: Int = 400) -> HTTPResponse {
    var error: [String: Any] = [
        "message": message,
        "type": "invalid_request_error",
    ]
    if let param { error["param"] = param }
    return jsonResponse(status: status, ["error": error])
}

private func streamCreateBodyErrorResponse(_ error: StreamCreateBodyError) -> HTTPResponse {
    switch error {
    case .invalidJSON:
        return invalidRequestResponse("Request body must be valid JSON.", param: "body")
    case .bodyNotObject:
        return invalidRequestResponse("Request body must be a JSON object.", param: "body")
    case .streamConfigNotObject:
        return invalidRequestResponse("stream_config must be a JSON object.", param: "stream_config")
    case .contextualStringsNotArray:
        return invalidRequestResponse(
            "stream_config.contextual_strings must be an array of strings.",
            param: "stream_config.contextual_strings"
        )
    case .phraseNotString:
        return invalidRequestResponse(
            "stream_config.contextual_strings must contain only strings.",
            param: "stream_config.contextual_strings"
        )
    case .emptyOrWhitespacePhrase:
        return invalidRequestResponse(
            "contextual_strings must not contain empty or whitespace-only phrases.",
            param: "stream_config.contextual_strings"
        )
    case .controlCharacters:
        return invalidRequestResponse(
            "contextual_strings must not contain control characters.",
            param: "stream_config.contextual_strings"
        )
    case .tooManyPhrases:
        return invalidRequestResponse(
            "contextual_strings supports at most \(VocabularyHintLimits.maxPhraseCount) phrases.",
            param: "stream_config.contextual_strings"
        )
    case .phraseTooLong:
        return invalidRequestResponse(
            "each contextual_strings phrase must be at most \(VocabularyHintLimits.maxPhraseUTF8ByteCount) UTF-8 bytes.",
            param: "stream_config.contextual_strings"
        )
    case .aggregateTooLong:
        return invalidRequestResponse(
            "contextual_strings total size must be at most \(VocabularyHintLimits.maxAggregateUTF8ByteCount) UTF-8 bytes.",
            param: "stream_config.contextual_strings"
        )
    case .invalidEndpointing:
        return invalidRequestResponse(
            "stream_config.endpointing_ms must be an integer from 0 to \(SpeechEndpointTracker.maxEndpointingMs).",
            param: "stream_config.endpointing_ms"
        )
    case .invalidDefaultHints:
        return invalidRequestResponse(
            "stream_config.default_hints must be a boolean.",
            param: "stream_config.default_hints"
        )
    }
}

private func parseDebugFlag(_ raw: String?) -> Bool {
    guard let raw else { return false }
    switch raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
    case "1", "true", "yes", "on":
        return true
    default:
        return false
    }
}

private func makeSubtitleResponse(
    result: BatchSubtitleResult,
    format: String,
    includeDebug: Bool = false
) -> HTTPResponse {
    if format == "text" {
        return textResponse(status: 200, result.transcript)
    }

    let subtitles = groupSubtitles(result.items, language: result.language)

    switch format {
    case "json":
        let body = formatSubtitleJSON(
            transcript: result.transcript,
            language: result.language,
            duration: result.audioDuration,
            subtitles: subtitles,
            debug: includeDebug ? result.debug : nil
        )
        return HTTPResponse(status: 200, contentType: "application/json", body: body)
    case "vtt":
        return textResponse(status: 200, formatVTT(subtitles), contentType: "text/vtt; charset=utf-8")
    default:
        return textResponse(status: 200, formatSRT(subtitles), contentType: "text/srt; charset=utf-8")
    }
}

private func loadAudio(
    filePart: MultipartPart,
    using loader: @Sendable (URL) throws -> [Float]
) throws -> [Float] {
    let filename = filePart.filename ?? inferredFilename(contentType: filePart.contentType)
    let tempDir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    let tempURL = tempDir.appendingPathComponent(sanitizeFilename(filename))
    try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
    try filePart.body.write(to: tempURL, options: [.atomic])
    defer { try? FileManager.default.removeItem(at: tempDir) }
    return try loader(tempURL)
}

