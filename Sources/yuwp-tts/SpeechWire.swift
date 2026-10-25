import Foundation
import NativeTTS
import YuwpHTTPServerSupport

// The vendor-neutral "compatible" streaming-speech wire (OpenAI shape) shared by every `serve`
// backend: `POST /v1/audio/speech` with `response_format: "pcm"` streams raw PCM16 mono at 24 kHz,
// and `GET /v1/audio/voices` lists the saved voices the loaded backend can speak.

/// The rate of the compatible PCM wire. Backends running at another rate resample to it.
let compatiblePCMSampleRate = 24_000

enum SpeechOutput: Equatable {
    /// `response_format: "wav"` (the default): the whole WAV in one body.
    case wav
    /// `response_format: "pcm"`: raw PCM16 streamed as it is synthesized.
    case pcm
    /// `/v1/audio/speech/stream` or `stream: true`: NDJSON events with base64 PCM.
    case ndjson
}

/// A speech request refused before any audio, as an OpenAI-style `{error:{message,type,param}}`.
struct SpeechRejection: LocalizedError, Equatable {
    var status: Int
    var message: String
    var param: String?

    var errorDescription: String? { message }

    var response: HTTPResponse {
        jsonResponse(status: status, [
            "error": [
                "message": message,
                "type": status >= 500 ? "server_error" : "invalid_request_error",
                "param": param.map { $0 as Any } ?? NSNull(),
            ] as [String: Any],
        ])
    }
}

/// Picks the response shape. `/v1/audio/speech/stream` is always NDJSON; on `/v1/audio/speech` an
/// explicit `response_format: "pcm"` wins over `stream: true`.
func resolveSpeechOutput(path: String, request: OpenAISpeechRequest) -> Result<SpeechOutput, SpeechRejection> {
    if path == "/v1/audio/speech/stream" { return .success(.ndjson) }
    switch request.responseFormat?.lowercased() {
    case "pcm":
        if let streamFormat = request.streamFormat?.lowercased(), streamFormat != "audio" {
            return .failure(SpeechRejection(
                status: 400,
                message: "unsupported stream_format '\(streamFormat)'; pcm streams raw audio ('audio')",
                param: "stream_format"
            ))
        }
        return .success(.pcm)
    case _ where request.stream == true:
        return .success(.ndjson)
    case nil, "wav":
        return .success(.wav)
    case let format?:
        return .failure(SpeechRejection(
            status: 400,
            message: "unsupported response_format '\(format)'; supported: wav, pcm",
            param: "response_format"
        ))
    }
}

/// A PCM request's input must have something to say: the check runs before any audio.
func pcmInputRejection(_ request: OpenAISpeechRequest) -> SpeechRejection? {
    let input = request.input?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
    return input.isEmpty ? SpeechRejection(status: 400, message: "input must not be empty", param: "input") : nil
}

/// The JSON sent before any audio when preparing a PCM job fails: input and voice problems are the
/// client's (400), anything else is ours (500). Qwen's only `invalidInput` is a checkpoint without
/// a speech tokenizer encoder, a server problem, so it stays 500.
func speechRejection(for error: Error) -> SpeechRejection {
    if let rejection = error as? SpeechRejection { return rejection }
    if error is VoiceLibraryError {
        return SpeechRejection(status: 400, message: error.localizedDescription, param: "voice")
    }
    switch error {
    case Drama3Error.invalidInput, AuKError.invalidInput:
        return SpeechRejection(status: 400, message: error.localizedDescription)
    default:
        return SpeechRejection(status: 500, message: error.localizedDescription)
    }
}

/// Runs one PCM generation after the 200 went out. `generate` hands float samples at `sourceRate`
/// to `emit`, which writes them as 24 kHz little-endian PCM16 (resampled continuously across
/// calls) and returns false once the client is gone. Success ends the body with its terminating
/// chunk. A client that left ends quietly. Any other failure aborts the body without the
/// terminating chunk, so the client sees a failed read, never a clean short success.
func streamPCM(
    writer: HTTPStreamWriter,
    sourceRate: Int,
    label: String,
    generate: (_ emit: @escaping ([Float]) -> Bool) async throws -> Void
) async {
    do {
        let resampler = sourceRate == compatiblePCMSampleRate
            ? nil
            : try StreamingResampler(sourceRate: sourceRate, targetRate: compatiblePCMSampleRate)
        try await generate { samples in
            writer.write(pcm16LittleEndian(resampler?.process(samples) ?? samples))
        }
        if let resampler { writer.write(pcm16LittleEndian(resampler.finish())) }
    } catch {
        guard !writer.isClosed else { return }
        FileHandle.standardError.write(Data("\(label): speech stream failed after the response started: \(error.localizedDescription)\n".utf8))
        writer.abort()
    }
}

/// Little-endian signed 16-bit PCM from float samples. Out-of-range samples clip to full scale;
/// NaN becomes silence.
func pcm16LittleEndian(_ samples: [Float]) -> Data {
    var data = Data(count: samples.count * 2)
    data.withUnsafeMutableBytes { raw in
        for (index, sample) in samples.enumerated() {
            let clamped = sample.isNaN ? 0 : max(-1.0, min(1.0, sample))
            let value = Int16((clamped * Float(Int16.max)).rounded())
            raw.storeBytes(of: value.littleEndian, toByteOffset: index * 2, as: Int16.self)
        }
    }
    return data
}

// MARK: - voices

/// What a backend needs from a saved voice to speak with it.
enum VoiceBackend: Equatable {
    /// Qwen3-TTS by `tts_model_type`: `base` only clones (reference audio plus transcript);
    /// `custom_voice` also takes a built-in speaker name (`voice`); `voice_design` a voice prompt.
    case qwen(modelType: String)
    /// Drama 3 only clones: reference audio plus its transcript.
    case drama3
    /// AuK clones from reference audio alone, or follows a style prompt.
    case auk
}

func nonEmpty(_ text: String?) -> String? {
    guard let trimmed = text?.trimmingCharacters(in: .whitespacesAndNewlines), !trimmed.isEmpty else { return nil }
    return trimmed
}

func voiceIsUsable(_ record: VoiceRecord, referenceAudioExists: Bool, backend: VoiceBackend) -> Bool {
    let canClone = referenceAudioExists && nonEmpty(record.referenceText) != nil
    switch backend {
    case .qwen("base"):
        return canClone
    case .qwen("custom_voice"):
        return canClone || nonEmpty(record.voice) != nil
    case .qwen:
        return canClone || (nonEmpty(record.prompt) ?? nonEmpty(record.voice)) != nil
    case .drama3:
        return canClone
    case .auk:
        return referenceAudioExists || nonEmpty(record.prompt) != nil
    }
}

extension VoiceLibrary {
    func referenceAudioExists(for record: VoiceRecord) -> Bool {
        guard let url = referenceAudioURL(for: record) else { return false }
        return FileManager.default.fileExists(atPath: url.path)
    }

    func isUsable(_ record: VoiceRecord, backend: VoiceBackend) -> Bool {
        voiceIsUsable(record, referenceAudioExists: referenceAudioExists(for: record), backend: backend)
    }
}

/// speaches/Kokoro-style entries `{id, name, language?, description?}` for usable saved voices plus
/// the model's built-in speakers, by id. A saved voice shadows a built-in speaker of the same id, as
/// it does when a request names it.
func compatibleVoiceList(
    _ records: [VoiceRecord],
    builtInSpeakers: [String] = [],
    isUsable: (VoiceRecord) -> Bool
) -> [[String: Any]] {
    let savedIDs = Set(records.map(\.id))
    let saved = records.filter(isUsable).map { record in
        var entry: [String: Any] = ["id": record.id, "name": nonEmpty(record.name) ?? record.id]
        if let language = nonEmpty(record.language) { entry["language"] = language }
        if let description = nonEmpty(record.prompt) { entry["description"] = description }
        return entry
    }
    let builtIn = builtInSpeakers.filter { !savedIDs.contains($0) }.map { ["id": $0, "name": $0] as [String: Any] }
    return (saved + builtIn).sorted { ($0["id"] as? String ?? "") < ($1["id"] as? String ?? "") }
}

/// `GET /v1/audio/voices`: `{voices: [...]}`.
func compatibleVoicesResponse(
    request: HTTPRequest,
    library: VoiceLibrary,
    backend: VoiceBackend,
    builtInSpeakers: [String] = []
) -> HTTPResponse {
    guard request.method == "GET" else { return jsonResponse(status: 405, ["error": "method not allowed"]) }
    do {
        let voices = compatibleVoiceList(try library.list(), builtInSpeakers: builtInSpeakers) {
            library.isUsable($0, backend: backend)
        }
        return jsonResponse(status: 200, ["voices": voices])
    } catch {
        return SpeechRejection(status: 500, message: "could not read the voice library: \(error.localizedDescription)").response
    }
}
