import Foundation
import YuwpRealtimeSupport

// Transcription-session configuration for the OpenAI Realtime wire:
// `session.update` parsing/validation and the effective-session JSON.

struct RealtimeSessionConfig: Equatable {
    /// Input PCM16 mono rate on the wire: 24000 (GA) or 16000.
    var sampleRate = 24_000
    var language: String?
    /// Echoed; an installed Yuwp model id also picks each item's stop-pass model.
    var model: String?
    /// Verbatim R2T2 system context; nil when absent or blank.
    var prompt: String?
    /// Yuwp extension (`transcription.yuwp_live`): items run live on `model` (Cohere
    /// Transcribe 2, already loaded) instead of the live role, in these languages
    /// (`transcription.yuwp_languages`). Nil: the live role.
    var liveLanguages: [String]?
    /// nil means manual commit only.
    var turnDetection: RealtimeTurnDetection? = RealtimeTurnDetection()
    /// `session.include` values this server acts on, deduplicated in order; nil when absent or null.
    var include: [String]?

    /// Yuwp extension: semantic_vad reports `turn_pending` / `turn_resumed`.
    static let turnDetectionEventsInclude = "yuwp.turn_detection.events"
    /// Yuwp extension: each item's whole text so far, newest word included, as
    /// `conversation.item.input_audio_transcription.updated`.
    static let updatedTranscriptsInclude = "yuwp.transcription.updated"
    static let supportedIncludes: Set<String> = [turnDetectionEventsInclude, updatedTranscriptsInclude]
    /// OpenAI includes this server accepts without acting on (transcripts carry no logprobs).
    static let acceptedUnsupportedIncludes: Set<String> = ["item.input_audio_transcription.logprobs"]
    /// `yuwp_languages` when `yuwp_live` turns on without them.
    static let defaultLiveLanguages = ["en", "zh"]

    var emitsTurnDetectionEvents: Bool {
        include?.contains(Self.turnDetectionEventsInclude) == true
    }

    var emitsUpdatedTranscripts: Bool {
        include?.contains(Self.updatedTranscriptsInclude) == true
    }
}

enum RealtimeSessionConfigParser {
    /// Applies a `session.update` payload to `current`. Nothing is applied on error.
    static func applying(
        update event: [String: Any],
        to current: RealtimeSessionConfig,
        vadAvailable: Bool,
        semanticVADAvailable: Bool
    ) -> Result<RealtimeSessionConfig, RealtimeEventError> {
        guard let session = event["session"] as? [String: Any] else {
            return .failure(.init("session must be an object.", code: "invalid_type", param: "session"))
        }
        if let type = session["type"] {
            guard let type = type as? String, type == "transcription" else {
                let sent = (type as? String).map { "'\($0)'" } ?? "a non-string value"
                return .failure(.init(
                    "Unsupported session.type \(sent). This server only serves transcription sessions; "
                        + "use session.type 'transcription'.",
                    code: "unsupported_session_type",
                    param: "session.type"
                ))
            }
        }

        var next = current
        if let rawInclude = session["include"] {
            switch parseInclude(rawInclude) {
            case .success(let include): next.include = include
            case .failure(let error): return .failure(error)
            }
        }
        if let audio = session["audio"] {
            guard let audio = audio as? [String: Any] else {
                return .failure(.init("session.audio must be an object.", code: "invalid_type", param: "session.audio"))
            }
            if let input = audio["input"] {
                guard let input = input as? [String: Any] else {
                    return .failure(.init(
                        "session.audio.input must be an object.", code: "invalid_type",
                        param: "session.audio.input"
                    ))
                }
                if let error = applyInput(
                    input, to: &next, vadAvailable: vadAvailable, semanticVADAvailable: semanticVADAvailable
                ) { return .failure(error) }
            }
        }
        return .success(next)
    }

    private static func applyInput(
        _ input: [String: Any],
        to config: inout RealtimeSessionConfig,
        vadAvailable: Bool,
        semanticVADAvailable: Bool
    ) -> RealtimeEventError? {
        if let format = input["format"] {
            switch RealtimeInputFormat.rate(format) {
            case .success(let rate): config.sampleRate = rate
            case .failure(let error): return error
            }
        }

        if let rawTranscription = input["transcription"] {
            if rawTranscription is NSNull {
                config.language = nil
                config.model = nil
                config.prompt = nil
                config.liveLanguages = nil
            } else if let transcription = rawTranscription as? [String: Any] {
                if let error = applyTranscription(transcription, to: &config) { return error }
            } else {
                return .init(
                    "session.audio.input.transcription must be an object or null.",
                    code: "invalid_type", param: "session.audio.input.transcription"
                )
            }
        }

        if let rawDetection = input["turn_detection"] {
            switch RealtimeTurnDetection.parse(
                rawDetection, param: "session.audio.input.turn_detection",
                vadAvailable: vadAvailable, semanticVADAvailable: semanticVADAvailable
            ) {
            case .success(let parsed): config.turnDetection = parsed
            case .failure(let error): return error
            }
        }
        return nil
    }

    private static func applyTranscription(
        _ transcription: [String: Any],
        to config: inout RealtimeSessionConfig
    ) -> RealtimeEventError? {
        if let raw = transcription["language"] {
            if raw is NSNull {
                config.language = nil
            } else if let language = raw as? String {
                let trimmed = language.trimmingCharacters(in: .whitespacesAndNewlines)
                config.language = trimmed.isEmpty ? nil : trimmed
            } else {
                return .init(
                    "transcription.language must be a string or null.", code: "invalid_type",
                    param: "session.audio.input.transcription.language"
                )
            }
        }
        if let raw = transcription["model"] {
            if raw is NSNull {
                config.model = nil
            } else if let model = raw as? String {
                config.model = model
            } else {
                return .init(
                    "transcription.model must be a string or null.", code: "invalid_type",
                    param: "session.audio.input.transcription.model"
                )
            }
        }
        if let raw = transcription["yuwp_live"] {
            guard let live = raw as? Bool else {
                return .init(
                    "transcription.yuwp_live must be a boolean.", code: "invalid_type",
                    param: "session.audio.input.transcription.yuwp_live"
                )
            }
            config.liveLanguages = live ? config.liveLanguages ?? RealtimeSessionConfig.defaultLiveLanguages : nil
        }
        if let raw = transcription["yuwp_languages"] {
            let param = "session.audio.input.transcription.yuwp_languages"
            guard config.liveLanguages != nil else {
                return .init("transcription.yuwp_languages needs transcription.yuwp_live.", code: "invalid_value", param: param)
            }
            let languages = (raw as? [String])?.map { $0.trimmingCharacters(in: .whitespaces).lowercased() } ?? []
            guard !languages.isEmpty, languages.count <= 14, languages.allSatisfy({ !$0.isEmpty && $0.utf8.count <= 16 }) else {
                return .init(
                    "transcription.yuwp_languages must be 1 to 14 language codes, such as [\"en\", \"zh\"].",
                    code: "invalid_value", param: param
                )
            }
            config.liveLanguages = languages
        }
        if let raw = transcription["prompt"] {
            if raw is NSNull {
                config.prompt = nil
            } else if let prompt = raw as? String {
                switch validatePrompt(prompt) {
                case .success(let validated): config.prompt = validated
                case .failure(let error): return error
                }
            } else {
                return .init(
                    "transcription.prompt must be a string or null.", code: "invalid_type",
                    param: "session.audio.input.transcription.prompt"
                )
            }
        }
        return nil
    }

    private static func parseInclude(_ raw: Any) -> Result<[String]?, RealtimeEventError> {
        if raw is NSNull { return .success(nil) }
        guard let values = raw as? [Any] else {
            return .failure(.init("session.include must be an array of strings or null.", code: "invalid_type", param: "session.include"))
        }
        var include: [String] = []
        for value in values {
            guard let name = value as? String else {
                return .failure(.init(
                    "session.include must be an array of strings or null.", code: "invalid_type", param: "session.include"
                ))
            }
            // OpenAI-defined but not produced here: accepted so a standard update
            // applies, and left out of the effective (echoed) list.
            if RealtimeSessionConfig.acceptedUnsupportedIncludes.contains(name) { continue }
            guard RealtimeSessionConfig.supportedIncludes.contains(name) else {
                let known = RealtimeSessionConfig.supportedIncludes.union(RealtimeSessionConfig.acceptedUnsupportedIncludes)
                return .failure(.init(
                    "Unsupported session.include value '\(name)'. Supported: "
                        + known.sorted().joined(separator: ", ") + ".",
                    code: "invalid_value", param: "session.include"
                ))
            }
            if !include.contains(name) { include.append(name) }
        }
        return .success(include)
    }

    /// Prompt text goes into the system context verbatim, so it is bounded and
    /// restricted to printable text plus tab and newline. Blank means no prompt.
    static func validatePrompt(_ prompt: String) -> Result<String?, RealtimeEventError> {
        let param = "session.audio.input.transcription.prompt"
        if prompt.utf8.count > RealtimeLimits.maxPromptUTF8Bytes {
            return .failure(.init(
                "transcription.prompt must be at most \(RealtimeLimits.maxPromptUTF8Bytes) UTF-8 bytes.",
                code: "invalid_prompt", param: param
            ))
        }
        let hasDisallowedControl = prompt.unicodeScalars.contains {
            $0.properties.generalCategory == .control && $0 != "\t" && $0 != "\n"
        }
        if hasDisallowedControl {
            return .failure(.init(
                "transcription.prompt must not contain control characters other than tab and newline.",
                code: "invalid_prompt", param: param
            ))
        }
        return .success(prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? nil : prompt)
    }
}

extension RealtimeSessionConfig {
    /// The effective transcription session object for `session.created` / `session.updated`.
    func sessionJSON(id: String) -> [String: Any] {
        var transcription: [String: Any] = [:]
        if let model { transcription["model"] = model }
        if let language { transcription["language"] = language }
        if let prompt { transcription["prompt"] = prompt }
        if let liveLanguages {
            transcription["yuwp_live"] = true
            transcription["yuwp_languages"] = liveLanguages
        }

        var input: [String: Any] = [
            "format": ["type": "audio/pcm", "rate": sampleRate] as [String: Any],
            "noise_reduction": NSNull(),
            "transcription": transcription,
        ]
        input["turn_detection"] = turnDetection.map { $0.json as Any } ?? NSNull()
        return [
            "type": "transcription",
            "id": id,
            "object": "realtime.session",
            "audio": ["input": input],
            "include": include.flatMap { $0.isEmpty ? nil : $0 as Any } ?? NSNull(),
        ]
    }
}
