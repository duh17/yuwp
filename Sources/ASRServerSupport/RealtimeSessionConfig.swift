import Foundation

// Transcription-session configuration for the OpenAI Realtime wire:
// `session.update` parsing/validation and the effective-session JSON.

enum RealtimeLimits {
    static let maxPromptUTF8Bytes = 8192
    static let maxPrefixPaddingMs = 10_000
    static let maxSilenceDurationMs = 30_000
    /// Smallest buffer a commit accepts, as on the OpenAI wire (100 ms).
    static let minCommitSamples16k = 1_600
}

/// `semantic_vad.eagerness` on the wire; `auto` behaves as `medium`.
enum SemanticVADEagerness: String, Equatable, CaseIterable {
    case low, medium, high, auto
}

struct RealtimeSessionConfig: Equatable {
    struct TurnDetection: Equatable {
        enum Kind: Equatable {
            case serverVAD
            case semanticVAD(eagerness: SemanticVADEagerness)
        }

        var kind = Kind.serverVAD
        /// Silero speech threshold, prefix padding and silence: client-set for
        /// server_vad. semantic_vad ignores the wire fields and keeps the
        /// threshold and padding defaults; `silenceDurationMs` is unused there.
        var threshold = 0.5
        var prefixPaddingMs = 300
        var silenceDurationMs = 500
    }

    /// Input PCM16 mono rate on the wire: 24000 (GA) or 16000.
    var sampleRate = 24_000
    var language: String?
    /// Echoed; an installed Yuwp model id also picks each item's stop-pass model.
    var model: String?
    /// Verbatim R2T2 system context; nil when absent or blank.
    var prompt: String?
    /// nil means manual commit only.
    var turnDetection: TurnDetection? = TurnDetection()
    /// `session.include` values this server acts on, deduplicated in order; nil when absent or null.
    var include: [String]?

    /// Yuwp extension: semantic_vad reports `turn_pending` / `turn_resumed`.
    static let turnDetectionEventsInclude = "yuwp.turn_detection.events"
    static let supportedIncludes: Set<String> = [turnDetectionEventsInclude]
    /// OpenAI includes this server accepts without acting on (transcripts carry no logprobs).
    static let acceptedUnsupportedIncludes: Set<String> = ["item.input_audio_transcription.logprobs"]

    var emitsTurnDetectionEvents: Bool {
        include?.contains(Self.turnDetectionEventsInclude) == true
    }
}

struct RealtimeEventError: Error, Equatable {
    var message: String
    var code: String
    var param: String?
    var type = "invalid_request_error"

    init(_ message: String, code: String, param: String? = nil) {
        self.message = message
        self.code = code
        self.param = param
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
            guard let format = format as? [String: Any], format["type"] as? String == "audio/pcm" else {
                return .init(
                    "Unsupported audio format. Only {\"type\":\"audio/pcm\",\"rate\":24000} (or 16000) is supported.",
                    code: "unsupported_audio_format", param: "session.audio.input.format"
                )
            }
            var rate = 24_000
            if let rawRate = format["rate"] {
                guard let parsed = integer(rawRate), parsed == 24_000 || parsed == 16_000 else {
                    return .init(
                        "Unsupported audio/pcm rate. Supported rates: 24000, 16000.",
                        code: "unsupported_audio_format", param: "session.audio.input.format.rate"
                    )
                }
                rate = parsed
            }
            config.sampleRate = rate
        }

        if let rawTranscription = input["transcription"] {
            if rawTranscription is NSNull {
                config.language = nil
                config.model = nil
                config.prompt = nil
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
            if rawDetection is NSNull {
                config.turnDetection = nil
            } else if let detection = rawDetection as? [String: Any] {
                switch parseTurnDetection(detection) {
                case .success(let parsed):
                    guard vadAvailable else {
                        return .init(
                            "Server VAD is unavailable (Silero VAD is not loaded). Use turn_detection: null and commit manually.",
                            code: "turn_detection_unavailable", param: "session.audio.input.turn_detection"
                        )
                    }
                    if case .semanticVAD = parsed.kind, !semanticVADAvailable {
                        return .init(
                            "Semantic VAD is unavailable (the Smart Turn model is not loaded). "
                                + "Use turn_detection type 'server_vad' or null.",
                            code: "turn_detection_unavailable", param: "session.audio.input.turn_detection"
                        )
                    }
                    config.turnDetection = parsed
                case .failure(let error):
                    return error
                }
            } else {
                return .init(
                    "session.audio.input.turn_detection must be an object or null.",
                    code: "invalid_type", param: "session.audio.input.turn_detection"
                )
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

    private static func parseTurnDetection(
        _ detection: [String: Any]
    ) -> Result<RealtimeSessionConfig.TurnDetection, RealtimeEventError> {
        let param = "session.audio.input.turn_detection"
        switch detection["type"] as? String {
        case "server_vad":
            return parseServerVAD(detection)
        case "semantic_vad":
            var parsed = RealtimeSessionConfig.TurnDetection()
            var eagerness = SemanticVADEagerness.auto
            if let raw = detection["eagerness"] {
                guard let value = (raw as? String).flatMap(SemanticVADEagerness.init(rawValue:)) else {
                    return .failure(.init(
                        "turn_detection.eagerness must be 'low', 'medium', 'high', or 'auto'.",
                        code: "invalid_value", param: param + ".eagerness"
                    ))
                }
                eagerness = value
            }
            // threshold, prefix_padding_ms and silence_duration_ms are server_vad
            // fields; semantic_vad ignores them and keeps the defaults.
            parsed.kind = .semanticVAD(eagerness: eagerness)
            return .success(parsed)
        default:
            return .failure(.init(
                "turn_detection.type must be 'server_vad' or 'semantic_vad'.",
                code: "invalid_value", param: param + ".type"
            ))
        }
    }

    private static func parseServerVAD(
        _ detection: [String: Any]
    ) -> Result<RealtimeSessionConfig.TurnDetection, RealtimeEventError> {
        let param = "session.audio.input.turn_detection"
        var parsed = RealtimeSessionConfig.TurnDetection()
        if let raw = detection["threshold"] {
            guard let threshold = number(raw), (0.0...1.0).contains(threshold) else {
                return .failure(.init(
                    "turn_detection.threshold must be a number from 0 to 1.",
                    code: "invalid_value", param: param + ".threshold"
                ))
            }
            parsed.threshold = threshold
        }
        if let raw = detection["prefix_padding_ms"] {
            guard let value = integer(raw), (0...RealtimeLimits.maxPrefixPaddingMs).contains(value) else {
                return .failure(.init(
                    "turn_detection.prefix_padding_ms must be an integer from 0 to \(RealtimeLimits.maxPrefixPaddingMs).",
                    code: "invalid_value", param: param + ".prefix_padding_ms"
                ))
            }
            parsed.prefixPaddingMs = value
        }
        if let raw = detection["silence_duration_ms"] {
            guard let value = integer(raw), (0...RealtimeLimits.maxSilenceDurationMs).contains(value) else {
                return .failure(.init(
                    "turn_detection.silence_duration_ms must be an integer from 0 to \(RealtimeLimits.maxSilenceDurationMs).",
                    code: "invalid_value", param: param + ".silence_duration_ms"
                ))
            }
            parsed.silenceDurationMs = value
        }
        return .success(parsed)
    }

    /// JSON numbers only; booleans are rejected.
    private static func number(_ value: Any) -> Double? {
        guard let number = value as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID() else { return nil }
        return number.doubleValue
    }

    private static func integer(_ value: Any) -> Int? {
        guard let double = number(value), double == double.rounded(), abs(double) < 1e9 else { return nil }
        return Int(double)
    }
}

extension RealtimeSessionConfig.TurnDetection {
    /// The effective `turn_detection` object.
    var json: [String: Any] {
        switch kind {
        case .serverVAD:
            [
                "type": "server_vad",
                "threshold": threshold,
                "prefix_padding_ms": prefixPaddingMs,
                "silence_duration_ms": silenceDurationMs,
            ]
        case .semanticVAD(let eagerness):
            ["type": "semantic_vad", "eagerness": eagerness.rawValue]
        }
    }
}

extension RealtimeSessionConfig {
    /// The effective transcription session object for `session.created` / `session.updated`.
    func sessionJSON(id: String) -> [String: Any] {
        var transcription: [String: Any] = [:]
        if let model { transcription["model"] = model }
        if let language { transcription["language"] = language }
        if let prompt { transcription["prompt"] = prompt }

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
