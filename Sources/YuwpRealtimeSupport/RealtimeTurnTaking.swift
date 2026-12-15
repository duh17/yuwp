import Foundation
import NativeASR

// Server VAD and semantic VAD for the realtime endpoints: the `turn_detection`
// wire object, Silero/Smart Turn scoring, and the per-socket turn tracker that
// turns 16 kHz audio into speech_started / speech_stopped and the open turn's audio.

package enum RealtimeLimits {
    package static let maxPromptUTF8Bytes = 8192
    package static let maxPrefixPaddingMs = 10_000
    package static let maxSilenceDurationMs = 30_000
    /// Smallest buffer a commit accepts, as on the OpenAI wire (100 ms).
    package static let minCommitSamples16k = 1_600
}

/// `semantic_vad.eagerness` on the wire; `auto` behaves as `medium`.
package enum SemanticVADEagerness: String, Equatable, CaseIterable, Sendable {
    case low, medium, high, auto
}

package struct RealtimeEventError: Error, Equatable {
    package var message: String
    package var code: String
    package var param: String?
    package var type = "invalid_request_error"

    package init(_ message: String, code: String, param: String? = nil) {
        self.message = message
        self.code = code
        self.param = param
    }
}

/// The effective `turn_detection` of a session.
package struct RealtimeTurnDetection: Equatable, Sendable {
    package enum Kind: Equatable, Sendable {
        case serverVAD
        case semanticVAD(eagerness: SemanticVADEagerness)
    }

    package var kind = Kind.serverVAD
    /// Silero speech threshold, prefix padding and silence: client-set for
    /// server_vad. semantic_vad ignores the wire fields and keeps the
    /// threshold and padding defaults; `silenceDurationMs` is unused there.
    package var threshold = 0.5
    package var prefixPaddingMs = 300
    package var silenceDurationMs = 500

    package init(kind: Kind = .serverVAD) {
        self.kind = kind
    }

    /// The effective `turn_detection` object.
    package var json: [String: Any] {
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

    /// Parses a wire `turn_detection` value at `param`: nil for JSON null (manual commit).
    package static func parse(
        _ raw: Any,
        param: String,
        vadAvailable: Bool,
        semanticVADAvailable: Bool
    ) -> Result<RealtimeTurnDetection?, RealtimeEventError> {
        if raw is NSNull { return .success(nil) }
        guard let detection = raw as? [String: Any] else {
            return .failure(.init("\(param) must be an object or null.", code: "invalid_type", param: param))
        }
        let parsed: RealtimeTurnDetection
        switch parseObject(detection, param: param) {
        case .success(let value): parsed = value
        case .failure(let error): return .failure(error)
        }
        guard vadAvailable else {
            return .failure(.init(
                "Server VAD is unavailable (Silero VAD is not loaded). Use turn_detection: null and commit manually.",
                code: "turn_detection_unavailable", param: param
            ))
        }
        if case .semanticVAD = parsed.kind, !semanticVADAvailable {
            return .failure(.init(
                "Semantic VAD is unavailable (the Smart Turn model is not loaded). "
                    + "Use turn_detection type 'server_vad' or null.",
                code: "turn_detection_unavailable", param: param
            ))
        }
        return .success(parsed)
    }

    private static func parseObject(_ detection: [String: Any], param: String) -> Result<RealtimeTurnDetection, RealtimeEventError> {
        var parsed = RealtimeTurnDetection()
        switch detection["type"] as? String {
        case "server_vad":
            if let raw = detection["threshold"] {
                guard let threshold = RealtimeJSON.number(raw), (0.0...1.0).contains(threshold) else {
                    return .failure(.init(
                        "turn_detection.threshold must be a number from 0 to 1.",
                        code: "invalid_value", param: param + ".threshold"
                    ))
                }
                parsed.threshold = threshold
            }
            if let raw = detection["prefix_padding_ms"] {
                guard let value = RealtimeJSON.integer(raw), (0...RealtimeLimits.maxPrefixPaddingMs).contains(value) else {
                    return .failure(.init(
                        "turn_detection.prefix_padding_ms must be an integer from 0 to \(RealtimeLimits.maxPrefixPaddingMs).",
                        code: "invalid_value", param: param + ".prefix_padding_ms"
                    ))
                }
                parsed.prefixPaddingMs = value
            }
            if let raw = detection["silence_duration_ms"] {
                guard let value = RealtimeJSON.integer(raw), (0...RealtimeLimits.maxSilenceDurationMs).contains(value) else {
                    return .failure(.init(
                        "turn_detection.silence_duration_ms must be an integer from 0 to \(RealtimeLimits.maxSilenceDurationMs).",
                        code: "invalid_value", param: param + ".silence_duration_ms"
                    ))
                }
                parsed.silenceDurationMs = value
            }
            return .success(parsed)
        case "semantic_vad":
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
}

package enum RealtimeJSON {
    /// JSON numbers only; booleans are rejected.
    package static func number(_ value: Any) -> Double? {
        guard let number = value as? NSNumber, CFGetTypeID(number) != CFBooleanGetTypeID() else { return nil }
        return number.doubleValue
    }

    package static func integer(_ value: Any) -> Int? {
        guard let double = number(value), double == double.rounded(), abs(double) < 1e9 else { return nil }
        return Int(double)
    }
}

/// `session.audio.input.format`: PCM16 mono at 24000 (also when `rate` is absent) or 16000.
package enum RealtimeInputFormat {
    package static func rate(_ raw: Any) -> Result<Int, RealtimeEventError> {
        guard let format = raw as? [String: Any], format["type"] as? String == "audio/pcm" else {
            return .failure(.init(
                "Unsupported audio format. Only {\"type\":\"audio/pcm\",\"rate\":24000} (or 16000) is supported.",
                code: "unsupported_audio_format", param: "session.audio.input.format"
            ))
        }
        guard let raw = format["rate"] else { return .success(24_000) }
        guard let rate = RealtimeJSON.integer(raw), rate == 24_000 || rate == 16_000 else {
            return .failure(.init(
                "Unsupported audio/pcm rate. Supported rates: 24000, 16000.",
                code: "unsupported_audio_format", param: "session.audio.input.format.rate"
            ))
        }
        return .success(rate)
    }
}

/// Server events on the wire.
package enum RealtimeWire {
    package static func randomID() -> String {
        String(UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased().prefix(24))
    }

    /// One server event as JSON text, with `type` and a fresh `event_id`.
    package static func encode(_ type: String, _ fields: [String: Any]) -> String? {
        var event = fields
        event["type"] = type
        event["event_id"] = "event_" + randomID()
        guard let data = try? JSONSerialization.data(withJSONObject: event, options: [.withoutEscapingSlashes]) else {
            return nil
        }
        return String(data: data, encoding: .utf8)
    }

    /// The fields of an `error` event.
    package static func errorFields(_ error: RealtimeEventError, clientEventID: String?) -> [String: Any] {
        var body: [String: Any] = [
            "type": error.type,
            "code": error.code,
            "message": error.message,
            "event_id": clientEventID.map { $0 as Any } ?? NSNull(),
        ]
        body["param"] = error.param.map { $0 as Any } ?? NSNull()
        return ["error": body]
    }

    /// Little-endian PCM16 to float samples in [-1, 1).
    package static func samples(pcm16 data: Data) -> [Float] {
        data.withUnsafeBytes { raw in
            (0 ..< data.count / 2).map { index in
                Float(Int16(littleEndian: raw.loadUnaligned(fromByteOffset: index * 2, as: Int16.self))) / 32768
            }
        }
    }
}

/// Per-connection Silero scoring over whole 36 ms frames, with its own LSTM state.
package protocol RealtimeVoiceActivityScoring: AnyObject {
    /// `frames.count` is a multiple of `SileroVAD.chunkSize`; one probability per frame, nil on failure.
    func score(frames: [Float]) -> [Float?]
}

/// End-of-turn scoring for semantic_vad, shared by all sockets.
package protocol RealtimeTurnCompletionScoring: AnyObject, Sendable {
    /// P(turn complete) for the turn so far: 16 kHz mono PCM from speech start.
    func completionProbability(_ samples: [Float]) throws -> Float
}

extension SmartTurn: RealtimeTurnCompletionScoring {}

package final class SileroRealtimeScorer: RealtimeVoiceActivityScoring {
    private let vad: SileroVAD
    /// Serializes calls into the shared Silero model; each socket keeps its own LSTM state.
    private let lock: NSLock
    private var state = SileroVAD.StreamState()

    package init(vad: SileroVAD, lock: NSLock) {
        self.vad = vad
        self.lock = lock
    }

    package func score(frames: [Float]) -> [Float?] {
        lock.lock()
        defer { lock.unlock() }
        let (activity, next) = vad.processStream(frames, state: state)
        state = next
        return activity.frameProbabilities
    }
}

/// One socket's turn state over 16 kHz audio: Silero frames, prefix padding, and
/// (semantic_vad) the open turn's audio for Smart Turn. Positions are samples on
/// the stream's audio timeline.
package struct RealtimeTurnTracker {
    package enum Event: Equatable {
        /// Speech began at `startSample`, prefix padding included.
        case speechStarted(startSample: Int)
        /// Audio of the open turn, in order, starting with the prefix padding.
        case audio([Float])
        /// The turn ended at `endSample`; its audio is all out. `speechEndSample` is just past the
        /// turn's last speech-like frame, which the silence before the end is measured from.
        case speechStopped(endSample: Int, speechEndSample: Int)
        /// Semantic VAD scored the turn and keeps waiting.
        case turnPending(probability: Float, remainingSilenceSamples: Int, endSample: Int)
        /// Speech resumed after a `turnPending`.
        case turnResumed(atSample: Int)
    }

    private static let frameSamples = RealtimeTurnDetector.frameSamples
    private static let sampleRate = RealtimeTurnDetector.sampleRate

    package private(set) var turnDetection: RealtimeTurnDetection
    private var detector: RealtimeTurnDetector
    /// Sub-frame remainder awaiting the next append.
    private var pending: [Float] = []
    /// Pre-speech audio kept for `prefix_padding_ms`.
    private var ring: [Float] = []
    /// Semantic VAD: the open turn's audio from speech start (prefix padding
    /// included) through the latest frame, trimmed to the scorer's window.
    private var turnAudio: [Float] = []
    /// Samples scored so far: the audio timeline.
    package private(set) var consumedSamples = 0

    package init(_ turnDetection: RealtimeTurnDetection) {
        self.turnDetection = turnDetection
        detector = Self.makeDetector(turnDetection)
    }

    /// Whether a turn is open.
    package var isSpeaking: Bool { detector.active }

    /// New detection settings; the timeline continues, buffered audio is dropped.
    package mutating func reconfigure(_ turnDetection: RealtimeTurnDetection) {
        self.turnDetection = turnDetection
        detector = Self.makeDetector(turnDetection)
        pending.removeAll()
        ring.removeAll()
        turnAudio.removeAll()
    }

    /// A manual commit: the sub-frame remainder, now part of the open turn.
    package mutating func takeRemainder() -> [Float] {
        consumedSamples += pending.count
        defer { pending.removeAll() }
        return pending
    }

    /// The open turn was committed by hand: the next speech starts a new one.
    package mutating func endTurn() {
        detector.reset()
        ring.removeAll()
        turnAudio.removeAll(keepingCapacity: true)
    }

    /// Drops buffered audio and any open turn.
    package mutating func clear() {
        pending.removeAll()
        endTurn()
    }

    private static func makeDetector(_ detection: RealtimeTurnDetection) -> RealtimeTurnDetector {
        switch detection.kind {
        case .serverVAD:
            RealtimeTurnDetector(threshold: detection.threshold, silenceDurationMs: detection.silenceDurationMs)
        case .semanticVAD(let eagerness):
            RealtimeTurnDetector(threshold: detection.threshold, semantic: .forEagerness(eagerness))
        }
    }

    /// Keeps the open turn's audio for Smart Turn, which scores only the last
    /// window; trimming at twice the window keeps the shifts rare.
    private mutating func appendTurnAudio(_ frame: ArraySlice<Float>) {
        turnAudio.append(contentsOf: frame)
        if turnAudio.count > 2 * SmartTurn.windowSampleCount {
            turnAudio.removeFirst(turnAudio.count - SmartTurn.windowSampleCount)
        }
    }

    /// Scores whole frames of `samples` (16 kHz). Semantic VAD calls
    /// `scoreTurn(turnAudio, trailingSilenceSamples)` when a decision is due:
    /// P(complete), or nil when scoring failed.
    package mutating func ingest(
        _ samples: [Float],
        scorer: any RealtimeVoiceActivityScoring,
        scoreTurn: ([Float], Int) -> Float?
    ) -> [Event] {
        pending.append(contentsOf: samples)
        let frameCount = pending.count / Self.frameSamples
        guard frameCount > 0 else { return [] }
        let scored = Array(pending.prefix(frameCount * Self.frameSamples))
        pending.removeFirst(scored.count)
        let probabilities = scorer.score(frames: scored)
        let prefixSamples = turnDetection.prefixPaddingMs * Self.sampleRate / 1_000
        let tracksTurn = if case .semanticVAD = turnDetection.kind { true } else { false }

        var events: [Event] = []
        // Audio for the open turn accumulates here and goes out once per append.
        var outbound: [Float] = []
        func flushOutbound() {
            guard !outbound.isEmpty else { return }
            events.append(.audio(outbound))
            outbound.removeAll(keepingCapacity: true)
        }

        for index in 0 ..< frameCount {
            let frame = scored[(index * Self.frameSamples) ..< ((index + 1) * Self.frameSamples)]
            let frameStart = consumedSamples
            consumedSamples += Self.frameSamples
            let probability = index < probabilities.count ? probabilities[index] : nil
            // A decision scores the turn through this frame.
            if tracksTurn, detector.active { appendTurnAudio(frame) }

            let turnAudio = self.turnAudio
            switch detector.ingest(
                probability: probability, frameEnd: consumedSamples,
                scoreTurn: { scoreTurn(turnAudio, $0) }
            ) {
            case .speechStarted:
                events.append(.speechStarted(startSample: frameStart - ring.count))
                outbound.append(contentsOf: ring)
                outbound.append(contentsOf: frame)
                if tracksTurn {
                    self.turnAudio.removeAll(keepingCapacity: true)
                    appendTurnAudio(ring[...])
                    appendTurnAudio(frame)
                }
                ring.removeAll()
            case .speechStopped:
                outbound.append(contentsOf: frame)
                flushOutbound()
                self.turnAudio.removeAll(keepingCapacity: true)
                events.append(.speechStopped(endSample: consumedSamples, speechEndSample: detector.lastSpeechEnd))
            case .turnPending(let completion, let remainingSilence):
                outbound.append(contentsOf: frame)
                events.append(.turnPending(
                    probability: completion, remainingSilenceSamples: remainingSilence, endSample: consumedSamples
                ))
            case .turnResumed:
                outbound.append(contentsOf: frame)
                events.append(.turnResumed(atSample: frameStart))
            case nil:
                if detector.active {
                    outbound.append(contentsOf: frame)
                } else {
                    ring.append(contentsOf: frame)
                    if ring.count > prefixSamples { ring.removeFirst(ring.count - prefixSamples) }
                }
            }
        }
        flushOutbound()
        return events
    }
}
