import DictationCore
import Foundation
import Testing
@testable import ASRServerSupport
@testable import YuwpRealtimeSupport

// MARK: - Doubles

/// Scripted ASR backend: each feed decodes the next partial, or for `nil` decodes
/// nothing and repeats the last text (audio still short of a chunk); `stop`
/// returns the final text.
private final class FakeRealtimeBackend: RealtimeASRServing, @unchecked Sendable {
    private let lock = NSLock()
    private var partials: [String?]
    private var lastText = ""
    private let finalText: String
    private(set) var created: [(language: String?, systemContext: String?, liveLanguages: [String]?)] = []
    /// What `liveRefusal` answers; nil accepts.
    var liveRefusal: String?
    private(set) var fedSamples: [String: Int] = [:]
    private(set) var stopped: [String] = []
    private(set) var discarded: [String] = []
    private var live: Set<String> = []

    init(partials: [String?] = [], finalText: String = "") {
        self.partials = partials
        self.finalText = finalText
    }

    func liveRefusal(model: String?) -> String? { liveRefusal }

    func createRealtimeItem(language: String?, systemContext: String?, model: String?, liveLanguages: [String]?) -> String? {
        lock.lock(); defer { lock.unlock() }
        let sid = "s\(created.count)"
        created.append((language, systemContext, liveLanguages))
        live.insert(sid)
        return sid
    }

    func feedRealtimeItem(_ sid: String, pcmData: Data) -> RealtimeFeedResult? {
        lock.lock(); defer { lock.unlock() }
        guard live.contains(sid) else { return nil }
        fedSamples[sid, default: 0] += pcmData.count / 2
        guard !partials.isEmpty, let decoded = partials.removeFirst() else {
            return RealtimeFeedResult(text: lastText, decodedChunks: 0)
        }
        lastText = decoded
        return RealtimeFeedResult(text: decoded, decodedChunks: 1)
    }

    func stop(_ sid: String) -> ASRStreamWire.Update? {
        lock.lock(); defer { lock.unlock() }
        guard live.remove(sid) != nil else { return nil }
        stopped.append(sid)
        return ASRStreamWire.Update(
            text: finalText, committedText: finalText, activeText: "",
            updateKind: .final, isFinal: true
        )
    }

    func discard(_ sid: String) -> Bool {
        lock.lock(); defer { lock.unlock() }
        guard live.remove(sid) != nil else { return false }
        discarded.append(sid)
        return true
    }
}

/// Loud frames are speech.
private final class AmplitudeScorer: RealtimeVoiceActivityScoring {
    func score(frames: [Float]) -> [Float?] {
        stride(from: 0, to: frames.count, by: RealtimeTurnDetector.frameSamples).map { start in
            let frame = frames[start ..< start + RealtimeTurnDetector.frameSamples]
            return frame.map(abs).max() ?? 0 > 0.1 ? 0.9 : 0.02
        }
    }
}

/// Scripted Smart Turn: returns `probabilities` in order (the last one repeats);
/// `nil` entries throw. Records the audio of every call.
private final class FakeTurnScorer: RealtimeTurnCompletionScoring, @unchecked Sendable {
    struct Failure: Error {}
    private let lock = NSLock()
    private var probabilities: [Float?]
    private(set) var calls: [[Float]] = []

    init(_ probabilities: [Float?]) {
        self.probabilities = probabilities
    }

    func completionProbability(_ samples: [Float]) throws -> Float {
        lock.lock(); defer { lock.unlock() }
        calls.append(samples)
        let next = probabilities.count > 1 ? probabilities.removeFirst() : probabilities.first ?? nil
        guard let next else { throw Failure() }
        return next
    }
}

private final class EventLog: @unchecked Sendable {
    private let lock = NSLock()
    private var events: [[String: Any]] = []

    func append(_ text: String) {
        guard let object = try? JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any] else { return }
        lock.lock(); events.append(object); lock.unlock()
    }

    var all: [[String: Any]] {
        lock.lock(); defer { lock.unlock() }
        return events
    }

    var types: [String] { all.compactMap { $0["type"] as? String } }

    func first(_ type: String) -> [String: Any]? { all.first { $0["type"] as? String == type } }
    func every(_ type: String) -> [[String: Any]] { all.filter { $0["type"] as? String == type } }
}

private func makeSession(
    backend: FakeRealtimeBackend,
    vad: Bool = true,
    turnScorer: FakeTurnScorer? = FakeTurnScorer([0.9])
) -> (RealtimeTranscriptionSession, EventLog) {
    let log = EventLog()
    let session = RealtimeTranscriptionSession(
        backend: backend,
        scorer: vad ? AmplitudeScorer() : nil,
        turnScorer: turnScorer,
        send: { log.append($0) }
    )
    session.start()
    return (session, log)
}

private func json(_ object: [String: Any]) -> String {
    String(decoding: try! JSONSerialization.data(withJSONObject: object), as: UTF8.self)
}

/// 16 kHz PCM16 append: `ms` of tone (speech) or silence.
private func append(ms: Int, loud: Bool) -> String {
    let count = ms * 16
    var data = Data(count: count * 2)
    data.withUnsafeMutableBytes { raw in
        for index in 0 ..< count {
            let sample: Int16 = loud ? (index % 2 == 0 ? 12_000 : -12_000) : 0
            raw.storeBytes(of: sample.littleEndian, toByteOffset: index * 2, as: Int16.self)
        }
    }
    return json(["type": "input_audio_buffer.append", "audio": data.base64EncodedString()])
}

private func sessionUpdate(turnDetection: Any, prompt: String? = nil, include: Any? = nil) -> String {
    var transcription: [String: Any] = ["model": "local"]
    if let prompt { transcription["prompt"] = prompt }
    var session: [String: Any] = [
        "type": "transcription",
        "audio": ["input": [
            "format": ["type": "audio/pcm", "rate": 16_000],
            "transcription": transcription,
            "turn_detection": turnDetection,
        ]],
    ]
    if let include { session["include"] = include }
    return json(["type": "session.update", "session": session])
}

// MARK: - Session config

@Suite("Realtime session config")
struct RealtimeSessionConfigTests {
    private func apply(
        _ session: [String: Any], vad: Bool = true, semantic: Bool = true
    ) -> Result<RealtimeSessionConfig, RealtimeEventError> {
        RealtimeSessionConfigParser.applying(
            update: ["type": "session.update", "session": session], to: RealtimeSessionConfig(),
            vadAvailable: vad, semanticVADAvailable: semantic
        )
    }

    private func turnDetection(_ detection: [String: Any]) -> [String: Any] {
        ["audio": ["input": ["turn_detection": detection]]]
    }

    @Test func acceptsOppisTranscriptionSessionUpdate() throws {
        let config = try apply([
            "type": "transcription",
            "audio": ["input": [
                "format": ["type": "audio/pcm", "rate": 24_000],
                "transcription": ["model": "r2t2", "prompt": "Vocabulary: Oppi, Yuwp"],
                "turn_detection": ["type": "server_vad", "silence_duration_ms": 700],
            ]],
        ]).get()
        #expect(config.sampleRate == 24_000)
        #expect(config.prompt == "Vocabulary: Oppi, Yuwp")
        #expect(config.model == "r2t2")
        #expect(config.turnDetection?.silenceDurationMs == 700)
        #expect(config.turnDetection?.threshold == 0.5)
    }

    private func transcription(_ fields: [String: Any]) -> [String: Any] {
        ["audio": ["input": ["transcription": fields.merging(["model": "cohere-transcribe-2"]) { $1 }]]]
    }

    @Test func yuwpLiveDefaultsToEnglishAndChineseIsEchoedAndClearedByNull() throws {
        var config = try apply(transcription(["yuwp_live": true])).get()
        #expect(config.liveLanguages == ["en", "zh"])
        config = try apply(transcription(["yuwp_live": true, "yuwp_languages": [" JA ", "en"]])).get()
        #expect(config.liveLanguages == ["ja", "en"])
        let echoed = ((config.sessionJSON(id: "s")["audio"] as? [String: Any])?["input"] as? [String: Any])?["transcription"] as? [String: Any]
        #expect(echoed?["yuwp_live"] as? Bool == true)
        #expect(echoed?["yuwp_languages"] as? [String] == ["ja", "en"])
        let cleared = RealtimeSessionConfigParser.applying(
            update: ["session": ["audio": ["input": ["transcription": NSNull()]]]], to: config,
            vadAvailable: true, semanticVADAvailable: true
        )
        #expect(try cleared.get().liveLanguages == nil)
        #expect(try apply(transcription([:])).get().liveLanguages == nil)
    }

    @Test func rejectsWithoutApplyingAnything() {
        let param = "session.audio.input.turn_detection"
        let liveParam = "session.audio.input.transcription."
        let cases: [([String: Any], String, String?, Bool, Bool)] = [
            (["type": "realtime"], "unsupported_session_type", "session.type", true, true),
            (["audio": ["input": ["format": ["type": "audio/pcmu"]]]], "unsupported_audio_format", nil, true, true),
            (["audio": ["input": ["format": ["type": "audio/pcm", "rate": 44_100]]]], "unsupported_audio_format", nil, true, true),
            (["audio": ["input": ["transcription": ["prompt": "a\u{0}b"]]]], "invalid_prompt", nil, true, true),
            (turnDetection(["type": "server_vad", "threshold": 2]), "invalid_value", param + ".threshold", true, true),
            (turnDetection(["type": "server_vad", "silence_duration_ms": true]), "invalid_value", nil, true, true),
            (turnDetection(["type": "server_vad"]), "turn_detection_unavailable", param, false, true),
            (turnDetection(["type": "vad"]), "invalid_value", param + ".type", true, true),
            (turnDetection(["eagerness": "high"]), "invalid_value", param + ".type", true, true),
            (turnDetection(["type": "semantic_vad", "eagerness": "eager"]), "invalid_value", param + ".eagerness", true, true),
            (turnDetection(["type": "semantic_vad", "eagerness": "HIGH"]), "invalid_value", param + ".eagerness", true, true),
            (turnDetection(["type": "semantic_vad", "eagerness": 2]), "invalid_value", param + ".eagerness", true, true),
            (turnDetection(["type": "semantic_vad", "eagerness": NSNull()]), "invalid_value", param + ".eagerness", true, true),
            // semantic_vad needs Smart Turn, and Silero under it.
            (turnDetection(["type": "semantic_vad"]), "turn_detection_unavailable", param, true, false),
            (turnDetection(["type": "semantic_vad"]), "turn_detection_unavailable", param, false, false),
            (transcription(["yuwp_live": "yes"]), "invalid_type", liveParam + "yuwp_live", true, true),
            (transcription(["yuwp_languages": ["zh"]]), "invalid_value", liveParam + "yuwp_languages", true, true),
            (transcription(["yuwp_live": true, "yuwp_languages": []]), "invalid_value", liveParam + "yuwp_languages", true, true),
            (transcription(["yuwp_live": true, "yuwp_languages": [1]]), "invalid_value", liveParam + "yuwp_languages", true, true),
            (["include": "yuwp.turn_detection.events"], "invalid_type", "session.include", true, true),
            (["include": [1]], "invalid_type", "session.include", true, true),
            (["include": ["item.input_audio_transcription.avg_logprob"]], "invalid_value", "session.include", true, true),
        ]
        for (session, code, expectedParam, vad, semantic) in cases {
            guard case .failure(let error) = apply(session, vad: vad, semantic: semantic) else {
                Issue.record("expected \(code) for \(session)")
                continue
            }
            #expect(error.code == code)
            if let expectedParam { #expect(error.param == expectedParam, "\(session)") }
        }

        // Nothing applies on error: the format change in the same update is dropped too.
        let current = RealtimeSessionConfig()
        let result = RealtimeSessionConfigParser.applying(
            update: ["session": ["audio": ["input": [
                "format": ["type": "audio/pcm", "rate": 16_000],
                "turn_detection": ["type": "semantic_vad", "eagerness": "fast"],
            ]]]],
            to: current, vadAvailable: true, semanticVADAvailable: true
        )
        guard case .failure = result else {
            Issue.record("invalid eagerness must fail the whole update")
            return
        }
    }

    @Test func semanticVADParsesEachEagernessAndDefaultsToAuto() throws {
        for eagerness in SemanticVADEagerness.allCases {
            let config = try apply(turnDetection(["type": "semantic_vad", "eagerness": eagerness.rawValue])).get()
            #expect(config.turnDetection?.kind == .semanticVAD(eagerness: eagerness))
            #expect(config.turnDetection?.json as? [String: String]
                == ["type": "semantic_vad", "eagerness": eagerness.rawValue])
        }
        let defaulted = try apply(turnDetection(["type": "semantic_vad"])).get()
        #expect(defaulted.turnDetection?.kind == .semanticVAD(eagerness: .auto))
        #expect(SemanticTurnPolicy.forEagerness(.auto) == SemanticTurnPolicy.forEagerness(.medium))
    }

    @Test func semanticVADIgnoresServerVADFields() throws {
        let config = try apply(turnDetection([
            "type": "semantic_vad", "eagerness": "high",
            "threshold": 0.9, "prefix_padding_ms": 1_000, "silence_duration_ms": 99_999,
        ])).get()
        #expect(config.turnDetection == .init(kind: .semanticVAD(eagerness: .high)))
        #expect(config.turnDetection?.threshold == 0.5)
        #expect(config.turnDetection?.prefixPaddingMs == 300)
    }

    @Test func includeIsValidatedAndEchoed() throws {
        let events = RealtimeSessionConfig.turnDetectionEventsInclude
        let config = try apply(["include": [events, events]]).get()
        #expect(config.include == [events])
        #expect(config.emitsTurnDetectionEvents)
        #expect(config.sessionJSON(id: "s")["include"] as? [String] == [events])

        let cleared = try RealtimeSessionConfigParser.applying(
            update: ["session": ["include": NSNull()]], to: config, vadAvailable: true, semanticVADAvailable: true
        ).get()
        #expect(!cleared.emitsTurnDetectionEvents)
        #expect(cleared.sessionJSON(id: "s")["include"] is NSNull)
        #expect(try apply(["include": []]).get().sessionJSON(id: "s")["include"] is NSNull)

        let updated = RealtimeSessionConfig.updatedTranscriptsInclude
        let both = try apply(["include": [updated, events]]).get()
        #expect(both.emitsUpdatedTranscripts && both.emitsTurnDetectionEvents)
        #expect(both.sessionJSON(id: "s")["include"] as? [String] == [updated, events])
        #expect(!config.emitsUpdatedTranscripts)
    }

    @Test func openAILogprobsIncludeIsAcceptedNotEchoedAndTheRestApplies() throws {
        let config = try apply([
            "include": ["item.input_audio_transcription.logprobs", RealtimeSessionConfig.turnDetectionEventsInclude],
            "audio": ["input": [
                "format": ["type": "audio/pcm", "rate": 16_000],
                "turn_detection": ["type": "semantic_vad", "eagerness": "low"],
            ]],
        ]).get()
        #expect(config.sampleRate == 16_000)
        #expect(config.turnDetection?.kind == .semanticVAD(eagerness: .low))
        #expect(config.sessionJSON(id: "s")["include"] as? [String] == [RealtimeSessionConfig.turnDetectionEventsInclude])

        let logprobsOnly = try apply(["include": ["item.input_audio_transcription.logprobs"]]).get()
        #expect(logprobsOnly.sessionJSON(id: "s")["include"] is NSNull)
        #expect(!logprobsOnly.emitsTurnDetectionEvents)
    }

    @Test func serverVADEchoKeepsItsFields() throws {
        let config = try apply(turnDetection(["type": "server_vad", "eagerness": "high", "silence_duration_ms": 2_000])).get()
        let echo = config.turnDetection?.json
        #expect(echo?["type"] as? String == "server_vad")
        #expect(echo?["threshold"] as? Double == 0.5)
        #expect(echo?["prefix_padding_ms"] as? Int == 300)
        #expect(echo?["silence_duration_ms"] as? Int == 2_000)
        #expect(echo?["eagerness"] == nil)
    }

    @Test func promptBoundsAndBlankPrompt() throws {
        #expect(try RealtimeSessionConfigParser.validatePrompt("  \n ").get() == nil)
        #expect(try RealtimeSessionConfigParser.validatePrompt("Terms:\n\tOppi").get() == "Terms:\n\tOppi")
        let tooLong = String(repeating: "é", count: RealtimeLimits.maxPromptUTF8Bytes / 2 + 1)
        guard case .failure = RealtimeSessionConfigParser.validatePrompt(tooLong) else {
            Issue.record("prompt over the UTF-8 byte cap must fail")
            return
        }
    }

    @Test func nullTurnDetectionMeansManualCommit() throws {
        let config = try apply(["audio": ["input": ["turn_detection": NSNull()]]]).get()
        #expect(config.turnDetection == nil)
    }
}

// MARK: - Turn detector and resampler

@Suite("Realtime audio")
struct RealtimeAudioTests {
    @Test func turnStartsAtThresholdHoldsThroughHysteresisAndEndsAfterSilence() {
        let frame = RealtimeTurnDetector.frameSamples
        var detector = RealtimeTurnDetector(threshold: 0.5, silenceDurationMs: 100) // 1600 samples ≈ 2.8 frames
        var end = 0
        func step(_ probability: Float?) -> RealtimeTurnDetector.Event? {
            end += frame
            return detector.ingest(probability: probability, frameEnd: end)
        }
        #expect(step(0.49) == nil)
        #expect(step(0.5) == .speechStarted)
        #expect(step(0.4) == nil) // above the 0.35 release: still speech
        #expect(step(0.1) == nil)
        #expect(step(nil) == nil) // failed inference holds the turn, but its time still counts
        #expect(step(0.1) == .speechStopped) // 1728 samples past the last speech frame ≥ 1600
        #expect(!detector.active)
        #expect(step(0.3) == nil)
    }

    @Test func resamplerKeepsToneAndIsChunkInvariant() {
        let input = (0 ..< 24_000).map { Float(sin(2 * Double.pi * 1_000 * Double($0) / 24_000)) * 0.5 }
        var oneShot = PCMResampler24kTo16k()
        let whole = oneShot.process(input)
        var chunked = PCMResampler24kTo16k()
        var pieces: [Float] = []
        var offset = 0
        for size in [1, 7, 480, 2_399, 4_800] where offset < input.count {
            let end = min(input.count, offset + size)
            pieces += chunked.process(Array(input[offset ..< end]))
            offset = end
        }
        pieces += chunked.process(Array(input[offset...]))
        #expect(whole.count == pieces.count)
        #expect(zip(whole, pieces).allSatisfy { abs($0 - $1) < 1e-5 })
        // ~2/3 of the input, minus the filter lookahead.
        #expect(abs(whole.count - 16_000) < 64)
        let steady = whole[200 ..< 15_800]
        let peak = steady.map(abs).max() ?? 0
        #expect(abs(peak - 0.5) < 0.01)
        // Output sample n sits at input time 1.5 n: compare against the ideal 16 kHz tone.
        let error = steady.indices.map { abs(whole[$0] - Float(sin(2 * Double.pi * 1_000 * Double($0) / 16_000)) * 0.5) }
        #expect((error.max() ?? 1) < 0.01)
    }
}

// MARK: - Semantic turn decisions

@Suite("Semantic turn detector")
struct SemanticTurnDetectorTests {
    private static let frame = RealtimeTurnDetector.frameSamples
    /// Gate 6 frames, re-score every 14 frames, maximum on frame 56 (2016 ms).
    /// Required silence = 3456 + 28544·√(1 − P) samples.
    private static let policy = SemanticTurnPolicy(
        gateMs: 216, gamma: 0.5, rescoreIntervalMs: 504, maxSilenceMs: 2_000
    )

    private struct Run {
        /// Trailing silence (ms) when the turn ended; nil if it never did.
        var stopSilenceMs: Int?
        /// Trailing silence (ms) at each Smart Turn call.
        var scoredAtMs: [Int] = []
        var stops = 0
        var events: [RealtimeTurnDetector.Event] = []
    }

    /// Feeds Silero frame probabilities; `scores` answer Smart Turn calls in order
    /// (the last repeats). Silence is counted from the latest speech-like frame.
    private func run(
        _ policy: SemanticTurnPolicy,
        frames: [Float],
        scores: [Float?]
    ) -> Run {
        var detector = RealtimeTurnDetector(threshold: 0.5, semantic: policy)
        var result = Run()
        var remaining = scores
        var end = 0
        for probability in frames {
            end += Self.frame
            let event = detector.ingest(probability: probability, frameEnd: end) { silence in
                result.scoredAtMs.append(silence / 16)
                return remaining.count > 1 ? remaining.removeFirst() : remaining.first ?? nil
            }
            if let event { result.events.append(event) }
            if event == .speechStopped {
                result.stops += 1
                result.stopSilenceMs = silenceMs(frames: frames, endingAt: end)
            }
        }
        return result
    }

    /// Trailing silence at sample `end`: frames since the last one scoring ≥ 0.35.
    private func silenceMs(frames: [Float], endingAt end: Int) -> Int {
        let index = end / Self.frame - 1
        var quiet = 0
        var cursor = index
        while cursor >= 0, frames[cursor] < 0.35 {
            quiet += 1
            cursor -= 1
        }
        return quiet * Self.frame / 16
    }

    private func speech(_ count: Int) -> [Float] { Array(repeating: 0.9, count: count) }
    private func silence(ms: Int) -> [Float] { Array(repeating: 0.02, count: ms * 16 / Self.frame + 1) }
    /// First 36 ms frame boundary at or past `ms` of silence.
    private func onGrid(_ ms: Int) -> Int { (ms * 16 + Self.frame - 1) / Self.frame * Self.frame / 16 }

    @Test func certainTurnEndsOnTheGateFrameForEveryEagerness() {
        let gates: [SemanticVADEagerness: Int] = [.high: 216, .medium: 1_008, .auto: 1_008, .low: 1_008]
        for eagerness in SemanticVADEagerness.allCases {
            let policy = SemanticTurnPolicy.forEagerness(eagerness)
            let result = run(policy, frames: speech(10) + silence(ms: policy.maxSilenceMs + 500), scores: [1])
            #expect(result.scoredAtMs == [gates[eagerness] ?? -1], "\(eagerness)")
            #expect(result.stopSilenceMs == gates[eagerness], "\(eagerness)")
            // Ending on the scoring frame itself sends no pending.
            #expect(result.events == [.speechStarted, .speechStopped], "\(eagerness)")
        }
    }

    @Test func zeroCompletionWaitsForTheEagernessMaximum() {
        let maxima: [SemanticVADEagerness: Int] = [.high: 2_016, .medium: 4_032, .auto: 4_032, .low: 8_028]
        for eagerness in SemanticVADEagerness.allCases {
            let policy = SemanticTurnPolicy.forEagerness(eagerness)
            let result = run(policy, frames: speech(10) + silence(ms: policy.maxSilenceMs + 500), scores: [0])
            #expect(result.stopSilenceMs == maxima[eagerness], "\(eagerness)")
            #expect(result.stops == 1)
            #expect(result.scoredAtMs.first == onGrid(policy.gateMs))
            #expect(result.scoredAtMs.allSatisfy { $0 < policy.maxSilenceMs })
        }
        // low scores once per pause.
        let low = SemanticTurnPolicy.forEagerness(.low)
        #expect(run(low, frames: speech(10) + silence(ms: 9_000), scores: [0]).scoredAtMs == [1_008])
        // OpenAI's eagerness contract: low waits longest, auto is medium.
        let max = { SemanticTurnPolicy.forEagerness($0).maxSilenceMs }
        #expect(max(.low) > max(.medium) && max(.medium) > max(.high))
        #expect(max(.auto) == max(.medium))
    }

    @Test func midCompletionEndsAtTheMappedWait() {
        // P 0.75: 3456 + 28544·0.5 = 17728 samples (1108 ms), first reached on frame 31 (1116 ms).
        let result = run(Self.policy, frames: speech(10) + silence(ms: 3_000), scores: [0.75])
        #expect(result.scoredAtMs == [216, 720])
        #expect(result.stopSilenceMs == 1_116)
        // P 0.4375: 3456 + 28544·0.75 = 24864 samples (1554 ms) → frame 44 (1584 ms).
        #expect(run(Self.policy, frames: speech(10) + silence(ms: 3_000), scores: [0.4375]).stopSilenceMs == 1_584)
    }

    @Test func eachRescoreReplacesTheRequiredSilence() {
        let frames = speech(10) + silence(ms: 3_000)
        // Shortens: 0 at 216 ms (wait the maximum), then 0.75 at 720 ms → 1116 ms.
        #expect(run(Self.policy, frames: frames, scores: [0, 0.75]).stopSilenceMs == 1_116)
        // Shortens below the current silence: ends on the re-scoring frame.
        #expect(run(Self.policy, frames: frames, scores: [0, 1]).stopSilenceMs == 720)
        // Extends: 0.75 at 216 ms (1116 ms), then 0 at 720 ms → the maximum.
        #expect(run(Self.policy, frames: frames, scores: [0.75, 0]).stopSilenceMs == 2_016)
    }

    @Test func withoutRescoringOneScorePerPause() {
        var policy = Self.policy
        policy.rescoreIntervalMs = nil
        let result = run(policy, frames: speech(10) + silence(ms: 3_000), scores: [0, 1])
        #expect(result.scoredAtMs == [216])
        #expect(result.stopSilenceMs == 2_016)
    }

    @Test func failedScoresLeaveTheRequirementAndKeepTheSchedule() {
        let frames = speech(10) + silence(ms: 3_000)
        let failing = run(Self.policy, frames: frames, scores: [nil])
        #expect(failing.scoredAtMs == [216, 720, 1_224, 1_728])
        #expect(failing.stopSilenceMs == 2_016)
        #expect(failing.events == [.speechStarted, .speechStopped])
        // A failure after a score keeps that score's requirement.
        #expect(run(Self.policy, frames: frames, scores: [0.75, nil]).stopSilenceMs == 1_116)
    }

    @Test func resumedSpeechClearsTheRequirementAndTheNextPauseScoresAgain() {
        // P 0.75 at 216 ms needs 1116 ms; the pause is 612 ms, then speech (one
        // keep-alive frame between the release and start thresholds). The next
        // pause's scores fail: a stale requirement would end it at 1116 ms.
        let frames = speech(10) + silence(ms: 600) + [0.4] + speech(5) + silence(ms: 3_000)
        let result = run(Self.policy, frames: frames, scores: [0.75, nil])
        #expect(result.scoredAtMs == [216, 216, 720, 1_224, 1_728])
        #expect(result.stopSilenceMs == 2_016)
        #expect(result.stops == 1)
    }

    @Test func scoresThatKeepWaitingReportPendingWithTheRemainingWait() {
        let frames = speech(5) + silence(ms: 1_300) + speech(3) + silence(ms: 100)
        let result = run(Self.policy, frames: frames, scores: [0, nil, 0.4375])
        #expect(result.events == [
            .speechStarted,
            // Required 32000 samples commits on frame 56 (32256): 32256 − 216·16
            .turnPending(probability: 0, remainingSilenceSamples: 28_800),
            // The 720 ms score failed: no pending. Required 24864 commits on frame 44 (25344): 25344 − 1224·16
            .turnPending(probability: 0.4375, remainingSilenceSamples: 5_760),
            .turnResumed,
        ])
    }
}

// MARK: - Stable delta text

@Suite("Realtime stable text")
struct RealtimeStableTextTests {
    @Test func holdsBackTheLastWordAndAnythingTwoPartialsDisagreeOn() {
        // First partial: nothing agreed yet.
        #expect(RealtimeStableText.prefix(previous: "", current: "Hello there") == "")
        // A rewritten last word stays out.
        #expect(
            RealtimeStableText.prefix(previous: "I want to check where my life", current: "I want to check where my live")
                == "I want to check where my"
        )
        // Even a stable last word waits for the next one: a pause period can still go.
        #expect(RealtimeStableText.prefix(previous: "Hello world.", current: "Hello world.") == "Hello")
        #expect(RealtimeStableText.prefix(previous: "Okay, can", current: "Okay, can you") == "Okay, can")
    }

    @Test func singleWordStartsInTheWrongScriptNeverStream() {
        #expect(RealtimeStableText.prefix(previous: "\u{C774}\u{C81C}", current: "\u{C774}\u{C81C}") == "")
        #expect(RealtimeStableText.prefix(previous: "\u{0E2D}\u{0E22}\u{0E32}\u{0E01}", current: "\u{0E2D}\u{0E22}\u{0E32}\u{0E01}\u{0E17}") == "")
    }

    @Test func chineseStreamsPerCharacterWithTheLastHeldBack() {
        #expect(RealtimeStableText.prefix(previous: "\u{4F60}\u{597D}\u{4E16}\u{754C}", current: "\u{4F60}\u{597D}\u{4E16}\u{754C}")
            == "\u{4F60}\u{597D}\u{4E16}")
        #expect(RealtimeStableText.prefix(previous: "\u{4F60}\u{597D}", current: "\u{4F60}\u{597D}\u{4E16}")
            == "\u{4F60}\u{597D}")
    }
}

// MARK: - Endpoint

@Suite("Realtime endpoint")
struct RealtimeEndpointTests {
    private let upgrade: [String: String] = [
        "upgrade": "websocket",
        "connection": "Upgrade",
        "sec-websocket-version": "13",
        "sec-websocket-key": "AAAAAAAAAAAAAAAAAAAAAA==",
    ]

    private func classify(_ path: String, headers: [String: String]) -> RealtimeEndpoint.Classification {
        RealtimeEndpoint.classifyTranscription(HTTPRequest(method: "GET", path: path, headers: headers, body: Data()))
    }

    private func rejection(_ classification: RealtimeEndpoint.Classification) -> RealtimeEndpoint.Rejection? {
        if case .reject(let response) = classification { return response }
        return nil
    }

    @Test func malformedQueryIsRejectedWithoutTrapping() {
        #expect(rejection(classify("/v1/realtime?intent=%zz", headers: upgrade))?.status == 400)
        #expect(rejection(classify("/v1/realtime?intent=conversation", headers: upgrade))?.status == 400)
        guard case .upgrade = classify("/v1/realtime?model=a|b&intent=transcription", headers: upgrade) else {
            Issue.record("a valid upgrade with an odd but decodable query must upgrade")
            return
        }
    }

    @Test func upgradeRequiredNamesTheProtocolAndVersion() {
        let plain = rejection(classify("/v1/realtime", headers: [:]))
        #expect(plain?.status == 426)
        #expect(plain?.headers.contains { $0.name == "Upgrade" && $0.value == "websocket" } == true)

        var oldVersion = upgrade
        oldVersion["sec-websocket-version"] = "8"
        let version = rejection(classify("/v1/realtime", headers: oldVersion))
        #expect(version?.status == 426)
        #expect(version?.headers.contains { $0.name == "Sec-WebSocket-Version" && $0.value == "13" } == true)
    }
}

// MARK: - Session events

@Suite("Realtime transcription session")
struct RealtimeTranscriptionSessionTests {
    @Test func serverVADCutsAnItemAndStreamsOnlyStableDeltas() {
        // Live shapes, one entry per feed: a feed that decodes nothing repeats the
        // last text (nil), rollback rewrites an earlier word ("chuck" -> "check"),
        // and a pause period sits on the last word.
        let backend = FakeRealtimeBackend(
            partials: ["I", "I want to chuck where", nil, "I want to check where my", "I want to check where my live."],
            finalText: "I want to check where my live voice."
        )
        let (session, log) = makeSession(backend: backend)
        session.handle(text: sessionUpdate(
            turnDetection: ["type": "server_vad", "silence_duration_ms": 200, "prefix_padding_ms": 100],
            prompt: "Vocabulary: Oppi"
        ))
        session.handle(text: append(ms: 300, loud: false))
        for _ in 0 ..< 4 { session.handle(text: append(ms: 100, loud: true)) }
        session.handle(text: append(ms: 400, loud: false))
        session.waitUntilIdle()

        #expect(log.types.filter { $0.hasPrefix("input_audio_buffer") || $0.contains("transcription.completed") } == [
            "input_audio_buffer.speech_started",
            "input_audio_buffer.speech_stopped",
            "input_audio_buffer.committed",
            "conversation.item.input_audio_transcription.completed",
        ])
        let started = log.first("input_audio_buffer.speech_started")
        let itemID = started?["item_id"] as? String
        #expect(itemID != nil)
        // Speech began at 300 ms; the item starts `prefix_padding_ms` earlier on 36 ms frames.
        let startMs = started?["audio_start_ms"] as? Int ?? -1
        #expect((180 ... 300).contains(startMs))
        #expect(log.first("input_audio_buffer.committed")?["item_id"] as? String == itemID)

        // Nothing that later changes is ever sent, so the streamed text never
        // freezes on a revision and adds up to the final transcript.
        let deltas = log.every("conversation.item.input_audio_transcription.delta").compactMap { $0["delta"] as? String }
        #expect(deltas == ["I", " want to", " check where my", " live voice."])
        #expect(log.every("conversation.item.input_audio_transcription.updated").isEmpty)
        let completed = log.first("conversation.item.input_audio_transcription.completed")
        #expect(completed?["transcript"] as? String == "I want to check where my live voice.")
        #expect(completed?["item_id"] as? String == itemID)

        #expect(backend.created.count == 1)
        #expect(backend.created.first?.systemContext == "Vocabulary: Oppi")
        // Without yuwp_live the item runs on the live role.
        #expect(backend.created.first?.liveLanguages == nil)
        #expect(backend.stopped == ["s0"])
        // Item audio: 100 ms padding (rounded to frames) + speech + trailing silence up to the cut.
        let fed = backend.fedSamples["s0"] ?? 0
        #expect(fed >= 16 * (400 + 200) && fed <= 16 * (400 + 400 + 100))
    }

    /// A caption shows the newest word as it is heard; deltas hold it back until the next one.
    @Test func optedInUpdatedTranscriptsCarryTheWholePartialWithItsNewestWord() {
        let backend = FakeRealtimeBackend(
            partials: ["What", "What is the", nil, "What is the capital of", "What is the capital of Italy"],
            finalText: "What is the capital of Italy?"
        )
        let (session, log) = makeSession(backend: backend)
        session.handle(text: sessionUpdate(
            turnDetection: NSNull(), include: [RealtimeSessionConfig.updatedTranscriptsInclude]
        ))
        for _ in 0 ..< 5 { session.handle(text: append(ms: 100, loud: true)) }
        session.waitUntilIdle()

        let updated = log.every("conversation.item.input_audio_transcription.updated")
        #expect(updated.compactMap { $0["transcript"] as? String } == [
            "What", "What is the", "What is the capital of", "What is the capital of Italy",
        ])
        let deltas = log.every("conversation.item.input_audio_transcription.delta").compactMap { $0["delta"] as? String }
        #expect(deltas.joined() == "What is the capital of")

        session.handle(text: json(["type": "input_audio_buffer.commit"]))
        session.waitUntilIdle()
        let itemID = log.first("input_audio_buffer.committed")?["item_id"] as? String
        #expect(itemID != nil)
        #expect(updated.allSatisfy { $0["item_id"] as? String == itemID })
        #expect(log.first("conversation.item.input_audio_transcription.completed")?["transcript"] as? String
            == "What is the capital of Italy?")
    }

    @Test func manualCommitNeedsAudioThenCompletesAndChainsItems() {
        let backend = FakeRealtimeBackend(partials: [], finalText: "One.")
        let (session, log) = makeSession(backend: backend)
        session.handle(text: sessionUpdate(turnDetection: NSNull()))
        session.handle(text: json(["type": "input_audio_buffer.commit", "event_id": "c1"]))
        let error = log.first("error")?["error"] as? [String: Any]
        #expect(error?["code"] as? String == "input_audio_buffer_commit_empty")
        #expect(error?["event_id"] as? String == "c1")

        session.handle(text: append(ms: 200, loud: true))
        session.handle(text: json(["type": "input_audio_buffer.commit"]))
        session.handle(text: append(ms: 200, loud: false))
        session.handle(text: json(["type": "input_audio_buffer.commit"]))
        session.waitUntilIdle()

        let commits = log.every("input_audio_buffer.committed")
        #expect(commits.count == 2)
        #expect(commits[0]["previous_item_id"] is NSNull)
        #expect(commits[1]["previous_item_id"] as? String == commits[0]["item_id"] as? String)
        #expect(log.every("conversation.item.input_audio_transcription.completed").count == 2)
        #expect(log.first("input_audio_buffer.speech_started") == nil)
        #expect(backend.stopped == ["s0", "s1"])
    }

    @Test func clearDropsTheOpenItem() {
        let backend = FakeRealtimeBackend(finalText: "unused")
        let (session, log) = makeSession(backend: backend)
        session.handle(text: sessionUpdate(turnDetection: NSNull()))
        session.handle(text: append(ms: 300, loud: true))
        session.waitUntilIdle()
        session.handle(text: json(["type": "input_audio_buffer.clear"]))
        session.handle(text: json(["type": "input_audio_buffer.commit"]))
        session.waitUntilIdle()

        #expect(log.first("input_audio_buffer.cleared") != nil)
        #expect((log.first("error")?["error"] as? [String: Any])?["code"] as? String == "input_audio_buffer_commit_empty")
        #expect(backend.discarded == ["s0"])
        #expect(backend.stopped.isEmpty)
    }

    @Test func malformedEventsGetErrorsAndTheSessionContinues() {
        let backend = FakeRealtimeBackend()
        let (session, log) = makeSession(backend: backend)
        session.handle(text: "{not json")
        session.handle(text: json(["type": "response.create", "event_id": "e2"]))
        session.handle(text: json(["type": "input_audio_buffer.append", "audio": "@@@"]))
        session.handle(text: json(["type": "session.update", "session": ["type": "realtime"]]))
        session.handle(binary: Data())
        let codes = log.every("error").compactMap { ($0["error"] as? [String: Any])?["code"] as? String }
        #expect(codes == ["invalid_json", "unknown_event", "invalid_value", "unsupported_session_type", "invalid_frame"])
        #expect((log.every("error")[1]["error"] as? [String: Any])?["event_id"] as? String == "e2")

        session.handle(text: sessionUpdate(turnDetection: NSNull()))
        #expect(log.types.last == "session.updated")
    }

    @Test func closeMidUtteranceDiscardsTheItemAndGoesQuiet() {
        let backend = FakeRealtimeBackend(partials: ["Hi"], finalText: "never")
        let (session, log) = makeSession(backend: backend)
        session.handle(text: sessionUpdate(turnDetection: ["type": "server_vad"]))
        session.handle(text: append(ms: 300, loud: true))
        session.waitUntilIdle()
        #expect(log.first("input_audio_buffer.speech_started") != nil)
        let before = log.all.count

        session.close()
        session.handle(text: append(ms: 1_000, loud: false))
        session.waitUntilIdle()

        #expect(backend.discarded == ["s0"])
        #expect(backend.stopped.isEmpty)
        #expect(log.all.count == before)
    }

    @Test func formatChangeIsRefusedWhileAnItemIsOpen() {
        let backend = FakeRealtimeBackend()
        let (session, log) = makeSession(backend: backend)
        session.handle(text: sessionUpdate(turnDetection: NSNull()))
        session.handle(text: append(ms: 100, loud: true))
        session.handle(text: sessionUpdate(turnDetection: ["type": "server_vad"]))
        #expect((log.first("error")?["error"] as? [String: Any])?["code"] as? String == "session_busy")
    }

    private func liveUpdate(languages: [String]? = nil) -> String {
        var transcription: [String: Any] = ["model": "cohere-transcribe-2", "yuwp_live": true]
        if let languages { transcription["yuwp_languages"] = languages }
        return json(["type": "session.update", "session": ["audio": ["input": [
            "format": ["type": "audio/pcm", "rate": 16_000], "transcription": transcription, "turn_detection": NSNull(),
        ]]]])
    }

    @Test func yuwpLiveItemsRunOnTheNamedModelInTheSessionsLanguages() {
        let backend = FakeRealtimeBackend(finalText: "你好")
        let (session, log) = makeSession(backend: backend)
        session.handle(text: liveUpdate(languages: ["zh", "en"]))
        session.handle(text: append(ms: 200, loud: true))
        session.handle(text: json(["type": "input_audio_buffer.commit"]))
        session.waitUntilIdle()
        #expect(log.every("error").isEmpty)
        #expect(backend.created.map(\.liveLanguages) == [["zh", "en"]])
    }

    @Test func yuwpLiveIsRefusedWhenTheModelCannotRunLiveAndNothingApplies() {
        let backend = FakeRealtimeBackend()
        backend.liveRefusal = "cohere-transcribe-2 is not loaded on this server."
        let (session, log) = makeSession(backend: backend)
        session.handle(text: liveUpdate())
        let error = log.first("error")?["error"] as? [String: Any]
        #expect(error?["code"] as? String == "invalid_value")
        #expect(error?["param"] as? String == "session.audio.input.transcription.model")
        #expect(log.every("session.updated").isEmpty)
        // The session keeps its live role.
        session.handle(text: sessionUpdate(turnDetection: NSNull()))
        session.handle(text: append(ms: 200, loud: true))
        session.handle(text: json(["type": "input_audio_buffer.commit"]))
        session.waitUntilIdle()
        #expect(backend.created.map(\.liveLanguages) == [nil])
    }
}

// MARK: - Semantic VAD sessions

@Suite("Realtime semantic VAD session")
struct RealtimeSemanticVADSessionTests {
    private static let frameMs = RealtimeTurnDetector.frameSamples / 16

    /// First 36 ms frame boundary at or past `ms`.
    private func onGrid(_ ms: Int) -> Int { (ms + Self.frameMs - 1) / Self.frameMs * Self.frameMs }

    /// 500 ms silence, 400 ms speech (ends at 900 ms, on a frame boundary), then `trailingMs` of silence.
    private func runTurn(
        _ turnDetection: [String: Any],
        scorer: FakeTurnScorer,
        trailingMs: Int = 3_000
    ) -> (EventLog, FakeRealtimeBackend) {
        let backend = FakeRealtimeBackend(finalText: "Done.")
        let (session, log) = makeSession(backend: backend, turnScorer: scorer)
        session.handle(text: sessionUpdate(turnDetection: turnDetection))
        session.handle(text: append(ms: 500, loud: false))
        session.handle(text: append(ms: 400, loud: true))
        session.handle(text: append(ms: trailingMs, loud: false))
        session.waitUntilIdle()
        return (log, backend)
    }

    private func audioEndMs(_ log: EventLog) -> Int? {
        log.first("input_audio_buffer.speech_stopped")?["audio_end_ms"] as? Int
    }

    @Test func completeTurnCommitsAtTheGateExactlyAsServerVADWould() throws {
        let gateMs = SemanticTurnPolicy.forEagerness(.high).gateMs
        let scorer = FakeTurnScorer([1])
        let (semantic, semanticBackend) = runTurn(["type": "semantic_vad", "eagerness": "high"], scorer: scorer)
        let (server, serverBackend) = runTurn(
            ["type": "server_vad", "silence_duration_ms": gateMs, "prefix_padding_ms": 300],
            scorer: FakeTurnScorer([0.1])
        )

        let flow = [
            "input_audio_buffer.speech_started", "input_audio_buffer.speech_stopped",
            "input_audio_buffer.committed", "conversation.item.input_audio_transcription.completed",
        ]
        #expect(semantic.types.filter(flow.contains) == flow)
        #expect(audioEndMs(semantic) == 900 + onGrid(gateMs))
        #expect(audioEndMs(semantic) == audioEndMs(server))
        #expect(semantic.first("input_audio_buffer.speech_started")?["audio_start_ms"] as? Int
            == server.first("input_audio_buffer.speech_started")?["audio_start_ms"] as? Int)
        #expect(semanticBackend.fedSamples == serverBackend.fedSamples)

        // Smart Turn scored exactly the committed item's audio: 300 ms padding first.
        #expect(scorer.calls.count == 1)
        let scored = try #require(scorer.calls.first)
        #expect(scored.count == semanticBackend.fedSamples["s0"])
        #expect(scored.prefix(4_800).allSatisfy { $0 == 0 })
        #expect(scored.contains { $0 != 0 })
    }

    @Test func incompleteTurnWaitsForTheEagernessMaximum() {
        for eagerness in ["high", "medium"] {
            let maxMs = SemanticTurnPolicy.forEagerness(SemanticVADEagerness(rawValue: eagerness) ?? .auto).maxSilenceMs
            let scorer = FakeTurnScorer([0])
            let (log, backend) = runTurn(
                ["type": "semantic_vad", "eagerness": eagerness], scorer: scorer, trailingMs: maxMs + 500
            )
            #expect(audioEndMs(log) == 900 + onGrid(maxMs), "\(eagerness)")
            #expect(log.every("input_audio_buffer.committed").count == 1)
            // Turn events are opt-in.
            #expect(!log.types.contains { $0.hasPrefix("input_audio_buffer.turn_") })
            #expect(backend.stopped == ["s0"])
            // Each re-score sees the whole turn so far, trailing silence included.
            #expect(scorer.calls.count > 1)
            #expect(zip(scorer.calls, scorer.calls.dropFirst()).allSatisfy { $1.count > $0.count && $1.starts(with: $0) })
        }
    }

    @Test func scorerFailureFallsThroughToTheMaximumAndKeepsTheAudio() {
        let maxMs = SemanticTurnPolicy.forEagerness(.high).maxSilenceMs
        let (log, backend) = runTurn(["type": "semantic_vad", "eagerness": "high"], scorer: FakeTurnScorer([nil]))
        #expect(audioEndMs(log) == 900 + onGrid(maxMs))
        #expect(log.first("conversation.item.input_audio_transcription.completed")?["transcript"] as? String == "Done.")
        // The item still gets every sample from padding start to the forced cut.
        let startMs = log.first("input_audio_buffer.speech_started")?["audio_start_ms"] as? Int ?? 0
        #expect(backend.fedSamples["s0"] == 16 * ((audioEndMs(log) ?? 0) - startMs))
    }

    @Test func resumedSpeechContinuesTheTurnAndRescoresAllOfIt() throws {
        let scorer = FakeTurnScorer([0, 1])
        let backend = FakeRealtimeBackend(finalText: "One turn.")
        let (session, log) = makeSession(backend: backend, turnScorer: scorer)
        session.handle(text: sessionUpdate(turnDetection: ["type": "semantic_vad", "eagerness": "high"]))
        session.handle(text: append(ms: 500, loud: false))
        session.handle(text: append(ms: 400, loud: true))
        session.handle(text: append(ms: 400, loud: false)) // thinking pause: scored incomplete
        session.handle(text: append(ms: 400, loud: true))
        session.handle(text: append(ms: 1_000, loud: false))
        session.waitUntilIdle()

        #expect(log.every("input_audio_buffer.speech_started").count == 1)
        #expect(log.every("input_audio_buffer.committed").count == 1)
        #expect(scorer.calls.count == 2)
        let first = try #require(scorer.calls.first)
        let second = try #require(scorer.calls.last)
        #expect(second.starts(with: first))
        #expect(second.count == backend.fedSamples["s0"])
        // The second pause starts its own gate: speech ended in the frame ending at onGrid(1700).
        #expect(audioEndMs(log) == onGrid(1_700) + onGrid(SemanticTurnPolicy.forEagerness(.high).gateMs))
    }

    @Test func optedInPendingTurnReportsEachScoreThenCommitsAtTheMappedWait() throws {
        let policy = SemanticTurnPolicy.forEagerness(.high)
        let backend = FakeRealtimeBackend(finalText: "So I was thinking")
        // high: P 0.4375 needs 3456 + 28544·0.75 = 24864 samples (1554 ms), reached at 1584 ms.
        let (session, log) = makeSession(backend: backend, turnScorer: FakeTurnScorer([0.4375]))
        session.handle(text: sessionUpdate(
            turnDetection: ["type": "semantic_vad", "eagerness": "high"],
            include: [RealtimeSessionConfig.turnDetectionEventsInclude]
        ))
        session.handle(text: append(ms: 500, loud: false))
        session.handle(text: append(ms: 400, loud: true))
        session.handle(text: append(ms: policy.maxSilenceMs + 500, loud: false))
        session.waitUntilIdle()

        let itemID = log.first("input_audio_buffer.speech_started")?["item_id"] as? String
        let pendings = log.every("input_audio_buffer.turn_pending")
        // The gate score and both re-scores before the commit (216, 720, 1224 ms of silence).
        #expect(pendings.compactMap { $0["audio_end_ms"] as? Int } == [900 + 216, 900 + 720, 900 + 1_224])
        #expect(pendings.compactMap { $0["max_wait_ms"] as? Int } == [1_584 - 216, 1_584 - 720, 1_584 - 1_224])
        #expect(pendings.allSatisfy { $0["item_id"] as? String == itemID })
        #expect(pendings.allSatisfy { $0["probability"] as? Double == 0.438 })
        #expect(log.types.filter { $0.hasPrefix("input_audio_buffer.") }.suffix(2)
            == ["input_audio_buffer.speech_stopped", "input_audio_buffer.committed"])
        #expect(audioEndMs(log) == 900 + 1_584)
        #expect(1_584 < policy.maxSilenceMs)
        #expect(log.first("input_audio_buffer.turn_resumed") == nil)
    }

    @Test func manualCommitDuringAPendingTurnSendsOnlyCommitted() {
        let backend = FakeRealtimeBackend(finalText: "Wait.")
        let (session, log) = makeSession(backend: backend, turnScorer: FakeTurnScorer([0]))
        session.handle(text: sessionUpdate(
            turnDetection: ["type": "semantic_vad", "eagerness": "high"],
            include: [RealtimeSessionConfig.turnDetectionEventsInclude]
        ))
        session.handle(text: append(ms: 500, loud: false))
        session.handle(text: append(ms: 400, loud: true))
        session.handle(text: append(ms: 400, loud: false))
        session.handle(text: json(["type": "input_audio_buffer.commit"]))
        session.handle(text: append(ms: 5_000, loud: false))
        session.waitUntilIdle()

        #expect(log.types.filter { $0.hasPrefix("input_audio_buffer.") } == [
            "input_audio_buffer.speech_started",
            "input_audio_buffer.turn_pending",
            "input_audio_buffer.committed",
        ])
        #expect(backend.stopped == ["s0"])
    }

    @Test func optedInResumedSpeechEndsThePendingState() {
        let backend = FakeRealtimeBackend(finalText: "One turn.")
        let (session, log) = makeSession(backend: backend, turnScorer: FakeTurnScorer([0, 1]))
        session.handle(text: sessionUpdate(
            turnDetection: ["type": "semantic_vad", "eagerness": "high"],
            include: [RealtimeSessionConfig.turnDetectionEventsInclude]
        ))
        session.handle(text: append(ms: 500, loud: false))
        session.handle(text: append(ms: 400, loud: true))
        session.handle(text: append(ms: 400, loud: false))
        session.handle(text: append(ms: 400, loud: true))
        session.handle(text: append(ms: 1_000, loud: false))
        session.waitUntilIdle()

        #expect(log.types.filter { $0.hasPrefix("input_audio_buffer.") } == [
            "input_audio_buffer.speech_started",
            "input_audio_buffer.turn_pending",
            "input_audio_buffer.turn_resumed",
            "input_audio_buffer.speech_stopped",
            "input_audio_buffer.committed",
        ])
        let resumed = log.first("input_audio_buffer.turn_resumed")
        #expect(resumed?["item_id"] as? String == log.first("input_audio_buffer.committed")?["item_id"] as? String)
        // Speech came back at 1300 ms, inside the frame starting one frame before onGrid(1300).
        #expect(resumed?["audio_ms"] as? Int == onGrid(1_300) - Self.frameMs)
    }

    @Test func sessionUpdateEchoesSemanticVADAndRefusesItWithoutSmartTurn() {
        let (session, log) = makeSession(backend: FakeRealtimeBackend())
        session.handle(text: sessionUpdate(turnDetection: [
            "type": "semantic_vad", "eagerness": "high", "silence_duration_ms": 2_000,
        ]))
        let echo = (((log.first("session.updated")?["session"] as? [String: Any])?["audio"] as? [String: Any])?["input"]
            as? [String: Any])?["turn_detection"] as? [String: String]
        #expect(echo == ["type": "semantic_vad", "eagerness": "high"])

        let (bare, bareLog) = makeSession(backend: FakeRealtimeBackend(), turnScorer: nil)
        bare.handle(text: sessionUpdate(turnDetection: ["type": "semantic_vad"]))
        let error = bareLog.first("error")?["error"] as? [String: Any]
        #expect(error?["code"] as? String == "turn_detection_unavailable")
        #expect(error?["param"] as? String == "session.audio.input.turn_detection")
        #expect(bareLog.first("session.updated") == nil)
        // server_vad still works without Smart Turn.
        bare.handle(text: sessionUpdate(turnDetection: ["type": "server_vad"]))
        #expect(bareLog.types.last == "session.updated")
    }
}
