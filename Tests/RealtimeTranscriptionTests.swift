import Foundation
import Testing
@testable import ASRServerSupport

// MARK: - Doubles

/// Scripted ASR backend: each feed decodes the next partial, or for `nil` decodes
/// nothing and repeats the last text (audio still short of a chunk); `stop`
/// returns the final text.
private final class FakeRealtimeBackend: RealtimeASRServing, @unchecked Sendable {
    private let lock = NSLock()
    private var partials: [String?]
    private var lastText = ""
    private let finalText: String
    private(set) var created: [(language: String?, systemContext: String?)] = []
    private(set) var fedSamples: [String: Int] = [:]
    private(set) var stopped: [String] = []
    private(set) var discarded: [String] = []
    private var live: Set<String> = []

    init(partials: [String?] = [], finalText: String = "") {
        self.partials = partials
        self.finalText = finalText
    }

    func createRealtimeItem(language: String?, systemContext: String?) -> String {
        lock.lock(); defer { lock.unlock() }
        let sid = "s\(created.count)"
        created.append((language, systemContext))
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

    func stop(_ sid: String) -> [String: Any]? {
        lock.lock(); defer { lock.unlock() }
        guard live.remove(sid) != nil else { return nil }
        stopped.append(sid)
        return ["text": finalText]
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
    vad: Bool = true
) -> (RealtimeTranscriptionSession, EventLog) {
    let log = EventLog()
    let session = RealtimeTranscriptionSession(
        backend: backend,
        scorer: vad ? AmplitudeScorer() : nil,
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

private func sessionUpdate(turnDetection: Any, prompt: String? = nil) -> String {
    var transcription: [String: Any] = ["model": "local"]
    if let prompt { transcription["prompt"] = prompt }
    return json([
        "type": "session.update",
        "session": [
            "type": "transcription",
            "audio": ["input": [
                "format": ["type": "audio/pcm", "rate": 16_000],
                "transcription": transcription,
                "turn_detection": turnDetection,
            ]],
        ],
    ])
}

// MARK: - Session config

@Suite("Realtime session config")
struct RealtimeSessionConfigTests {
    private func apply(_ session: [String: Any], vad: Bool = true) -> Result<RealtimeSessionConfig, RealtimeEventError> {
        RealtimeSessionConfigParser.applying(
            update: ["type": "session.update", "session": session], to: RealtimeSessionConfig(), vadAvailable: vad
        )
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

    @Test func rejectsWithoutApplyingAnything() {
        let cases: [([String: Any], String, Bool)] = [
            (["type": "realtime"], "unsupported_session_type", true),
            (["audio": ["input": ["format": ["type": "audio/pcmu"]]]], "unsupported_audio_format", true),
            (["audio": ["input": ["format": ["type": "audio/pcm", "rate": 44_100]]]], "unsupported_audio_format", true),
            (["audio": ["input": ["transcription": ["prompt": "a\u{0}b"]]]], "invalid_prompt", true),
            (["audio": ["input": ["turn_detection": ["type": "server_vad", "threshold": 2]]]], "invalid_value", true),
            (["audio": ["input": ["turn_detection": ["type": "server_vad", "silence_duration_ms": true]]]], "invalid_value", true),
            (["audio": ["input": ["turn_detection": ["type": "server_vad"]]]], "turn_detection_unavailable", false),
        ]
        for (session, code, vad) in cases {
            guard case .failure(let error) = apply(session, vad: vad) else {
                Issue.record("expected \(code) for \(session)")
                continue
            }
            #expect(error.code == code)
        }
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
        RealtimeEndpoint.classify(HTTPRequest(method: "GET", path: path, headers: headers, body: Data()))
    }

    private func rejection(_ classification: RealtimeEndpoint.Classification) -> HTTPResponse? {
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
        let completed = log.first("conversation.item.input_audio_transcription.completed")
        #expect(completed?["transcript"] as? String == "I want to check where my live voice.")
        #expect(completed?["item_id"] as? String == itemID)

        #expect(backend.created.count == 1)
        #expect(backend.created.first?.systemContext == "Vocabulary: Oppi")
        #expect(backend.stopped == ["s0"])
        // Item audio: 100 ms padding (rounded to frames) + speech + trailing silence up to the cut.
        let fed = backend.fedSamples["s0"] ?? 0
        #expect(fed >= 16 * (400 + 200) && fed <= 16 * (400 + 400 + 100))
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
        session.handleBinary()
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
}
