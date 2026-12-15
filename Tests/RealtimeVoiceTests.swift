@testable import FishRealtime
import Foundation
import Testing
@testable import yuwp_tts
import YuwpHTTPServerSupport
import YuwpRealtimeSupport

// MARK: - Prompt and replies

@Suite("Realtime1 conversation prompt")
struct Realtime1PromptTests {
    private static var delegateTool: [String: Any] { [
        "type": "function", "name": "delegate_to_pi", "description": "Pass it.",
        "parameters": [
            "type": "object", "properties": ["request": ["type": "string"]], "required": ["request"],
        ] as [String: Any],
    ] }

    private static func system() throws -> String? {
        let config = try RealtimeVoiceConfig.applying(
            update: ["type": "session.update", "session": ["instructions": "Be brief.", "tools": [delegateTool]]],
            to: RealtimeVoiceConfig(), semanticVADAvailable: false, voiceExists: { _ in true }
        ).get()
        return Realtime1Prompt.system(instructions: config.instructions, tools: config.tools.map(\.promptJSON))
    }

    private static let call = Realtime1ToolCall(name: "delegate_to_pi", parameters: [.init(name: "request", value: "x")])

    /// Expected text is the reference chat template (`chat_template.jinja`, rendered with jinja2
    /// and `tojson` = `json.dumps(ensure_ascii=False)`) for the same messages.
    @Test func toolTurnKeepsReasoningUntilTheNextUserQueryDropsIt() throws {
        let system = try Self.system()
        var messages: [Realtime1Message] = [
            .user("check"),
            .assistant(.init(reasoning: "r", content: "", toolCalls: [Self.call])),
            .tool("ok"),
            .tool("ok2"),
        ]
        let toolsBlock = "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
            + "{\"type\": \"function\", \"function\": {\"name\": \"delegate_to_pi\", \"description\": \"Pass it.\", "
            + "\"parameters\": {\"properties\": {\"request\": {\"type\": \"string\"}}, \"required\": [\"request\"], \"type\": \"object\"}}}"
            + Realtime1Prompt.toolsFooter + "\n\nBe brief.<|im_end|>\n"
        let toolCall = "<tool_call>\n<function=delegate_to_pi>\n<parameter=request>\nx\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
        let toolResponses = "<|im_start|>user\n<tool_response>\nok\n</tool_response>\n<tool_response>\nok2\n</tool_response><|im_end|>\n"
        #expect(Realtime1Prompt.render(system: system, messages: messages)
            == toolsBlock + "<|im_start|>user\ncheck<|im_end|>\n<|im_start|>assistant\n<think>\nr\n</think>\n\n" + toolCall
            + toolResponses + "<|im_start|>assistant\n<think>\n")

        messages.append(.user("[Pi says] done"))
        #expect(Realtime1Prompt.render(system: system, messages: messages)
            == toolsBlock + "<|im_start|>user\ncheck<|im_end|>\n<|im_start|>assistant\n" + toolCall
            + toolResponses + "<|im_start|>user\n[Pi says] done<|im_end|>\n<|im_start|>assistant\n<think>\n")
    }

    @Test func spokenReplyIsHistoryWithoutItsReasoning() {
        let messages: [Realtime1Message] = [
            .user("hi"), .assistant(.init(reasoning: "greet back", content: "Hello there.")), .user("bye"),
        ]
        #expect(Realtime1Prompt.render(system: nil, messages: messages)
            == "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\nHello there.<|im_end|>\n"
            + "<|im_start|>user\nbye<|im_end|>\n<|im_start|>assistant\n<think>\n")
    }

    @Test func decodedReplySplitsReasoningSpeechAndToolCalls() {
        let turn = Realtime1AssistantTurn(decoded: "The user wants status.\n</think>\n\nLet me check.\n\n<tool_call>\n"
            + "<function=delegate_to_pi>\n<parameter=request>\nCheck my latest\nOppi session\n</parameter>\n</function>\n</tool_call>")
        #expect(turn.reasoning == "The user wants status.")
        #expect(turn.content == "Let me check.")
        #expect(turn.toolCalls == [Realtime1ToolCall(
            name: "delegate_to_pi", parameters: [.init(name: "request", value: "Check my latest\nOppi session")]
        )])

        let cut = Realtime1AssistantTurn(decoded: "x</think>\n\n<tool_call>\n<function=delegate_to_pi>\n<parameter=request>\nChe")
        #expect(cut.toolCalls.isEmpty)
        #expect(cut.content.isEmpty)
    }

    /// The always-on log counts a reply's words and tool calls and says whether markup failed to
    /// parse. Only diagnostic logging quotes what it said and that markup, which can hold the
    /// user's words; nothing ever logs the reasoning.
    @Test func replyOutcomeCountsByDefaultAndQuotesOnlyForDiagnostics() {
        func outcome(_ text: String, spoken: [String]? = nil, diagnostic: Bool = false) -> String {
            realtimeReplyOutcome(decoded: text, turn: Realtime1AssistantTurn(decoded: text), spoken: spoken, diagnostic: diagnostic)
        }
        let call = "<tool_call>\n<function=delegate_to_pi>\n<parameter=request>\nRun the tests\n</parameter>\n</function>\n</tool_call>"
        #expect(outcome("secret plan\n</think>\n\nLet me check.\n\n" + call) == "said 3 words; 1 tool calls parsed, 1 opened; unparsed markup no")
        #expect(outcome("secret plan\n</think>\n\nLet me check.\n\n" + call, diagnostic: true)
            == "said 3 words; 1 tool calls parsed, 1 opened; unparsed markup no; said \"Let me check.\"")
        let json = "<tool_call>\n{\"name\": \"delegate_to_pi\", \"request\": \"my words\"}\n</tool_call>"
        let failed = "secret plan</think>\n\nOne sec.\n\n" + json
        #expect(outcome(failed) == "said 2 words; 0 tool calls parsed, 1 opened; unparsed markup yes")
        #expect(outcome(failed, diagnostic: true)
            == "said 2 words; 0 tool calls parsed, 1 opened; unparsed markup yes; said \"One sec.\"; unparsed \(json.debugDescription)")
        #expect(outcome("x</think>\n\n<function=delegate_to_pi>") == "said 0 words; 0 tool calls parsed, 0 opened; unparsed markup yes")
        // Cut off: how much it decoded, and how much of that was spoken.
        let cut = "secret plan</think>\n\nSure. Here is a long answer."
        #expect(outcome(cut, spoken: ["Sure."]) == "decoded 6 words, spoke 1 words; 0 tool calls parsed, 0 opened; unparsed markup no")
        #expect(outcome(cut, spoken: ["Sure."], diagnostic: true)
            == "decoded 6 words, spoke 1 words; 0 tool calls parsed, 0 opened; unparsed markup no; decoded \"Sure. Here is a long answer.\"; spoken \"Sure.\"")
        #expect(outcome("secret plan, cut off", diagnostic: true) == "still reasoning when it ended; 0 tool calls")
    }

    @Test func trimmingKeepsTheLastUserQueryAndWhatFollowsIt() {
        let call = Realtime1AssistantTurn(content: "", toolCalls: [Self.call])
        // A long [Pi says] update is the newest exchange: only the exchange before it goes.
        let long: [Realtime1Message] = [.user("a"), .assistant(.init(content: "b")), .user("[Pi says] long"), .assistant(call), .tool("ok")]
        #expect(Realtime1Session.trimCount(long, tokens: [100, 100, 9_000, 50], target: 8_192) == 2)

        let even: [Realtime1Message] = (0 ..< 3).flatMap { [Realtime1Message.user("q\($0)"), .assistant(.init(content: "a\($0)"))] }
        #expect(Realtime1Session.trimCount(even, tokens: [3_000, 3_000, 3_000, 3_000, 3_000, 1_000], target: 8_192) == 4)
        #expect(Realtime1Session.trimCount(even, tokens: [1_000, 1_000, 1_000, 1_000, 1_000, 1_000], target: 8_192) == 0)
    }
}

// MARK: - Session config and upgrade

@Suite("Realtime voice session config")
struct RealtimeVoiceConfigTests {
    private static func apply(_ session: [String: Any]) -> Result<RealtimeVoiceConfig, RealtimeEventError> {
        RealtimeVoiceConfig.applying(
            update: ["type": "session.update", "session": session], to: RealtimeVoiceConfig(),
            semanticVADAvailable: false, voiceExists: { $0 == "elena" }
        )
    }

    /// Oppi sends the voice on the session, the way xAI takes it.
    @Test func topLevelVoiceFollowsTheOutputVoiceRules() throws {
        #expect(try Self.apply(["voice": "elena"]).get().voice == "elena")
        #expect(try Self.apply(["voice": NSNull()]).get().voice == nil)
        guard case .failure(let error) = Self.apply(["voice": "nobody"]) else {
            Issue.record("an unknown voice was accepted")
            return
        }
        #expect(error.code == "invalid_voice")
        #expect(error.param == "session.voice")
    }

    private static func upgrade(origin: String?) -> RealtimeEndpoint.Classification {
        var headers = [
            "upgrade": "websocket", "connection": "Upgrade", "sec-websocket-version": "13",
            "sec-websocket-key": "dGhlIHNhbXBsZSBub25jZQ==", // RFC 6455 "the sample nonce" gitleaks:allow
        ]
        headers["origin"] = origin
        return RealtimeVoiceServer.classify(HTTPRequest(method: "GET", path: "/v1/realtime", headers: headers, body: Data()))
    }

    @Test func browserPagesFromElsewhereCannotOpenTheSocket() {
        for origin in ["https://evil.example", "null", "http://127.0.0.1.evil.example", "http://localhost.evil.example:7938"] {
            guard case .reject(let rejection) = Self.upgrade(origin: origin) else {
                Issue.record("\(origin) was let in")
                continue
            }
            #expect(rejection.status == 403)
        }
        for origin in [nil, "http://localhost:3000", "http://127.0.0.1:7938", "http://[::1]:8080"] {
            guard case .upgrade = Self.upgrade(origin: origin) else {
                Issue.record("\(origin ?? "no origin") was refused")
                continue
            }
        }
    }
}

// MARK: - Socket session

private final class LoudnessScorer: RealtimeVoiceActivityScoring {
    func score(frames: [Float]) -> [Float?] {
        stride(from: 0, to: frames.count, by: 576).map { start in
            let frame = frames[start ..< min(start + 576, frames.count)]
            return frame.map { abs($0) }.max() ?? 0 > 0.1 ? 1 : 0
        }
    }
}

/// Model double: a reply is `chunks` audio chunks (200 ms of audio each) 10 ms apart unless
/// cancelled, then `toolCalls`. With `handsOff`, its tool call has begun before its audio: a
/// barge-in keeps the call, as the Thinker engine does once `<tool_call>` is decoded.
private final class FakeVoiceEngine: RealtimeVoiceEngine, @unchecked Sendable {
    private let lock = NSLock()
    private var log: [String] = []
    var chunks = 3
    var toolCalls: [Realtime1ToolCall] = []
    var handsOff = false
    /// When set, a kept call waits for it, as for the rest of the call to decode.
    var callDecoded: DispatchSemaphore?
    /// What each reply reports of its stages.
    var stages = RealtimeReplyStages()
    /// When set, each reply first waits for it, as for the GPU another socket holds.
    var gpu: DispatchSemaphore?

    var calls: [String] {
        lock.lock()
        defer { lock.unlock() }
        return log
    }

    private func record(_ call: String) {
        lock.lock()
        log.append(call)
        lock.unlock()
    }

    func configure(instructions: String?, tools: [String]) throws { record("configure") }
    func beginUserTurn() throws { record("beginUserTurn") }
    func feedUserAudio(_ samples: [Float]) throws { record("feed") }
    func finishUserTurn(speculative: Bool) throws { record(speculative ? "finishUserTurn:draft" : "finishUserTurn") }
    func discardDraft() throws { record("discardDraft") }
    func commitDraft() {}
    func addUserText(_ text: String) throws { record("text:\(text)") }
    func addToolOutput(_ output: String) throws { record("tool:\(output)") }

    func respond(
        voice: String?, cut: @escaping () -> RealtimeReplyCut,
        onAudio: @escaping (Data) -> Void, onSpeech: @escaping (String) -> Void
    ) throws -> RealtimeVoiceReply {
        gpu?.wait()
        record("respond:start")
        onSpeech("Hello.")
        for _ in 0 ..< chunks {
            switch cut() {
            case .none:
                break
            case .bargeIn where handsOff:
                record("respond:kept")
                callDecoded?.wait()
                return RealtimeVoiceReply(toolCalls: toolCalls, stages: stages)
            case .bargeIn, .dropped:
                record("respond:cancelled")
                return RealtimeVoiceReply(toolCalls: [], stages: stages)
            }
            onAudio(Data(count: 9_600))
            Thread.sleep(forTimeInterval: 0.01)
        }
        record("respond:done")
        return RealtimeVoiceReply(toolCalls: toolCalls, stages: stages)
    }
}

/// Everything the session sent, in order: event types, or "audio" for a binary frame.
private final class Wire: @unchecked Sendable {
    private let lock = NSLock()
    private var items: [(type: String, event: [String: Any])] = []

    func text(_ text: String) {
        guard let event = (try? JSONSerialization.jsonObject(with: Data(text.utf8))) as? [String: Any] else { return }
        lock.lock()
        items.append((event["type"] as? String ?? "", event))
        lock.unlock()
    }

    func binary(_ data: Data) {
        lock.lock()
        items.append(("audio", [:]))
        lock.unlock()
    }

    var types: [String] {
        lock.lock()
        defer { lock.unlock() }
        return items.map(\.type)
    }

    func every(_ type: String) -> [[String: Any]] {
        lock.lock()
        defer { lock.unlock() }
        return items.filter { $0.type == type }.map(\.event)
    }
}

private func json(_ object: [String: Any]) -> String {
    String(decoding: (try? JSONSerialization.data(withJSONObject: object)) ?? Data(), as: UTF8.self)
}

private func pcm(_ value: Float, seconds: Double) -> Data {
    pcm16LittleEndian([Float](repeating: value, count: Int(seconds * 16_000)))
}

private func makeSession(
    _ engine: FakeVoiceEngine,
    turns: RealtimeTurnTaking = .vad(scorer: LoudnessScorer(), turnScorer: nil),
    captions: (@Sendable (@escaping @Sendable (String, [String: Any]) -> Void) -> any RealtimeCaptioning)? = nil,
    log: @escaping @Sendable (String) -> Void = { _ in },
    now: @escaping @Sendable () -> Date = Date.init
) -> (RealtimeVoiceSession, Wire) {
    let wire = Wire()
    let session = RealtimeVoiceSession(
        engine: engine, turnTaking: turns, defaultVoice: "elena",
        voiceExists: { $0 == "elena" },
        sendText: { wire.text($0) }, sendBinary: { wire.binary($0) }, makeCaptions: captions,
        log: log, now: now
    )
    session.start()
    // What Oppi's Live Voice adapter sends.
    session.handle(text: json(["type": "session.update", "session": [
        "instructions": "Be the voice.",
        "turn_detection": ["type": "server_vad", "silence_duration_ms": 200],
        "audio": [
            "input": ["format": ["type": "audio/pcm", "rate": 16_000], "transport": "binary",
                      "transcription": ["model": "grok-transcribe"]],
            "output": ["format": ["type": "audio/pcm", "rate": 24_000], "transport": "binary"],
        ],
        "tools": [[
            "type": "function", "name": "delegate_to_pi", "description": "Pass it.",
            "parameters": ["type": "object", "properties": ["request": ["type": "string"]], "required": ["request"]],
        ]],
    ] as [String: Any]]))
    return (session, wire)
}

@Suite("Realtime voice session")
struct RealtimeVoiceSessionTests {
    @Test func bargeInStopsTheReplyBeforeTheUserTurnOpens() throws {
        let engine = FakeVoiceEngine()
        engine.chunks = 500
        let (session, wire) = makeSession(engine)
        #expect(wire.every("error").isEmpty)
        session.handle(binary: pcm(0.5, seconds: 0.5))
        session.handle(binary: pcm(0, seconds: 0.4))
        #expect(wire.types.contains("response.created"))
        let deadline = Date().addingTimeInterval(5)
        while !wire.types.contains("audio"), Date() < deadline { Thread.sleep(forTimeInterval: 0.005) }

        session.handle(binary: pcm(0.5, seconds: 0.2))
        session.waitUntilIdle()

        let types = wire.types
        let bargeIn = try #require(types.lastIndex(of: "input_audio_buffer.speech_started"))
        #expect(types.firstIndex(of: "audio").map { $0 < bargeIn } == true)
        #expect(!types[bargeIn...].contains("audio"))
        #expect((wire.every("response.done").last?["response"] as? [String: Any])?["status"] as? String == "cancelled")
        // The cut reply is settled before the new user message opens.
        #expect(Array(engine.calls.suffix(2)) == ["respond:cancelled", "beginUserTurn"])
        session.close()
    }
}

// MARK: - ATD turn taking

/// ATD double: answers each chunk with the next scripted event and records whether the assistant
/// was heard during it.
private final class ScriptedTurns: RealtimeTurnEventSource, @unchecked Sendable {
    private let lock = NSLock()
    private var script: [AtdTurnToken]
    private var heard: [Bool] = []

    init(_ script: [AtdTurnToken]) {
        self.script = script
    }

    func step(_ pcm: [Float], playing: Bool) throws -> AtdTurnToken {
        lock.lock()
        defer { lock.unlock() }
        heard.append(playing)
        return script.isEmpty ? .userSilent : script.removeFirst()
    }

    var playing: [Bool] {
        lock.lock()
        defer { lock.unlock() }
        return heard
    }
}

/// One ATD chunk of mic audio: the first carries the mel look-ahead.
private func chunk(_ index: Int, loud: Bool = true) -> Data {
    let count = AtdConfig.chunkSamples + (index == 0 ? AtdConfig.chunkOverhangSamples : 0)
    return pcm16LittleEndian([Float](repeating: loud ? 0.3 : 0, count: count))
}

private func waitUntil(_ condition: () -> Bool) {
    let deadline = Date().addingTimeInterval(5)
    while !condition(), Date() < deadline { Thread.sleep(forTimeInterval: 0.005) }
}

@Suite("Realtime voice ATD turns")
struct RealtimeVoiceAtdTests {
    /// The user pauses, then goes on: the draft never reaches the wire, the conversation is rolled
    /// back, and the turn goes on as one message with one answer.
    @Test func resumedTurnDiscardsTheDraft() throws {
        let engine = FakeVoiceEngine()
        engine.chunks = 40
        // A discarded draft is dropped whole, also when it had begun a hand-off.
        engine.handsOff = true
        let turns = ScriptedTurns([
            .userSpeaking, .turnTaken, .userSpeaking, .turnEndEager,
            .turnResumed, .userSpeaking, .userSpeaking, .userSpeaking, .turnEndEager, .userSilent, .turnEnd,
        ])
        let (session, wire) = makeSession(engine, turns: .atd(turns))
        for index in 0 ..< 4 { session.handle(binary: chunk(index)) }
        waitUntil { engine.calls.contains("respond:start") }
        let draftTypes = wire.types
        session.handle(binary: chunk(4))
        waitUntil { engine.calls.contains("discardDraft") }
        for index in 5 ..< 11 { session.handle(binary: chunk(index, loud: index < 8)) }
        session.waitUntilIdle()

        #expect(wire.every("error").isEmpty)
        #expect(!draftTypes.contains("response.created") && !draftTypes.contains("audio"))
        let types = wire.types.filter { $0 != "audio" && $0 != "session.created" && $0 != "session.updated" }
        #expect(types == [
            "input_audio_buffer.speech_started", "input_audio_buffer.speech_stopped", "input_audio_buffer.committed",
            "response.created", "response.output_audio_transcript.delta", "response.done",
        ])
        #expect((wire.every("response.done").first?["response"] as? [String: Any])?["status"] as? String == "completed")
        // The first draft is cut and rolled back before the rest of the turn reaches the model.
        let calls = engine.calls
        let discard = try #require(calls.firstIndex(of: "discardDraft"))
        #expect(Array(calls[..<discard].suffix(3)) == ["finishUserTurn:draft", "respond:start", "respond:cancelled"])
        #expect(calls[discard...].contains("feed"))
        #expect(calls.filter { $0.hasPrefix("finishUserTurn") } == ["finishUserTurn:draft", "finishUserTurn:draft"])
        #expect(calls.last == "respond:done")
        session.close()
    }

    /// The draft finished before the turn ended: at the end, it is committed and played as is.
    @Test func endedTurnPlaysTheReadyDraft() throws {
        let engine = FakeVoiceEngine()
        let turns = ScriptedTurns([.userSpeaking, .turnTaken, .userSpeaking, .turnEndEager, .userSilent, .turnEnd])
        let (session, wire) = makeSession(engine, turns: .atd(turns))
        for index in 0 ..< 5 { session.handle(binary: chunk(index, loud: index < 3)) }
        waitUntil { engine.calls.contains("respond:done") }
        let beforeEnd = wire.types
        session.handle(binary: chunk(5, loud: false))
        session.waitUntilIdle()

        #expect(beforeEnd.filter { $0 != "session.created" && $0 != "session.updated" } == ["input_audio_buffer.speech_started"])
        let types = wire.types
        let created = try #require(types.firstIndex(of: "response.created"))
        #expect(types.firstIndex(of: "input_audio_buffer.committed").map { $0 < created } == true)
        #expect(types[created...].filter { $0 == "audio" }.count == 3)
        #expect(types.last == "response.done")
        #expect((wire.every("response.done").first?["response"] as? [String: Any])?["status"] as? String == "completed")
        #expect(engine.calls.filter { $0.hasPrefix("finishUserTurn") || $0.hasPrefix("respond") }
            == ["finishUserTurn:draft", "respond:start", "respond:done"])
        session.close()
    }

    /// "Uh-huh" over the assistant: the ATD hears it as playing, and the reply plays on.
    @Test func backchannelWhilePlayingKeepsTheReply() throws {
        let engine = FakeVoiceEngine()
        engine.chunks = 30
        let turns = ScriptedTurns([.userSpeaking, .turnTaken, .userSpeaking, .turnEnd, .userSilent, .backchannel])
        let (session, wire) = makeSession(engine, turns: .atd(turns))
        for index in 0 ..< 4 { session.handle(binary: chunk(index, loud: index < 3)) }
        waitUntil { wire.types.contains("audio") }
        session.handle(binary: chunk(4, loud: false))
        session.handle(binary: chunk(5))
        session.waitUntilIdle()

        #expect(Array(turns.playing.suffix(2)) == [true, true])
        #expect(wire.every("input_audio_buffer.speech_started").count == 1)
        #expect(wire.types.filter { $0 == "audio" }.count == 30)
        #expect((wire.every("response.done").first?["response"] as? [String: Any])?["status"] as? String == "completed")
        session.close()
    }

    /// "Uh-huh" right after the turn is committed, while the reply is still being decoded: the
    /// assistant already counts as playing, so the reply it is about to say is kept.
    @Test func backchannelBeforeTheReplyIsHeardKeepsIt() throws {
        let engine = FakeVoiceEngine()
        let gpu = DispatchSemaphore(value: 0)
        engine.gpu = gpu
        let turns = ScriptedTurns([.userSpeaking, .turnTaken, .userSpeaking, .turnEnd, .backchannel, .userSilent])
        let (session, wire) = makeSession(engine, turns: .atd(turns))
        for index in 0 ..< 4 { session.handle(binary: chunk(index, loud: index < 3)) }
        waitUntil { wire.types.contains("response.created") }
        session.handle(binary: chunk(4))
        session.handle(binary: chunk(5, loud: false))
        // The turn queue is serial: the backchannel is decided once the chunk after it is stepped.
        waitUntil { turns.playing.count == 6 }
        let beforeAudio = wire.types
        gpu.signal()
        session.waitUntilIdle()

        #expect(turns.playing[4])
        #expect(beforeAudio.filter { $0 == "input_audio_buffer.speech_started" }.count == 1)
        #expect(wire.every("input_audio_buffer.speech_started").count == 1)
        #expect(wire.types.filter { $0 == "audio" }.count == 3)
        #expect((wire.every("response.done").first?["response"] as? [String: Any])?["status"] as? String == "completed")
        session.close()
    }

    /// After a backchannel over the reply, the ATD may still call the end of a turn: over playing
    /// audio only `turn_taken` cuts in, so the reply plays on and nothing is drafted.
    @Test func endOfTurnAfterABackchannelOverTheReplyKeepsIt() throws {
        let engine = FakeVoiceEngine()
        engine.chunks = 30
        let turns = ScriptedTurns([
            .userSpeaking, .turnTaken, .userSpeaking, .turnEnd,
            .userSilent, .backchannel, .turnEndEager, .turnResumed, .turnEnd, .userSilent,
        ])
        let (session, wire) = makeSession(engine, turns: .atd(turns))
        for index in 0 ..< 4 { session.handle(binary: chunk(index, loud: index < 3)) }
        waitUntil { wire.types.contains("audio") }
        for index in 4 ..< 10 { session.handle(binary: chunk(index, loud: (5 ..< 9).contains(index))) }
        session.waitUntilIdle()

        #expect(Array(turns.playing[4...]).allSatisfy { $0 })
        #expect(wire.every("input_audio_buffer.speech_started").count == 1)
        #expect(wire.types.filter { $0 == "audio" }.count == 30)
        #expect((wire.every("response.done").first?["response"] as? [String: Any])?["status"] as? String == "completed")
        #expect(!engine.calls.contains("finishUserTurn:draft"))
        session.close()
    }
}

extension RealtimeVoiceSessionTests {
    /// The cut reply is still waiting for the GPU when the interrupting turn commits.
    @Test func aCancelledReplyDoesNotBlockTheNextTurnsReply() throws {
        let engine = FakeVoiceEngine()
        let gpu = DispatchSemaphore(value: 0)
        engine.gpu = gpu
        let (session, wire) = makeSession(engine)
        session.handle(binary: pcm(0.5, seconds: 0.5))
        session.handle(binary: pcm(0, seconds: 0.4))
        session.handle(binary: pcm(0.5, seconds: 0.3))
        session.handle(binary: pcm(0, seconds: 0.4))
        gpu.signal()
        gpu.signal()
        session.waitUntilIdle()

        #expect(wire.every("error").isEmpty)
        let done = wire.every("response.done").compactMap { ($0["response"] as? [String: Any])?["status"] as? String }
        #expect(done == ["cancelled", "completed"])
        let types = wire.types
        let created = types.indices.filter { types[$0] == "response.created" }
        #expect(created.count == 2)
        // The cut reply is done before the next one starts, as Oppi tracks one response at a time.
        #expect(types.firstIndex(of: "response.done").map { $0 < created[1] } == true)
        #expect(types[created[1]...].contains("audio"))
        session.close()
    }

    private static let delegate = Realtime1ToolCall(
        name: "delegate_to_pi", parameters: [.init(name: "request", value: "check my notebook")]
    )

    /// The user cuts in during "Let me check…": the audio stops at once, but the hand-off stands.
    /// The function call goes out right after the barge-in, and the interrupting turn's own reply
    /// starts on the wire only after the cut reply's `response.done`.
    @Test func bargeInAfterTheToolCallBeganKeepsTheHandOff() throws {
        let engine = FakeVoiceEngine()
        engine.chunks = 500
        engine.handsOff = true
        engine.toolCalls = [Self.delegate]
        let callDecoded = DispatchSemaphore(value: 0)
        engine.callDecoded = callDecoded
        let (session, wire) = makeSession(engine)
        session.handle(binary: pcm(0.5, seconds: 0.5))
        session.handle(binary: pcm(0, seconds: 0.4))
        waitUntil { wire.types.contains("audio") }
        engine.chunks = 3

        // The interruption is over before the rest of the call has decoded.
        session.handle(binary: pcm(0.5, seconds: 0.3))
        session.handle(binary: pcm(0, seconds: 0.4))
        waitUntil { engine.calls.contains("respond:kept") }
        let beforeCall = wire.types
        callDecoded.signal()
        session.waitUntilIdle()

        #expect(wire.every("error").isEmpty)
        let committed = beforeCall.indices.filter { beforeCall[$0] == "input_audio_buffer.committed" }
        #expect(committed.count == 2)
        #expect(beforeCall.filter { $0 == "response.created" }.count == 1)
        let types = wire.types
        let bargeIn = try #require(types.lastIndex(of: "input_audio_buffer.speech_started"))
        let call = try #require(types.firstIndex(of: "response.function_call_arguments.done"))
        let created = types.indices.filter { types[$0] == "response.created" }
        try #require(created.count == 2)
        #expect(bargeIn < call)
        #expect(!types[bargeIn ..< created[1]].contains("audio"))
        #expect(types[call + 1] == "response.done" && call + 2 == created[1])

        let done = wire.every("response.done").compactMap { $0["response"] as? [String: Any] }
        #expect(done.map { $0["status"] as? String } == ["cancelled", "completed"])
        let output = done.first?["output"] as? [[String: Any]] ?? []
        #expect(output.map { $0["type"] as? String } == ["message", "function_call"])
        #expect(output.last?["arguments"] as? String == "{\"request\":\"check my notebook\"}")
        #expect(engine.calls.filter { $0.hasPrefix("respond:") } == ["respond:start", "respond:kept", "respond:start", "respond:done"])

        // Oppi's delegation result for the kept call goes back to the model.
        let callID = try #require(wire.every("response.function_call_arguments.done").first?["call_id"] as? String)
        session.handle(text: json(["type": "conversation.item.create", "item": [
            "type": "function_call_output", "call_id": callID, "output": "{\"status\":\"delegated\"}",
        ]]))
        session.waitUntilIdle()
        #expect(wire.every("error").isEmpty)
        #expect(engine.calls.last == "tool:{\"status\":\"delegated\"}")
        session.close()
    }

    @Test func toolCallBecomesAFunctionCallWhoseOutputGoesBackToTheModel() throws {
        let engine = FakeVoiceEngine()
        engine.toolCalls = [Realtime1ToolCall(name: "delegate_to_pi", parameters: [.init(name: "request", value: "check my latest Oppi session")])]
        let (session, wire) = makeSession(engine)
        session.handle(text: json(["type": "conversation.item.create", "item": [
            "type": "message", "role": "user", "content": [["type": "input_text", "text": "[Pi says] Working on it."]],
        ] as [String: Any]]))
        session.handle(text: json(["type": "response.create", "response": ["metadata": ["oppi_source": "pi_update"]]]))
        session.waitUntilIdle()

        let created = try #require(wire.every("response.created").first?["response"] as? [String: Any])
        #expect((created["metadata"] as? [String: String])?["oppi_source"] == "pi_update")
        let call = try #require(wire.every("response.function_call_arguments.done").first)
        #expect(call["name"] as? String == "delegate_to_pi")
        #expect(call["arguments"] as? String == "{\"request\":\"check my latest Oppi session\"}")
        let done = try #require(wire.every("response.done").first?["response"] as? [String: Any])
        #expect(done["status"] as? String == "completed")
        #expect((done["metadata"] as? [String: String])?["oppi_source"] == "pi_update")

        let callID = try #require(call["call_id"] as? String)
        session.handle(text: json(["type": "conversation.item.create", "item": [
            "type": "function_call_output", "call_id": callID, "output": "{\"status\":\"delegated\"}",
        ]]))
        session.handle(text: json(["type": "conversation.item.create", "item": [
            "type": "function_call_output", "call_id": "call_unknown", "output": "{}",
        ]]))
        session.waitUntilIdle()
        #expect(engine.calls.contains("tool:{\"status\":\"delegated\"}"))
        #expect(wire.every("error").count == 1)
        session.close()
    }

    private static func piSays(_ text: String) -> String {
        json(["type": "conversation.item.create", "item": [
            "type": "message", "role": "user", "content": [["type": "input_text", "text": "[Pi says] \(text)"]],
        ] as [String: Any]])
    }

    /// Oppi sends Pi's answer as soon as it has it, also while the user asks the next thing or the
    /// turn's reply plays, and asks for it to be said with response.create once that reply is done.
    /// The turn's reply answers the user; Pi's answers join the conversation at that response.create,
    /// last before the reply that says them. The function output goes in at once, next to its call.
    @Test func piUpdatesWaitForTheResponseCreateThatSaysThem() throws {
        let engine = FakeVoiceEngine()
        engine.toolCalls = [Self.delegate]
        let (session, wire) = makeSession(engine)
        session.handle(binary: pcm(0.5, seconds: 0.5))
        session.handle(binary: pcm(0, seconds: 0.4))
        session.waitUntilIdle()
        let callID = try #require(wire.every("response.function_call_arguments.done").first?["call_id"] as? String)
        engine.toolCalls = []
        engine.chunks = 30

        session.handle(binary: pcm(0.5, seconds: 0.5))
        session.handle(text: json(["type": "conversation.item.create", "item": [
            "type": "function_call_output", "call_id": callID, "output": "{\"status\":\"delegated\"}",
        ]]))
        session.handle(text: Self.piSays("One."))
        session.handle(binary: pcm(0, seconds: 0.4))
        waitUntil { wire.types.filter { $0 == "audio" }.count > 3 }
        session.handle(text: Self.piSays("Two."))
        session.waitUntilIdle()

        let calls = engine.calls.filter { $0 != "feed" }
        let turn = try #require(calls.lastIndex(of: "beginUserTurn"))
        #expect(Array(calls[turn...]) == [
            "beginUserTurn", "tool:{\"status\":\"delegated\"}", "finishUserTurn", "respond:start", "respond:done",
        ])

        session.handle(text: json(["type": "response.create", "response": ["metadata": ["oppi_source": "pi_update"]]]))
        session.waitUntilIdle()
        #expect(Array(engine.calls.suffix(4)) == ["text:[Pi says] One.", "text:[Pi says] Two.", "respond:start", "respond:done"])
        #expect(wire.every("error").isEmpty)
        session.close()
    }

    /// The user cuts into a reply that handed off while Pi's answer waits, and Oppi's request to say
    /// it is refused while they speak. The answer waits across the new turn and its reply, with the
    /// message after it, for the next accepted response.create; the kept call's output still goes
    /// next to its call, before them.
    @Test func aHeldPiUpdateWaitsAcrossNewTurnsForAnAcceptedResponseCreate() throws {
        let engine = FakeVoiceEngine()
        engine.chunks = 500
        engine.handsOff = true
        engine.toolCalls = [Self.delegate]
        let (session, wire) = makeSession(engine)
        session.handle(binary: pcm(0.5, seconds: 0.5))
        session.handle(binary: pcm(0, seconds: 0.4))
        waitUntil { wire.types.contains("audio") }
        session.handle(text: Self.piSays("One."))
        engine.chunks = 3

        session.handle(binary: pcm(0.5, seconds: 0.3))
        session.handle(text: json(["type": "response.create"]))
        session.handle(binary: pcm(0, seconds: 0.4))
        session.waitUntilIdle()
        #expect(wire.every("error").compactMap { ($0["error"] as? [String: Any])?["code"] as? String } == ["user_speaking"])
        let callID = try #require(wire.every("response.function_call_arguments.done").first?["call_id"] as? String)
        session.handle(text: json(["type": "conversation.item.create", "item": [
            "type": "function_call_output", "call_id": callID, "output": "{\"status\":\"delegated\"}",
        ]]))
        session.handle(text: Self.piSays("Two."))
        session.waitUntilIdle()
        #expect(!engine.calls.contains { $0.hasPrefix("text:") })
        #expect(engine.calls.filter { $0 == "beginUserTurn" }.count == 2)
        #expect(engine.calls.last == "tool:{\"status\":\"delegated\"}")

        session.handle(text: json(["type": "response.create", "response": ["metadata": ["oppi_source": "pi_update"]]]))
        session.waitUntilIdle()
        #expect(Array(engine.calls.suffix(5)) == [
            "tool:{\"status\":\"delegated\"}", "text:[Pi says] One.", "text:[Pi says] Two.", "respond:start", "respond:done",
        ])
        #expect(wire.every("error").count == 1)
        session.close()
    }
}

// MARK: - Turn summary

/// A wall clock the test moves by hand.
private final class TestClock: @unchecked Sendable {
    private let lock = NSLock()
    private var time: Date

    init(_ time: Date) {
        self.time = time
    }

    var now: Date {
        lock.lock()
        defer { lock.unlock() }
        return time
    }

    func set(_ date: Date) {
        lock.lock()
        time = date
        lock.unlock()
    }
}

private final class LogLines: @unchecked Sendable {
    private let lock = NSLock()
    private var lines: [String] = []

    func append(_ line: String) {
        lock.lock()
        lines.append(line)
        lock.unlock()
    }

    /// The `turn-summary` lines' JSON objects.
    var summaries: [[String: Any]] {
        lock.lock()
        defer { lock.unlock() }
        return lines.compactMap { line in
            guard line.hasPrefix("turn-summary ") else { return nil }
            return (try? JSONSerialization.jsonObject(with: Data(line.dropFirst("turn-summary ".count).utf8))) as? [String: Any]
        }
    }
}

@Suite("Realtime voice turn summary")
struct RealtimeTurnSummaryTests {
    /// A scripted call: the user pauses (a draft is discarded), finishes, the committed draft
    /// delegates to Pi, Pi answers, the user backchannels over it and then cuts in. The first turn's
    /// line puts every stage on one clock, in ms from the end of its last voiced ATD chunk.
    @Test func scriptedTurnLogsEveryStageFromTheEndOfSpeech() throws {
        let base = Date(timeIntervalSince1970: 1_000_000)
        let clock = TestClock(base)
        let lines = LogLines()
        let engine = FakeVoiceEngine()
        engine.toolCalls = [Realtime1ToolCall(name: "delegate_to_pi", parameters: [.init(name: "request", value: "x")])]
        // Chunk i arrives (and is decided) at base + 0.32 i s.
        func at(_ chunk: Double, plus seconds: Double = 0) -> Date { base.addingTimeInterval(0.32 * chunk + seconds) }
        engine.stages = RealtimeReplyStages(
            firstToken: at(6, plus: 0.05), thinkEnd: at(6, plus: 0.1), thinkTokens: 12,
            firstSpoken: at(6, plus: 0.12), firstSentence: at(6, plus: 0.15), ttsFirstByte: at(6, plus: 0.2)
        )
        let turns = ScriptedTurns([
            .userSpeaking, .turnTaken, .userSpeaking, .turnEndEager, .turnResumed, .userSpeaking,
            .turnEndEager, .userSilent, .turnEnd, .backchannel, .turnTaken,
        ])
        let transport = FakeCaptionTransport()
        let captions: @Sendable (@escaping @Sendable (String, [String: Any]) -> Void) -> any RealtimeCaptioning = { emit in
            RealtimeCaptionRelay(
                connect: { onText, _ in
                    transport.onText = onText
                    return transport
                },
                emit: emit, log: { _ in }
            )
        }
        let (session, wire) = makeSession(
            engine, turns: .atd(turns), captions: captions, log: { lines.append($0) }, now: { clock.now }
        )
        let transcription = "conversation.item.input_audio_transcription."
        func send(_ index: Int, at date: Date) {
            clock.set(date)
            session.handle(binary: chunk(index, loud: index != 3 && index != 6 && index != 7 && index != 8))
            session.waitUntilIdle()
        }
        for index in 0 ... 2 { send(index, at: at(Double(index))) }
        clock.set(at(2, plus: 0.01))
        transport.server(transcription + "updated", ["item_id": "asr_1", "transcript": "What is"])
        for index in 3 ... 7 { send(index, at: at(Double(index))) }
        // The whole partial carries the newest word, so the last word is up before the commit.
        transport.server(transcription + "updated", ["item_id": "asr_1", "transcript": "What is the time"])
        send(8, at: at(8))
        clock.set(at(8, plus: 0.3))
        transport.server(transcription + "completed", ["item_id": "asr_1", "transcript": "What is the time?"])

        let callID = try #require(wire.every("response.function_call_arguments.done").first?["call_id"] as? String)
        clock.set(at(8, plus: 1))
        session.handle(text: json(["type": "conversation.item.create", "item": [
            "type": "function_call_output", "call_id": callID, "output": "{\"status\":\"delegated\"}",
        ]]))
        clock.set(at(8, plus: 3))
        session.handle(text: json(["type": "conversation.item.create", "item": [
            "type": "message", "role": "user", "content": [["type": "input_text", "text": "[Pi says] It is noon."]],
        ] as [String: Any]]))
        session.handle(text: json(["type": "response.create", "response": ["metadata": ["oppi_source": "pi_update"]]]))
        session.waitUntilIdle()
        // Pi's answer plays until base + 0.32 * 8 + 3.6 s: the backchannel and the barge-in are over it.
        send(9, at: at(8, plus: 3.2))
        send(10, at: at(8, plus: 3.4))
        session.close()

        #expect(wire.every("error").isEmpty)
        let summaries = lines.summaries
        #expect(summaries.count == 2)
        let turn = try #require(summaries.first)
        let firstChunk = Double(AtdConfig.chunkSamples + AtdConfig.chunkOverhangSamples) / 16_000
        // The last voiced chunk is chunk 5.
        #expect(turn["speech_end_at"] as? Int == Int((at(5).timeIntervalSince1970 * 1_000).rounded()))
        #expect(turn["speech_start"] as? Int == Int(((-0.32 * 5 - firstChunk) * 1_000).rounded()))
        #expect(turn["speech"] as? String == "atd")
        let expected: [String: Int] = [
            "atd_eager": 320, "atd_end": 960, "drafts_discarded": 1,
            "first_token": 370, "think_end": 420, "think_tokens": 12, "first_spoken": 440, "first_sentence": 470,
            "tts_first_byte": 520, "first_audio": 960, "playout_end": 1_560,
            "delegate_sent": 960, "tool_output": 1_960, "pi_says_received": 3_960,
            "pi_first_audio": 3_960, "pi_playout_end": 4_560,
            "caption_first": -950, "caption_last_before_commit": 640, "caption_completed": 1_260,
            "caption_commit_chars": 16, "caption_commit_words": 4, "caption_final_chars": 17, "caption_final_words": 4,
            "barge_in": 4_360, "backchannels": 1,
        ]
        for (key, value) in expected.sorted(by: { $0.key < $1.key }) {
            #expect(turn[key] as? Int == value, "\(key)")
        }
        #expect(turn["atd_resumed"] as? [Int] == [-320])
        #expect(turn["end_by"] as? String == "atd")
        #expect(turn["draft"] as? Bool == true)
        #expect(turn["cancelled"] == nil)
        // The barge-in opened the second turn, logged when the socket closed.
        #expect(summaries.last?["turn"] as? Int == 2)
        #expect(summaries.last?["atd_end"] == nil)
    }

    /// Server VAD: the end of speech is the detector's last speech-like frame, also when the append
    /// that ends the turn already holds the next turn's speech.
    @Test func serverVADTurnEndsSpeechAtTheDetectorsLastSpeechFrame() throws {
        let arrival = Date(timeIntervalSince1970: 1_000_000)
        let lines = LogLines()
        let (session, wire) = makeSession(FakeVoiceEngine(), log: { lines.append($0) }, now: { arrival })
        // 0.5 s speech, 0.4 s silence (the 200 ms silence ends the turn), 0.2 s of the next turn.
        session.handle(binary: pcm(0.5, seconds: 0.5) + pcm(0, seconds: 0.4) + pcm(0.5, seconds: 0.2))
        session.waitUntilIdle()
        session.close()

        #expect(wire.every("error").isEmpty)
        let summaries = lines.summaries
        #expect(summaries.count == 2)
        let turn = try #require(summaries.first)
        // 576-sample frames: the last loud one ends at 14 * 576 = 8_064; the append ends at 17_600.
        let speechEnd = arrival.addingTimeInterval(-Double(17_600 - 8_064) / 16_000)
        #expect(turn["speech"] as? String == "silero")
        #expect(turn["end_by"] as? String == "vad")
        #expect(turn["speech_end_at"] as? Int == Int((speechEnd.timeIntervalSince1970 * 1_000).rounded()))
        #expect(turn["speech_start"] as? Int == -504)
        #expect(turn["atd_end"] as? Int == 596)
        #expect(summaries.last?["turn"] as? Int == 2)
    }
}

// MARK: - Live captions

/// The transcription server's side of a caption relay: what was sent, and events to answer with.
private final class FakeCaptionTransport: CaptionTransport, @unchecked Sendable {
    private let lock = NSLock()
    private var sent: [[String: Any]] = []
    var onText: (@Sendable (String) -> Void)?
    var onFailure: (@Sendable (String) -> Void)?

    func send(_ text: String) {
        guard let event = (try? JSONSerialization.jsonObject(with: Data(text.utf8))) as? [String: Any] else { return }
        lock.lock()
        sent.append(event)
        lock.unlock()
    }

    func close() {}

    var types: [String] {
        lock.lock()
        defer { lock.unlock() }
        return sent.compactMap { $0["type"] as? String }
    }

    var first: [String: Any]? {
        lock.lock()
        defer { lock.unlock() }
        return sent.first
    }

    func server(_ type: String, _ fields: [String: Any]) {
        onText?(json(fields.merging(["type": type]) { $1 }))
    }
}

/// Caption events the relay emitted, and its log.
private final class CaptionSink: @unchecked Sendable {
    private let lock = NSLock()
    private var events: [(type: String, item: String, transcript: String)] = []
    private var lines: [String] = []

    func emit(_ type: String, _ fields: [String: Any]) {
        lock.lock()
        events.append((type, fields["item_id"] as? String ?? "", fields["transcript"] as? String ?? ""))
        lock.unlock()
    }

    func log(_ line: String) {
        lock.lock()
        lines.append(line)
        lock.unlock()
    }

    var emitted: [String] {
        lock.lock()
        defer { lock.unlock() }
        return events.map { "\($0.type.replacingOccurrences(of: "conversation.item.input_audio_transcription.", with: "")) \($0.item): \($0.transcript)" }
    }

    var logged: [String] {
        lock.lock()
        defer { lock.unlock() }
        return lines
    }
}

private func makeRelay() -> (RealtimeCaptionRelay, FakeCaptionTransport, CaptionSink) {
    let transport = FakeCaptionTransport()
    let sink = CaptionSink()
    let relay = RealtimeCaptionRelay(
        connect: { onText, onFailure in
            transport.onText = onText
            transport.onFailure = onFailure
            return transport
        },
        emit: { sink.emit($0, $1) }, log: { sink.log($0) }
    )
    return (relay, transport, sink)
}

private func samples(seconds: Double) -> [Float] {
    [Float](repeating: 0.2, count: Int(seconds * 16_000))
}

@Suite("Realtime voice captions")
struct RealtimeCaptionTests {
    private static let transcription = "conversation.item.input_audio_transcription."

    @Test func transcriptsLandOnTheSessionsItemsInCommitOrder() throws {
        let (relay, transport, sink) = makeRelay()
        relay.beginTurn(itemID: "item_a")
        relay.append(samples(seconds: 0.3))
        relay.endTurn()
        // Too short for a commit: cleared, and it gets no transcription item.
        relay.beginTurn(itemID: "item_b")
        relay.append(samples(seconds: 0.05))
        relay.endTurn()
        // The next turn opens before the first one's transcript is done.
        relay.beginTurn(itemID: "item_c")
        relay.append(samples(seconds: 0.3))

        // Deltas hold back the newest word; the whole partials carry it, and only they show.
        transport.server(Self.transcription + "delta", ["item_id": "asr_1", "delta": "What"])
        transport.server(Self.transcription + "updated", ["item_id": "asr_1", "transcript": "What is"])
        transport.server("input_audio_buffer.committed", ["item_id": "asr_1"])
        transport.server(Self.transcription + "updated", ["item_id": "asr_1", "transcript": "What is the capital"])
        transport.server(Self.transcription + "delta", ["item_id": "asr_1", "delta": " is the capital?"])
        transport.server(Self.transcription + "completed", ["item_id": "asr_1", "transcript": "What is the capital?"])
        transport.server(Self.transcription + "updated", ["item_id": "asr_2", "transcript": "Thanks"])
        relay.endTurn()
        transport.server(Self.transcription + "completed", ["item_id": "asr_2", "transcript": "Thanks."])

        #expect(sink.emitted == [
            "updated item_a: What is",
            "updated item_a: What is the capital",
            "completed item_a: What is the capital?",
            "updated item_c: Thanks",
            "completed item_c: Thanks.",
        ])
        // Manual turns at 16 kHz; each turn's audio, then its commit (or clear).
        let session = try #require(transport.first?["session"] as? [String: Any])
        #expect(session["include"] as? [String] == ["yuwp.transcription.updated"])
        let input = (session["audio"] as? [String: Any])?["input"] as? [String: Any]
        #expect(input?["turn_detection"] is NSNull)
        #expect((input?["format"] as? [String: Any])?["rate"] as? Int == 16_000)
        // Live on the dictation server's Cohere Transcribe 2, in English and Chinese.
        let transcription = input?["transcription"] as? [String: Any]
        #expect(transcription?["model"] as? String == "cohere-transcribe-2")
        #expect(transcription?["yuwp_live"] as? Bool == true)
        #expect(transcription?["yuwp_languages"] as? [String] == ["en", "zh"])
        #expect(transport.types == [
            "session.update",
            "input_audio_buffer.append", "input_audio_buffer.commit",
            "input_audio_buffer.append", "input_audio_buffer.clear",
            "input_audio_buffer.append", "input_audio_buffer.commit",
        ])
        #expect(sink.logged.isEmpty)
    }

    @Test func aLostTranscriptionServerTurnsCaptionsOffOnce() {
        let (relay, transport, sink) = makeRelay()
        relay.beginTurn(itemID: "item_a")
        transport.onFailure?("refused")
        transport.onFailure?("refused again")
        relay.append(samples(seconds: 0.3))
        relay.endTurn()
        transport.server(Self.transcription + "delta", ["item_id": "asr_1", "delta": "late"])

        #expect(sink.logged.count == 1)
        #expect(transport.types == ["session.update"])
        #expect(sink.emitted.isEmpty)
    }

    /// A dictation server that cannot run Cohere live refuses the update: no captions,
    /// rather than captions on its own turn detection. Later errors only log.
    @Test func aRefusedSessionUpdateTurnsCaptionsOff() {
        let (relay, transport, sink) = makeRelay()
        transport.server("error", ["error": ["code": "invalid_value", "message": "cohere-transcribe-2 is not loaded"]])
        relay.beginTurn(itemID: "item_a")
        relay.append(samples(seconds: 0.3))
        #expect(transport.types == ["session.update"])
        #expect(sink.logged.count == 1)

        let (accepted, acceptedTransport, acceptedSink) = makeRelay()
        acceptedTransport.server("session.updated", [:])
        acceptedTransport.server("error", ["error": ["code": "x", "message": "y"]])
        accepted.beginTurn(itemID: "item_a")
        accepted.append(samples(seconds: 0.3))
        #expect(acceptedTransport.types == ["session.update", "input_audio_buffer.append"])
        #expect(acceptedSink.logged.count == 1)
    }

    /// Captions follow the session's own turns, and their events go out on its socket.
    @Test func sessionSendsItsTurnAudioToCaptions() throws {
        let transport = FakeCaptionTransport()
        let (session, wire) = makeSession(FakeVoiceEngine()) { emit in
            RealtimeCaptionRelay(
                connect: { onText, _ in
                    transport.onText = onText
                    return transport
                },
                emit: emit, log: { _ in }
            )
        }
        session.handle(binary: pcm(0.5, seconds: 0.5))
        session.handle(binary: pcm(0, seconds: 0.4))
        transport.server(Self.transcription + "updated", ["item_id": "asr_1", "transcript": "Hello"])
        transport.server(Self.transcription + "completed", ["item_id": "asr_1", "transcript": "Hello."])
        session.waitUntilIdle()

        let item = try #require(wire.every("input_audio_buffer.committed").first?["item_id"] as? String)
        #expect(transport.types.first == "session.update")
        #expect(transport.types.last == "input_audio_buffer.commit")
        #expect(wire.every(Self.transcription + "updated").map { "\($0["item_id"] ?? "") \($0["transcript"] ?? "")" } == ["\(item) Hello"])
        #expect(wire.every(Self.transcription + "completed").map { "\($0["item_id"] ?? "") \($0["transcript"] ?? "")" } == ["\(item) Hello."])
        session.close()
    }

    /// No dictation server listening: the call goes on without captions.
    @Test func callWorksWhenTheTranscriptionServerIsDown() throws {
        let sink = CaptionSink()
        let endpoint = try #require(URL(string: "ws://127.0.0.1:9/v1/realtime?intent=transcription"))
        let (session, wire) = makeSession(FakeVoiceEngine()) { emit in
            RealtimeCaptionRelay(endpoint: endpoint, emit: emit, log: { sink.log($0) })
        }
        session.handle(binary: pcm(0.5, seconds: 0.5))
        session.handle(binary: pcm(0, seconds: 0.4))
        session.waitUntilIdle()
        let deadline = Date().addingTimeInterval(5)
        while sink.logged.isEmpty, Date() < deadline { Thread.sleep(forTimeInterval: 0.01) }
        session.handle(binary: pcm(0.5, seconds: 0.5))
        session.handle(binary: pcm(0, seconds: 0.4))
        session.waitUntilIdle()

        #expect(sink.logged.count == 1)
        #expect(wire.every("error").isEmpty)
        let done = wire.every("response.done").compactMap { ($0["response"] as? [String: Any])?["status"] as? String }
        #expect(done == ["completed", "completed"])
        #expect(!wire.types.contains { $0.hasPrefix(Self.transcription) })
        session.close()
    }

    @Test func endpointStaysOnThisMac() {
        #expect(realtimeCaptionsEndpoint(nil)?.absoluteString == "ws://127.0.0.1:7936/v1/realtime?intent=transcription")
        #expect(realtimeCaptionsEndpoint("ws://localhost:17936/v1/realtime") != nil)
        #expect(realtimeCaptionsEndpoint("ws://192.168.1.5:7936/v1/realtime") == nil)
        #expect(realtimeCaptionsEndpoint("wss://example.com/v1/realtime") == nil)
    }
}
