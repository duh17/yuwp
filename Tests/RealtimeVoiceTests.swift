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

    private static func describe(_ messages: [Realtime1Message]) -> [String] {
        messages.map {
            switch $0 {
            case .user(let text): "user:\(text)"
            case .userAudio: "audio"
            case .assistant(let turn): "assistant:\(turn.content)"
            case .tool(let output): "tool:\(output)"
            }
        }
    }

    /// Oppi sends `[Pi says]` items and function outputs as soon as it has them, also while the user talks.
    @Test func messagesAddedWhileTheUserSpeaksFollowTheirSpokenMessage() {
        var list = Realtime1MessageList()
        list.append(.user("hi"))
        list.openAudio()
        list.append(.tool("delegated"))
        list.append(.user("[Pi says] Done."))
        #expect(Self.describe(list.messages) == ["user:hi"])
        list.closeAudio(Realtime1UserAudio(blocks: [], seconds: 1))
        #expect(Self.describe(list.messages) == ["user:hi", "audio", "tool:delegated", "user:[Pi says] Done."])

        list.openAudio()
        list.append(.user("[Pi says] More."))
        list.closeAudio(nil)
        #expect(Self.describe(list.messages).suffix(2) == ["user:[Pi says] Done.", "user:[Pi says] More."])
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

/// Model double: a reply is `chunks` audio chunks 10 ms apart unless cancelled, then `toolCalls`.
private final class FakeVoiceEngine: RealtimeVoiceEngine, @unchecked Sendable {
    private let lock = NSLock()
    private var log: [String] = []
    var chunks = 3
    var toolCalls: [Realtime1ToolCall] = []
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
    func finishUserTurn() throws { record("finishUserTurn") }
    func addUserText(_ text: String) throws { record("text:\(text)") }
    func addToolOutput(_ output: String) throws { record("tool:\(output)") }

    func respond(
        voice: String?, isCancelled: @escaping () -> Bool,
        onAudio: @escaping ([Float]) -> Void, onSpeech: @escaping (String) -> Void
    ) throws -> RealtimeVoiceReply {
        gpu?.wait()
        onSpeech("Hello.")
        for _ in 0 ..< chunks {
            if isCancelled() {
                record("respond:cancelled")
                return RealtimeVoiceReply(toolCalls: [])
            }
            onAudio([Float](repeating: 0.1, count: 480))
            Thread.sleep(forTimeInterval: 0.01)
        }
        record("respond:done")
        return RealtimeVoiceReply(toolCalls: toolCalls)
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

private func makeSession(_ engine: FakeVoiceEngine) -> (RealtimeVoiceSession, Wire) {
    let wire = Wire()
    let session = RealtimeVoiceSession(
        engine: engine, scorer: LoudnessScorer(), turnScorer: nil, defaultVoice: "elena",
        voiceExists: { $0 == "elena" },
        sendText: { wire.text($0) }, sendBinary: { wire.binary($0) }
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
}
