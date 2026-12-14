import FishRealtime
import Foundation
import YuwpRealtimeSupport

// One OpenAI Realtime speech-to-speech session (`/v1/realtime` on the Drama 3 server): the
// Fish Realtime1 Thinker listens and answers, Drama 3 speaks. Server VAD (or semantic VAD)
// takes turns; the user's speech is fed to the Thinker in 1 s blocks while they talk. When the
// client asks for transcription, the same turn audio also goes to `RealtimeCaptioning` for live
// captions, which are display only.
//
// The socket reader runs `handle`: VAD and event bookkeeping happen there, under `lock`.
// Model work runs in order on the session's serial `worker` queue through the engine. Every
// event and audio frame goes out under `lock`, so once a barge-in has cancelled a response under
// that lock, none of its audio follows `speech_started`.

/// The model side of a session. Called only on the session's worker queue.
protocol RealtimeVoiceEngine: AnyObject {
    func configure(instructions: String?, tools: [String]) throws
    func beginUserTurn() throws
    func feedUserAudio(_ samples: [Float]) throws
    func finishUserTurn() throws
    func addUserText(_ text: String) throws
    func addToolOutput(_ output: String) throws
    /// Decodes and speaks one reply; `onAudio` gets 24 kHz mono samples, `onSpeech` each sentence
    /// as it starts. Stops soon after `isCancelled` turns true, keeping what was said.
    func respond(
        voice: String?,
        isCancelled: @escaping () -> Bool,
        onAudio: @escaping ([Float]) -> Void,
        onSpeech: @escaping (String) -> Void
    ) throws -> RealtimeVoiceReply
}

struct RealtimeVoiceReply {
    var toolCalls: [Realtime1ToolCall]
}

struct RealtimeVoiceTool: Equatable {
    var name: String
    /// The tool as the chat template's `tojson` writes it into the system prompt.
    var promptJSON: String
    /// Declared JSON type per parameter, for typing call arguments.
    var parameterTypes: [String: String]
}

/// The effective session.
struct RealtimeVoiceConfig: Equatable {
    var instructions: String?
    var tools: [RealtimeVoiceTool] = []
    /// A saved Yuwp voice; nil speaks the server's default voice.
    var voice: String?
    var inputRate = 24_000
    /// Raw PCM16 binary frames instead of base64 events (xAI's `transport: "binary"`).
    var inputBinary = false
    var outputBinary = false
    var turnDetection = RealtimeTurnDetection()
    /// `audio.input.transcription` set: the user's turns get live captions.
    var transcription = false

    static let outputRate = 24_000

    func sessionJSON(id: String, defaultVoice: String?) -> [String: Any] {
        var output: [String: Any] = ["format": ["type": "audio/pcm", "rate": Self.outputRate] as [String: Any]]
        if let voice = voice ?? defaultVoice { output["voice"] = voice }
        if outputBinary { output["transport"] = "binary" }
        var input: [String: Any] = [
            "format": ["type": "audio/pcm", "rate": inputRate] as [String: Any],
            "turn_detection": turnDetection.json,
            "transcription": transcription ? [String: Any]() : NSNull(),
        ]
        if inputBinary { input["transport"] = "binary" }
        return [
            "type": "realtime",
            "id": id,
            "object": "realtime.session",
            "instructions": instructions.map { $0 as Any } ?? NSNull(),
            "tools": tools.map { ["type": "function", "name": $0.name] },
            "audio": ["input": input, "output": output],
        ]
    }

    /// Applies a `session.update` payload. Nothing is applied on error. Fields this server does
    /// not use (the transcription model, noise reduction, tool choice) are ignored.
    static func applying(
        update event: [String: Any],
        to current: RealtimeVoiceConfig,
        semanticVADAvailable: Bool,
        voiceExists: (String) -> Bool
    ) -> Result<RealtimeVoiceConfig, RealtimeEventError> {
        guard let session = event["session"] as? [String: Any] else {
            return .failure(.init("session must be an object.", code: "invalid_type", param: "session"))
        }
        if let type = session["type"], (type as? String) != "realtime" {
            return .failure(.init(
                "Unsupported session.type. This endpoint serves speech-to-speech sessions (type 'realtime'); "
                    + "transcription sessions are on yuwp-asr.",
                code: "unsupported_session_type", param: "session.type"
            ))
        }
        var next = current
        if let raw = session["instructions"] {
            if raw is NSNull {
                next.instructions = nil
            } else if let text = raw as? String {
                next.instructions = text
            } else {
                return .failure(.init("instructions must be a string.", code: "invalid_type", param: "session.instructions"))
            }
        }
        if let raw = session["tools"] {
            switch parseTools(raw) {
            case .success(let tools): next.tools = tools
            case .failure(let error): return .failure(error)
            }
        }
        // xAI puts voice and turn_detection on the session; the GA wire nests them under audio.
        if let raw = session["voice"] {
            if let error = applyVoice(raw, param: "session.voice", to: &next, voiceExists: voiceExists) { return .failure(error) }
        }
        if let raw = session["turn_detection"] {
            switch parseTurnDetection(raw, param: "session.turn_detection", semanticVADAvailable: semanticVADAvailable) {
            case .success(let detection): next.turnDetection = detection
            case .failure(let error): return .failure(error)
            }
        }
        if let audio = session["audio"] {
            guard let audio = audio as? [String: Any] else {
                return .failure(.init("session.audio must be an object.", code: "invalid_type", param: "session.audio"))
            }
            if let input = audio["input"] {
                guard let input = input as? [String: Any] else {
                    return .failure(.init("session.audio.input must be an object.", code: "invalid_type", param: "session.audio.input"))
                }
                if let error = applyInput(input, to: &next, semanticVADAvailable: semanticVADAvailable) { return .failure(error) }
            }
            if let output = audio["output"] {
                guard let output = output as? [String: Any] else {
                    return .failure(.init("session.audio.output must be an object.", code: "invalid_type", param: "session.audio.output"))
                }
                if let error = applyOutput(output, to: &next, voiceExists: voiceExists) { return .failure(error) }
            }
        }
        return .success(next)
    }

    private static func parseTurnDetection(
        _ raw: Any, param: String, semanticVADAvailable: Bool
    ) -> Result<RealtimeTurnDetection, RealtimeEventError> {
        switch RealtimeTurnDetection.parse(raw, param: param, vadAvailable: true, semanticVADAvailable: semanticVADAvailable) {
        case .success(let detection?):
            return .success(detection)
        case .success(nil):
            return .failure(.init(
                "turn_detection null is not supported: this server takes turns with server_vad or semantic_vad.",
                code: "invalid_value", param: param
            ))
        case .failure(let error):
            return .failure(error)
        }
    }

    private static func parseTransport(_ raw: Any?, param: String) -> Result<Bool?, RealtimeEventError> {
        guard let raw else { return .success(nil) }
        switch raw as? String {
        case "binary": return .success(true)
        case "websocket", "base64": return .success(false)
        default:
            return .failure(.init("transport must be 'binary' or 'websocket'.", code: "invalid_value", param: param))
        }
    }

    private static func applyInput(
        _ input: [String: Any], to config: inout RealtimeVoiceConfig, semanticVADAvailable: Bool
    ) -> RealtimeEventError? {
        if let format = input["format"] {
            switch RealtimeInputFormat.rate(format) {
            case .success(let rate): config.inputRate = rate
            case .failure(let error): return error
            }
        }
        switch parseTransport(input["transport"], param: "session.audio.input.transport") {
        case .success(let binary): if let binary { config.inputBinary = binary }
        case .failure(let error): return error
        }
        if let raw = input["transcription"] {
            guard raw is NSNull || raw is [String: Any] else {
                return .init("transcription must be an object or null.", code: "invalid_type", param: "session.audio.input.transcription")
            }
            config.transcription = !(raw is NSNull)
        }
        if let raw = input["turn_detection"] {
            switch parseTurnDetection(raw, param: "session.audio.input.turn_detection", semanticVADAvailable: semanticVADAvailable) {
            case .success(let detection): config.turnDetection = detection
            case .failure(let error): return error
            }
        }
        return nil
    }

    private static func applyOutput(
        _ output: [String: Any], to config: inout RealtimeVoiceConfig, voiceExists: (String) -> Bool
    ) -> RealtimeEventError? {
        if let format = output["format"] {
            guard let format = format as? [String: Any], format["type"] as? String == "audio/pcm",
                  format["rate"].map({ RealtimeJSON.integer($0) == outputRate }) ?? true
            else {
                return .init(
                    "Unsupported output format. Only {\"type\":\"audio/pcm\",\"rate\":24000} is supported.",
                    code: "unsupported_audio_format", param: "session.audio.output.format"
                )
            }
        }
        switch parseTransport(output["transport"], param: "session.audio.output.transport") {
        case .success(let binary): if let binary { config.outputBinary = binary }
        case .failure(let error): return error
        }
        if let raw = output["voice"] {
            return applyVoice(raw, param: "session.audio.output.voice", to: &config, voiceExists: voiceExists)
        }
        return nil
    }

    private static func applyVoice(
        _ raw: Any, param: String, to config: inout RealtimeVoiceConfig, voiceExists: (String) -> Bool
    ) -> RealtimeEventError? {
        if raw is NSNull {
            config.voice = nil
        } else if let voice = raw as? String, voiceExists(voice) {
            config.voice = voice
        } else {
            return .init(
                "Unknown voice \(raw as? String ?? ""). Use a saved Yuwp voice with reference audio (GET /v1/voices).",
                code: "invalid_voice", param: param
            )
        }
        return nil
    }

    private static func parseTools(_ raw: Any) -> Result<[RealtimeVoiceTool], RealtimeEventError> {
        guard let list = raw as? [Any] else {
            return .failure(.init("tools must be an array.", code: "invalid_type", param: "session.tools"))
        }
        var tools: [RealtimeVoiceTool] = []
        for (index, entry) in list.enumerated() {
            let param = "session.tools[\(index)]"
            guard let tool = entry as? [String: Any], tool["type"] as? String == "function",
                  let name = tool["name"] as? String, !name.isEmpty
            else {
                return .failure(.init("Each tool must be {\"type\":\"function\",\"name\":…}.", code: "invalid_value", param: param))
            }
            var function: [(String, Any)] = [("name", name)]
            if let description = tool["description"] as? String { function.append(("description", description)) }
            var types: [String: String] = [:]
            if let parameters = tool["parameters"] {
                guard let schema = parameters as? [String: Any] else {
                    return .failure(.init("tool parameters must be a JSON Schema object.", code: "invalid_type", param: param + ".parameters"))
                }
                function.append(("parameters", schema))
                for (key, value) in schema["properties"] as? [String: Any] ?? [:] {
                    if let type = (value as? [String: Any])?["type"] as? String { types[key] = type }
                }
            }
            let json = "{\"type\": \"function\", \"function\": "
                + PromptJSON.object(function.map { ($0.0, PromptJSON.value($0.1)) }) + "}"
            tools.append(RealtimeVoiceTool(name: name, promptJSON: json, parameterTypes: types))
        }
        return .success(tools)
    }
}

/// JSON as Python's `json.dumps(ensure_ascii=False)` writes it, which the chat template's `tojson`
/// uses: `", "` and `": "` separators; object keys sorted, since the client's order is not kept.
enum PromptJSON {
    static func value(_ value: Any) -> String {
        switch value {
        case let object as [String: Any]:
            return Self.object(object.keys.sorted().map { ($0, Self.value(object[$0] ?? NSNull())) })
        case let array as [Any]:
            return "[" + array.map { Self.value($0) }.joined(separator: ", ") + "]"
        case let string as String:
            return Self.string(string)
        case let number as NSNumber:
            if CFGetTypeID(number) == CFBooleanGetTypeID() { return number.boolValue ? "true" : "false" }
            let double = number.doubleValue
            if double == double.rounded(), abs(double) < 1e15 { return String(Int64(double)) }
            return String(double)
        default:
            return "null"
        }
    }

    static func object(_ pairs: [(String, String)]) -> String {
        "{" + pairs.map { string($0.0) + ": " + $0.1 }.joined(separator: ", ") + "}"
    }

    static func string(_ text: String) -> String {
        var out = "\""
        for scalar in text.unicodeScalars {
            switch scalar {
            case "\"": out += "\\\""
            case "\\": out += "\\\\"
            case "\n": out += "\\n"
            case "\r": out += "\\r"
            case "\t": out += "\\t"
            case "\u{8}": out += "\\b"
            case "\u{C}": out += "\\f"
            default:
                if scalar.value < 0x20 {
                    out += String(format: "\\u%04x", scalar.value)
                } else {
                    out.unicodeScalars.append(scalar)
                }
            }
        }
        return out + "\""
    }
}

/// A tool call's arguments as the JSON object the client gets: string parameters stay strings,
/// others are parsed as JSON when they parse.
func realtimeToolArguments(_ call: Realtime1ToolCall, types: [String: String]) -> String {
    var arguments: [String: Any] = [:]
    for parameter in call.parameters {
        if let type = types[parameter.name], type != "string",
           let data = parameter.value.data(using: .utf8),
           let parsed = try? JSONSerialization.jsonObject(with: data, options: [.fragmentsAllowed]) {
            arguments[parameter.name] = parsed
        } else {
            arguments[parameter.name] = parameter.value
        }
    }
    let data = (try? JSONSerialization.data(withJSONObject: arguments, options: [.sortedKeys, .withoutEscapingSlashes])) ?? Data("{}".utf8)
    return String(decoding: data, as: UTF8.self)
}

final class RealtimeVoiceSession: RealtimeSocketSession, @unchecked Sendable {
    private static let sampleRate = 16_000

    private final class Response: @unchecked Sendable {
        let id = "resp_" + RealtimeWire.randomID()
        let itemID = "item_" + RealtimeWire.randomID()
        let metadata: Any
        let voice: String?
        /// Guarded by the session's `lock`.
        var cancelled = false
        /// Sentences spoken so far; guarded by the session's `lock`.
        var spoken: [String] = []
        /// `response.done` went out; guarded by the session's `lock`.
        var finished = false

        init(metadata: Any, voice: String?) {
            self.metadata = metadata
            self.voice = voice
        }
    }

    private let engine: any RealtimeVoiceEngine
    private let scorer: any RealtimeVoiceActivityScoring
    private let turnScorer: (any RealtimeTurnCompletionScoring)?
    private let sendText: @Sendable (String) -> Void
    private let sendBinary: @Sendable (Data) -> Void
    private let voiceExists: (String) -> Bool
    private let defaultVoice: String?
    private let log: @Sendable (String) -> Void
    /// Opens live captions; the closure it gets sends a caption event on this socket.
    private let makeCaptions: (@Sendable (@escaping @Sendable (String, [String: Any]) -> Void) -> any RealtimeCaptioning)?
    private let sessionID = "sess_" + RealtimeWire.randomID()
    private let worker = DispatchQueue(label: "yuwp.realtime.voice")

    /// Guards everything below and every send.
    private let lock = NSLock()
    private var closed = false
    private var config = RealtimeVoiceConfig()
    private var resampler = PCMResampler24kTo16k()
    private var tracker: RealtimeTurnTracker
    /// The open user turn's item, from speech_started to its commit.
    private var userItemID: String?
    private var lastCommittedItemID: String?
    /// Turn audio not yet handed to the worker; it goes in 1 s blocks.
    private var feedBuffer: [Float] = []
    private var activeResponse: Response?
    /// Live captions, while the client asks for transcription.
    private var captions: (any RealtimeCaptioning)?
    /// Function calls this session's responses made, by call ID.
    private var callIDs: Set<String> = []

    /// Worker-only: the open user turn failed, so its remaining audio is dropped.
    private var userTurnFailed = false

    init(
        engine: any RealtimeVoiceEngine,
        scorer: any RealtimeVoiceActivityScoring,
        turnScorer: (any RealtimeTurnCompletionScoring)?,
        defaultVoice: String?,
        voiceExists: @escaping (String) -> Bool,
        sendText: @escaping @Sendable (String) -> Void,
        sendBinary: @escaping @Sendable (Data) -> Void,
        makeCaptions: (@Sendable (@escaping @Sendable (String, [String: Any]) -> Void) -> any RealtimeCaptioning)? = nil,
        log: @escaping @Sendable (String) -> Void = { _ in }
    ) {
        self.engine = engine
        self.scorer = scorer
        self.turnScorer = turnScorer
        self.defaultVoice = defaultVoice
        self.voiceExists = voiceExists
        self.sendText = sendText
        self.sendBinary = sendBinary
        self.makeCaptions = makeCaptions
        self.log = log
        tracker = RealtimeTurnTracker(config.turnDetection)
    }

    // MARK: Lifecycle

    func start() {
        lock.lock()
        defer { lock.unlock() }
        emit("session.created", ["session": config.sessionJSON(id: sessionID, defaultVoice: defaultVoice)])
    }

    func close() {
        lock.lock()
        closed = true
        activeResponse?.cancelled = true
        captions?.close()
        captions = nil
        lock.unlock()
    }

    func waitUntilIdle() {
        worker.sync {}
    }

    // MARK: Client events

    func handle(binary: Data) {
        lock.lock()
        defer { lock.unlock() }
        guard !closed else { return }
        guard config.inputBinary else {
            emitError(.init(
                "Binary frames carry audio only with session.audio.input.transport 'binary'.", code: "invalid_frame"
            ), clientEventID: nil)
            return
        }
        appendAudio(data: binary, clientEventID: nil)
    }

    func handle(text: String) {
        lock.lock()
        defer { lock.unlock() }
        guard !closed else { return }
        guard let data = text.data(using: .utf8),
              let event = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
        else {
            emitError(.init("Event must be a JSON object.", code: "invalid_json"), clientEventID: nil)
            return
        }
        let clientEventID = event["event_id"] as? String
        switch event["type"] as? String {
        case "session.update":
            updateSession(event, clientEventID: clientEventID)
        case "input_audio_buffer.append":
            guard let encoded = event["audio"] as? String, let audio = Data(base64Encoded: encoded) else {
                emitError(.init("audio must be a base64 string.", code: "invalid_value", param: "audio"), clientEventID: clientEventID)
                return
            }
            appendAudio(data: audio, clientEventID: clientEventID)
        case "conversation.item.create":
            createItem(event["item"], clientEventID: clientEventID)
        case "response.create":
            let response = event["response"] as? [String: Any]
            requestResponse(metadata: response?["metadata"] ?? NSNull(), clientEventID: clientEventID)
        case let type?:
            emitError(.init("Unknown or unsupported event type '\(type)'.", code: "unknown_event", param: "type"), clientEventID: clientEventID)
        case nil:
            emitError(.init("Event is missing 'type'.", code: "missing_type", param: "type"), clientEventID: clientEventID)
        }
    }

    private func updateSession(_ event: [String: Any], clientEventID: String?) {
        let updated: RealtimeVoiceConfig
        switch RealtimeVoiceConfig.applying(
            update: event, to: config, semanticVADAvailable: turnScorer != nil, voiceExists: voiceExists
        ) {
        case .success(let next): updated = next
        case .failure(let error):
            emitError(error, clientEventID: clientEventID)
            return
        }
        if updated.turnDetection != config.turnDetection || updated.inputRate != config.inputRate {
            guard userItemID == nil else {
                emitError(.init(
                    "Cannot change the audio format or turn_detection while the user is speaking.",
                    code: "session_busy", param: "session.audio.input"
                ), clientEventID: clientEventID)
                return
            }
            resampler = PCMResampler24kTo16k()
            tracker.reconfigure(updated.turnDetection)
        }
        if updated.instructions != config.instructions || updated.tools != config.tools {
            let instructions = updated.instructions
            let tools = updated.tools.map(\.promptJSON)
            worker.async { [self] in
                do { try engine.configure(instructions: instructions, tools: tools) } catch { emitFromWorker(error) }
            }
        }
        config = updated
        if !config.transcription {
            captions?.close()
            captions = nil
        } else if captions == nil, let makeCaptions {
            captions = makeCaptions { [weak self] type, fields in self?.emitCaption(type, fields) }
        }
        emit("session.updated", ["session": config.sessionJSON(id: sessionID, defaultVoice: defaultVoice)])
    }

    private func createItem(_ raw: Any?, clientEventID: String?) {
        guard let item = raw as? [String: Any] else {
            emitError(.init("item must be an object.", code: "invalid_type", param: "item"), clientEventID: clientEventID)
            return
        }
        switch item["type"] as? String {
        case "message":
            let content = item["content"] as? [[String: Any]] ?? []
            let texts = content.compactMap { $0["type"] as? String == "input_text" ? $0["text"] as? String : nil }
            guard item["role"] as? String == "user", !texts.isEmpty, texts.count == content.count else {
                emitError(.init(
                    "Only user messages with input_text content can be added.", code: "invalid_value", param: "item"
                ), clientEventID: clientEventID)
                return
            }
            let text = texts.joined(separator: "\n")
            worker.async { [self] in
                do { try engine.addUserText(text) } catch { emitFromWorker(error) }
            }
        case "function_call_output":
            guard let callID = item["call_id"] as? String, callIDs.contains(callID), let output = item["output"] as? String else {
                emitError(.init(
                    "function_call_output needs the call_id of a function call this session made, and a string output.",
                    code: "invalid_value", param: "item.call_id"
                ), clientEventID: clientEventID)
                return
            }
            worker.async { [self] in
                do { try engine.addToolOutput(output) } catch { emitFromWorker(error) }
            }
        default:
            emitError(.init(
                "item.type must be 'message' or 'function_call_output'.", code: "invalid_value", param: "item.type"
            ), clientEventID: clientEventID)
        }
    }

    // MARK: Audio and turns

    private func appendAudio(data: Data, clientEventID: String?) {
        guard data.count % 2 == 0 else {
            emitError(.init("audio must be whole PCM16 samples (even byte count).", code: "invalid_value", param: "audio"),
                      clientEventID: clientEventID)
            return
        }
        guard !data.isEmpty else { return }
        let wire = RealtimeWire.samples(pcm16: data)
        let samples = config.inputRate == 24_000 ? resampler.process(wire) : wire
        guard !samples.isEmpty else { return }
        let events = tracker.ingest(samples, scorer: scorer) { [turnScorer, log] audio, silence in
            guard let turnScorer else { return nil }
            do { return try turnScorer.completionProbability(audio) } catch {
                log("Realtime semantic VAD: Smart Turn failed after \(silence * 1_000 / Self.sampleRate) ms silence: \(error)")
                return nil
            }
        }
        for event in events {
            switch event {
            case .speechStarted(let startSample):
                userSpeechStarted(atSample: startSample)
            case .audio(let audio):
                captions?.append(audio)
                feedBuffer.append(contentsOf: audio)
                if feedBuffer.count >= Self.sampleRate { flushFeed() }
            case .speechStopped(let endSample):
                userSpeechStopped(atSample: endSample)
            case .turnPending, .turnResumed:
                break
            }
        }
    }

    /// The user started talking: a reply in progress stops at once (barge-in) and a new user
    /// message opens.
    private func userSpeechStarted(atSample startSample: Int) {
        if let response = activeResponse { response.cancelled = true }
        let itemID = "item_" + RealtimeWire.randomID()
        userItemID = itemID
        feedBuffer.removeAll(keepingCapacity: true)
        emit("input_audio_buffer.speech_started", [
            "audio_start_ms": startSample * 1_000 / Self.sampleRate,
            "item_id": itemID,
        ])
        captions?.beginTurn(itemID: itemID)
        worker.async { [self] in
            userTurnFailed = false
            do { try engine.beginUserTurn() } catch {
                userTurnFailed = true
                emitFromWorker(error)
            }
        }
    }

    private func flushFeed() {
        guard !feedBuffer.isEmpty else { return }
        let samples = feedBuffer
        feedBuffer.removeAll(keepingCapacity: true)
        worker.async { [self] in
            guard !userTurnFailed else { return }
            do { try engine.feedUserAudio(samples) } catch {
                userTurnFailed = true
                emitFromWorker(error)
            }
        }
    }

    private func userSpeechStopped(atSample endSample: Int) {
        guard let itemID = userItemID else { return }
        flushFeed()
        userItemID = nil
        log(String(format: "stage: speech_stopped=%.1f", Date().timeIntervalSince1970 * 1_000))
        emit("input_audio_buffer.speech_stopped", ["audio_end_ms": endSample * 1_000 / Self.sampleRate, "item_id": itemID])
        emit("input_audio_buffer.committed", [
            "previous_item_id": lastCommittedItemID.map { $0 as Any } ?? NSNull(),
            "item_id": itemID,
        ])
        lastCommittedItemID = itemID
        captions?.endTurn()
        worker.async { [self] in
            guard !userTurnFailed else { return }
            do { try engine.finishUserTurn() } catch {
                userTurnFailed = true
                emitFromWorker(error)
            }
        }
        // Server VAD answers every turn it commits.
        requestResponse(metadata: NSNull(), clientEventID: nil)
    }

    // MARK: Responses

    private func requestResponse(metadata: Any, clientEventID: String?) {
        if let active = activeResponse, !active.cancelled {
            emitError(.init(
                "Conversation already has an active response in progress.", code: "conversation_already_has_active_response"
            ), clientEventID: clientEventID)
            return
        }
        guard userItemID == nil else {
            emitError(.init(
                "The user is speaking; a response starts once their turn is committed.", code: "user_speaking"
            ), clientEventID: clientEventID)
            return
        }
        // A cancelled response still waiting on the worker is done: nothing more of it is said.
        if let active = activeResponse { finish(active, reply: nil, failure: nil) }
        let response = Response(metadata: metadata, voice: config.voice ?? defaultVoice)
        activeResponse = response
        emit("response.created", ["response": responseJSON(response, status: "in_progress", output: [])])
        worker.async { [self] in run(response) }
    }

    private func responseJSON(_ response: Response, status: String, output: [[String: Any]]) -> [String: Any] {
        [
            "id": response.id,
            "object": "realtime.response",
            "status": status,
            "metadata": response.metadata,
            "output": output,
        ]
    }

    /// Worker: one response, start to `response.done`.
    private func run(_ response: Response) {
        var reply: RealtimeVoiceReply?
        var failure: Error?
        var sentAudio = false
        if !userTurnFailed {
            do {
                reply = try engine.respond(
                    voice: response.voice,
                    isCancelled: { [self] in
                        lock.lock()
                        defer { lock.unlock() }
                        return response.cancelled || closed
                    },
                    onAudio: { [self] samples in
                        lock.lock()
                        defer { lock.unlock() }
                        guard !response.cancelled, !closed else { return }
                        if !sentAudio {
                            sentAudio = true
                            log(String(format: "stage: first_socket_audio=%.1f", Date().timeIntervalSince1970 * 1_000))
                        }
                        let pcm = pcm16LittleEndian(samples)
                        if config.outputBinary {
                            sendBinary(pcm)
                        } else {
                            emit("response.output_audio.delta", [
                                "response_id": response.id, "item_id": response.itemID,
                                "output_index": 0, "content_index": 0, "delta": pcm.base64EncodedString(),
                            ])
                        }
                    },
                    onSpeech: { [self] text in
                        lock.lock()
                        defer { lock.unlock() }
                        guard !response.cancelled, !closed else { return }
                        response.spoken.append(text)
                        emit("response.output_audio_transcript.delta", [
                            "response_id": response.id, "item_id": response.itemID,
                            "output_index": 0, "content_index": 0, "delta": (response.spoken.count > 1 ? " " : "") + text,
                        ])
                    }
                )
            } catch {
                failure = error
            }
        }
        userTurnFailed = false
        lock.lock()
        defer { lock.unlock() }
        finish(response, reply: reply, failure: failure)
    }

    /// `response.done`, once per response. Call with `lock` held.
    private func finish(_ response: Response, reply: RealtimeVoiceReply?, failure: Error?) {
        guard !response.finished else { return }
        response.finished = true
        if activeResponse === response { activeResponse = nil }
        if let failure { emitError(.init(failure.localizedDescription, code: "response_failed"), clientEventID: nil) }
        let status = response.cancelled ? "cancelled" : (reply == nil ? "failed" : "completed")
        var output: [[String: Any]] = []
        if !response.spoken.isEmpty {
            output.append([
                "id": response.itemID, "type": "message", "role": "assistant",
                "status": response.cancelled ? "incomplete" : "completed",
                "content": [["type": "output_audio", "transcript": response.spoken.joined(separator: " ")]],
            ])
        }
        if !response.cancelled {
            for call in reply?.toolCalls ?? [] {
                let callID = "call_" + RealtimeWire.randomID()
                let itemID = "item_" + RealtimeWire.randomID()
                let arguments = realtimeToolArguments(call, types: config.tools.first { $0.name == call.name }?.parameterTypes ?? [:])
                callIDs.insert(callID)
                emit("response.function_call_arguments.done", [
                    "response_id": response.id, "item_id": itemID, "output_index": output.count,
                    "call_id": callID, "name": call.name, "arguments": arguments,
                ])
                output.append([
                    "id": itemID, "type": "function_call", "status": "completed",
                    "call_id": callID, "name": call.name, "arguments": arguments,
                ])
            }
        }
        emit("response.done", ["response": responseJSON(response, status: status, output: output)])
    }

    // MARK: Events out

    private func emitFromWorker(_ error: Error) {
        lock.lock()
        defer { lock.unlock() }
        emitError(.init(error.localizedDescription, code: "server_error"), clientEventID: nil)
    }

    private func emitCaption(_ type: String, _ fields: [String: Any]) {
        lock.lock()
        defer { lock.unlock() }
        emit(type, fields)
    }

    private func emitError(_ error: RealtimeEventError, clientEventID: String?) {
        emit("error", RealtimeWire.errorFields(error, clientEventID: clientEventID))
    }

    /// Call with `lock` held.
    private func emit(_ type: String, _ fields: [String: Any]) {
        guard !closed, let text = RealtimeWire.encode(type, fields) else { return }
        sendText(text)
    }
}
