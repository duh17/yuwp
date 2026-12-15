import FishRealtime
import Foundation
import YuwpRealtimeSupport

// One OpenAI Realtime speech-to-speech session (`/v1/realtime` on `yuwp-tts serve --realtime`):
// the Fish Realtime1 Thinker listens and answers, a TTS server speaks. The Realtime1-Mini-ATD
// takes turns (or Silero server VAD / Smart Turn semantic VAD); the user's speech is fed to the
// Thinker in 1 s blocks while they talk. When the client asks for transcription, the same turn
// audio also goes to `RealtimeCaptioning` for live captions, which are display only.
//
// With the ATD, an eager end of turn drafts the reply in silence: the user's message is finished,
// the reply decodes and its first sentences are synthesized, but no event or audio goes out. A
// resumed turn discards the draft and rolls the conversation back; the end of the turn commits it:
// `speech_stopped`, `committed` and the response events go out, then the audio it already has.
//
// The socket reader runs `handle`: VAD and event bookkeeping happen there, under `lock`. ATD
// chunks are stepped in order on `turnQueue` and their decisions applied under `lock`. Model work
// runs in order on the session's serial `worker` queue through the engine. Every event and audio
// frame goes out under `lock`, so once a barge-in has cancelled a response under that lock, none
// of its audio follows `speech_started`. A reply cut off once its tool call began still hands off:
// the engine decodes the call on and its function call goes out after the barge-in; the next
// response starts on the wire after the cut one's `response.done`.

/// The model side of a session. Called only on the session's worker queue.
protocol RealtimeVoiceEngine: AnyObject {
    func configure(instructions: String?, tools: [String]) throws
    func beginUserTurn() throws
    func feedUserAudio(_ samples: [Float]) throws
    /// Ends the user's spoken message. `speculative`: the reply that follows is a draft, which
    /// `discardDraft` can take back.
    func finishUserTurn(speculative: Bool) throws
    /// Undoes a speculative `finishUserTurn` and the draft reply after it: the spoken message is
    /// open again and the conversation is as it was.
    func discardDraft() throws
    /// The draft reply stands: what `discardDraft` would need is dropped.
    func commitDraft()
    func addUserText(_ text: String) throws
    func addToolOutput(_ output: String) throws
    /// Decodes and speaks one reply; `onAudio` gets 24 kHz mono PCM16, `onSpeech` each sentence
    /// as its audio starts. Stops talking soon after `cut` turns from `.none`, keeping what was
    /// said; a reply cut by a barge-in once its tool call began decodes the call on and returns it.
    func respond(
        voice: String?,
        cut: @escaping () -> RealtimeReplyCut,
        onAudio: @escaping (Data) -> Void,
        onSpeech: @escaping (String) -> Void
    ) throws -> RealtimeVoiceReply
}

/// The ATD of one socket: one decoded turn event per 320 ms chunk. Called in order, off the socket thread.
protocol RealtimeTurnEventSource: AnyObject {
    /// `pcm` is 16 kHz mono: `AtdConfig.chunkSamples + AtdConfig.chunkOverhangSamples` samples for
    /// the first chunk, `AtdConfig.chunkSamples` after.
    func step(_ pcm: [Float], playing: Bool) throws -> AtdTurnToken
}

/// How a session takes turns.
enum RealtimeTurnTaking {
    case vad(scorer: any RealtimeVoiceActivityScoring, turnScorer: (any RealtimeTurnCompletionScoring)?)
    case atd(any RealtimeTurnEventSource)
}

/// Why a reply in progress stops.
enum RealtimeReplyCut {
    case none
    /// The user talked over it: nothing more is said, but a hand-off already begun stands.
    case bargeIn
    /// Its turn is gone (a discarded draft, a closed socket): nothing of it goes out.
    case dropped
}

struct RealtimeVoiceReply {
    var toolCalls: [Realtime1ToolCall]
    var stages = RealtimeReplyStages()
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
                "Unknown voice \(raw as? String ?? ""). Use a voice the TTS server lists (GET /v1/audio/voices on it).",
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
    /// Audio before an ATD turn's first voiced chunk that still belongs to the turn.
    private static let turnPrefixSamples = AtdConfig.chunkSamples
    /// Audio kept outside a turn for its start: the ATD opens a turn a chunk or two after the first word.
    private static let preTurnSamples = 3 * sampleRate
    /// Quiet ATD chunks that end a voiced stretch outside a turn.
    private static let onsetQuietChunks = 3
    /// Non-voice ATD chunks that close a turn the ATD itself does not hold (one a backchannel opened
    /// while the assistant was idle); its own silence timeout closes the others sooner.
    private static let turnTimeoutChunks = 8

    private final class Response: @unchecked Sendable {
        enum Held {
            case transcript(String)
            case audio(Data)
        }

        let id = "resp_" + RealtimeWire.randomID()
        let itemID = "item_" + RealtimeWire.randomID()
        let metadata: Any
        let voice: String?
        let isDraft: Bool
        /// Everything below is guarded by the session's `lock`.
        var cancelled = false
        /// Sentences spoken so far.
        var spoken: [String] = []
        /// `response.done` went out.
        var finished = false
        var sentAudio = false
        /// A draft not committed yet: what it says waits here.
        var held: [Held]?
        /// A draft thrown away: it never shows on the wire.
        var discarded = false
        /// What waits for this response's `response.done`: the start of the next one, when this
        /// one was cut off while still on the worker, so its tool call can still go out first.
        var then: (() -> Void)?
        /// How a draft ended before its commit.
        var outcome: (reply: RealtimeVoiceReply?, failure: Error?)?

        init(metadata: Any, voice: String?, draft: Bool = false) {
            self.metadata = metadata
            self.voice = voice
            isDraft = draft
            held = draft ? [] : nil
        }
    }

    private let engine: any RealtimeVoiceEngine
    private let turnTaking: RealtimeTurnTaking
    private let sendText: @Sendable (String) -> Void
    private let sendBinary: @Sendable (Data) -> Void
    private let voiceExists: (String) -> Bool
    private let defaultVoice: String?
    private let log: @Sendable (String) -> Void
    /// Opens live captions; the closure it gets sends a caption event on this socket.
    private let makeCaptions: (@Sendable (@escaping @Sendable (String, [String: Any]) -> Void) -> any RealtimeCaptioning)?
    /// The wall clock of the turn log.
    private let now: @Sendable () -> Date
    private let sessionID = "sess_" + RealtimeWire.randomID()
    private let worker = DispatchQueue(label: "yuwp.realtime.voice")
    private let turnQueue = DispatchQueue(label: "yuwp.realtime.turns")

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
    /// Messages (Oppi's `[Pi says]` updates) that came while the user spoke or a response ran, and
    /// any after them. They join the conversation, in order, only at the client's next accepted
    /// `response.create`, the request to say them, so each is the last thing the Thinker sees then;
    /// they wait across new user turns for it. Never earlier: a turn's own reply answers the user,
    /// and Pi's text before a newer turn got relays lost, repeated or made up.
    private var heldMessages: [String] = []
    /// When the reply audio sent so far ends playing on the client: 24 kHz from its first byte, as
    /// Oppi's adapter estimates it. The ATD hears the assistant as playing from a response's
    /// commit until then.
    private var playoutEnd = Date.distantPast

    // ATD turn taking.
    /// 16 kHz audio not yet in a chunk.
    private var chunkBuffer: [Float] = []
    private var chunksQueued = 0
    /// Audio whose turn decision is applied: the turn timeline, in samples.
    private var decidedSamples = 0
    /// The latest audio outside a turn, ending at `decidedSamples`.
    private var preTurn: [Float] = []
    /// Where the current voiced stretch outside a turn began.
    private var voiceStartSample: Int?
    private var onsetQuiet = 0
    private var turnQuiet = 0
    /// The reply drafted at an eager end of turn, until the turn resumes or ends.
    private var draft: Response?
    /// Where the draft's user audio ends.
    private var draftEndSample = 0
    /// Turn audio that arrived after the draft began: the Thinker gets it only if the turn resumes.
    private var heldTurnAudio: [Float] = []
    private var turnStepFailed = false
    /// Chunk arrival to applied decision, for the turn's log line.
    private var decisionLags: [Double] = []
    /// Wall clock of the current voiced stretch outside a turn: its first chunk's start, its last chunk's end.
    private var voiceOnsetAt: Date?
    private var lastVoiceAt: Date?

    /// The audio-arrival clock: 16 kHz samples received, and when the latest arrived.
    private var receivedSamples = 0
    private var receivedAt = Date.distantPast

    /// The latest user turn, logged as `turn-summary` when the next one opens or the socket closes.
    private var timeline: RealtimeTurnTimeline?
    private var turnCount = 0

    /// Worker-only: the open user turn failed, so its remaining audio is dropped.
    private var userTurnFailed = false

    init(
        engine: any RealtimeVoiceEngine,
        turnTaking: RealtimeTurnTaking,
        defaultVoice: String?,
        voiceExists: @escaping (String) -> Bool,
        sendText: @escaping @Sendable (String) -> Void,
        sendBinary: @escaping @Sendable (Data) -> Void,
        makeCaptions: (@Sendable (@escaping @Sendable (String, [String: Any]) -> Void) -> any RealtimeCaptioning)? = nil,
        log: @escaping @Sendable (String) -> Void = { _ in },
        now: @escaping @Sendable () -> Date = Date.init
    ) {
        self.engine = engine
        self.turnTaking = turnTaking
        self.defaultVoice = defaultVoice
        self.voiceExists = voiceExists
        self.sendText = sendText
        self.sendBinary = sendBinary
        self.makeCaptions = makeCaptions
        self.log = log
        self.now = now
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
        if var turn = timeline {
            if let response = activeResponse, !response.cancelled, !response.finished { turn.cancelled.append("closed") }
            log(turn.line)
            timeline = nil
        }
        closed = true
        activeResponse?.cancelled = true
        draft?.cancelled = true
        draft?.discarded = true
        captions?.close()
        captions = nil
        lock.unlock()
    }

    func waitUntilIdle() {
        turnQueue.sync {}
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
            let created = requestResponse(
                metadata: response?["metadata"] ?? NSNull(), clientEventID: clientEventID, releasingHeldMessages: true
            )
            if let created, timeline?.piSays != nil, timeline?.piResponseID == nil { timeline?.piResponseID = created.id }
        case let type?:
            emitError(.init("Unknown or unsupported event type '\(type)'.", code: "unknown_event", param: "type"), clientEventID: clientEventID)
        case nil:
            emitError(.init("Event is missing 'type'.", code: "missing_type", param: "type"), clientEventID: clientEventID)
        }
    }

    private func updateSession(_ event: [String: Any], clientEventID: String?) {
        let updated: RealtimeVoiceConfig
        let semanticVADAvailable = switch turnTaking {
        case .vad(_, let turnScorer): turnScorer != nil
        case .atd: true
        }
        switch RealtimeVoiceConfig.applying(
            update: event, to: config, semanticVADAvailable: semanticVADAvailable, voiceExists: voiceExists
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
            if text.hasPrefix("[Pi says]"), timeline?.piSays == nil { timeline?.piSays = now() }
            if userItemID != nil || activeResponse != nil || !heldMessages.isEmpty {
                heldMessages.append(text)
            } else {
                addMessages([text])
            }
        case "function_call_output":
            guard let callID = item["call_id"] as? String, callIDs.contains(callID), let output = item["output"] as? String else {
                emitError(.init(
                    "function_call_output needs the call_id of a function call this session made, and a string output.",
                    code: "invalid_value", param: "item.call_id"
                ), clientEventID: clientEventID)
                return
            }
            if timeline?.toolOutput == nil { timeline?.toolOutput = now() }
            worker.async { [self] in
                do { try engine.addToolOutput(output) } catch { emitFromWorker(error) }
            }
        default:
            emitError(.init(
                "item.type must be 'message' or 'function_call_output'.", code: "invalid_value", param: "item.type"
            ), clientEventID: clientEventID)
        }
    }

    /// Call with `lock` held.
    private func addMessages(_ texts: [String]) {
        worker.async { [self] in
            for text in texts {
                do { try engine.addUserText(text) } catch { emitFromWorker(error) }
            }
        }
    }

    /// Call with `lock` held.
    private func releaseHeldMessages() {
        guard !heldMessages.isEmpty else { return }
        addMessages(heldMessages)
        heldMessages.removeAll()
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
        switch turnTaking {
        case .vad(let scorer, let turnScorer):
            trackVoiceActivity(samples, scorer: scorer, turnScorer: turnScorer)
        case .atd(let source):
            queueTurnChunks(samples, source: source)
        }
    }

    private func trackVoiceActivity(
        _ samples: [Float], scorer: any RealtimeVoiceActivityScoring, turnScorer: (any RealtimeTurnCompletionScoring)?
    ) {
        receivedSamples += samples.count
        receivedAt = now()
        let events = tracker.ingest(samples, scorer: scorer) { [log] audio, silence in
            guard let turnScorer else { return nil }
            do { return try turnScorer.completionProbability(audio) } catch {
                log("Realtime semantic VAD: Smart Turn failed after \(silence * 1_000 / Self.sampleRate) ms silence: \(error)")
                return nil
            }
        }
        for event in events {
            switch event {
            case .speechStarted(let startSample):
                let start = wallClock(ofSample: startSample)
                userSpeechStarted(atSample: startSample, speechStart: start, speechEnd: start, source: "silero")
            case .audio(let audio):
                routeTurnAudio(audio)
            case .speechStopped(let endSample, let speechEndSample):
                commitTurn(endSample: endSample, endBy: "vad", speechEnd: wallClock(ofSample: speechEndSample))
            case .turnPending, .turnResumed:
                break
            }
        }
    }

    /// A sample of the audio timeline on the audio-arrival clock, as the client streams in real time.
    private func wallClock(ofSample sample: Int) -> Date {
        receivedAt.addingTimeInterval(-Double(receivedSamples - sample) / Double(Self.sampleRate))
    }

    /// Cuts the audio into ATD chunks, each stepped in order with whether the assistant is heard now.
    private func queueTurnChunks(_ samples: [Float], source: any RealtimeTurnEventSource) {
        chunkBuffer.append(contentsOf: samples)
        while true {
            let size = chunksQueued == 0 ? AtdConfig.chunkSamples + AtdConfig.chunkOverhangSamples : AtdConfig.chunkSamples
            guard chunkBuffer.count >= size else { return }
            let chunk = Array(chunkBuffer[..<size])
            chunkBuffer.removeFirst(size)
            chunksQueued += 1
            let arrived = now()
            let playing = activeResponse.map { !$0.cancelled } == true || arrived < playoutEnd
            turnQueue.async { [self] in stepTurn(chunk, playing: playing, arrived: arrived, source: source) }
        }
    }

    /// Turn queue: one ATD chunk, then its decision.
    private func stepTurn(_ chunk: [Float], playing: Bool, arrived: Date, source: any RealtimeTurnEventSource) {
        var token = AtdTurnToken.userSilent
        var failure: Error?
        do { token = try source.step(chunk, playing: playing) } catch { failure = error }
        lock.lock()
        defer { lock.unlock() }
        guard !closed else { return }
        if let failure, !turnStepFailed {
            // Logged once: every later chunk counts as silence.
            turnStepFailed = true
            log("Turn detection failed: \(failure)")
            emitError(.init("Turn detection failed: \(failure.localizedDescription)", code: "server_error"), clientEventID: nil)
        }
        decisionLags.append(now().timeIntervalSince(arrived))
        applyTurnEvent(token, chunk: chunk, playing: playing, arrived: arrived)
    }

    /// One chunk's ATD decision: its audio joins the open turn (or waits before one), then the event
    /// acts. Its voice token places the turn's speech on the wall clock: the chunk's audio ends at
    /// `arrived`. Call with `lock` held.
    private func applyTurnEvent(_ token: AtdTurnToken, chunk: [Float], playing: Bool, arrived: Date) {
        let chunkStart = decidedSamples
        let chunkBegan = arrived.addingTimeInterval(-Double(chunk.count) / Double(Self.sampleRate))
        decidedSamples += chunk.count
        let wasOpen = userItemID != nil
        if token.isVoice { lastVoiceAt = arrived }
        if wasOpen {
            if token.isVoice { timeline?.speechEnd = arrived }
            routeTurnAudio(chunk)
        } else {
            preTurn.append(contentsOf: chunk)
            if preTurn.count > Self.preTurnSamples { preTurn.removeFirst(preTurn.count - Self.preTurnSamples) }
            if token.isVoice {
                if voiceStartSample == nil {
                    voiceStartSample = chunkStart
                    voiceOnsetAt = chunkBegan
                }
                onsetQuiet = 0
            } else if voiceStartSample != nil {
                onsetQuiet += 1
                if onsetQuiet >= Self.onsetQuietChunks {
                    voiceStartSample = nil
                    voiceOnsetAt = nil
                }
            }
        }
        if token != .userSilent, token != .userSpeaking {
            log(String(format: "atd: %@ at %.2f s%@", token.rawValue, Double(decidedSamples) / Double(Self.sampleRate), playing ? " (playing)" : ""))
        }
        switch token {
        case .turnTaken:
            if !wasOpen { openTurn(chunkStart: chunkStart, chunkBegan: chunkBegan, arrived: arrived) }
        case .backchannel:
            // Over the assistant it is only an acknowledgment; otherwise the user took the floor.
            if playing {
                timeline?.backchannels += 1
            } else if !wasOpen {
                openTurn(chunkStart: chunkStart, chunkBegan: chunkBegan, arrived: arrived)
            }
        case .turnEndEager:
            if wasOpen || openVoicedTurn(chunkStart: chunkStart, chunkBegan: chunkBegan, arrived: arrived, playing: playing),
               draft == nil { startDraft() }
        case .turnResumed:
            if wasOpen {
                resumeTurn()
            } else {
                _ = openVoicedTurn(chunkStart: chunkStart, chunkBegan: chunkBegan, arrived: arrived, playing: playing)
            }
        case .turnEnd:
            if wasOpen || openVoicedTurn(chunkStart: chunkStart, chunkBegan: chunkBegan, arrived: arrived, playing: playing) {
                commitTurn(endSample: draft == nil ? decidedSamples : draftEndSample, endBy: "atd")
            }
        case .userSilent, .userSpeaking, .thirdParty:
            guard wasOpen else { break }
            if token.isVoice {
                turnQuiet = 0
            } else {
                turnQuiet += 1
                if turnQuiet >= Self.turnTimeoutChunks {
                    commitTurn(endSample: draft == nil ? decidedSamples : draftEndSample, endBy: "timeout")
                }
            }
        }
    }

    /// An end-of-turn event outside a session turn opens one only when the user spoke since the
    /// last, and never over the assistant: there only `turn_taken` is a barge-in.
    private func openVoicedTurn(chunkStart: Int, chunkBegan: Date, arrived: Date, playing: Bool) -> Bool {
        guard !playing, voiceStartSample != nil else { return false }
        openTurn(chunkStart: chunkStart, chunkBegan: chunkBegan, arrived: arrived)
        return true
    }

    /// Opens an ATD turn from just before its first voiced chunk; the audio since then joins it.
    private func openTurn(chunkStart: Int, chunkBegan: Date, arrived: Date) {
        let onset = voiceStartSample ?? chunkStart
        let start = max(decidedSamples - preTurn.count, onset - Self.turnPrefixSamples)
        let audio = Array(preTurn.suffix(decidedSamples - start))
        preTurn.removeAll(keepingCapacity: true)
        let speechStart = voiceOnsetAt ?? chunkBegan
        voiceStartSample = nil
        voiceOnsetAt = nil
        onsetQuiet = 0
        turnQuiet = 0
        userSpeechStarted(atSample: start, speechStart: speechStart, speechEnd: lastVoiceAt ?? arrived, source: "atd")
        routeTurnAudio(audio)
    }

    /// Audio of the open turn: to the captions, and to the Thinker unless a draft holds the turn.
    private func routeTurnAudio(_ audio: [Float]) {
        captions?.append(audio)
        if draft != nil {
            heldTurnAudio.append(contentsOf: audio)
        } else {
            feedBuffer.append(contentsOf: audio)
            if feedBuffer.count >= Self.sampleRate { flushFeed() }
        }
    }

    /// Eager end of turn: the user's message ends here for a draft reply, which says nothing yet.
    private func startDraft() {
        flushFeed()
        let response = Response(metadata: NSNull(), voice: config.voice ?? defaultVoice, draft: true)
        draft = response
        draftEndSample = decidedSamples
        let eager = now()
        timeline?.atdEager = eager
        log(String(format: "stage: atd_eager=%.1f", eager.timeIntervalSince1970 * 1_000))
        worker.async { [self] in
            if !userTurnFailed {
                do { try engine.finishUserTurn(speculative: true) } catch {
                    userTurnFailed = true
                    emitFromWorker(error)
                }
            }
            run(response)
        }
    }

    /// The user went on after an eager end: the draft goes, and so does the conversation it changed;
    /// the audio since the draft began continues the same message.
    private func resumeTurn() {
        guard let draft else { return }
        draft.cancelled = true
        draft.discarded = true
        self.draft = nil
        let resumed = now()
        timeline?.atdResumed.append(resumed)
        timeline?.draftsDiscarded += 1
        log(String(format: "stage: draft_discarded=%.1f", resumed.timeIntervalSince1970 * 1_000))
        worker.async { [self] in
            do { try engine.discardDraft() } catch { emitFromWorker(error) }
        }
        feedBuffer.append(contentsOf: heldTurnAudio)
        heldTurnAudio.removeAll(keepingCapacity: true)
        if feedBuffer.count >= Self.sampleRate { flushFeed() }
    }

    /// The user started talking: a reply in progress stops at once (barge-in) and a new user
    /// message opens. The previous turn's summary is logged first.
    private func userSpeechStarted(atSample startSample: Int, speechStart: Date, speechEnd: Date, source: String) {
        let started = now()
        if var previous = timeline {
            let live = activeResponse.map { !$0.cancelled && !$0.finished } == true
            if live || started < playoutEnd { previous.bargeIn = started }
            if live { previous.cancelled.append("barge_in") }
            log(previous.line)
        }
        if let response = activeResponse { response.cancelled = true }
        playoutEnd = .distantPast
        let itemID = "item_" + RealtimeWire.randomID()
        userItemID = itemID
        turnCount += 1
        timeline = RealtimeTurnTimeline(
            index: turnCount, itemID: itemID, speechSource: source, speechStart: speechStart, speechEnd: speechEnd
        )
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

    /// The user's turn ends at `endSample`: it is committed and answered, by the draft when there is one.
    /// `speechEnd`: where the speech ended on the wall clock, when the ATD's chunks did not place it.
    private func commitTurn(endSample: Int, endBy: String, speechEnd: Date? = nil) {
        guard let itemID = userItemID else { return }
        let committedDraft = draft
        if committedDraft == nil { flushFeed() }
        userItemID = nil
        let lags = decisionLags.map { $0 * 1_000 }
        decisionLags.removeAll()
        let stopped = now()
        timeline?.committed = stopped
        timeline?.endBy = endBy
        if let speechEnd { timeline?.speechEnd = speechEnd }
        log(String(format: "stage: speech_stopped=%.1f draft=%d", stopped.timeIntervalSince1970 * 1_000, committedDraft == nil ? 0 : 1)
            + (lags.isEmpty ? "" : String(format: "; ATD %d chunks, decision lag mean %.0f ms, max %.0f ms",
                                         lags.count, lags.reduce(0, +) / Double(lags.count), lags.max() ?? 0)))
        emit("input_audio_buffer.speech_stopped", ["audio_end_ms": endSample * 1_000 / Self.sampleRate, "item_id": itemID])
        emit("input_audio_buffer.committed", [
            "previous_item_id": lastCommittedItemID.map { $0 as Any } ?? NSNull(),
            "item_id": itemID,
        ])
        lastCommittedItemID = itemID
        captions?.endTurn()
        if let committedDraft {
            draft = nil
            heldTurnAudio.removeAll(keepingCapacity: true)
            worker.async { [self] in
                userTurnFailed = false
                engine.commitDraft()
            }
            timeline?.replyID = committedDraft.id
            timeline?.replyWasDraft = true
            commitDraft(committedDraft)
            return
        }
        worker.async { [self] in
            guard !userTurnFailed else { return }
            do { try engine.finishUserTurn(speculative: false) } catch {
                userTurnFailed = true
                emitFromWorker(error)
            }
        }
        // Every committed turn gets a response.
        timeline?.replyID = requestResponse(metadata: NSNull(), clientEventID: nil)?.id
    }

    // MARK: Responses

    /// `releasingHeldMessages`: the client asked, so the held messages go in first.
    @discardableResult
    private func requestResponse(metadata: Any, clientEventID: String?, releasingHeldMessages: Bool = false) -> Response? {
        if let active = activeResponse, !active.cancelled {
            emitError(.init(
                "Conversation already has an active response in progress.", code: "conversation_already_has_active_response"
            ), clientEventID: clientEventID)
            return nil
        }
        guard userItemID == nil else {
            emitError(.init(
                "The user is speaking; a response starts once their turn is committed.", code: "user_speaking"
            ), clientEventID: clientEventID)
            return nil
        }
        if releasingHeldMessages { releaseHeldMessages() }
        let previous = activeResponse
        let response = Response(metadata: metadata, voice: config.voice ?? defaultVoice)
        activeResponse = response
        after(previous) { [self] in
            emit("response.created", ["response": responseJSON(response, status: "in_progress", output: [])])
        }
        worker.async { [self] in run(response) }
        return response
    }

    /// Starts the next response on the wire now, or once `previous` (cut off, still on the worker)
    /// has sent its `response.done`: Oppi tracks one response at a time, and a cut reply that
    /// handed off still sends its function call. Call with `lock` held.
    private func after(_ previous: Response?, _ start: @escaping () -> Void) {
        if let previous, !previous.finished {
            previous.then = start
        } else {
            start()
        }
    }

    /// The draft becomes the turn's response: created now, then what it has said so far, then
    /// the rest as it comes. Call with `lock` held.
    private func commitDraft(_ response: Response) {
        let previous = activeResponse
        activeResponse = response
        after(previous) { [self] in
            emit("response.created", ["response": responseJSON(response, status: "in_progress", output: [])])
            let held = response.held ?? []
            response.held = nil
            for item in held {
                switch item {
                case .transcript(let delta): emitTranscript(response, delta)
                case .audio(let pcm): sendAudio(response, pcm)
                }
            }
            if let outcome = response.outcome { finish(response, reply: outcome.reply, failure: outcome.failure) }
        }
    }

    /// Call with `lock` held.
    private func emitTranscript(_ response: Response, _ delta: String) {
        emit("response.output_audio_transcript.delta", [
            "response_id": response.id, "item_id": response.itemID,
            "output_index": 0, "content_index": 0, "delta": delta,
        ])
    }

    /// Call with `lock` held.
    private func sendAudio(_ response: Response, _ pcm: Data) {
        let sentAt = now()
        if !response.sentAudio {
            response.sentAudio = true
            log(String(format: "stage: first_socket_audio=%.1f", sentAt.timeIntervalSince1970 * 1_000))
        }
        playoutEnd = max(playoutEnd, sentAt).addingTimeInterval(Double(pcm.count) / Double(2 * RealtimeVoiceConfig.outputRate))
        if let turn = timeline {
            if turn.replyID == response.id {
                if turn.firstAudio == nil { timeline?.firstAudio = sentAt }
                timeline?.playoutEnd = playoutEnd
            } else if turn.piResponseID == response.id {
                if turn.piFirstAudio == nil { timeline?.piFirstAudio = sentAt }
                timeline?.piPlayoutEnd = playoutEnd
            }
        }
        if config.outputBinary {
            sendBinary(pcm)
        } else {
            emit("response.output_audio.delta", [
                "response_id": response.id, "item_id": response.itemID,
                "output_index": 0, "content_index": 0, "delta": pcm.base64EncodedString(),
            ])
        }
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
        if !userTurnFailed {
            do {
                reply = try engine.respond(
                    voice: response.voice,
                    cut: { [self] in
                        lock.lock()
                        defer { lock.unlock() }
                        if closed || response.discarded { return .dropped }
                        return response.cancelled ? .bargeIn : .none
                    },
                    onAudio: { [self] pcm in
                        lock.lock()
                        defer { lock.unlock() }
                        guard !response.cancelled, !closed else { return }
                        if response.held != nil {
                            response.held?.append(.audio(pcm))
                        } else {
                            sendAudio(response, pcm)
                        }
                    },
                    onSpeech: { [self] text in
                        lock.lock()
                        defer { lock.unlock() }
                        guard !response.cancelled, !closed else { return }
                        response.spoken.append(text)
                        let delta = (response.spoken.count > 1 ? " " : "") + text
                        if response.held != nil {
                            response.held?.append(.transcript(delta))
                        } else {
                            emitTranscript(response, delta)
                        }
                    }
                )
            } catch {
                failure = error
            }
        }
        // A draft's turn may still resume, and its failure must keep the rest of the turn out.
        if !response.isDraft { userTurnFailed = false }
        lock.lock()
        defer { lock.unlock() }
        finish(response, reply: reply, failure: failure)
    }

    /// `response.done`, once per response; a draft's waits for its commit. Call with `lock` held.
    private func finish(_ response: Response, reply: RealtimeVoiceReply?, failure: Error?) {
        guard !response.finished else { return }
        if response.discarded {
            response.finished = true
            return
        }
        if response.held != nil {
            response.outcome = (reply, failure)
            return
        }
        response.finished = true
        if activeResponse === response { activeResponse = nil }
        if let reply, timeline?.replyID == response.id { timeline?.stages = reply.stages }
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
        // A reply the user cut off has a call only when its hand-off had begun: that stands.
        for call in reply?.toolCalls ?? [] {
            let callID = "call_" + RealtimeWire.randomID()
            let itemID = "item_" + RealtimeWire.randomID()
            let arguments = realtimeToolArguments(call, types: config.tools.first { $0.name == call.name }?.parameterTypes ?? [:])
            callIDs.insert(callID)
            if timeline?.replyID == response.id, timeline?.delegateSent == nil { timeline?.delegateSent = now() }
            emit("response.function_call_arguments.done", [
                "response_id": response.id, "item_id": itemID, "output_index": output.count,
                "call_id": callID, "name": call.name, "arguments": arguments,
            ])
            output.append([
                "id": itemID, "type": "function_call", "status": "completed",
                "call_id": callID, "name": call.name, "arguments": arguments,
            ])
        }
        emit("response.done", ["response": responseJSON(response, status: status, output: output)])
        if let next = response.then {
            response.then = nil
            next()
        }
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
        if let turn = timeline, fields["item_id"] as? String == turn.itemID {
            let at = now()
            let transcript = fields["transcript"] as? String ?? ""
            if type.hasSuffix(".updated") {
                if turn.captionFirst == nil { timeline?.captionFirst = at }
                if turn.committed == nil {
                    timeline?.captionLastBeforeCommit = at
                    timeline?.captionAtCommit = transcript
                }
            } else if type.hasSuffix(".completed") {
                timeline?.captionCompleted = at
                timeline?.captionFinal = transcript
            }
        }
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
