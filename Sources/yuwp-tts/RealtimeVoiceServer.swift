import FishRealtime
import Foundation
@preconcurrency import MLX
import NativeASR
import NativeTTS
import YuwpHTTPServerSupport
import YuwpRealtimeSupport

// `/v1/realtime` on the Drama 3 server: speech-to-speech with the Fish Realtime1 Thinker.
// The Thinker, Silero VAD and Smart Turn load on the first connection and stay resident; all
// GPU work shares the server's inference gate with the speech endpoints.

private func realtimeLog(_ message: String) {
    fputs("[realtime] \(message)\n", stderr)
}

/// `--thinker`, or the installed 8-bit Thinker when it is there.
func realtimeThinkerURL(_ path: String?) -> URL? {
    if let path { return URL(fileURLWithPath: path).standardizedFileURL }
    guard let support = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first else { return nil }
    let url = support.appendingPathComponent("Yuwp/models/realtime1-thinker-mlx-8bit", isDirectory: true)
    return inspectRealtime1ModelDirectory(url) == .unknown ? nil : url
}

final class RealtimeVoiceServer: @unchecked Sendable {
    /// Each socket holds its own conversation cache, and they take turns on one GPU.
    static let maxConnections = 2

    private let loader: ThinkerVoiceLoader
    private let sockets: RealtimeSocketServer

    init(state: Drama3HTTPState, thinkerURL: URL?) {
        let loader = ThinkerVoiceLoader(state: state, thinkerURL: thinkerURL)
        self.loader = loader
        sockets = RealtimeSocketServer(
            maxConnections: Self.maxConnections, label: "realtime voice", log: { realtimeLog($0) }
        ) { connection in loader.makeSession(connection) }
    }

    private static func classify(_ request: HTTPRequest) -> RealtimeEndpoint.Classification {
        RealtimeEndpoint.classify(method: request.method, rawPath: request.path, headers: request.headers) { query in
            query["intent"] == "transcription"
                ? "Transcription sessions are served by yuwp-asr (/v1/realtime?intent=transcription on its port)."
                : nil
        }
    }

    /// A valid upgrade with a free slot and a Thinker to load: the socket's runner.
    func takeover(_ request: HTTPRequest) -> HTTPConnectionTakeover? {
        guard case .upgrade(let accept, let subprotocol) = Self.classify(request),
              loader.thinkerURL != nil, sockets.reserveConnection()
        else { return nil }
        return { [sockets] fd, _ in
            sockets.serve(fd: fd, accept: accept, subprotocol: subprotocol, initialBytes: Data())
        }
    }

    /// The HTTP answer for a `/v1/realtime` request `takeover` did not take; nil for other paths.
    func rejection(for request: HTTPRequest) -> HTTPResponse? {
        let rejection: RealtimeEndpoint.Rejection
        switch Self.classify(request) {
        case .notRealtime:
            return nil
        case .reject(let reason):
            rejection = reason
        case .upgrade:
            rejection = loader.thinkerURL == nil
                ? .init(status: 503, message: "No Realtime1 Thinker: install realtime1-thinker-mlx-8bit in Yuwp's models folder or pass --thinker <dir>.")
                : sockets.capacityRejection
        }
        return HTTPResponse(
            status: rejection.status, contentType: "application/json", body: RealtimeEndpoint.errorBody(rejection.message),
            headers: rejection.headers.map { ($0.name, $0.value) }
        )
    }

    func closeAll() {
        sockets.closeAll()
    }
}

/// What every realtime socket shares once loaded.
final class ThinkerVoiceRuntime: @unchecked Sendable {
    let thinker: Realtime1Thinker
    let vad: SileroVAD
    let vadLock = NSLock()
    let smartTurn: SmartTurn?

    init(thinker: Realtime1Thinker, vad: SileroVAD, smartTurn: SmartTurn?) {
        self.thinker = thinker
        self.vad = vad
        self.smartTurn = smartTurn
    }
}

final class ThinkerVoiceLoader: @unchecked Sendable {
    let state: Drama3HTTPState
    let thinkerURL: URL?
    private let lock = NSLock()
    private var runtime: ThinkerVoiceRuntime?

    init(state: Drama3HTTPState, thinkerURL: URL?) {
        self.state = state
        self.thinkerURL = thinkerURL
    }

    /// The loaded runtime; the first caller loads it (others wait). A failed load is retried by
    /// the next connection.
    private func loadedRuntime() throws -> ThinkerVoiceRuntime {
        lock.lock()
        defer { lock.unlock() }
        if let runtime { return runtime }
        guard let thinkerURL else { throw Realtime1Error.missingWeights("no Thinker directory") }
        let start = Date()
        let vad = try SileroVAD()
        let smartTurn: SmartTurn?
        do {
            let loaded = try SmartTurn()
            _ = try loaded.completionProbability([])
            smartTurn = loaded
        } catch {
            realtimeLog("Smart Turn unavailable (semantic_vad off): \(error.localizedDescription)")
            smartTurn = nil
        }
        final class Box: @unchecked Sendable { var result: Result<Realtime1Thinker, Error>? }
        let box = Box()
        try state.gate.runBlocking {
            let done = DispatchSemaphore(value: 0)
            Task {
                do { box.result = .success(try await Realtime1Thinker.load(directory: thinkerURL)) } catch { box.result = .failure(error) }
                done.signal()
            }
            done.wait()
        }
        guard let thinker = try box.result?.get() else { throw Realtime1Error.missingWeights(thinkerURL.path) }
        let loaded = ThinkerVoiceRuntime(thinker: thinker, vad: vad, smartTurn: smartTurn)
        runtime = loaded
        realtimeLog(String(
            format: "Realtime1 Thinker (%@-bit) loaded from %@ in %.1fs",
            thinker.config.quantizationBits.map(String.init) ?? "16", thinkerURL.path, Date().timeIntervalSince(start)
        ))
        return loaded
    }

    func makeSession(_ connection: WebSocketConnection) -> any RealtimeSocketSession {
        let runtime: ThinkerVoiceRuntime
        do {
            runtime = try loadedRuntime()
        } catch {
            realtimeLog("Thinker load failed: \(error.localizedDescription)")
            return UnavailableRealtimeSession(message: "The Realtime1 Thinker could not be loaded: \(error.localizedDescription)") {
                connection.sendText($0)
            }
        }
        let state = state
        return RealtimeVoiceSession(
            engine: ThinkerVoiceEngine(runtime: runtime, state: state),
            scorer: SileroRealtimeScorer(vad: runtime.vad, lock: runtime.vadLock),
            turnScorer: runtime.smartTurn,
            defaultVoice: state.defaultVoice,
            voiceExists: { id in
                guard VoiceLibrary.isValidID(id), let record = try? state.voiceLibrary.get(id) else { return false }
                return state.voiceLibrary.isUsable(record, backend: .drama3)
            },
            sendText: { connection.sendText($0) },
            sendBinary: { connection.sendBinary($0) },
            log: { realtimeLog($0) }
        )
    }
}

/// A socket whose model could not load: one `error`, then nothing.
private final class UnavailableRealtimeSession: RealtimeSocketSession {
    private let message: String
    private let send: (String) -> Void

    init(message: String, send: @escaping (String) -> Void) {
        self.message = message
        self.send = send
    }

    func start() {
        if let text = RealtimeWire.encode("error", RealtimeWire.errorFields(.init(message, code: "model_unavailable"), clientEventID: nil)) {
            send(text)
        }
    }

    func handle(text: String) {}
    func handle(binary: Data) {}
    func close() {}
    func waitUntilIdle() {}
}

/// The Thinker conversation of one socket, spoken with the server's Drama 3.
final class ThinkerVoiceEngine: RealtimeVoiceEngine {
    private let runtime: ThinkerVoiceRuntime
    private let state: Drama3HTTPState
    private let session: Realtime1Session
    /// Without any saved voice, the first sentence spoken becomes the session's voice.
    private var learnedVoice: Drama3EncodedReference?
    private var blocks: [Realtime1BlockTiming] = []
    private var finalBlock: Realtime1BlockTiming?
    /// When the last user turn's end reached the model.
    private var turnEnded: Date?

    init(runtime: ThinkerVoiceRuntime, state: Drama3HTTPState) {
        self.runtime = runtime
        self.state = state
        session = runtime.thinker.makeSession()
    }

    /// Prefills the new system prompt right away, so the first user turn does not wait for it.
    func configure(instructions: String?, tools: [String]) throws {
        try session.setSystem(instructions: instructions, tools: tools)
        try state.gate.runBlocking { try session.prefillMessages() }
    }

    func beginUserTurn() throws {
        blocks.removeAll()
        finalBlock = nil
        try state.gate.runBlocking { try session.beginUserAudio() }
    }

    func feedUserAudio(_ samples: [Float]) throws {
        let timings = try state.gate.runBlocking { try session.feed(samples) }
        blocks += timings
    }

    func finishUserTurn() throws {
        turnEnded = Date()
        finalBlock = try state.gate.runBlocking { try session.finishUserAudio() }
    }

    func addUserText(_ text: String) throws {
        blocks.removeAll()
        finalBlock = nil
        turnEnded = Date()
        try session.addUserText(text)
    }

    func addToolOutput(_ output: String) throws {
        try session.addToolOutput(output)
    }

    func respond(
        voice: String?,
        isCancelled: @escaping () -> Bool,
        onAudio: @escaping ([Float]) -> Void,
        onSpeech: @escaping (String) -> Void
    ) throws -> RealtimeVoiceReply {
        try state.gate.runBlocking { try respondInGate(voice: voice, isCancelled: isCancelled, onAudio: onAudio, onSpeech: onSpeech) }
    }

    private func respondInGate(
        voice: String?,
        isCancelled: @escaping () -> Bool,
        onAudio: @escaping ([Float]) -> Void,
        onSpeech: @escaping (String) -> Void
    ) throws -> RealtimeVoiceReply {
        let drama3 = state.engine
        let start = turnEnded ?? Date()
        MLX.Memory.peakMemory = 0
        var reference = try voice.map { try state.reference(voiceID: $0, speaker: 0) } ?? learnedVoice
        let decoder = try session.beginReply()
        let tokenizer = runtime.thinker.tokenizer
        var tokens: [Int] = []
        var text = ""
        var reply = Realtime1ReplyText()
        var queue: [String] = []
        var spoken: [String] = []
        var decoding = true
        var firstToken: Double?
        var firstAudio: Double?
        var audioStart: Date?
        var audioSeconds = 0.0
        var ttsSeconds = 0.0
        let resampler = try StreamingResampler(sourceRate: drama3.sampleRate, targetRate: RealtimeVoiceConfig.outputRate)

        /// One decode step; queues the sentences it completes.
        func step() {
            guard let token = decoder.next() else {
                decoding = false
                queue += reply.finish()
                return
            }
            if firstToken == nil { firstToken = Date().timeIntervalSince(start) }
            tokens.append(token)
            text = tokenizer.decode(tokens: tokens, skipSpecialTokens: false)
            queue += reply.update(text)
        }

        func emit(_ samples: [Float]) {
            guard !samples.isEmpty else { return }
            if firstAudio == nil { firstAudio = Date().timeIntervalSince(start) }
            if audioStart == nil { audioStart = Date() }
            audioSeconds += Double(samples.count) / Double(RealtimeVoiceConfig.outputRate)
            onAudio(samples)
        }

        speaking: while !isCancelled() {
            if queue.isEmpty {
                guard decoding else { break }
                step()
                continue
            }
            let chunk = queue.removeFirst()
            onSpeech(chunk)
            spoken.append(chunk)
            let ttsStart = Date()
            do {
                let result = try drama3.synthesize(
                    text: chunk,
                    encodedReferences: reference.map { [$0] } ?? [],
                    sampling: state.defaultSampling(forChunk: chunk),
                    stream: Drama3StreamOptions(),
                    onAudio: { emit(resampler.process($0)) },
                    shouldStop: {
                        if isCancelled() { return true }
                        // Keep decoding while this sentence plays, as long as the audio stays
                        // ahead of real time.
                        if decoding, let audioStart,
                           audioSeconds - Date().timeIntervalSince(audioStart) > Self.interleaveLeadSeconds {
                            step()
                        }
                        return false
                    }
                )
                if reference == nil {
                    let codes = drama3.encodeReference(Drama3Reference(transcript: chunk, samples: result.samples))
                    learnedVoice = Drama3EncodedReference(transcript: "<|speaker:0|> \(chunk)", codes: codes)
                    reference = learnedVoice
                }
            } catch is CancellationError {
                ttsSeconds += Date().timeIntervalSince(ttsStart)
                break speaking
            }
            ttsSeconds += Date().timeIntervalSince(ttsStart)
        }
        let cancelled = isCancelled()
        if !cancelled { emit(resampler.finish()) }
        decoder.cancel()

        var turn = Realtime1AssistantTurn(decoded: text)
        if cancelled {
            // The user cut in: the conversation keeps what was said, and no tool call.
            turn.content = spoken.joined(separator: " ")
            turn.toolCalls = []
        }
        try session.addAssistant(turn)

        let feeds = blocks.map { ($0.encodeSeconds + $0.prefillSeconds) * 1_000 }
        let generation = decoder.generation
        let footprint = processFootprint()
        realtimeLog(String(
            format: "turn: %d blocks (feed mean %.0f ms, max %.0f ms), final %.0f ms; first token %.0f ms, first audio %.0f ms; "
                + "%d tokens at %.1f tok/s (%@); Drama 3 %.2fs audio in %.2fs; %d tool calls; MLX peak %.1f GB, footprint %.1f GB (peak %.1f GB)",
            feeds.count, feeds.isEmpty ? 0 : feeds.reduce(0, +) / Double(feeds.count), feeds.max() ?? 0,
            finalBlock.map { ($0.encodeSeconds + $0.prefillSeconds) * 1_000 } ?? 0,
            (firstToken ?? -1) * 1_000, (firstAudio ?? -1) * 1_000,
            generation.tokens.count, Double(generation.tokens.count) / max(generation.decodeSeconds, 1e-9),
            cancelled ? "cancelled" : generation.finishReason.rawValue,
            audioSeconds, ttsSeconds, turn.toolCalls.count,
            Double(MLX.Memory.peakMemory) / 1e9, Double(footprint.current) / 1e9, Double(footprint.peak) / 1e9
        ))
        turnEnded = nil
        return RealtimeVoiceReply(toolCalls: turn.toolCalls)
    }

    /// Decode steps run between Drama 3 frames only while this much audio is already queued
    /// beyond real time, so the sentence playing never starves.
    static let interleaveLeadSeconds = 0.3
}
