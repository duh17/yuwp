import FishRealtime
import Foundation
@preconcurrency import MLX
import NativeASR
import NativeTTS
import YuwpHTTPServerSupport
import YuwpRealtimeSupport

// `yuwp-tts serve --realtime`: `/v1/realtime` speech-to-speech with the Fish Realtime1 Thinker and
// no TTS model of its own. The Realtime1-Mini-ATD takes turns (or Silero server VAD, for A/B), the
// Thinker listens and answers, and a Yuwp TTS server speaks each sentence over HTTP. The models
// load on the first connection and unload after `--idle-unload-seconds` with no socket open.

private func realtimeLog(_ message: String) {
    fputs("[realtime] \(message)\n", stderr)
}

/// `YUWP_DIAGNOSTIC_LOGGING`, as yuwp-asr reads it: on, the log also quotes what replies said.
private let realtimeDiagnosticLogging: Bool = {
    let raw = ProcessInfo.processInfo.environment["YUWP_DIAGNOSTIC_LOGGING"]?
        .trimmingCharacters(in: .whitespacesAndNewlines)
        .lowercased()
    return raw == "1" || raw == "true" || raw == "yes" || raw == "on"
}()

private func modelsDirectory(_ name: String) -> URL? {
    FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first?
        .appendingPathComponent("Yuwp/models/\(name)", isDirectory: true)
}

/// `--thinker`, or the installed 8-bit Thinker when it is there.
func realtimeThinkerURL(_ path: String?) -> URL? {
    if let path { return URL(fileURLWithPath: path).standardizedFileURL }
    guard let url = modelsDirectory("realtime1-thinker-mlx-8bit") else { return nil }
    return inspectRealtime1ModelDirectory(url) == .unknown ? nil : url
}

/// `--atd`, or the downloaded `fishaudio/realtime1-mini-atd` snapshot: the one `refs/main` names,
/// else the newest.
func realtimeAtdURL(_ path: String?, hubCache: URL = FileManager.default.homeDirectoryForCurrentUser
    .appendingPathComponent(".cache/huggingface/hub", isDirectory: true)) -> URL? {
    if let path { return URL(fileURLWithPath: path).standardizedFileURL }
    let repo = hubCache.appendingPathComponent("models--fishaudio--realtime1-mini-atd", isDirectory: true)
    let snapshots = repo.appendingPathComponent("snapshots", isDirectory: true)
    func complete(_ url: URL) -> Bool {
        FileManager.default.fileExists(atPath: url.appendingPathComponent("model.safetensors.index.json").path)
    }
    if let main = try? String(contentsOf: repo.appendingPathComponent("refs/main"), encoding: .utf8)
        .trimmingCharacters(in: .whitespacesAndNewlines), !main.isEmpty {
        let url = snapshots.appendingPathComponent(main, isDirectory: true)
        if complete(url) { return url }
    }
    let revisions = (try? FileManager.default.contentsOfDirectory(
        at: snapshots, includingPropertiesForKeys: [.contentModificationDateKey]
    )) ?? []
    func modified(_ url: URL) -> Date {
        (try? url.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
    }
    return revisions.filter(complete).max { modified($0) < modified($1) }
}

/// `--tts-endpoint` (default the Qwen3-TTS lane, `http://127.0.0.1:7937`); nil off this Mac.
func realtimeTTSEndpoint(_ raw: String?) -> URL? {
    let text = raw ?? "http://127.0.0.1:7937"
    guard let url = URL(string: text), url.scheme == "http", RealtimeVoiceServer.isLoopbackOrigin(text) else { return nil }
    return url
}

/// A reply's outcome for the log: how many words it said (for a reply cut off, how many it decoded
/// and how many of those were spoken), its tool calls parsed and opened, and whether tool-call
/// markup failed to parse. `diagnostic` also quotes the speech and that markup, which can hold the
/// user's own words, so it stays off in the always-on log. Never the reasoning.
func realtimeReplyOutcome(decoded text: String, turn: Realtime1AssistantTurn, spoken: [String]?, diagnostic: Bool) -> String {
    guard let close = text.range(of: "</think>") else { return "still reasoning when it ended; 0 tool calls" }
    let body = text[close.upperBound...]
    let markup = body.firstIndex(of: "<")
    let said = body[..<(markup ?? body.endIndex)].trimmingCharacters(in: .whitespacesAndNewlines)
    let opened = body.components(separatedBy: "<tool_call>").count - 1
    let unparsed = markup != nil && (opened != turn.toolCalls.count || turn.content.contains("<"))
    func words(_ text: String) -> Int { text.split(whereSeparator: \.isWhitespace).count }
    let spokenText = spoken?.joined(separator: " ")
    var line = spokenText.map { "decoded \(words(said)) words, spoke \(words($0)) words" } ?? "said \(words(said)) words"
    line += "; \(turn.toolCalls.count) tool calls parsed, \(opened) opened; unparsed markup \(unparsed ? "yes" : "no")"
    guard diagnostic else { return line }
    line += "; \(spokenText == nil ? "said" : "decoded") \(said.debugDescription)"
    if let spokenText { line += "; spoken \(spokenText.debugDescription)" }
    if unparsed, let markup { line += "; unparsed \(String(body[markup...].prefix(400)).debugDescription)" }
    return line
}

enum RealtimeTurnDetectorChoice: String {
    /// Realtime1-Mini-ATD for `server_vad` and `semantic_vad` alike.
    case atd
    /// Silero server VAD and Smart Turn semantic VAD, as the client asks.
    case vad
}

/// MLX is not thread-safe: the Thinker's prefills and decode steps and the ATD's chunks take turns
/// here, first come first served, so an ATD chunk waits for at most one decode step.
final class MLXWorkQueue: @unchecked Sendable {
    private let condition = NSCondition()
    private var nextTicket = 0
    private var serving = 0

    func run<T>(_ body: () throws -> T) rethrows -> T {
        condition.lock()
        let ticket = nextTicket
        nextTicket += 1
        while serving != ticket { condition.wait() }
        condition.unlock()
        defer {
            condition.lock()
            serving += 1
            condition.broadcast()
            condition.unlock()
        }
        return try body()
    }
}

/// A value loaded on first use and dropped after `idleSeconds` with no lease held.
final class IdleUnloadingResource<Value: AnyObject>: @unchecked Sendable {
    /// Keeps the value loaded while held; dropping it lets the idle timer start.
    final class Lease: @unchecked Sendable {
        let value: Value
        private let release: () -> Void

        init(value: Value, release: @escaping () -> Void) {
            self.value = value
            self.release = release
        }

        deinit { release() }
    }

    private let idleSeconds: Double
    private let load: () throws -> Value
    private let didUnload: () -> Void
    /// One acquire at a time, held through a load; `lock` stays free for `isLoaded` meanwhile.
    private let acquireLock = NSLock()
    private let lock = NSLock()
    private var value: Value?
    private var leases = 0
    /// Bumped by every acquire, so an idle timer armed before it does nothing.
    private var generation = 0

    init(idleSeconds: Double, load: @escaping () throws -> Value, didUnload: @escaping () -> Void) {
        self.idleSeconds = idleSeconds
        self.load = load
        self.didUnload = didUnload
    }

    var isLoaded: Bool {
        lock.lock()
        defer { lock.unlock() }
        return value != nil
    }

    /// The value, loading it first when it is not loaded; a failed load is retried next time.
    func acquire() throws -> Lease {
        acquireLock.lock()
        defer { acquireLock.unlock() }
        lock.lock()
        generation += 1
        let current = value
        if current != nil { leases += 1 }
        lock.unlock()
        let loaded: Value
        if let current {
            loaded = current
        } else {
            // A pending idle unload sees the bumped generation and leaves the new value alone.
            loaded = try load()
            lock.lock()
            value = loaded
            leases += 1
            lock.unlock()
        }
        return Lease(value: loaded) { [weak self] in self?.release() }
    }

    private func release() {
        lock.lock()
        defer { lock.unlock() }
        leases -= 1
        guard leases == 0 else { return }
        let armed = generation
        DispatchQueue.global().asyncAfter(deadline: .now() + idleSeconds) { [weak self] in self?.unload(ifStill: armed) }
    }

    private func unload(ifStill armed: Int) {
        lock.lock()
        guard leases == 0, generation == armed, value != nil else {
            lock.unlock()
            return
        }
        value = nil
        lock.unlock()
        didUnload()
    }
}

/// The models every socket shares while loaded.
final class RealtimeVoiceRuntime: @unchecked Sendable {
    let thinker: Realtime1Thinker
    let atd: AtdTurnDetector?
    let vad: SileroVAD?
    let vadLock = NSLock()
    let smartTurn: SmartTurn?

    init(thinker: Realtime1Thinker, atd: AtdTurnDetector?, vad: SileroVAD?, smartTurn: SmartTurn?) {
        self.thinker = thinker
        self.atd = atd
        self.vad = vad
        self.smartTurn = smartTurn
    }
}

struct RealtimeVoiceServerOptions {
    var thinkerURL: URL
    var atdURL: URL?
    var turnDetector: RealtimeTurnDetectorChoice
    var ttsEndpoint: URL
    var captionsEndpoint: URL
    var defaultVoice: String?
    var idleUnloadSeconds: Double
}

final class RealtimeVoiceServer: @unchecked Sendable {
    /// Each socket holds its own conversation cache and ATD stream, and they take turns on one GPU.
    static let maxConnections = 2
    /// The Fish Live Voice lane; `serve --realtime` must not default to the TTS port it speaks through.
    static let defaultPort: UInt16 = 7939

    let options: RealtimeVoiceServerOptions
    let mlx = MLXWorkQueue()
    let speech: HTTPSpeechSynthesizer
    private var models: IdleUnloadingResource<RealtimeVoiceRuntime>!
    private var sockets: RealtimeSocketServer!
    private let statsLock = NSLock()
    private var lastLoadSeconds: Double?

    init(options: RealtimeVoiceServerOptions) {
        self.options = options
        speech = HTTPSpeechSynthesizer(endpoint: options.ttsEndpoint)
        models = IdleUnloadingResource(
            idleSeconds: options.idleUnloadSeconds,
            load: { [unowned self] in try loadRuntime() },
            didUnload: { [unowned self] in
                mlx.run { MLX.Memory.clearCache() }
                let footprint = processFootprint()
                realtimeLog(String(
                    format: "Unloaded the Thinker and ATD after %.0f s idle; MLX active %.2f GB, footprint %.2f GB",
                    options.idleUnloadSeconds, Double(MLX.Memory.activeMemory) / 1e9, Double(footprint.current) / 1e9
                ))
            }
        )
        sockets = RealtimeSocketServer(
            maxConnections: Self.maxConnections, label: "realtime voice", log: { realtimeLog($0) }
        ) { [unowned self] connection in makeSession(connection) }
    }

    static func classify(_ request: HTTPRequest) -> RealtimeEndpoint.Classification {
        let classification = RealtimeEndpoint.classify(method: request.method, rawPath: request.path, headers: request.headers) { query in
            query["intent"] == "transcription"
                ? "Transcription sessions are served by yuwp-asr (/v1/realtime?intent=transcription on its port)."
                : nil
        }
        // Browsers send an Origin with every WebSocket and no CORS preflight guards it: a page from
        // anywhere else must not speak through the user's voices. Native clients send none.
        if case .upgrade = classification, let origin = request.headers["origin"], !isLoopbackOrigin(origin) {
            return .reject(.init(status: 403, message: "Cross-origin WebSocket connections are not allowed."))
        }
        return classification
    }

    /// An origin served from this Mac: localhost, 127.0.0.0/8 or [::1].
    static func isLoopbackOrigin(_ origin: String) -> Bool {
        guard let host = URLComponents(string: origin)?.host?.lowercased() else { return false }
        let bare = host.hasPrefix("[") && host.hasSuffix("]") ? String(host.dropFirst().dropLast()) : host
        if bare == "localhost" || bare == "::1" { return true }
        let octets = bare.split(separator: ".", omittingEmptySubsequences: false)
        return octets.count == 4 && octets[0] == "127" && octets.allSatisfy { UInt8($0) != nil }
    }

    /// A valid upgrade with a free slot: the socket's runner.
    func takeover(_ request: HTTPRequest) -> HTTPConnectionTakeover? {
        guard case .upgrade(let accept, let subprotocol) = Self.classify(request), sockets.reserveConnection() else { return nil }
        return { [sockets] fd, _ in
            sockets?.serve(fd: fd, accept: accept, subprotocol: subprotocol, initialBytes: Data())
        }
    }

    func handle(_ request: HTTPRequest) -> HTTPResponse {
        let rejection: RealtimeEndpoint.Rejection
        switch Self.classify(request) {
        case .notRealtime:
            let path = request.path.split(separator: "?").first.map(String.init) ?? request.path
            guard path == "/v1/info" else { return jsonResponse(status: 404, ["error": "unknown endpoint: \(request.method) \(path)"]) }
            guard request.method == "GET" else { return jsonResponse(status: 405, ["error": "method not allowed"]) }
            return jsonResponse(status: 200, info())
        case .reject(let reason):
            rejection = reason
        case .upgrade:
            rejection = sockets.capacityRejection
        }
        return HTTPResponse(
            status: rejection.status, contentType: "application/json", body: RealtimeEndpoint.errorBody(rejection.message),
            headers: rejection.headers.map { ($0.name, $0.value) }
        )
    }

    private func info() -> [String: Any] {
        let footprint = processFootprint()
        statsLock.lock()
        let loadSeconds = lastLoadSeconds
        statsLock.unlock()
        var info: [String: Any] = [
            "status": "ready",
            "service": "yuwp-tts",
            "backend": "realtime",
            "models_loaded": models.isLoaded,
            "thinker": options.thinkerURL.path,
            "turn_detector": options.turnDetector.rawValue,
            "tts_endpoint": options.ttsEndpoint.absoluteString,
            "captions_endpoint": options.captionsEndpoint.absoluteString,
            "idle_unload_seconds": options.idleUnloadSeconds,
            "memory": mlxMemoryInfo(),
            "footprint_bytes": footprint.current,
            "footprint_peak_bytes": footprint.peak,
        ]
        if let atd = options.atdURL { info["atd"] = atd.path }
        if let voice = options.defaultVoice { info["default_voice"] = voice }
        if let loadSeconds { info["last_load_seconds"] = loadSeconds }
        return info
    }

    func closeAll() {
        sockets.closeAll()
    }

    private func loadRuntime() throws -> RealtimeVoiceRuntime {
        let start = Date()
        let thinkerURL = options.thinkerURL
        let atd: AtdTurnDetector?
        var vad: SileroVAD?
        var smartTurn: SmartTurn?
        switch options.turnDetector {
        case .atd:
            guard let atdURL = options.atdURL else { throw Realtime1Error.missingWeights("no Realtime1-Mini-ATD directory (--atd)") }
            atd = try mlx.run {
                let detector = try AtdTurnDetector.load(directory: atdURL)
                try detector.warmup()
                return detector
            }
        case .vad:
            atd = nil
            vad = try SileroVAD()
            do {
                let loaded = try SmartTurn()
                _ = try loaded.completionProbability([])
                smartTurn = loaded
            } catch {
                realtimeLog("Smart Turn unavailable (semantic_vad off): \(error.localizedDescription)")
            }
        }
        final class Box: @unchecked Sendable { var result: Result<Realtime1Thinker, Error>? }
        let box = Box()
        mlx.run {
            let done = DispatchSemaphore(value: 0)
            Task {
                do { box.result = .success(try await Realtime1Thinker.load(directory: thinkerURL)) } catch { box.result = .failure(error) }
                done.signal()
            }
            done.wait()
        }
        guard let thinker = try box.result?.get() else { throw Realtime1Error.missingWeights(thinkerURL.path) }
        // One short turn builds the Metal kernels, so the first call's reply does not pay for them.
        try mlx.run {
            let session = thinker.makeSession()
            try session.beginUserAudio()
            _ = try session.feed([Float](repeating: 0, count: Realtime1Config.sampleRate))
            _ = try session.finishUserAudio()
            let decoder = try session.beginReply()
            for _ in 0 ..< 4 { _ = decoder.next() }
            decoder.cancel()
            MLX.Memory.clearCache()
        }
        let seconds = Date().timeIntervalSince(start)
        statsLock.lock()
        lastLoadSeconds = seconds
        statsLock.unlock()
        let footprint = processFootprint()
        realtimeLog(String(
            format: "Realtime1 Thinker (%@-bit) %@ loaded in %.1fs; MLX active %.2f GB, footprint %.2f GB",
            thinker.config.quantizationBits.map(String.init) ?? "16", atd == nil ? "with Silero VAD" : "and ATD",
            seconds, Double(MLX.Memory.activeMemory) / 1e9, Double(footprint.current) / 1e9
        ))
        return RealtimeVoiceRuntime(thinker: thinker, atd: atd, vad: vad, smartTurn: smartTurn)
    }

    private func makeSession(_ connection: WebSocketConnection) -> any RealtimeSocketSession {
        // The voices are read once per call, so a session.update never waits on the TTS server.
        let voices: Set<String>
        do {
            voices = try speech.voices()
        } catch {
            realtimeLog("TTS server unreachable: \(error.localizedDescription)")
            return UnavailableRealtimeSession(code: "tts_unavailable", message: error.localizedDescription) {
                connection.sendText($0)
            }
        }
        if let voice = options.defaultVoice, !voices.contains(voice) {
            let message = "The TTS server at \(options.ttsEndpoint.absoluteString) has no voice '\(voice)' (--voice); "
                + "it lists \(voices.sorted().joined(separator: ", "))."
            realtimeLog(message)
            return UnavailableRealtimeSession(code: "invalid_voice", message: message) { connection.sendText($0) }
        }
        let lease: IdleUnloadingResource<RealtimeVoiceRuntime>.Lease
        let turnTaking: RealtimeTurnTaking
        do {
            lease = try models.acquire()
            let runtime = lease.value
            if let atd = runtime.atd {
                turnTaking = .atd(try AtdTurnEventSource(detector: atd, mlx: mlx))
            } else if let vad = runtime.vad {
                turnTaking = .vad(scorer: SileroRealtimeScorer(vad: vad, lock: runtime.vadLock), turnScorer: runtime.smartTurn)
            } else {
                throw Realtime1Error.missingWeights("no turn detector loaded")
            }
        } catch {
            realtimeLog("Model load failed: \(error.localizedDescription)")
            return UnavailableRealtimeSession(
                code: "model_unavailable", message: "The realtime voice models could not be loaded: \(error.localizedDescription)"
            ) { connection.sendText($0) }
        }
        let speech = speech
        let captionsEndpoint = options.captionsEndpoint
        return RealtimeVoiceSession(
            engine: ThinkerVoiceEngine(lease: lease, mlx: mlx, speech: speech),
            turnTaking: turnTaking,
            defaultVoice: options.defaultVoice,
            voiceExists: { voices.contains($0) },
            sendText: { connection.sendText($0) },
            sendBinary: { connection.sendBinary($0) },
            makeCaptions: { emit in
                RealtimeCaptionRelay(endpoint: captionsEndpoint, emit: emit, log: { realtimeLog($0) })
            },
            log: { realtimeLog($0) }
        )
    }
}

/// `yuwp-tts serve --realtime`: no TTS model, only the realtime socket.
func runRealtimeServe(options: TTSTestOptions) throws {
    configureDrama3Metal()
    guard options.transport == "http" else {
        throw Realtime1Error.invalidInput("serve --realtime supports --transport http only")
    }
    guard let thinkerURL = realtimeThinkerURL(options.thinkerPath) else {
        throw Realtime1Error.invalidInput("no Realtime1 Thinker: install realtime1-thinker-mlx-8bit in Yuwp's models folder or pass --thinker <dir>")
    }
    guard let turnDetector = RealtimeTurnDetectorChoice(rawValue: options.turnDetector ?? "atd") else {
        throw Realtime1Error.invalidInput("--turn-detector must be atd or vad")
    }
    let atdURL = realtimeAtdURL(options.atdPath)
    if turnDetector == .atd, atdURL == nil {
        throw Realtime1Error.invalidInput("no Realtime1-Mini-ATD: `hf download fishaudio/realtime1-mini-atd` or pass --atd <dir>")
    }
    guard let ttsEndpoint = realtimeTTSEndpoint(options.ttsEndpoint) else {
        throw Realtime1Error.invalidInput("--tts-endpoint must be an http:// URL on this Mac (localhost, 127.0.0.1 or [::1])")
    }
    guard let captionsEndpoint = realtimeCaptionsEndpoint(options.captionsEndpoint) else {
        throw Realtime1Error.invalidInput("--captions-endpoint must be a ws:// URL on this Mac (localhost, 127.0.0.1 or [::1])")
    }
    MLX.Memory.cacheLimit = InferenceGate.cacheLimitBytes
    let server = RealtimeVoiceServer(options: RealtimeVoiceServerOptions(
        thinkerURL: thinkerURL,
        atdURL: turnDetector == .atd ? atdURL : nil,
        turnDetector: turnDetector,
        ttsEndpoint: ttsEndpoint,
        captionsEndpoint: captionsEndpoint,
        defaultVoice: options.voice ?? "elena",
        idleUnloadSeconds: options.idleUnloadSeconds ?? 600
    ))
    fputs("Realtime voice ready on \(options.host):\(options.port) (\(turnDetector.rawValue) turns, speech from \(ttsEndpoint.absoluteString); models load on the first call)\n", stderr)
    startHTTPServer(
        config: HTTPServerConfig(host: options.host, port: options.port),
        handler: { request in server.handle(request) },
        takeover: { request in server.takeover(request) },
        onShutdown: { server.closeAll() }
    )
}

/// A socket that cannot run a call (no models, no TTS server or voice): one `error`, then nothing.
private final class UnavailableRealtimeSession: RealtimeSocketSession {
    private let code: String
    private let message: String
    private let send: (String) -> Void

    init(code: String, message: String, send: @escaping (String) -> Void) {
        self.code = code
        self.message = message
        self.send = send
    }

    func start() {
        if let text = RealtimeWire.encode("error", RealtimeWire.errorFields(.init(message, code: code), clientEventID: nil)) {
            send(text)
        }
    }

    func handle(text: String) {}
    func handle(binary: Data) {}
    func close() {}
    func waitUntilIdle() {}
}

/// One socket's ATD stream, stepped on the shared MLX queue.
final class AtdTurnEventSource: RealtimeTurnEventSource {
    private let stream: AtdStreamingEngine
    private let mlx: MLXWorkQueue

    init(detector: AtdTurnDetector, mlx: MLXWorkQueue) throws {
        stream = try detector.makeStream()
        self.mlx = mlx
        try mlx.run { try stream.runPrerollHead() }
    }

    func step(_ pcm: [Float], playing: Bool) throws -> AtdTurnToken {
        try mlx.run { try stream.step(pcm, playing: playing) }.event
    }
}

/// The Thinker conversation of one socket, spoken by the TTS server.
final class ThinkerVoiceEngine: RealtimeVoiceEngine {
    private let lease: IdleUnloadingResource<RealtimeVoiceRuntime>.Lease
    private let mlx: MLXWorkQueue
    private let speech: any RealtimeSpeechSynthesizing
    private let session: Realtime1Session
    private var thinker: Realtime1Thinker { lease.value.thinker }
    private var blocks: [Realtime1BlockTiming] = []
    private var finalBlock: Realtime1BlockTiming?
    /// Set by a speculative `finishUserTurn`: where `discardDraft` goes back to.
    private var draftCheckpoint: Realtime1Session.Checkpoint?
    /// The next reply is a draft (for the log).
    private var nextReplyIsDraft = false
    /// When the last user turn's end reached the model.
    private var turnEnded: Date?
    /// When the last user turn's final block was prefilled.
    private var finalBlockDone: Date?

    init(lease: IdleUnloadingResource<RealtimeVoiceRuntime>.Lease, mlx: MLXWorkQueue, speech: any RealtimeSpeechSynthesizing) {
        self.lease = lease
        self.mlx = mlx
        self.speech = speech
        session = lease.value.thinker.makeSession()
    }

    /// Prefills the new system prompt right away, so the first user turn does not wait for it.
    func configure(instructions: String?, tools: [String]) throws {
        try session.setSystem(instructions: instructions, tools: tools)
        try mlx.run { try session.prefillMessages() }
    }

    func beginUserTurn() throws {
        blocks.removeAll()
        finalBlock = nil
        draftCheckpoint = nil
        try mlx.run { try session.beginUserAudio() }
    }

    func feedUserAudio(_ samples: [Float]) throws {
        let timings = try mlx.run { try discardingOnFailure { try session.feed(samples) } }
        blocks += timings
    }

    func finishUserTurn(speculative: Bool) throws {
        turnEnded = Date()
        nextReplyIsDraft = speculative
        let (checkpoint, block) = try mlx.run {
            let checkpoint = speculative ? try session.checkpointUserAudio() : nil
            return (checkpoint, try discardingOnFailure { try session.finishUserAudio() })
        }
        draftCheckpoint = checkpoint
        finalBlock = block
        finalBlockDone = Date()
    }

    func discardDraft() throws {
        guard let checkpoint = draftCheckpoint else { return }
        draftCheckpoint = nil
        mlx.run { session.restore(checkpoint) }
        rebuildOpenTurn()
        finalBlock = nil
    }

    /// A message went before the open spoken message: the cache behind it is rebuilt now, while the
    /// user still talks, one GPU job per piece so ATD chunks run between them, and the turn's end
    /// and its replies prefill only their own tokens.
    private func rebuildOpenTurn() {
        guard session.needsRebuild else { return }
        let start = Date()
        let before = session.prefilledTokens
        var jobs = 0
        while session.needsRebuild {
            mlx.run { session.rebuildStep() }
            jobs += 1
        }
        realtimeLog(String(
            format: "rebuild: %d tokens in %d jobs, %.0f ms", session.prefilledTokens - before, jobs, Date().timeIntervalSince(start) * 1_000
        ))
    }

    func commitDraft() {
        draftCheckpoint = nil
        session.releaseCheckpoint()
    }

    /// A spoken message that failed is dropped, so the conversation goes on without it.
    private func discardingOnFailure<T>(_ body: () throws -> T) throws -> T {
        do { return try body() } catch {
            session.discardUserAudio()
            throw error
        }
    }

    func addUserText(_ text: String) throws {
        // Typed while the user speaks, it goes before their spoken message and that turn's timings stand.
        if !session.isUserAudioOpen {
            blocks.removeAll()
            finalBlock = nil
            turnEnded = Date()
        }
        try session.addUserText(text)
        rebuildOpenTurn()
    }

    func addToolOutput(_ output: String) throws {
        try session.addToolOutput(output)
        rebuildOpenTurn()
    }

    func respond(
        voice: String?,
        cut: @escaping () -> RealtimeReplyCut,
        onAudio: @escaping (Data) -> Void,
        onSpeech: @escaping (String) -> Void
    ) throws -> RealtimeVoiceReply {
        // A reply the user cut off before it started says nothing.
        let draft = nextReplyIsDraft
        nextReplyIsDraft = false
        guard cut() == .none else { return RealtimeVoiceReply(toolCalls: []) }
        let start = turnEnded ?? Date()
        let prefilledBefore = session.prefilledTokens
        let decoder = try mlx.run {
            MLX.Memory.peakMemory = 0
            return try session.beginReply()
        }
        let replyPrefill = session.prefilledTokens - prefilledBefore
        let replyPrefillDone = Date()
        // Stage times for the per-turn latency breakdown.
        var thinkEndAt: Date?
        var thinkTokens = 0
        var firstSpokenAt: Date?
        var firstSentenceAt: Date?
        var ttsFirstByteAt: Date?
        var firstToken: Double?
        var firstAudio: Double?
        let tokenizer = thinker.tokenizer
        var tokens: [Int] = []
        var text = ""
        var reply = Realtime1ReplyText()
        var decoding = true
        /// Sentences being spoken, in order: the first one's audio goes out, the rest wait on the server.
        var streams: [(text: String, stream: any RealtimeSpeechStream, started: Bool)] = []
        var spoken: [String] = []
        var audioBytes = 0
        var failure: String?

        func step() {
            guard let token = mlx.run({ decoder.next() }) else {
                decoding = false
                startSpeaking(reply.finish())
                return
            }
            if firstToken == nil { firstToken = Date().timeIntervalSince(start) }
            tokens.append(token)
            text = tokenizer.decode(tokens: tokens, skipSpecialTokens: false)
            if firstSpokenAt == nil, let close = text.range(of: "</think>") {
                if thinkEndAt == nil {
                    thinkEndAt = Date()
                    thinkTokens = tokens.count
                }
                if text[close.upperBound...].contains(where: { !$0.isWhitespace }) { firstSpokenAt = Date() }
            }
            startSpeaking(reply.update(text))
        }

        func startSpeaking(_ sentences: [String]) {
            for sentence in sentences {
                if firstSentenceAt == nil { firstSentenceAt = Date() }
                streams.append((sentence, speech.speak(sentence, voice: voice), false))
            }
        }

        /// Sends what the first sentence has; `wait` blocks briefly for more.
        func pump(wait: Bool) {
            guard !streams.isEmpty else { return }
            switch streams[0].stream.next(timeout: wait ? 0.01 : 0) {
            case .audio(let pcm):
                if !streams[0].started {
                    streams[0].started = true
                    spoken.append(streams[0].text)
                    onSpeech(streams[0].text)
                }
                if ttsFirstByteAt == nil {
                    ttsFirstByteAt = Date()
                    firstAudio = Date().timeIntervalSince(start)
                }
                audioBytes += pcm.count
                onAudio(pcm)
            case .finished:
                streams.removeFirst()
            case .failed(let message):
                failure = message
            case .pending:
                break
            }
        }

        /// Cut off by a barge-in once its tool call began: it says nothing more, but the call
        /// decodes to its end and stands, and so does the turn that made it.
        var handingOff = false
        loop: while failure == nil {
            switch cut() {
            case .none:
                break
            case .dropped:
                break loop
            case .bargeIn:
                guard handingOff || reply.reachedToolCall else { break loop }
                if !handingOff {
                    handingOff = true
                    for entry in streams { entry.stream.cancel() }
                    streams.removeAll()
                }
                guard decoding, !reply.toolCallsClosed else { break loop }
                step()
                continue
            }
            pump(wait: false)
            if decoding {
                step()
            } else if streams.isEmpty {
                break
            } else {
                pump(wait: true)
            }
        }
        let stop = cut()
        let keptCall = handingOff && stop == .bargeIn
        let cancelled = (stop != .none && !keptCall) || failure != nil
        for entry in streams { entry.stream.cancel() }
        decoder.cancel()

        var turn = Realtime1AssistantTurn(decoded: text)
        let outcome = realtimeReplyOutcome(decoded: text, turn: turn, spoken: cancelled ? spoken : nil, diagnostic: realtimeDiagnosticLogging)
        if cancelled {
            // The user cut in: the conversation keeps what was said, and no tool call.
            turn.content = spoken.joined(separator: " ")
            turn.toolCalls = []
        }
        try session.addAssistant(turn)
        mlx.run { MLX.Memory.clearCache() }

        let feeds = blocks.map { ($0.encodeSeconds + $0.prefillSeconds) * 1_000 }
        let generation = decoder.generation
        let footprint = processFootprint()
        let label = draft ? "draft" : "turn"
        realtimeLog(String(
            format: "%@: %d blocks (feed mean %.0f ms, max %.0f ms), final %.0f ms; reply prefill %d tokens; first token %.0f ms, first audio %.0f ms; "
                + "%d tokens at %.1f tok/s (%@); TTS %.2fs audio; %d tool calls; MLX peak %.1f GB, footprint %.1f GB (peak %.1f GB)",
            label, feeds.count, feeds.isEmpty ? 0 : feeds.reduce(0, +) / Double(feeds.count), feeds.max() ?? 0,
            finalBlock.map { ($0.encodeSeconds + $0.prefillSeconds) * 1_000 } ?? 0, replyPrefill,
            (firstToken ?? -1) * 1_000, (firstAudio ?? -1) * 1_000,
            generation.tokens.count, Double(generation.tokens.count) / max(generation.decodeSeconds, 1e-9),
            cancelled ? "cancelled" : keptCall ? "cut off, call kept" : generation.finishReason.rawValue,
            Double(audioBytes) / Double(2 * RealtimeVoiceConfig.outputRate), turn.toolCalls.count,
            Double(MLX.Memory.peakMemory) / 1e9, Double(footprint.current) / 1e9, Double(footprint.peak) / 1e9
        ))
        realtimeLog("\(label) reply: \(outcome)")
        func epoch(_ date: Date?) -> String { date.map { String(format: "%.1f", $0.timeIntervalSince1970 * 1_000) } ?? "-1" }
        realtimeLog(
            "\(label) stages: final_block_done=\(epoch(finalBlockDone)) reply_prefill_done=\(epoch(replyPrefillDone)) "
                + "first_token=\(epoch(firstToken.map { start.addingTimeInterval($0) })) think_end=\(epoch(thinkEndAt)) "
                + "think_tokens=\(thinkTokens) first_spoken=\(epoch(firstSpokenAt)) first_sentence=\(epoch(firstSentenceAt)) "
                + "tts_first_byte=\(epoch(ttsFirstByteAt))"
        )
        turnEnded = nil
        finalBlockDone = nil
        if let failure { throw Realtime1Error.invalidInput("speech failed: \(failure)") }
        return RealtimeVoiceReply(toolCalls: turn.toolCalls, stages: RealtimeReplyStages(
            firstToken: firstToken.map { start.addingTimeInterval($0) }, thinkEnd: thinkEndAt, thinkTokens: thinkTokens,
            firstSpoken: firstSpokenAt, firstSentence: firstSentenceAt, ttsFirstByte: ttsFirstByteAt
        ))
    }
}
