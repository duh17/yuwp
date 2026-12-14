import Foundation
@preconcurrency import MLX
import MLXNN
import NativeTTS

final class AtdModel: Module {
    @ModuleInfo(key: "audio_encoder") var audioEncoder: Realtime1AudioEncoder
    @ModuleInfo(key: "backbone") var backbone: Drama3Backbone

    init(_ config: AtdConfig) {
        _audioEncoder.wrappedValue = Realtime1AudioEncoder(config.encoder)
        _backbone.wrappedValue = Drama3Backbone(config.backbone)
        super.init()
    }
}

/// Swift/MLX runtime for Fish Audio Realtime1-Mini-ATD: the loaded model, shared by streams.
/// Not thread-safe: step every stream of one detector on one thread, as MLX requires.
public final class AtdTurnDetector: @unchecked Sendable {
    public let config: AtdConfig
    let model: AtdModel
    /// The tied LM head restricted to the turn vocabulary: embedding rows [8, hidden].
    let turnHead: MLXArray

    init(config: AtdConfig, model: AtdModel) {
        self.config = config
        self.model = model
        turnHead = model.backbone.embedTokens.weight[MLXArray(config.turnTokenIDs.map(Int32.init))]
        eval(turnHead)
    }

    /// Loads the official bf16 `fishaudio/realtime1-mini-atd` snapshot, mapping its tensors in memory.
    public static func load(directory: URL) throws -> AtdTurnDetector {
        let config = try AtdConfig.load(directory: directory)
        guard FileManager.default.fileExists(atPath: directory.appendingPathComponent("model.safetensors.index.json").path) else {
            throw Realtime1Error.missingWeights("no Realtime1 ATD checkpoint in \(directory.path)")
        }
        let model = AtdModel(config)
        try Drama3Engine.loadWeights(Realtime1Convert.sourceWeights(directory), into: model, quantizationGroupSize: nil)
        return AtdTurnDetector(config: config, model: model)
    }

    /// A new stream with the checkpoint's decode defaults; `softResetChunks` and `hardResetChunks`
    /// override the context reset limits (the hard limit cannot exceed the checkpoint's).
    public func makeStream(prerollChunks: Int? = nil, softResetChunks: Int? = nil, hardResetChunks: Int? = nil) throws -> AtdStreamingEngine {
        let hard = hardResetChunks ?? config.hardResetChunks
        let soft = softResetChunks ?? config.softResetChunks
        let preroll = prerollChunks ?? config.prerollChunks
        guard hard <= config.hardResetChunks, hard > soft, preroll >= 0, preroll < hard else {
            throw Realtime1Error.invalidInput("need 0 <= preroll < hard reset (\(hard)) <= \(config.hardResetChunks) and soft reset < hard reset")
        }
        return AtdStreamingEngine(detector: self, prerollChunks: preroll, softResetChunks: soft, hardResetChunks: hard)
    }

    /// Runs `chunks` silent chunks so Metal pipelines and buffers exist before the first real one;
    /// returns each chunk's forward time in seconds.
    @discardableResult
    public func warmup(chunks: Int = 3) throws -> [Double] {
        let stream = try makeStream(prerollChunks: 0)
        return try (0 ..< chunks).map { _ in
            try stream.step([Float](repeating: 0, count: stream.nextChunkSamples), playing: false).timings.totalSeconds
        }
    }

    struct Forward {
        var logits: [Float]
        var encoderSeconds: Double
        var backboneSeconds: Double
    }

    /// One 8-token chunk: encodes the mel `window` [windowFrames, 128], prefills
    /// `[previous, <|audio_start|>, 4 × audio row, <|audio_end|>, state]` into `cache` and scores the
    /// turn vocabulary at the last position.
    func forward(window: MLXArray, previous: Int, playing: Bool, cache: Drama3BackboneCache) -> Forward {
        let start = Date()
        let rows = model.audioEncoder(block: window, cache: model.audioEncoder.newCache())[config.chunkRows]
        eval(rows)
        let encoded = Date()
        let ids = [previous, config.audioStartTokenID, config.audioEndTokenID, playing ? config.playingTokenID : config.idleTokenID]
        let tokens = model.backbone.embedTokens(MLXArray(ids.map(Int32.init))[.newAxis])
        let embeddings = concatenated([tokens[0..., ..<2], rows[.newAxis].asType(tokens.dtype), tokens[0..., 2...]], axis: 1)
        let hidden = model.backbone(embeddings: embeddings, cache: cache)[0..., -1]
        let logits = matmul(hidden, turnHead.T).asType(.float32)
        eval(logits)
        return Forward(
            logits: logits.asArray(Float.self),
            encoderSeconds: encoded.timeIntervalSince(start),
            backboneSeconds: Date().timeIntervalSince(encoded)
        )
    }
}

public struct AtdStepTimings: Sendable {
    /// Preroll chunks run inside this step (the first step only).
    public var prerollSeconds = 0.0
    public var melSeconds = 0.0
    public var encoderSeconds = 0.0
    /// The 8-token prefill and the turn head.
    public var backboneSeconds = 0.0
    public var decodeSeconds = 0.0
    /// The whole step, preroll included.
    public var totalSeconds = 0.0
}

/// One 320 ms chunk of a stream.
public struct AtdChunkResult: Sendable {
    /// Caller chunk index, from 0.
    public var chunk: Int
    /// Model chunk index on the audio clock, preroll included.
    public var engineChunk: Int
    /// Chunks in the model context before this one.
    public var contextChunk: Int
    /// End of this chunk on the caller's clock, in seconds.
    public var endSeconds: Double
    public var playing: Bool
    public var decision: AtdDecodeChain.Decision
    /// 8-way probabilities in `AtdTurnToken.allCases` order, rounded to 5 decimals like the reference.
    public var probabilities: [Double]
    public var logits: [Float]
    public var timings: AtdStepTimings

    /// What the voice agent acts on.
    public var event: AtdTurnToken { decision.decoded }
}

/// One live stream through the ATD (the reference `AtdStreamingEngine`): a continuous mel clock, a
/// 300-frame encoder window per chunk, persistent backbone state, the silence preroll and the decode
/// chain with automatic context resets.
public final class AtdStreamingEngine {
    let detector: AtdTurnDetector
    public let prerollChunks: Int
    private let hardResetChunks: Int
    private var mel = Realtime1MelStream()
    /// The newest normalized mel frames [≤ windowFrames, 128].
    private var history: MLXArray?
    private var cache: Drama3BackboneCache
    private var previousToken: Int
    private var engineChunk = 0
    private var contextChunk = 0
    private var contextStartChunk = 0
    private var sessionChunk = 0
    private var prerollHeadDone = false
    private var prerollTailDone: Bool
    public private(set) var chain: AtdDecodeChain
    /// Raw tokens of the preroll chunks.
    public private(set) var prerollTokens: [AtdTurnToken] = []

    init(detector: AtdTurnDetector, prerollChunks: Int, softResetChunks: Int, hardResetChunks: Int) {
        let config = detector.config
        self.detector = detector
        self.prerollChunks = prerollChunks
        self.hardResetChunks = hardResetChunks
        cache = Drama3BackboneCache(config: config.backbone)
        previousToken = config.turnTokenIDs[AtdTurnToken.userSilent.column]
        prerollTailDone = prerollChunks == 0
        chain = AtdDecodeChain(
            aggregator: AtdTwoChunkAggregator(params: config.aggregator),
            stateMachine: AtdTurnStateMachine(
                confirmChunks: config.confirmChunks, maxSilentChunks: config.maxSilentChunks,
                confirmExtraChunks: config.confirmExtraChunks
            ),
            resetPolicy: AtdSessionResetPolicy(
                hardLimit: hardResetChunks, softLimit: softResetChunks, quietChunks: config.resetQuietChunks
            )
        )
    }

    /// Samples the next `step` takes: 5360 for the first chunk (its frames need 240 samples of
    /// look-ahead), then 5120.
    public var nextChunkSamples: Int {
        if !prerollTailDone { return AtdConfig.chunkSamples + AtdConfig.chunkOverhangSamples }
        return AtdConfig.chunkAvailable(atSamples: engineChunk) - mel.sampleCount
    }

    /// Runs the silent preroll chunks that need no caller audio (all but the last). `step` runs them
    /// when they have not run yet; a caller may run them ahead, when the stream opens.
    public func runPrerollHead() throws {
        guard !prerollHeadDone, prerollChunks > 0 else { return }
        var fed = 0
        for chunk in 0 ..< prerollChunks - 1 {
            let need = AtdConfig.chunkAvailable(atSamples: chunk)
            try prerollChunk(samples: [Float](repeating: 0, count: need - fed))
            fed = need
        }
        prerollHeadDone = true
    }

    /// Advances one 320 ms chunk with `pcm` (16 kHz mono float in [-1, 1], `nextChunkSamples` of it)
    /// while the assistant is (`playing`) or is not speaking.
    public func step(_ pcm: [Float], playing: Bool) throws -> AtdChunkResult {
        guard pcm.count == nextChunkSamples else {
            throw Realtime1Error.invalidInput("chunk \(sessionChunk) needs \(nextChunkSamples) samples, got \(pcm.count)")
        }
        guard pcm.allSatisfy(\.isFinite) else { throw Realtime1Error.invalidInput("PCM contains non-finite samples") }
        let start = Date()
        var timings = AtdStepTimings()
        var samples = pcm
        if !prerollTailDone {
            try runPrerollHead()
            let fed = prerollChunks > 1 ? AtdConfig.chunkAvailable(atSamples: prerollChunks - 2) : 0
            let head = Array(pcm[..<AtdConfig.chunkOverhangSamples])
            try prerollChunk(samples: [Float](repeating: 0, count: prerollChunks * AtdConfig.chunkSamples - fed) + head)
            chain.resetPolicy.contextChunks = contextChunk
            prerollTailDone = true
            samples = Array(pcm[AtdConfig.chunkOverhangSamples...])
            timings.prerollSeconds = Date().timeIntervalSince(start)
        }

        let engineBefore = engineChunk
        let contextBefore = contextChunk
        let (raw, probabilities, logits) = try forwardChunk(samples: samples, playing: playing, timings: &timings)
        let decodeStart = Date()
        let decision = chain.step(raw: raw, probabilities: probabilities)
        if let reset = decision.reset {
            resetContext(prefix: reset.prefix)
        }
        let end = Date()
        timings.decodeSeconds = end.timeIntervalSince(decodeStart)
        timings.totalSeconds = end.timeIntervalSince(start)

        let chunk = sessionChunk
        sessionChunk += 1
        return AtdChunkResult(
            chunk: chunk,
            engineChunk: engineBefore,
            contextChunk: contextBefore,
            endSeconds: Double((chunk + 1) * AtdConfig.chunkSamples) / Double(AtdConfig.sampleRate),
            playing: playing,
            decision: decision,
            probabilities: probabilities,
            logits: logits,
            timings: timings
        )
    }

    /// Starts a new model context on the same audio clock: the cache empties and the next chunk
    /// opens with `prefix`; outside a turn the decode chain restarts too.
    public func resetContext(prefix: AtdTurnToken) {
        precondition(prefix.isBackground && prerollTailDone, "a context reset needs a background prefix after the preroll")
        cache = Drama3BackboneCache(config: detector.config.backbone)
        previousToken = detector.config.turnTokenIDs[prefix.column]
        contextStartChunk = engineChunk
        contextChunk = 0
        chain.contextDidReset(prefix: prefix)
    }

    private func prerollChunk(samples: [Float]) throws {
        var timings = AtdStepTimings()
        let (raw, _, _) = try forwardChunk(samples: samples, playing: false, timings: &timings)
        prerollTokens.append(raw)
    }

    private func forwardChunk(samples: [Float], playing: Bool, timings: inout AtdStepTimings) throws -> (AtdTurnToken, [Double], [Float]) {
        guard contextChunk < hardResetChunks else {
            throw Realtime1Error.invalidInput("context chunk \(contextChunk) reached the hard reset limit \(hardResetChunks)")
        }
        let config = detector.config
        let melStart = Date()
        if let frames = mel.append(samples) {
            let all = history.map { concatenated([$0, frames], axis: 0) } ?? frames
            history = all.dim(0) > config.windowFrames ? all[(all.dim(0) - config.windowFrames)...] : all
        }
        let end = (engineChunk + 1) * AtdConfig.chunkFrames
        guard mel.frameCount == end, let history else {
            throw Realtime1Error.invalidInput("chunk \(engineChunk) has \(mel.frameCount) mel frames, needs \(end)")
        }
        // Frames before the context's first chunk are zeros, as is the window before the stream began.
        let first = max(end - config.windowFrames, contextStartChunk * AtdConfig.chunkFrames)
        var window = history[(history.dim(0) - (end - first))...]
        if window.dim(0) < config.windowFrames {
            window = padded(window, widths: [IntOrPair((config.windowFrames - window.dim(0), 0)), IntOrPair((0, 0))])
        }
        eval(window)
        timings.melSeconds = Date().timeIntervalSince(melStart)

        let forward = detector.forward(window: window, previous: previousToken, playing: playing, cache: cache)
        timings.encoderSeconds = forward.encoderSeconds
        timings.backboneSeconds = forward.backboneSeconds
        previousToken = config.turnSlotTokenID
        engineChunk += 1
        contextChunk += 1

        let logits = forward.logits
        guard logits.allSatisfy(\.isFinite), let top = logits.indices.max(by: { logits[$0] < logits[$1] }) else {
            throw Realtime1Error.invalidInput("chunk \(engineChunk - 1): non-finite logits")
        }
        return (AtdTurnToken.allCases[top], Self.roundedSoftmax(logits), logits)
    }

    /// float32 softmax, rounded to 5 decimals as the reference does before decoding.
    static func roundedSoftmax(_ logits: [Float]) -> [Double] {
        let peak = logits.max() ?? 0
        let exps = logits.map { Foundation.exp($0 - peak) }
        let sum = exps.reduce(0, +)
        return exps.map { (Double($0 / sum) * 100_000).rounded(.toNearestOrEven) / 100_000 }
    }
}
