import Foundation
@preconcurrency import MLX
import MLXNN
import MLXRandom
import NativeTTS
import Tokenizers

final class Realtime1ThinkerModel: Module {
    @ModuleInfo(key: "audio_encoder") var audioEncoder: Realtime1AudioEncoder
    @ModuleInfo(key: "backbone") var backbone: Drama3Backbone
    @ModuleInfo(key: "lm_head") var lmHead: Linear

    init(_ config: Realtime1Config) {
        _audioEncoder.wrappedValue = Realtime1AudioEncoder(config)
        _backbone.wrappedValue = Drama3Backbone(config.backbone)
        _lmHead.wrappedValue = Linear(config.backbone.hiddenSize, config.backbone.vocabularySize, bias: false)
        super.init()
    }
}

/// Live voice-agent defaults from the model card.
public struct Realtime1Sampling: Sendable, Equatable {
    /// 0 decodes greedily.
    public var temperature: Float = 0.6
    public var topP: Float = 0.9
    public var topK: Int = 30
    public var maxTokens: Int = 2_048
    public var seed: UInt64?

    public init() {}
}

/// Swift/MLX runtime for the Fish Audio Realtime1-Mini Thinker: speech in, `<think>…</think>` then a
/// spoken reply (or a tool call) out. Not thread-safe: one session runs at a time, on one thread.
public final class Realtime1Thinker: @unchecked Sendable {
    public let config: Realtime1Config
    public let tokenizer: any Tokenizer
    let model: Realtime1ThinkerModel
    let audioStartID: Int
    let audioEndID: Int

    init(config: Realtime1Config, model: Realtime1ThinkerModel, tokenizer: any Tokenizer) throws {
        self.config = config
        self.model = model
        self.tokenizer = tokenizer
        guard tokenizer.convertTokenToId("<|audio_pad|>") == config.audioPadTokenID,
              let start = tokenizer.convertTokenToId("<|audio_start|>"),
              let end = tokenizer.convertTokenToId("<|audio_end|>")
        else { throw Realtime1Error.invalidConfig("tokenizer audio tokens do not match audio_pad_token_id") }
        audioStartID = start
        audioEndID = end
    }

    /// Loads a converted directory, or the official bf16 snapshot by mapping its tensors in memory.
    public static func load(directory: URL) async throws -> Realtime1Thinker {
        let config = try Realtime1Config.load(directory: directory)
        let model = Realtime1ThinkerModel(config)
        switch inspectRealtime1ModelDirectory(directory) {
        case .converted:
            let weights = try Drama3Engine.loadConvertedWeights(directory, indexName: Realtime1Convert.weightIndexFileName)
            try Drama3Engine.loadWeights(
                weights, into: model,
                quantizationGroupSize: config.quantizationBits == nil ? nil : config.quantizationGroupSize
            )
        case .officialSource:
            try Drama3Engine.loadWeights(Realtime1Convert.sourceWeights(directory), into: model, quantizationGroupSize: nil)
        case .unknown:
            throw Realtime1Error.missingWeights("no Realtime1 Thinker model in \(directory.path)")
        }
        let tokenizer = try await AutoTokenizer.from(modelFolder: directory)
        return try Realtime1Thinker(config: config, model: model, tokenizer: tokenizer)
    }

    /// A new conversation turn; `system` becomes the ChatML system message.
    public func makeSession(system: String? = nil) throws -> Realtime1Session {
        try Realtime1Session(thinker: self, system: system)
    }

    func encode(_ text: String) -> [Int] {
        tokenizer.encode(text: text, addSpecialTokens: false)
    }

    /// One token per row: keep the `topK` most likely, then the smallest prefix of them whose mass
    /// reaches `topP` (a token stays while the mass before it is at most `topP`), then draw.
    static func sample(_ logits: MLXArray, _ sampling: Realtime1Sampling) -> MLXArray {
        if sampling.temperature <= 0 {
            return argMax(logits, axis: -1).asType(.int32)
        }
        let scaled = logits.asType(.float32) / sampling.temperature
        let vocabulary = scaled.dim(-1)
        let k = sampling.topK > 0 ? min(sampling.topK, vocabulary) : vocabulary
        let candidates = argPartition(-scaled, kth: k - 1, axis: -1)[.ellipsis, ..<k]
        let values = takeAlong(scaled, candidates, axis: -1)
        let order = argSort(-values, axis: -1)
        let sortedValues = takeAlong(values, order, axis: -1)
        let sortedIDs = takeAlong(candidates, order, axis: -1)
        let probabilities = softmax(sortedValues, axis: -1)
        let before = cumsum(probabilities, axis: -1) - probabilities
        let masked = MLX.where(before .> sampling.topP, MLXArray(-Float.infinity), sortedValues)
        let choice = MLXRandom.categorical(masked, axis: -1)
        return takeAlong(sortedIDs, choice[.ellipsis, .newAxis].asType(.int32), axis: -1)
            .squeezed(axis: -1).asType(.int32)
    }
}

public struct Realtime1BlockTiming: Sendable {
    /// Audio tokens this block added (13 for a full 1 s block).
    public var audioTokens: Int
    public var encodeSeconds: Double
    public var prefillSeconds: Double
}

/// What a session saw, for parity checks against the reference.
public struct Realtime1Trace {
    /// Normalized log-mel frames [frames, 128], float32.
    public var mel: [MLXArray] = []
    /// Projected audio rows [tokens, hidden].
    public var audioRows: [MLXArray] = []

    public init() {}
}

public enum Realtime1FinishReason: String, Sendable {
    case endOfTurn = "stop"
    case length
    case cancelled
}

public struct Realtime1Generation: Sendable {
    public var tokens: [Int]
    public var finishReason: Realtime1FinishReason
    /// Decode wall time, excluding time spent in the caller's `onToken`.
    public var decodeSeconds: Double
}

/// One user turn, fed live: each completed 1 s conv block of user audio is encoded once (causal,
/// never revised) and prefilled into the persistent backbone cache right away, so the end of the
/// user's speech leaves only the last partial block and the assistant prefix to prefill.
public final class Realtime1Session {
    let thinker: Realtime1Thinker
    let backboneCache: Drama3BackboneCache
    let encoderCache: Realtime1EncoderCache
    private var mel = Realtime1MelStream()
    private var pendingFrames: MLXArray?
    private var lastHidden: MLXArray?
    private var userTurnFinished = false
    /// Prompt token IDs so far, `<|audio_pad|>` at each audio row.
    public private(set) var promptIDs: [Int] = []
    public var trace: Realtime1Trace?

    static let assistantPrefix = "<|im_end|>\n<|im_start|>assistant\n<think>\n"

    init(thinker: Realtime1Thinker, system: String?) throws {
        self.thinker = thinker
        backboneCache = Drama3BackboneCache(config: thinker.config.backbone)
        encoderCache = thinker.model.audioEncoder.newCache()
        var header = "<|im_start|>user\n"
        if let system {
            guard !system.contains("<|") else { throw Realtime1Error.invalidInput("system text must not contain <| tokens") }
            header = "<|im_start|>system\n\(system.trimmingCharacters(in: .whitespacesAndNewlines))<|im_end|>\n" + header
        }
        let ids = thinker.encode(header)
        promptIDs = ids
        let hidden = thinker.model.backbone(embeddings: embed(ids)[.newAxis], cache: backboneCache)
        eval(hidden)
    }

    /// Seconds of user audio fed so far.
    public var userAudioSeconds: Double {
        Double(mel.sampleCount) / Double(Realtime1Config.sampleRate)
    }

    /// Appends live 16 kHz mono samples; encodes and prefills every conv block they complete.
    public func feed(_ samples: [Float]) throws -> [Realtime1BlockTiming] {
        guard !userTurnFinished else { throw Realtime1Error.invalidInput("the user turn already ended") }
        let encoderTokens = Realtime1Config.tokensPerBlock * ((mel.sampleCount + samples.count) / Realtime1Config.sampleRate + 1)
        guard encoderTokens <= thinker.config.encoderMaxPositions else {
            throw Realtime1Error.invalidInput("user audio exceeds the encoder's \(thinker.config.encoderMaxPositions) positions")
        }
        if let frames = mel.append(samples) {
            pendingFrames = pendingFrames.map { concatenated([$0, frames], axis: 0) } ?? frames
        }
        var timings: [Realtime1BlockTiming] = []
        while let frames = pendingFrames, frames.dim(0) >= Realtime1Config.blockFrames {
            let block = frames[..<Realtime1Config.blockFrames]
            pendingFrames = frames.dim(0) > Realtime1Config.blockFrames ? frames[Realtime1Config.blockFrames...] : nil
            timings.append(prefill(block: block, then: []))
        }
        return timings
    }

    /// End of user audio: pads it like the reference, prefills the last partial block and the
    /// assistant prefix (`<think>` opened), and leaves the first reply token ready to sample.
    public func finishUserTurn() throws -> Realtime1BlockTiming {
        let padding = (Realtime1Config.padMultiple - mel.sampleCount % Realtime1Config.padMultiple) % Realtime1Config.padMultiple
        if padding > 0 {
            _ = try feed([Float](repeating: 0, count: padding))
        }
        userTurnFinished = true
        let suffix = thinker.encode(Self.assistantPrefix)
        let timing: Realtime1BlockTiming
        if let frames = pendingFrames {
            pendingFrames = nil
            timing = prefill(block: frames, then: suffix)
        } else {
            let start = Date()
            promptIDs += suffix
            let hidden = thinker.model.backbone(embeddings: embed(suffix)[.newAxis], cache: backboneCache)
            let last = hidden[0, (hidden.dim(1) - 1)...]
            eval(last)
            lastHidden = last
            timing = Realtime1BlockTiming(audioTokens: 0, encodeSeconds: 0, prefillSeconds: Date().timeIntervalSince(start))
        }
        return timing
    }

    /// Logits [vocabulary] for the first reply token, float32.
    public func firstTokenLogits() throws -> MLXArray {
        guard let lastHidden else { throw Realtime1Error.invalidInput("finish the user turn first") }
        return thinker.model.lmHead(lastHidden)[0].asType(.float32)
    }

    /// Decodes the reply until `<|im_end|>`, `maxTokens`, or `onToken` returning false.
    public func generate(
        sampling: Realtime1Sampling = Realtime1Sampling(),
        onToken: (Int) throws -> Bool
    ) throws -> Realtime1Generation {
        guard let firstHidden = lastHidden else { throw Realtime1Error.invalidInput("finish the user turn first") }
        lastHidden = nil
        if let seed = sampling.seed { MLXRandom.seed(seed) }
        let model = thinker.model
        let cache = backboneCache

        func step(_ hidden: MLXArray) -> (token: MLXArray, hidden: MLXArray) {
            let token = Realtime1Thinker.sample(model.lmHead(hidden), sampling)
            let next = model.backbone(embeddings: model.backbone.embedTokens(token)[.newAxis], cache: cache)
            return (token, next[0])
        }

        let start = Date()
        var callbackSeconds = 0.0
        var tokens: [Int] = []
        var pending = step(firstHidden)
        asyncEval(pending.token, pending.hidden)
        for index in 0 ..< sampling.maxTokens {
            let current = pending
            if index + 1 < sampling.maxTokens {
                pending = step(current.hidden)
                asyncEval(pending.token, pending.hidden)
            }
            let token = current.token.item(Int.self)
            if token == thinker.config.eosTokenID {
                return Realtime1Generation(tokens: tokens, finishReason: .endOfTurn, decodeSeconds: Date().timeIntervalSince(start) - callbackSeconds)
            }
            tokens.append(token)
            let callbackStart = Date()
            let proceed = try onToken(token)
            callbackSeconds += Date().timeIntervalSince(callbackStart)
            if !proceed {
                return Realtime1Generation(tokens: tokens, finishReason: .cancelled, decodeSeconds: Date().timeIntervalSince(start) - callbackSeconds)
            }
        }
        return Realtime1Generation(tokens: tokens, finishReason: .length, decodeSeconds: Date().timeIntervalSince(start) - callbackSeconds)
    }

    private func embed(_ ids: [Int]) -> MLXArray {
        thinker.model.backbone.embedTokens(MLXArray(ids.map(Int32.init)))
    }

    /// Encodes one conv block and prefills `<|audio_start|>` rows `<|audio_end|>` then `suffix`.
    private func prefill(block frames: MLXArray, then suffix: [Int]) -> Realtime1BlockTiming {
        let start = Date()
        let rows = thinker.model.audioEncoder(block: frames, cache: encoderCache)
        eval(rows)
        let encoded = Date()
        let count = rows.dim(0)
        trace?.mel.append(frames)
        trace?.audioRows.append(rows)
        let tail = [thinker.audioEndID] + suffix
        promptIDs += [thinker.audioStartID] + Array(repeating: thinker.config.audioPadTokenID, count: count) + tail
        let head = embed([thinker.audioStartID])
        let embeddings = concatenated([head, rows.asType(head.dtype), embed(tail)], axis: 0)[.newAxis]
        let hidden = thinker.model.backbone(embeddings: embeddings, cache: backboneCache)
        let last = hidden[0, (hidden.dim(1) - 1)...]
        eval(last)
        lastHidden = last
        return Realtime1BlockTiming(
            audioTokens: count,
            encodeSeconds: encoded.timeIntervalSince(start),
            prefillSeconds: Date().timeIntervalSince(encoded)
        )
    }
}
