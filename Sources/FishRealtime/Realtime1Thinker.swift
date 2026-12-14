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
        _audioEncoder.wrappedValue = Realtime1AudioEncoder(config.encoder)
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

    /// A new conversation.
    public func makeSession() -> Realtime1Session {
        Realtime1Session(thinker: self)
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
    /// Wall time spent decoding, excluding the caller's work between tokens.
    public var decodeSeconds: Double
}

