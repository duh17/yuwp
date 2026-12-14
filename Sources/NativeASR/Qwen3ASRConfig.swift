// NativeASR — Qwen3-ASR configuration
// Parses config.json from HuggingFace Qwen3-ASR model directory.

import Foundation

// MARK: - Audio Encoder Config

public struct AudioEncoderConfig: Codable, Sendable {
    public let numMelBins: Int
    public let encoderLayers: Int
    public let encoderAttentionHeads: Int
    public let encoderFfnDim: Int
    public let dModel: Int
    public let dropout: Float
    public let maxSourcePositions: Int
    public let nWindow: Int
    public let outputDim: Int
    public let nWindowInfer: Int
    public let convChunksize: Int
    public let downsampleHiddenSize: Int

    enum CodingKeys: String, CodingKey {
        case numMelBins = "num_mel_bins"
        case encoderLayers = "encoder_layers"
        case encoderAttentionHeads = "encoder_attention_heads"
        case encoderFfnDim = "encoder_ffn_dim"
        case dModel = "d_model"
        case dropout
        case maxSourcePositions = "max_source_positions"
        case nWindow = "n_window"
        case outputDim = "output_dim"
        case nWindowInfer = "n_window_infer"
        case convChunksize = "conv_chunksize"
        case downsampleHiddenSize = "downsample_hidden_size"
    }

    public init(
        numMelBins: Int = 128,
        encoderLayers: Int = 24,
        encoderAttentionHeads: Int = 16,
        encoderFfnDim: Int = 4096,
        dModel: Int = 1024,
        dropout: Float = 0.0,
        maxSourcePositions: Int = 1500,
        nWindow: Int = 50,
        outputDim: Int = 2048,
        nWindowInfer: Int = 800,
        convChunksize: Int = 500,
        downsampleHiddenSize: Int = 480
    ) {
        self.numMelBins = numMelBins
        self.encoderLayers = encoderLayers
        self.encoderAttentionHeads = encoderAttentionHeads
        self.encoderFfnDim = encoderFfnDim
        self.dModel = dModel
        self.dropout = dropout
        self.maxSourcePositions = maxSourcePositions
        self.nWindow = nWindow
        self.outputDim = outputDim
        self.nWindowInfer = nWindowInfer
        self.convChunksize = convChunksize
        self.downsampleHiddenSize = downsampleHiddenSize
    }
}

// MARK: - Text Decoder Config (Qwen3 LLM)

public struct TextDecoderConfig: Codable, Sendable {
    let vocabSize: Int
    let hiddenSize: Int
    let intermediateSize: Int
    let numHiddenLayers: Int
    let numAttentionHeads: Int
    let numKeyValueHeads: Int
    let headDim: Int
    let rmsNormEps: Float
    let tieWordEmbeddings: Bool
    let ropeTheta: Float
    let attentionBias: Bool

    enum CodingKeys: String, CodingKey {
        case vocabSize = "vocab_size"
        case hiddenSize = "hidden_size"
        case intermediateSize = "intermediate_size"
        case numHiddenLayers = "num_hidden_layers"
        case numAttentionHeads = "num_attention_heads"
        case numKeyValueHeads = "num_key_value_heads"
        case headDim = "head_dim"
        case rmsNormEps = "rms_norm_eps"
        case tieWordEmbeddings = "tie_word_embeddings"
        case ropeTheta = "rope_theta"
        case attentionBias = "attention_bias"
    }

    public init(
        vocabSize: Int = 151936,
        hiddenSize: Int = 2048,
        intermediateSize: Int = 6144,
        numHiddenLayers: Int = 28,
        numAttentionHeads: Int = 16,
        numKeyValueHeads: Int = 8,
        headDim: Int = 128,
        rmsNormEps: Float = 1e-6,
        tieWordEmbeddings: Bool = true,
        ropeTheta: Float = 1_000_000.0,
        attentionBias: Bool = false
    ) {
        self.vocabSize = vocabSize
        self.hiddenSize = hiddenSize
        self.intermediateSize = intermediateSize
        self.numHiddenLayers = numHiddenLayers
        self.numAttentionHeads = numAttentionHeads
        self.numKeyValueHeads = numKeyValueHeads
        self.headDim = headDim
        self.rmsNormEps = rmsNormEps
        self.tieWordEmbeddings = tieWordEmbeddings
        self.ropeTheta = ropeTheta
        self.attentionBias = attentionBias
    }
}

// MARK: - Thinker Config (nested HF wrapper)

struct ThinkerConfig: Codable, Sendable {
    let audioConfig: AudioEncoderConfig
    let textConfig: TextDecoderConfig
    let audioTokenId: Int
    let audioStartTokenId: Int
    let audioEndTokenId: Int

    enum CodingKeys: String, CodingKey {
        case audioConfig = "audio_config"
        case textConfig = "text_config"
        case audioTokenId = "audio_token_id"
        case audioStartTokenId = "audio_start_token_id"
        case audioEndTokenId = "audio_end_token_id"
    }
}

// MARK: - Quantization Config

public struct Qwen3ASRQuantizationConfig: Codable, Sendable {
    let groupSize: Int
    let bits: Int
    let mode: String

    enum CodingKeys: String, CodingKey {
        case groupSize = "group_size"
        case bits
        case mode
    }
}

// MARK: - Main Model Config

public struct Qwen3ASRConfig: Codable, Sendable {
    public let audioConfig: AudioEncoderConfig
    public let textConfig: TextDecoderConfig
    public let modelType: String
    public let audioTokenId: Int
    public let audioStartTokenId: Int
    public let audioEndTokenId: Int
    public let supportLanguages: [String]
    public let quantizationConfig: Qwen3ASRQuantizationConfig?

    enum CodingKeys: String, CodingKey {
        case thinkerConfig = "thinker_config"
        case modelType = "model_type"
        case supportLanguages = "support_languages"
        case quantizationConfig = "quantization_config"
        case quantization
    }

    public init(
        audioConfig: AudioEncoderConfig = AudioEncoderConfig(),
        textConfig: TextDecoderConfig = TextDecoderConfig(),
        modelType: String = "qwen3_asr",
        audioTokenId: Int = 151676,
        audioStartTokenId: Int = 151669,
        audioEndTokenId: Int = 151670,
        supportLanguages: [String] = [],
        quantizationConfig: Qwen3ASRQuantizationConfig? = nil
    ) {
        self.audioConfig = audioConfig
        self.textConfig = textConfig
        self.modelType = modelType
        self.audioTokenId = audioTokenId
        self.audioStartTokenId = audioStartTokenId
        self.audioEndTokenId = audioEndTokenId
        self.supportLanguages = supportLanguages
        self.quantizationConfig = quantizationConfig
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)

        modelType = try container.decodeIfPresent(String.self, forKey: .modelType) ?? "qwen3_asr"
        supportLanguages = try container.decodeIfPresent([String].self, forKey: .supportLanguages) ?? []

        let thinker = try container.decode(ThinkerConfig.self, forKey: .thinkerConfig)
        audioConfig = thinker.audioConfig
        textConfig = thinker.textConfig
        audioTokenId = thinker.audioTokenId
        audioStartTokenId = thinker.audioStartTokenId
        audioEndTokenId = thinker.audioEndTokenId

        let q1 = try container.decodeIfPresent(Qwen3ASRQuantizationConfig.self, forKey: .quantizationConfig)
        let q2 = try container.decodeIfPresent(Qwen3ASRQuantizationConfig.self, forKey: .quantization)
        quantizationConfig = q1 ?? q2
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(modelType, forKey: .modelType)
        try container.encode(supportLanguages, forKey: .supportLanguages)
        let thinker = ThinkerConfig(
            audioConfig: audioConfig,
            textConfig: textConfig,
            audioTokenId: audioTokenId,
            audioStartTokenId: audioStartTokenId,
            audioEndTokenId: audioEndTokenId
        )
        try container.encode(thinker, forKey: .thinkerConfig)
        if let q = quantizationConfig {
            try container.encode(q, forKey: .quantizationConfig)
        }
    }

    /// Load config from a directory containing config.json
    public static func load(from directory: URL) throws -> Qwen3ASRConfig {
        let url = directory.appendingPathComponent("config.json")
        let data = try Data(contentsOf: url)
        return try JSONDecoder().decode(Qwen3ASRConfig.self, from: data)
    }
}

// MARK: - Errors

public enum Qwen3ASRError: Error, LocalizedError {
    case audioLoadFailed(String)
    case modelLoadFailed(String)
    case tokenizerLoadFailed(String)
    case generationFailed(String)

    public var errorDescription: String? {
        switch self {
        case let .audioLoadFailed(msg): return "Audio load failed: \(msg)"
        case let .modelLoadFailed(msg): return "Model load failed: \(msg)"
        case let .tokenizerLoadFailed(msg): return "Tokenizer load failed: \(msg)"
        case let .generationFailed(msg): return "Generation failed: \(msg)"
        }
    }
}
