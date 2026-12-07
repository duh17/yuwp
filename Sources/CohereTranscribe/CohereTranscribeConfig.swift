// Cohere Transcribe 2 — checkpoint shape, read from `config.json`.
//
// Port of `CohereAsrV2Config` / `CohereAsrV2EncoderConfig` /
// `CohereAsrV2DecoderConfig` (transformers, Apache-2.0). Every field either
// comes from the checkpoint's config or is the reference default it overrides.

import Foundation

struct CohereTranscribeConfig {
    struct Encoder {
        var hiddenSize = 1280
        var layers = 48
        var heads = 8
        var headDim = 160
        var intermediateSize = 3840
        var convKernelSize = 9
        var subsamplingFactor = 8
        var subsamplingConvChannels = 256
        var subsamplingConvKernelSize = 3
        var subsamplingConvStride = 2
        var melBins = 128
        var rmsNormEps: Float = 2.44140625e-10
        var ropeTheta: Float = 10_000
        /// NeMo scales both feed-forward residuals of a block by this factor.
        var feedForwardResidualScale: Float = 0.5

        /// Number of stride-2 subsampling stages: log2(subsampling_factor).
        var subsamplingStages: Int { Int(log2(Double(subsamplingFactor))) }
    }

    struct Decoder {
        var vocabSize = 16_384
        var hiddenSize = 1024
        var layers = 8
        var heads = 8
        var keyValueHeads = 4
        var headDim = 128
        var intermediateSize = 3072
        var rmsNormEps: Float = 2.44140625e-10
        var ropeTheta: Float = 10_000
        var maxPositionEmbeddings = 4096
        var padTokenID = 2
        var eosTokenID = 3
        var decoderStartTokenID = 13_764
    }

    var encoder = Encoder()
    var decoder = Decoder()
    var vocabSize = 16_384

    static func load(from directory: URL) throws -> CohereTranscribeConfig {
        let url = directory.appendingPathComponent("config.json")
        guard let data = FileManager.default.contents(atPath: url.path) else {
            throw CohereTranscribeError.missingConfig(directory)
        }
        guard let root = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else {
            throw CohereTranscribeError.unreadableConfig(url)
        }
        var config = CohereTranscribeConfig()
        let encoder = root["encoder_config"] as? [String: Any] ?? [:]
        let decoder = root["decoder_config"] as? [String: Any] ?? [:]

        config.encoder.hiddenSize = int(encoder, "hidden_size", config.encoder.hiddenSize)
        config.encoder.layers = int(encoder, "num_hidden_layers", config.encoder.layers)
        config.encoder.heads = int(encoder, "num_attention_heads", config.encoder.heads)
        config.encoder.intermediateSize = int(encoder, "intermediate_size", config.encoder.intermediateSize)
        config.encoder.convKernelSize = int(encoder, "conv_kernel_size", config.encoder.convKernelSize)
        config.encoder.subsamplingFactor = int(encoder, "subsampling_factor", config.encoder.subsamplingFactor)
        config.encoder.subsamplingConvChannels = int(
            encoder, "subsampling_conv_channels", config.encoder.subsamplingConvChannels)
        config.encoder.subsamplingConvKernelSize = int(
            encoder, "subsampling_conv_kernel_size", config.encoder.subsamplingConvKernelSize)
        config.encoder.subsamplingConvStride = int(
            encoder, "subsampling_conv_stride", config.encoder.subsamplingConvStride)
        config.encoder.melBins = int(encoder, "num_mel_bins", config.encoder.melBins)
        config.encoder.rmsNormEps = float(encoder, "rms_norm_eps", config.encoder.rmsNormEps)
        config.encoder.feedForwardResidualScale = float(
            encoder, "feed_forward_residual_scale", config.encoder.feedForwardResidualScale)
        config.encoder.headDim = int(encoder, "head_dim", config.encoder.hiddenSize / config.encoder.heads)
        config.encoder.ropeTheta = ropeTheta(encoder, config.encoder.ropeTheta)

        config.decoder.vocabSize = int(decoder, "vocab_size", config.decoder.vocabSize)
        config.decoder.hiddenSize = int(decoder, "hidden_size", config.decoder.hiddenSize)
        config.decoder.layers = int(decoder, "num_hidden_layers", config.decoder.layers)
        config.decoder.heads = int(decoder, "num_attention_heads", config.decoder.heads)
        config.decoder.keyValueHeads = int(decoder, "num_key_value_heads", config.decoder.keyValueHeads)
        config.decoder.headDim = int(decoder, "head_dim", config.decoder.headDim)
        config.decoder.intermediateSize = int(decoder, "intermediate_size", config.decoder.intermediateSize)
        config.decoder.rmsNormEps = float(decoder, "rms_norm_eps", config.decoder.rmsNormEps)
        config.decoder.ropeTheta = ropeTheta(decoder, config.decoder.ropeTheta)
        config.decoder.maxPositionEmbeddings = int(
            decoder, "max_position_embeddings", config.decoder.maxPositionEmbeddings)
        config.decoder.padTokenID = int(decoder, "pad_token_id", config.decoder.padTokenID)
        config.decoder.eosTokenID = int(decoder, "eos_token_id", config.decoder.eosTokenID)

        config.vocabSize = int(root, "vocab_size", config.vocabSize)
        config.decoder.eosTokenID = int(root, "eos_token_id", config.decoder.eosTokenID)
        config.decoder.padTokenID = int(root, "pad_token_id", config.decoder.padTokenID)
        config.decoder.decoderStartTokenID = int(
            root, "decoder_start_token_id", config.decoder.decoderStartTokenID)
        return config
    }

    /// `rope_parameters.rope_theta` (transformers' single RoPE config object).
    private static func ropeTheta(_ dict: [String: Any], _ fallback: Float) -> Float {
        guard let rope = dict["rope_parameters"] as? [String: Any] else { return fallback }
        return float(rope, "rope_theta", fallback)
    }

    private static func int(_ dict: [String: Any], _ key: String, _ fallback: Int) -> Int {
        (dict[key] as? NSNumber)?.intValue ?? fallback
    }

    private static func float(_ dict: [String: Any], _ key: String, _ fallback: Float) -> Float {
        if let number = dict[key] as? NSNumber { return number.floatValue }
        if let text = dict[key] as? String, let value = Float(text) { return value }
        return fallback
    }
}

enum CohereTranscribeError: LocalizedError, Equatable {
    case missingConfig(URL)
    case unreadableConfig(URL)
    case missingWeights(URL)
    case missingWeight(String)
    case unusableTokenizer(String)

    var errorDescription: String? {
        switch self {
        case .missingConfig(let url):
            return "No config.json in \(url.path)"
        case .unreadableConfig(let url):
            return "config.json in \(url.path) is not a JSON object"
        case .missingWeights(let url):
            return "No model*.safetensors in \(url.path)"
        case .missingWeight(let key):
            return "Cohere Transcribe 2 checkpoint is missing the tensor \(key)"
        case .unusableTokenizer(let detail):
            return "Cohere Transcribe 2 tokenizer error: \(detail)"
        }
    }
}
