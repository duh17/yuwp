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
        /// The config declares which modules carry a bias; a missing declared
        /// bias is an error, not a silently bias-free module.
        var mlpBias = true
        var convolutionBias = true
        var attentionOutputBias = true
        /// NeMo scales both feed-forward residuals of a block by this factor.
        var feedForwardResidualScale: Float = 0.5

        /// Number of stride-2 subsampling stages: log2(subsampling_factor).
        var subsamplingStages: Int { Int(log2(Double(subsamplingFactor))) }
    }

    struct Decoder {
        var hiddenSize = 1024
        var layers = 8
        var heads = 8
        var keyValueHeads = 4
        var headDim = 128
        var intermediateSize = 3072
        var rmsNormEps: Float = 2.44140625e-10
        var ropeTheta: Float = 10_000
        var maxPositionEmbeddings = 4096
        var eosTokenID = 3
        var decoderStartTokenID = 13_764
    }

    /// `alignment_head_config`: the word timestamp (CTC) head and the word
    /// boundary head, and the encoder blocks they read.
    struct AlignmentHead: Equatable {
        var wordTimestampLayer = 8
        var vocabSize = 14_965
        var wordBoundaryLayer = 24
        var hiddenSize = 256
        var kernelSize = 5
        var wordBoundaryDilations = [1, 2, 4, 8]
    }

    var encoder = Encoder()
    var decoder = Decoder()
    /// Nil for a checkpoint whose config declares no alignment heads.
    var alignmentHead: AlignmentHead?

    static func load(from directory: URL) throws -> CohereTranscribeConfig {
        let url = directory.appendingPathComponent("config.json")
        guard let data = FileManager.default.contents(atPath: url.path) else {
            throw CohereTranscribeError.missingConfig(directory)
        }
        guard let root = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else {
            throw CohereTranscribeError.unreadableConfig(url)
        }
        var config = CohereTranscribeConfig()
        // `save_pretrained()` writes the key as JSON null; only a value is quantized.
        func declaresQuantization(_ value: Any?) -> Bool { value != nil && !(value is NSNull) }
        if declaresQuantization(root["quantization"]) || declaresQuantization(root["quantization_config"]) {
            throw CohereTranscribeError.quantizedConfig(directory)
        }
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
        config.encoder.mlpBias = bool(encoder, "mlp_bias", config.encoder.mlpBias)
        config.encoder.convolutionBias = bool(encoder, "convolution_bias", config.encoder.convolutionBias)
        config.encoder.attentionOutputBias = bool(
            encoder, "attention_output_bias", config.encoder.attentionOutputBias)
        config.encoder.feedForwardResidualScale = float(
            encoder, "feed_forward_residual_scale", config.encoder.feedForwardResidualScale)
        config.encoder.headDim = int(encoder, "head_dim", config.encoder.hiddenSize / config.encoder.heads)
        config.encoder.ropeTheta = ropeTheta(encoder, config.encoder.ropeTheta)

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
        config.decoder.eosTokenID = int(decoder, "eos_token_id", config.decoder.eosTokenID)

        config.decoder.eosTokenID = int(root, "eos_token_id", config.decoder.eosTokenID)
        config.decoder.decoderStartTokenID = int(
            root, "decoder_start_token_id", config.decoder.decoderStartTokenID)

        if let head = root["alignment_head_config"] as? [String: Any] {
            var alignment = AlignmentHead()
            alignment.wordTimestampLayer = int(head, "word_timestamp_layer", alignment.wordTimestampLayer)
            alignment.vocabSize = int(head, "vocab_size", alignment.vocabSize)
            alignment.wordBoundaryLayer = int(head, "word_boundary_layer", alignment.wordBoundaryLayer)
            alignment.hiddenSize = int(head, "hidden_size", alignment.hiddenSize)
            alignment.kernelSize = int(head, "kernel_size", alignment.kernelSize)
            if let dilations = head["word_boundary_dilations"] as? [NSNumber] {
                alignment.wordBoundaryDilations = dilations.map(\.intValue)
            }
            // The boundary head runs exact GELU (`cohereGELU`), the official default.
            let activation = head["hidden_act"] as? String ?? "gelu"
            guard activation == "gelu" else {
                throw CohereTranscribeError.unsupportedAlignmentActivation(activation)
            }
            // The heads read encoder blocks by index (2B: 8 and 24 of 48; Nano: 8 and 18 of 24).
            for layer in [alignment.wordTimestampLayer, alignment.wordBoundaryLayer]
            where !(0 ..< config.encoder.layers).contains(layer) {
                throw CohereTranscribeError.alignmentLayerOutOfRange(layer: layer, encoderLayers: config.encoder.layers)
            }
            config.alignmentHead = alignment
        }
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

    private static func bool(_ dict: [String: Any], _ key: String, _ fallback: Bool) -> Bool {
        (dict[key] as? NSNumber)?.boolValue ?? fallback
    }
}

enum CohereTranscribeError: LocalizedError, Equatable {
    case missingConfig(URL)
    case unreadableConfig(URL)
    case quantizedConfig(URL)
    case missingWeights(URL)
    case missingWeight(String)
    case unsupportedWeightType(key: String, type: String)
    case unusedWeights([String])
    case unusableTokenizer(String)
    case alignmentLayerOutOfRange(layer: Int, encoderLayers: Int)
    case unsupportedAlignmentActivation(String)
    case unsupportedDecoderShape

    var errorDescription: String? {
        switch self {
        case .missingConfig(let url):
            return "No config.json in \(url.path)"
        case .unreadableConfig(let url):
            return "config.json in \(url.path) is not a JSON object"
        case .quantizedConfig(let url):
            return "Cohere Transcribe 2 checkpoint \(url.path) declares quantization; this port runs "
                + "unquantized bf16, f16 or f32 weights"
        case .missingWeights(let url):
            return "No model*.safetensors in \(url.path)"
        case .missingWeight(let key):
            return "Cohere Transcribe 2 checkpoint is missing the tensor \(key)"
        case .unsupportedWeightType(let key, let type):
            return "Cohere Transcribe 2 tensor \(key) is \(type); this port runs bf16, f16 or f32 weights"
        case .unusedWeights(let keys):
            return "Cohere Transcribe 2 checkpoint has tensors this port never reads: "
                + keys.sorted().joined(separator: ", ")
        case .unusableTokenizer(let detail):
            return "Cohere Transcribe 2 tokenizer error: \(detail)"
        case .alignmentLayerOutOfRange(let layer, let encoderLayers):
            return "Cohere Transcribe 2 alignment_head_config reads encoder block \(layer); the encoder has "
                + "\(encoderLayers)"
        case .unsupportedAlignmentActivation(let activation):
            return "Cohere Transcribe 2 alignment_head_config.hidden_act is \(activation); this port runs gelu"
        case .unsupportedDecoderShape:
            return "Cohere Transcribe 2 decoder_config has a shape this port's decoder kernels do not run"
        }
    }
}
