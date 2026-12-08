// Cohere Transcribe 2 — Transformer decoder.
//
// Port of `CohereAsrV2Decoder` (transformers, Apache-2.0): 8 pre-RMSNorm layers
// of causal grouped-query self-attention (8 query heads, 4 KV heads) with rotary
// embeddings and per-head QK RMSNorm, cross-attention over the encoder output
// projected to the decoder width, and a SwiGLU feed-forward. There are no biases
// in the decoder. The LM head is the tied token embedding and decoding is greedy.

import MLX

struct CohereDecoder {
    let config: CohereTranscribeConfig.Decoder
    private let tokens: MLXArray
    private let bridge: CohereLinear
    private let layers: [CohereDecoderLayer]
    private let finalNorm: CohereRMSNorm

    init(config: CohereTranscribeConfig.Decoder, weights: CohereWeights) throws {
        self.config = config
        tokens = try weights("transf_decoder._decoder.embedding.token_embedding.weight")
        bridge = CohereLinear(weight: try weights("transf_decoder._decoder.encoder_bridge.weight"), bias: nil)
        layers = try (0 ..< config.layers).map {
            try CohereDecoderLayer(
                config: config, prefix: "transf_decoder._decoder.layers.\($0)", weights: weights
            )
        }
        finalNorm = try weights.rmsNorm("transf_decoder._decoder.final_norm", eps: config.rmsNormEps)
    }

    /// Every tensor the decoder holds; `load` evaluates all of them.
    var tensors: [MLXArray] {
        [tokens] + bridge.tensors + layers.flatMap(\.tensors) + finalNorm.tensors
    }

    // MARK: - Cross-attention state

    /// Encoder output projected to the decoder width, and the per-layer keys and
    /// values of the cross-attention: computed once per utterance.
    struct CrossState {
        let keys: [MLXArray]
        let values: [MLXArray]
        /// `(1, 1, 1, frames)` additive mask over the encoder's real frames.
        let mask: MLXArray
    }

    func crossState(encoderHidden: MLXArray, validFrames: Int) -> CrossState {
        let projected = bridge(encoderHidden)
        let total = projected.dim(1)
        let keep = MLXArray(Int32(0) ..< Int32(total)) .< Int32(validFrames)
        let mask = which(keep[.newAxis, .newAxis, .newAxis, 0...], MLXArray.zeros([1]), MLXArray(Float(-1e30)))
        return CrossState(
            keys: layers.map { $0.crossAttention.keys(projected) },
            values: layers.map { $0.crossAttention.values(projected) },
            mask: mask
        )
    }

    // MARK: - Forward

    /// Logits of the last position for `inputIDs`, whose first `cachedTokens`
    /// positions are already in `cache`.
    func callAsFunction(
        inputIDs: [Int32], cachedTokens: Int, cache: inout CohereDecoderCache, cross: CrossState
    ) -> MLXArray {
        self(inputIDs: MLXArray(inputIDs), cachedTokens: cachedTokens, cache: &cache, cross: cross)
    }

    /// The same with the ids already on the device (`(length)`), so a token chosen
    /// on the GPU can feed the next step without a host round trip.
    func callAsFunction(
        inputIDs: MLXArray, cachedTokens: Int, cache: inout CohereDecoderCache, cross: CrossState
    ) -> MLXArray {
        let length = inputIDs.dim(0)
        var hidden = tokens[inputIDs].reshaped(1, length, -1)
        let mask: MLXArray? = cachedTokens == 0 && length > 1 ? Self.causalMask(length) : nil
        for (index, layer) in layers.enumerated() {
            hidden = layer(
                hidden, mask: mask, cache: &cache.layers[index], cachedTokens: cachedTokens,
                crossKeys: cross.keys[index], crossValues: cross.values[index], crossMask: cross.mask
            )
        }
        hidden = finalNorm(hidden)
        return hidden[0, length - 1].matmul(tokens.T)
    }

    /// Additive causal mask `(1, 1, length, length)`: 0 where the key is at or
    /// before the query, a large negative value after it.
    static func causalMask(_ length: Int) -> MLXArray {
        let positions = MLXArray(Int32(0) ..< Int32(length))
        let keep = positions[.newAxis, 0...] .<= positions[0..., .newAxis]
        return which(keep[.newAxis, .newAxis], MLXArray.zeros([1]), MLXArray(Float(-1e30)))
    }
}

/// Running self-attention keys and values, one pair per decoder layer.
struct CohereDecoderCache {
    var layers: [Layer]

    struct Layer {
        var keys: MLXArray?
        var values: MLXArray?
    }

    init(layers count: Int) {
        layers = Array(repeating: Layer(keys: nil, values: nil), count: count)
    }
}

struct CohereDecoderLayer {
    let crossAttention: CohereDecoderCrossAttention
    private let selfAttention: CohereDecoderSelfAttention
    private let mlp: CohereFeedForward
    private let selfNorm: CohereRMSNorm
    private let crossNorm: CohereRMSNorm
    private let ffnNorm: CohereRMSNorm

    init(config: CohereTranscribeConfig.Decoder, prefix: String, weights: CohereWeights) throws {
        selfAttention = try CohereDecoderSelfAttention(
            config: config, prefix: prefix + ".self_attention", weights: weights
        )
        crossAttention = try CohereDecoderCrossAttention(
            config: config, prefix: prefix + ".cross_attention", weights: weights
        )
        mlp = try CohereFeedForward(prefix: prefix + ".ffn", bias: .absent, weights: weights)
        selfNorm = try weights.rmsNorm(prefix + ".self_norm", eps: config.rmsNormEps)
        crossNorm = try weights.rmsNorm(prefix + ".cross_norm", eps: config.rmsNormEps)
        ffnNorm = try weights.rmsNorm(prefix + ".ffn_norm", eps: config.rmsNormEps)
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXArray?, cache: inout CohereDecoderCache.Layer, cachedTokens: Int,
        crossKeys: MLXArray, crossValues: MLXArray, crossMask: MLXArray
    ) -> MLXArray {
        var hidden = x
        var residual = hidden
        hidden = selfAttention(selfNorm(hidden), mask: mask, cache: &cache, cachedTokens: cachedTokens)
        hidden = residual + hidden

        residual = hidden
        hidden = crossAttention(
            crossNorm(hidden), keys: crossKeys, values: crossValues, mask: crossMask
        )
        hidden = residual + hidden

        residual = hidden
        hidden = mlp(ffnNorm(hidden))
        return residual + hidden
    }

    var tensors: [MLXArray] {
        selfAttention.tensors + crossAttention.tensors + mlp.tensors + selfNorm.tensors
            + crossNorm.tensors + ffnNorm.tensors
    }
}

/// Causal grouped-query self-attention with RoPE and per-head QK RMSNorm.
struct CohereDecoderSelfAttention {
    private let heads: Int
    private let keyValueHeads: Int
    private let headDim: Int
    private let qProj: CohereLinear
    private let kProj: CohereLinear
    private let vProj: CohereLinear
    private let oProj: CohereLinear
    private let qNorm: CohereRMSNorm
    private let kNorm: CohereRMSNorm
    private let ropeBase: Float

    init(config: CohereTranscribeConfig.Decoder, prefix: String, weights: CohereWeights) throws {
        heads = config.heads
        keyValueHeads = config.keyValueHeads
        headDim = config.headDim
        qProj = try weights.linear(prefix + ".q_proj", bias: .absent)
        kProj = try weights.linear(prefix + ".k_proj", bias: .absent)
        vProj = try weights.linear(prefix + ".v_proj", bias: .absent)
        oProj = try weights.linear(prefix + ".o_proj", bias: .absent)
        qNorm = try weights.rmsNorm(prefix + ".q_norm", eps: config.rmsNormEps)
        kNorm = try weights.rmsNorm(prefix + ".k_norm", eps: config.rmsNormEps)
        ropeBase = config.ropeTheta
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXArray?, cache: inout CohereDecoderCache.Layer, cachedTokens: Int
    ) -> MLXArray {
        let length = x.dim(1)
        var query = qNorm(qProj(x).reshaped(1, length, heads, headDim)).transposed(0, 2, 1, 3)
        var key = kNorm(kProj(x).reshaped(1, length, keyValueHeads, headDim)).transposed(0, 2, 1, 3)
        var value = vProj(x).reshaped(1, length, keyValueHeads, headDim).transposed(0, 2, 1, 3)
        query = MLX.RoPE(
            query, dimensions: headDim, traditional: false, base: ropeBase, scale: 1, offset: cachedTokens
        )
        key = MLX.RoPE(key, dimensions: headDim, traditional: false, base: ropeBase, scale: 1, offset: cachedTokens)

        if let cachedKeys = cache.keys, let cachedValues = cache.values {
            key = concatenated([cachedKeys, key], axis: 2)
            value = concatenated([cachedValues, value], axis: 2)
        }
        cache.keys = key
        cache.values = value

        // Grouped query attention: each KV head serves heads/keyValueHeads query heads.
        let group = heads / keyValueHeads
        let indices = MLXArray((0 ..< heads).map { Int32($0 / group) })
        let keys = group == 1 ? key : key.take(indices, axis: 1)
        let values = group == 1 ? value : value.take(indices, axis: 1)
        var scores = (query.asType(.float32) * (1 / Float(headDim).squareRoot()))
            .matmul(keys.asType(.float32).transposed(0, 1, 3, 2))
        if let mask { scores = scores + mask }
        let probabilities = softmax(scores, axis: -1).asType(query.dtype)
        let attended = probabilities.matmul(values).transposed(0, 2, 1, 3).reshaped(1, length, heads * headDim)
        return oProj(attended)
    }

    var tensors: [MLXArray] {
        qProj.tensors + kProj.tensors + vProj.tensors + oProj.tensors + qNorm.tensors + kNorm.tensors
    }
}

/// Cross-attention over the projected encoder output, with per-head QK RMSNorm
/// and no rotary embedding.
struct CohereDecoderCrossAttention {
    private let heads: Int
    private let headDim: Int
    private let qProj: CohereLinear
    private let kProj: CohereLinear
    private let vProj: CohereLinear
    private let oProj: CohereLinear
    private let qNorm: CohereRMSNorm
    private let kNorm: CohereRMSNorm

    init(config: CohereTranscribeConfig.Decoder, prefix: String, weights: CohereWeights) throws {
        heads = config.heads
        headDim = config.headDim
        qProj = try weights.linear(prefix + ".q_proj", bias: .absent)
        kProj = try weights.linear(prefix + ".k_proj", bias: .absent)
        vProj = try weights.linear(prefix + ".v_proj", bias: .absent)
        oProj = try weights.linear(prefix + ".o_proj", bias: .absent)
        qNorm = try weights.rmsNorm(prefix + ".q_norm", eps: config.rmsNormEps)
        kNorm = try weights.rmsNorm(prefix + ".k_norm", eps: config.rmsNormEps)
    }

    func keys(_ encoder: MLXArray) -> MLXArray {
        let length = encoder.dim(1)
        return kNorm(kProj(encoder).reshaped(1, length, heads, headDim)).transposed(0, 2, 1, 3)
    }

    func values(_ encoder: MLXArray) -> MLXArray {
        let length = encoder.dim(1)
        return vProj(encoder).reshaped(1, length, heads, headDim).transposed(0, 2, 1, 3)
    }

    func callAsFunction(_ x: MLXArray, keys: MLXArray, values: MLXArray, mask: MLXArray) -> MLXArray {
        let length = x.dim(1)
        let query = qNorm(qProj(x).reshaped(1, length, heads, headDim)).transposed(0, 2, 1, 3)
        let scores = (query.asType(.float32) * (1 / Float(headDim).squareRoot()))
            .matmul(keys.asType(.float32).transposed(0, 1, 3, 2)) + mask
        let probabilities = softmax(scores, axis: -1).asType(query.dtype)
        let attended = probabilities.matmul(values).transposed(0, 2, 1, 3)
            .reshaped(1, length, heads * headDim)
        return oProj(attended)
    }

    var tensors: [MLXArray] {
        qProj.tensors + kProj.tensors + vProj.tensors + oProj.tensors + qNorm.tensors + kNorm.tensors
    }
}
