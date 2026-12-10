// Cohere Transcribe 2 — Transformer decoder.
//
// Port of `CohereAsrV2Decoder` (transformers, Apache-2.0): pre-RMSNorm layers
// of causal grouped-query self-attention (8 query heads, 4 KV heads) with rotary
// embeddings and per-head QK RMSNorm, cross-attention over the encoder output
// projected to the decoder width, and a SwiGLU feed-forward. There are no biases
// in the decoder. The LM head is the tied token embedding and decoding is greedy.
//
// The prompt runs through MLX's ops: the official q/k/v projections (and
// gate/up) are concatenated at load into one matrix each, so one product serves
// them; the norms and attention are MLX's fused kernels; keys and values go into
// a cache preallocated for the whole sequence; the cross-attention keys and
// values hold only the encoder's real frames, so no step needs a mask. Each
// generated token runs `step`: eight custom kernels per layer and one for the
// LM head and argmax (`CohereDecoderKernels`), over the same weights and caches.
// The matrices are quantized to 8 bits at load by default
// (`CohereDecoderQuantization`): a step reads half the bytes.

import Foundation
import MLX

struct CohereDecoder {
    let config: CohereTranscribeConfig.Decoder
    private let tokens: MLXArray
    private let bridge: CohereLinear
    private let layers: [CohereDecoderLayer]
    private let finalNorm: CohereRMSNorm
    /// Every layer's cross-attention key and value projections, stacked as
    /// `(layers * 2 * heads * headDim, hidden)`: one product per utterance.
    private let crossKeyValues: MLXArray
    /// Every layer's cross-attention key RMSNorm weight, stacked as `(layers, headDim)`.
    private let crossKeyNormWeights: MLXArray
    private let kernels: CohereDecoderKernels
    private let compiledStep: ([MLXArray]) -> [MLXArray]
    /// The tied LM head (the token embedding, which stays dense for lookups).
    private let head: CohereDecoderMatrix

    /// `quantization`: every decoder matrix quantized at load, for the prompt
    /// and the step alike; the cross-attention keys and values, computed once
    /// per utterance, stay dense. A shape the quantized kernels cannot run
    /// loads dense instead.
    init(
        config: CohereTranscribeConfig.Decoder, weights: CohereWeights, quantization: CohereDecoderQuantization?
    ) throws {
        self.config = config
        let prefix = "transf_decoder._decoder"
        tokens = try weights(prefix + ".embedding.token_embedding.weight")
        guard CohereDecoderKernels.supports(config, vocabulary: tokens.dim(0)) else {
            throw CohereTranscribeError.unsupportedDecoderShape
        }
        let quantization = CohereDecoderQuantization.resolved(quantization, for: config)
        fputs("[Cohere] Decoder weights: \(quantization.map { "\($0.bits)-bit" } ?? "dense \(tokens.dtype)")\n", stderr)
        bridge = CohereLinear(weight: try weights(prefix + ".encoder_bridge.weight"), bias: nil)
        layers = try (0 ..< config.layers).map {
            try CohereDecoderLayer(
                config: config, prefix: "\(prefix).layers.\($0)", weights: weights, quantization: quantization)
        }
        head = CohereDecoderMatrix(tokens, quantization: quantization)
        let finalNorm = try weights.rmsNorm(prefix + ".final_norm", eps: config.rmsNormEps)
        self.finalNorm = finalNorm
        let kernels = CohereDecoderKernels(config: config)
        self.kernels = kernels
        compiledStep = Self.compiledStep(
            layers: layers, kernels: kernels, table: tokens, head: head, finalNorm: finalNorm)
        crossKeyValues = concatenated(
            try (0 ..< config.layers).flatMap { layer -> [MLXArray] in
                let cross = "\(prefix).layers.\(layer).cross_attention"
                return [try weights(cross + ".k_proj.weight"), try weights(cross + ".v_proj.weight")]
            },
            axis: 0
        )
        crossKeyNormWeights = stacked(
            try (0 ..< config.layers).map {
                try weights("\(prefix).layers.\($0).cross_attention.k_norm.weight")
            },
            axis: 0
        )
    }

    /// Every tensor the decoder holds; `load` evaluates all of them.
    var tensors: [MLXArray] {
        [tokens, crossKeyValues, crossKeyNormWeights] + bridge.tensors + layers.flatMap(\.tensors) + finalNorm.tensors
            + head.tensors
    }

    /// Positions the self-attention cache holds: the whole generated sequence.
    var maxSequenceLength: Int { min(CohereTranscriber.maxSequenceLength, config.maxPositionEmbeddings) }

    // MARK: - Cross-attention state

    /// The per-layer keys and values of the cross-attention over the encoder's
    /// real frames: computed once per utterance in one fused kernel as two
    /// contiguous arrays `(layers, heads, capacity, headDim)`, with frames past
    /// `frames` zero. Capacities are whole blocks of `framesBlock`, so the
    /// compiled step sees a few shapes, not one per utterance length.
    struct CrossState {
        let paddedKeys: MLXArray
        let paddedValues: MLXArray
        let frames: Int

        /// Layer `layer`'s keys and values over the real frames (for prefill).
        func keys(_ layer: Int) -> MLXArray { paddedKeys[layer, 0..., ..<frames, 0...].expandedDimensions(axis: 0) }
        func values(_ layer: Int) -> MLXArray { paddedValues[layer, 0..., ..<frames, 0...].expandedDimensions(axis: 0) }
    }

    static let framesBlock = 64

    func crossState(encoderHidden: MLXArray, validFrames: Int) -> CrossState {
        // Frames past the audio would get zero attention weight under a mask; leaving
        // them out gives the same result without one.
        let projected = bridge(encoderHidden[0..., ..<validFrames])
        let stacked = matmul(projected, crossKeyValues.T)
        let capacity = (validFrames + Self.framesBlock - 1) / Self.framesBlock * Self.framesBlock
        let (keys, values) = kernels.buildCrossKV(
            stacked: stacked, kNormWeights: crossKeyNormWeights, validFrames: validFrames, capacity: capacity
        )
        return CrossState(paddedKeys: keys, paddedValues: values, frames: validFrames)
    }

    // MARK: - Forward

    /// The greedy token after the prompt `inputIDs` (into an empty `cache`), on
    /// the device and packed as `step` takes it.
    func prefill(_ inputIDs: [Int32], cache: inout CohereDecoderCache, cross: CrossState) -> MLXArray {
        let ids = MLXArray(inputIDs)
        let length = ids.dim(0)
        var hidden = tokens[ids].reshaped(1, length, -1)
        let offset = cache.offset
        var writeDep = MLXArray([UInt32(0)])
        for (index, layer) in layers.enumerated() {
            let (out, writeDone) = layer(
                hidden, cache: cache, layerIndex: index, offset: offset,
                crossKeys: cross.keys(index), crossValues: cross.values(index),
                kernels: kernels, cacheWriteDep: writeDep
            )
            hidden = out
            writeDep = writeDone
        }
        cache.offset += length
        let lastHidden = hidden[0, length - 1, 0...]
        return kernels.argmaxToken(head, lastHidden, norm: finalNorm) + writeDep
    }

    /// The greedy token after `token` (packed, on the device), whose position is
    /// `cache.offset`: the step's kernels, with no host round trip.
    func step(_ token: MLXArray, cache: inout CohereDecoderCache, cross: CrossState) -> MLXArray {
        #if DEBUG
        cache.verifyLayout()
        #endif
        let positions = MLXArray([Int32(cache.offset), Int32(cross.frames)])
        cache.offset += 1
        return compiledStep([token, positions, cross.paddedKeys, cross.paddedValues, cache.keys, cache.values])[0]
    }

    /// `step`'s graph, traced once per cross-attention capacity and replayed:
    /// building 8 custom kernels per layer on the host each step costs about
    /// as much as the GPU's step. Inputs: the packed token, `[offset, frames]`,
    /// the stacked cross-attention keys and values, and the stacked
    /// self-attention cache keys and values.
    private static func compiledStep(
        layers: [CohereDecoderLayer], kernels: CohereDecoderKernels, table: MLXArray, head: CohereDecoderMatrix,
        finalNorm: CohereRMSNorm
    ) -> ([MLXArray]) -> [MLXArray] {
        compile(inputs: [], outputs: []) { inputs in
            let positions = inputs[1]
            let crossKeys = inputs[2]
            let crossValues = inputs[3]
            let selfKeys = inputs[4]
            let selfValues = inputs[5]
            var input = CohereDecoderStepInput.embedding(table: table, token: inputs[0])
            for (index, layer) in layers.enumerated() {
                input = .hidden(layer.step(
                    input, cacheKeys: selfKeys, cacheValues: selfValues, positions: positions,
                    crossKeys: crossKeys, crossValues: crossValues, layerIndex: index,
                    kernels: kernels
                ))
            }
            guard case .hidden(let hidden) = input else { preconditionFailure("a decoder has layers") }
            return [kernels.argmaxToken(head, hidden, norm: finalNorm)]
        }
    }

    /// A token id as `step` reads and writes it: `0xFFFF - id`, which the LM
    /// head's argmax packs under the logit.
    static func packedToken(_ ids: MLXArray) -> MLXArray {
        (MLXArray(UInt32(0xFFFF)) - ids.asType(.uint32)).reshaped(1)
    }

    /// The id of a packed token.
    static func tokenID(_ packed: UInt32) -> Int {
        Int(0xFFFF - (packed & 0xFFFF))
    }

    /// Logits of the last position for `inputIDs` (`(length)`), whose first
    /// `cache.offset` positions are already in `cache`.
    func callAsFunction(inputIDs: MLXArray, cache: inout CohereDecoderCache, cross: CrossState) -> MLXArray {
        let length = inputIDs.dim(0)
        var hidden = tokens[inputIDs].reshaped(1, length, -1)
        let offset = cache.offset
        var writeDep = MLXArray([UInt32(0)])
        for (index, layer) in layers.enumerated() {
            let (out, writeDone) = layer(
                hidden, cache: cache, layerIndex: index, offset: offset,
                crossKeys: cross.keys(index), crossValues: cross.values(index),
                kernels: kernels, cacheWriteDep: writeDep
            )
            hidden = out
            writeDep = writeDone
        }
        cache.offset += length
        hidden = finalNorm(hidden[0..., (length - 1)...])
        return head(hidden.reshaped(1, -1)).reshaped(-1) + writeDep.asType(hidden.dtype)
    }

    /// An empty self-attention cache for one utterance, in the weights' dtype.
    func makeCache() -> CohereDecoderCache {
        CohereDecoderCache(
            layers: config.layers, keyValueHeads: config.keyValueHeads, headDim: config.headDim,
            length: maxSequenceLength, dtype: tokens.dtype
        )
    }
}

/// Self-attention keys and values for every decoder layer as two contiguous
/// tensors `(layers, keyValueHeads, length, headDim)`, preallocated for the
/// whole sequence and written in place.
struct CohereDecoderCache {
    var keys: MLXArray
    var values: MLXArray
    /// Positions already written.
    var offset = 0

    #if DEBUG
    private var layoutVerified = false

    /// The step's attention kernel writes each new key and value into these
    /// arrays' buffers in place. That holds only while MLX neither copies nor
    /// donates a row-contiguous custom-kernel input: an mlx-swift bump must
    /// rerun the token-identity gate. Checked once, before the first step.
    mutating func verifyLayout() {
        guard !layoutVerified else { return }
        layoutVerified = true
        for array in [keys, values] {
            let strides = array.asData(access: .noCopy).strides
            let rowMajor = array.shape.indices.map { array.shape[($0 + 1)...].reduce(1, *) }
            precondition(strides == rowMajor, "Cohere KV cache is not row-contiguous: strides \(strides)")
        }
    }
    #endif

    init(layers count: Int, keyValueHeads: Int, headDim: Int, length: Int, dtype: DType) {
        keys = MLXArray.zeros([count, keyValueHeads, length, headDim], dtype: dtype)
        values = MLXArray.zeros([count, keyValueHeads, length, headDim], dtype: dtype)
    }
}

struct CohereDecoderLayer {
    private let selfAttention: CohereDecoderSelfAttention
    private let crossAttention: CohereDecoderCrossAttention
    private let selfNorm: CohereRMSNorm
    private let crossNorm: CohereRMSNorm
    private let ffnNorm: CohereRMSNorm
    /// The SwiGLU feed-forward: gate_proj and up_proj stacked, and down_proj.
    private let gateUp: CohereDecoderMatrix
    private let down: CohereDecoderMatrix

    init(
        config: CohereTranscribeConfig.Decoder, prefix: String, weights: CohereWeights,
        quantization: CohereDecoderQuantization?
    ) throws {
        selfAttention = try CohereDecoderSelfAttention(
            config: config, prefix: prefix + ".self_attention", weights: weights, quantization: quantization
        )
        crossAttention = try CohereDecoderCrossAttention(
            config: config, prefix: prefix + ".cross_attention", weights: weights, quantization: quantization
        )
        gateUp = CohereDecoderMatrix(
            concatenated(
                [try weights(prefix + ".ffn.gate_proj.weight"), try weights(prefix + ".ffn.up_proj.weight")], axis: 0),
            quantization: quantization)
        down = CohereDecoderMatrix(try weights(prefix + ".ffn.down_proj.weight"), quantization: quantization)
        selfNorm = try weights.rmsNorm(prefix + ".self_norm", eps: config.rmsNormEps)
        crossNorm = try weights.rmsNorm(prefix + ".cross_norm", eps: config.rmsNormEps)
        ffnNorm = try weights.rmsNorm(prefix + ".ffn_norm", eps: config.rmsNormEps)
    }

    func callAsFunction(
        _ x: MLXArray, cache: CohereDecoderCache, layerIndex: Int, offset: Int, crossKeys: MLXArray,
        crossValues: MLXArray, kernels: CohereDecoderKernels, cacheWriteDep: MLXArray
    ) -> (MLXArray, MLXArray) {
        let (hidden, writeDone) = selfAttention(
            selfNorm(x), residual: x, cache: cache, layerIndex: layerIndex, offset: offset,
            kernels: kernels, cacheWriteDep: cacheWriteDep)
        let crossed = crossAttention(crossNorm(hidden), residual: hidden, keys: crossKeys, values: crossValues)
        let projected = gateUp(ffnNorm(crossed))
        let width = projected.dim(-1) / 2
        let gated = cohereSwiGLU([projected[.ellipsis, ..<width], projected[.ellipsis, width...]])[0]
        return (down(gated, residual: crossed), writeDone)
    }

    /// One token through the layer's kernels; returns the layer's output `(hidden)`.
    func step(
        _ input: CohereDecoderStepInput, cacheKeys: MLXArray, cacheValues: MLXArray, positions: MLXArray,
        crossKeys: MLXArray, crossValues: MLXArray, layerIndex: Int, kernels: CohereDecoderKernels
    ) -> MLXArray {
        let hidden = selfAttention.step(
            input, norm: selfNorm, cacheKeys: cacheKeys, cacheValues: cacheValues, layer: layerIndex,
            positions: positions, kernels: kernels)
        let crossed = crossAttention.step(
            hidden, norm: crossNorm, keys: crossKeys, values: crossValues, layer: layerIndex,
            positions: positions, kernels: kernels)
        let gated = kernels.normSwiGLUProduct(gateUp, crossed, norm: ffnNorm)
        return kernels.residualProduct(down, gated, residual: crossed, role: .down)
    }

    var tensors: [MLXArray] {
        selfAttention.tensors + crossAttention.tensors + selfNorm.tensors + crossNorm.tensors + ffnNorm.tensors
            + gateUp.tensors + down.tensors
    }
}

/// Causal grouped-query self-attention with RoPE and per-head QK RMSNorm.
struct CohereDecoderSelfAttention {
    private let heads: Int
    private let keyValueHeads: Int
    private let headDim: Int
    /// q_proj, k_proj and v_proj stacked: `((heads + 2 * keyValueHeads) * headDim, hidden)`.
    private let qkv: CohereDecoderMatrix
    private let oProj: CohereDecoderMatrix
    private let qNorm: CohereRMSNorm
    private let kNorm: CohereRMSNorm
    private let ropeBase: Float

    init(
        config: CohereTranscribeConfig.Decoder, prefix: String, weights: CohereWeights,
        quantization: CohereDecoderQuantization?
    ) throws {
        heads = config.heads
        keyValueHeads = config.keyValueHeads
        headDim = config.headDim
        qkv = CohereDecoderMatrix(
            concatenated(
                [try weights(prefix + ".q_proj.weight"), try weights(prefix + ".k_proj.weight"),
                 try weights(prefix + ".v_proj.weight")],
                axis: 0
            ),
            quantization: quantization)
        oProj = CohereDecoderMatrix(try weights(prefix + ".o_proj.weight"), quantization: quantization)
        qNorm = try weights.rmsNorm(prefix + ".q_norm", eps: config.rmsNormEps)
        kNorm = try weights.rmsNorm(prefix + ".k_norm", eps: config.rmsNormEps)
        ropeBase = config.ropeTheta
    }

    /// `residual` plus the attention output, and the cache-write completion token.
    func callAsFunction(
        _ x: MLXArray, residual: MLXArray, cache: CohereDecoderCache, layerIndex: Int, offset: Int,
        kernels: CohereDecoderKernels, cacheWriteDep: MLXArray
    ) -> (MLXArray, MLXArray) {
        let length = x.dim(1)
        let projected = qkv(x).reshaped(1, length, heads + 2 * keyValueHeads, headDim)
        var query = qNorm(projected[0..., 0..., ..<heads]).transposed(0, 2, 1, 3)
        var key = kNorm(projected[0..., 0..., heads ..< (heads + keyValueHeads)]).transposed(0, 2, 1, 3)
        let value = projected[0..., 0..., (heads + keyValueHeads)...].transposed(0, 2, 1, 3)
        query = MLX.RoPE(query, dimensions: headDim, traditional: false, base: ropeBase, scale: 1, offset: offset)
        key = MLX.RoPE(key, dimensions: headDim, traditional: false, base: ropeBase, scale: 1, offset: offset)

        let writeDone = kernels.writeCache(
            key: key, value: value, cache: cache, layer: layerIndex, offset: offset, after: cacheWriteDep)
        let attnKeys: MLXArray
        let attnValues: MLXArray
        if offset == 0 {
            attnKeys = key
            attnValues = value
        } else {
            eval(writeDone)
            let end = offset + length
            attnKeys = cache.keys[layerIndex, 0..., ..<end, 0...].expandedDimensions(axis: 0)
            attnValues = cache.values[layerIndex, 0..., ..<end, 0...].expandedDimensions(axis: 0)
        }
        let attended = MLXFast.scaledDotProductAttention(
            queries: query, keys: attnKeys, values: attnValues,
            scale: 1 / Float(headDim).squareRoot(), mask: length > 1 ? .causal : .none
        )
        return (oProj(attended.transposed(0, 2, 1, 3).reshaped(1, length, heads * headDim), residual: residual), writeDone)
    }

    /// `x + attention(norm(x))` for one token, `x` the input's hidden state.
    func step(
        _ input: CohereDecoderStepInput, norm: CohereRMSNorm, cacheKeys: MLXArray, cacheValues: MLXArray,
        layer: Int, positions: MLXArray, kernels: CohereDecoderKernels
    ) -> MLXArray {
        let (projected, x) = kernels.normProduct(qkv, input, norm: norm, role: .qkv)
        let attended = kernels.selfAttention(
            qkv: projected, qNorm: qNorm, kNorm: kNorm, cacheKeys: cacheKeys, cacheValues: cacheValues,
            layer: layer, positions: positions)
        return kernels.residualProduct(oProj, attended, residual: x, role: .selfO)
    }

    var tensors: [MLXArray] { qkv.tensors + oProj.tensors + qNorm.tensors + kNorm.tensors }
}

/// Cross-attention over the projected encoder output, with per-head QK RMSNorm
/// and no rotary embedding. Its keys and values come from `CohereDecoder.crossState`.
struct CohereDecoderCrossAttention {
    private let heads: Int
    private let headDim: Int
    private let qProj: CohereDecoderMatrix
    private let oProj: CohereDecoderMatrix
    private let qNorm: CohereRMSNorm

    init(
        config: CohereTranscribeConfig.Decoder, prefix: String, weights: CohereWeights,
        quantization: CohereDecoderQuantization?
    ) throws {
        heads = config.heads
        headDim = config.headDim
        qProj = CohereDecoderMatrix(try weights(prefix + ".q_proj.weight"), quantization: quantization)
        oProj = CohereDecoderMatrix(try weights(prefix + ".o_proj.weight"), quantization: quantization)
        qNorm = try weights.rmsNorm(prefix + ".q_norm", eps: config.rmsNormEps)
    }

    /// `residual` plus the attention output.
    func callAsFunction(_ x: MLXArray, residual: MLXArray, keys: MLXArray, values: MLXArray) -> MLXArray {
        let length = x.dim(1)
        let query = qNorm(qProj(x).reshaped(1, length, heads, headDim)).transposed(0, 2, 1, 3)
        let attended = MLXFast.scaledDotProductAttention(
            queries: query, keys: keys, values: values, scale: 1 / Float(headDim).squareRoot(), mask: .none
        )
        return oProj(attended.transposed(0, 2, 1, 3).reshaped(1, length, heads * headDim), residual: residual)
    }

    /// `x + attention(norm(x))` for one token over the utterance's keys and values.
    func step(
        _ x: MLXArray, norm: CohereRMSNorm, keys: MLXArray, values: MLXArray, layer: Int, positions: MLXArray,
        kernels: CohereDecoderKernels
    ) -> MLXArray {
        let (query, _) = kernels.normProduct(qProj, .hidden(x), norm: norm, role: .crossQ)
        let attended = kernels.crossAttention(
            query: query, qNorm: qNorm, keys: keys, values: values, layer: layer, positions: positions)
        return kernels.residualProduct(oProj, attended, residual: x, role: .crossO)
    }

    var tensors: [MLXArray] {
        qProj.tensors + oProj.tensors + qNorm.tensors
    }
}
