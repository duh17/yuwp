// Nemotron 3.5 Transcribe — Nemotron-H hybrid decoder (Mamba-2, attention, MoE).
//
// Ported from mlx-lm's nemotron_h.py as vendored by mlx-audio (MIT, Copyright ©
// 2025 Apple Inc.) together with mlx-audio's speech-checkpoint precision
// contract (language_model.py): float32 Mamba scan, skip connection and gated
// RMSNorm. mlx-swift-lm's NemotronH keeps its backbone private and only takes
// token ids; this decoder takes input embeddings so audio can be spliced in.
// Weights use mlx-audio's 4-bit affine key layout.

import Foundation
import MLX
import MLXFast

final class NemotronHCache {
    fileprivate var conv: [MLXArray?]
    fileprivate var ssm: [MLXArray?]
    fileprivate var keys: [MLXArray?]
    fileprivate var values: [MLXArray?]
    private(set) var offset = 0

    init(layers: Int) {
        conv = Array(repeating: nil, count: layers)
        ssm = Array(repeating: nil, count: layers)
        keys = Array(repeating: nil, count: layers)
        values = Array(repeating: nil, count: layers)
    }

    fileprivate func advance(_ count: Int) { offset += count }

    /// Recurrent and attention state, for evaluation between prefill windows.
    var state: [MLXArray] { (conv + ssm + keys + values).compactMap { $0 } }
}

final class NemotronHLanguageModel {
    private enum Mixer {
        case mamba(Mamba)
        case attention(Attention)
        case moe(MoE)
    }

    private struct Layer {
        let norm: MLXArray
        let mixer: Mixer
    }

    private struct Mamba {
        let inProj: NemotronLinear
        let convWeight: MLXArray
        let convBias: MLXArray?
        let aLog: MLXArray
        let d: MLXArray
        let dtBias: MLXArray
        let norm: MLXArray
        let outProj: NemotronLinear
    }

    private struct Attention {
        let q: NemotronLinear
        let k: NemotronLinear
        let v: NemotronLinear
        let o: NemotronLinear
    }

    private struct MoE {
        let gate: MLXArray
        let correctionBias: MLXArray
        let up: SwitchWeights
        let down: SwitchWeights
        let sharedUp: NemotronLinear
        let sharedDown: NemotronLinear
    }

    private struct SwitchWeights {
        let weight: MLXArray
        let scales: MLXArray
        let biases: MLXArray?
    }

    let config: NemotronTranscribeConfig.Language
    private let embedWeight: MLXArray
    private let embedScales: MLXArray
    private let embedBiases: MLXArray?
    private let layers: [Layer]
    private let finalNorm: MLXArray
    private let lmHead: NemotronLinear
    private let groupSize: Int
    private let bits: Int
    /// Inputs: gate logits, correction bias. Outputs: expert indices and mixing weights.
    private let route: @Sendable ([MLXArray]) -> [MLXArray]

    init(config: NemotronTranscribeConfig.Language, weights: NemotronWeights) throws {
        self.config = config
        groupSize = weights.groupSize
        bits = weights.bits
        route = Self.makeRouting(
            topK: config.expertsPerToken, normalize: config.normTopKProb, scale: config.routedScalingFactor
        )
        embedWeight = try weights("llm.backbone.embeddings.weight")
        embedScales = try weights("llm.backbone.embeddings.scales")
        embedBiases = weights.optional("llm.backbone.embeddings.biases")
        finalNorm = try weights("llm.backbone.norm_f.weight")
        lmHead = try weights.linear("llm.lm_head")
        layers = try config.blockTypes.enumerated().map { index, type in
            let p = "llm.backbone.layers.\(index)"
            let m = p + ".mixer"
            let mixer: Mixer
            switch type {
            case "mamba":
                mixer = .mamba(Mamba(
                    inProj: try weights.linear(m + ".in_proj"),
                    convWeight: try weights(m + ".conv1d.weight"),
                    convBias: weights.optional(m + ".conv1d.bias"),
                    aLog: try weights(m + ".A_log"),
                    d: try weights(m + ".D"),
                    dtBias: try weights(m + ".dt_bias"),
                    norm: try weights(m + ".norm.weight"),
                    outProj: try weights.linear(m + ".out_proj")
                ))
            case "attention":
                mixer = .attention(Attention(
                    q: try weights.linear(m + ".q_proj"), k: try weights.linear(m + ".k_proj"),
                    v: try weights.linear(m + ".v_proj"), o: try weights.linear(m + ".o_proj")
                ))
            default:
                func switchWeights(_ name: String) throws -> SwitchWeights {
                    SwitchWeights(
                        weight: try weights("\(m).switch_mlp.\(name).weight"),
                        scales: try weights("\(m).switch_mlp.\(name).scales"),
                        biases: weights.optional("\(m).switch_mlp.\(name).biases")
                    )
                }
                mixer = .moe(MoE(
                    gate: try weights(m + ".gate.weight"),
                    correctionBias: try weights(m + ".gate.e_score_correction_bias"),
                    up: try switchWeights("fc1"),
                    down: try switchWeights("fc2"),
                    sharedUp: try weights.linear(m + ".shared_experts.up_proj"),
                    sharedDown: try weights.linear(m + ".shared_experts.down_proj")
                ))
            }
            return Layer(norm: try weights(p + ".norm.weight"), mixer: mixer)
        }
    }

    func makeCache() -> NemotronHCache { NemotronHCache(layers: layers.count) }

    func embed(_ tokens: MLXArray) -> MLXArray {
        dequantized(
            embedWeight[tokens], scales: embedScales[tokens], biases: embedBiases?[tokens],
            groupSize: groupSize, bits: bits
        )
    }

    /// Run the backbone over (1, length, hidden) embeddings and return the final hidden states.
    func hiddenStates(_ embeddings: MLXArray, cache: NemotronHCache) -> MLXArray {
        var h = embeddings
        for (index, layer) in layers.enumerated() {
            let normalized = MLXFast.rmsNorm(h, weight: layer.norm, eps: config.normEps)
            let mixed: MLXArray
            switch layer.mixer {
            case .mamba(let mamba): mixed = self.mamba(mamba, normalized, index: index, cache: cache)
            case .attention(let attention): mixed = self.attention(attention, normalized, index: index, cache: cache)
            case .moe(let moe): mixed = self.moe(moe, normalized)
            }
            h = h + mixed
        }
        cache.advance(embeddings.dim(1))
        return MLXFast.rmsNorm(h, weight: finalNorm, eps: config.normEps)
    }

    func logits(_ hidden: MLXArray) -> MLXArray { lmHead(hidden) }

    // MARK: - Mixers

    private func mamba(_ m: Mamba, _ x: MLXArray, index: Int, cache: NemotronHCache) -> MLXArray {
        let c = config
        let inner = c.mambaInner
        let projected = m.inProj(x)
        let parts = split(projected, indices: [inner, inner + c.convDim], axis: -1)
        let gate = parts[0]
        let convInput = parts[1]
        let dt = parts[2]

        let convState = cache.conv[index]
            ?? MLXArray.zeros([convInput.dim(0), c.convKernel - 1, c.convDim], dtype: convInput.dtype)
        let paddedInput = concatenated([convState, convInput], axis: 1)
        cache.conv[index] = paddedInput[0..., (paddedInput.dim(1) - (c.convKernel - 1))...]
        var convOutput = conv1d(paddedInput, m.convWeight, groups: c.convDim)
        if let convBias = m.convBias { convOutput = convOutput + convBias }
        convOutput = nemotronSilu(convOutput)

        let ssmParts = split(convOutput, indices: [inner, inner + c.groups * c.ssmStateSize], axis: -1)
        let (b, t) = (x.dim(0), x.dim(1))
        // NeMo keeps A_log, D, dt_bias and the recurrent state in float32 and
        // accumulates the scan and skip connection before rounding.
        let (y, state) = NemotronSSM.update(
            x: ssmParts[0].reshaped(b, t, c.mambaHeads, c.mambaHeadDim).asType(.float32),
            aLog: m.aLog,
            b: ssmParts[1].reshaped(b, t, c.groups, c.ssmStateSize).asType(.float32),
            c: ssmParts[2].reshaped(b, t, c.groups, c.ssmStateSize).asType(.float32),
            d: m.d,
            dt: dt,
            dtBias: m.dtBias,
            state: cache.ssm[index],
            timeStepLimit: c.timeStepLimit
        )
        cache.ssm[index] = state
        let scanned = y.reshaped(b, t, inner).asType(x.dtype)

        // Gate before the grouped RMSNorm, in float32 (NeMo's fused kernel).
        var gated = scanned.asType(.float32) * nemotronSilu(gate.asType(.float32))
        gated = gated.reshaped(b, t, c.groups, inner / c.groups)
        gated = MLXFast.rmsNorm(gated, weight: MLXArray.mlxNone, eps: c.normEps).reshaped(b, t, inner)
        return m.outProj((gated * m.norm).asType(x.dtype))
    }

    private func attention(_ a: Attention, _ x: MLXArray, index: Int, cache: NemotronHCache) -> MLXArray {
        let c = config
        let (b, l) = (x.dim(0), x.dim(1))
        let queries = a.q(x).reshaped(b, l, c.attentionHeads, -1).transposed(0, 2, 1, 3)
        var keys = a.k(x).reshaped(b, l, c.kvHeads, -1).transposed(0, 2, 1, 3)
        var values = a.v(x).reshaped(b, l, c.kvHeads, -1).transposed(0, 2, 1, 3)
        if let previousKeys = cache.keys[index], let previousValues = cache.values[index] {
            keys = concatenated([previousKeys, keys], axis: 2)
            values = concatenated([previousValues, values], axis: 2)
        }
        cache.keys[index] = keys
        cache.values[index] = values
        let output = MLXFast.scaledDotProductAttention(
            queries: queries, keys: keys, values: values,
            scale: Float(pow(Double(c.headDim), -0.5)), mask: l > 1 ? .causal : .none
        )
        return a.o(output.transposed(0, 2, 1, 3).reshaped(b, l, -1))
    }

    private func moe(_ m: MoE, _ x: MLXArray) -> MLXArray {
        let c = config
        let routed = route([matmul(x, m.gate.T), m.correctionBias])
        let (indices, scores) = (routed[0], routed[1])

        var expanded = x.expandedDimensions(axes: [-2, -3])
        let sort = indices.size >= 64
        var expertIndices = indices
        var inverseOrder: MLXArray?
        if sort {
            let flat = indices.flattened()
            let order = argSort(flat)
            inverseOrder = argSort(order)
            expanded = expanded.flattened(start: 0, end: -3)[order.floorDivide(indices.dim(-1))]
            expertIndices = flat[order]
        }
        var y = gatherQuantizedMM(
            expanded, m.up.weight, scales: m.up.scales, biases: m.up.biases, rhsIndices: expertIndices,
            transpose: true, groupSize: groupSize, bits: bits, sortedIndices: sort
        )
        y = nemotronRelu2(y)
        y = gatherQuantizedMM(
            y, m.down.weight, scales: m.down.scales, biases: m.down.biases, rhsIndices: expertIndices,
            transpose: true, groupSize: groupSize, bits: bits, sortedIndices: sort
        )
        if let inverseOrder {
            y = unflatten(y[inverseOrder], axis: 0, shape: indices.shape)
        }
        y = y.squeezed(axis: -2)
        let mixed = (y * scores[.ellipsis, .newAxis]).sum(axis: -2).asType(y.dtype)
        return mixed + m.sharedDown(nemotronRelu2(m.sharedUp(x)))
    }

    /// Sigmoid routing with score-correction bias (mlx-lm's compiled `group_expert_select`, n_group = 1).
    private static func makeRouting(topK: Int, normalize: Bool, scale: Float) -> @Sendable ([MLXArray]) -> [MLXArray] {
        compile { inputs in
            let original = sigmoid(inputs[0].asType(.float32))
            let biased = original + inputs[1]
            let indices = argPartition(-biased, kth: topK - 1, axis: -1)[.ellipsis, ..<topK]
            var scores = takeAlong(original, indices, axis: -1)
            if topK > 1, normalize {
                scores = scores / (scores.sum(axis: -1, keepDims: true) + Float(1e-20))
            }
            return [indices, scores * scale]
        }
    }
}
