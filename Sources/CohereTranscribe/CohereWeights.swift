// Cohere Transcribe 2 — weight access and the layer primitives the graph uses.
//
// The official Hugging Face snapshot's `model.safetensors` is a NeMo-style state
// dict in PyTorch layout: `encoder.*` for the FastConformer encoder,
// `transf_decoder._decoder.*` for the decoder and `aux_ctc.*` for the two word
// timing heads (kept only when the native timestamp path loads them). Linear weights are `(out, in)`; 1-D convs `(C_out, C_in, K)` and
// 2-D convs `(C_out, C_in, K_h, K_w)` are transposed here to MLX's channels-last
// layout. The model must read every tensor it is given
// (`preprocessor.featurizer.*` and `*.num_batches_tracked` aside), and every
// tensor it reads must have a float dtype MLX can run.

import Foundation
import MLX

final class CohereWeights {
    /// Whether a module has a bias tensor, from the module's definition in the
    /// reference or from a `config.json` flag.
    enum Bias {
        /// The reference creates no bias; a bias tensor is a leftover.
        case absent
        /// Load it when the checkpoint has it (a NeMo subsampling module).
        case optional
        /// The config declares it; its absence is an error.
        case required
    }

    private let arrays: [String: MLXArray]
    /// The tensors the graph read, by their key in `arrays`.
    private var used: Set<String> = []

    /// `alignmentHeads`: keep the `aux_ctc.*` word timing heads, which only the
    /// native timestamp path reads; without it they are dropped on load.
    init(directory: URL, alignmentHeads: Bool) throws {
        let files = (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? []
        let all = files.filter { $0.pathExtension == "safetensors" }
        let weights = all.filter { $0.lastPathComponent.hasPrefix("model") }
        let selected = weights.isEmpty ? all : weights
        guard !selected.isEmpty else { throw CohereTranscribeError.missingWeights(directory) }
        var arrays: [String: MLXArray] = [:]
        for file in selected.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
            arrays.merge(try MLX.loadArrays(url: file)) { _, new in new }
        }
        if !alignmentHeads { arrays = arrays.filter { !$0.key.hasPrefix("aux_ctc.") } }
        self.arrays = arrays
    }

    func callAsFunction(_ key: String) throws -> MLXArray {
        guard let value = optional(key) else { throw CohereTranscribeError.missingWeight(key) }
        return value
    }

    func optional(_ key: String) -> MLXArray? {
        guard let value = arrays[key] else { return nil }
        used.insert(key)
        return value
    }

    /// The tensors the graph read and the dtypes it can run. A packed re-upload
    /// (`uint32`) fails here, with a message, instead of inside the first pass.
    func validate() throws {
        for key in used.sorted() {
            guard let array = arrays[key] else { continue }
            guard array.dtype == .bfloat16 || array.dtype == .float16 || array.dtype == .float32 else {
                throw CohereTranscribeError.unsupportedWeightType(
                    key: key, type: String(describing: array.dtype)
                )
            }
        }
        let leftovers = arrays.keys.filter { key in
            guard !used.contains(key), !key.hasSuffix(".num_batches_tracked") else { return false }
            return !key.hasPrefix("preprocessor.featurizer.")
        }
        guard leftovers.isEmpty else { throw CohereTranscribeError.unusedWeights(leftovers) }
    }

    private func biasArray(_ prefix: String, _ use: Bias) throws -> MLXArray? {
        switch use {
        case .absent: return nil
        case .optional: return optional(prefix + ".bias")
        case .required: return try self(prefix + ".bias")
        }
    }

    func linear(_ prefix: String, bias use: Bias = .optional) throws -> CohereLinear {
        CohereLinear(weight: try self(prefix + ".weight"), bias: try biasArray(prefix, use))
    }

    func rmsNorm(_ prefix: String, eps: Float) throws -> CohereRMSNorm {
        CohereRMSNorm(weight: try self(prefix + ".weight"), eps: eps)
    }

    /// A 1-D convolution with the bias its module declares:
    /// `(C_out, C_in, K)` -> `(C_out, K, C_in)`.
    func conv1d(
        _ prefix: String, bias use: Bias = .optional, stride: Int, padding: Int, groups: Int, dilation: Int = 1
    ) throws -> CohereConv1d {
        let weight = try self(prefix + ".weight").transposed(0, 2, 1).contiguous()
        return CohereConv1d(
            weight: weight, bias: try biasArray(prefix, use), stride: stride, padding: padding, groups: groups,
            dilation: dilation
        )
    }

    /// A 2-D convolution with the bias its module declares:
    /// `(C_out, C_in, K_h, K_w)` -> `(C_out, K_h, K_w, C_in)`.
    func conv2d(_ prefix: String, bias use: Bias = .optional, stride: Int, padding: Int, groups: Int) throws -> CohereConv2d {
        let weight = try self(prefix + ".weight").transposed(0, 2, 3, 1).contiguous()
        return CohereConv2d(
            weight: weight, bias: try biasArray(prefix, use), stride: stride, padding: padding, groups: groups
        )
    }
}

// MARK: - Primitives

struct CohereLinear {
    let weight: MLXArray
    let bias: MLXArray?

    var tensors: [MLXArray] { bias.map { [weight, $0] } ?? [weight] }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let y = matmul(x, weight.T)
        if let bias { return y + bias }
        return y
    }

    /// `residual + self(x)`, the product and the residual sum in one kernel.
    func callAsFunction(_ x: MLXArray, residual: MLXArray) -> MLXArray {
        let y = addMM(residual, x, weight.T)
        if let bias { return y + bias }
        return y
    }
}

/// RMSNorm as transformers' `CohereAsrV2RMSNorm`, in MLX's fused kernel: variance
/// and reciprocal square root in float32, the normalized value cast to the input
/// dtype before the weight scales it, as the reference does.
struct CohereRMSNorm {
    let weight: MLXArray
    let eps: Float

    var tensors: [MLXArray] { [weight] }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        MLXFast.rmsNorm(x, weight: weight, eps: eps)
    }
}

struct CohereConv1d {
    let weight: MLXArray
    let bias: MLXArray?
    let stride: Int
    let padding: Int
    let groups: Int
    var dilation = 1

    var tensors: [MLXArray] { bias.map { [weight, $0] } ?? [weight] }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let y = conv1d(x, weight, stride: stride, padding: padding, dilation: dilation, groups: groups)
        if let bias { return y + bias }
        return y
    }

    /// The same convolution with float32 parameters.
    func float32() -> CohereConv1d {
        CohereConv1d(
            weight: weight.asType(.float32), bias: bias?.asType(.float32), stride: stride, padding: padding,
            groups: groups, dilation: dilation
        )
    }
}

struct CohereConv2d {
    let weight: MLXArray
    let bias: MLXArray?
    let stride: Int
    let padding: Int
    let groups: Int

    var tensors: [MLXArray] { bias.map { [weight, $0] } ?? [weight] }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let y = conv2d(x, weight, stride: .init(stride), padding: .init(padding), groups: groups)
        if let bias { return y + bias }
        return y
    }
}

/// Inference-mode BatchNorm1d, folded into one scale and shift at load time.
struct CohereBatchNorm {
    let scale: MLXArray
    let shift: MLXArray

    var tensors: [MLXArray] { [scale, shift] }

    init(weight: MLXArray, bias: MLXArray, runningMean: MLXArray, runningVariance: MLXArray, eps: Float = 1e-5) {
        let scale = weight.asType(.float32) / sqrt(runningVariance.asType(.float32) + eps)
        self.scale = scale
        shift = bias.asType(.float32) - runningMean.asType(.float32) * scale
    }

    /// Applied in float32, as torch's fused inference batchnorm does for bf16 input.
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        (x.asType(.float32) * scale + shift).asType(x.dtype)
    }
}

func cohereSilu(_ x: MLXArray) -> MLXArray {
    x * sigmoid(x)
}
