// Cohere Transcribe 2 — weight access and the layer primitives the graph uses.
//
// The checkpoint is a NeMo-style state dict: `encoder.*` for the FastConformer
// encoder, `transf_decoder._decoder.*` for the decoder, `aux_ctc.*` for the
// word-timestamp heads (out of scope here). Two layouts are accepted:
//
//  * the official Hugging Face snapshot (`model.safetensors`, PyTorch layout:
//    1-D convs `(C_out, C_in, K)` and 2-D convs `(C_out, C_in, K_h, K_w)`), and
//  * a converted MLX directory whose marker `conversion.json` declares
//    `"format": "mlx-bf16"`, where the conv kernels are already channels-last
//    (`(C_out, K, C_in)` / `(C_out, K_h, K_w, C_in)`), MLX's own layout, and whose
//    `key_map` renames the NeMo tensors to the transformers module names.
//
// Linear weights are `(out, in)` in both. The marker file, never a guess, picks
// the layout.

import Foundation
import MLX

final class CohereWeights: @unchecked Sendable {
    enum ConvLayout {
        /// PyTorch: `(C_out, C_in, K...)`.
        case torch
        /// MLX: `(C_out, K..., C_in)`.
        case mlx
    }

    private let arrays: [String: MLXArray]
    let convLayout: ConvLayout
    /// The converted directory renames the NeMo tensor names to the transformers
    /// module names; its `conversion.json` declares that table as `key_map`
    /// (official name -> converted name), so nothing is guessed here.
    private let keyMap: [String: String]

    init(directory: URL) throws {
        let files = (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)) ?? []
        let all = files.filter { $0.pathExtension == "safetensors" }
        let weights = all.filter { $0.lastPathComponent.hasPrefix("model") }
        let selected = weights.isEmpty ? all : weights
        guard !selected.isEmpty else { throw CohereTranscribeError.missingWeights(directory) }
        var arrays: [String: MLXArray] = [:]
        for file in selected.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
            arrays.merge(try MLX.loadArrays(url: file)) { _, new in new }
        }
        // The word-timestamp / word-boundary heads are not used by this batch role.
        arrays = arrays.filter { !$0.key.hasPrefix("aux_ctc.") }
        self.arrays = arrays
        let conversion = CohereWeights.conversion(in: directory)
        convLayout = conversion.format == "mlx-bf16" ? .mlx : .torch
        keyMap = conversion.keyMap
    }

    init(arrays: [String: MLXArray], convLayout: ConvLayout = .mlx, keyMap: [String: String] = [:]) {
        self.arrays = arrays
        self.convLayout = convLayout
        self.keyMap = keyMap
    }

    /// What the converted directory's marker file declares: its weight layout and
    /// the rename table. An official snapshot has no marker, i.e. PyTorch layout
    /// under the NeMo names.
    struct Conversion {
        var format: String?
        var keyMap: [String: String] = [:]

        static let absent = Conversion()
    }

    static func conversion(in directory: URL) -> Conversion {
        guard let data = FileManager.default.contents(atPath: directory.appendingPathComponent("conversion.json").path),
              let object = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
        else { return .absent }
        var conversion = Conversion()
        conversion.format = object["format"] as? String
        if let map = object["key_map"] as? [String: String] {
            conversion.keyMap = map
        }
        return conversion
    }

    var all: [MLXArray] { Array(arrays.values) }

    func callAsFunction(_ key: String) throws -> MLXArray {
        guard let value = optional(key) else { throw CohereTranscribeError.missingWeight(key) }
        return value
    }

    func optional(_ key: String) -> MLXArray? {
        if let value = arrays[key] { return value }
        guard let renamed = keyMap[key] else { return nil }
        return arrays[renamed]
    }

    func linear(_ prefix: String) throws -> CohereLinear {
        CohereLinear(weight: try self(prefix + ".weight"), bias: optional(prefix + ".bias"))
    }

    func rmsNorm(_ prefix: String, eps: Float) throws -> CohereRMSNorm {
        CohereRMSNorm(weight: try self(prefix + ".weight"), eps: eps)
    }

    /// A 1-D convolution, in either layout (a bias is optional).
    func conv1d(_ prefix: String, stride: Int, padding: Int, groups: Int) throws -> CohereConv1d {
        var weight = try self(prefix + ".weight")
        if convLayout == .torch {
            // (C_out, C_in, K) -> (C_out, K, C_in)
            weight = weight.transposed(0, 2, 1).contiguous()
        }
        return CohereConv1d(
            weight: weight, bias: optional(prefix + ".bias"), stride: stride, padding: padding, groups: groups
        )
    }

    /// A 2-D convolution, in either layout (a bias is optional).
    func conv2d(_ prefix: String, stride: Int, padding: Int, groups: Int) throws -> CohereConv2d {
        var weight = try self(prefix + ".weight")
        if convLayout == .torch {
            // (C_out, C_in, K_h, K_w) -> (C_out, K_h, K_w, C_in)
            weight = weight.transposed(0, 2, 3, 1).contiguous()
        }
        return CohereConv2d(
            weight: weight, bias: optional(prefix + ".bias"), stride: stride, padding: padding, groups: groups
        )
    }
}

// MARK: - Primitives

struct CohereLinear {
    let weight: MLXArray
    let bias: MLXArray?

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let y = matmul(x, weight.T)
        if let bias { return y + bias }
        return y
    }
}

/// RMSNorm exactly as transformers' `CohereAsrV2RMSNorm`: variance and
/// reciprocal square root in float32, scale in the input dtype.
struct CohereRMSNorm {
    let weight: MLXArray
    let eps: Float

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let dtype = x.dtype
        let variance = mean(square(x.asType(.float32)), axis: -1, keepDims: true)
        let normalized = x.asType(.float32) * rsqrt(variance + eps)
        return weight * normalized.asType(dtype)
    }
}

struct CohereConv1d {
    let weight: MLXArray
    let bias: MLXArray?
    let stride: Int
    let padding: Int
    let groups: Int

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        let y = conv1d(x, weight, stride: stride, padding: padding, groups: groups)
        if let bias { return y + bias }
        return y
    }
}

struct CohereConv2d {
    let weight: MLXArray
    let bias: MLXArray?
    let stride: Int
    let padding: Int
    let groups: Int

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
