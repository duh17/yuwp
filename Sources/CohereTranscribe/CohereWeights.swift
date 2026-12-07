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
// the layout; any other format is refused rather than decoded as PyTorch. The
// model must read every tensor it is given (`preprocessor.featurizer.*`,
// `*.num_batches_tracked` and the unused `aux_ctc.*` heads aside), and every
// tensor it reads must have a float dtype MLX can run.

import Foundation
import MLX

final class CohereWeights {
    enum ConvLayout {
        /// PyTorch: `(C_out, C_in, K...)`.
        case torch
        /// MLX: `(C_out, K..., C_in)`.
        case mlx
    }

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
    let convLayout: ConvLayout
    /// The converted directory renames the NeMo tensor names to the transformers
    /// module names; its `conversion.json` declares that table as `key_map`
    /// (official name -> converted name), so nothing is guessed here.
    private let keyMap: [String: String]
    /// The tensors the graph read, by their key in `arrays`.
    private var used: Set<String> = []

    init(directory: URL) throws {
        // The marker is small and says how the weights are laid out; validate it
        // before touching the multi-GB safetensors files.
        let conversion = try CohereWeights.conversion(in: directory)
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
        convLayout = conversion.isMLX ? .mlx : .torch
        keyMap = conversion.keyMap
    }

    /// What the converted directory's marker file declares: its weight layout and
    /// the rename table. An official snapshot has no marker, i.e. PyTorch layout
    /// under the NeMo names.
    struct Conversion {
        var isMLX = false
        var keyMap: [String: String] = [:]

        static let mlxFormat = "mlx-bf16"
        static let absent = Conversion()
    }

    static func conversion(in directory: URL) throws -> Conversion {
        let url = directory.appendingPathComponent("conversion.json")
        guard FileManager.default.fileExists(atPath: url.path) else { return .absent }
        guard let data = FileManager.default.contents(atPath: url.path),
              let object = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let format = object["format"] as? String
        else { throw CohereTranscribeError.unreadableConversion(url) }
        guard format == Conversion.mlxFormat else {
            throw CohereTranscribeError.unsupportedConversionFormat(format, url)
        }
        var conversion = Conversion()
        conversion.isMLX = true
        if let raw = object["key_map"] {
            guard let map = raw as? [String: String] else {
                throw CohereTranscribeError.unreadableConversion(url)
            }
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
        if let value = arrays[key] {
            used.insert(key)
            return value
        }
        guard let renamed = keyMap[key], let value = arrays[renamed] else { return nil }
        used.insert(renamed)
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
            return !key.hasPrefix("aux_ctc.") && !key.hasPrefix("preprocessor.featurizer.")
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

    /// A 1-D convolution, in either layout, with the bias its module declares.
    func conv1d(_ prefix: String, bias use: Bias = .optional, stride: Int, padding: Int, groups: Int) throws -> CohereConv1d {
        var weight = try self(prefix + ".weight")
        if convLayout == .torch {
            // (C_out, C_in, K) -> (C_out, K, C_in)
            weight = weight.transposed(0, 2, 1).contiguous()
        }
        return CohereConv1d(
            weight: weight, bias: try biasArray(prefix, use), stride: stride, padding: padding, groups: groups
        )
    }

    /// A 2-D convolution, in either layout, with the bias its module declares.
    func conv2d(_ prefix: String, bias use: Bias = .optional, stride: Int, padding: Int, groups: Int) throws -> CohereConv2d {
        var weight = try self(prefix + ".weight")
        if convLayout == .torch {
            // (C_out, C_in, K_h, K_w) -> (C_out, K_h, K_w, C_in)
            weight = weight.transposed(0, 2, 3, 1).contiguous()
        }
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
}

/// RMSNorm exactly as transformers' `CohereAsrV2RMSNorm`: variance and
/// reciprocal square root in float32, scale in the input dtype.
struct CohereRMSNorm {
    let weight: MLXArray
    let eps: Float

    var tensors: [MLXArray] { [weight] }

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

    var tensors: [MLXArray] { bias.map { [weight, $0] } ?? [weight] }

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
