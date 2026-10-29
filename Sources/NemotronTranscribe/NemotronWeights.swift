// Nemotron 3.5 Transcribe — weight access and the layer primitives the graph uses.
//
// Each helper reproduces the op sequence of the matching MLX Python module
// (nn.Linear, nn.QuantizedLinear, nn.LayerNorm, ...) so the Swift graph stays
// numerically identical to mlx-audio's reference.

import Foundation
import MLX
import MLXFast

final class NemotronWeights: @unchecked Sendable {
    private var arrays: [String: MLXArray]
    let groupSize: Int
    let bits: Int

    init(directory: URL, groupSize: Int, bits: Int) throws {
        let files = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "safetensors" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        guard !files.isEmpty else { throw NemotronTranscribeError.missingWeight("*.safetensors") }
        var arrays: [String: MLXArray] = [:]
        for file in files {
            arrays.merge(try MLX.loadArrays(url: file)) { _, new in new }
        }
        self.arrays = arrays
        self.groupSize = groupSize
        self.bits = bits
    }

    init(arrays: [String: MLXArray], groupSize: Int = 64, bits: Int = 4) {
        self.arrays = arrays
        self.groupSize = groupSize
        self.bits = bits
    }

    var all: [MLXArray] { Array(arrays.values) }

    func callAsFunction(_ key: String) throws -> MLXArray {
        guard let value = arrays[key] else { throw NemotronTranscribeError.missingWeight(key) }
        return value
    }

    func optional(_ key: String) -> MLXArray? { arrays[key] }

    func linear(_ prefix: String) throws -> NemotronLinear {
        let weight = try self(prefix + ".weight")
        let bias = optional(prefix + ".bias")
        if let scales = optional(prefix + ".scales") {
            return .quantized(
                weight: weight, scales: scales, biases: optional(prefix + ".biases"), bias: bias,
                groupSize: groupSize, bits: bits
            )
        }
        return .dense(weight: weight, bias: bias)
    }

    func layerNorm(_ prefix: String, eps: Float = 1e-5) throws -> NemotronLayerNorm {
        NemotronLayerNorm(weight: try self(prefix + ".weight"), bias: try self(prefix + ".bias"), eps: eps)
    }
}

enum NemotronLinear {
    case dense(weight: MLXArray, bias: MLXArray?)
    case quantized(weight: MLXArray, scales: MLXArray, biases: MLXArray?, bias: MLXArray?, groupSize: Int, bits: Int)

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        switch self {
        case .dense(let weight, let bias):
            if let bias { return addMM(bias, x, weight.T) }
            return matmul(x, weight.T)
        case .quantized(let weight, let scales, let biases, let bias, let groupSize, let bits):
            let y = quantizedMatmul(
                x, weight, scales: scales, biases: biases, transpose: true, groupSize: groupSize, bits: bits
            )
            if let bias { return y + bias }
            return y
        }
    }
}

struct NemotronLayerNorm {
    let weight: MLXArray
    let bias: MLXArray
    let eps: Float

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        MLXFast.layerNorm(x, weight: weight, bias: bias, eps: eps)
    }
}

/// mlx.nn's activations are `mx.compile(shapeless=True)` functions; compile the
/// same expressions so fused kernels match.
let nemotronRelu2: @Sendable (MLXArray) -> MLXArray = compile(shapeless: true) { x in
    square(maximum(x, 0))
}

let nemotronRelu: @Sendable (MLXArray) -> MLXArray = compile(shapeless: true) { x in
    maximum(x, 0)
}

let nemotronGelu: @Sendable (MLXArray) -> MLXArray = compile(shapeless: true) { x in
    x * (1 + erf(x / Float(2.0.squareRoot()))) / 2
}

let nemotronSilu: @Sendable (MLXArray) -> MLXArray = compile(shapeless: true) { x in
    x * sigmoid(x)
}
