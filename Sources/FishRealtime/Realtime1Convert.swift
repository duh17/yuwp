import Foundation
@preconcurrency import MLX
import NativeTTS

public struct Realtime1ConvertResult: Sendable {
    public var tensorCount: Int
    public var outputDirectory: URL
}

/// Converts the official bf16 `fishaudio/realtime1-mini-thinker` checkpoint to the MLX layout the
/// Swift runtime loads, with the Drama 3 conventions for the shared backbone:
///
/// - `model.language_model.*` becomes `backbone.*` with +1-shifted zero-centered norm gammas; the fused
///   `experts.gate_up_proj` / `experts.down_proj` become `switch_mlp.{gate,up,down}_proj.weight`.
/// - `audio_encoder.*` keeps its names (the Qwen3-ASR encoder's) with conv2d weights in MLX OHWI
///   layout, and stays bf16.
/// - The MTP head (`mtp.*`) is dropped: the runtime does not draft speculatively.
/// - Optional affine quantization (`bits` 4 or 8, group 64) of backbone and `lm_head` weights; MoE
///   routers stay 8-bit.
public enum Realtime1Convert {
    public static let weightIndexFileName = "realtime1-mlx.safetensors.index.json"

    public static func convertDirectory(source: URL, output: URL, bits: Int?) throws -> Realtime1ConvertResult {
        if let bits, bits != 4 && bits != 8 {
            throw Realtime1Error.invalidInput("--bits must be 4 or 8")
        }
        guard inspectRealtime1ModelDirectory(source) == .officialSource else {
            throw Realtime1Error.missingWeights("\(source.path) is not an official Realtime1 Thinker checkpoint")
        }
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        var writer = Drama3Convert.ShardWriter(directory: output, prefix: "realtime1")
        let shards = try Drama3Convert.sourceShardFiles(source)
        for (index, shard) in shards.enumerated() {
            let tensors = try MLX.loadArrays(url: shard)
            for key in tensors.keys.sorted() {
                guard let value = tensors[key] else { continue }
                for (name, mapped) in try mapTensor(key, value) {
                    let quantizeBits = name.hasPrefix("audio_encoder.") ? nil : bits
                    try writer.add(Drama3Convert.quantizedTensors(name: name, value: mapped, bits: quantizeBits))
                }
            }
            fputs("Realtime1: converted shard \(index + 1)/\(shards.count)\n", stderr)
        }
        let tensorCount = try writer.finish(indexName: weightIndexFileName)
        try Drama3Convert.copyTokenizerFiles(source: source, output: output)
        try Drama3Convert.writeConfig(source: source, output: output, bits: bits)
        return Realtime1ConvertResult(tensorCount: tensorCount, outputDirectory: output)
    }

    /// The whole unquantized checkpoint in runtime names, mapped in memory (nothing is written).
    static func sourceWeights(_ source: URL) throws -> [String: MLXArray] {
        var weights: [String: MLXArray] = [:]
        for shard in try Drama3Convert.sourceShardFiles(source) {
            for (key, value) in try MLX.loadArrays(url: shard) {
                for (name, mapped) in try mapTensor(key, value) {
                    weights[name] = mapped
                }
            }
        }
        return weights
    }

    /// Runtime tensors for one checkpoint tensor; empty for tensors the runtime does not use.
    static func mapTensor(_ key: String, _ value: MLXArray) throws -> [(String, MLXArray)] {
        if key.hasPrefix("mtp.") { return [] }
        if key == "lm_head.weight" { return [(key, value)] }
        if key.hasPrefix("audio_encoder.") {
            // PyTorch Conv2d OIHW -> MLX OHWI.
            return [(key, key.hasSuffix(".weight") && value.ndim == 4 ? value.transposed(0, 2, 3, 1) : value)]
        }
        let prefix = "model.language_model."
        guard key.hasPrefix(prefix) else {
            throw Realtime1Error.conversionFailed("unexpected checkpoint key \(key)")
        }
        let name = "backbone." + key.dropFirst(prefix.count)
        if name.hasSuffix(".mlp.experts.gate_up_proj") {
            // [experts, 2 * intermediate, hidden]: gate rows first, then up.
            let base = name.dropLast(".experts.gate_up_proj".count)
            let halves = split(value, parts: 2, axis: 1)
            return [("\(base).switch_mlp.gate_proj.weight", halves[0]), ("\(base).switch_mlp.up_proj.weight", halves[1])]
        }
        if name.hasSuffix(".mlp.experts.down_proj") {
            let base = name.dropLast(".experts.down_proj".count)
            return [("\(base).switch_mlp.down_proj.weight", value)]
        }
        return [(name, try Drama3Convert.transform(mapped: name, value: value))]
    }
}
