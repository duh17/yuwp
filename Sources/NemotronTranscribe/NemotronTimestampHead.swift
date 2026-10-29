// Nemotron 3.5 Transcribe — CTC word-timestamp head.
//
// NeMo's `TransformerCTCDecoder` (Apache-2.0) as bundled in NVIDIA's BF16
// checkpoint under `ctc_timestamp.*`: a learned 2x ConvTranspose1d upsampler
// (80 ms encoder states -> 40 ms frames), a 2-layer Transformer bridge whose
// output is added back with a fixed residual scale, and a 1x1 convolution to
// the alignment tokenizer's 23,862 SentencePiece pieces plus the blank. It
// reads the speech encoder's states before `asr_norm` and the speaker
// embeddings, in the encoder's own 40 s windows with 4 s of context.
//
// Quantized exports drop these tensors; scripts/fetch_nemotron_timestamp_head.py
// fetches them unchanged into `<checkpoint>/ctc_timestamp/`.

import Foundation
import MLX
import Tokenizers

struct NemotronTimestampHead {
    static let directoryName = "ctc_timestamp"
    static let weightsFile = "ctc_timestamp.safetensors"
    private static let prefix = "ctc_timestamp.decoder"

    /// The sidecar directory of a checkpoint, when it holds the head.
    static func directory(for checkpoint: URL) -> URL? {
        let directory = checkpoint.appendingPathComponent(directoryName)
        let required = [weightsFile, "tokenizer.json"]
        let present = required.allSatisfy {
            FileManager.default.fileExists(atPath: directory.appendingPathComponent($0).path)
        }
        return present ? directory : nil
    }

    let upsamplingFactor: Int
    /// CTC class of the blank: the last class, after the vocabulary's pieces.
    let blankID: Int
    let vocabulary: [String: Int]
    let tokenizer: any Tokenizer
    private let bridge: NemotronTransformerStack
    /// ConvTranspose1d taps as (in, out) matrices, one per output phase.
    private let upsampleTaps: [MLXArray]
    private let upsampleBias: MLXArray
    private let residualScale: Float
    private let classifier: NemotronLinear

    init(directory: URL, tokenizer: any Tokenizer) throws {
        let (arrays, metadata) = try MLX.loadArraysAndMetadata(url: directory.appendingPathComponent(Self.weightsFile))
        guard metadata["ctc_timestamp_format"] == "nemo_ctc_timestamp_artifact_v1",
              let configText = metadata["ctc_timestamp_decoder_config"],
              let config = (try? JSONSerialization.jsonObject(with: Data(configText.utf8))) as? [String: Any]
        else { throw NemotronTranscribeError.invalidConfig("\(Self.weightsFile) is not a NeMo CTC timestamp artifact") }
        for (key, expected) in [
            ("use_transformer", true), ("residual", true), ("qk_norm", true), ("pre_block_norm", true),
            ("xscaling", false), ("qkv_bias", false), ("learnable_residual_scale", false),
        ] where (config[key] as? Bool) != expected {
            throw NemotronTranscribeError.invalidConfig("unsupported CTC timestamp head \(key)")
        }
        guard config["self_attention_model"] as? String == "rope", config["attn_mode"] as? String == "full",
              config["upsampling_mode"] as? String ?? "conv_transpose" == "conv_transpose",
              let pieces = config["vocabulary"] as? [String],
              let width = (config["feat_in"] as? NSNumber)?.intValue
        else { throw NemotronTranscribeError.invalidConfig("unsupported CTC timestamp head architecture") }

        let weights = NemotronWeights(arrays: arrays)
        let encoderConfig = NemotronTranscribeConfig.Encoder(
            featIn: width,
            dModel: width,
            heads: (config["n_heads"] as? NSNumber)?.intValue ?? 8,
            layers: (config["n_layers"] as? NSNumber)?.intValue ?? 2,
            subsampling: 1,
            ffExpansion: (config["ff_expansion"] as? NSNumber)?.doubleValue ?? 4,
            qkvBias: false,
            qkNorm: true,
            preBlockNorm: true,
            xscaling: false,
            ropeBase: (config["rope_base"] as? NSNumber)?.floatValue ?? 10_000,
            rotaryFraction: (config["rotary_fraction"] as? NSNumber)?.doubleValue ?? 1
        )
        bridge = try NemotronTransformerStack(
            config: encoderConfig, prefix: Self.prefix + ".transformer", weights: weights,
            feedForward: ("ffn.net.0", "ffn.net.3")
        )
        let upsample = try weights(Self.prefix + ".upsample.weight")  // (in, out, factor)
        upsamplingFactor = upsample.dim(2)
        guard upsamplingFactor == (config["upsampling_factor"] as? NSNumber)?.intValue ?? 1 else {
            throw NemotronTranscribeError.invalidConfig("CTC timestamp head upsampling factor mismatch")
        }
        upsampleTaps = (0 ..< upsamplingFactor).map { upsample[0..., 0..., $0] }
        upsampleBias = try weights(Self.prefix + ".upsample.bias")
        residualScale = try weights(Self.prefix + ".residual_scale").item(Float.self)
        let classifierWeight = try weights(Self.prefix + ".decoder_layers.0.weight")  // (classes, width, 1)
        classifier = .dense(
            weight: classifierWeight.reshaped(classifierWeight.dim(0), classifierWeight.dim(1)),
            bias: try weights(Self.prefix + ".decoder_layers.0.bias")
        )
        blankID = pieces.count
        guard classifierWeight.dim(0) == blankID + 1 else {
            throw NemotronTranscribeError.invalidConfig("CTC timestamp head classes do not match its vocabulary")
        }
        var vocabulary: [String: Int] = [:]
        for (index, piece) in pieces.enumerated() where vocabulary[piece] == nil { vocabulary[piece] = index }
        self.vocabulary = vocabulary
        self.tokenizer = tokenizer
        eval(weights.all)
    }

    /// Log-probabilities of `columns` (CTC classes, blank first) on every head
    /// frame of `states` (1, frames, width): `frames * upsamplingFactor` rows
    /// of `columns.count` values, row-major. The head runs in the encoder's
    /// windows (`core` frames, `context` on each side) and keeps each core;
    /// the full-vocabulary output lives for one window at a time.
    func logProbabilities(states: MLXArray, columns: [Int], core: Int, context: (left: Int, right: Int)) -> [Float] {
        let total = states.dim(1)
        let factor = upsamplingFactor
        let selected = MLXArray(columns.map(Int32.init))
        let input = states.asType(upsampleBias.dtype)
        var rows: [Float] = []
        rows.reserveCapacity(total * factor * columns.count)
        for start in stride(from: 0, to: total, by: core) {
            let end = min(start + core, total)
            let contextStart = max(0, start - context.left)
            let contextEnd = min(total, end + context.right)
            let window = input[0..., contextStart ..< contextEnd]
            // ConvTranspose1d with kernel == stride: frame t emits `factor` frames t*factor + k.
            let phases = upsampleTaps.map { matmul(window, $0) }
            let upsampled = stacked(phases, axis: 2).reshaped(1, -1, window.dim(2)) + upsampleBias
            let bridged = upsampled + residualScale * bridge(upsampled, validLength: upsampled.dim(1))
            let first = (start - contextStart) * factor
            let coreStates = bridged[0, first ..< (first + (end - start) * factor)]
            let logits = classifier(coreStates)
            let logProbs = logits - logSumExp(logits, axis: -1, keepDims: true)
            let kept = take(logProbs, selected, axis: 1)
            eval(kept)
            rows += kept.asArray(Float.self)
        }
        return rows
    }

    // MARK: - Tokenization

    /// Alignment-tokenizer pieces of a whitespace word (SentencePiece adds the
    /// word-boundary prefix itself).
    func tokens(word: String) -> [Int] {
        tokenizer.encode(text: " " + word, addSpecialTokens: false)
    }

    /// `_character_token_ids`: the character's own piece, else its pieces
    /// without a bare word boundary; nil when the pieces cannot spell it.
    func tokens(character: String) -> [Int]? {
        if let id = vocabulary[character], id != 0 { return [id] }
        let boundary = vocabulary["▁"]
        let ids = tokenizer.encode(text: character, addSpecialTokens: false).filter { $0 != boundary }
        guard !ids.isEmpty, !ids.contains(0), ids.allSatisfy({ $0 < blankID }) else { return nil }
        let spelled = ids.compactMap { tokenizer.convertIdToToken($0) }.joined().replacingOccurrences(of: "▁", with: "")
        return NemotronTimestampAlignment.lexicalCharacters(spelled) == [character] ? ids : nil
    }
}
