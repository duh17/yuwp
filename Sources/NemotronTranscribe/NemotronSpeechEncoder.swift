// Nemotron 3.5 Transcribe — NeMo feature-stacking Transformer encoder.
//
// One Transformer stack serves the 32-layer, 1280-wide ASR expert (half-head
// RoPE, Q/K LayerNorm), the 31-layer, 512-wide Sortformer backbone and the
// 2-layer bridge of the CTC timestamp head. Ported from mlx-audio's
// nemotron_diarization Encoder (MIT), itself following NVIDIA NeMo Speech's
// transformer_encoder.py (Apache-2.0).

import Foundation
import MLX
import MLXFast

/// NeMo `TransformerEncoder` after its pre-encoder: optional embedding norm,
/// pre-norm attention/feed-forward blocks, final norm.
struct NemotronTransformerStack {
    private struct Block {
        let norm1: NemotronLayerNorm
        let qkv: NemotronLinear
        let qNorm: NemotronLayerNorm?
        let kNorm: NemotronLayerNorm?
        let out: NemotronLinear
        let norm2: NemotronLayerNorm
        let ff1: NemotronLinear
        let ff2: NemotronLinear
    }

    let config: NemotronTranscribeConfig.Encoder
    private let embedNorm: NemotronLayerNorm?
    private let blocks: [Block]
    private let finalNorm: NemotronLayerNorm

    /// `feedForward` names the two feed-forward linears: the speech encoders use
    /// `ffn.linear1`/`ffn.linear2`, the CTC head's bridge `ffn.net.0`/`ffn.net.3`.
    init(
        config: NemotronTranscribeConfig.Encoder,
        prefix: String,
        weights: NemotronWeights,
        feedForward: (String, String) = ("ffn.linear1", "ffn.linear2")
    ) throws {
        self.config = config
        embedNorm = config.preBlockNorm ? try weights.layerNorm(prefix + ".embed_norm") : nil
        blocks = try (0 ..< config.layers).map { index in
            let p = "\(prefix).layers.\(index)"
            return Block(
                norm1: try weights.layerNorm(p + ".norm1"),
                qkv: try weights.linear(p + ".attn.w_qkv"),
                qNorm: config.qkNorm ? try weights.layerNorm(p + ".attn.q_norm") : nil,
                kNorm: config.qkNorm ? try weights.layerNorm(p + ".attn.k_norm") : nil,
                out: try weights.linear(p + ".attn.out_proj"),
                norm2: try weights.layerNorm(p + ".norm2"),
                ff1: try weights.linear("\(p).\(feedForward.0)"),
                ff2: try weights.linear("\(p).\(feedForward.1)")
            )
        }
        finalNorm = try weights.layerNorm(prefix + ".final_norm")
    }

    /// Full (bidirectional) attention over `x`; `validLength` frames are unmasked.
    func callAsFunction(_ x: MLXArray, validLength: Int) -> MLXArray {
        let valid = MLXArray(Int32(0) ..< Int32(x.dim(1)))[.newAxis, 0...] .< Int32(validLength)
        let mask = valid[0..., .newAxis, .newAxis, 0...]
        var h = x
        if config.xscaling {
            h = h * Float(Double(config.dModel).squareRoot())
        }
        if let embedNorm { h = embedNorm(h) }
        for block in blocks {
            h = h + attention(block, block.norm1(h), mask: mask)
            h = h + block.ff2(nemotronGelu(block.ff1(block.norm2(h))))
        }
        return finalNorm(h)
    }

    private func attention(_ block: Block, _ x: MLXArray, mask: MLXArray) -> MLXArray {
        let (b, t, d) = (x.dim(0), x.dim(1), x.dim(2))
        let heads = config.heads
        let headDim = config.headDim
        let qkv = block.qkv(x).reshaped(b, t, 3, heads, headDim)
        var q = qkv[0..., 0..., 0].transposed(0, 2, 1, 3)
        var k = qkv[0..., 0..., 1].transposed(0, 2, 1, 3)
        let v = qkv[0..., 0..., 2].transposed(0, 2, 1, 3)
        if let qNorm = block.qNorm, let kNorm = block.kNorm {
            q = qNorm(q)
            k = kNorm(k)
        }
        q = MLXFast.RoPE(q, dimensions: config.rotaryDims, traditional: false, base: config.ropeBase, scale: 1, offset: 0)
        k = MLXFast.RoPE(k, dimensions: config.rotaryDims, traditional: false, base: config.ropeBase, scale: 1, offset: 0)
        let attended = MLXFast.scaledDotProductAttention(
            queries: q, keys: k, values: v, scale: Float(pow(Double(headDim), -0.5)), mask: .array(mask)
        )
        return block.out(attended.transposed(0, 2, 1, 3).reshaped(b, t, d))
    }
}

/// Feature stacking (8 log-mel frames per step) followed by the Transformer stack.
struct NemotronSpeechEncoder {
    private let stackProjection: NemotronLinear
    private let stack: NemotronTransformerStack

    var config: NemotronTranscribeConfig.Encoder { stack.config }

    init(config: NemotronTranscribeConfig.Encoder, prefix: String, weights: NemotronWeights) throws {
        stackProjection = try weights.linear(prefix + ".pre_encode.proj")
        stack = try NemotronTransformerStack(config: config, prefix: prefix, weights: weights)
    }

    /// Stack `subsampling` consecutive frames: (1, mel, frames) -> (1, ceil(frames / 8), d_model).
    func preEncode(_ features: MLXArray) -> MLXArray {
        let factor = config.subsampling
        var x = features.transposed(0, 2, 1)
        let (b, t, c) = (x.dim(0), x.dim(1), x.dim(2))
        let pad = (factor - t % factor) % factor
        if pad > 0 {
            x = padded(x, widths: [.init((0, 0)), .init((0, pad)), .init((0, 0))])
        }
        return stackProjection(x.reshaped(b, -1, c * factor))
    }

    /// Full (bidirectional) attention over `x`; `validLength` frames are unmasked.
    func callAsFunction(_ x: MLXArray, validLength: Int) -> MLXArray {
        stack(x, validLength: validLength)
    }
}
