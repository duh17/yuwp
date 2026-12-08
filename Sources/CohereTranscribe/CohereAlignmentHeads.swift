// Cohere Transcribe 2 — the two word timing heads.
//
// Port of `CohereAsrV2AlignmentHead` (transformers, Apache-2.0). The word
// timestamp head is a 1x1 convolution from the output of encoder block
// `word_timestamp_layer` (before the final norm) to the CTC classes, one frame
// per 80 ms. The word boundary head reads block `word_boundary_layer`, projects
// it to its own width, repeats each encoder frame over its 8 spectrogram frames
// with a learned embedding per sub-frame, adds a width-5 convolution over the
// log-mel features, and runs four residual blocks (single-group GroupNorm over
// the valid frames, a dilated width-5 convolution, exact GELU, a pointwise
// convolution) into word-start and word-end logits per 10 ms frame. Both run
// in float32, as the reference keeps them (`_keep_in_fp32_modules_strict`).

import MLX

struct CohereAlignmentHeads {
    let config: CohereTranscribeConfig.AlignmentHead
    private let timestamp: CohereLinear
    private let encoderProjection: CohereLinear
    private let subframeEmbeddings: MLXArray
    private let melProjection: CohereConv1d
    private let blocks: [Block]
    private let classifier: CohereConv1d

    private struct Block {
        let normWeight: MLXArray
        let normBias: MLXArray
        let conv: CohereConv1d
        let pointwise: CohereConv1d

        var tensors: [MLXArray] { [normWeight, normBias] + conv.tensors + pointwise.tensors }
    }

    init(config: CohereTranscribeConfig.AlignmentHead, weights: CohereWeights) throws {
        self.config = config
        func float32(_ key: String) throws -> MLXArray { try weights(key).asType(.float32) }
        let head = "aux_ctc.heads.\(config.wordTimestampLayer).net.1"
        // (classes, hidden, 1): a 1x1 convolution is a linear map per frame.
        let timestampWeight = try float32(head + ".weight")
        timestamp = CohereLinear(
            weight: timestampWeight.reshaped(timestampWeight.dim(0), timestampWeight.dim(1)),
            bias: try float32(head + ".bias")
        )
        let prefix = "aux_ctc.boundary_head"
        encoderProjection = CohereLinear(
            weight: try float32(prefix + ".enc_proj.weight"), bias: try float32(prefix + ".enc_proj.bias")
        )
        subframeEmbeddings = try float32(prefix + ".sub")
        melProjection = try weights.conv1d(prefix + ".mel_proj", bias: .required, stride: 1, padding: 2, groups: 1)
            .float32()
        let kernel = config.kernelSize
        blocks = try config.wordBoundaryDilations.enumerated().map { index, dilation in
            let block = "\(prefix).blocks.\(index)"
            return Block(
                normWeight: try float32(block + ".norm.weight"),
                normBias: try float32(block + ".norm.bias"),
                conv: try weights.conv1d(
                    block + ".conv", bias: .required, stride: 1, padding: dilation * (kernel / 2), groups: 1,
                    dilation: dilation
                ).float32(),
                pointwise: try weights.conv1d(block + ".pw", bias: .required, stride: 1, padding: 0, groups: 1)
                    .float32()
            )
        }
        classifier = try weights.conv1d(prefix + ".out", bias: .required, stride: 1, padding: 0, groups: 1)
            .float32()
    }

    var tensors: [MLXArray] {
        timestamp.tensors + encoderProjection.tensors + [subframeEmbeddings] + melProjection.tensors
            + blocks.flatMap(\.tensors) + classifier.tensors
    }

    /// Word timestamp logits for the first `frames` encoder frames of the timing
    /// block's output `(1, encoder frames, hidden)`: `(frames, classes)`, float32.
    func timestampLogits(_ hidden: MLXArray, frames: Int) -> MLXArray {
        timestamp(hidden[0, ..<frames].asType(.float32))
    }

    /// Word-start and word-end logits per spectrogram frame, `(frames, 2)`, from
    /// the boundary block's output `(1, encoder frames, hidden)` and the model's
    /// input `features` `(frames, mel)`; zero past `validFrames`.
    func boundaryLogits(_ hidden: MLXArray, features: MLXArray, validFrames: Int) -> MLXArray {
        let frames = features.dim(0)
        let encoderFrames = hidden.dim(1)
        let subframes = subframeEmbeddings.dim(0)
        // Each encoder frame over its sub-frames, padded or cut to the spectrogram's length.
        var projected = (encoderProjection(hidden.asType(.float32))[0..., 0..., .newAxis, 0...] + subframeEmbeddings)
            .reshaped(1, encoderFrames * subframes, -1)
        if projected.dim(1) < frames {
            projected = padded(projected, widths: [[0, 0], [0, frames - projected.dim(1)], [0, 0]])
        }
        var x = projected[0..., ..<frames] + melProjection(features.asType(.float32)[.newAxis])
        let mask = (MLXArray(Int32(0) ..< Int32(frames)) .< Int32(validFrames))[.newAxis, 0..., .newAxis]
            .asType(.float32)
        let count = Float(validFrames * x.dim(2))
        for block in blocks {
            // GroupNorm with one group, its statistics over the valid frames only.
            let mean = (x * mask).sum() / count
            let variance = ((x - mean) * mask).square().sum() / count
            var normalized = (x - mean) * rsqrt(variance + 1e-5) * block.normWeight + block.normBias
            normalized = normalized * mask
            x = x + block.pointwise(cohereGELU(block.conv(normalized)))
        }
        return (classifier(x) * mask)[0]
    }
}

/// GELU with the exact error function, as `ACT2FN["gelu"]`.
func cohereGELU(_ x: MLXArray) -> MLXArray {
    x * 0.5 * (1 + erf(x / Float(2).squareRoot()))
}
