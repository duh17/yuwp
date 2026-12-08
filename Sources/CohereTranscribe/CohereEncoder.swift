// Cohere Transcribe 2 — FastConformer encoder.
//
// Port of `CohereAsrV2Encoder` (transformers, Apache-2.0): NeMo Conv2d
// subsampling, then `num_hidden_layers` Macaron Conformer blocks (48 in the 2B,
// 24 in Nano) with rotary position embeddings,
// per-head QK RMSNorm, a depthwise-convolution module with an inference
// BatchNorm, SwiGLU feed-forwards whose residuals are scaled by 0.5, and a final
// RMSNorm. The encoder attention is bidirectional; the audio's real length masks
// the padded frames, both in the attention and in the convolution module.

import MLX

struct CohereEncoder {
    let config: CohereTranscribeConfig.Encoder
    /// The dtype the encoder's weights use; the front end's float32 features are
    /// cast to it, so an f16 or f32 checkpoint runs in its own precision.
    let weightDType: DType
    private let subsampler: CohereSubsampler
    private let blocks: [CohereEncoderBlock]
    private let outNorm: CohereRMSNorm

    init(config: CohereTranscribeConfig.Encoder, weights: CohereWeights) throws {
        self.config = config
        subsampler = try CohereSubsampler(config: config, weights: weights)
        blocks = try (0 ..< config.layers).map {
            try CohereEncoderBlock(config: config, prefix: "encoder.layers.\($0)", weights: weights)
        }
        outNorm = try weights.rmsNorm("encoder.final_norm", eps: config.rmsNormEps)
        weightDType = outNorm.weight.dtype
    }

    /// Every tensor the encoder holds after loading, transposed convolutions and
    /// folded BatchNorm parameters included; `load` evaluates all of them.
    var tensors: [MLXArray] {
        subsampler.tensors + blocks.flatMap(\.tensors) + outNorm.tensors
    }

    /// Frames the subsampler yields for `frames` input log-mel frames.
    func subsampledLength(_ frames: Int) -> Int {
        var length = frames
        let addPadding = ((config.subsamplingConvKernelSize - 1) / 2) * 2 - config.subsamplingConvKernelSize
        for _ in 0 ..< config.subsamplingStages {
            length = (length + addPadding) / config.subsamplingConvStride + 1
        }
        return length
    }

    /// `features`: (frames, mel); `validFrames` is the audio's real log-mel length.
    func callAsFunction(_ features: MLXArray, validFrames: Int) -> (hidden: MLXArray, validFrames: Int) {
        let output = encode(features, validFrames: validFrames, capturing: [])
        return (output.hidden, output.validFrames)
    }

    /// The encoder pass that also returns the outputs of the `capturing` blocks
    /// (0-based, before the final norm), which the word timing heads read.
    func encode(
        _ features: MLXArray, validFrames: Int, capturing: Set<Int>
    ) -> (hidden: MLXArray, validFrames: Int, blocks: [Int: MLXArray]) {
        var hidden = subsampler(features, validFrames: validFrames)
        let total = hidden.dim(1)
        let valid = subsampledLength(validFrames)
        // (1, 1, 1, frames) additive mask: 0 keeps a frame, a large negative drops it.
        let keyMask = MLXArray(Int32(0) ..< Int32(total))[.newAxis, .newAxis, .newAxis, 0...]
            .< Int32(valid)
        let attentionMask = which(keyMask, MLXArray.zeros([1]), MLXArray(Float(-1e30)))
        var captured: [Int: MLXArray] = [:]
        for (index, block) in blocks.enumerated() {
            hidden = block(hidden, attentionMask: attentionMask, validFrames: valid)
            if capturing.contains(index) { captured[index] = hidden }
        }
        return (outNorm(hidden), valid, captured)
    }
}

// MARK: - Subsampling

/// NeMo's depthwise-separable Conv2d subsampling: three stride-2 stages over
/// (log-mel frame, mel bin), then a linear into the encoder width.
struct CohereSubsampler {
    private enum Step {
        case convolution(CohereConv2d)
        case activation
    }

    private let steps: [Step]
    private let out: CohereLinear

    init(config: CohereTranscribeConfig.Encoder, weights: CohereWeights) throws {
        let kernel = config.subsamplingConvKernelSize
        let stride = config.subsamplingConvStride
        let padding = (kernel - 1) / 2
        let channels = config.subsamplingConvChannels
        var steps: [Step] = [
            .convolution(try weights.conv2d(
                "encoder.pre_encode.conv.0", stride: stride, padding: padding, groups: 1)),
            .activation,
        ]
        // Each further stage is a depthwise convolution, a pointwise convolution
        // and an activation; the module list leaves a gap where the activation sits.
        for stage in 1 ..< config.subsamplingStages {
            let index = 2 + 3 * (stage - 1)
            steps.append(.convolution(try weights.conv2d(
                "encoder.pre_encode.conv.\(index)", stride: stride, padding: padding, groups: channels)))
            steps.append(.convolution(try weights.conv2d(
                "encoder.pre_encode.conv.\(index + 1)", stride: 1, padding: 0, groups: 1)))
            steps.append(.activation)
        }
        self.steps = steps
        out = try weights.linear("encoder.pre_encode.out")
    }

    func callAsFunction(_ features: MLXArray, validFrames: Int) -> MLXArray {
        let total = features.dim(0)
        let melBins = features.dim(1)
        var hidden = features * (MLXArray(Int32(0) ..< Int32(total))[0..., .newAxis] .< Int32(validFrames))
        hidden = hidden.reshaped(1, total, melBins, 1)
        var lengths = validFrames
        for step in steps {
            switch step {
            case .convolution(let convolution):
                hidden = convolution(hidden)
                lengths = (lengths + 2 * convolution.padding - convolution.weight.dim(1))
                    / convolution.stride + 1
                // NeMo masks the frames past the real length after every convolution.
                let keep = (MLXArray(Int32(0) ..< Int32(hidden.dim(1))) .< Int32(lengths))[
                    .newAxis, 0..., .newAxis, .newAxis]
                hidden = which(keep, hidden, 0)
            case .activation:
                hidden = cohereSilu(hidden)
            }
        }
        // (1, frames, mel bins, channels) -> (1, frames, channels * mel bins),
        // the flattening order the reference's reshape produces.
        hidden = hidden.transposed(0, 1, 3, 2).reshaped(1, hidden.dim(1), -1)
        return out(hidden)
    }

    var tensors: [MLXArray] {
        let convolutions = steps.flatMap { step -> [MLXArray] in
            switch step {
            case .convolution(let convolution): return convolution.tensors
            case .activation: return []
            }
        }
        return convolutions + out.tensors
    }
}

// MARK: - Blocks

struct CohereEncoderBlock {
    private let feedForward1: CohereFeedForward
    private let feedForward2: CohereFeedForward
    private let attention: CohereEncoderAttention
    private let convolution: CohereConvolutionModule
    private let normFeedForward1: CohereRMSNorm
    private let normSelfAttention: CohereRMSNorm
    private let normConvolution: CohereRMSNorm
    private let normFeedForward2: CohereRMSNorm
    private let residualScale: Float

    init(config: CohereTranscribeConfig.Encoder, prefix: String, weights: CohereWeights) throws {
        let bias: CohereWeights.Bias = config.mlpBias ? .required : .absent
        feedForward1 = try CohereFeedForward(prefix: prefix + ".feed_forward1", bias: bias, weights: weights)
        feedForward2 = try CohereFeedForward(prefix: prefix + ".feed_forward2", bias: bias, weights: weights)
        attention = try CohereEncoderAttention(config: config, prefix: prefix + ".self_attn", weights: weights)
        convolution = try CohereConvolutionModule(config: config, prefix: prefix + ".conv", weights: weights)
        normFeedForward1 = try weights.rmsNorm(prefix + ".norm_feed_forward1", eps: config.rmsNormEps)
        normSelfAttention = try weights.rmsNorm(prefix + ".norm_self_att", eps: config.rmsNormEps)
        normConvolution = try weights.rmsNorm(prefix + ".norm_conv", eps: config.rmsNormEps)
        normFeedForward2 = try weights.rmsNorm(prefix + ".norm_feed_forward2", eps: config.rmsNormEps)
        residualScale = config.feedForwardResidualScale
    }

    func callAsFunction(_ x: MLXArray, attentionMask: MLXArray, validFrames: Int) -> MLXArray {
        var hidden = x
        var residual = hidden
        hidden = feedForward1(normFeedForward1(hidden))
        hidden = residual + residualScale * hidden

        residual = hidden
        hidden = attention(normSelfAttention(hidden), mask: attentionMask)
        hidden = residual + hidden

        residual = hidden
        hidden = convolution(normConvolution(hidden), validFrames: validFrames)
        hidden = residual + hidden

        residual = hidden
        hidden = feedForward2(normFeedForward2(hidden))
        return residual + residualScale * hidden
    }

    var tensors: [MLXArray] {
        feedForward1.tensors + feedForward2.tensors + attention.tensors + convolution.tensors
            + normFeedForward1.tensors + normSelfAttention.tensors + normConvolution.tensors
            + normFeedForward2.tensors
    }
}

/// SwiGLU feed-forward: `down(silu(gate(x)) * up(x))`, all three with a bias in
/// the encoder. The gate and up projections are stacked at load into one matrix
/// (and one bias), so one product serves both.
struct CohereFeedForward {
    private let gateUp: CohereLinear
    private let down: CohereLinear

    init(prefix: String, bias use: CohereWeights.Bias = .optional, weights: CohereWeights) throws {
        let gate = try weights.linear(prefix + ".gate_proj", bias: use)
        let up = try weights.linear(prefix + ".up_proj", bias: use)
        gateUp = CohereLinear(
            weight: concatenated([gate.weight, up.weight], axis: 0),
            bias: gate.bias.flatMap { gateBias in up.bias.map { concatenated([gateBias, $0]) } }
        )
        down = try weights.linear(prefix + ".down_proj", bias: use)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        down(activated(x))
    }

    /// `residual + self(x)`, the down projection and the residual sum in one kernel.
    func callAsFunction(_ x: MLXArray, residual: MLXArray) -> MLXArray {
        down(activated(x), residual: residual)
    }

    private func activated(_ x: MLXArray) -> MLXArray {
        let projected = gateUp(x)
        let width = projected.dim(-1) / 2
        return cohereSwiGLU([projected[.ellipsis, ..<width], projected[.ellipsis, width...]])[0]
    }

    var tensors: [MLXArray] { gateUp.tensors + down.tensors }
}

/// `silu(gate) * up` in one fused elementwise kernel.
private let cohereSwiGLU = compile(shapeless: true) { (arrays: [MLXArray]) -> [MLXArray] in
    [cohereSilu(arrays[0]) * arrays[1]]
}

/// Bidirectional self-attention with per-head QK RMSNorm and rotary embeddings.
struct CohereEncoderAttention {
    private let heads: Int
    private let headDim: Int
    private let qProj: CohereLinear
    private let kProj: CohereLinear
    private let vProj: CohereLinear
    private let oProj: CohereLinear
    private let qNorm: CohereRMSNorm
    private let kNorm: CohereRMSNorm
    private let ropeBase: Float

    init(config: CohereTranscribeConfig.Encoder, prefix: String, weights: CohereWeights) throws {
        heads = config.heads
        headDim = config.headDim
        let bias: CohereWeights.Bias = config.attentionOutputBias ? .required : .absent
        qProj = try weights.linear(prefix + ".linear_q", bias: .absent)
        kProj = try weights.linear(prefix + ".linear_k", bias: .absent)
        vProj = try weights.linear(prefix + ".linear_v", bias: .absent)
        oProj = try weights.linear(prefix + ".linear_out", bias: bias)
        qNorm = try weights.rmsNorm(prefix + ".q_norm", eps: config.rmsNormEps)
        kNorm = try weights.rmsNorm(prefix + ".k_norm", eps: config.rmsNormEps)
        ropeBase = config.ropeTheta
    }

    func callAsFunction(_ x: MLXArray, mask: MLXArray) -> MLXArray {
        let (batch, length) = (x.dim(0), x.dim(1))
        let shape = [batch, length, heads, headDim]
        var query = qNorm(qProj(x).reshaped(shape)).transposed(0, 2, 1, 3)
        var key = kNorm(kProj(x).reshaped(shape)).transposed(0, 2, 1, 3)
        let value = vProj(x).reshaped(shape).transposed(0, 2, 1, 3)
        query = MLX.RoPE(query, dimensions: headDim, traditional: false, base: ropeBase, scale: 1, offset: 0)
        key = MLX.RoPE(key, dimensions: headDim, traditional: false, base: ropeBase, scale: 1, offset: 0)

        let scores = (query.asType(.float32) * (1 / Float(headDim).squareRoot()))
            .matmul(key.asType(.float32).transposed(0, 1, 3, 2)) + mask
        let probabilities = softmax(scores, axis: -1).asType(query.dtype)
        let attended = probabilities.matmul(value).transposed(0, 2, 1, 3).reshaped(batch, length, heads * headDim)
        return oProj(attended)
    }

    var tensors: [MLXArray] {
        qProj.tensors + kProj.tensors + vProj.tensors + oProj.tensors + qNorm.tensors + kNorm.tensors
    }
}

/// Depthwise-convolution module: pointwise conv + GLU, depthwise conv (kernel 9),
/// inference BatchNorm, SiLU, pointwise conv.
struct CohereConvolutionModule {
    private let pointwise1: CohereConv1d
    private let depthwise: CohereConv1d
    private let batchNorm: CohereBatchNorm
    private let pointwise2: CohereConv1d

    init(config: CohereTranscribeConfig.Encoder, prefix: String, weights: CohereWeights) throws {
        let channels = config.hiddenSize
        let padding = (config.convKernelSize - 1) / 2
        let bias: CohereWeights.Bias = config.convolutionBias ? .required : .absent
        pointwise1 = try weights.conv1d(
            prefix + ".pointwise_conv1", bias: bias, stride: 1, padding: 0, groups: 1)
        depthwise = try weights.conv1d(
            prefix + ".depthwise_conv", bias: bias, stride: 1, padding: padding, groups: channels)
        batchNorm = CohereBatchNorm(
            weight: try weights(prefix + ".batch_norm.weight"),
            bias: try weights(prefix + ".batch_norm.bias"),
            runningMean: try weights(prefix + ".batch_norm.running_mean"),
            runningVariance: try weights(prefix + ".batch_norm.running_var")
        )
        pointwise2 = try weights.conv1d(
            prefix + ".pointwise_conv2", bias: bias, stride: 1, padding: 0, groups: 1)
    }

    func callAsFunction(_ x: MLXArray, validFrames: Int) -> MLXArray {
        let length = x.dim(1)
        var hidden = pointwise1(x)
        let channels = hidden.dim(2) / 2
        // GLU over the channel split: a * sigmoid(b).
        hidden = hidden[0..., 0..., ..<channels] * sigmoid(hidden[0..., 0..., channels...])
        // Rows past the real length are all masked: NeMo zeroes them before the conv.
        let keep = (MLXArray(Int32(0) ..< Int32(length)) .< Int32(validFrames))[.newAxis, 0..., .newAxis]
        hidden = which(keep, hidden, 0)
        hidden = depthwise(hidden)
        hidden = batchNorm(hidden)
        hidden = cohereSilu(hidden)
        return pointwise2(hidden)
    }

    var tensors: [MLXArray] {
        pointwise1.tensors + depthwise.tensors + batchNorm.tensors + pointwise2.tensors
    }
}
