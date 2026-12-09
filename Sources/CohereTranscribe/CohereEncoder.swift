// Cohere Transcribe 2 — FastConformer encoder.
//
// Port of `CohereAsrV2Encoder` (transformers, Apache-2.0): NeMo Conv2d
// subsampling, then `num_hidden_layers` Macaron Conformer blocks (48 in the 2B,
// 24 in Nano) with rotary position embeddings,
// per-head QK RMSNorm, a depthwise-convolution module with an inference
// BatchNorm, SwiGLU feed-forwards whose residuals are scaled by 0.5, and a final
// RMSNorm. The encoder attention is bidirectional.
//
// Only the audio's real frames are encoded. The reference zeroes the padded
// frames after every convolution and masks them out of the attention, so to the
// real frames they are the same zeros a convolution pads with and keys with no
// weight: dropping them gives the same outputs without a mask anywhere. The
// linear layers run on Metal tensor-op kernels (`CohereEncoderKernels`) with
// their bias and residual sums applied to the output tile; the activations and
// the convolutions' epilogues are compiled into one kernel each. Every
// intermediate is rounded as the reference's separate operations round it.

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
    /// Every returned array holds the `validFrames` real frames only.
    func encode(
        _ features: MLXArray, validFrames: Int, capturing: Set<Int>
    ) -> (hidden: MLXArray, validFrames: Int, blocks: [Int: MLXArray]) {
        var hidden = subsampler(features[..<validFrames])
        var captured: [Int: MLXArray] = [:]
        for (index, block) in blocks.enumerated() {
            hidden = block(hidden)
            if capturing.contains(index) { captured[index] = hidden }
        }
        return (outNorm(hidden), hidden.dim(1), captured)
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

    /// `features`: the real frames only, (frames, mel).
    func callAsFunction(_ features: MLXArray) -> MLXArray {
        var hidden = features.reshaped(1, features.dim(0), features.dim(1), 1)
        for step in steps {
            switch step {
            case .convolution(let convolution):
                hidden = convolution(hidden)
            case .activation:
                hidden = cohereSilu(hidden)
            }
        }
        // (1, frames, mel bins, channels) -> (1, frames, channels * mel bins),
        // the flattening order the reference's reshape produces.
        hidden = hidden.transposed(0, 1, 3, 2).reshaped(1, hidden.dim(1), -1)
        return CohereEncoderKernels.product(hidden, out.weight, bias: out.bias)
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

    init(config: CohereTranscribeConfig.Encoder, prefix: String, weights: CohereWeights) throws {
        let bias: CohereWeights.Bias = config.mlpBias ? .required : .absent
        let scale = config.feedForwardResidualScale
        feedForward1 = try CohereFeedForward(
            prefix: prefix + ".feed_forward1", bias: bias, outputScale: scale, weights: weights)
        feedForward2 = try CohereFeedForward(
            prefix: prefix + ".feed_forward2", bias: bias, outputScale: scale, weights: weights)
        attention = try CohereEncoderAttention(config: config, prefix: prefix + ".self_attn", weights: weights)
        convolution = try CohereConvolutionModule(config: config, prefix: prefix + ".conv", weights: weights)
        normFeedForward1 = try weights.rmsNorm(prefix + ".norm_feed_forward1", eps: config.rmsNormEps)
        normSelfAttention = try weights.rmsNorm(prefix + ".norm_self_att", eps: config.rmsNormEps)
        normConvolution = try weights.rmsNorm(prefix + ".norm_conv", eps: config.rmsNormEps)
        normFeedForward2 = try weights.rmsNorm(prefix + ".norm_feed_forward2", eps: config.rmsNormEps)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var hidden = feedForward1(normFeedForward1(x), residual: x)
        hidden = attention(normSelfAttention(hidden), residual: hidden)
        hidden = convolution(normConvolution(hidden), residual: hidden)
        return feedForward2(normFeedForward2(hidden), residual: hidden)
    }

    var tensors: [MLXArray] {
        feedForward1.tensors + feedForward2.tensors + attention.tensors + convolution.tensors
            + normFeedForward1.tensors + normSelfAttention.tensors + normConvolution.tensors
            + normFeedForward2.tensors
    }
}

/// SwiGLU feed-forward: `outputScale * down(silu(gate(x)) * up(x))`, all three
/// with a bias in the encoder. The gate and up projections are stacked at load
/// into one matrix, so one product serves both, their biases and the activation
/// are one kernel, the encoder's residual scale (0.5, a power of two: exact)
/// is folded into the down projection, and its bias and the residual sum ride
/// in the down product.
struct CohereFeedForward {
    private let gateUp: MLXArray
    /// The gate and up biases, when the module has them.
    private let gateUpBias: (gate: MLXArray, up: MLXArray)?
    private let down: CohereLinear

    init(
        prefix: String, bias use: CohereWeights.Bias = .optional, outputScale: Float = 1, weights: CohereWeights
    ) throws {
        let gate = try weights.linear(prefix + ".gate_proj", bias: use)
        let up = try weights.linear(prefix + ".up_proj", bias: use)
        gateUp = concatenated([gate.weight, up.weight], axis: 0)
        gateUpBias = gate.bias.flatMap { gateBias in up.bias.map { (gateBias, $0) } }
        let down = try weights.linear(prefix + ".down_proj", bias: use)
        self.down = outputScale == 1 ? down : CohereLinear(
            weight: down.weight * outputScale, bias: down.bias.map { $0 * outputScale }
        )
    }

    /// `residual + self(x)`.
    func callAsFunction(_ x: MLXArray, residual: MLXArray) -> MLXArray {
        CohereEncoderKernels.product(activated(x), down.weight, bias: down.bias, residual: residual)
    }

    private func activated(_ x: MLXArray) -> MLXArray {
        let projected = CohereEncoderKernels.product(x, gateUp)
        let width = projected.dim(-1) / 2
        let gate = projected[.ellipsis, ..<width]
        let up = projected[.ellipsis, width...]
        guard let gateUpBias else { return cohereSwiGLU([gate, up])[0] }
        return cohereBiasSwiGLU([gate, up, gateUpBias.gate, gateUpBias.up])[0]
    }

    var tensors: [MLXArray] {
        [gateUp] + (gateUpBias.map { [$0.gate, $0.up] } ?? []) + down.tensors
    }
}

/// `silu(gate) * up` in one fused elementwise kernel.
let cohereSwiGLU = compile(shapeless: true) { (arrays: [MLXArray]) -> [MLXArray] in
    [cohereSilu(arrays[0]) * arrays[1]]
}

/// `silu(gate + gateBias) * (up + upBias)` in one kernel, each step rounded as
/// the reference's separate operations are.
private let cohereBiasSwiGLU = compile(shapeless: true) { (arrays: [MLXArray]) -> [MLXArray] in
    [cohereSilu(arrays[0] + arrays[2]) * (arrays[1] + arrays[3])]
}

/// Bidirectional self-attention with per-head QK RMSNorm and rotary embeddings.
struct CohereEncoderAttention {
    private let heads: Int
    private let headDim: Int
    /// The query, key and value projections stacked at load: one product.
    private let qkv: MLXArray
    private let oProj: CohereLinear
    private let qNorm: CohereRMSNorm
    private let kNorm: CohereRMSNorm
    private let ropeBase: Float

    init(config: CohereTranscribeConfig.Encoder, prefix: String, weights: CohereWeights) throws {
        heads = config.heads
        headDim = config.headDim
        let bias: CohereWeights.Bias = config.attentionOutputBias ? .required : .absent
        qkv = concatenated(
            try ["q", "k", "v"].map { try weights.linear(prefix + ".linear_\($0)", bias: .absent).weight }, axis: 0)
        oProj = try weights.linear(prefix + ".linear_out", bias: bias)
        qNorm = try weights.rmsNorm(prefix + ".q_norm", eps: config.rmsNormEps)
        kNorm = try weights.rmsNorm(prefix + ".k_norm", eps: config.rmsNormEps)
        ropeBase = config.ropeTheta
    }

    /// `residual` plus the attention output.
    func callAsFunction(_ x: MLXArray, residual: MLXArray) -> MLXArray {
        let (batch, length) = (x.dim(0), x.dim(1))
        let shape = [batch, length, heads, headDim]
        let projected = CohereEncoderKernels.product(x, qkv)
        let width = heads * headDim
        var query = qNorm(projected[.ellipsis, ..<width].reshaped(shape)).transposed(0, 2, 1, 3)
        var key = kNorm(projected[.ellipsis, width ..< 2 * width].reshaped(shape)).transposed(0, 2, 1, 3)
        let value = projected[.ellipsis, (2 * width)...].reshaped(shape).transposed(0, 2, 1, 3)
        query = MLX.RoPE(query, dimensions: headDim, traditional: false, base: ropeBase, scale: 1, offset: 0)
        key = MLX.RoPE(key, dimensions: headDim, traditional: false, base: ropeBase, scale: 1, offset: 0)

        // Float32 scores, and probabilities rounded to the input dtype before the
        // values, as the reference computes them (MLX's fused attention keeps the
        // probabilities in float32, which changes transcripts).
        let scores = cohereScaledFloat32([query, MLXArray(1 / Float(headDim).squareRoot())])[0]
            .matmul(key.asType(.float32).transposed(0, 1, 3, 2))
        let attended = softmax(scores, axis: -1).asType(query.dtype).matmul(value)
        return CohereEncoderKernels.product(
            attended.transposed(0, 2, 1, 3).reshaped(batch, length, heads * headDim), oProj.weight, bias: oProj.bias,
            residual: residual)
    }

    var tensors: [MLXArray] {
        [qkv] + oProj.tensors + qNorm.tensors + kNorm.tensors
    }
}

/// Depthwise-convolution module: pointwise conv + GLU, depthwise conv (kernel 9),
/// inference BatchNorm, SiLU, pointwise conv. After each convolution, its bias
/// and what follows up to the next convolution (GLU; BatchNorm and SiLU; the
/// residual sum) run as one compiled kernel in the reference's dtypes. The
/// pointwise convolutions stay convolutions: as matrix products they sum in a
/// different order and change transcripts.
struct CohereConvolutionModule {
    private let pointwise1: CohereConv1d
    /// The GLU halves' biases (zeros when the config declares none).
    private let gluBias: (value: MLXArray, gate: MLXArray)
    private let depthwise: CohereConv1d
    private let depthwiseBias: MLXArray
    private let batchNorm: CohereBatchNorm
    private let pointwise2: CohereConv1d
    private let pointwise2Bias: MLXArray

    init(config: CohereTranscribeConfig.Encoder, prefix: String, weights: CohereWeights) throws {
        let channels = config.hiddenSize
        let padding = (config.convKernelSize - 1) / 2
        let bias: CohereWeights.Bias = config.convolutionBias ? .required : .absent
        /// The convolution without its bias, and the bias (zeros when absent).
        func split(_ convolution: CohereConv1d, channels: Int) -> (CohereConv1d, MLXArray) {
            (
                CohereConv1d(
                    weight: convolution.weight, bias: nil, stride: convolution.stride, padding: convolution.padding,
                    groups: convolution.groups
                ),
                convolution.bias ?? MLXArray.zeros([channels], dtype: convolution.weight.dtype)
            )
        }
        let (pointwise1, gluBias) = split(try weights.conv1d(
            prefix + ".pointwise_conv1", bias: bias, stride: 1, padding: 0, groups: 1), channels: 2 * channels)
        self.pointwise1 = pointwise1
        self.gluBias = (gluBias[..<channels], gluBias[channels...])
        (depthwise, depthwiseBias) = split(try weights.conv1d(
            prefix + ".depthwise_conv", bias: bias, stride: 1, padding: padding, groups: channels), channels: channels)
        batchNorm = CohereBatchNorm(
            weight: try weights(prefix + ".batch_norm.weight"),
            bias: try weights(prefix + ".batch_norm.bias"),
            runningMean: try weights(prefix + ".batch_norm.running_mean"),
            runningVariance: try weights(prefix + ".batch_norm.running_var")
        )
        (pointwise2, pointwise2Bias) = split(try weights.conv1d(
            prefix + ".pointwise_conv2", bias: bias, stride: 1, padding: 0, groups: 1), channels: channels)
    }

    /// `residual` plus the module's output.
    func callAsFunction(_ x: MLXArray, residual: MLXArray) -> MLXArray {
        let hidden = pointwise1(x)
        let channels = hidden.dim(2) / 2
        // GLU over the channel split: a * sigmoid(b).
        let gated = cohereBiasGLU(
            [hidden[0..., 0..., ..<channels], hidden[0..., 0..., channels...], gluBias.value, gluBias.gate]
        )[0]
        let activated = cohereBiasBatchNormSilu(
            [depthwise(gated), depthwiseBias, batchNorm.scale, batchNorm.shift]
        )[0]
        return cohereBiasResidual([pointwise2(activated), pointwise2Bias, residual])[0]
    }

    var tensors: [MLXArray] {
        pointwise1.tensors + [gluBias.value, gluBias.gate] + depthwise.tensors + [depthwiseBias]
            + batchNorm.tensors + pointwise2.tensors + [pointwise2Bias]
    }
}

/// `(a + aBias) * sigmoid(b + bBias)` in one kernel, rounded as the reference's
/// separate operations are.
private let cohereBiasGLU = compile(shapeless: true) { (arrays: [MLXArray]) -> [MLXArray] in
    [(arrays[0] + arrays[2]) * sigmoid(arrays[1] + arrays[3])]
}

/// `x.asType(float32) * scale` in one kernel.
private let cohereScaledFloat32 = compile(shapeless: true) { (arrays: [MLXArray]) -> [MLXArray] in
    [arrays[0].asType(.float32) * arrays[1]]
}

/// The depthwise convolution's bias, the inference BatchNorm (float32, as torch
/// runs it for bf16 input) and SiLU, in one kernel with the reference's
/// intermediate dtypes.
private let cohereBiasBatchNormSilu = compile(shapeless: true) { (arrays: [MLXArray]) -> [MLXArray] in
    let convolved = arrays[0] + arrays[1]
    let normalized = (convolved.asType(.float32) * arrays[2] + arrays[3]).asType(convolved.dtype)
    return [cohereSilu(normalized)]
}
