import Foundation
@preconcurrency import MLX
import MLXFast
import MLXNN
import NativeASR

/// The Thinker's log-mel front end: the Qwen3-ASR Slaney filterbank, but a non-centered STFT with a
/// periodic Hann window and a fixed floor instead of Whisper's per-clip 80 dB range (Fish ATD
/// `audio_mel.LogMelSpectrogram` with its `mel_calibration.json`).
enum Realtime1Mel {
    static let nFFT = 400
    static let hop = 160
    static let melBins = 128
    static let floor: Float = -6.558402478694916
    static let normOffset: Float = 4
    static let normScale: Float = 4

    nonisolated(unsafe) static let window: MLXArray = {
        let n = MLXArray((0 ..< nFFT).map(Float.init))
        return 0.5 * (1 - cos(n * (2 * Float.pi / Float(nFFT))))
    }()

    nonisolated(unsafe) static let filters: MLXArray = computeMelFilters(
        sampleRate: Realtime1Config.sampleRate, nFft: nFFT, nMels: melBins, fMin: 0, fMax: 8_000
    )

    /// Complete `center=false` frames in `count` samples.
    static func frameCount(samples count: Int) -> Int {
        count < nFFT ? 0 : (count - nFFT) / hop + 1
    }

    /// Normalized log-mel [frames, 128] of every complete frame in `samples`.
    static func frames(_ samples: [Float]) -> MLXArray {
        let count = frameCount(samples: samples.count)
        let framed = asStrided(MLXArray(samples), [count, nFFT], strides: [hop, 1])
        let power = pow(abs(rfft(framed * window)), 2)
        let logMel = log10(maximum(matmul(power, filters.T), MLXArray(Float(1e-10))))
        return (maximum(logMel, MLXArray(floor)) + normOffset) / normScale
    }
}

/// Mel frames of a live 16 kHz stream: every frame is computed once, as soon as its window is complete.
struct Realtime1MelStream {
    private var pending: [Float] = []
    /// Absolute index of `pending[0]`.
    private var pendingStart = 0
    private(set) var sampleCount = 0
    private(set) var frameCount = 0

    /// New frames [n, 128] completed by `samples`, or nil.
    mutating func append(_ samples: [Float]) -> MLXArray? {
        pending += samples
        sampleCount += samples.count
        let available = Realtime1Mel.frameCount(samples: sampleCount)
        guard available > frameCount else { return nil }
        let from = frameCount * Realtime1Mel.hop - pendingStart
        let to = (available - 1) * Realtime1Mel.hop + Realtime1Mel.nFFT - pendingStart
        let frames = Realtime1Mel.frames(Array(pending[from ..< to]))
        let keep = available * Realtime1Mel.hop - pendingStart
        pending.removeFirst(min(keep, pending.count))
        pendingStart += keep
        frameCount = available
        return frames
    }
}

/// Per-layer keys and values of the last `window` encoder tokens.
final class Realtime1EncoderCache {
    var keys: [MLXArray?]
    var values: [MLXArray?]
    var position = 0

    init(layers: Int) {
        keys = Array(repeating: nil, count: layers)
        values = Array(repeating: nil, count: layers)
    }
}

/// The causal conversion of the Qwen3-Omni AuT encoder: the Qwen3-ASR conv stem, layers and projector
/// with RoPE instead of sinusoidal positions and a past-only sliding window instead of bidirectional
/// chunks. The Thinker encodes each 1 s conv block once against the cached window and never revises
/// it; the ATD encodes a fresh 3 s window of three blocks every chunk.
final class Realtime1AudioEncoder: Module {
    let config: AudioEncoderConfig
    let window: Int
    let ropeBase: Float
    /// Plain floats: an `MLXArray` property would count as a module parameter.
    let inverseFrequencies: [Float]

    @ModuleInfo var conv2d1: Conv2d
    @ModuleInfo var conv2d2: Conv2d
    @ModuleInfo var conv2d3: Conv2d
    @ModuleInfo(key: "conv_out") var convOut: Linear
    @ModuleInfo var layers: [AudioEncoderLayer]
    @ModuleInfo(key: "ln_post") var lnPost: LayerNorm
    @ModuleInfo var proj1: Linear
    @ModuleInfo var proj2: Linear

    init(_ config: Realtime1EncoderConfig) {
        let encoder = config.layers
        self.config = encoder
        window = config.window
        ropeBase = config.ropeBase
        let headDim = encoder.dModel / encoder.encoderAttentionHeads
        inverseFrequencies = (0 ..< headDim / 2).map { 1 / pow(config.ropeBase, Float(2 * $0) / Float(headDim)) }
        let channels = encoder.downsampleHiddenSize
        _conv2d1.wrappedValue = Conv2d(inputChannels: 1, outputChannels: channels, kernelSize: IntOrPair(3), stride: IntOrPair(2), padding: IntOrPair(1))
        _conv2d2.wrappedValue = Conv2d(inputChannels: channels, outputChannels: channels, kernelSize: IntOrPair(3), stride: IntOrPair(2), padding: IntOrPair(1))
        _conv2d3.wrappedValue = Conv2d(inputChannels: channels, outputChannels: channels, kernelSize: IntOrPair(3), stride: IntOrPair(2), padding: IntOrPair(1))
        _convOut.wrappedValue = Linear(channels * Self.strided(encoder.numMelBins), encoder.dModel, bias: false)
        _layers.wrappedValue = (0 ..< encoder.encoderLayers).map { _ in AudioEncoderLayer(config: encoder) }
        _lnPost.wrappedValue = LayerNorm(dimensions: encoder.dModel)
        _proj1.wrappedValue = Linear(encoder.dModel, encoder.dModel)
        _proj2.wrappedValue = Linear(encoder.dModel, encoder.outputDim)
        super.init()
    }

    /// Length after the three stride-2, padding-1, kernel-3 convolutions.
    static func strided(_ length: Int) -> Int {
        var n = length
        for _ in 0 ..< 3 { n = (n - 1) / 2 + 1 }
        return n
    }

    func newCache() -> Realtime1EncoderCache {
        Realtime1EncoderCache(layers: layers.count)
    }

    /// Projected audio rows [tokens, outputDim] for `frames` [n, 128] mel frames: one conv block
    /// (n <= 100) or several full ones (n a multiple of 100), each convolved on its own as the
    /// reference packs them. A short final block after full ones is zero-padded to a full block, as
    /// the reference pads it inside its batch.
    func callAsFunction(block frames: MLXArray, cache: Realtime1EncoderCache) -> MLXArray {
        let count = frames.dim(0)
        let blockFrames = Realtime1Config.blockFrames
        precondition(count <= blockFrames || count % blockFrames == 0, "several conv blocks must all be full")
        let blocks = max(1, count / blockFrames)
        let tokens = blocks * Self.strided(min(count, blockFrames))
        var x = frames.asType(conv2d1.weight.dtype)
        if count < blockFrames, cache.position > 0 {
            x = padded(x, widths: [IntOrPair((0, blockFrames - count)), IntOrPair((0, 0))])
        }
        // [blocks, mels, time, 1] (NHWC), like the Qwen3-ASR stem.
        x = x.reshaped(blocks, -1, x.dim(1)).transposed(0, 2, 1)[0..., 0..., 0..., .newAxis]
        x = gelu(conv2d1(x))
        x = gelu(conv2d2(x))
        x = gelu(conv2d3(x))
        let (freq, time, channels) = (x.dim(1), x.dim(2), x.dim(3))
        var h = convOut(x.transposed(0, 2, 3, 1).reshaped(1, blocks * time, channels * freq))[0..., ..<tokens]

        let offset = cache.position
        let (cosines, sines) = rotary(offset: offset, count: tokens)
        let keyPositions = MLXArray(Array(Int32(max(0, offset - window)) ..< Int32(offset + tokens)))
        let queryPositions = MLXArray(Array(Int32(offset) ..< Int32(offset + tokens)))[0..., .newAxis]
        let cached = min(offset, window)
        let visible = (keyPositions[.newAxis] .<= queryPositions) .&& (keyPositions[.newAxis] .>= queryPositions - Int32(window))
        let mask = visible[.newAxis, .newAxis]

        for (index, layer) in layers.enumerated() {
            h = layer(h) { normed in
                let attention = layer.selfAttn
                let (q, k, v) = attention.projections(normed)
                let queries = Self.rotate(q, cosines: cosines, sines: sines)
                var keys = Self.rotate(k, cosines: cosines, sines: sines)
                var values = v
                if let pastKeys = cache.keys[index], let pastValues = cache.values[index] {
                    keys = concatenated([pastKeys, keys], axis: 1)
                    values = concatenated([pastValues, values], axis: 1)
                }
                let total = cached + tokens
                let start = max(0, total - window)
                cache.keys[index] = keys[0..., start...]
                cache.values[index] = values[0..., start...]
                let out = MLXFast.scaledDotProductAttention(
                    queries: queries.transposed(0, 2, 1, 3),
                    keys: keys.transposed(0, 2, 1, 3),
                    values: values.transposed(0, 2, 1, 3),
                    scale: attention.scaling,
                    mask: .array(mask)
                )
                return attention.output(out)
            }
        }
        cache.position += tokens
        h = lnPost(h)
        return proj2(gelu(proj1(h)))[0]
    }

    /// cos/sin [1, count, 1, headDim/2] for positions offset..<offset+count, rounded through bf16 like the
    /// reference's `freqs_cis` table.
    private func rotary(offset: Int, count: Int) -> (MLXArray, MLXArray) {
        let positions = MLXArray((offset ..< offset + count).map(Float.init))
        let angles = outer(positions, MLXArray(inverseFrequencies))
        func table(_ values: MLXArray) -> MLXArray {
            values.asType(.bfloat16).asType(.float32)[.newAxis, 0..., .newAxis, 0...]
        }
        return (table(cos(angles)), table(sin(angles)))
    }

    /// Interleaved (complex-pair) rotation in float32 of x [1, L, heads, headDim].
    private static func rotate(_ x: MLXArray, cosines: MLXArray, sines: MLXArray) -> MLXArray {
        let shape = x.shape
        let pairs = x.asType(.float32).reshaped(shape[0], shape[1], shape[2], shape[3] / 2, 2)
        let real = pairs[.ellipsis, 0]
        let imaginary = pairs[.ellipsis, 1]
        return stacked([real * cosines - imaginary * sines, imaginary * cosines + real * sines], axis: -1)
            .reshaped(shape)
            .asType(x.dtype)
    }
}
