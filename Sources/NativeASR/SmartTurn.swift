import Accelerate
import CoreML
import Foundation

/// Audio end-of-turn classifier: Pipecat Smart Turn v3.2 on Core ML.
///
/// Maps the current turn's 16 kHz mono PCM to P(turn complete), reproducing the
/// reference `inference.py` exactly: keep the last 8 s, left-pad with zeros to
/// 8 s, `WhisperFeatureExtractor(chunk_length=8, do_normalize=True)` 80-bin
/// log-mel (80×800), then the Whisper-tiny encoder + attention-pooled classifier.
///
/// The log-mel front end runs here in fp32 on Accelerate (≈0.5 ms); the bundled
/// `smart_turn_v3_2.mlmodelc` (fp16, ANE transformer layout, converted from the
/// reference fp32 ONNX by `scripts/smart_turn_convert.py`) maps features to a
/// logit on the Neural Engine. Core ML only — no MLX — so scoring never takes
/// `inferenceLock` or contends with ASR decoding on the GPU.
///
/// Thread-safe: calls serialize on an internal lock that guards the reusable
/// feature buffers and the model. Weights: pipecat-ai/smart-turn (BSD-2-Clause),
/// see `THIRD_PARTY_NOTICES.md`.
public final class SmartTurn: @unchecked Sendable {
    public static let sampleRate = 16_000
    /// Audio the model sees: the last 8 s of the turn.
    public static let windowSampleCount = 8 * sampleRate
    /// Reference decision rule: complete when probability > 0.5.
    public static let defaultThreshold: Float = 0.5
    public static let resourceName = "smart_turn_v3_2"

    static let melCount = 80
    static let frameCount = 800
    static let fftLength = 400
    static let hopLength = 160
    static let binCount = fftLength / 2 + 1

    private let model: MLModel
    private let lock = NSLock()

    // Reusable scratch, guarded by `lock`. Sizes are fixed by the 8 s window.
    private let window: UnsafeMutablePointer<Float>       // 128 000 samples (normalized in place)
    private let padded: UnsafeMutablePointer<Float>       // 128 400 reflect-padded samples
    private let frames: UnsafeMutablePointer<Float>       // 800 × 400
    private let real: UnsafeMutablePointer<Float>         // 800 × 201
    private let imaginary: UnsafeMutablePointer<Float>    // 800 × 201
    private let melFrames: UnsafeMutablePointer<Float>    // 800 × 80
    private let features: UnsafeMutablePointer<Float>     // 80 × 800, backs `featureArray`
    private let featureProvider: MLFeatureProvider

    private static let cosBasis = makeDFTBasis(cosine: true)    // 400 × 201, Hann-windowed
    private static let sinBasis = makeDFTBasis(cosine: false)   // 400 × 201, Hann-windowed
    private static let melFilters = makeMelFilters()            // 201 × 80

    public init(modelURL: URL, computeUnits: MLComputeUnits = .cpuAndNeuralEngine) throws {
        let config = MLModelConfiguration()
        config.computeUnits = computeUnits
        model = try MLModel(contentsOf: modelURL, configuration: config)

        let paddedCount = Self.windowSampleCount + Self.fftLength
        window = .allocate(capacity: Self.windowSampleCount)
        padded = .allocate(capacity: paddedCount)
        frames = .allocate(capacity: Self.frameCount * Self.fftLength)
        real = .allocate(capacity: Self.frameCount * Self.binCount)
        imaginary = .allocate(capacity: Self.frameCount * Self.binCount)
        melFrames = .allocate(capacity: Self.frameCount * Self.melCount)
        features = .allocate(capacity: Self.melCount * Self.frameCount)
        features.initialize(repeating: 0, count: Self.melCount * Self.frameCount)

        let featureArray = try MLMultiArray(
            dataPointer: features,
            shape: [1, NSNumber(value: Self.melCount), NSNumber(value: Self.frameCount)],
            dataType: .float32,
            strides: [NSNumber(value: Self.melCount * Self.frameCount), NSNumber(value: Self.frameCount), 1]
        )
        featureProvider = try MLDictionaryFeatureProvider(dictionary: [
            "input_features": MLFeatureValue(multiArray: featureArray),
        ])
    }

    /// Loads the bundled `smart_turn_v3_2.mlmodelc`.
    public convenience init(computeUnits: MLComputeUnits = .cpuAndNeuralEngine) throws {
        guard let url = Bundle.module.url(forResource: Self.resourceName, withExtension: "mlmodelc") else {
            throw SmartTurnError.modelNotFound
        }
        try self.init(modelURL: url, computeUnits: computeUnits)
    }

    deinit {
        window.deallocate()
        padded.deallocate()
        frames.deallocate()
        real.deallocate()
        imaginary.deallocate()
        melFrames.deallocate()
        features.deallocate()
    }

    /// P(turn complete) for the turn so far. `samples` is 16 kHz mono PCM of
    /// any length (empty included); only the last 8 s are scored.
    public func completionProbability(_ samples: [Float]) throws -> Float {
        let logit = try completionLogit(samples)
        return 1 / (1 + expf(-logit))
    }

    /// Raw classifier logit; `completionProbability` is its sigmoid.
    public func completionLogit(_ samples: [Float]) throws -> Float {
        lock.lock()
        defer { lock.unlock() }
        samples.withUnsafeBufferPointer { computeFeatures($0) }
        let result = try model.prediction(from: featureProvider)
        guard let logit = result.featureValue(for: "logit")?.multiArrayValue, logit.count == 1 else {
            throw SmartTurnError.inferenceError
        }
        return logit[0].floatValue
    }

    /// Whisper log-mel features (80 × 800, row-major) for `samples`, as fed to the model.
    func logMelFeatures(_ samples: [Float]) -> [Float] {
        lock.lock()
        defer { lock.unlock() }
        samples.withUnsafeBufferPointer { computeFeatures($0) }
        return Array(UnsafeBufferPointer(start: features, count: Self.melCount * Self.frameCount))
    }

    // MARK: - Front end (WhisperFeatureExtractor, numpy path)

    /// Fills `features` from `samples`. Caller holds `lock`.
    private func computeFeatures(_ samples: UnsafeBufferPointer<Float>) {
        let n = Self.windowSampleCount
        let kept = min(samples.count, n)
        let leadingZeros = n - kept
        // truncate_audio_to_last_n_seconds: keep the tail, left-pad with zeros.
        window.update(repeating: 0, count: leadingZeros)
        if kept > 0, let base = samples.baseAddress {
            (window + leadingZeros).update(from: base + (samples.count - kept), count: kept)
        }

        // zero_mean_unit_var_norm over the full padded window.
        var sum = 0.0
        var sumSquares = 0.0
        for i in 0 ..< n {
            let value = Double(window[i])
            sum += value
            sumSquares += value * value
        }
        let mean = sum / Double(n)
        let variance = max(0, sumSquares / Double(n) - mean * mean)
        var scale = Float(1 / (variance + 1e-7).squareRoot())
        var offset = Float(-mean) * scale
        vDSP_vsmsa(window, 1, &scale, &offset, window, 1, vDSP_Length(n))

        // center=True: reflect-pad n_fft/2 on both sides (edge sample not repeated).
        let half = Self.fftLength / 2
        (padded + half).update(from: window, count: n)
        for j in 1 ... half {
            padded[half - j] = window[j]
            padded[half + n - 1 + j] = window[n - 1 - j]
        }

        // Frame, then DFT as two matmuls against the Hann-windowed basis. The
        // reference drops the final (801st) frame, so it is never computed.
        for frame in 0 ..< Self.frameCount {
            (frames + frame * Self.fftLength).update(from: padded + frame * Self.hopLength, count: Self.fftLength)
        }
        let m = vDSP_Length(Self.frameCount)
        let k = vDSP_Length(Self.fftLength)
        let bins = vDSP_Length(Self.binCount)
        Self.cosBasis.withUnsafeBufferPointer { vDSP_mmul(frames, 1, $0.baseAddress!, 1, real, 1, m, bins, k) }
        Self.sinBasis.withUnsafeBufferPointer { vDSP_mmul(frames, 1, $0.baseAddress!, 1, imaginary, 1, m, bins, k) }
        let spectrumCount = vDSP_Length(Self.frameCount * Self.binCount)
        vDSP_vmma(real, 1, real, 1, imaginary, 1, imaginary, 1, real, 1, spectrumCount)

        // Mel projection, log10 with 1e-10 floor, global-max clamp, (x + 4) / 4.
        let mels = vDSP_Length(Self.melCount)
        Self.melFilters.withUnsafeBufferPointer { vDSP_mmul(real, 1, $0.baseAddress!, 1, melFrames, 1, m, mels, bins) }
        let melCount = Self.frameCount * Self.melCount
        var floor: Float = 1e-10
        vDSP_vthr(melFrames, 1, &floor, melFrames, 1, vDSP_Length(melCount))
        var count = Int32(melCount)
        vvlog10f(melFrames, melFrames, &count)
        var peak: Float = 0
        vDSP_maxv(melFrames, 1, &peak, vDSP_Length(melCount))
        var clamp = peak - 8
        vDSP_vthr(melFrames, 1, &clamp, melFrames, 1, vDSP_Length(melCount))
        var quarter: Float = 0.25
        var one: Float = 1
        vDSP_vsmsa(melFrames, 1, &quarter, &one, melFrames, 1, vDSP_Length(melCount))
        vDSP_mtrans(melFrames, 1, features, 1, mels, m)
    }

    /// `basis[n][k] = hann(n) * cos|sin(2πkn / 400)`, row-major 400 × 201.
    /// Periodic Hann, as `window_function(400, "hann")`. Sine sign is irrelevant
    /// (only power is used).
    private static func makeDFTBasis(cosine: Bool) -> [Float] {
        var basis = [Float](repeating: 0, count: fftLength * binCount)
        for n in 0 ..< fftLength {
            let hann = 0.5 - 0.5 * cos(2 * Double.pi * Double(n) / Double(fftLength))
            for k in 0 ..< binCount {
                // Reduce kn mod N first so the angle stays exact in Double.
                let angle = 2 * Double.pi * Double((k * n) % fftLength) / Double(fftLength)
                basis[n * binCount + k] = Float(hann * (cosine ? cos(angle) : sin(angle)))
            }
        }
        return basis
    }

    /// Slaney-scale, slaney-normalized triangular filters, as
    /// `transformers.audio_utils.mel_filter_bank(201, 80, 0, 8000, 16000, "slaney", "slaney")`.
    /// Row-major 201 × 80.
    private static func makeMelFilters() -> [Float] {
        func hertzToMel(_ hz: Double) -> Double {
            let minLogHertz = 1000.0, minLogMel = 15.0, logStep = 27.0 / log(6.4)
            return hz >= minLogHertz ? minLogMel + log(hz / minLogHertz) * logStep : 3.0 * hz / 200.0
        }
        func melToHertz(_ mel: Double) -> Double {
            let minLogHertz = 1000.0, minLogMel = 15.0, logStep = log(6.4) / 27.0
            return mel >= minLogMel ? minLogHertz * exp(logStep * (mel - minLogMel)) : 200.0 * mel / 3.0
        }
        let melMin = hertzToMel(0), melMax = hertzToMel(Double(sampleRate) / 2)
        let edges = (0 ..< melCount + 2).map { i in
            melToHertz(melMin + (melMax - melMin) * Double(i) / Double(melCount + 1))
        }
        var filters = [Float](repeating: 0, count: binCount * melCount)
        for bin in 0 ..< binCount {
            let frequency = Double(sampleRate) / 2 * Double(bin) / Double(binCount - 1)
            for mel in 0 ..< melCount {
                let down = (frequency - edges[mel]) / (edges[mel + 1] - edges[mel])
                let up = (edges[mel + 2] - frequency) / (edges[mel + 2] - edges[mel + 1])
                let enorm = 2.0 / (edges[mel + 2] - edges[mel])
                filters[bin * melCount + mel] = Float(max(0, min(down, up)) * enorm)
            }
        }
        return filters
    }
}

public enum SmartTurnError: LocalizedError {
    case modelNotFound
    case inferenceError

    public var errorDescription: String? {
        switch self {
        case .modelNotFound:
            return "SmartTurn model not found in package resources"
        case .inferenceError:
            return "SmartTurn inference failed"
        }
    }
}
