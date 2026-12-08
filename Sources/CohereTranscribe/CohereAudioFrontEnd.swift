// Cohere Transcribe 2 — log-mel front end.
//
// Port of `CohereAsrFeatureExtractor` (transformers, Apache-2.0). The checkpoint
// ships no window or filterbank tensors for the model graph (only a copy of
// them under `preprocessor.featurizer.*`), so both are computed here the way the
// reference computes them: a periodic=False Hann of 400 samples zero-padded
// into n_fft 512, a centered STFT with constant (zero) padding of n_fft/2, a
// power spectrum, and a slaney-normalized slaney mel bank of 128 bins over
// 0–8000 Hz. Preemphasis is applied to the whole waveform before the STFT and
// each utterance is normalized per bin over its valid frames.
//
// Yuwp runs the dither-free path, which is the path the checkpoint's NeMo
// lineage and our parity references use. The official `transformers` pipeline
// adds 1e-5 dither noise from a torch generator seeded by each clip's sample
// count: deterministic, but that RNG is not ported, so on quiet clips the
// transcript can differ from the official pipeline in the last word or two.

import Foundation
import MLX
import MLXFFT

struct CohereAudioFrontEnd {
    static let sampleRate = 16_000
    static let nFFT = 512
    static let winLength = 400
    static let hopLength = 160
    static let melBins = 128
    static let preemphasis: Float = 0.97
    /// `LOG_ZERO_GUARD_VALUE` in the reference.
    static let logGuard: Float = pow(2, -24)
    /// `EPSILON` in the reference's episode normalization.
    static let normalizeEpsilon: Float = 1e-5

    /// Long-audio chunking, from `CohereAsrFeatureExtractor`.
    static let maxAudioClipSeconds = 35.0
    static let overlapChunkSeconds = 5.0
    static let minEnergyWindowSamples = 1600

    /// Zero-padded window: the 400-sample Hann centered in the 512-sample frame.
    nonisolated(unsafe) static let window: MLXArray = {
        let pad = nFFT - winLength
        var samples = [Float](repeating: 0, count: nFFT)
        for index in 0 ..< winLength {
            samples[(pad / 2) + index] = 0.5 * (1 - cos(2 * Float.pi * Float(index) / Float(winLength - 1)))
        }
        return MLXArray(samples)
    }()

    /// Slaney-normalized slaney mel bank, shape (128, 257), as
    /// `transformers.audio_utils.mel_filter_bank` builds it.
    nonisolated(unsafe) static let melBank: MLXArray = {
        let frequencyBins = (nFFT / 2) + 1
        let melFilters = melBins
        func hertzToMel(_ frequency: Double) -> Double {
            let minLogHertz = 1000.0
            let minLogMel = 15.0
            let logStep = 27.0 / log(6.4)
            return frequency >= minLogHertz
                ? minLogMel + log(frequency / minLogHertz) * logStep
                : 3.0 * frequency / 200.0
        }
        func melToHertz(_ mel: Double) -> Double {
            let minLogHertz = 1000.0
            let minLogMel = 15.0
            let logStep = log(6.4) / 27.0
            return mel >= minLogMel ? minLogHertz * exp(logStep * (mel - minLogMel)) : 200.0 * mel / 3.0
        }

        // Center points of the triangular filters, linearly spaced on the mel scale.
        let melMin = hertzToMel(0)
        let melMax = hertzToMel(Double(sampleRate) / 2)
        let filterFreqs = (0 ... melFilters + 1).map { index in
            melToHertz(melMin + (melMax - melMin) * Double(index) / Double(melFilters + 1))
        }

        var filters = [Float](repeating: 0, count: melFilters * frequencyBins)
        for bin in 0 ..< frequencyBins {
            // np.linspace(0, sampling_rate // 2, num_frequency_bins)
            let fftFrequency = Double(sampleRate / 2) * Double(bin) / Double(frequencyBins - 1)
            for filter in 0 ..< melFilters {
                let left = filterFreqs[filter]
                let center = filterFreqs[filter + 1]
                let right = filterFreqs[filter + 2]
                let down = (fftFrequency - left) / (center - left)
                let up = (right - fftFrequency) / (right - center)
                let triangle = min(down, up)
                // Slaney area normalization: 2 / (right - left).
                let enorm = 2.0 / (right - left)
                filters[filter * frequencyBins + bin] = Float(max(0, triangle) * enorm)
            }
        }
        return MLXArray(filters).reshaped(melFilters, frequencyBins)
    }()

    /// Unnormalized log-mels of one utterance, shape (frames, 128), and how many
    /// of those frames the reference counts as valid (`audioLength / hop`).
    func logMel(_ audio: [Float]) -> (features: MLXArray, validFrames: Int) {
        let total = audio.count
        guard total > 0 else { return (MLXArray.zeros([0, Self.melBins]), 0) }
        // Preemphasis on the whole waveform; the first sample is unchanged.
        var preemphasized = audio
        if total > 1 {
            for index in stride(from: total - 1, through: 1, by: -1) {
                preemphasized[index] = audio[index] - Self.preemphasis * audio[index - 1]
            }
        }
        let waveform = MLXArray(preemphasized)

        // Centered STFT: pad n_fft/2 on both sides with zeros, one frame per hop.
        let frames = total / Self.hopLength + 1
        let positions = MLXArray(Int32(0) ..< Int32(frames)).expandedDimensions(axis: 1) * Int32(Self.hopLength)
            + MLXArray(Int32(0) ..< Int32(Self.nFFT)).expandedDimensions(axis: 0)
            - Int32(Self.nFFT / 2)
        let inside = (positions .>= 0) .&& (positions .< Int32(total))
        let gathered = waveform[clip(positions, min: 0, max: total - 1)]
        let segments = which(inside, gathered, 0)
        let spectrum = abs(rfft(segments * Self.window, axis: -1))
        let mel = matmul(square(spectrum), Self.melBank.T)
        return (log(mel + Self.logGuard), total / Self.hopLength)
    }

    /// The model's input features: log-mels normalized per bin over the valid
    /// frames (unbiased standard deviation), zero outside them.
    func features(_ audio: [Float]) -> (features: MLXArray, validFrames: Int) {
        let (raw, validFrames) = logMel(audio)
        guard validFrames > 0 else { return (raw, 0) }
        let mask = (MLXArray(Int32(0) ..< Int32(raw.dim(0)))[0..., .newAxis] .< Int32(validFrames))
        let masked = raw * mask
        let count = Float(validFrames)
        let mean = masked.sum(axis: 0) / count
        let centered = (raw - mean) * mask
        let variance = centered.square().sum(axis: 0) / max(1, count - 1)
        let normalized = (raw - mean) / (sqrt(variance) + Self.normalizeEpsilon)
        return (normalized * mask, validFrames)
    }

    // MARK: - Long audio

    /// Ranges of the chunks audio longer than 35 s is split into: at the quietest
    /// point of the 5 s before each boundary, as `_split_audio_chunks_energy` does.
    static func chunkRanges(_ audio: [Float], sampleRate: Int = CohereAudioFrontEnd.sampleRate) -> [Range<Int>] {
        let chunkSize = max(1, Int((maxAudioClipSeconds * Double(sampleRate)).rounded()))
        let boundaryContext = max(1, Int((overlapChunkSeconds * Double(sampleRate)).rounded()))
        let total = audio.count
        if total <= chunkSize { return [0 ..< total] }

        var ranges: [Range<Int>] = []
        var index = 0
        while index < total {
            if index + chunkSize >= total {
                ranges.append(index ..< total)
                break
            }
            let searchStart = max(index, index + chunkSize - boundaryContext)
            let searchEnd = min(index + chunkSize, total)
            var splitPoint = index + chunkSize
            if searchEnd > searchStart {
                splitPoint = quietestPoint(audio, start: searchStart, end: searchEnd)
            }
            splitPoint = max(index + 1, min(splitPoint, total))
            ranges.append(index ..< splitPoint)
            index = splitPoint
        }
        return ranges
    }

    /// Start of the quietest `minEnergyWindowSamples` window in `start..<end`.
    static func quietestPoint(_ audio: [Float], start: Int, end: Int) -> Int {
        let length = end - start
        if length <= minEnergyWindowSamples { return (start + end) / 2 }
        var minimum = Float.infinity
        var quietest = start
        var offset = 0
        while offset < length - minEnergyWindowSamples {
            var sum: Float = 0
            for index in start + offset ..< start + offset + minEnergyWindowSamples {
                sum += audio[index] * audio[index]
            }
            let energy = (sum / Float(minEnergyWindowSamples)).squareRoot()
            if energy < minimum {
                minimum = energy
                quietest = start + offset
            }
            offset += minEnergyWindowSamples
        }
        return quietest
    }
}
