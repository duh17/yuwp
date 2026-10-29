// Nemotron 3.5 Transcribe — NeMo log-mel front end.
//
// Ported from mlx-audio's nemotron_diarization MelFeatures and the
// nemotron_transcribe per-feature normalization (MIT). The Hann window and
// mel bank come from the checkpoint (`perception.preprocessor.*`). Dither is a
// training-time augmentation and is not applied, matching the reference.

import Foundation
import MLX
import MLXFFT

struct NemotronAudioFrontEnd {
    let config: NemotronTranscribeConfig.Mel
    let window: MLXArray
    let filterbank: MLXArray

    init(config: NemotronTranscribeConfig.Mel, weights: NemotronWeights) throws {
        self.config = config
        let pad = config.nFFT - config.winLength
        window = padded(
            try weights("perception.preprocessor.window").asType(.float32),
            widths: [.init((pad / 2, pad - pad / 2))]
        )
        filterbank = try weights("perception.preprocessor.fb")[0].asType(.float32).T
    }

    /// Unnormalized log-mels of the whole utterance, shape (1, mel, frames),
    /// one frame per complete hop (NeMo masks the extra centered frame).
    func features(_ audio: MLXArray) -> MLXArray {
        let total = audio.dim(0)
        let frames = total / config.hopLength
        guard frames > 0 else { return MLXArray.zeros([1, config.features, 0]) }
        let frameIDs = MLXArray(Int32(0) ..< Int32(frames))
        let positions = frameIDs[0..., .newAxis] * Int32(config.hopLength)
            + MLXArray(Int32(0) ..< Int32(config.nFFT))[.newAxis, 0...]
            - Int32(config.nFFT / 2)

        // Preemphasize before STFT padding, including the sample before each window.
        func gather(_ indices: MLXArray) -> MLXArray {
            let values = audio[clip(indices, min: 0, max: max(0, total - 1))]
            return which((indices .>= 0) .&& (indices .< Int32(total)), values, 0)
        }
        var windows = gather(positions) - config.preemphasis * gather(positions - 1)
        windows = which((positions .>= 0) .&& (positions .< Int32(total)), windows, 0)
        let power = pow(abs(rfft(windows * window, axis: -1)), 2)
        let features = log(matmul(power, filterbank) + Float(pow(2.0, -24.0)))
        return features.T.contiguous().expandedDimensions(axis: 0)
    }

    /// NeMo's per-feature normalization: unbiased standard deviation over the valid frames.
    static func normalize(_ features: MLXArray) -> MLXArray {
        let reference = features[.ellipsis, ..<1]
        let mean = reference + (features - reference).mean(axis: -1, keepDims: true)
        let centered = features - mean
        let variance = (centered * centered).sum(axis: -1, keepDims: true) / Float(max(1, features.dim(-1) - 1))
        return centered / (sqrt(variance) + Float(1e-5))
    }
}
