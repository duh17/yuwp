// Nemotron 3.5 Transcribe — parallel expert encoder and projection.
//
// Ported from mlx-audio's nemotron_transcribe/perception.py (MIT), adapted from
// NVIDIA NeMo Speech's parallel_expert_encoder.py (Apache-2.0): 40 s encoder
// windows with 4 s of context on each side, a persistent speaker cache across
// windows, and sinusoidal speaker fusion into the ASR states.

import Foundation
import MLX

struct NemotronPerception {
    let frontEnd: NemotronAudioFrontEnd
    let asrEncoder: NemotronSpeechEncoder
    let speakers: NemotronSpeakerBranch
    private let fusion: NemotronTranscribeConfig.Fusion
    private let asrNorm: NemotronLayerNorm
    private let speakerNorm: NemotronLayerNorm
    private let speakerKernel: MLXArray
    private let projection: NemotronLinear

    init(config: NemotronTranscribeConfig, weights: NemotronWeights) throws {
        frontEnd = try NemotronAudioFrontEnd(config: config.mel, weights: weights)
        asrEncoder = try NemotronSpeechEncoder(
            config: config.asrEncoder, prefix: "perception.encoder.asr_encoder", weights: weights
        )
        speakers = try NemotronSpeakerBranch(
            config: config.speaker, encoderConfig: config.speakerEncoder, weights: weights
        )
        fusion = config.fusion
        asrNorm = try weights.layerNorm("perception.encoder.asr_norm")
        speakerNorm = try weights.layerNorm("perception.encoder.diar_norm")
        projection = try weights.linear("perception.proj")

        let width = config.asrEncoder.dModel
        let position = MLXArray(Int32(0) ..< Int32(config.speaker.speakers)).asType(.float32)[0..., .newAxis]
        let frequencies = exp(
            MLXArray(stride(from: Int32(0), to: Int32(width), by: 2)).asType(.float32)
                * Float(-(log(10_000.0) / Double(width)))
        )
        let angles = position * frequencies
        speakerKernel = stacked([sin(angles), cos(angles)], axis: -1).reshaped(-1, width)
    }

    struct Output {
        /// Audio embeddings for the language model: (1, encoderFrames, hidden).
        let embeddings: MLXArray
        /// Speech-encoder states before `asr_norm` and speaker fusion: (1, encoderFrames, d_model).
        let asrStates: MLXArray
    }

    /// Both experts over 40 s windows; the language model reads `embeddings`,
    /// the CTC timestamp head `asrStates`.
    func encode(_ audio: MLXArray) -> Output {
        let features = frontEnd.features(audio)
        let factor = asrEncoder.config.subsampling
        let size = fusion.chunkFrames * factor
        let left = fusion.leftContextFrames * factor
        let right = fusion.rightContextFrames * factor
        let normalized = NemotronAudioFrontEnd.normalize(features).asType(asrNorm.weight.dtype)
        var state = speakers.initialState()
        var outputs: [MLXArray] = []
        var states: [MLXArray] = []
        let total = features.dim(-1)
        for start in stride(from: 0, to: total, by: size) {
            let end = min(start + size, total)
            let contextStart = max(0, start - left)
            let contextEnd = min(total, end + right)
            var encoded = asrEncoder(
                asrEncoder.preEncode(normalized[0..., 0..., contextStart ..< contextEnd]),
                validLength: (contextEnd - contextStart + factor - 1) / factor
            )
            let first = (start - contextStart) / factor
            let count = (end + factor - 1) / factor - (start + factor - 1) / factor
            encoded = encoded[0..., first ..< (first + count)]
            // Pool all eight 10 ms predictions of the padded final encoder frame, as NeMo does.
            let probabilities = speakers.step(
                features: features[0..., 0..., contextStart ..< contextEnd],
                state: &state,
                centralFrames: count * factor,
                leftContextFrames: start - contextStart,
                updateCache: end < total
            ).reshaped(1, count, factor, -1).mean(axis: 2)
            let output = fuse(encoded, probabilities)
            eval(output)
            outputs.append(output)
            states.append(encoded)
        }
        return Output(
            embeddings: projection(concatenated(outputs, axis: 1)),
            asrStates: concatenated(states, axis: 1)
        )
    }

    private func fuse(_ states: MLXArray, _ probabilities: MLXArray) -> MLXArray {
        var activity = probabilities.asType(states.dtype)
        if let threshold = fusion.activityThreshold {
            activity = (activity .> threshold).asType(states.dtype)
        }
        let infusion = matmul(speakerNorm(activity), speakerKernel.asType(states.dtype))
        return asrNorm(states) + fusion.kernelScale * infusion
    }
}
