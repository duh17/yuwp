// Nemotron 3.5 Transcribe — Sortformer speaker branch (Nemotron-3-Diarization).
//
// Streaming step with FIFO and arrival-order speaker cache (AOSC) compression,
// ported from mlx-audio's nemotron_diarization and sortformer models (MIT),
// which follow NVIDIA NeMo Speech's sortformer_modules.py (Apache-2.0).

import Foundation
import MLX

struct NemotronSpeakerBranch {
    struct State {
        var cache: MLXArray
        var cachePredictions: MLXArray
        var fifo: MLXArray
        var fifoPredictions: MLXArray
        var cacheCompressed = false
    }

    let config: NemotronTranscribeConfig.Speaker
    let encoder: NemotronSpeechEncoder
    private let encoderProjection: NemotronLinear
    private let upsampleWeight: MLXArray
    private let upsampleBias: MLXArray
    private let hidden: NemotronLinear
    private let speakerHead: NemotronLinear
    private let silenceEmbedding: MLXArray

    init(
        config: NemotronTranscribeConfig.Speaker,
        encoderConfig: NemotronTranscribeConfig.Encoder,
        weights: NemotronWeights
    ) throws {
        let prefix = "perception.encoder.diarization_model"
        self.config = config
        encoder = try NemotronSpeechEncoder(config: encoderConfig, prefix: prefix + ".encoder", weights: weights)
        encoderProjection = try weights.linear(prefix + ".sortformer_modules.encoder_proj")
        upsampleWeight = try weights(prefix + ".sortformer_modules.subpixel_upsample.weight")
        upsampleBias = try weights(prefix + ".sortformer_modules.subpixel_upsample.bias")
        hidden = try weights.linear(prefix + ".sortformer_modules.first_hidden_to_hidden")
        speakerHead = try weights.linear(prefix + ".sortformer_modules.single_hidden_to_spks")
        silenceEmbedding = try weights(prefix + ".sortformer_modules.learnable_sil_emb")
    }

    var dtype: DType { upsampleWeight.dtype }

    func initialState() -> State {
        State(
            cache: MLXArray.zeros([1, 0, encoder.config.dModel], dtype: dtype),
            cachePredictions: MLXArray.zeros([1, 0, config.speakers]),
            fifo: MLXArray.zeros([1, 0, encoder.config.dModel], dtype: dtype),
            fifoPredictions: MLXArray.zeros([1, 0, config.speakers])
        )
    }

    /// 10 ms speaker sigmoids for (1, frames, d_model) encoder states: (1, frames * 8, speakers).
    private func speakerSigmoids(_ x: MLXArray) -> MLXArray {
        let projected = encoderProjection(x)
        let (b, h) = (projected.dim(0), projected.dim(2))
        let upsampled = conv1d(projected, upsampleWeight, padding: 1) + upsampleBias
        let hiddenOut = hidden(nemotronRelu(upsampled.reshaped(b, -1, h)))
        return sigmoid(speakerHead(nemotronRelu(hiddenOut)))
    }

    /// Process one feature window. Returns the central frames' 10 ms speaker
    /// probabilities (float32); context frames never enter the FIFO.
    /// `updateCache` is false for the last window, whose cache is never read.
    func step(
        features: MLXArray,
        state: inout State,
        centralFrames: Int,
        leftContextFrames: Int,
        updateCache: Bool
    ) -> MLXArray {
        let factor = encoder.config.subsampling
        let speakers = config.speakers
        let chunk = encoder.preEncode(features.asType(dtype))
        let chunkFrames = (features.dim(-1) + factor - 1) / factor
        let cacheLength = state.cache.dim(1)
        let fifoLength = state.fifo.dim(1)
        let combined = concatenated([state.cache, state.fifo, chunk], axis: 1)
        var high = speakerSigmoids(encoder(combined, validLength: chunkFrames + cacheLength + fifoLength))
        let valid = MLXArray(Int32(0) ..< Int32(high.dim(1))) .< Int32((chunkFrames + cacheLength + fifoLength) * factor)
        high = high * valid[.newAxis, 0..., .newAxis]
        let low = high.asType(.float32).reshaped(1, -1, factor, speakers).mean(axis: 2)
        let count = (centralFrames + factor - 1) / factor
        let left = leftContextFrames / factor
        let start = cacheLength + fifoLength + left
        let result = high[0, (start * factor) ..< (start * factor + centralFrames)].asType(.float32)
        guard updateCache else { return result }

        state.fifo = concatenated([state.fifo, chunk[0..., left ..< (left + count)]], axis: 1)
        state.fifoPredictions = concatenated(
            [low[0..., cacheLength ..< (cacheLength + fifoLength)], low[0..., start ..< (start + count)]], axis: 1
        )
        if state.fifo.dim(1) > config.fifoLen {
            let pop = min(state.fifo.dim(1), max(config.cacheUpdatePeriod, state.fifo.dim(1) - config.fifoLen))
            state.cache = concatenated([state.cache, state.fifo[0..., ..<pop]], axis: 1)
            let previous = state.cacheCompressed ? state.cachePredictions : low[0..., ..<cacheLength]
            state.cachePredictions = concatenated([previous, state.fifoPredictions[0..., ..<pop]], axis: 1)
            state.fifo = state.fifo[0..., pop...]
            state.fifoPredictions = state.fifoPredictions[0..., pop...]
            if state.cache.dim(1) > config.cacheLen {
                (state.cache, state.cachePredictions) = compress(
                    embeddings: state.cache, predictions: state.cachePredictions
                )
                state.cacheCompressed = true
            }
        }
        eval(result, state.cache, state.cachePredictions, state.fifo, state.fifoPredictions)
        return result
    }

    // MARK: - AOSC compression

    private func compress(embeddings: MLXArray, predictions: MLXArray) -> (MLXArray, MLXArray) {
        let speakers = config.speakers
        let cacheLen = config.cacheLen
        let silenceFrames = config.silenceFramesPerSpeaker
        let perSpeaker = cacheLen / speakers - silenceFrames
        let strongBoost = Int((Double(perSpeaker) * config.strongBoostRate).rounded(.down))
        let weakBoost = Int((Double(perSpeaker) * config.weakBoostRate).rounded(.down))
        let minPositive = Int((Double(perSpeaker) * config.minPosScoresRate).rounded(.down))

        var scores = Self.logPredictionScores(predictions, threshold: config.predScoreThreshold)
        scores = Self.disableLowScores(predictions, scores, minPositive: minPositive)
        if config.scoresBoostLatest > 0, scores.dim(1) > cacheLen {
            let boost = concatenated([
                MLXArray.zeros([scores.dim(0), cacheLen, speakers]),
                MLXArray.full([scores.dim(0), scores.dim(1) - cacheLen, speakers], values: MLXArray(config.scoresBoostLatest)),
            ], axis: 1)
            scores = scores + boost
        }
        scores = Self.boostTopK(scores, count: strongBoost, scale: 2)
        scores = Self.boostTopK(scores, count: weakBoost, scale: 1)
        if silenceFrames > 0 {
            scores = concatenated([
                scores,
                MLXArray.full([scores.dim(0), silenceFrames, speakers], values: MLXArray(Float.infinity)),
            ], axis: 1)
        }

        // Top frames across all speakers, kept in arrival order.
        let frames = scores.dim(1)
        let flat = scores.transposed(0, 2, 1).reshaped(scores.dim(0), -1)
        let k = min(cacheLen, flat.dim(1))
        var indices = argPartition(-flat, kth: k - 1, axis: 1)[0..., ..<k]
        let values = takeAlong(flat, indices, axis: 1)
        indices = which(values .> -Float.infinity, indices, MLXArray(Int32(config.maxIndex)))
        indices = sorted(indices, axis: 1)
        var disabled = indices .== Int32(config.maxIndex)
        indices = indices % Int32(frames)
        disabled = disabled .|| (indices .>= Int32(frames - silenceFrames))
        indices = which(disabled, MLXArray(Int32(0)), indices)

        let embeddingIndices = broadcast(
            indices.expandedDimensions(axis: -1), to: [indices.dim(0), indices.dim(1), embeddings.dim(2)]
        )
        var gatheredEmbeddings = takeAlong(embeddings, embeddingIndices, axis: 1)
        let silence = broadcast(
            silenceEmbedding[.newAxis, .newAxis, 0...], to: [indices.dim(0), cacheLen, embeddings.dim(2)]
        )
        let disabledMask = disabled.expandedDimensions(axis: -1)
        gatheredEmbeddings = which(disabledMask, silence, gatheredEmbeddings)

        let predictionIndices = broadcast(
            indices.expandedDimensions(axis: -1), to: [indices.dim(0), indices.dim(1), speakers]
        )
        var gatheredPredictions = takeAlong(predictions, predictionIndices, axis: 1)
        gatheredPredictions = which(disabledMask, MLXArray(Float(0)), gatheredPredictions)
        eval(gatheredEmbeddings, gatheredPredictions)
        return (gatheredEmbeddings, gatheredPredictions)
    }

    /// Per-frame log-likelihood ratio: high when one speaker is confidently active alone.
    private static func logPredictionScores(_ predictions: MLXArray, threshold: Float) -> MLXArray {
        let logProbabilities = log(clip(predictions, min: threshold))
        let logComplement = log(clip(Float(1) - predictions, min: threshold))
        let complementSum = broadcast(logComplement.sum(axis: 2, keepDims: true), to: predictions.shape)
        return logProbabilities - logComplement + complementSum - Float(log(0.5))
    }

    /// Non-speech, and overlapped speech once a speaker has enough clean frames, cannot enter the cache.
    private static func disableLowScores(_ predictions: MLXArray, _ scores: MLXArray, minPositive: Int) -> MLXArray {
        let isSpeech = predictions .> 0.5
        var scores = which(isSpeech, scores, MLXArray(-Float.infinity))
        let isPositive = scores .> 0
        let positiveCount = isPositive.asType(.float32).sum(axis: 1, keepDims: true)
        let hasEnough = positiveCount .>= Float(minPositive)
        scores = which((.!isPositive) .&& isSpeech .&& hasEnough, MLXArray(-Float.infinity), scores)
        return scores
    }

    /// Boost each speaker's top `count` frames so every speaker keeps some representation.
    private static func boostTopK(_ scores: MLXArray, count: Int, scale: Float) -> MLXArray {
        guard count > 0 else { return scores }
        let frames = scores.dim(1)
        let k = min(count, frames)
        let boost = Float(-Double(scale) * log(0.5))
        var columns: [MLXArray] = []
        for speaker in 0 ..< scores.dim(2) {
            let flat = scores[0..., 0..., speaker]
            let top = argPartition(-flat, kth: k - 1, axis: 1)[0..., ..<k]
            let isFinite = flat .> -Float.infinity
            let mask = putAlong(MLXArray.zeros(like: flat), top, values: MLXArray.ones(top.shape, dtype: .float32), axis: 1)
            columns.append(flat + mask * boost * isFinite.asType(.float32))
        }
        return stacked(columns, axis: -1)
    }
}
