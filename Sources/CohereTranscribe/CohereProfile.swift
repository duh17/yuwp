// Cohere Transcribe 2 — where one chunk's time goes, for speed work (`cohere-bench profile`).
//
// Runs the batch path of one chunk (at most 35 s) with an evaluation barrier
// after every phase, so each phase's clock holds only its own work: graph
// building on the CPU (`…BuildMs`) apart from the wait for the result
// (`…EvalMs`, MLX's command encoding plus the GPU). The barriers stop phases
// from overlapping, so the sum is a little above an unbarriered `transcribe`.
// It then decodes the same chunk again with the next token chosen on the GPU
// and steps queued ahead (`lookahead…`), which measures what dropping the
// per-token host sync is worth before any kernel work.

import Foundation
import MLX

public struct CohereChunkProfile: Codable, Sendable {
    public var audioSeconds = 0.0
    public var melFrames = 0
    public var encoderFrames = 0
    public var promptTokens = 0
    public var tokens = 0
    /// Host waits (`eval`, `item`, `asArray`) in the barriered pass. The product
    /// path has the same per-token waits but one fewer barrier per phase.
    public var syncs = 0
    public var melBuildMs = 0.0
    public var melEvalMs = 0.0
    public var encoderBuildMs = 0.0
    public var encoderEvalMs = 0.0
    public var crossBuildMs = 0.0
    public var crossEvalMs = 0.0
    public var prefillBuildMs = 0.0
    public var prefillEvalMs = 0.0
    /// Summed over the generated tokens: building each step's graph, and the
    /// `argMax(…).item` wait that ends each step (plus the final EOS step).
    public var decodeBuildMs = 0.0
    public var decodeSyncMs = 0.0
    public var detokenizeMs = 0.0
    /// The calling thread's CPU time within `encoderEvalMs`, `decodeSyncMs` and
    /// `decodeBuildMs`: MLX encodes Metal commands on this thread, so CPU time
    /// close to the wall time means the host, not the GPU, sets the pace.
    public var encoderEvalThreadCPUMs = 0.0
    public var decodeSyncThreadCPUMs = 0.0
    public var decodeBuildThreadCPUMs = 0.0
    /// The word timer on this chunk (`timing`), both heads and the CPU alignment.
    public var timingHeadsMs: Double?
    public var totalMs: Double {
        melBuildMs + melEvalMs + encoderBuildMs + encoderEvalMs + crossBuildMs + crossEvalMs + prefillBuildMs
            + prefillEvalMs + decodeBuildMs + decodeSyncMs + detokenizeMs + (timingHeadsMs ?? 0)
    }

    /// Primitives in one decoder step's graph and in the encoder's, by name.
    public var decoderStepPrimitives: [String: Int] = [:]
    public var encoderPrimitives: [String: Int] = [:]

    /// The same decode with the next token chosen on the GPU (`argMax` stays an
    /// array), each step queued with `asyncEval`, and the host reading a token
    /// only `lookahead` steps behind the newest queued one.
    public var lookahead = 0
    public var lookaheadDecodeMs = 0.0
    /// CPU time building the step graphs and in `asyncEval`, within `lookaheadDecodeMs`.
    public var lookaheadHostMs = 0.0
    /// The calling thread's CPU time over the whole lookahead decode.
    public var lookaheadThreadCPUMs = 0.0
    public var lookaheadSteps = 0
    public var lookaheadSyncs = 0
    public var lookaheadTokensMatch = false
}

extension CohereTranscriber {
    /// Profile one chunk of `audio` (at most 35 s) as the batch path decodes it.
    public func profile(audio: [Float], language: String?, timing: Bool, lookahead: Int = 8) -> CohereChunkProfile {
        precondition(CohereAudioFrontEnd.chunkRanges(audio).count == 1, "profile one chunk (at most 35 s)")
        let language = Self.promptLanguage(language)
        var profile = CohereChunkProfile()
        profile.audioSeconds = Double(audio.count) / Double(CohereAudioFrontEnd.sampleRate)
        var clock = DispatchTime.now().uptimeNanoseconds
        var cpuClock = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID)
        /// This thread's CPU time over the last lap: near the lap's wall time
        /// when the host is the limit, near zero when it sleeps on the GPU.
        var lapCPUMs = 0.0
        func lap() -> Double {
            let now = DispatchTime.now().uptimeNanoseconds
            let cpu = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID)
            defer { clock = now; cpuClock = cpu }
            lapCPUMs = Double(cpu - cpuClock) / 1e6
            return Double(now - clock) / 1e6
        }

        _ = lap()
        let (features, validFrames) = frontEnd.features(audio)
        profile.melBuildMs = lap()
        eval(features)
        profile.melEvalMs = lap()
        profile.syncs += 1
        profile.melFrames = validFrames

        let encoded = encode(features: features, validFrames: validFrames, timing: timing)
        profile.encoderBuildMs = lap()
        profile.encoderPrimitives = Self.primitives([encoded.hidden])
        _ = lap()
        var encoderOutputs = [encoded.hidden]
        if let window = encoded.timing { encoderOutputs += [window.timingHidden, window.boundaryHidden] }
        eval(encoderOutputs)
        profile.encoderEvalMs = lap()
        profile.encoderEvalThreadCPUMs = lapCPUMs
        profile.syncs += 1
        profile.encoderFrames = encoded.validFrames

        let cross = decoder.crossState(encoderHidden: encoded.hidden, validFrames: encoded.validFrames)
        profile.crossBuildMs = lap()
        eval(cross.keys + cross.values + [cross.mask])
        profile.crossEvalMs = lap()
        profile.syncs += 1

        let prompt = promptTokenIDs(language: language)
        profile.promptTokens = prompt.count
        let limit = min(
            Self.maxSequenceLength - prompt.count, config.decoder.maxPositionEmbeddings - prompt.count
        )
        var cache = CohereDecoderCache(layers: config.decoder.layers)
        var logits = decoder(inputIDs: prompt.map(Int32.init), cachedTokens: 0, cache: &cache, cross: cross)
        profile.prefillBuildMs = lap()
        eval(logits)
        profile.prefillEvalMs = lap()
        profile.syncs += 1

        var generated: [Int] = []
        var cached = prompt.count
        while generated.count < limit {
            let next = argMax(logits, axis: -1).item(Int.self)
            profile.decodeSyncMs += lap()
            profile.decodeSyncThreadCPUMs += lapCPUMs
            profile.syncs += 1
            if next == config.decoder.eosTokenID { break }
            generated.append(next)
            guard generated.count < limit else { break }
            logits = decoder(inputIDs: [Int32(next)], cachedTokens: cached, cache: &cache, cross: cross)
            profile.decodeBuildMs += lap()
            profile.decodeBuildThreadCPUMs += lapCPUMs
            if generated.count == 1 {
                profile.decoderStepPrimitives = Self.primitives([logits])
                _ = lap()
            }
            cached += 1
        }
        profile.tokens = generated.count

        let text = decodeText(generated)
        profile.detokenizeMs = lap()

        if let window = encoded.timing, let timer {
            _ = timer.time(text, language: language, window: window)
            profile.timingHeadsMs = lap()
            profile.syncs += 1
        }

        let pipelined = lookaheadDecode(cross: cross, prompt: prompt, limit: limit, lookahead: lookahead)
        profile.lookahead = lookahead
        profile.lookaheadDecodeMs = pipelined.ms
        profile.lookaheadHostMs = pipelined.hostMs
        profile.lookaheadThreadCPUMs = pipelined.cpuMs
        profile.lookaheadSteps = pipelined.steps
        profile.lookaheadSyncs = pipelined.syncs
        profile.lookaheadTokensMatch = pipelined.tokens == generated
        MLX.Memory.clearCache()
        return profile
    }

    /// Greedy decode from the prompt with no per-token host wait: each step's
    /// token is `argMax` on the GPU and feeds the next step's embedding lookup
    /// lazily; the host checks for EOS `lookahead` steps behind. Steps queued
    /// past EOS are wasted work, as in cohere-metal.
    private func lookaheadDecode(
        cross: CohereDecoder.CrossState, prompt: [Int], limit: Int, lookahead: Int
    ) -> (tokens: [Int], ms: Double, hostMs: Double, cpuMs: Double, steps: Int, syncs: Int) {
        let start = DispatchTime.now().uptimeNanoseconds
        let cpuStart = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID)
        var hostNs: UInt64 = 0
        var cache = CohereDecoderCache(layers: config.decoder.layers)
        var mark = DispatchTime.now().uptimeNanoseconds
        let logits = decoder(inputIDs: MLXArray(prompt.map(Int32.init)), cachedTokens: 0, cache: &cache, cross: cross)
        var next = argMax(logits, axis: -1).asType(.int32)
        asyncEval(next)
        hostNs += DispatchTime.now().uptimeNanoseconds - mark
        var queued: [MLXArray] = [next]
        var tokens: [Int] = []
        var syncs = 0
        var cached = prompt.count
        var finished = false
        while !finished {
            // Read the oldest queued token once `lookahead` steps are in flight.
            while queued.count > tokens.count + lookahead || (queued.count >= limit && queued.count > tokens.count) {
                let token = queued[tokens.count].item(Int.self)
                syncs += 1
                if token == config.decoder.eosTokenID { finished = true; break }
                tokens.append(token)
                if tokens.count >= limit { finished = true; break }
            }
            if finished || queued.count >= limit { continue }
            mark = DispatchTime.now().uptimeNanoseconds
            let stepLogits = decoder(inputIDs: next.reshaped(1), cachedTokens: cached, cache: &cache, cross: cross)
            next = argMax(stepLogits, axis: -1).asType(.int32)
            asyncEval(next)
            hostNs += DispatchTime.now().uptimeNanoseconds - mark
            queued.append(next)
            cached += 1
        }
        let ms = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6
        let cpuMs = Double(clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - cpuStart) / 1e6
        return (tokens, ms, Double(hostNs) / 1e6, cpuMs, queued.count, syncs)
    }

    /// Primitive names in the unevaluated graph that produces `outputs`.
    static func primitives(_ outputs: [MLXArray]) -> [String: Int] {
        var counts: [String: Int] = [:]
        for line in exportToDot(outputs).split(separator: "\n") where line.contains("shape=rectangle") {
            guard let open = line.range(of: "label =\""),
                  let close = line[open.upperBound...].firstIndex(of: "\"")
            else { continue }
            counts[String(line[open.upperBound ..< close]), default: 0] += 1
        }
        return counts
    }
}
