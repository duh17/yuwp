// Cohere Transcribe 2 — live session by re-decoding a bounded window.
//
// The encoder has no cache, so one live step is one full pass over the last
// `windowSec` seconds: log-mel, 48-layer FastConformer, cross-attention state,
// prompt prefill and a greedy decode of the window's transcript. Decoder KV and
// committed text cannot be reused across steps because every new audio frame
// changes every encoder frame it attends to. What keeps the cost bounded is
// trimming the window at the committed boundary (plus `contextSec` of already
// committed audio) and force-committing when it reaches the cap. A pause
// commits nothing, so the cap is enforced on every step and the window re-bases
// on its context tail: a pause costs a cap-sized step, not a pause-sized one.
//
// Measured on this Mac (M3 Ultra, bf16): a 2 s window with 0.8 s of context is
// 64 ms median / 76 ms p99 per 160 ms step on jfk.wav and 78 / 99 ms on
// asr_zh.wav, against the 160 ms cadence (README, "Cohere Transcribe 2
// (experimental live)").

import Foundation
import MLX
import NativeASR

public struct CohereLiveConfig: Sendable {
    /// Audio cap for one decode, in seconds.
    public var windowSec: Double
    /// Already committed audio kept in front of the boundary for context.
    public var contextSec: Double
    /// Audio that accumulates before a step decodes.
    public var stepSec: Double
    /// Newest units agreement never commits immediately.
    public var holdback: Int

    public init(windowSec: Double = 2.0, contextSec: Double = 0.8, stepSec: Double = 0.16, holdback: Int = 1) {
        self.windowSec = windowSec
        self.contextSec = contextSec
        self.stepSec = stepSec
        self.holdback = holdback
    }
}

public final class CohereStreamingSession: LiveTranscriptionSession, @unchecked Sendable {
    private let transcriber: CohereTranscriber
    private let batchTranscriber: (any BatchASRTranscriber)?
    private let config: CohereLiveConfig
    private let language: String?
    private let stepSamples: Int
    private let windowSamples: Int
    private let contextSamples: Int

    /// Every sample of the session, for the stop-time final pass.
    private var audio: [Float] = []
    /// Samples not yet decoded.
    private var pending: [Float] = []
    /// Estimated audio position of the last committed unit.
    private var boundary = 0
    private var windowStart = 0
    private var agreement: CohereTextAgreement
    private var unitsDecided = false
    private var hasSpeech = false
    /// Samples of speech heard and where, so the gate can ask how much speech the
    /// current window holds. Entries before the window are dropped; a window is
    /// at most a cap long, so this stays small.
    private var speechLog: [(start: Int, end: Int, samples: Int)] = []
    private var lastResult: ChunkResult
    private var finalizedText: String?
    private var chunkCount = 0

    public init(
        transcriber: CohereTranscriber,
        batchTranscriber: (any BatchASRTranscriber)? = nil,
        config: CohereLiveConfig = CohereLiveConfig(),
        language: String?
    ) {
        self.transcriber = transcriber
        self.batchTranscriber = batchTranscriber
        self.config = config
        self.language = language
        stepSamples = Int(config.stepSec * 16_000)
        windowSamples = Int(config.windowSec * 16_000)
        contextSamples = Int(config.contextSec * 16_000)
        agreement = CohereTextAgreement(holdback: config.holdback, characterMode: false)
        lastResult = ChunkResult(text: "", isPartial: true)
    }

    public var processedChunkCount: Int { chunkCount }

    /// Audio the last step decoded; the cap test asserts it never exceeds `windowSamples`.
    private(set) var decodedWindowSamples = 0

    public func processChunk(_ audioChunk: [Float], speechHint: SpeechActivityHint?) -> ChunkResult {
        audio.append(contentsOf: audioChunk)
        pending.append(contentsOf: audioChunk)
        chunkCount += 1
        guard pending.count >= stepSamples, pending.count >= 1_600 else { return lastResult }
        pending.removeAll(keepingCapacity: true)
        // Speech evidence: the server's VAD hint when it has one, else energy.
        let start = audio.count - audioChunk.count
        if let hint = speechHint, hint.hasSpeech {
            addSpeech(from: start, to: audio.count, samples: max(audioChunk.count, Int(hint.speechDurationSec * 16_000)))
        } else if Self.rms(audioChunk) >= Self.speechRMS {
            addSpeech(from: start, to: audio.count, samples: audioChunk.count)
        }
        // A whisper of room tone is not speech: the encoder would otherwise
        // transcribe the leading silence into "Yeah." / "Mm-hmm.".
        if !hasSpeech {
            if speechHint?.hasSpeech == true || Self.rms(audioChunk) >= Self.speechRMS {
                hasSpeech = true
            } else {
                if audio.count - windowStart > windowSamples { windowStart = audio.count - windowSamples }
                return lastResult
            }
        }
        lastResult = decodeStep()
        return lastResult
    }

    private static let speechRMS: Float = 0.010
    /// Speech that must sit in the window before agreement may commit anything.
    private static let minimumCommitSpeechSamples = 8_000

    private func addSpeech(from start: Int, to end: Int, samples: Int) {
        guard end > start, samples > 0 else { return }
        speechLog.append((start, end, min(samples, end - start)))
    }

    /// Speech samples inside `range`, prorating the chunks that straddle it.
    private func speech(in range: Range<Int>) -> Int {
        var total = 0
        for entry in speechLog {
            let overlap = min(entry.end, range.upperBound) - max(entry.start, range.lowerBound)
            guard overlap > 0 else { continue }
            total += Int(Double(entry.samples) * Double(overlap) / Double(entry.end - entry.start))
        }
        return total
    }

    private static func rms(_ audio: [Float]) -> Float {
        guard !audio.isEmpty else { return 0 }
        var sum: Float = 0
        for sample in audio { sum += sample * sample }
        return (sum / Float(audio.count)).squareRoot()
    }

    /// One full pass over the current window, then commit what agreement allows.
    private func decodeStep() -> ChunkResult {
        let end = audio.count
        // One step never covers more than the cap: a longer window no longer fits
        // one Cohere chunk, and it already costs well past the 160 ms cadence.
        if end - windowStart > windowSamples { windowStart = end - windowSamples }
        decodedWindowSamples = end - windowStart
        let started = Date()
        let atCap = end - windowStart >= windowSamples
        let (features, validFrames) = transcriber.frontEnd.features(Array(audio[windowStart ..< end]))
        eval(features)

        let encode0 = Date()
        let (hidden, encodedFrames) = transcriber.encode(features: features, validFrames: validFrames)
        eval(hidden)
        let encodeMs = Date().timeIntervalSince(encode0) * 1000

        let (tokens, prefillMs, tokenMs) = transcriber.decodeTokens(
            hidden: hidden, encodedFrames: encodedFrames, language: language, maxNewTokens: nil)
        let hypothesis = transcriber.decodeText(tokens)
        if !unitsDecided, !hypothesis.isEmpty {
            // Chinese and Japanese have no word separators: agree on characters.
            agreement = CohereTextAgreement(
                holdback: config.holdback,
                characterMode: CohereTextAgreement.usesCharacters(language: language, sample: hypothesis)
            )
            unitsDecided = true
        }
        let units = CohereTextAgreement.units(hypothesis, characterMode: agreement.characterMode)
        let before = agreement.committedUnitCount
        // A short window's first decode is often a plausible-sounding guess
        // ("Hey.") that a second decode repeats. Nothing commits until the window
        // holds half a second of speech; until then the text is a preview.
        let enoughSpeech = speech(in: windowStart ..< end) >= Self.minimumCommitSpeechSamples
        agreement.apply(hypothesis, forced: atCap, commits: enoughSpeech)
        let added = agreement.committedUnitCount - before

        // Words are spread over the window, so the committed units bound the
        // boundary that the next window trims to.
        if !units.isEmpty, agreement.lastOverlap + added > 0 {
            let span = end - windowStart
            let reached = windowStart
                + Int(Double(span) * Double(agreement.lastOverlap + added) / Double(units.count))
            boundary = max(boundary, min(end, reached))
        }
        let nextWindowStart = max(0, min(boundary - contextSamples, end - contextSamples))
        // Forward only: after the cap re-based the window past a stale boundary,
        // moving back would undo that trim.
        if nextWindowStart > windowStart {
            windowStart = nextWindowStart
        }
        // A pause decodes without committing, so the boundary stops moving and
        // the window would grow a step at a time. Re-base on the context tail so
        // the next steps start with room under the cap.
        if end - windowStart >= windowSamples {
            windowStart = max(windowStart, end - max(contextSamples, stepSamples))
        }
        // Only speech inside the window is ever asked for again.
        speechLog.removeAll { $0.end <= windowStart }

        return ChunkResult(
            text: finalText(),
            isPartial: true,
            batchCorrected: false,
            encodeMs: encodeMs,
            prefillMs: prefillMs,
            decodeMs: tokenMs,
            totalMs: Date().timeIntervalSince(started) * 1000
        )
    }

    public func committedSegmentText() -> String { agreement.committedText }

    public func activeSegmentText() -> String { agreement.activeTail }

    public func finalText() -> String {
        if let finalizedText { return finalizedText }
        let committed = agreement.committedText
        let active = agreement.activeTail
        if active.isEmpty { return committed }
        if committed.isEmpty { return active }
        return committed + (agreement.characterMode ? "" : " ") + active
    }

    public func finalize() -> String {
        finishOnStop(pendingAudio: [], speechHint: nil).text
    }

    public func finishOnStop(pendingAudio: [Float], speechHint: SpeechActivityHint?) -> StopFinishResult {
        audio.append(contentsOf: pendingAudio)
        // The stop pass is the batch role's full-audio decode; without one
        // (`--disable-batch-retranscribe`) the live transcript stands.
        var batchText: String?
        var attempted = false
        if let batchTranscriber, !audio.isEmpty {
            attempted = true
            batchText = try? batchTranscriber.transcribe(
                audio: audio, request: BatchASRRequest(language: language)
            ).text
        }
        let text = batchText ?? finalText()
        finalizedText = text
        return StopFinishResult(
            text: text,
            skippedProvisionalDecode: false,
            usedFallbackDecode: attempted && batchText == nil,
            pendingSampleCount: pendingAudio.count,
            sessionSampleCount: audio.count
        )
    }
}
