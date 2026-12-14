// Cohere Transcribe 2 — live session by re-decoding a bounded window.
//
// The encoder has no cache, so one live step is one full pass over the last
// `windowSec` seconds: log-mel, the FastConformer, cross-attention state,
// prompt prefill and a greedy decode of the window's transcript. Decoder KV and
// committed text cannot be reused across steps because every new audio frame
// changes every encoder frame it attends to. What keeps the cost bounded is
// trimming the window at the committed boundary (plus `contextSec` of already
// committed audio) and force-committing when it reaches the cap. The boundary is
// where the checkpoint's word timing heads place the end of the committed text
// in the window; the same timing gives every committed word its time and keeps
// a forced commit to the window's new text. A checkpoint without the heads has
// no boundary: its window drains at the cap. A pause commits nothing, so the cap
// is enforced on every step and the window re-bases on its context tail; once
// the window holds no speech, the step decodes nothing at all. A session that
// names its languages (`suppressing`) decodes without the scripts none of them
// writes, in live steps and in a stop pass on this same model.
//
// Step latency against the 160 ms cadence is measured in the README, "Cohere
// Transcribe 2 (experimental live)".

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
    /// Scripts live steps never write, nor the stop pass when it runs on `transcriber`.
    private let suppressing: CohereSuppressedScripts
    private let stepSamples: Int
    private let windowSamples: Int
    private let contextSamples: Int
    /// Generated-token cap for one live decode (the cap test observes it).
    let maxNewTokens: Int

    /// Every sample of the session, for the stop-time final pass.
    private var audio: [Float] = []
    /// Samples not yet decoded.
    private var pending: [Float] = []
    /// Audio position where the committed text ends, from the timing heads.
    private var boundary = 0
    /// The middle of the last committed word (inside a token the commit split, of
    /// its last committed character), in seconds: a unit a later window starts
    /// before it is committed text. The heads place a word's edges a frame or
    /// two differently in another window; half a word is the margin.
    private var committedMiddle = 0.0
    /// The committed words with their times: per word, or per decoder token for
    /// Chinese and Japanese, as the timing heads split text. Text the heads do
    /// not time (punctuation, a token an earlier commit split) has no entry.
    public private(set) var committedWords: [LiveWord] = []
    /// Comparable characters (`comparableCount`) of the committed text, and how
    /// many of them lie before the end of the last timed word: the session-wide
    /// positions that place each window's words against what is committed.
    private var committedPosition = 0
    private var timedPosition = 0
    private var windowStart = 0
    private var agreement: CohereTextAgreement
    private var unitsDecided = false
    private var hasSpeech = false
    /// Samples of speech heard and where, so the gate can ask how much speech the
    /// current window holds. Entries before the window are dropped; a window is
    /// at most a cap long, so this stays small.
    private var speechLog: [(start: Int, end: Int, samples: Int)] = []
    private var lastResult: ChunkResult
    /// Whether the last decode had enough speech to commit. A held-back word is
    /// real text; a preview from a short window is a guess.
    private var lastStepCommitted = false
    private var finalizedText: String?
    private var chunkCount = 0
    /// Tokens the last live decode generated; never more than `maxNewTokens`.
    private(set) var lastDecodedTokenCount = 0
    /// Full passes the session ran, so a pause's skipped steps are observable.
    private(set) var decodeCount = 0

    public init(
        transcriber: CohereTranscriber,
        batchTranscriber: (any BatchASRTranscriber)? = nil,
        config: CohereLiveConfig = CohereLiveConfig(),
        language: String?,
        suppressing: CohereSuppressedScripts = []
    ) {
        self.transcriber = transcriber
        self.batchTranscriber = batchTranscriber
        self.config = config
        self.language = language
        self.suppressing = suppressing
        stepSamples = Int(config.stepSec * 16_000)
        windowSamples = Int(config.windowSec * 16_000)
        contextSamples = Int(config.contextSec * 16_000)
        // A window holds at most a few seconds of speech: anything past this many
        // generated tokens is a decoder loop, and a loop on a noisy window would
        // hold inferenceLock for ten times the step cadence.
        maxNewTokens = max(32, Int(config.windowSec * 32))
        // An explicit language decides the script now; an unhinted session keeps
        // its first commit-eligible window's hypothesis (see `decodeStep`).
        if let characters = CohereTextAgreement.charactersForLanguage(language) {
            agreement = CohereTextAgreement(holdback: config.holdback, characterMode: characters)
            unitsDecided = true
        } else {
            agreement = CohereTextAgreement(holdback: config.holdback, characterMode: false)
        }
        lastResult = ChunkResult(text: "", isPartial: true)
    }

    public var processedChunkCount: Int { chunkCount }

    /// Audio the last step decoded; the cap test asserts it never exceeds `windowSamples`.
    private(set) var decodedWindowSamples = 0

    public func processChunk(_ audioChunk: [Float], speechHint: SpeechActivityHint?) -> ChunkResult {
        audio.append(contentsOf: audioChunk)
        pending.append(contentsOf: audioChunk)
        chunkCount += 1
        // Speech evidence for every incoming chunk, not only the one that fills a
        // step: a step covers several chunks and each one is as much audio.
        let start = audio.count - audioChunk.count
        if let hint = speechHint {
            // The server's VAD is authoritative: loud non-speech noise must not
            // override a hint that says there is no speech.
            if hint.hasSpeech {
                addSpeech(from: start, to: audio.count, samples: Int(hint.speechDurationSec * 16_000))
            }
        } else if Self.rms(audioChunk) >= Self.speechRMS {
            addSpeech(from: start, to: audio.count, samples: audioChunk.count)
        }
        guard pending.count >= stepSamples, pending.count >= 1_600 else { return lastResult }
        pending.removeAll(keepingCapacity: true)
        // A whisper of room tone is not speech: the encoder would otherwise
        // transcribe the leading silence into "Yeah." / "Mm-hmm.".
        guard hasSpeech else { return lastResult }
        lastResult = decodeStep()
        return lastResult
    }

    private static let speechRMS: Float = 0.010
    /// Speech that must sit in the window before agreement may commit anything.
    private static let minimumCommitSpeechSamples = 8_000

    private func addSpeech(from start: Int, to end: Int, samples: Int) {
        guard end > start, samples > 0 else { return }
        speechLog.append((start, end, min(samples, end - start)))
        hasSpeech = true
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
        let started = Date()
        let end = audio.count
        // One step never covers more than the cap: a longer window no longer fits
        // one Cohere chunk, and it already costs well past the 160 ms cadence.
        if end - windowStart > windowSamples { windowStart = end - windowSamples }
        guard speech(in: windowStart ..< end) > 0 else {
            // Nothing in this window is speech. Re-decoding room tone costs a full
            // pass and can invent a clause ("Yeah."). A preview that does not reach
            // back to committed text is the guess that must not survive the pause;
            // an anchored tail is the continuation of real speech and stays. The
            // step still reports its own (near-zero) cost, not the last decode's.
            if !lastStepCommitted, !agreement.lastPreviewAnchored { agreement.discardActiveTail() }
            if end - windowStart >= windowSamples {
                windowStart = max(windowStart, end - max(contextSamples, stepSamples))
            }
            speechLog.removeAll { $0.end <= windowStart }
            return ChunkResult(
                text: finalText(), isPartial: true,
                totalMs: Date().timeIntervalSince(started) * 1000
            )
        }
        decodedWindowSamples = end - windowStart
        decodeCount += 1
        let atCap = end - windowStart >= windowSamples
        let decodedStart = windowStart
        let (features, validFrames) = transcriber.frontEnd.features(Array(audio[windowStart ..< end]))
        eval(features)

        let encode0 = Date()
        let encoded = transcriber.encode(features: features, validFrames: validFrames, timing: true)
        eval(encoded.hidden)
        let encodeMs = Date().timeIntervalSince(encode0) * 1000

        let (tokens, prefillMs, tokenMs) = transcriber.decodeTokens(
            hidden: encoded.hidden, encodedFrames: encoded.validFrames, language: language,
            maxNewTokens: maxNewTokens, stopOnRepetition: true, suppressing: suppressing
        )
        lastDecodedTokenCount = tokens.count
        let hypothesis = transcriber.decodeText(tokens)
        // A short window's first decode is often a plausible-sounding guess
        // ("Hey.") that a second decode repeats. Nothing commits until the window
        // holds half a second of speech; until then the text is a preview. An
        // unhinted session also waits for this window to decide its script.
        let enoughSpeech = speech(in: windowStart ..< end) >= Self.minimumCommitSpeechSamples
        if !unitsDecided, enoughSpeech, !hypothesis.isEmpty {
            // Chinese and Japanese have no word separators: agree on characters.
            agreement = CohereTextAgreement(
                holdback: config.holdback,
                characterMode: CohereTextAgreement.usesCharacters(language: language, sample: hypothesis)
            )
            unitsDecided = true
        }
        let units = CohereTextAgreement.units(hypothesis, characterMode: agreement.characterMode)
        let unitStarts = Self.positions(units.map(Self.comparableCount))
        // The hypothesis's words on the session clock, timed at most once a step
        // and only on a step that needs them: one that commits or reaches the cap.
        var timed: TimedSplit?
        var timingRan = false
        func timeHypothesis() -> TimedSplit? {
            guard !timingRan else { return timed }
            timingRan = true
            guard let window = encoded.timing, let timer = transcriber.timer else { return nil }
            let (targets, ends) = timer.targets(
                hypothesis, language: CohereTranscriber.promptLanguage(language), endingAt: Self.comparableCount
            )
            let timing = timer.time(targets, window: window)
                .offset(by: Double(decodedStart) / Double(CohereAudioFrontEnd.sampleRate))
            timed = TimedSplit(targets: targets, ends: ends, words: timing.words, total: unitStarts[units.count])
            return timed
        }
        // At the cap the window is re-based on its tail whatever agreed, and the
        // forced commit decides what survives. Timing keeps it to the window's
        // new text: units the session already committed are skipped when the
        // decode no longer anchors on them, and a held unit is released when the
        // re-based window would cut it (a pause after it: nothing follows to
        // confirm it, and the next window cannot hear it whole).
        var spokenBefore = 0
        var releasingHeld = false
        if atCap, enoughSpeech, !units.isEmpty, let split = timeHypothesis() {
            let times = Self.unitTimes(unitStarts: unitStarts, split: split)
            let sampleRate = Double(CohereAudioFrontEnd.sampleRate)
            spokenBefore = Self.spokenBefore(times, committedMiddle: committedMiddle)
            let rebaseStart = Double(end - max(contextSamples, stepSamples)) / sampleRate
            let held = times.suffix(min(config.holdback, units.count)).first { $0 != nil }
            releasingHeld = held.flatMap { $0.map { $0.start < rebaseStart } } ?? false
        }
        let before = agreement.committedUnitCount
        agreement.apply(
            hypothesis, forced: atCap, commits: enoughSpeech,
            spokenBefore: spokenBefore, releasingHeld: releasingHeld
        )
        lastStepCommitted = enoughSpeech
        let added = agreement.committedUnitCount - before

        if added > 0 {
            // This step committed `units[lastOverlap ..< lastOverlap + added]`.
            let committed = agreement.lastOverlap ..< (agreement.lastOverlap + added)
            let newStart = unitStarts[committed.lowerBound]
            // Session-wide position = position in this hypothesis + shift.
            let shift = committedPosition - newStart
            if let split = timeHypothesis() {
                let placed = Self.placeCommit(
                    unitStarts: unitStarts, committed: committed, split: split, timedFrom: timedPosition - shift
                )
                if let last = placed.last {
                    let sample = Int((last.end * Double(CohereAudioFrontEnd.sampleRate)).rounded())
                    boundary = max(boundary, min(end, sample))
                    committedMiddle = (last.start + last.end) / 2
                }
                committedWords += placed.words.map {
                    LiveWord(word: $0.text, start: $0.start, end: $0.end)
                }
                timedPosition = placed.timedThrough + shift
            }
            committedPosition += unitStarts[committed.upperBound] - newStart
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

    // MARK: - Committed words in the window

    /// A hypothesis as the word timer split and timed it, placed on the
    /// hypothesis's comparable characters (`comparableCount`), where the agreement
    /// units are placed too: each timed word (a target with labels) and its span.
    struct TimedSplit {
        let words: [CohereWordTimer.Word]
        let spans: [Range<Int>]

        /// `ends` is where each target ends; `words` the times of the targets with
        /// labels, in order. Nil when the targets do not cover `total` characters
        /// or the timing missed a word: then neither split can be placed on the other.
        init?(targets: [(word: String, labels: [Int])], ends: [Int], words: [CohereWordTimer.Word], total: Int) {
            guard (ends.last ?? 0) == total, ends.count == targets.count else { return nil }
            let spans = targets.indices.filter { !targets[$0].labels.isEmpty }
                .map { ($0 == 0 ? 0 : ends[$0 - 1]) ..< ends[$0] }
            guard spans.count == words.count else { return nil }
            self.words = words
            self.spans = spans
        }

        /// The time of `position` inside `word`, whose characters share its time evenly.
        func time(at position: Int, in span: Range<Int>, of word: CohereWordTimer.Word) -> Double {
            guard !span.isEmpty else { return word.start }
            return word.start + (word.end - word.start) * Double(position - span.lowerBound) / Double(span.count)
        }
    }

    /// Where this window's committed text ends and which of its timed words are
    /// newly committed. `unitStarts` are the positions of the hypothesis's
    /// agreement units (plus the end), of which this step committed `committed`;
    /// `timedFrom` is the position where committed text no timed word covers
    /// yet starts.
    ///
    /// `last` is the time of the last timed word inside the committed text or,
    /// inside a word the commit splits (a Japanese token whose first characters
    /// committed), of its last committed character; its end is the boundary. A
    /// word is reported once it is committed whole and starts at or after `timedFrom`.
    static func placeCommit(
        unitStarts: [Int], committed: Range<Int>, split: TimedSplit, timedFrom: Int
    ) -> (last: (start: Double, end: Double)?, words: [CohereWordTimer.Word], timedThrough: Int) {
        let committedEnd = unitStarts[committed.upperBound]
        var last: (start: Double, end: Double)?
        var words: [CohereWordTimer.Word] = []
        var timedThrough = timedFrom
        for (span, word) in zip(split.spans, split.words) {
            guard span.upperBound <= committedEnd else {
                if span.lowerBound < committedEnd {
                    last = (split.time(at: committedEnd - 1, in: span, of: word),
                            split.time(at: committedEnd, in: span, of: word))
                }
                break
            }
            last = (word.start, word.end)
            if span.lowerBound >= timedFrom {
                words.append(word)
                timedThrough = span.upperBound
            }
        }
        return (last, words, timedThrough)
    }

    /// Each unit's start and end, nil for a unit with no comparable characters
    /// or one outside every timed word. A Chinese or Japanese character inside a
    /// token takes its share of the token's time.
    /// The leading units timing places before the middle of the last committed
    /// word: the already committed context a decode that no longer anchors
    /// repeats. An untimed unit (one the alignment tokenizer has no labels for)
    /// ends the run, so new text is never skipped as spoken.
    static func spokenBefore(_ times: [(start: Double, end: Double)?], committedMiddle: Double) -> Int {
        times.prefix { $0.map { $0.start < committedMiddle } ?? false }.count
    }

    static func unitTimes(unitStarts: [Int], split: TimedSplit) -> [(start: Double, end: Double)?] {
        var times: [(start: Double, end: Double)?] = []
        times.reserveCapacity(unitStarts.count - 1)
        var word = 0
        for unit in 0 ..< (unitStarts.count - 1) {
            let start = unitStarts[unit]
            let end = unitStarts[unit + 1]
            while word < split.spans.count, split.spans[word].upperBound <= start { word += 1 }
            guard end > start, word < split.spans.count, split.spans[word].lowerBound <= start else {
                times.append(nil)
                continue
            }
            // The unit ends in the last word that holds its last character.
            var last = word
            while last + 1 < split.spans.count, split.spans[last + 1].lowerBound < end { last += 1 }
            times.append((
                split.time(at: start, in: split.spans[word], of: split.words[word]),
                split.time(at: min(end, split.spans[last].upperBound), in: split.spans[last], of: split.words[last])
            ))
        }
        return times
    }

    /// Letters, marks and digits after NFKC and lowercasing: what the decoder's
    /// text and the timer's split of it both keep, whatever their spacing and
    /// punctuation.
    static func comparableCount(_ text: String) -> Int {
        text.precomposedStringWithCompatibilityMapping.lowercased().unicodeScalars
            .reduce(0) { CharacterSet.alphanumerics.contains($1) ? $0 + 1 : $0 }
    }

    /// Running start positions of consecutive spans, plus the total.
    static func positions(_ counts: [Int]) -> [Int] {
        var starts = [0]
        starts.reserveCapacity(counts.count + 1)
        for count in counts { starts.append(starts[starts.count - 1] + count) }
        return starts
    }

    public func committedSegmentText() -> String { finalizedText ?? agreement.committedText }

    public func activeSegmentText() -> String { finalizedText == nil ? agreement.activeTail : "" }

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
        let previousCount = audio.count
        audio.append(contentsOf: pendingAudio)
        let undecoded = !pending.isEmpty || !pendingAudio.isEmpty
        pending.removeAll(keepingCapacity: true)
        // The stop chunk is speech evidence like any other, whatever its length.
        if let speechHint, speechHint.hasSpeech, !pendingAudio.isEmpty {
            addSpeech(
                from: previousCount, to: audio.count,
                samples: Int(speechHint.speechDurationSec * 16_000)
            )
        }
        // The stop pass is the batch role's full-audio decode; without one
        // (`--disable-batch-retranscribe`) the live transcript stands.
        var batchText: String?
        var attempted = false
        let separateStopModel = (batchTranscriber as? StopPassBatchRole)?.runsSeparateStopModel == true
        // A separate final model runs only on a take with speech, and its text wins
        // only when something is left once its meta is stripped; otherwise the live
        // transcript stands.
        if let batchTranscriber, !audio.isEmpty, hasSpeech || !separateStopModel {
            attempted = true
            let request = BatchASRRequest(language: language)
            batchText = try? (batchTranscriber === transcriber
                ? transcriber.transcribe(audio: audio, request: request, suppressing: suppressing)
                : batchTranscriber.transcribe(audio: audio, request: request)).text
            if separateStopModel {
                batchText = batchText
                    .map { StablePrefixCommitter.stripMeta($0).trimmingCharacters(in: .whitespacesAndNewlines) }
                    .flatMap { $0.isEmpty ? nil : $0 }
            }
        } else if undecoded, hasSpeech {
            // No batch role: decode the audio no step has seen yet, or the tail
            // after the last step is silently dropped.
            lastResult = decodeStep()
        }
        let text = batchText ?? finalText()
        finalizedText = text
        return StopFinishResult(
            text: text,
            skippedProvisionalDecode: false,
            usedFallbackDecode: attempted && batchText == nil,
            pendingSampleCount: pendingAudio.count,
            sessionSampleCount: audio.count,
            stopPassAdopted: batchText != nil
        )
    }
}
