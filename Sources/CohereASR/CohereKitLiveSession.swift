// One live dictation take on CohereKit's `CohereLiveSession`, behind the server's
// synchronous `LiveTranscriptionSession` surface.
//
// The live text is CohereKit's, with its defaults: the RMS speech gate, the Silero pause
// rule with a batch pass over each finished pause segment, the whole-window CTC blank veto,
// kana/Hangul suppression from the take's language candidates, and the stop that decodes
// the audio no step saw. The stop-time final pass is the server's batch role over the whole
// take. How a take ends follows Oppi (`CohereTakeEnd`).

import CohereKit
import Foundation
import NativeASR

@available(macOS 26, *)
final class CohereKitLiveSession: LiveTranscriptionSession, @unchecked Sendable {
    private let session: CohereLiveSession
    private let take: TakeAudio
    private let language: String?
    private let vocabularyHints: [String]
    private let batchTranscriber: (any BatchASRTranscriber)?

    private var committed = ""
    private var active = ""
    private var shown = ""
    private var words: [LiveWord] = []
    private var finalizedText: String?
    private var chunkCount = 0
    /// Drops a repeated last-step result's pause pass, which reports the same step index.
    private var pausePassGate = CoherePausePassGate()
    /// What the server's VAD said about the take: nil without hints, else whether any
    /// chunk held speech.
    private var hintedSpeech: Bool?

    init(
        model: CohereKitTranscriber,
        language: String?,
        candidates: [String],
        vocabularyHints: [String] = [],
        batchTranscriber: (any BatchASRTranscriber)?,
        pausePass: Bool
    ) {
        let take = TakeAudio()
        self.take = take
        session = CohereLiveSession(
            engine: model.engine,
            config: CohereLiveConfig(),
            language: language,
            mode: CohereKitTranscriber.mode,
            suppressedScripts: CohereSuppressedScripts(allowing: candidates),
            wordTimer: model.engine.liveWordTimer,
            voiceActivity: model.voiceActivity?.makeStream(),
            pauseAudio: pausePass ? { @Sendable start, end in take.samples(start ..< end) } : nil,
            bias: nil
        )
        self.language = language
        self.vocabularyHints = vocabularyHints
        self.batchTranscriber = batchTranscriber
    }

    var processedChunkCount: Int { chunkCount }
    var committedWords: [LiveWord] { words }

    func processChunk(_ audioChunk: [Float], speechHint: SpeechActivityHint?) -> ChunkResult {
        chunkCount += 1
        take.append(audioChunk)
        record(speechHint)
        let session = self.session
        do {
            let (step, timed) = try blockingAwait {
                let step = try await session.processChunk(audioChunk)
                return (step, await session.committedWords)
            }
            committed = step.committedText
            active = step.activeText
            shown = step.fullText
            if timed.count != words.count {
                words = timed.map { LiveWord(word: $0.text, start: $0.start, end: $0.end) }
            }
            let pausePass = step.pausePass.flatMap {
                pausePassGate.take(
                    stepIndex: step.stepIndex,
                    liveText: $0.liveText,
                    revisedText: $0.revisedText,
                    characterStart: $0.startOffset,
                    characterSettledPrefix: $0.settledPrefixLength,
                    durationMs: $0.durationMs
                )
            }
            return ChunkResult(
                text: shown, isPartial: true, totalMs: step.stepWallSeconds * 1_000,
                pausePass: pausePass
            )
        } catch {
            fputs("[Cohere] live step failed; keeping the live text: \(error.localizedDescription)\n", stderr)
            return ChunkResult(text: shown, isPartial: true)
        }
    }

    func committedSegmentText() -> String { finalizedText ?? committed }
    func activeSegmentText() -> String { finalizedText == nil ? active : "" }
    func finalText() -> String { finalizedText ?? shown }

    func finalize() -> String {
        finishOnStop(pendingAudio: [], speechHint: nil).text
    }

    func finishOnStop(pendingAudio: [Float], speechHint: SpeechActivityHint?) -> StopFinishResult {
        if let finalizedText {
            return StopFinishResult(
                text: finalizedText, skippedProvisionalDecode: true, usedFallbackDecode: false,
                pendingSampleCount: 0, sessionSampleCount: take.count, stopPassAdopted: false
            )
        }
        if !pendingAudio.isEmpty {
            take.append(pendingAudio)
            record(speechHint)
            session.enqueueAudio(pendingAudio)
        }
        let session = self.session
        var liveText = shown
        var decodes = 0
        if hintedSpeech != false {
            do {
                let stopped = try blockingAwait { try await session.finishOnStop() }
                liveText = stopped.text
                decodes = stopped.metrics.decodeCount
            } catch {
                fputs("[Cohere] live stop failed; keeping the live text: \(error.localizedDescription)\n", stderr)
            }
        }

        // A take is speech when the server's VAD heard some, or (without VAD) when CohereKit's
        // gate let a step decode. A separate final model runs only on speech; the live model's
        // own pass runs on any take with audio. Neither suppresses kana or Hangul: the
        // whole-take pass is the check on a take in a language the live candidates missed.
        let heardSpeech = hintedSpeech ?? (decodes > 0)
        let separateStopModel = (batchTranscriber as? StopPassBatchRole)?.runsSeparateStopModel == true
        let audio = take.all()
        var stopPass: (() throws -> String)?
        if let batchTranscriber, !audio.isEmpty, heardSpeech || !separateStopModel {
            let request = BatchASRRequest(language: language, vocabularyHints: vocabularyHints)
            stopPass = { try batchTranscriber.transcribe(audio: audio, request: request).text }
        }
        let end = CohereTakeEnd.resolve(hintedSpeech: hintedSpeech, liveText: liveText, stopPass: stopPass)
        finalizedText = end.text
        return StopFinishResult(
            text: end.text,
            skippedProvisionalDecode: false,
            usedFallbackDecode: end.passFailed,
            pendingSampleCount: pendingAudio.count,
            sessionSampleCount: audio.count,
            stopPassAdopted: end.passAdopted
        )
    }

    private func record(_ hint: SpeechActivityHint?) {
        guard let hint else { return }
        hintedSpeech = (hintedSpeech ?? false) || hint.hasSpeech
    }
}

/// Surfaces each CohereKit step's pause pass once. A processChunk call that makes
/// no new step repeats the last step result with the same step index.
struct CoherePausePassGate {
    private var lastStepIndex = -1

    mutating func take(
        stepIndex: Int,
        liveText: String,
        revisedText: String,
        characterStart: Int,
        characterSettledPrefix: Int,
        durationMs: Double
    ) -> LivePausePass? {
        guard stepIndex != lastStepIndex else { return nil }
        lastStepIndex = stepIndex
        return LivePausePass(
            liveText: liveText,
            revisedText: revisedText,
            characterStart: characterStart,
            characterSettledPrefix: characterSettledPrefix,
            durationMs: durationMs
        )
    }
}

/// How a Cohere live take ends, as in Oppi: a take the server's VAD heard no speech in ends
/// empty without a stop pass, so noise phantoms CohereKit showed live do not stay. Otherwise a
/// stop pass that returns gives the final text, even when it is empty; the live text stands
/// only when there is no pass or it fails.
enum CohereTakeEnd {
    struct Result: Equatable {
        let text: String
        let passAdopted: Bool
        let passFailed: Bool
    }

    static func resolve(hintedSpeech: Bool?, liveText: String, stopPass: (() throws -> String)?) -> Result {
        if hintedSpeech == false { return Result(text: "", passAdopted: false, passFailed: false) }
        guard let stopPass else { return Result(text: liveText, passAdopted: false, passFailed: false) }
        do {
            let text = StablePrefixCommitter.stripMeta(try stopPass()).trimmingCharacters(in: .whitespacesAndNewlines)
            return Result(text: text, passAdopted: true, passFailed: false)
        } catch {
            fputs("[Cohere] stop pass failed; keeping the live text: \(error.localizedDescription)\n", stderr)
            return Result(text: liveText, passAdopted: false, passFailed: true)
        }
    }
}

/// The take's audio from its first sample: the stop pass reads all of it, and a pause pass
/// reads a finished segment by session sample index from CohereKit's executor.
private final class TakeAudio: @unchecked Sendable {
    private let lock = NSLock()
    private var samples: [Float] = []

    var count: Int { lock.withLock { samples.count } }

    func append(_ chunk: [Float]) {
        lock.withLock { samples.append(contentsOf: chunk) }
    }

    func all() -> [Float] {
        lock.withLock { samples }
    }

    func samples(_ range: Range<Int>) -> [Float]? {
        lock.withLock {
            let lower = max(0, range.lowerBound)
            let upper = min(samples.count, range.upperBound)
            return upper > lower ? Array(samples[lower ..< upper]) : nil
        }
    }
}
