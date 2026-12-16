// Cohere Transcribe 2 (2B and Nano) on CohereKit, the Metal 4 engine from the YuwpKit
// package. One `CohereEngine` per loaded model serves the batch role (file
// transcription, subtitles with the checkpoint's own word timing, the stop-time final
// pass) and the live role (`CohereKitLiveSession` over CohereKit's `CohereLiveSession`).
//
// Every call here is synchronous and runs under the server's inference lock, like MLX
// inference: CohereKit has its own Metal device queue, and the lock keeps its GPU work
// from overlapping MLX's.

import CohereKit
import Foundation
import NativeASR
import YuwpModelCatalog

/// What the server needs from a Cohere model beyond the live-model surface: live
/// sessions for realtime items. Realtime item deltas only append, so these sessions run
/// without CohereKit's pause pass, which rewrites earlier text.
public protocol CohereLiveItemModel: AnyObject {
    /// A realtime item on this live model: `makeLiveSession` without the pause pass.
    func makeRealtimeItemSession(
        language: String?,
        vocabularyHints: [String],
        batchTranscriber: (any BatchASRTranscriber)?
    ) -> any LiveTranscriptionSession

    /// A live session for one realtime item, with no stop pass or pause pass: its final text
    /// is the live text. Live steps never write kana or Hangul unless `languages` (or
    /// `language`) has Japanese or Korean.
    func makeLiveItemSession(language: String?, languages: [String]) -> any LiveTranscriptionSession
}

/// A Cohere model whose GPU weights can be kept resident while another model runs live.
public protocol CohereResidencyRefreshing: AnyObject, Sendable {
    /// Non-blocking and coalesced: asks CohereKit to keep this model's weights in GPU memory.
    func refreshResidency()
}

/// Load a Cohere checkpoint on CohereKit; throws `CohereError.metal4Unsupported` below
/// macOS 26.
public func loadCohereTranscriber(_ descriptor: ASRModelDescriptor) throws -> any LiveASRModel {
    guard CohereRuntime.isSupported, #available(macOS 26, *) else {
        throw CohereError.metal4Unsupported
    }
    return try CohereKitTranscriber.load(descriptor)
}

@available(macOS 26, *)
public final class CohereKitTranscriber: LiveASRModel, CohereLiveItemModel, CohereResidencyRefreshing, @unchecked Sendable {
    /// The transcript style of every Cohere decode here, batch and live: verbatim, as Yuwp's
    /// Cohere transcripts have always been (disfluencies kept).
    static let mode = "verbatim"

    public let descriptor: ASRModelDescriptor
    let engine: any CohereLiveEngine
    private let wordTimer: CohereWordTimer?
    /// Silero VAD v6 for the live pause rule, loaded once; each session gets its own stream.
    let voiceActivity: CohereSileroVAD?
    /// The take language candidates a session without a language of its own may be in:
    /// this Mac's preferred languages (`Locale.preferredLanguages`), as Oppi's app reads the
    /// device's. Japanese or Korean among them keeps kana or Hangul writable live.
    let preferredLanguages: [String]

    init(
        descriptor: ASRModelDescriptor,
        engine: any CohereLiveEngine,
        wordTimer: CohereWordTimer? = nil,
        voiceActivity: CohereSileroVAD? = nil,
        preferredLanguages: [String] = []
    ) {
        self.descriptor = descriptor
        self.engine = engine
        self.wordTimer = wordTimer
        self.voiceActivity = voiceActivity
        self.preferredLanguages = preferredLanguages
    }

    public static func load(
        _ descriptor: ASRModelDescriptor,
        preferredLanguages: [String] = Locale.preferredLanguages
    ) throws -> CohereKitTranscriber {
        // YuwpKit_CohereKit.bundle: Contents/Resources in Yuwp.app, or beside a dev yuwp-asr.
        // Resolved first, so a missing bundle throws before `CohereSileroVAD()` reads it.
        let metallib = try CohereKit.metallibURL()
        let log: @Sendable (String) -> Void = { fputs("[Cohere] \($0)\n", stderr) }
        let packed = try CoherePackedModels.directory(for: descriptor, log: log)
        let started = Date()
        let engine = try blockingAwait { try await CohereEngine(modelDirectory: packed, metallibURL: metallib) }
        let voiceActivity: CohereSileroVAD?
        do {
            voiceActivity = try CohereSileroVAD()
        } catch {
            log("Silero VAD unavailable for the live pause rule: \(error.localizedDescription)")
            voiceActivity = nil
        }
        let resident = try blockingAwait { await engine.residentBytes }
        log(String(
            format: "Loaded \(descriptor.name) on CohereKit in %.1fs (%.2f GB resident, word timer %@, metallib %@)",
            Date().timeIntervalSince(started), Double(resident) / 1e9, engine.wordTimer == nil ? "off" : "on",
            metallib.path
        ))
        return CohereKitTranscriber(
            descriptor: descriptor, engine: engine, wordTimer: engine.wordTimer, voiceActivity: voiceActivity,
            preferredLanguages: preferredLanguages
        )
    }

    public func refreshResidency() {
        engine.refreshResidency()
    }

    // MARK: - Batch role

    public func warmup() throws {
        let started = Date()
        let noise = (0 ..< CohereAudioFrontEnd.sampleRate * 2).map { _ in Float.random(in: -0.001 ... 0.001) }
        _ = try blockingAwait { [engine] in
            try await engine.transcribe(samples: noise, language: "en", mode: Self.mode, suppressing: [], bias: nil)
        }
        fputs(String(format: "[Cohere] Warmup complete in %.1fs\n", Date().timeIntervalSince(started)), stderr)
    }

    /// Decoder dictionary bias for `phrases` with CohereKit's defaults, or `nil`
    /// when there are no usable phrases (bit-identical to unbiased decoding).
    static func bias(for phrases: [String]) -> CohereBias? {
        let bias = CohereBias(phrases: phrases)
        return bias.isActive ? bias : nil
    }

    public func transcribe(audio: [Float], request: BatchASRRequest) throws -> TranscriptionResult {
        guard request.task == .transcribe else { throw BatchASRError.unsupportedTask(family: descriptor.family) }
        let started = Date()
        let language = CohereTokenizer.promptLanguage(request.language)
        let bias = Self.bias(for: request.vocabularyHints)
        let text = try blockingAwait { [engine] in
            try await engine.transcribe(samples: audio, language: language, mode: Self.mode, suppressing: [], bias: bias)
        }
        return TranscriptionResult(
            text: text, language: request.language,
            audioDuration: Double(audio.count) / Double(CohereAudioFrontEnd.sampleRate),
            processingTime: Date().timeIntervalSince(started)
        )
    }

    /// Words timed by the checkpoint's own heads, one decode per 35 s chunk. A supplied
    /// transcript is split across the chunks in proportion to their length and timed as
    /// given; each chunk's words are shifted by where the chunk starts.
    public func timedTranscription(
        audio: [Float], request: BatchASRRequest, transcript supplied: String?
    ) throws -> TimedTranscription {
        guard let timer = wordTimer else { throw BatchASRError.noNativeTimestamps(family: descriptor.family) }
        guard request.task == .transcribe else { throw BatchASRError.unsupportedTask(family: descriptor.family) }
        let started = Date()
        let sampleRate = Double(CohereAudioFrontEnd.sampleRate)
        let language = CohereTokenizer.promptLanguage(request.language)
        let suppliedText = supplied?.trimmingCharacters(in: .whitespacesAndNewlines)
        let bias = suppliedText == nil ? Self.bias(for: request.vocabularyHints) : nil
        let ranges = audio.count >= CohereAudioFrontEnd.hopLength ? CohereAudioFrontEnd.chunkRanges(audio) : []
        let suppliedParts = suppliedText.map { text in
            ranges.count <= 1 ? [text] : splitTextProportionally(
                text, chunkDurations: ranges.map { Double($0.count) / sampleRate }
            )
        }
        var texts: [String] = []
        var items: [ForcedAlignItem] = []
        for (index, range) in ranges.enumerated() {
            let chunk = Array(audio[range])
            let window = try blockingAwait { [engine] in
                try await engine.decodeWindow(
                    samples: chunk, language: language, mode: Self.mode, maxNewTokens: nil,
                    stopOnRepetition: true, captureActivations: true, scoring: false, suppressing: [],
                    bias: bias
                )
            }
            let text = suppliedParts?[index] ?? window.text
            texts.append(text)
            guard let activations = window.activations, !text.isEmpty else { continue }
            let offset = Double(range.lowerBound) / sampleRate
            items += timer.time(text, language: language, window: activations).words.map {
                let word = $0.offset(by: offset)
                return ForcedAlignItem(text: word.text, startTime: word.start, endTime: word.end)
            }
        }
        let text = suppliedText ?? CohereTokenizer.joinChunks(texts, language: language)
        let result = TranscriptionResult(
            text: text, language: request.language,
            audioDuration: Double(audio.count) / sampleRate,
            processingTime: Date().timeIntervalSince(started)
        )
        return TimedTranscription(result: result, items: items)
    }

    // MARK: - Live role

    /// CohereKit's live session with its defaults (Silero pause rule and pause pass, CTC
    /// blank veto, kana/Hangul suppression). The take's language candidates are the
    /// session language, then this Mac's preferred languages. `batchTranscriber` runs the
    /// stop-time final pass over the whole take.
    public func makeLiveSession(
        config: StreamConfig,
        language: String?,
        vocabularyHints: [String],
        systemContext: String?,
        batchTranscriber: (any BatchASRTranscriber)?
    ) -> any LiveTranscriptionSession {
        CohereKitLiveSession(
            model: self, language: language,
            candidates: CohereStretchPlanner.candidates(session: language, preferred: preferredLanguages),
            vocabularyHints: vocabularyHints,
            batchTranscriber: batchTranscriber,
            pausePass: true
        )
    }

    public func makeRealtimeItemSession(
        language: String?,
        vocabularyHints: [String],
        batchTranscriber: (any BatchASRTranscriber)?
    ) -> any LiveTranscriptionSession {
        CohereKitLiveSession(
            model: self, language: language,
            candidates: CohereStretchPlanner.candidates(session: language, preferred: preferredLanguages),
            vocabularyHints: vocabularyHints,
            batchTranscriber: batchTranscriber,
            pausePass: false
        )
    }

    public func makeLiveItemSession(language: String?, languages: [String]) -> any LiveTranscriptionSession {
        CohereKitLiveSession(
            model: self, language: language,
            candidates: CohereStretchPlanner.candidates(session: language, preferred: languages),
            vocabularyHints: [],
            batchTranscriber: nil,
            pausePass: false
        )
    }
}
