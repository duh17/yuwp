// Cohere Transcribe 2 — prompt, greedy decoding and the batch-role API.
//
// The decoder prompt is the processor's template
// `▁<|startofcontext|><|startoftranscript|><|pnc|><|verbatim|><|<lang>|>`, built
// from the checkpoint's own tokenizer. `<|unklang|>` lets the model detect the
// language. Decoding is greedy and stops at `<|endoftext|>`; the prompt is not
// part of the output. Audio longer than 35 s is split at quiet points, as the
// reference feature extractor does, so a long file is never silently truncated.

import Foundation
import MLX
import NativeASR
import Tokenizers

public final class CohereTranscriber: BatchASRTranscriber, @unchecked Sendable {
    /// The 14 languages the checkpoint serves (`processor_config.json`).
    static let languages: Set<String> = [
        "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
    ]
    /// Chinese and Japanese are written without spaces, which decides how the
    /// chunks of a long audio are joined.
    static let noSpaceLanguages: Set<String> = ["ja", "zh"]
    /// The processor's prompt template, up to the transcript mode and language slots.
    static let promptStart = ["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>"]
    /// generation_config.json's `max_length`: the prompt plus the transcript.
    static let maxSequenceLength = 512

    public let descriptor: ASRModelDescriptor
    let config: CohereTranscribeConfig
    private let encoder: CohereEncoder
    let decoder: CohereDecoder
    private let tokenizer: any Tokenizer
    let frontEnd = CohereAudioFrontEnd()
    private let promptIDs: CoherePromptIDs
    /// The word timing heads, when the checkpoint ships them and the alignment
    /// tokenizer. `time` works on any window `encode(features:validFrames:timing:)`
    /// returns, with times from the window's start.
    let timer: CohereWordTimer?
    /// Argmax masks built so far, one per set of suppressed scripts. Touched only
    /// under the caller's inference lock, like every decode.
    private var suppressionMasks: [CohereSuppressedScripts: MLXArray] = [:]

    /// The checkpoint's verbatim transcript style; the batch API never asks for
    /// the reference's `clean` variant (a prompt id this port does not build).
    private struct CoherePromptIDs {
        let verbatim: Int
        let unknownLanguage: Int
        let languages: [String: Int]
        let start: [Int]

        func tokens(language: String?) -> [Int] {
            start + [verbatim, language.flatMap { languages[$0] } ?? unknownLanguage]
        }
    }

    private init(
        descriptor: ASRModelDescriptor,
        config: CohereTranscribeConfig,
        encoder: CohereEncoder,
        decoder: CohereDecoder,
        tokenizer: any Tokenizer,
        promptIDs: CoherePromptIDs,
        timer: CohereWordTimer?
    ) {
        self.descriptor = descriptor
        self.config = config
        self.encoder = encoder
        self.decoder = decoder
        self.tokenizer = tokenizer
        self.promptIDs = promptIDs
        self.timer = timer
    }

    // MARK: - Loading

    public static func load(_ descriptor: ASRModelDescriptor) throws -> CohereTranscriber {
        let directory = descriptor.directory
        fputs("[Cohere] Loading model from \(directory.path)...\n", stderr)
        let started = Date()
        let config = try CohereTranscribeConfig.load(from: directory)
        let tokenizer = try ASRTokenizerLoader.load(from: directory)
        // `hasTimestampHead`: the config declares the heads and the alignment
        // tokenizer ships with them.
        let alignmentHead = descriptor.hasTimestampHead ? config.alignmentHead : nil
        // The checkpoint's arrays load lazily and the weights object is released
        // before the graph's tensors are evaluated, so a tensor built from others
        // (stacked projections, folded scales) does not keep its sources resident.
        let (encoder, decoder, timer) = try {
            let weights = try CohereWeights(directory: directory, alignmentHeads: alignmentHead != nil)
            let encoder = try CohereEncoder(config: config.encoder, weights: weights)
            let decoder = try CohereDecoder(
                config: config.decoder, weights: weights, quantization: CohereDecoderQuantization.choice())
            let timer = try alignmentHead.map { head in
                try CohereWordTimer(
                    heads: CohereAlignmentHeads(config: head, weights: weights),
                    tokenizer: tokenizer,
                    alignmentTokenizer: ASRTokenizerLoader.load(
                        from: directory.appendingPathComponent(ASRModelDescriptor.cohereAlignmentTokenizerDirectory)
                    ),
                    parameters: .load(from: directory)
                )
            }
            try weights.validate()
            return (encoder, decoder, timer)
        }()
        let promptIDs = try promptIDs(config: config, tokenizer: tokenizer)
        // Evaluate what the graph holds, not the raw safetensors arrays: the
        // transposed convolutions and folded BatchNorm parameters are lazy until
        // then, while the unused featurizer tensors need no evaluation at all.
        eval(encoder.tensors + decoder.tensors + (timer?.heads.tensors ?? []))
        MLX.Memory.clearCache()
        fputs("[Cohere] Model loaded in \(String(format: "%.1f", Date().timeIntervalSince(started)))s\n", stderr)
        return CohereTranscriber(
            descriptor: descriptor, config: config, encoder: encoder, decoder: decoder, tokenizer: tokenizer,
            promptIDs: promptIDs, timer: timer
        )
    }

    /// The prompt's six ids: the `▁` decoder start, then the template's tokens from
    /// the checkpoint's own tokenizer (one id each, or the checkpoint is unusable).
    private static func promptIDs(
        config: CohereTranscribeConfig, tokenizer: any Tokenizer
    ) throws -> CoherePromptIDs {
        func id(_ token: String) throws -> Int {
            guard let value = tokenizer.convertTokenToId(token) else {
                throw CohereTranscribeError.unusableTokenizer("\(token) is not a single token")
            }
            return value
        }
        var start: [Int] = []
        for token in promptStart {
            start.append(try id(token))
        }
        var languageIDs: [String: Int] = [:]
        for language in languages {
            languageIDs[language] = try id("<|\(language)|>")
        }
        let promptIDs = CoherePromptIDs(
            verbatim: try id("<|verbatim|>"),
            unknownLanguage: try id("<|unklang|>"),
            languages: languageIDs,
            start: start
        )
        guard start.first == config.decoder.decoderStartTokenID else {
            throw CohereTranscribeError.unusableTokenizer(
                "\(promptStart[0]) is token \(start.first ?? -1), the config's decoder start is "
                    + "\(config.decoder.decoderStartTokenID)"
            )
        }
        return promptIDs
    }

    // MARK: - Warmup

    public func warmup() throws {
        let started = Date()
        // Two seconds of quiet noise: enough to run the encoder, a few decoder steps.
        let noise = (0 ..< CohereAudioFrontEnd.sampleRate * 2).map { _ in Float.random(in: -0.001 ... 0.001) }
        _ = try transcribe(audio: noise, request: BatchASRRequest(language: "en"), maxNewTokens: 4)
        MLX.Memory.clearCache()
        fputs("[Cohere] Warmup complete in \(String(format: "%.1f", Date().timeIntervalSince(started)))s\n", stderr)
    }

    // MARK: - Transcription

    public func transcribe(audio: [Float], request: BatchASRRequest) throws -> TranscriptionResult {
        try transcribe(audio: audio, request: request, maxNewTokens: nil)
    }

    /// A batch pass whose greedy decode never writes the `suppressing` scripts.
    public func transcribe(
        audio: [Float], request: BatchASRRequest, suppressing: CohereSuppressedScripts
    ) throws -> TranscriptionResult {
        try transcribe(audio: audio, request: request, maxNewTokens: nil, suppressing: suppressing)
    }

    func transcribe(
        audio: [Float], request: BatchASRRequest, maxNewTokens: Int?, suppressing: CohereSuppressedScripts = []
    ) throws -> TranscriptionResult {
        guard request.task == .transcribe else { throw BatchASRError.unsupportedTask(family: descriptor.family) }
        let started = Date()
        let duration = Double(audio.count) / Double(CohereAudioFrontEnd.sampleRate)
        let language = Self.promptLanguage(request.language)
        func result(_ text: String) -> TranscriptionResult {
            TranscriptionResult(
                text: text, language: request.language, audioDuration: duration,
                processingTime: Date().timeIntervalSince(started)
            )
        }
        guard audio.count >= CohereAudioFrontEnd.hopLength else { return result("") }

        var texts: [String] = []
        for range in CohereAudioFrontEnd.chunkRanges(audio) {
            let ids = try transcribeTokens(
                audio: Array(audio[range]), language: language, maxNewTokens: maxNewTokens, suppressing: suppressing
            )
            texts.append(
                tokenizer.decode(tokens: ids, skipSpecialTokens: true)
                    .trimmingCharacters(in: .whitespacesAndNewlines)
            )
            MLX.Memory.clearCache()
        }
        return result(Self.join(texts, language: language))
    }

    // MARK: - Native word timestamps

    /// Words timed by the checkpoint's own heads (`nativeTimestamps`): one encoder
    /// pass per 35 s chunk feeds the decoder, when no transcript is given, and
    /// both heads; each chunk's words are shifted by the chunks before it.
    public func timedTranscription(
        audio: [Float], request: BatchASRRequest, transcript supplied: String?
    ) throws -> TimedTranscription {
        let started = Date()
        let (text, _, words) = try wordTimings(audio: audio, request: request, transcript: supplied)
        let items = words.map {
            ForcedAlignItem(text: $0.text, startTime: $0.start, endTime: $0.end)
        }
        let result = TranscriptionResult(
            text: text, language: request.language,
            audioDuration: Double(audio.count) / Double(CohereAudioFrontEnd.sampleRate),
            processingTime: Date().timeIntervalSince(started)
        )
        return TimedTranscription(result: result, items: items)
    }

    /// The transcript, each chunk's timing as the processor's, and the words
    /// with all of the transcript's text (`CohereWordTimer.time`), in seconds
    /// from the start of `audio` (internal: the parity test reads the
    /// processor's timing, CTC-only times too). A
    /// supplied transcript is aligned as given when the audio is one chunk;
    /// over longer audio it is split across the chunks in proportion to their
    /// length, as the subtitle pipeline splits supplied text. This is a
    /// deliberate deviation from the official `_align_text_across_chunks`
    /// (documented in the README).
    func wordTimings(
        audio: [Float], request: BatchASRRequest, transcript supplied: String?
    ) throws -> (text: String, timings: [CohereWordTimer.Timing], words: [CohereWordTimer.Word]) {
        guard let timer else { throw BatchASRError.noNativeTimestamps(family: descriptor.family) }
        guard request.task == .transcribe else { throw BatchASRError.unsupportedTask(family: descriptor.family) }
        let language = Self.promptLanguage(request.language)
        let suppliedText = supplied?.trimmed()
        guard audio.count >= CohereAudioFrontEnd.hopLength else { return (suppliedText ?? "", [], []) }

        let ranges = CohereAudioFrontEnd.chunkRanges(audio)
        let suppliedParts = suppliedText.map { text in
            ranges.count == 1 ? [text] : splitTextProportionally(
                text, chunkDurations: ranges.map { Double($0.count) / Double(CohereAudioFrontEnd.sampleRate) })
        }
        var texts: [String] = []
        var timings: [CohereWordTimer.Timing] = []
        var words: [CohereWordTimer.Word] = []
        var offset = 0.0
        for (index, range) in ranges.enumerated() {
            let (features, validFrames) = frontEnd.features(Array(audio[range]))
            guard validFrames > 0 else { continue }
            let encoded = encode(features: features, validFrames: validFrames, timing: true)
            let text = suppliedParts?[index] ?? decodeText(decodeTokens(
                hidden: encoded.hidden, encodedFrames: encoded.validFrames, language: language, maxNewTokens: nil
            ).tokens)
            texts.append(text)
            if let window = encoded.timing {
                let timed = timer.time(text, language: language, window: window)
                timings.append(timed.timing.offset(by: offset))
                words += timed.words.map { $0.offset(by: offset) }
            }
            // A chunk's words are shifted by the valid spectrogram frames before it.
            offset += Double(validFrames) * CohereWordTimer.hopSeconds
            MLX.Memory.clearCache()
        }
        return (suppliedText ?? Self.join(texts, language: language), timings, words)
    }

    /// The prompt language: one of the checkpoint's 14 codes, or nil to let the
    /// model detect it.
    static func promptLanguage(_ language: String?) -> String? {
        guard let normalized = normalizeLanguageCode(language)?.lowercased(),
              let code = normalized.split(separator: "-").first.map(String.init),
              languages.contains(code)
        else { return nil }
        return code
    }

    /// Join the transcripts of a long audio's chunks: without a space for Chinese
    /// and Japanese (and for a detected language whose text is mostly CJK/kana),
    /// with one otherwise.
    static func join(_ texts: [String], language: String?) -> String {
        let nonEmpty = texts.filter { !$0.isEmpty }
        guard let first = nonEmpty.first else { return "" }
        guard nonEmpty.count > 1 else { return first }
        let joined = ([first.trimmedEnd()] + nonEmpty.dropFirst().map { $0.trimmed() }).joined()
        if let language { return noSpaceLanguages.contains(language) ? joined : spaced(nonEmpty) }
        return isMostlyChineseOrJapanese(joined) ? joined : spaced(nonEmpty)
    }

    private static func spaced(_ texts: [String]) -> String {
        guard let first = texts.first else { return "" }
        return ([first.trimmedEnd()] + texts.dropFirst().map { $0.trimmed() }).joined(separator: " ")
    }

    static func isMostlyChineseOrJapanese(_ text: String) -> Bool {
        var letters = 0
        var cjk = 0
        for scalar in text.unicodeScalars where isLetter(scalar) {
            letters += 1
            if isChineseOrJapanese(scalar) { cjk += 1 }
        }
        return 2 * cjk > letters
    }

    /// The Unicode letter categories: `Lu`, `Ll`, `Lt`, `Lm`, `Lo`. Unlike
    /// `CharacterSet.letters`, this excludes combining marks.
    private static func isLetter(_ scalar: Unicode.Scalar) -> Bool {
        switch scalar.properties.generalCategory {
        case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter, .otherLetter:
            return true
        default:
            return false
        }
    }

    private static func isChineseOrJapanese(_ scalar: Unicode.Scalar) -> Bool {
        switch scalar.value {
        case 0x4E00 ... 0x9FFF, 0x3400 ... 0x4DBF, 0x20000 ... 0x2A6DF, 0x2A700 ... 0x2B73F,
             0x2B740 ... 0x2B81F, 0x2B820 ... 0x2CEAF, 0xF900 ... 0xFAFF, 0x2F800 ... 0x2FA1F,
             0x3040 ... 0x30FF, 0x31F0 ... 0x31FF, 0xFF66 ... 0xFF9F:
            return true
        default:
            return false
        }
    }

    /// The decoder prompt for a request language (exposed for tests).
    func promptTokenIDs(language: String?) -> [Int] {
        promptIDs.tokens(language: Self.promptLanguage(language))
    }

    // MARK: - One chunk

    /// The encoder pass for one chunk of audio: its last hidden state and how many
    /// frames the audio really has.
    func encode(_ audio: [Float]) -> (hidden: MLXArray, validFrames: Int) {
        let (features, validFrames) = frontEnd.features(audio)
        let encoded = encode(features: features, validFrames: validFrames)
        return (encoded.hidden, encoded.validFrames)
    }

    /// The encoder pass for features the caller already computed (a live step
    /// reuses its own front end so it can time the phases). With `timing`, it
    /// also keeps what the word timer reads, when the checkpoint has the heads.
    func encode(
        features: MLXArray, validFrames: Int, timing: Bool = false
    ) -> (hidden: MLXArray, validFrames: Int, timing: CohereWordTimer.Window?) {
        guard validFrames > 0, features.dim(0) > 0 else {
            return (MLXArray.zeros([1, 0, config.encoder.hiddenSize]), 0, nil)
        }
        let input = features.asType(encoder.weightDType)
        guard timing, timer != nil, let head = config.alignmentHead else {
            let (hidden, encodedFrames) = encoder(input, validFrames: validFrames)
            return (hidden, encodedFrames, nil)
        }
        let encoded = encoder.encode(
            input, validFrames: validFrames, capturing: [head.wordTimestampLayer, head.wordBoundaryLayer]
        )
        let window = encoded.blocks[head.wordTimestampLayer].flatMap { timingHidden in
            encoded.blocks[head.wordBoundaryLayer].map {
                CohereWordTimer.Window(
                    timingHidden: timingHidden, boundaryHidden: $0, features: input, validFrames: validFrames)
            }
        }
        return (encoded.hidden, encoded.validFrames, window)
    }

    /// Greedy token ids for one chunk of audio (at most 35 s).
    func transcribeTokens(
        audio: [Float], language: String?, maxNewTokens: Int?, suppressing: CohereSuppressedScripts = []
    ) throws -> [Int] {
        let (hidden, encodedFrames) = encode(audio)
        return decodeTokens(
            hidden: hidden, encodedFrames: encodedFrames, language: language, maxNewTokens: maxNewTokens,
            suppressing: suppressing
        ).tokens
    }

    /// The argmax mask for `scripts`, built from the vocabulary on first use; nil when
    /// nothing is suppressed. Special tokens (`<|…|>`) are never suppressed.
    func suppressionMask(_ scripts: CohereSuppressedScripts) -> MLXArray? {
        guard !scripts.isEmpty else { return nil }
        if let mask = suppressionMasks[scripts] { return mask }
        let ids = (0 ..< decoder.vocabularySize).filter { id in
            guard let piece = tokenizer.convertIdToToken(id), !piece.hasPrefix("<|") else { return false }
            return scripts.suppresses(piece)
        }
        let mask = decoder.suppressionMask(ids)
        eval(mask)
        suppressionMasks[scripts] = mask
        return mask
    }

    /// Cross-attention state, prompt prefill and the greedy loop over an encoded
    /// utterance, with the prefill and token-loop clocks a live step reports.
    /// `stopOnRepetition` cuts a decoder loop short; the live path asks for it, the
    /// batch pass keeps its previous greedy behaviour.
    func decodeTokens(
        hidden: MLXArray, encodedFrames: Int, language: String?, maxNewTokens: Int?,
        stopOnRepetition: Bool = false, suppressing: CohereSuppressedScripts = []
    ) -> (tokens: [Int], prefillMs: Double, decodeMs: Double) {
        guard encodedFrames > 0, hidden.dim(1) > 0 else { return ([], 0, 0) }
        let cross = decoder.crossState(encoderHidden: hidden, validFrames: encodedFrames)

        // The batch pass normalizes the request language the same way: `Chinese`,
        // `ja-JP` and `EN` all have to reach their prompt token, not `<|unklang|>`.
        let prompt = promptTokenIDs(language: language)
        let limit = min(maxNewTokens ?? Self.maxSequenceLength, max(0, decoder.maxSequenceLength - prompt.count))
        let decoded = greedyDecode(
            cross: cross, prompt: prompt, limit: limit, lookahead: Self.decodeLookahead,
            stopOnRepetition: stopOnRepetition, suppressed: suppressionMask(suppressing)
        )
        return (decoded.tokens, decoded.prefillMs, decoded.decodeMs)
    }

    /// Decoder steps the GPU runs ahead of the host's end-of-text check.
    public static let decodeLookahead = 4

    struct GreedyDecode {
        var tokens: [Int] = []
        var prefillMs = 0.0
        var decodeMs = 0.0
        /// Decoder steps run after the prompt, those queued past the end included.
        var steps = 0
    }

    /// Greedy ids after `prompt`, at most `limit`. Each step's token is chosen on
    /// the GPU and feeds the next step's embedding without a host round trip;
    /// steps are queued with `asyncEval`, and the host reads each token
    /// `lookahead` steps behind the newest, so only the end-of-text check waits.
    /// The steps queued past the end are wasted work.
    func greedyDecode(
        cross: CohereDecoder.CrossState, prompt: [Int], limit: Int, lookahead: Int, stopOnRepetition: Bool,
        suppressed: MLXArray? = nil
    ) -> GreedyDecode {
        var result = GreedyDecode()
        guard limit > 0 else { return result }
        var cache = decoder.makeCache()
        let prefillStart = Date()
        var next = decoder.prefill(prompt.map(Int32.init), cache: &cache, cross: cross, suppressed: suppressed)
        eval(next)
        result.prefillMs = Date().timeIntervalSince(prefillStart) * 1000

        let decodeStart = Date()
        // Device tokens not yet read, oldest first; `produced` counts every token chosen.
        var pending = [next]
        var produced = 1
        while !pending.isEmpty {
            while pending.count <= lookahead, produced < limit {
                next = decoder.step(next, cache: &cache, cross: cross, suppressed: suppressed)
                asyncEval(next)
                pending.append(next)
                produced += 1
                result.steps += 1
            }
            let token = CohereDecoder.tokenID(pending.removeFirst().item(UInt32.self))
            if token == config.decoder.eosTokenID { break }
            result.tokens.append(token)
            if stopOnRepetition, Self.isRepeating(result.tokens) { break }
        }
        result.decodeMs = Date().timeIntervalSince(decodeStart) * 1000
        return result
    }

    /// A greedy decoder on noise can fall into an N-gram cycle. Detect one from
    /// the generated ids: the same short phrase repeated four times.
    static func isRepeating(_ tokens: [Int], cycle: Int = 4, repeats: Int = 4) -> Bool {
        let span = cycle * repeats
        guard tokens.count >= span else { return false }
        let tail = Array(tokens.suffix(span))
        let phrase = Array(tail[0 ..< cycle])
        for start in stride(from: cycle, to: span, by: cycle) where Array(tail[start ..< start + cycle]) != phrase {
            return false
        }
        return true
    }

    /// The transcript of `tokens`, as the app shows it.
    func decodeText(_ tokens: [Int]) -> String {
        tokenizer.decode(tokens: tokens, skipSpecialTokens: true)
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

extension CohereTranscriber: LiveASRModel {
    /// A live session re-encodes a bounded window each step. It is reachable
    /// only with the family's experimental opt-in (see `loadLiveTranscriber`).
    public func makeLiveSession(
        config: StreamConfig,
        language: String?,
        vocabularyHints: [String],
        systemContext: String?,
        batchTranscriber: (any BatchASRTranscriber)?
    ) -> any LiveTranscriptionSession {
        CohereStreamingSession(
            transcriber: self,
            batchTranscriber: batchTranscriber,
            config: CohereLiveConfig(stepSec: config.chunkSec), language: language
        )
    }

    /// A live session on this already-loaded model for one realtime item that asked for
    /// it. Live steps and the stop pass (on this model, unless `finalPass` is false)
    /// never write `suppressing`.
    public func makeLiveSession(
        config: StreamConfig, language: String?, suppressing: CohereSuppressedScripts, finalPass: Bool
    ) -> any LiveTranscriptionSession {
        CohereStreamingSession(
            transcriber: self,
            batchTranscriber: finalPass ? self : nil,
            config: CohereLiveConfig(stepSec: config.chunkSec), language: language,
            suppressing: suppressing
        )
    }
}

private extension String {
    func trimmed() -> String { trimmingCharacters(in: .whitespacesAndNewlines) }

    func trimmedEnd() -> String {
        var text = self
        while let last = text.last, last.isWhitespace { text.removeLast() }
        return text
    }
}
