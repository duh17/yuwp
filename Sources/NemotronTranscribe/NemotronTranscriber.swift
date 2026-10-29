// Nemotron 3.5 Transcribe — prompt, greedy generation and the batch-role API.
//
// Follows mlx-audio's nemotron_transcribe.py (MIT) and NVIDIA's model card for
// prompts, the `nemotron3p5` chat format and the generation-loop guardrail.

import Foundation
import MLX
import MLXRandom
import NativeASR
import Tokenizers

public final class NemotronTranscriber: BatchASRTranscriber, @unchecked Sendable {
    /// NVIDIA's recommended verbatim ASR instruction (model card, Prompt Guide). Its
    /// language clause is "as spoken", or the requested language by name. Naming
    /// it reduces, but does not end, Nemotron's habit of translating some
    /// Mandarin clips into English (benchmarks/fixtures/subtitle-multilingual).
    static func verbatimPrompt(language: String?) -> String {
        "Audio transcription. Language: \(languageName(language) ?? "as spoken"). Wording: verbatim, including "
            + "fillers and repetitions. Formatting: punctuation and capitalization. Output: transcript only."
    }

    /// English name of a request language ("zh", "Chinese", "ja-JP"), nil for none or auto.
    static func languageName(_ language: String?) -> String? {
        guard let code = normalizeLanguageCode(language), code != "auto" else { return nil }
        let base = code.split(separator: "-").first.map(String.init) ?? code
        return Locale(identifier: "en").localizedString(forLanguageCode: base)
    }
    static let contextPrompt = "Transcribe with punctuation and capitalization."
    static let speakerPrompt = "Transcribe this audio with punctuation and capitalization. Include all "
        + "spoken words and verbal fillers. Write numbers in their standard written form. "
        + "Put speaker tags <spk:0> <spk:1> <spk:2> <spk:3> <spk:4> <spk:5> <spk:6> <spk:7> on the transcription."
    /// Prefill window, as in mlx-audio's `prefill_step_size`.
    static let prefillStep = 512

    public let descriptor: ASRModelDescriptor
    private let config: NemotronTranscribeConfig
    private let perception: NemotronPerception
    private let language: NemotronHLanguageModel
    private let tokenizer: any Tokenizer
    private let audioTokenID: Int
    /// Loaded when the checkpoint has the `ctc_timestamp/` sidecar.
    private let timestampHead: NemotronTimestampHead?

    private init(
        descriptor: ASRModelDescriptor,
        config: NemotronTranscribeConfig,
        perception: NemotronPerception,
        language: NemotronHLanguageModel,
        tokenizer: any Tokenizer,
        timestampHead: NemotronTimestampHead?
    ) throws {
        self.descriptor = descriptor
        self.config = config
        self.perception = perception
        self.language = language
        self.tokenizer = tokenizer
        self.timestampHead = timestampHead
        let ids = tokenizer.encode(text: config.audioLocatorTag, addSpecialTokens: false)
        guard ids.count == 1 else {
            throw NemotronTranscribeError.tokenizer("\(config.audioLocatorTag) must be a single token")
        }
        audioTokenID = ids[0]
    }

    public static func load(_ descriptor: ASRModelDescriptor) throws -> NemotronTranscriber {
        let directory = descriptor.directory
        fputs("[Nemotron] Loading model from \(directory.path)...\n", stderr)
        let started = Date()
        let config = try NemotronTranscribeConfig.load(from: directory)
        let tokenizer = try loadTokenizer(directory)
        let weights = try NemotronWeights(
            directory: directory, groupSize: config.quantizationGroupSize, bits: config.quantizationBits
        )
        let perception = try NemotronPerception(config: config, weights: weights)
        let language = try NemotronHLanguageModel(config: config.language, weights: weights)
        eval(weights.all)
        var timestampHead: NemotronTimestampHead?
        if descriptor.hasTimestampHead {
            let head = directory.appendingPathComponent(ASRModelDescriptor.timestampHeadDirectory)
            timestampHead = try NemotronTimestampHead(directory: head, tokenizer: try loadTokenizer(head))
        }
        fputs("[Nemotron] Model loaded in \(String(format: "%.1f", Date().timeIntervalSince(started)))s"
            + (timestampHead == nil ? "" : " with its CTC timestamp head") + "\n", stderr)
        return try NemotronTranscriber(
            descriptor: descriptor, config: config, perception: perception, language: language, tokenizer: tokenizer,
            timestampHead: timestampHead
        )
    }

    static func loadTokenizer(_ directory: URL) throws -> any Tokenizer {
        final class Box: @unchecked Sendable { var result: Result<any Tokenizer, Error>? }
        let box = Box()
        let done = DispatchSemaphore(value: 0)
        Task.detached {
            do { box.result = .success(try await AutoTokenizer.from(modelFolder: directory)) }
            catch { box.result = .failure(error) }
            done.signal()
        }
        done.wait()
        guard let result = box.result else { throw NemotronTranscribeError.tokenizer("load did not finish") }
        return try result.get()
    }

    public func warmup() throws {
        let started = Date()
        let noise = (0 ..< ASRAudio.sampleRate * 2).map { _ in Float.random(in: -0.01 ... 0.01) }
        _ = try transcribe(audio: noise, request: BatchASRRequest(), maxTokens: 8)
        MLX.Memory.clearCache()
        fputs("[Nemotron] Warmup complete in \(String(format: "%.1f", Date().timeIntervalSince(started)))s\n", stderr)
    }

    // MARK: - Transcription

    public func transcribe(audio: [Float], request: BatchASRRequest) throws -> TranscriptionResult {
        try transcribe(audio: audio, request: request, maxTokens: nil)
    }

    func transcribe(audio: [Float], request: BatchASRRequest, maxTokens: Int?) throws -> TranscriptionResult {
        let started = Date()
        let duration = Double(audio.count) / Double(ASRAudio.sampleRate)
        let resultLanguage: String?
        if case .translate(let target) = request.task { resultLanguage = target } else { resultLanguage = request.language }
        guard audio.count >= config.mel.hopLength * config.asrEncoder.subsampling else {
            return TranscriptionResult(text: "", language: resultLanguage, audioDuration: duration, processingTime: 0)
        }
        let text = transcript(
            audioEmbeddings: perception.encode(MLXArray(audio)).embeddings, request: request,
            maxTokens: maxTokens ?? Self.tokenBudget(duration: duration)
        )
        return TranscriptionResult(
            text: text, language: resultLanguage, audioDuration: duration,
            processingTime: Date().timeIntervalSince(started)
        )
    }

    private func transcript(audioEmbeddings: MLXArray, request: BatchASRRequest, maxTokens: Int) -> String {
        let tokens = generate(
            audioEmbeddings: audioEmbeddings,
            prompt: Self.userPrompt(for: request),
            maxTokens: maxTokens,
            temperature: request.temperature
        )
        return Self.cleanupGenerationLoops(
            tokenizer.decode(tokens: tokens, skipSpecialTokens: false)
        ).trimmingCharacters(in: .whitespacesAndNewlines)
    }

    // MARK: - Native timestamps

    public func timedTranscription(
        audio: [Float], request: BatchASRRequest, transcript supplied: String?
    ) throws -> TimedTranscription {
        guard let timestampHead else { throw BatchASRError.noNativeTimestamps(family: descriptor.family) }
        guard request.task == .transcribe else { throw BatchASRError.unsupportedTask(family: descriptor.family) }
        let started = Date()
        let duration = Double(audio.count) / Double(ASRAudio.sampleRate)
        func result(_ text: String) -> TranscriptionResult {
            TranscriptionResult(
                text: text, language: request.language, audioDuration: duration,
                processingTime: Date().timeIntervalSince(started)
            )
        }
        guard audio.count >= config.mel.hopLength * config.asrEncoder.subsampling else {
            return TimedTranscription(result: result(supplied ?? ""), items: [])
        }
        let encoded = perception.encode(MLXArray(audio))
        let text = supplied?.trimmingCharacters(in: .whitespacesAndNewlines)
            ?? transcript(audioEmbeddings: encoded.embeddings, request: request,
                          maxTokens: Self.tokenBudget(duration: duration))
        let items = NemotronWordTimestamps(head: timestampHead, fusion: config.fusion)
            .items(transcript: text, encoded: encoded, duration: duration)
        return TimedTranscription(result: result(text), items: items)
    }

    /// Room for dense speech and speaker tags; a looping decode stops here.
    static func tokenBudget(duration: Double) -> Int {
        min(16_384, Int((duration * 20).rounded(.up)) + 128)
    }

    static func userPrompt(for request: BatchASRRequest) -> String {
        switch request.task {
        case .translate(let target):
            return "Please translate the given speech to \(target)."
        case .speakerLabels:
            return speakerPrompt
        case .transcribe:
            let terms = request.vocabularyHints
                .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                .filter { !$0.isEmpty }
            let context = request.systemContext?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            if terms.isEmpty, context.isEmpty { return verbatimPrompt(language: request.language) }
            var prompt = contextPrompt
            if !terms.isEmpty { prompt += " Context terms: \(terms.joined(separator: ", "))." }
            if !context.isEmpty { prompt += " \(context)" }
            return prompt
        }
    }

    /// `nemotron3p5` chat turns, each tokenized on its own without BOS; empty
    /// system turn as in mlx-audio; thinking off.
    private func promptTokens(userPrompt: String) -> [Int] {
        let turns = [
            "<|im_start|>system\n<|im_end|>\n",
            "<|im_start|>user\n\(userPrompt) \(config.audioLocatorTag)<|im_end|>\n",
            "<|im_start|>assistant\n<think></think>",
        ]
        return turns.flatMap { tokenizer.encode(text: $0, addSpecialTokens: false) }
    }

    /// Prompt embeddings with the audio placeholder replaced by the perception output: (length, hidden).
    private func inputEmbeddings(audioEmbeddings: MLXArray, userPrompt: String) -> MLXArray {
        let ids = promptTokens(userPrompt: userPrompt)
        let index = ids.firstIndex(of: audioTokenID) ?? ids.count
        let audioCount = audioEmbeddings.dim(1)
        let expanded = Array(ids[..<index]) + Array(repeating: config.padTokenID, count: audioCount)
            + Array(ids[(index + 1)...])
        let embedded = language.embed(MLXArray(expanded.map(Int32.init))[.newAxis, 0...])
        let embeddings = concatenated([
            embedded[0..., ..<index],
            audioEmbeddings.asType(embedded.dtype),
            embedded[0..., (index + audioCount)...],
        ], axis: 1)
        eval(embeddings)
        return embeddings[0]
    }

    // MARK: - Generation

    private func generate(audioEmbeddings: MLXArray, prompt: String, maxTokens: Int, temperature: Float) -> [Int] {
        let embeddings = inputEmbeddings(audioEmbeddings: audioEmbeddings, userPrompt: prompt)
        let (logprobs, cache) = prefill(embeddings)
        return decode(
            first: sample(logprobs, temperature: temperature), cache: cache, maxTokens: maxTokens, temperature: temperature
        )
    }

    /// Prefill in mlx-audio's windows: all but the last token in 512-token steps,
    /// then the remainder yields the first token's log-probabilities.
    private func prefill(_ embeddings: MLXArray) -> (MLXArray, NemotronHCache) {
        let cache = language.makeCache()
        let total = embeddings.dim(0)
        var processed = 0
        while total - processed > 1 {
            let count = min(Self.prefillStep, total - processed - 1)
            _ = language.hiddenStates(embeddings[processed ..< (processed + count)][.newAxis], cache: cache)
            eval(cache.state)
            processed += count
            MLX.Memory.clearCache()
        }
        let hidden = language.hiddenStates(embeddings[processed...][.newAxis], cache: cache)
        return (logProbabilities(hidden), cache)
    }

    private func decode(first: MLXArray, cache: NemotronHCache, maxTokens: Int, temperature: Float) -> [Int] {
        var token = first
        asyncEval(token)
        var generated: [Int] = []
        while generated.count < maxTokens {
            let next = step(token, cache: cache, temperature: temperature)
            asyncEval(next)
            let id = token.item(Int.self)
            if config.eosTokenIDs.contains(id) { break }
            generated.append(id)
            if generated.count % 256 == 0 { MLX.Memory.clearCache() }
            token = next
        }
        return generated
    }

    private func step(_ token: MLXArray, cache: NemotronHCache, temperature: Float) -> MLXArray {
        let hidden = language.hiddenStates(language.embed(token.reshaped(1, 1)), cache: cache)
        return sample(logProbabilities(hidden), temperature: temperature)
    }

    /// Last position's log-probabilities, as mlx-audio's sampler sees them: (1, vocab).
    private func logProbabilities(_ hidden: MLXArray) -> MLXArray {
        let logits = language.logits(hidden)[0..., -1, 0...]
        return logits - logSumExp(logits, keepDims: true)
    }

    private func sample(_ logprobs: MLXArray, temperature: Float) -> MLXArray {
        if temperature <= 0 {
            return argMax(logprobs, axis: -1)
        }
        return MLXRandom.categorical(logprobs * (1 / temperature))
    }

    // MARK: - Generation-loop guardrail

    private static let characterRun = try? NSRegularExpression(pattern: "(.)\\1{20,}", options: .dotMatchesLineSeparators)
    private static let blockRun = try? NSRegularExpression(pattern: "(.{1,4096}?)\\1{19,}", options: .dotMatchesLineSeparators)

    /// NVIDIA's recommended cleanup, applied once to the decoded output: a
    /// character repeated 21+ times, then a 1–4096-character block repeated
    /// 20+ times, collapse to one copy.
    static func cleanupGenerationLoops(_ text: String) -> String {
        var text = text
        for regex in [characterRun, blockRun].compactMap({ $0 }) {
            text = regex.stringByReplacingMatches(
                in: text, range: NSRange(text.startIndex..., in: text), withTemplate: "$1"
            )
        }
        return text
    }
}
