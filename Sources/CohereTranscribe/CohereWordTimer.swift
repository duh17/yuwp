// Cohere Transcribe 2 — word timestamps from the model's own heads.
//
// Port of `CohereAsrV2Processor.align_word_timestamps` (transformers, Apache-2.0)
// for one chunk of at most 35 s. The transcript is split into words: at the
// spaces of the decoder tokenizer's normalized text, or, for Chinese and
// Japanese (and unhinted text mostly in Chinese characters or kana), into the
// decoder tokenizer's pieces. Each word is NFKC-normalized, casefolded and
// encoded with the alignment tokenizer into the word timestamp head's CTC
// labels (punctuation has none). The labels are force-aligned on the head's
// 80 ms frames, split in two when the frames are too few; a word runs from its
// first label's start to its last label's end. The word boundary head then
// moves every start and end to the best 10 ms frame near it, or, when no
// placement keeps the words in order, the words keep the CTC times.
//
// The processor drops words without labels (punctuation, or a character the
// alignment tokenizer lacks); the output words carry their text into the next
// timed word, at the same times. A chunk with too few frames for its labels
// has no times at all; its text comes back as one word spanning the chunk.

import Foundation
import MLX
import NativeASR
import Tokenizers

struct CohereWordTimer {
    /// `processor_config.json`'s word timing parameters (the processor's defaults otherwise).
    struct Parameters: Equatable {
        var subsamplingFactor = 8
        var windowFrames = 48
        var penalty = 0.05
        var minDurationFrames = 6
        var wordStartToken = "▁"

        static func load(from directory: URL) -> Parameters {
            var parameters = Parameters()
            guard let data = FileManager.default.contents(
                atPath: directory.appendingPathComponent("processor_config.json").path),
                let root = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
            else { return parameters }
            if let value = root["subsampling_factor"] as? NSNumber { parameters.subsamplingFactor = value.intValue }
            if let value = root["word_boundary_window_frames"] as? NSNumber { parameters.windowFrames = value.intValue }
            if let value = root["word_boundary_penalty"] as? NSNumber { parameters.penalty = value.doubleValue }
            if let value = root["word_boundary_min_duration_frames"] as? NSNumber {
                parameters.minDurationFrames = value.intValue
            }
            if let value = root["word_start_token"] as? String { parameters.wordStartToken = value }
            return parameters
        }
    }

    /// One word with its start and end in seconds from the start of its chunk.
    struct Word: Equatable {
        let text: String
        let start: Double
        let end: Double

        /// Shifted by a chunk's start and rounded to whole 10 ms, as the
        /// processor's output (rounding only removes float noise).
        func offset(by seconds: Double) -> Word {
            Word(text: text, start: ((seconds + start) * 100).rounded() / 100,
                 end: ((seconds + end) * 100).rounded() / 100)
        }
    }

    /// The 10 ms words, and the word timestamp head's own (80 ms) times of the same words.
    struct Timing {
        var words: [Word]
        var ctcWords: [Word]
        /// Why the words kept the CTC times or could not be timed; nil when nothing went wrong.
        var error: String?

        /// The times shifted by a chunk's start (`Word.offset`).
        func offset(by seconds: Double) -> Timing {
            Timing(words: words.map { $0.offset(by: seconds) }, ctcWords: ctcWords.map { $0.offset(by: seconds) },
                   error: error)
        }
    }

    /// What `time` reads from one window's encoder pass: the outputs of the
    /// heads' encoder blocks, the model's input `(frames, mel)` and its real length.
    struct Window {
        let timingHidden: MLXArray
        let boundaryHidden: MLXArray
        let features: MLXArray
        let validFrames: Int
    }

    static let hopSeconds = Double(CohereAudioFrontEnd.hopLength) / Double(CohereAudioFrontEnd.sampleRate)

    let heads: CohereAlignmentHeads
    let tokenizer: any Tokenizer
    let alignmentTokenizer: any Tokenizer
    let parameters: Parameters
    let blank: Int

    init(heads: CohereAlignmentHeads, tokenizer: any Tokenizer, alignmentTokenizer: any Tokenizer,
         parameters: Parameters) throws {
        guard let blank = alignmentTokenizer.convertTokenToId(parameters.wordStartToken) else {
            throw CohereTranscribeError.unusableTokenizer(
                "the alignment tokenizer has no \(parameters.wordStartToken) blank")
        }
        guard blank == heads.config.vocabSize - 1 else {
            throw CohereTranscribeError.unusableTokenizer(
                "the alignment blank is \(blank), the word timestamp head's last class is \(heads.config.vocabSize - 1)")
        }
        self.heads = heads
        self.tokenizer = tokenizer
        self.alignmentTokenizer = alignmentTokenizer
        self.parameters = parameters
        self.blank = blank
    }

    // MARK: - Words and labels

    /// Each word of `text` with its CTC labels (none for punctuation only), as
    /// `_map_to_ctc_labels`, and where each word ends as `count` of the text up
    /// to it. `language` is the prompt language (nil: unhinted). A piece decoded alone turns a character the tokenizer split into bytes into
    /// one U+FFFD per byte (as `_split_words` does); the text up to a piece is
    /// decoded whole, so such a character counts once, at its last byte.
    func targets(
        _ text: String, language: String?, endingAt count: (String) -> Int
    ) -> (targets: [(word: String, labels: [Int])], ends: [Int]) {
        let ids = tokenizer.encode(text: text, addSpecialTokens: false)
        let noSpace = Self.noSpace(text, language: language)
        let words = words(ids, noSpace: noSpace)
        var end = 0
        let ends = noSpace
            ? ids.indices.map { count(tokenizer.decode(tokens: Array(ids[...$0]), skipSpecialTokens: false)) }
            : words.map { end += count($0); return end }
        return (labeled(words), ends)
    }

    private static func noSpace(_ text: String, language: String?) -> Bool {
        language.map { CohereTranscriber.noSpaceLanguages.contains($0) }
            ?? CohereTranscriber.isMostlyChineseOrJapanese(text)
    }

    private func labeled(_ words: [String]) -> [(word: String, labels: [Int])] {
        words.map { word in
            let folded = word.precomposedStringWithCompatibilityMapping.folding(options: .caseInsensitive, locale: nil)
            return (word, alignmentTokenizer.encode(text: folded, addSpecialTokens: false).filter { $0 != blank })
        }
    }

    /// `_split_words` on the decoder tokenizer's ids of the text: its pieces, each
    /// decoded on its own, for text without spaces; otherwise its normalized text
    /// split at the word-start marker. The tokenizer has no pre-tokenizer, so its
    /// pieces join back into the normalized text, and decoding them turns each
    /// marker into a space and strips the one its normalizer prepends.
    private func words(_ ids: [Int], noSpace: Bool) -> [String] {
        if noSpace { return ids.map { tokenizer.decode(tokens: [$0], skipSpecialTokens: false) } }
        return tokenizer.decode(tokens: ids, skipSpecialTokens: false)
            .split(separator: " ", omittingEmptySubsequences: false).map(String.init)
    }

    // MARK: - One chunk

    /// The words of `text` timed on one chunk: `timing` as the processor times
    /// them, and `words` with all of the text (`keepingText`). For Chinese and
    /// Japanese the kept text is decoded whole, so a character the tokenizer
    /// split into byte pieces comes back as itself, not as U+FFFDs.
    func time(_ text: String, language: String?, window: Window) -> (timing: Timing, words: [Word]) {
        let ids = tokenizer.encode(text: text, addSpecialTokens: false)
        let noSpace = Self.noSpace(text, language: language)
        let pieces = words(ids, noSpace: noSpace)
        let targets = labeled(pieces)
        let timing = time(targets, window: window)
        let chunkSeconds = Double(window.validFrames) * Self.hopSeconds
        let words = Self.keepingText(timing.words, of: targets, chunkSeconds: chunkSeconds) { range in
            noSpace
                ? tokenizer.decode(tokens: Array(ids[range]), skipSpecialTokens: false)
                : pieces[range].joined(separator: " ")
        }
        return (timing, words)
    }

    /// `timed`, the times of the `targets` with labels in order, each with the
    /// text of the targets from the one after the previous timed target through
    /// its own (the last also takes the targets after it), as `text` gives it
    /// for a range of targets. Every target's text lands in a word: when the
    /// labels could not be timed (too few frames for them), one word spans the
    /// chunk's `chunkSeconds` with all of it. Targets without any labels (only
    /// punctuation) give no words.
    static func keepingText(
        _ timed: [Word], of targets: [(word: String, labels: [Int])], chunkSeconds: Double,
        text: (Range<Int>) -> String
    ) -> [Word] {
        let indices = targets.indices.filter { !targets[$0].labels.isEmpty }
        guard let last = indices.last else { return timed }
        if timed.isEmpty { return [Word(text: text(targets.indices), start: 0, end: chunkSeconds)] }
        var start = 0
        return zip(indices, timed).map { index, word in
            let end = index == last ? targets.count : index + 1
            defer { start = end }
            return Word(text: text(start ..< end), start: word.start, end: word.end)
        }
    }

    /// `targets` timed on one chunk; the words with labels come back in order.
    func time(_ words: [(word: String, labels: [Int])], window: Window) -> Timing {
        let validFrames = window.validFrames
        let labels = words.flatMap(\.labels)
        guard !labels.isEmpty, validFrames > 0 else { return Timing(words: [], ctcWords: [], error: nil) }
        let factor = parameters.subsamplingFactor
        let frames = (validFrames + factor - 1) / factor

        // Only the transcript's classes and the blank (last) leave the GPU.
        let classes = Array(Set(labels)).sorted() + [blank]
        let logits = heads.timestampLogits(window.timingHidden, frames: frames)
        let logProbs = take(logits, MLXArray(classes.map(Int32.init)), axis: 1)
            - logSumExp(logits, axis: -1, keepDims: true)
        let boundary = heads.boundaryLogits(window.boundaryHidden, features: window.features, validFrames: validFrames)
        let boundaryScores = logSigmoid(boundary[..<validFrames])
        eval(logProbs, boundaryScores)
        return Self.timing(
            words: words, classes: classes, logProbs: logProbs.asArray(Float.self),
            boundaryScores: boundaryScores.asArray(Float.self), validFrames: validFrames, parameters: parameters
        )
    }

    /// The CPU half of `time`, from the heads' outputs: `logProbs` is the CTC
    /// log-probabilities of `classes` (the blank last) over the encoder frames,
    /// row-major, and `boundaryScores` the log-sigmoid word-start and word-end
    /// scores of the `validFrames` spectrogram frames, interleaved.
    static func timing(
        words: [(word: String, labels: [Int])], classes: [Int], logProbs: [Float], boundaryScores: [Float],
        validFrames: Int, parameters: Parameters
    ) -> Timing {
        let classIndex = Dictionary(uniqueKeysWithValues: classes.enumerated().map { ($1, $0) })
        let labels = words.flatMap(\.labels).compactMap { classIndex[$0] }
        let blank = classes.count - 1
        let frames = logProbs.count / classes.count
        let repeats = zip(labels, labels.dropFirst()).filter { $0 == $1 }.count
        // A frame per label, and one between repeated labels; for faster speech,
        // each frame is split in two.
        guard let split = [1, 2].first(where: { frames * $0 >= labels.count + repeats }) else {
            return Timing(words: [], ctcWords: [], error:
                "\(frames) frames are too few for \(labels.count) CTC labels with \(repeats) adjacent repeats, "
                    + "even with each frame split in two.")
        }
        var rows = logProbs
        if split > 1 {
            rows = (0 ..< frames).flatMap { frame in
                let row = logProbs[(frame * classes.count) ..< ((frame + 1) * classes.count)]
                return Array(repeating: row, count: split).flatMap { $0 }
            }
        }
        guard let path = CohereCTC.forcedAlign(logProbs: rows, classes: classes.count, targets: labels, blank: blank)
        else { return Timing(words: [], ctcWords: [], error: "no CTC alignment") }

        // One span per label, on the spectrogram frames; a word runs from its
        // first label's start to its last label's end.
        let step = parameters.subsamplingFactor / split
        var spans = CohereCTC.mergeTokens(path, blank: blank).makeIterator()
        var anchors: [(word: String, start: Int, end: Int)] = []
        for (word, wordLabels) in words where !wordLabels.isEmpty {
            var first: Range<Int>?
            var last: Range<Int>?
            for _ in wordLabels {
                last = spans.next()
                first = first ?? last
            }
            if let first, let last { anchors.append((word, first.lowerBound * step, last.upperBound * step)) }
        }
        // The head's last frame can pass the end of the audio.
        let ctcWords = anchors.map {
            Word(text: $0.word, start: Double($0.start) * hopSeconds, end: Double(min($0.end, validFrames)) * hopSeconds)
        }

        // Word-start and word-end scores per spectrogram frame, plus a repeated
        // last position where the last word can end.
        var startScores = stride(from: 0, to: boundaryScores.count, by: 2).map { Double(boundaryScores[$0]) }
        var endScores = stride(from: 1, to: boundaryScores.count, by: 2).map { Double(boundaryScores[$0]) }
        startScores.append(startScores.last ?? 0)
        endScores.append(endScores.last ?? 0)
        guard let placed = CohereWordBoundaries.place(
            startScores: startScores, endScores: endScores,
            anchors: anchors.map { (Double($0.start), Double($0.end)) },
            window: Double(parameters.windowFrames), penalty: parameters.penalty,
            minDuration: parameters.minDurationFrames
        ) else {
            // No placement keeps every word long enough within its window (as in
            // very fast speech): the words keep the CTC times.
            return Timing(words: ctcWords, ctcWords: ctcWords, error:
                "Infeasible word boundary placement: \(anchors.count) words in \(validFrames) spectrogram frames; "
                    + "the words keep the word timestamp head's times.")
        }
        let placedWords = zip(anchors, placed).map { anchor, boundary in
            Word(text: anchor.word, start: Double(boundary.start) * hopSeconds, end: Double(boundary.end) * hopSeconds)
        }
        return Timing(words: placedWords, ctcWords: ctcWords, error: nil)
    }
}

private func logSigmoid(_ x: MLXArray) -> MLXArray {
    -logAddExp(MLXArray(Float(0)), -x)
}
