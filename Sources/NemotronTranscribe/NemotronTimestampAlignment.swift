// Nemotron 3.5 Transcribe — word timestamps from the CTC timestamp head.
//
// Port of NVIDIA NeMo's `MultiSpeakerSOTWordTimestampAligner` (Apache-2.0,
// nemo/collections/speechlm2/parts/ctc_timestamp_utils.py at NeMo commit
// 88846dcf) in its no-speaker mode: the generated transcript is force-aligned
// to the head's CTC log-probabilities with a banded max-sum (Viterbi) search,
// then each word ends where the next begins. Chinese and Japanese align
// character by character.
//
// Yuwp aligns one untagged transcript stream per clip on every frame. The
// reference's speaker mode (support and prior from the one diarized speaker
// matched to the stream, segment-based refinement) is not used: on untagged
// multi-speaker audio it misplaces every other speaker's words. Other
// differences are confined to inputs the reference rejects: an
// unrepresentable character is dropped from the alignment (the reference
// fails the whole request), and Thai, which the reference segments with
// pythainlp, keeps whitespace words.

import Foundation
import NativeASR

enum NemotronTimestampAlignment {
    /// Reference hyperparameters (`MultiSpeakerSOTWordTimestampAligner` defaults).
    static let maximumTokenSeconds = 1.0
    /// Word-end cap, in encoder frames; doubled for the 2x upsampled head.
    static let maxWordEncoderFrames = 12

    // MARK: - Alignment units

    /// One timed unit: a whitespace word, or one letter/mark/number character
    /// in Chinese and Japanese. `display` keeps the punctuation the unit owns.
    struct Unit: Equatable {
        var display: String
        let text: String
        /// Index of the whitespace word the unit came from.
        let word: Int
        /// CTC classes (alignment-tokenizer piece ids); empty when unrepresentable.
        var tokens: [Int]
        /// Character units of compact scripts (Han, kana); Latin runs inside a
        /// Chinese or Japanese transcript are re-joined after timing.
        let compact: Bool
    }

    enum UnitMode: Equatable {
        case words
        case characters
    }

    /// Reference script detection (`_timestamp_units`, `auto`): Hangul keeps
    /// words; any kana means Japanese and any Han means Chinese, both split
    /// into characters; everything else keeps words.
    static func unitMode(for words: [String]) -> UnitMode {
        var names: [String] = []
        for word in words where !isTag(word) {
            for scalar in word.unicodeScalars {
                names.append(scalar.properties.name ?? "")
            }
        }
        if names.contains(where: { $0.hasPrefix("HANGUL") }) { return .words }
        if names.contains(where: { $0.hasPrefix("HIRAGANA") || $0.hasPrefix("KATAKANA") }) { return .characters }
        if names.contains(where: { $0.hasPrefix("CJK UNIFIED IDEOGRAPH") || $0.hasPrefix("CJK COMPATIBILITY IDEOGRAPH") }) {
            return .characters
        }
        return .words
    }

    /// `parse_sot_words`: whitespace words, em dashes as separators. Speaker
    /// tags only separate turns; one untagged stream is aligned.
    static func words(in transcript: String) -> [String] {
        let untagged = transcript.replacingOccurrences(
            of: "<spk:\\d+>", with: " ", options: [.regularExpression, .caseInsensitive]
        )
        return untagged.replacingOccurrences(of: "—", with: " ")
            .split(whereSeparator: { $0.unicodeScalars.allSatisfy(\.properties.isWhitespace) })
            .map(String.init)
    }

    static func isTag(_ word: String) -> Bool {
        word.range(of: "^<[^<>]+>$", options: .regularExpression) != nil
    }

    /// Letters, marks and numbers of NFC-normalized text (`_lexical_characters`).
    static func lexicalCharacters(_ text: String) -> [String] {
        text.precomposedStringWithCanonicalMapping.unicodeScalars.compactMap { scalar in
            switch scalar.properties.generalCategory {
            case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter, .otherLetter,
                 .nonspacingMark, .spacingMark, .enclosingMark,
                 .decimalNumber, .letterNumber, .otherNumber:
                return String(scalar)
            default:
                return nil
            }
        }
    }

    /// Units of a transcript with display text; tokens are filled by the caller.
    static func units(for transcript: String) -> [Unit] {
        let words = words(in: transcript)
        switch unitMode(for: words) {
        case .words:
            return words.enumerated().map { index, word in
                Unit(display: word, text: word, word: index, tokens: [], compact: false)
            }
        case .characters:
            var units: [Unit] = []
            for (index, word) in words.enumerated() {
                if isTag(word) {
                    units.append(Unit(display: word, text: word, word: index, tokens: [], compact: false))
                    continue
                }
                let first = units.count
                var pending = ""
                for character in word.precomposedStringWithCanonicalMapping.unicodeScalars {
                    let text = String(character)
                    if lexicalCharacters(text).isEmpty {
                        // Punctuation belongs to the preceding unit of the word, or prefixes the first.
                        if units.count > first { units[units.count - 1].display += text } else { pending += text }
                        continue
                    }
                    units.append(Unit(
                        display: pending + text, text: text, word: index, tokens: [],
                        compact: ScriptClassifier.isCompactScript(character)
                    ))
                    pending = ""
                }
                if !pending.isEmpty {
                    if units.count > first { units[units.count - 1].display += pending }
                    else if !units.isEmpty { units[units.count - 1].display += pending }
                }
            }
            return units
        }
    }

    // MARK: - Banded CTC search

    struct SearchResult {
        /// Target state per searched frame; nil when no legal path exists.
        let path: [Int]?
        let score: Float
    }

    /// `_banded_ctc_search`: anchor-guided max-sum DP over the frames in
    /// `positions`; ties prefer stay, then step, then skip.
    static func bandedSearch(
        logProbs: [Float], columns: Int, labels: [Int], positions: [Int], greedy: [Int]
    ) -> SearchResult {
        let frames = positions.count
        let states = labels.count
        let target = stride(from: 1, to: states, by: 2).map { labels[$0] }
        let repeats = zip(target, target.dropFirst()).filter { $0 == $1 }.count
        guard frames > 0, frames >= target.count + repeats else { return SearchResult(path: nil, score: -.infinity) }

        let half = frames < 1000 ? states : min(states, Int((0.10 * Double(states) + 100).rounded(.up)))
        let width = min(states, 2 * half + 1)
        let starts = width == states
            ? Array(repeating: 0, count: frames)
            : anchorBandStarts(greedy: positions.map { greedy[$0] }, target: target, states: states, half: half, width: width)

        // can_skip: a non-blank state that differs from the state two back.
        let canSkip = labels.indices.map { index in
            labels[index] != 0 && index >= 2 && labels[index] != labels[index - 2]
        }
        var previous = [Float](repeating: -.infinity, count: width)
        var current = [Float](repeating: -.infinity, count: width)
        var pointers = [UInt8](repeating: 0, count: frames * width)
        let first = positions[0]
        for j in 0 ..< min(2, width) {
            previous[j] = logProbs[first * columns + labels[j]]
        }
        for t in 1 ..< max(1, frames) {
            let start = starts[t]
            let delta = start - starts[t - 1]
            let row = positions[t] * columns
            let pointerRow = t * width
            for j in 0 ..< width {
                let k = j + delta
                var best: Float = k < width ? previous[k] : -.infinity
                var move: UInt8 = 0
                let one: Float = (k - 1 >= 0 && k - 1 < width) ? previous[k - 1] : -.infinity
                if one > best { best = one; move = 1 }
                let two: Float = (k - 2 >= 0 && k - 2 < width) ? previous[k - 2] : -.infinity
                if two > best, canSkip[start + j] { best = two; move = 2 }
                pointers[pointerRow + j] = move
                current[j] = best + logProbs[row + labels[start + j]]
            }
            swap(&previous, &current)
        }

        // Backtrace from the better terminal state (last blank first on ties).
        var bestState: Int?
        var score: Float = -.infinity
        for end in [states - 1, states - 2] where end >= 0 {
            let local = end - starts[frames - 1]
            guard local >= 0, local < width else { continue }
            if bestState == nil || previous[local] > score {
                bestState = end
                score = previous[local]
            }
        }
        guard var state = bestState, score.isFinite else { return SearchResult(path: nil, score: -.infinity) }
        var path = [Int](repeating: -1, count: frames)
        for t in stride(from: frames - 1, through: 0, by: -1) {
            path[t] = state
            if t > 0 { state -= Int(pointers[t * width + state - starts[t]]) }
        }
        return SearchResult(path: path, score: score)
    }

    /// `_ctc_anchor_band_starts`: the band centre interpolates through the
    /// longest chain of trigrams that occur once among the greedy onsets and
    /// once in the target, increasing in both time and state.
    static func anchorBandStarts(greedy: [Int], target: [Int], states: Int, half: Int, width: Int) -> [Int] {
        let frames = greedy.count
        var observed: [Int] = []
        var times: [Int] = []
        for (frame, column) in greedy.enumerated() where column != 0 && (frame == 0 || greedy[frame - 1] != column) {
            observed.append(column)
            times.append(frame)
        }
        let left = trigramPositions(observed)
        let right = trigramPositions(target)
        var pairs: [(time: Int, state: Int)] = []
        for (key, value) in left where value.count == 1 {
            guard let match = right[key], match.count == 1 else { continue }
            pairs.append((times[value[0] + 1], 2 * (match[0] + 1) + 1))
        }
        pairs.sort { $0.time != $1.time ? $0.time < $1.time : $0.state < $1.state }

        // Longest strictly increasing chain of states (patience sorting).
        var tails: [Int] = []
        var tailIDs: [Int] = []
        var parent: [Int] = []
        for (index, pair) in pairs.enumerated() {
            var low = 0
            var high = tails.count
            while low < high {
                let mid = (low + high) / 2
                if tails[mid] < pair.state { low = mid + 1 } else { high = mid }
            }
            parent.append(low > 0 ? tailIDs[low - 1] : -1)
            if low == tails.count {
                tails.append(pair.state)
                tailIDs.append(index)
            } else {
                tails[low] = pair.state
                tailIDs[low] = index
            }
        }
        var chosen: [(time: Int, state: Int)] = []
        var cursor = tailIDs.last ?? -1
        while cursor >= 0 {
            chosen.append(pairs[cursor])
            cursor = parent[cursor]
        }
        chosen.reverse()

        var points: [(Double, Double)] = [(0, 0)]
        points += chosen.filter { $0.time > 0 && $0.time < frames - 1 }.map { (Double($0.time), Double($0.state)) }
        points.append((Double(frames - 1), Double(states - 1)))

        var starts = [Int](repeating: 0, count: frames)
        var segment = 0
        for t in 0 ..< frames {
            let x = Double(t)
            while segment + 1 < points.count, points[segment + 1].0 <= x { segment += 1 }
            let center: Double
            if segment + 1 >= points.count {
                center = points[points.count - 1].1
            } else if points[segment].0 == x {
                center = points[segment].1
            } else {
                let (x0, y0) = points[segment]
                let (x1, y1) = points[segment + 1]
                center = (y1 - y0) / (x1 - x0) * (x - x0) + y0
            }
            starts[t] = min(max(Int(center.rounded(.toNearestOrEven)) - half, 0), states - width)
        }
        // A band may advance at most two states per frame and must reach the end.
        var minimum = Int.max
        for t in 0 ..< frames {
            minimum = min(minimum, starts[t] - 2 * t)
            starts[t] = minimum + 2 * t
            starts[t] = max(starts[t], max(0, states - width - 2 * (frames - 1 - t)))
        }
        return starts
    }

    static func trigramPositions(_ tokens: [Int]) -> [[Int]: [Int]] {
        var table: [[Int]: [Int]] = [:]
        if tokens.count >= 3 {
            for index in 0 ... (tokens.count - 3) {
                table[Array(tokens[index ..< index + 3]), default: []].append(index)
            }
        }
        return table
    }

    // MARK: - Word ends

    /// `_refine_word_timestamps` without diarization segments: a word ends
    /// where the next one starts (its own end for the last), at most `limit`
    /// seconds after its start.
    static func refine(_ words: [(start: Double, end: Double)], limit: Double) -> [(start: Double, end: Double)] {
        words.indices.map { i in
            let next = i + 1 < words.count ? words[i + 1].start : words[i].end
            return (words[i].start, max(words[i].start, min(next, words[i].start + limit)))
        }
    }
}
