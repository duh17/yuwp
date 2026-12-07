// Cohere Transcribe 2 — re-decode-and-commit text agreement.
//
// The encoder has no cache, so a live step re-encodes a bounded window and
// re-decodes its transcript from the prompt. Text is committed only when two
// consecutive decodes of the same audio agree on it, with the newest unit held
// back. `apply` is pure bookkeeping: callers pass a hypothesis, it returns the
// text that became committed.
//
// A step's hypothesis is anchored on the words already committed: the
// uncommitted region starts after the last run of committed words the decode
// still contains. Without that anchor a decode that drops the first committed
// words would look entirely new and commit them again.

import Foundation

public struct CohereTextAgreement: Sendable {
    /// Newest units that agreement never commits right away.
    public let holdback: Int
    /// Chinese and Japanese transcripts have no word separators: their units are characters.
    public let characterMode: Bool

    private var committed: [String] = []
    /// This step's uncommitted units after committing what agreement allowed:
    /// the text still shown as active.
    private var uncommitted: [String] = []
    /// Committed units that overlap the current window, for the caller's audio trim.
    public private(set) var lastOverlap = 0

    public init(holdback: Int = 1, characterMode: Bool) {
        self.holdback = holdback
        self.characterMode = characterMode
    }

    public var committedText: String { committed.joined(separator: characterMode ? "" : " ") }

    /// The uncommitted tail that follows the committed text.
    public var activeTail: String { uncommitted.joined(separator: characterMode ? "" : " ") }

    public var committedUnitCount: Int { committed.count }

    /// Commit what this decode and the previous one agree on.
    /// - Parameters:
    ///   - hypothesis: this step's decoded transcript.
    ///   - forced: the window reached its cap; commit the whole hypothesis
    ///     (minus the held-back units) instead of waiting for agreement.
    ///   - commits: false keeps the decode as a preview. The window does not
    ///     hold enough speech yet, so nothing is committed.
    /// - Returns: the units added to the transcript, decoded as text.
    @discardableResult
    public mutating func apply(_ hypothesis: String, forced: Bool = false, commits: Bool = true) -> String {
        let units = Self.units(hypothesis, characterMode: characterMode)
        let overlap = Self.anchor(committed: committed, hypothesis: units)
        lastOverlap = overlap ?? 0
        let anchored = overlap.map { Array(units.dropFirst($0)) }
        let tail = anchored ?? (forced ? units : [])
        guard commits else {
            // An unanchored decode is entirely new audio: show all of it.
            uncommitted = anchored ?? units
            return ""
        }
        let candidate: [String]
        if forced {
            candidate = Array(tail.dropLast(min(holdback, tail.count)))
            uncommitted = []
        } else {
            let agreed = max(
                0, Self.commonPrefix(Self.normalized(uncommitted), Self.normalized(tail)) - holdback)
            candidate = Array(tail.prefix(agreed))
            uncommitted = Array(tail.dropFirst(candidate.count))
        }
        committed.append(contentsOf: candidate)
        return candidate.joined(separator: characterMode ? "" : " ")
    }

    // MARK: - Units

    /// Word units, or characters for Chinese and Japanese.
    static func units(_ text: String, characterMode: Bool) -> [String] {
        if characterMode { return text.filter { !$0.isWhitespace }.map(String.init) }
        return text.split(whereSeparator: \.isWhitespace).map(String.init)
    }

    /// Whether a transcript is written without word separators. The language may
    /// arrive as a code (`zh`, `ja`) or a name (`Chinese`, `Japanese`).
    public static func usesCharacters(language: String?, sample: String) -> Bool {
        if let language = language?.lowercased() {
            if language.hasPrefix("zh") || language.hasPrefix("ja")
                || language.hasPrefix("chinese") || language.hasPrefix("japanese") {
                return true
            }
        }
        guard !sample.contains(" ") else { return false }
        let letters = sample.unicodeScalars.filter { CharacterSet.alphanumerics.contains($0) }
        guard !letters.isEmpty else { return false }
        let cjk = letters.filter { (0x4E00 ... 0x9FFF).contains($0.value) }.count
        return 2 * cjk > letters.count
    }

    /// Comparison form of a unit: casefolded, without punctuation.
    static func normalized(_ units: [String]) -> [String] {
        units.map { unit in
            String(unit.lowercased().unicodeScalars.filter { scalar in
                CharacterSet.alphanumerics.contains(scalar)
                    || (0x4E00 ... 0x9FFF).contains(scalar.value)
            }.map(Character.init))
        }
    }

    static func commonPrefix(_ a: [String], _ b: [String]) -> Int {
        var count = 0
        while count < a.count, count < b.count, a[count] == b[count] { count += 1 }
        return count
    }

    /// Where the uncommitted region starts: after the run of committed units
    /// (at most six) that this hypothesis also contains. The last such run wins,
    /// so a decode that repeats an earlier committed phrase does not re-commit
    /// it. Nil when the hypothesis does not reach back to anything committed.
    static func anchor(committed: [String], hypothesis: [String]) -> Int? {
        let lhs = normalized(committed)
        let rhs = normalized(hypothesis)
        guard !rhs.isEmpty else { return nil }
        if lhs.isEmpty { return 0 }
        var count = min(6, lhs.count, rhs.count)
        while count > 0 {
            let needle = Array(lhs.suffix(count))
            var start = rhs.count - count
            while start >= 0 {
                if Array(rhs[start ..< (start + count)]) == needle { return start + count }
                start -= 1
            }
            count -= 1
        }
        return nil
    }
}
