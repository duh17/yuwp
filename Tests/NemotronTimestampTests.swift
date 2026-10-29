import Foundation
import Testing
import NativeASR
@testable import NemotronTranscribe

@Suite("Nemotron timestamp alignment")
struct NemotronTimestampTests {
    private typealias Alignment = NemotronTimestampAlignment

    @Test func chineseAndJapaneseAlignByCharacterWithPunctuationOnItsUnit() {
        let units = Alignment.units(for: "「大家好，」我是 Yuwp。")
        #expect(units.map(\.text) == ["大", "家", "好", "我", "是", "Y", "u", "w", "p"])
        #expect(units.map(\.display) == ["「大", "家", "好，」", "我", "是", "Y", "u", "w", "p。"])
        #expect(units.filter(\.compact).count == 5)
        // Kana marks Japanese even with Kanji; Hangul keeps whitespace words.
        #expect(Alignment.unitMode(for: Alignment.words(in: "今日は 晴れ")) == .characters)
        #expect(Alignment.unitMode(for: Alignment.words(in: "안녕하세요 세계")) == .words)
        #expect(Alignment.units(for: "Hello, world — again").map(\.text) == ["Hello,", "world", "again"])
    }

    @Test func bandedSearchFindsTheForcedPathAndRefusesTooFewFrames() {
        // Frames favour: blank, A, A, blank, B, blank (columns: 0 blank, 1 A, 2 B).
        let favoured = [0, 1, 1, 0, 2, 0]
        let logProbs = favoured.flatMap { best in (0 ..< 3).map { $0 == best ? Float(log(0.9)) : Float(log(0.05)) } }
        let labels = [0, 1, 0, 2, 0]
        let all = Array(0 ..< 6)
        let result = Alignment.bandedSearch(
            logProbs: logProbs, columns: 3, labels: labels, positions: all, greedy: favoured
        )
        #expect(result.path == [0, 1, 1, 2, 3, 4])

        // A repeated token needs a blank between its copies: AA needs three frames.
        let repeated = Alignment.bandedSearch(
            logProbs: Array(logProbs.prefix(6)), columns: 3, labels: [0, 1, 0, 1, 0], positions: [0, 1],
            greedy: [1, 1]
        )
        #expect(repeated.path == nil)
    }

    @Test func wordsEndAtTheNextOnsetWithinTheCap() {
        let words: [(start: Double, end: Double)] = [(1.2, 1.4), (1.6, 1.8), (5.0, 5.2), (9.0, 9.1)]
        let refined = Alignment.refine(words, limit: 0.96)
        #expect(refined.map(\.start) == words.map(\.start))
        #expect(refined[0].end == 1.6)                     // up to the next onset
        #expect(abs(refined[1].end - 2.56) < 1e-9)         // capped before a long pause
        #expect(abs(refined[2].end - 5.96) < 1e-9)
        #expect(refined[3].end == 9.1)                     // the last word keeps its own end
    }
}
