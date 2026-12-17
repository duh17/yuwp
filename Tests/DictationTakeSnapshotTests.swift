import DictationCore
import Foundation
import Testing
@testable import Yuwp

@Suite("Take snapshot adoption")
struct DictationTakeSnapshotTests {

    @Test func partialUsesFullTextWhenNoCommittedPrefixExists() {
        var take = DictationTake()
        take.applySnapshot("hello world", snap: false)

        #expect(take.committed == "")
        #expect(take.active == "hello world")
        #expect(take.text == "hello world")
    }

    @Test func partialKeepsCommittedPrefixAndDerivesActiveTail() {
        var take = DictationTake()
        take.applySnapshot("Hello world.", snap: true)
        take.applySnapshot("Hello world. testing now", snap: false)

        #expect(take.committed == "Hello world.")
        #expect(take.active == "testing now")
        #expect(take.text == "Hello world. testing now")
    }

    @Test func partialReplacesSnapshotWhenCommittedPrefixDoesNotMatch() {
        var take = DictationTake()
        take.applySnapshot("Hello world.", snap: true)
        take.applySnapshot("Hello there.", snap: false)

        #expect(take.committed == "")
        #expect(take.active == "Hello there.")
        #expect(take.text == "Hello there.")
    }

    @Test func snapPromotesFullTextToCommittedAndClearsActiveTail() {
        var take = DictationTake()
        take.applySnapshot("Hello world. testing", snap: false)
        take.applySnapshot("Hello world. Testing.", snap: true)

        #expect(take.committed == "Hello world. Testing.")
        #expect(take.active.isEmpty)
        #expect(take.text == "Hello world. Testing.")
    }

    @Test func snapshotsAreTrimmed() {
        var take = DictationTake()
        take.applySnapshot("  Hello world.\n", snap: true)

        #expect(take.text == "Hello world.")
    }

    @Test func explicitCommittedAndActiveFieldsOverrideDerivedSplit() {
        var take = DictationTake()
        take.applySnapshot("old tail", snap: false, committedText: "old", activeText: "tail")
        take.applySnapshot("committed active", snap: false, committedText: "committed", activeText: "active")

        #expect(take.committed == "committed")
        #expect(take.active == "active")
        #expect(take.text == "committed active")
    }

    @Test func explicitSplitKeepsYuwpSpaceJoinAcrossCJK() {
        var take = DictationTake()
        take.applySnapshot("你好 世界", snap: false, committedText: "你好", activeText: "世界")

        #expect(take.committed == "你好")
        #expect(take.active == "世界")
        #expect(take.text == "你好 世界")
    }

    @Test func snapIgnoresExplicitActiveTailToAvoidDuplication() {
        var take = DictationTake()
        take.applySnapshot(
            "more delightful",
            snap: true,
            committedText: "more delightful",
            activeText: "more delightful"
        )

        #expect(take.committed == "more delightful")
        #expect(take.active.isEmpty)
        #expect(take.text == "more delightful")
    }
}
