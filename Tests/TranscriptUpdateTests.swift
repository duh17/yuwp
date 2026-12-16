import DictationCore
import Foundation
import Testing
@testable import Yuwp

@Suite("Transcript update adoption")
struct TranscriptUpdateTests {

    @Test func partialUsesFullTextWhenNoCommittedPrefixExists() {
        var take = DictationTake()
        take.apply(TranscriptUpdate(kind: .partial, text: "hello world"))

        #expect(take.committed == "")
        #expect(take.active == "hello world")
        #expect(take.text == "hello world")
    }

    @Test func partialKeepsCommittedPrefixAndDerivesActiveTail() {
        var take = DictationTake()
        take.apply(TranscriptUpdate(kind: .segmentCommit, text: "Hello world."))
        take.apply(TranscriptUpdate(kind: .partial, text: "Hello world. testing now"))

        #expect(take.committed == "Hello world.")
        #expect(take.active == "testing now")
        #expect(take.text == "Hello world. testing now")
    }

    @Test func partialReplacesSnapshotWhenCommittedPrefixDoesNotMatch() {
        var take = DictationTake()
        take.apply(TranscriptUpdate(kind: .segmentCommit, text: "Hello world."))
        take.apply(TranscriptUpdate(kind: .partial, text: "Hello there."))

        #expect(take.committed == "")
        #expect(take.active == "Hello there.")
        #expect(take.text == "Hello there.")
    }

    @Test func segmentCommitPromotesFullTextToCommittedAndClearsActiveTail() {
        var take = DictationTake()
        take.apply(TranscriptUpdate(kind: .partial, text: "Hello world. testing"))
        take.apply(TranscriptUpdate(kind: .segmentCommit, text: "Hello world. Testing."))

        #expect(take.committed == "Hello world. Testing.")
        #expect(take.active.isEmpty)
        #expect(take.text == "Hello world. Testing.")
    }

    @Test func finalPromotesEverythingToCommittedAndClearsActiveTail() {
        var take = DictationTake()
        take.apply(TranscriptUpdate(kind: .segmentCommit, text: "Hello world."))
        take.apply(TranscriptUpdate(kind: .partial, text: "Hello world. testing"))
        take.apply(TranscriptUpdate(kind: .final, text: "Hello world. Testing complete."))

        #expect(take.committed == "Hello world. Testing complete.")
        #expect(take.active.isEmpty)
        #expect(take.text == "Hello world. Testing complete.")
    }

    @Test func explicitCommittedAndActiveFieldsOverrideDerivedSplit() {
        var take = DictationTake()
        take.apply(TranscriptUpdate(kind: .partial, text: "old tail", committedText: "old", activeText: "tail"))
        take.apply(
            TranscriptUpdate(
                kind: .partial,
                text: "committed active",
                committedText: "committed",
                activeText: "active"
            )
        )

        #expect(take.committed == "committed")
        #expect(take.active == "active")
        #expect(take.text == "committed active")
    }

    @Test func explicitSplitKeepsYuwpSpaceJoinAcrossCJK() {
        var take = DictationTake()
        take.apply(
            TranscriptUpdate(
                kind: .partial,
                text: "你好 世界",
                committedText: "你好",
                activeText: "世界"
            )
        )

        #expect(take.committed == "你好")
        #expect(take.active == "世界")
        #expect(take.text == "你好 世界")
    }

    @Test func finalIgnoresExplicitActiveTailToAvoidDuplication() {
        var take = DictationTake()
        take.apply(
            TranscriptUpdate(
                kind: .final,
                text: "more delightful",
                committedText: "more delightful",
                activeText: "more delightful"
            )
        )

        #expect(take.committed == "more delightful")
        #expect(take.active.isEmpty)
        #expect(take.text == "more delightful")
    }

    @Test func kindDefaultsAreSane() {
        #expect(TranscriptUpdateKind.partial.settlesPreviewImmediately == false)
        #expect(TranscriptUpdateKind.segmentCommit.settlesPreviewImmediately == false)
        #expect(TranscriptUpdateKind.final.settlesPreviewImmediately)

        #expect(TranscriptUpdateKind.partial.commitsTargetText == false)
        #expect(TranscriptUpdateKind.segmentCommit.commitsTargetText == false)
        #expect(TranscriptUpdateKind.final.commitsTargetText)
    }
}
