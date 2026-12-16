import NativeASR
import Testing

@testable import CohereASR

/// CohereKit repeats the last step result when a processChunk call makes no new
/// step; its pause pass must only surface once.
@Suite("Cohere pause pass gate")
struct CoherePausePassGateTests {
    @Test func repeatedStepResultDoesNotEmitThePausePassTwice() {
        var gate = CoherePausePassGate()

        let first = gate.take(
            stepIndex: 4,
            liveText: "so I think that",
            revisedText: "so I think",
            characterStart: 0,
            characterSettledPrefix: 10,
            durationMs: 24
        )
        #expect(first == LivePausePass(
            liveText: "so I think that",
            revisedText: "so I think",
            characterStart: 0,
            characterSettledPrefix: 10,
            durationMs: 24
        ))

        let repeated = gate.take(
            stepIndex: 4,
            liveText: "so I think that",
            revisedText: "so I think",
            characterStart: 0,
            characterSettledPrefix: 10,
            durationMs: 24
        )
        #expect(repeated == nil)

        let nextStep = gate.take(
            stepIndex: 5,
            liveText: "next",
            revisedText: "next revised",
            characterStart: 0,
            characterSettledPrefix: 13,
            durationMs: 19
        )
        #expect(nextStep?.revisedText == "next revised")
    }
}
