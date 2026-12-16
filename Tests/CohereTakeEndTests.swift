import Testing

@testable import CohereASR

/// How a Cohere live dictation take ends, as in Oppi.
@Suite("Cohere take end")
struct CohereTakeEndTests {
    private struct PassFailed: Error {}

    /// Words CohereKit showed in noise must not reach the final text: a take the server's VAD
    /// heard no speech in ends empty and runs no stop pass; an empty stop pass is adopted; the
    /// live text stands only when the pass fails.
    @Test func aNoSpeechTakeEndsEmptyAndOnlyAFailedPassKeepsTheLiveText() {
        var passRan = false
        let noSpeech = CohereTakeEnd.resolve(hintedSpeech: false, liveText: "Thank you.") {
            passRan = true
            return "Thank you."
        }
        #expect(noSpeech == .init(text: "", passAdopted: false, passFailed: false))
        #expect(!passRan)

        #expect(CohereTakeEnd.resolve(hintedSpeech: true, liveText: "Thank you.") { " " }
            == .init(text: "", passAdopted: true, passFailed: false))
        #expect(CohereTakeEnd.resolve(hintedSpeech: true, liveText: "hello") { throw PassFailed() }
            == .init(text: "hello", passAdopted: false, passFailed: true))
    }
}
