import Testing
import NativeASR
@testable import NemotronTranscribe

@Suite("Nemotron Transcribe")
struct NemotronTranscribeTests {
    @Test func guardrailCollapsesGenerationLoopsOnly() {
        let loop = String(repeating: "and then ", count: 25)
        let run = "Wait" + String(repeating: "!", count: 30)
        let speech = "No, no, no, no, I said the cache, the cache. Um, um."

        #expect(NemotronTranscriber.cleanupGenerationLoops("He said " + loop + "done.") == "He said and then done.")
        #expect(NemotronTranscriber.cleanupGenerationLoops(run) == "Wait!")
        #expect(NemotronTranscriber.cleanupGenerationLoops(speech) == speech)
    }

    @Test func contextHintsUseNvidiasContextualPrompt() {
        let plain = NemotronTranscriber.userPrompt(for: BatchASRRequest())
        let hinted = NemotronTranscriber.userPrompt(for: BatchASRRequest(vocabularyHints: ["Oppi", " Yuwp ", ""]))

        #expect(plain == NemotronTranscriber.verbatimPrompt(language: nil))
        #expect(plain.contains("Language: as spoken."))
        // A requested language replaces "as spoken" by its English name.
        for language in ["zh", "Chinese", "zh-CN"] {
            #expect(NemotronTranscriber.userPrompt(for: BatchASRRequest(language: language))
                .contains("Language: Chinese. Wording: verbatim"))
        }
        #expect(NemotronTranscriber.userPrompt(for: BatchASRRequest(language: "auto")) == plain)
        #expect(hinted == "Transcribe with punctuation and capitalization. Context terms: Oppi, Yuwp.")
    }
}
