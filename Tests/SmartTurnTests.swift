import Foundation
import Testing
@testable import NativeASR

/// Bundled Smart Turn v3.2 against the reference pipeline (pipecat-ai/smart-turn
/// inference.py + smart-turn-v3.2-gpu.onnx fp32). Reference probabilities come
/// from `scripts/smart_turn_parity.py fixtures`.
@Suite("SmartTurn")
struct SmartTurnTests {
    /// Over the 8 749-clip eng+zho test subset the fp16 Core ML model stays
    /// within 0.02 of the fp32 ONNX probability (see the port report); 0.03
    /// leaves headroom for compute-unit and OS scheduling differences.
    private static let tolerance: Float = 0.03

    private static let scorer = Result { try SmartTurn() }

    private func fixture(_ name: String) throws -> [Float] {
        try loadAudioFile(
            URL(fileURLWithPath: #filePath)
                .deletingLastPathComponent()
                .appendingPathComponent("fixtures")
                .appendingPathComponent(name)
        )
    }

    private func expectReference(_ samples: [Float], _ reference: Float, _ label: String) throws {
        let probability = try Self.scorer.get().completionProbability(samples)
        #expect(abs(probability - reference) <= Self.tolerance, "\(label): native \(probability), reference \(reference)")
        // Reference decision rule: complete when probability > 0.5.
        #expect((probability > 0.5) == (reference > 0.5), "\(label)")
    }

    @Test func completeEnglishTurnLongerThanWindow() throws {
        // 11 s: only the last 8 s are scored.
        try expectReference(try fixture("jfk.wav"), 0.948620, "jfk.wav")
    }

    @Test func incompleteEnglishTurnCutMidSentence() throws {
        // "...my fellow Americans, ask not" — first 4.2 s.
        let jfk = try fixture("jfk.wav")
        try expectReference(Array(jfk.prefix(67_200)), 0.008639, "jfk.wav first 4.2 s")
    }

    @Test func chineseTurnCompleteAndCut() throws {
        let zh = try fixture("asr_zh.wav")
        try expectReference(zh, 0.990644, "asr_zh.wav")
        try expectReference(Array(zh.prefix(35_200)), 0.130409, "asr_zh.wav first 2.2 s")
    }

    @Test func toneIsNotACompleteTurn() throws {
        let tone = (0 ..< 2 * SmartTurn.sampleRate).map { 0.3 * sinf(2 * .pi * 440 * Float($0) / Float(SmartTurn.sampleRate)) }
        try expectReference(tone, 0.016850, "440 Hz tone")
    }

    @Test func silenceAndEmptyInputMatchZeroWindow() throws {
        // All-zero windows normalize to zeros; empty and 1 s of silence are the same 8 s of padding.
        let silence = try Self.scorer.get().completionProbability([Float](repeating: 0, count: SmartTurn.sampleRate))
        let empty = try Self.scorer.get().completionProbability([])
        #expect(abs(silence - 0.461510) <= Self.tolerance)
        #expect(silence == empty)
    }
}
