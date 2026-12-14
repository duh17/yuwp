import FishRealtime
import Foundation
import Testing

/// Replays the Realtime1-Mini-ATD reference fixtures (`examples/reference_chunks_*.jsonl` of
/// fishaudio/realtime1-mini-atd, trimmed to the decode chain's inputs and outputs) through the
/// Swift decode chain: the model's raw token and probabilities in, every decision out.
@Suite("Realtime1 ATD decode chain")
struct AtdDecodeChainTests {
    struct Row: Decodable {
        let raw: AtdTurnToken
        let probs: [Double]
        let aggregated: AtdTurnToken
        let decoded: AtdTurnToken
        let aggregator_rule: String?
        let state_machine_rule: String?
        let reset_reason: String?
    }

    @Test(arguments: [
        ("preroll4", 4, 906, 2_000),
        ("preroll0", 0, 906, 2_000),
        // quickstart.py --preroll-chunks 4 --soft-reset-chunks 40 --hard-reset-chunks 50: a quiet
        // reset after the first exchange, then a hard reset mid-speech that keeps the open turn.
        ("multiturn_reset", 4, 40, 50),
    ])
    func replaysTheReferenceDecisions(fixture: String, preroll: Int, soft: Int, hard: Int) throws {
        let url = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .appendingPathComponent("fixtures/atd/decode_chain_\(fixture).jsonl")
        let rows = try String(contentsOf: url, encoding: .utf8).split(separator: "\n").map {
            try JSONDecoder().decode(Row.self, from: Data($0.utf8))
        }
        var chain = AtdDecodeChain(resetPolicy: AtdSessionResetPolicy(hardLimit: hard, softLimit: soft))
        chain.resetPolicy.contextChunks = preroll
        var resets = 0
        for (index, row) in rows.enumerated() {
            let d = chain.step(raw: row.raw, probabilities: row.probs)
            #expect(d.aggregated == row.aggregated, "chunk \(index) aggregated")
            #expect(d.decoded == row.decoded, "chunk \(index) decoded")
            #expect(d.aggregatorRule?.rawValue == row.aggregator_rule, "chunk \(index) aggregator rule")
            #expect(d.stateMachineRule?.rawValue == row.state_machine_rule, "chunk \(index) state machine rule")
            #expect(d.reset?.reason.rawValue == row.reset_reason, "chunk \(index) reset")
            if let reset = d.reset {
                chain.contextDidReset(prefix: reset.prefix)
                resets += 1
            }
        }
        #expect(resets == rows.filter { $0.reset_reason != nil }.count)
    }

    /// Turn flows the fixtures do not reach: an eager end the user resumes after, then one confirmed
    /// by silence.
    @Test func eagerEndIsCancelledByVoiceAndConfirmedBySilence() {
        var machine = AtdTurnStateMachine()
        #expect(machine.step(.turnTaken) == (.turnTaken, nil))
        #expect(machine.step(.turnEndEager) == (.turnEndEager, nil))
        #expect(machine.step(.userSpeaking) == (.turnResumed, .resumedWritten))
        #expect(machine.step(.turnEndEager) == (.turnEndEager, nil))
        #expect(machine.step(.turnEndEager) == (.userSilent, .duplicateEagerMasked))
        #expect(machine.step(.userSilent) == (.userSilent, nil))
        #expect(machine.step(.userSilent) == (.turnEnd, .eagerConfirmTurnEnd))
        #expect(!machine.inTurn)
        // A turn end with no speech since the last commit is an orphan.
        #expect(machine.step(.turnEnd) == (.userSilent, .orphanTurnEndDropped))
    }
}
