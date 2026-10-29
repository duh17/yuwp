@preconcurrency import MLX
import Testing
@testable import yuwp_tts

@Suite("TTS server inference gate")
struct InferenceGateTests {
    /// Prompts of different lengths free buffers of one-off sizes that MLX would otherwise keep
    /// cached; an idle server held tens of GB of them on top of its weights.
    @Test func lastRequestOutReturnsMLXCachedBuffers() async {
        let gate = InferenceGate()
        await gate.enter()
        for rows in [1_000, 1_700, 2_900, 4_100] {
            let activation = MLXArray.ones([rows, 8_192]) * 2
            eval(activation)
        }
        await gate.leave()
        #expect(MLX.Memory.cacheMemory < 64 << 20)
    }
}
