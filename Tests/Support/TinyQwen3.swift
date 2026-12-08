#if YUWP_INTERNAL_DIAGNOSTICS
import Foundation
@testable import NativeASR

/// A Qwen3-ASR transcriber small enough to build in memory, for driving a real
/// `StreamingSession` through its stop path.
func makeTinyQwen3Transcriber(
    modelDirectory: URL = URL(fileURLWithPath: "/tmp/yuwp-stop-tail-test", isDirectory: true)
) throws -> Qwen3ASRTranscriber {
    let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: dir) }
    let vocab: [String: Int] = [
        "h": 1,
        "i": 2,
        "<asr_text>": Qwen3ASRTokenizer.asrText,
    ]
    let vocabData = try JSONSerialization.data(withJSONObject: vocab, options: [.sortedKeys])
    try vocabData.write(to: dir.appendingPathComponent("vocab.json"))
    try Data("#version: 0.2\n".utf8).write(to: dir.appendingPathComponent("merges.txt"))
    return Qwen3ASRTranscriber.testingTranscriber(
        model: Qwen3ASRModel(config: Qwen3ASRConfig(
            audioConfig: AudioEncoderConfig(
                encoderLayers: 0, encoderAttentionHeads: 2, encoderFfnDim: 64,
                dModel: 32, outputDim: 32, downsampleHiddenSize: 8
            ),
            textConfig: TextDecoderConfig(
                vocabSize: 64, hiddenSize: 32, intermediateSize: 64,
                numHiddenLayers: 1, numAttentionHeads: 4, numKeyValueHeads: 2,
                headDim: 8, tieWordEmbeddings: true
            )
        )),
        tokenizer: try Qwen3ASRTokenizer.load(from: dir),
        modelDirectory: modelDirectory
    )
}
#endif
