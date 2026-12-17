#if YUWP_INTERNAL_DIAGNOSTICS
import Foundation
import Testing
@testable import NativeASR

let seededLiveText = "a much longer live transcript that R2T2 streamed while the user spoke"

/// A real `StreamingSession` on a tiny Qwen3 model, seeded with `seconds` of speech
/// and its live text, so a stop runs the real finalize path: R2T2's stable prefix,
/// or Qwen3's rollback loop with its pause and stop batch passes. The session gets
/// the language, hints and system context it was created with, as
/// `Qwen3ASRTranscriber.makeLiveSession` passes them.
final class SeededLiveModel: LiveASRModel, @unchecked Sendable {
    let descriptor: ASRModelDescriptor
    private let tiny: Qwen3ASRTranscriber
    private let seconds: Int
    private let reply: String

    init(family: ASRModelFamily = .confucius4R2T2, seconds: Int = 2, reply: String = "from live") throws {
        descriptor = ASRModelDescriptor(family: family, directory: URL(fileURLWithPath: "/models/live"), weightBytes: 0)
        tiny = try makeTinyQwen3Transcriber()
        self.seconds = seconds
        self.reply = reply
    }

    func makeLiveSession(
        config: StreamConfig, language: String?, vocabularyHints: [String], systemContext: String?,
        batchTranscriber: (any BatchASRTranscriber)?
    ) -> any LiveTranscriptionSession {
        #expect(config.isStablePrefix == (descriptor.family == .confucius4R2T2))
        let session = StreamingSession(
            transcriber: tiny, batchTranscriber: batchTranscriber, config: config,
            language: language, vocabularyHints: vocabularyHints, systemContext: systemContext
        )
        session.seedStopTailTestState(
            sessionAndActiveSampleCount: seconds * ASRAudio.sampleRate,
            evidence: SpeechEvidence(
                hasSpeechActivityHints: true,
                vadSpeechDurationSec: SpeechEvidence.minimumVADSpeechDurationSec,
                energySpeechDurationSec: SpeechEvidence.minimumEnergySpeechDurationSec,
                peakAmplitude: SpeechEvidence.minimumPeakAmplitude
            ),
            liveText: seededLiveText
        )
        return session
    }

    func transcribe(audio: [Float], request: BatchASRRequest) throws -> TranscriptionResult {
        TranscriptionResult(text: reply, language: nil, audioDuration: 0, processingTime: 0)
    }

    func warmup() throws {}
}
#endif
