import DictationCore
import Foundation
import NativeASR
import Testing
@testable import ASRServerSupport

/// yuwp-asr's stream updates replay synthetic engine step sequences (public
/// text only) and check the wire output matches 9b0cd34's builder.
///
/// The `cohere-resumed-step-pause-pass` fixture's expected text fields are
/// 9b0cd34's `transcriptPayload` output for that engine state: its body was
/// extracted from `git show 9b0cd34:Sources/ASRServerSupport/ServerRuntime.swift`
/// and run in a scratch Swift script with finalText "so I think that we should",
/// committedSegmentText "so I think", activeSegmentText "that we should". Its
/// `pause_pass` field is that step's revision converted by `DictationRevision`.
@Suite("ASR stream take state")
struct ASRStreamTakeTests {
    private static let fixturesDirectory = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()
        .appendingPathComponent("fixtures", isDirectory: true)

    private struct RecordedSequences: Decodable {
        let sequences: [RecordedSequence]
    }

    private struct RecordedSequence: Decodable {
        let name: String
        let steps: [RecordedStep]
    }

    private struct RecordedStep: Decodable {
        let kind: String
        let state: RecordedState
        let expected: ASRStreamWire.Update
    }

    private struct RecordedState: Decodable {
        let text: String
        let committedText: String
        let activeText: String
        let batchCorrected: Bool
        let stopPassAdopted: Bool
        let words: [ASRStreamWire.Word]?
        let pausePass: RecordedPausePass?

        enum CodingKeys: String, CodingKey {
            case text
            case committedText = "committed_text"
            case activeText = "active_text"
            case batchCorrected = "batch_corrected"
            case stopPassAdopted = "stop_pass_adopted"
            case words
            case pausePass = "pause_pass"
        }
    }

    private struct RecordedPausePass: Decodable {
        let liveText: String
        let revisedText: String
        let characterStart: Int
        let characterSettledPrefix: Int
        let durationMs: Double

        enum CodingKeys: String, CodingKey {
            case liveText = "live_text"
            case revisedText = "revised_text"
            case characterStart = "character_start"
            case characterSettledPrefix = "character_settled_prefix"
            case durationMs = "duration_ms"
        }
    }

    @Test("Recorded step sequences keep the same wire fields and values")
    func recordedStepSequencesKeepTheirWireOutput() throws {
        let data = try Data(
            contentsOf: Self.fixturesDirectory.appendingPathComponent("asr-stream-recorded-sequences.json")
        )
        let recorded = try JSONDecoder().decode(RecordedSequences.self, from: data)
        let schema = try ASRStreamSchema(
            data: try Data(
                contentsOf: Self.fixturesDirectory
                    .appendingPathComponent("wire/asr-stream/schema.json")
            )
        )
        #expect(recorded.sequences.count == 5)

        for sequence in recorded.sequences {
            let live = RecordedLiveModel(name: "recorded-\(sequence.name)")
            let batch = MockBatchTranscriber(name: "capture-batch", text: "Hello world.")
            let manager = StreamingSessionManager(
                transcriber: live, batchTranscriber: batch, chunkSec: 0.2
            )
            let context = ASRRouteContext(
                manager: manager,
                aligner: nil,
                vad: nil,
                roles: ASRModelRoles(live: live.descriptor, batch: batch.descriptor),
                batchRetranscribeEnabled: true,
                loadAudio: { _ in [] }
            )
            let create = routeRequest(
                HTTPRequest(method: "POST", path: "/v1/audio/transcriptions/stream", headers: [:], body: Data()),
                context: context
            )
            #expect(create.status == 200)
            let created = try JSONDecoder().decode(ASRStreamWire.CreateResponse.self, from: create.body)
            let session = live.session
            let chunk = Data(repeating: 0, count: 6_400)

            for (index, step) in sequence.steps.enumerated() {
                session.text = step.state.text
                session.committed = step.state.committedText
                session.active = step.state.activeText
                session.batchCorrected = step.state.batchCorrected
                session.words = (step.state.words ?? []).map {
                    LiveWord(word: $0.word, start: $0.start, end: $0.end)
                }
                session.stopPassAdopted = step.state.stopPassAdopted
                session.pausePass = step.state.pausePass.map {
                    LivePausePass(
                        liveText: $0.liveText,
                        revisedText: $0.revisedText,
                        characterStart: $0.characterStart,
                        characterSettledPrefix: $0.characterSettledPrefix,
                        durationMs: $0.durationMs
                    )
                }

                let response: HTTPResponse
                switch step.kind {
                case "feed":
                    response = routeRequest(
                        HTTPRequest(
                            method: "POST",
                            path: "/v1/audio/transcriptions/stream/\(created.sessionID)",
                            headers: [:],
                            body: chunk
                        ),
                        context: context
                    )
                case "stop":
                    response = routeRequest(
                        HTTPRequest(
                            method: "DELETE",
                            path: "/v1/audio/transcriptions/stream/\(created.sessionID)",
                            headers: [:],
                            body: Data()
                        ),
                        context: context
                    )
                default:
                    Issue.record("Unknown recorded step kind \(step.kind)")
                    continue
                }
                #expect(response.status == 200, "\(sequence.name) step \(index) failed")
                let actual = try JSONDecoder().decode(ASRStreamWire.Update.self, from: response.body)
                try schema.validate(response.body, as: "Update")
                #expect(
                    actual == step.expected,
                    "\(sequence.name) \(step.kind) step \(index) changed the wire output"
                )
            }
        }
    }
}

private final class RecordedLiveModel: LiveASRModel, @unchecked Sendable {
    let descriptor: ASRModelDescriptor
    let session = RecordedLiveSession()

    init(name: String) {
        descriptor = ASRModelDescriptor(
            family: .qwen3ASR,
            directory: URL(fileURLWithPath: "/models/\(name)"),
            weightBytes: 0
        )
    }

    func makeLiveSession(
        config: StreamConfig,
        language: String?,
        vocabularyHints: [String],
        systemContext: String?,
        batchTranscriber: (any BatchASRTranscriber)?
    ) -> any LiveTranscriptionSession {
        session.batch = batchTranscriber
        return session
    }

    func transcribe(audio: [Float], request: BatchASRRequest) throws -> TranscriptionResult {
        TranscriptionResult(text: "live", language: request.language, audioDuration: 0, processingTime: 0)
    }

    func warmup() throws {}
}

private final class RecordedLiveSession: LiveTranscriptionSession, @unchecked Sendable {
    var text = ""
    var committed = ""
    var active = ""
    var batchCorrected = false
    var words: [LiveWord] = []
    var stopPassAdopted = false
    var pausePass: LivePausePass?
    var batch: (any BatchASRTranscriber)?

    func processChunk(_ audioChunk: [Float], speechHint: SpeechActivityHint?) -> ChunkResult {
        ChunkResult(
            text: text, isPartial: true, batchCorrected: batchCorrected, pausePass: pausePass
        )
    }

    func committedSegmentText() -> String { committed }
    func activeSegmentText() -> String { active }
    func finalText() -> String { text }
    var committedWords: [LiveWord] { words }
    var processedChunkCount: Int { 0 }

    func finishOnStop(pendingAudio: [Float], speechHint: SpeechActivityHint?) -> StopFinishResult {
        var adopted = false
        if stopPassAdopted, let batch,
           let result = try? batch.transcribe(audio: pendingAudio, request: BatchASRRequest()) {
            text = result.text
            committed = result.text
            active = ""
            adopted = true
        }
        return StopFinishResult(
            text: text,
            skippedProvisionalDecode: false,
            usedFallbackDecode: false,
            pendingSampleCount: pendingAudio.count,
            sessionSampleCount: 0,
            stopPassAdopted: adopted
        )
    }

    func finalize() -> String { finishOnStop(pendingAudio: [], speechHint: nil).text }
}
