import ASRIPC
import CohereKit
import Foundation
import NativeASR
import Testing
import YuwpVocabulary

@testable import ASRServerSupport
@testable import CohereASR

/// Verifies Cohere decoder dictionary biasing in `yuwp-asr`:
/// phrases from stream/batch requests and the dictionary reach Cohere's stop-time final pass
/// as `CohereBias(phrases:)` with CohereKit defaults, empty phrases pass `nil`, and live
/// window decoding always receives `bias: nil`.
@Suite("Cohere dictionary bias")
struct CohereBiasTests {
    @available(macOS 26, *)
    @Test func biasHelperUsesKitDefaultsAndMapsEmptyOrBlankToNil() {
        #expect(CohereKitTranscriber.bias(for: []) == nil)
        #expect(CohereKitTranscriber.bias(for: ["", "   ", "\n\t"]) == nil)

        let bias = CohereKitTranscriber.bias(for: ["Yuwp", "Oppi"])
        #expect(bias == CohereBias(phrases: ["Yuwp", "Oppi"]))
        #expect(bias?.weight == CohereBias.defaultWeight)
        #expect(bias?.weight == 2.0)
        #expect(bias?.budget == CohereBias.defaultBudget)
        #expect(bias?.budget == 2.0)
        #expect(bias?.firstTokenCap == CohereBias.defaultFirstTokenCap)
        #expect(bias?.cooldown == CohereBias.defaultCooldown)
    }

    @available(macOS 26, *)
    @Test(arguments: ["cohere-transcribe-2-nano", "cohere-transcribe-2"])
    func httpStreamPassesContextualStringsToFinalPassBiasAndKeepsLiveUnbiased(modelName: String) async throws {
        let engine = RecordingCohereEngine()
        let transcriber = makeCohereTranscriber(named: modelName, engine: engine)
        let manager = StreamingSessionManager(transcriber: transcriber)
        let context = makeRouteContext(manager: manager, descriptor: transcriber.descriptor)

        let created = routeRequest(
            HTTPRequest(
                method: "POST",
                path: "/v1/audio/transcriptions/stream",
                headers: ["content-type": "application/json"],
                body: try JSONSerialization.data(withJSONObject: [
                    "stream_config": ["contextual_strings": ["Yuwp", "Oppi"]],
                ])
            ),
            context: context
        )
        #expect(created.status == 200)
        let createdJSON = try jsonBody(created)
        #expect(createdJSON["context_applied"] as? Bool == true)
        let sid = try #require(createdJSON["session_id"] as? String)

        let fed = routeRequest(
            HTTPRequest(
                method: "POST",
                path: "/v1/audio/transcriptions/stream/\(sid)",
                headers: [:],
                body: speechPCM16(seconds: 1.0)
            ),
            context: context
        )
        #expect(fed.status == 200)

        let stopped = routeRequest(
            HTTPRequest(method: "DELETE", path: "/v1/audio/transcriptions/stream/\(sid)", headers: [:], body: Data()),
            context: context
        )
        #expect(stopped.status == 200)

        let liveBiases = await engine.decodeWindowBiases
        let batchBiases = await engine.transcribeBiases

        #expect(!liveBiases.isEmpty)
        #expect(liveBiases.allSatisfy { $0 == nil })
        #expect(batchBiases == [CohereBias(phrases: ["Yuwp", "Oppi"])])
    }

    @available(macOS 26, *)
    @Test(arguments: ["cohere-transcribe-2-nano", "cohere-transcribe-2"])
    func streamWithoutPhrasesPassesNilBiasToLiveAndFinalPass(modelName: String) async throws {
        let engine = RecordingCohereEngine()
        let transcriber = makeCohereTranscriber(named: modelName, engine: engine)
        let manager = StreamingSessionManager(transcriber: transcriber)
        let context = makeRouteContext(manager: manager, descriptor: transcriber.descriptor)

        let created = routeRequest(
            HTTPRequest(method: "POST", path: "/v1/audio/transcriptions/stream", headers: [:], body: Data()),
            context: context
        )
        #expect(created.status == 200)
        let createdJSON = try jsonBody(created)
        #expect(createdJSON["context_applied"] as? Bool == false)
        let sid = try #require(createdJSON["session_id"] as? String)

        _ = routeRequest(
            HTTPRequest(
                method: "POST",
                path: "/v1/audio/transcriptions/stream/\(sid)",
                headers: [:],
                body: speechPCM16(seconds: 1.0)
            ),
            context: context
        )
        _ = routeRequest(
            HTTPRequest(method: "DELETE", path: "/v1/audio/transcriptions/stream/\(sid)", headers: [:], body: Data()),
            context: context
        )

        let liveBiases = await engine.decodeWindowBiases
        let batchBiases = await engine.transcribeBiases

        #expect(!liveBiases.isEmpty)
        #expect(liveBiases.allSatisfy { $0 == nil })
        #expect(batchBiases == [nil])
    }

    @available(macOS 26, *)
    @Test func dictionaryHintsReachCohereFinalPassForAppAndStdioWhileDefaultHintsFalseSendsNil() async throws {
        let dictionary = try TempDictionary(phrases: ["Fable", "clanker farm"])
        defer { dictionary.remove() }

        let engine = RecordingCohereEngine()
        let transcriber = makeCohereTranscriber(named: "cohere-transcribe-2-nano", engine: engine)
        let manager = StreamingSessionManager(transcriber: transcriber, defaultHints: dictionary.source)
        let context = makeRouteContext(
            manager: manager,
            descriptor: transcriber.descriptor,
            defaultHints: dictionary.source
        )

        // 1. Empty HTTP create (Yuwp app HTTP path): server merges dictionary hints.
        let appHTTP = routeRequest(
            HTTPRequest(method: "POST", path: "/v1/audio/transcriptions/stream", headers: [:], body: Data()),
            context: context
        )
        let appHTTPSid = try #require(try jsonBody(appHTTP)["session_id"] as? String)
        #expect(try jsonBody(appHTTP)["context_applied"] as? Bool == true)
        _ = manager.feed(appHTTPSid, pcmData: speechPCM16(seconds: 0.8))
        _ = manager.stop(appHTTPSid)

        // 2. Stdio `create` (the app's default transport): the handler merges the
        //    dictionary after the client's phrases.
        func stdio(_ request: ASRIPCRequest, binary: Data = Data()) -> ASRIPCResponse {
            handleIPCRequest(
                request, binary: binary, mgr: manager,
                streamingModelName: "cohere-transcribe-2-nano", activeModelID: nil, batchRetranscribeEnabled: true
            )
        }
        let stdioCreated = stdio(ASRIPCRequest(id: 1, command: .create, contextualStrings: ["Yuwp"]))
        let stdioSid = try #require(stdioCreated.sessionID)
        #expect(stdio(ASRIPCRequest(id: 2, command: .feed, sessionID: stdioSid), binary: speechPCM16(seconds: 0.8)).ok)
        #expect(stdio(ASRIPCRequest(id: 3, command: .stop, sessionID: stdioSid)).ok)

        // 3. HTTP create with default_hints: false and no client phrases -> nil bias.
        let skipped = routeRequest(
            HTTPRequest(
                method: "POST",
                path: "/v1/audio/transcriptions/stream",
                headers: ["content-type": "application/json"],
                body: try JSONSerialization.data(withJSONObject: ["stream_config": ["default_hints": false]])
            ),
            context: context
        )
        let skippedSid = try #require(try jsonBody(skipped)["session_id"] as? String)
        #expect(try jsonBody(skipped)["context_applied"] as? Bool == false)
        _ = manager.feed(skippedSid, pcmData: speechPCM16(seconds: 0.8))
        _ = manager.stop(skippedSid)

        let liveBiases = await engine.decodeWindowBiases
        let batchBiases = await engine.transcribeBiases

        #expect(!liveBiases.isEmpty)
        #expect(liveBiases.allSatisfy { $0 == nil })
        #expect(batchBiases == [
            CohereBias(phrases: ["Fable", "clanker farm"]),
            CohereBias(phrases: ["Yuwp", "Fable", "clanker farm"]),
            nil,
        ])
    }

    @available(macOS 26, *)
    @Test(arguments: ["cohere-transcribe-2-nano", "cohere-transcribe-2"])
    func batchRequestPhrasesPassCohereBiasAndEmptyPassesNil(modelName: String) async throws {
        let engine = RecordingCohereEngine()
        let transcriber = makeCohereTranscriber(named: modelName, engine: engine)
        let audio = speechSamples(seconds: 0.5)

        _ = try transcriber.transcribe(audio: audio, request: BatchASRRequest(vocabularyHints: ["Yuwp", "CohereKit"]))
        _ = try transcriber.transcribe(audio: audio, request: BatchASRRequest(vocabularyHints: []))

        let batchBiases = await engine.transcribeBiases
        #expect(batchBiases == [
            CohereBias(phrases: ["Yuwp", "CohereKit"]),
            nil,
        ])
    }

    @available(macOS 26, *)
    @Test func realtimeItemOnCoherePassesDictionaryHintsToStopPassAndKeepsLiveUnbiased() async throws {
        let dictionary = try TempDictionary(phrases: ["Oppi", "Yuwp"])
        defer { dictionary.remove() }

        let engine = RecordingCohereEngine()
        let transcriber = makeCohereTranscriber(named: "cohere-transcribe-2", engine: engine)
        let manager = StreamingSessionManager(transcriber: transcriber, defaultHints: dictionary.source)

        let sid = try #require(manager.createRealtimeItem(
            language: nil, systemContext: nil, model: nil, liveLanguages: nil
        ))
        _ = manager.feedRealtimeItem(sid, pcmData: speechPCM16(seconds: 0.8))
        _ = manager.stop(sid)

        let liveBiases = await engine.decodeWindowBiases
        let batchBiases = await engine.transcribeBiases

        #expect(!liveBiases.isEmpty)
        #expect(liveBiases.allSatisfy { $0 == nil })
        #expect(batchBiases == [CohereBias(phrases: ["Oppi", "Yuwp"])])
    }

    /// The app's default setup: Nano live with a separate 2B `--batch-model`. The 2B
    /// final pass runs as a separate stop model and gets the bias; Nano decodes only
    /// live windows, unbiased.
    @available(macOS 26, *)
    @Test func nanoLiveWithSeparate2BFinalPassBiasesOnlyThe2BEngine() async throws {
        let liveEngine = RecordingCohereEngine()
        let finalEngine = RecordingCohereEngine()
        let live = makeCohereTranscriber(named: "cohere-transcribe-2-nano", engine: liveEngine)
        let final = makeCohereTranscriber(named: "cohere-transcribe-2", engine: finalEngine)
        let manager = StreamingSessionManager(transcriber: live, batchTranscriber: final)

        let created = manager.create(contextualStrings: ["Yuwp", "Oppi"])
        #expect(created.contextApplied == true)
        _ = manager.feed(created.sessionID, pcmData: speechPCM16(seconds: 0.8))
        let stopped = try #require(manager.stop(created.sessionID))
        #expect(stopped.batchModel == InstalledASRModel(descriptor: final.descriptor).id)

        let liveWindows = await liveEngine.decodeWindowBiases
        #expect(!liveWindows.isEmpty)
        #expect(liveWindows.allSatisfy { $0 == nil })
        #expect(await liveEngine.transcribeBiases.isEmpty)
        #expect(await finalEngine.decodeWindowBiases.isEmpty)
        #expect(await finalEngine.transcribeBiases == [CohereBias(phrases: ["Yuwp", "Oppi"])])
    }

    #if YUWP_INTERNAL_DIAGNOSTICS
    /// A Qwen3-ASR live model with a Cohere final pass: the real `StreamingSession`
    /// stop pass hands the session's hints to Cohere, which biases its decode.
    @available(macOS 26, *)
    @Test func qwenLiveWithCohereFinalPassBiasesTheCohereEngine() async throws {
        let engine = RecordingCohereEngine()
        let final = makeCohereTranscriber(named: "cohere-transcribe-2", engine: engine)
        let manager = StreamingSessionManager(
            transcriber: try SeededLiveModel(family: .qwen3ASR), batchTranscriber: final
        )

        let created = manager.create(contextualStrings: ["Yuwp", "Oppi"])
        #expect(created.contextApplied == true)
        let stopped = try #require(manager.stop(created.sessionID))
        #expect(stopped.text == "final text")
        #expect(await engine.transcribeBiases == [CohereBias(phrases: ["Yuwp", "Oppi"])])
    }
    #endif

    @available(macOS 26, *)
    @Test func cohereWithoutStopPassKeepsLiveUnbiasedAndReportsContextNotApplied() async throws {
        let engine = RecordingCohereEngine()
        let transcriber = makeCohereTranscriber(named: "cohere-transcribe-2-nano", engine: engine)
        let manager = StreamingSessionManager(transcriber: transcriber, batchRetranscribeEnabled: false)

        let created = manager.create(contextualStrings: ["Yuwp"])
        #expect(created.contextApplied == false)

        _ = manager.feed(created.sessionID, pcmData: speechPCM16(seconds: 0.8))
        _ = manager.stop(created.sessionID)

        let liveBiases = await engine.decodeWindowBiases
        let batchBiases = await engine.transcribeBiases

        #expect(!liveBiases.isEmpty)
        #expect(liveBiases.allSatisfy { $0 == nil })
        #expect(batchBiases.isEmpty)
    }

    // MARK: - Helpers

    @available(macOS 26, *)
    private func makeCohereTranscriber(named name: String, engine: RecordingCohereEngine) -> CohereKitTranscriber {
        let descriptor = ASRModelDescriptor(
            family: .cohereTranscribe2,
            directory: URL(fileURLWithPath: "/tmp/\(name)"),
            weightBytes: 1_000_000_000
        )
        return CohereKitTranscriber(descriptor: descriptor, engine: engine, preferredLanguages: ["en-US"])
    }

    private func makeRouteContext(
        manager: StreamingSessionManager,
        descriptor: ASRModelDescriptor,
        defaultHints: VocabularyHintSource? = nil
    ) -> ASRRouteContext {
        ASRRouteContext(
            manager: manager,
            aligner: nil,
            vad: nil,
            roles: ASRModelRoles(live: descriptor, batch: descriptor),
            batchRetranscribeEnabled: true,
            loadAudio: { _ in [] },
            defaultHints: defaultHints
        )
    }

    private func speechSamples(seconds: Double) -> [Float] {
        let count = Int(seconds * Double(ASRAudio.sampleRate))
        return (0 ..< count).map { i in
            0.2 * sinf(2 * .pi * 440 * Float(i) / Float(ASRAudio.sampleRate))
        }
    }

    private func speechPCM16(seconds: Double) -> Data {
        let samples = speechSamples(seconds: seconds)
        var data = Data(capacity: samples.count * 2)
        for sample in samples {
            var int16 = Int16(max(-1.0, min(1.0, sample)) * Float(Int16.max)).littleEndian
            withUnsafeBytes(of: &int16) { data.append(contentsOf: $0) }
        }
        return data
    }

    private func jsonBody(_ response: HTTPResponse) throws -> [String: Any] {
        try #require(try JSONSerialization.jsonObject(with: response.body) as? [String: Any])
    }
}

@available(macOS 26, *)
private actor RecordingCohereEngine: CohereLiveEngine {
    private(set) var transcribeBiases: [CohereBias?] = []
    private(set) var decodeWindowBiases: [CohereBias?] = []

    func transcribe(
        samples: [Float],
        language: String?,
        mode: String,
        suppressing: CohereSuppressedScripts,
        bias: CohereBias?
    ) async throws -> String {
        transcribeBiases.append(bias)
        return "final text"
    }

    func decodeWindow(
        samples: [Float],
        language: String?,
        mode: String,
        maxNewTokens: Int?,
        stopOnRepetition: Bool,
        captureActivations: Bool,
        scoring: Bool,
        suppressing: CohereSuppressedScripts,
        bias: CohereBias?
    ) async throws -> CohereWindowResult {
        decodeWindowBiases.append(bias)
        return CohereWindowResult(text: "live text")
    }
}

private struct TempDictionary {
    let root: URL
    let source: VocabularyHintSource

    init(phrases: [String]) throws {
        root = FileManager.default.temporaryDirectory.appendingPathComponent("cohere-bias-\(UUID().uuidString)")
        let yuwpURL = root.appendingPathComponent("yuwp.json")
        let oppiURL = root.appendingPathComponent("oppi.json")
        _ = try YuwpDictionaryFile(url: yuwpURL).add(phrases)
        source = VocabularyHintSource(yuwpURL: yuwpURL, oppiURL: oppiURL)
    }

    func remove() {
        try? FileManager.default.removeItem(at: root)
    }
}
