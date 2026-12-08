import Foundation
import Testing
@testable import ASRServerSupport
@testable import NativeASR

@Suite("ASR model registry")
struct ASRModelRegistryTests {
    // Qwen3-ASR and its R2T2 fine-tune ship the same config.json; only the
    // model card's lineage tells them apart, whatever the directory is called.
    @Test func r2t2IsResolvedFromModelCardLineageNotPath() throws {
        let r2t2 = try modelDirectory(
            named: "plain-name", config: qwen3ASRConfig,
            readme: "---\nlicense: other\nbase_model: netease-youdao/Confucius4-R2T2\nbase_model_relation: quantized\n---\n# R2T2"
        )
        let misleadingName = try modelDirectory(named: "Confucius4-R2T2-8bit", config: qwen3ASRConfig, readme: nil)
        let listedLineage = try modelDirectory(
            named: "listed", config: qwen3ASRConfig,
            readme: "---\nbase_model:\n  - \"netease-youdao/Confucius4-R2T2\"\n---\n"
        )

        #expect(try ASRModelDescriptor.resolve(at: r2t2).family == .confucius4R2T2)
        #expect(try ASRModelDescriptor.resolve(at: listedLineage).family == .confucius4R2T2)
        #expect(try ASRModelDescriptor.resolve(at: misleadingName).family == .qwen3ASR)
    }

    @Test func streamingModeFollowsTheResolvedFamily() throws {
        let r2t2 = try ASRModelDescriptor.resolve(at: modelDirectory(
            named: "r2t2", config: qwen3ASRConfig, readme: "---\nbase_model: netease-youdao/Confucius4-R2T2\n---\n"
        ))
        let qwen = try ASRModelDescriptor.resolve(at: modelDirectory(named: "qwen", config: qwen3ASRConfig, readme: nil))

        let r2t2Config = StreamConfig.forModel(r2t2)
        #expect(r2t2.capabilities.streaming == .stablePrefix)
        #expect(r2t2Config.decodeMode == .stablePrefix)
        #expect(r2t2Config.chunkSec == 0.16)
        #expect(r2t2Config.batchRetranscribe == false)

        let qwenConfig = StreamConfig.forModel(qwen, batchRetranscribe: true)
        #expect(qwen.capabilities.streaming == .rollback)
        #expect(qwenConfig.decodeMode == .rollbackBatch)
        #expect(qwenConfig.chunkSec == 1.75)
        #expect(qwenConfig.batchRetranscribe == true)
    }

    @Test func alignerAndUnknownCheckpointsAreNotTranscriptionModels() throws {
        let aligner = try modelDirectory(
            named: "aligner",
            config: ["model_type": "qwen3_asr", "thinker_config": ["classify_num": 5000]],
            readme: nil
        )
        let unknown = try modelDirectory(named: "whisper", config: ["model_type": "whisper"], readme: nil)

        #expect(throws: ASRModelDescriptorError.forcedAligner(aligner)) {
            try ASRModelDescriptor.resolve(at: aligner)
        }
        #expect(throws: ASRModelDescriptorError.unsupportedModelType("whisper", unknown)) {
            try ASRModelDescriptor.resolve(at: unknown)
        }
    }

    @Test func memoryEstimateCountsShardedWeightsBehindSymlinks() throws {
        let directory = try modelDirectory(named: "sharded", config: qwen3ASRConfig, readme: nil)
        let blob = directory.appendingPathComponent("blob")
        try Data(count: 3_000).write(to: blob)
        try Data(count: 2_000).write(to: directory.appendingPathComponent("model-00002-of-00002.safetensors"))
        try FileManager.default.createSymbolicLink(
            at: directory.appendingPathComponent("model-00001-of-00002.safetensors"), withDestinationURL: blob
        )

        #expect(try ASRModelDescriptor.resolve(at: directory).capabilities.approximateMemoryBytes == 5_000)
    }

    @Test func infoReportsEachRoleWithItsCapabilities() throws {
        let context = routeContext(roles: testRoles(live: "r2t2", liveFamily: .confucius4R2T2, batch: "qwen"))
        let response = routeRequest(HTTPRequest(method: "GET", path: "/v1/info", headers: [:], body: Data()), context: context)
        let json = try #require(try JSONSerialization.jsonObject(with: response.body) as? [String: Any])
        let roles = try #require(json["roles"] as? [String: [String: Any]])
        let live = try #require(roles["live"])
        let batch = try #require(roles["batch"])
        let liveCapabilities = try #require(live["capabilities"] as? [String: Any])

        #expect(live["model"] as? String == "r2t2")
        #expect(live["family"] as? String == "confucius4-r2t2")
        #expect(liveCapabilities["streaming"] as? String == "stable_prefix")
        #expect(liveCapabilities["speaker_labels"] as? Bool == false)
        #expect(batch["model"] as? String == "qwen")
        #expect(batch["family"] as? String == "qwen3-asr")
        #expect(json["final_accuracy_pass_model"] as? String == "qwen")
    }

    /// The experimental Cohere live role is exactly the opt-in: refused without
    /// it, accepted with it. Both directions are pinned, so a developer's exported
    /// `YUWP_EXPERIMENTAL_LIVE_COHERE` cannot flip either. The family's declared
    /// capabilities never move with it, and its live loop is the window re-decode.
    @Test func cohereFillsTheLiveRoleOnlyWhenTheOptInIsSet() throws {
        let directory = try modelDirectory(
            named: "cohere", config: ["model_type": "cohere_asr_v2"], readme: nil
        )
        let descriptor = try ASRModelDescriptor.resolve(at: directory)

        #expect(descriptor.capabilities.streaming == .none)
        #expect(descriptor.capabilities.batch)
        #expect(descriptor.capabilities.contextHints == false)
        #expect(throws: ASRModelRoleError.notStreamingCapable(descriptor)) {
            _ = try loadLiveTranscriber(at: directory, liveCohereOptIn: false)
        }

        #expect(StreamConfig.forModel(descriptor).decodeMode == .windowRedecode)
        // Accepted as the live role, then refused by the checkpoint load: the
        // directory holds config.json only.
        do {
            _ = try loadLiveTranscriber(at: directory, liveCohereOptIn: true)
            Issue.record("a checkpoint without weights cannot load")
        } catch {
            #expect(!(error is ASRModelRoleError), "live role accepted Cohere, load failed: \(error)")
        }
    }

    @Test func nemotronIsAnOfflineBatchFamilyThatCannotBeTheLiveModel() throws {
        let directory = try modelDirectory(named: "nemotron", config: ["model_type": "nemotron_transcribe"], readme: nil)
        let descriptor = try ASRModelDescriptor.resolve(at: directory)

        #expect(descriptor.family == .nemotronTranscribe)
        #expect(descriptor.capabilities.streaming == .none)
        #expect(descriptor.capabilities.batch)
        #expect(descriptor.capabilities.speakerLabels && descriptor.capabilities.translation)
        // Rejected from the config alone, before any weights load.
        #expect(throws: ASRModelRoleError.notStreamingCapable(descriptor)) {
            try loadLiveTranscriber(at: directory)
        }
    }

    @Test func nemotronHasNativeTimestampsOnlyWithItsTimestampHeadSidecar() throws {
        let directory = try modelDirectory(named: "nemotron", config: ["model_type": "nemotron_transcribe"], readme: nil)
        #expect(try ASRModelDescriptor.resolve(at: directory).capabilities.nativeTimestamps == false)

        let head = directory.appendingPathComponent(ASRModelDescriptor.timestampHeadDirectory)
        try FileManager.default.createDirectory(at: head, withIntermediateDirectories: true)
        for file in ["ctc_timestamp.safetensors", "tokenizer.json"] {
            try Data().write(to: head.appendingPathComponent(file))
        }
        #expect(try ASRModelDescriptor.resolve(at: directory).capabilities.nativeTimestamps)
        // A Qwen3-ASR checkpoint never gains them from a stray directory.
        let qwen = try modelDirectory(named: "qwen", config: qwen3ASRConfig, readme: nil)
        try FileManager.default.createDirectory(
            at: qwen.appendingPathComponent(ASRModelDescriptor.timestampHeadDirectory), withIntermediateDirectories: true
        )
        #expect(try ASRModelDescriptor.resolve(at: qwen).capabilities.nativeTimestamps == false)
    }

    @Test func nativeTimestampsTimeSubtitlesByDefaultAndTheRequestCanAskForTheAligner() throws {
        let manager = RecordingBatchManager()
        let context = routeContext(roles: testRoles(live: "qwen", batch: "nemotron", batchFamily: .nemotronTranscribe,
                                                    batchTimestampHead: true), manager: manager)
        let info = try #require(try JSONSerialization.jsonObject(
            with: routeRequest(HTTPRequest(method: "GET", path: "/v1/info", headers: [:], body: Data()), context: context).body
        ) as? [String: Any])
        #expect(info["timestamp_source"] as? String == "native")

        let srt = routeRequest(batchRequest(fields: ["response_format": "srt"]), context: context)
        #expect(srt.status == 200)
        #expect(String(decoding: srt.body, as: UTF8.self).contains("00:00:00,100 --> 00:00:00,600\ntimed text"))
        #expect(manager.timedTranscripts == [nil])
        #expect(manager.tasks.isEmpty)  // one native pass, no separate ASR call

        // No aligner was loaded, so asking for it names the parameter.
        let aligner = routeRequest(batchRequest(fields: ["response_format": "srt", "timestamp_source": "aligner"]),
                                   context: context)
        let error = try #require(
            (try JSONSerialization.jsonObject(with: aligner.body) as? [String: Any])?["error"] as? [String: Any]
        )
        #expect(aligner.status == 400 && error["param"] as? String == "timestamp_source")
    }

    @Test(arguments: [
        (["timestamp_source": "native"], "does not support"),
        (["timestamp_source": "ctc"], "Supported values"),
        (["timestamp_source": "native", "response_format": "text"], "response_format"),
        (["timestamp_source": "aligner", "translate_to": "German"], "translate_to"),
    ])
    func timestampSourceErrorsNameTheParameter(fields: [String: String], message: String) throws {
        let manager = RecordingBatchManager()
        // A Nemotron checkpoint without its timestamp head has no native timestamps.
        let context = routeContext(roles: testRoles(live: "qwen", batch: "nemotron", batchFamily: .nemotronTranscribe),
                                   manager: manager)
        let response = routeRequest(batchRequest(fields: fields), context: context)
        let error = try #require(
            (try JSONSerialization.jsonObject(with: response.body) as? [String: Any])?["error"] as? [String: Any]
        )
        #expect(response.status == 400)
        #expect(error["param"] as? String == "timestamp_source")
        #expect((error["message"] as? String)?.contains(message) == true)
        #expect(manager.tasks.isEmpty && manager.timedTranscripts.isEmpty)
    }

    /// Qwen3-ASR and R2T2 declare language names, Cohere declares codes and the
    /// Nemotron export declares none; clients compare one code form for all.
    @Test func languagesAreNormalisedCodesForEveryFamily() throws {
        var qwenConfig = qwen3ASRConfig
        qwenConfig["support_languages"] = ["Chinese", "English", "Cantonese", "Japanese", "Swedish", "Filipino"]
        let qwen = try modelDirectory(named: "qwen", config: qwenConfig, readme: nil)
        #expect(try ASRModelDescriptor.resolve(at: qwen).languages == ["zh", "en", "yue", "ja", "sv", "fil"])

        let cohere = try modelDirectory(named: "cohere", config: ["model_type": "cohere_asr_v2"], readme: nil)
        try JSONSerialization.data(withJSONObject: [
            "prompt_slots": ["language": ["values": ["ar", "ja", "zh"], "auto": "unklang"]],
        ]).write(to: cohere.appendingPathComponent("processor_config.json"))
        #expect(try ASRModelDescriptor.resolve(at: cohere).languages == ["ar", "ja", "zh"])

        let nemotron = try modelDirectory(named: "nemotron", config: ["model_type": "nemotron_transcribe"], readme: nil)
        let nemotronLanguages = try ASRModelDescriptor.resolve(at: nemotron).languages
        #expect(nemotronLanguages.count == 40 && nemotronLanguages.contains("ja") && nemotronLanguages.contains("zh"))
        let codeShape = nemotronLanguages.allSatisfy { (2 ... 3).contains($0.count) && $0 == $0.lowercased() }
        #expect(codeShape)
    }

    @Test func hfSnapshotIsNamedByRepoNotRevision() {
        let snapshot = URL(fileURLWithPath: "/hub/models--nativ-community--Nemotron-4bit/snapshots/c47153ca")
        #expect(ASRModelDescriptor(family: .nemotronTranscribe, directory: snapshot, weightBytes: 0).name
            == "nativ-community--Nemotron-4bit")
    }

    @Test func batchModelWithTheCapabilityReceivesTheTask() throws {
        let manager = RecordingBatchManager()
        let context = routeContext(
            roles: testRoles(live: "qwen", batch: "nemotron", batchFamily: .nemotronTranscribe), manager: manager
        )

        let labels = routeRequest(batchRequest(fields: ["speaker_labels": "true"]), context: context)
        let translation = routeRequest(
            batchRequest(fields: ["translate_to": "German", "response_format": "text"]), context: context
        )

        #expect(labels.status == 200)
        #expect(translation.status == 200)
        #expect(manager.tasks == [.speakerLabels, .translate(to: "German")])
    }

    @Test func speakerLabelsAndTranslationCannotBeSubtitled() throws {
        let manager = RecordingBatchManager()
        let context = routeContext(
            roles: testRoles(live: "qwen", batch: "nemotron", batchFamily: .nemotronTranscribe), manager: manager
        )
        for (field, value) in [("speaker_labels", "true"), ("translate_to", "German")] {
            let response = routeRequest(batchRequest(fields: [field: value, "response_format": "srt"]), context: context)
            let json = try #require(try JSONSerialization.jsonObject(with: response.body) as? [String: Any])
            let error = try #require(json["error"] as? [String: Any])
            #expect(response.status == 400)
            #expect(error["param"] as? String == field)
        }
        #expect(manager.tasks.isEmpty)
    }

    @Test(arguments: [("speaker_labels", "true"), ("translate_to", "German")])
    func batchRequestForMissingCapabilityIsRejectedNamingTheParameter(field: String, value: String) throws {
        let manager = RecordingBatchManager()
        let response = routeRequest(
            batchRequest(fields: [field: value]),
            context: routeContext(roles: testRoles(live: "qwen"), manager: manager)
        )
        let json = try #require(try JSONSerialization.jsonObject(with: response.body) as? [String: Any])
        let error = try #require(json["error"] as? [String: Any])

        #expect(response.status == 400)
        #expect(error["param"] as? String == field)
        #expect((error["message"] as? String)?.contains("qwen3-asr") == true)
        #expect(manager.tasks.isEmpty)
    }
}

// MARK: - Helpers shared with other route tests

func testRoles(
    live: String,
    liveFamily: ASRModelFamily = .qwen3ASR,
    batch: String? = nil,
    batchFamily: ASRModelFamily = .qwen3ASR,
    batchTimestampHead: Bool = false
) -> ASRModelRoles {
    ASRModelRoles(
        live: ASRModelDescriptor(family: liveFamily, directory: URL(fileURLWithPath: "/models/\(live)"), weightBytes: 0),
        batch: batch.map {
            ASRModelDescriptor(family: batchFamily, directory: URL(fileURLWithPath: "/models/\($0)"), weightBytes: 0,
                               hasTimestampHead: batchTimestampHead)
        }
    )
}

private nonisolated(unsafe) let qwen3ASRConfig: [String: Any] = [
    "model_type": "qwen3_asr",
    "thinker_config": ["model_type": "qwen3_asr", "text_config": ["model_type": "qwen3"]],
]

private func modelDirectory(named name: String, config: [String: Any], readme: String?) throws -> URL {
    let directory = FileManager.default.temporaryDirectory
        .appendingPathComponent("yuwp-registry-\(UUID().uuidString)", isDirectory: true)
        .appendingPathComponent(name, isDirectory: true)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    try JSONSerialization.data(withJSONObject: config).write(to: directory.appendingPathComponent("config.json"))
    if let readme {
        try Data(readme.utf8).write(to: directory.appendingPathComponent("README.md"))
    }
    return directory
}

private func routeContext(roles: ASRModelRoles, manager: RecordingBatchManager = RecordingBatchManager()) -> ASRRouteContext {
    ASRRouteContext(
        manager: manager,
        aligner: nil,
        vad: nil,
        roles: roles,
        batchRetranscribeEnabled: true,
        loadAudio: { _ in Array(repeating: 0, count: 16_000) }
    )
}

private func batchRequest(fields: [String: String]) -> HTTPRequest {
    let boundary = "Boundary-\(UUID().uuidString)"
    var body = ""
    for (name, value) in fields.sorted(by: { $0.key < $1.key }) {
        body += "--\(boundary)\r\nContent-Disposition: form-data; name=\"\(name)\"\r\n\r\n\(value)\r\n"
    }
    body += "--\(boundary)\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\n"
    body += "Content-Type: audio/wav\r\n\r\n\u{0}\r\n--\(boundary)--\r\n"
    return HTTPRequest(
        method: "POST",
        path: "/v1/audio/transcriptions",
        headers: ["content-type": "multipart/form-data; boundary=\(boundary)"],
        body: Data(body.utf8)
    )
}

final class RecordingBatchManager: ASRServing, @unchecked Sendable {
    var tasks: [BatchASRTask] = []

    let models = ASRModelPool()
    func batchService(for model: InstalledASRModel) throws -> any BatchTranscriptionServing { self }

    func create(language: String?, contextualStrings: [String], endpointingMs: Int?, model: String?) -> SessionCreateResult {
        SessionCreateResult(sessionID: "sid", contextApplied: false)
    }
    func feed(_ sid: String, pcmData: Data) -> [String: Any]? { nil }
    func stop(_ sid: String) -> [String: Any]? { nil }
    func discard(_ sid: String) -> Bool { false }

    func transcribeAudio(audio: [Float], language: String?, temperature: Float) throws -> TranscriptionResult {
        TranscriptionResult(text: "", language: language, audioDuration: 0, processingTime: 0)
    }

    func transcribeChunk(audio: [Float], language: String?, temperature: Float, task: BatchASRTask) throws -> TranscriptionResult {
        tasks.append(task)
        return TranscriptionResult(text: "text", language: language, audioDuration: 1, processingTime: 0)
    }

    func subtitleItems(
        audio: [Float], transcript: String?, language: String?, temperature: Float, aligner: ForcedAligner
    ) throws -> (transcript: String, language: String, items: [ForcedAlignItem]) {
        ("", language ?? "English", [])
    }

    var timedTranscripts: [String?] = []

    func nativeTimedItems(
        audio: [Float], transcript: String?, language: String?, temperature: Float
    ) throws -> TimedTranscription {
        timedTranscripts.append(transcript)
        let text = transcript ?? "timed text"
        return TimedTranscription(
            result: TranscriptionResult(text: text, language: language, audioDuration: 1, processingTime: 0),
            items: [ForcedAlignItem(text: text, startTime: 0.1, endTime: 0.6)]
        )
    }
}
