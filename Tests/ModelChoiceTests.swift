import Foundation
import Testing
@testable import ASRServerSupport
@testable import NativeASR

/// Per-request model choice, the model pool and `/v1/models`, driven through the
/// real routes and session manager with stand-in transcribers.
@Suite("Model choice")
struct ModelChoiceTests {
    // MARK: Pool

    @Test func onDemandModelsAreEvictedLeastRecentlyUsedAndKeptModelsNeverAre() throws {
        let loads = LoadLog()
        let live = StubModel(descriptor: descriptor("live", gigabytes: 4))
        let (a, b, c) = (installed("a", gigabytes: 3), installed("b", gigabytes: 3), installed("c", gigabytes: 3))
        let pool = ASRModelPool(
            budgetBytes: gigabytes(10), keptLoaded: [live], discover: { [a, b, c] }, load: loads.load
        )

        _ = try pool.lease(a)
        _ = try pool.lease(b)
        _ = try pool.lease(a)  // b is now the least recently used
        _ = try pool.lease(c)  // 4 + 3 + 3 + 3 > 10
        #expect(pool.isLoaded(a) && !pool.isLoaded(b) && pool.isLoaded(c))
        #expect(pool.isLoaded(InstalledASRModel(descriptor: live.descriptor)))

        _ = try pool.lease(b)  // loads again and evicts a
        #expect(!pool.isLoaded(a) && pool.isLoaded(b) && pool.isLoaded(c))
        #expect(loads.names == ["a", "b", "c", "b"])
        #expect(pool.keptLoadedIDs == ["live"])
    }

    /// Switching between two on-demand models evicts the idle one before the next
    /// loads, so the weights in memory never pass the budget.
    @Test func switchingOnDemandModelsNeverHoldsMoreThanTheBudget() throws {
        let loads = LoadLog()
        let live = StubModel(descriptor: descriptor("live", gigabytes: 4))
        let (a, b) = (installed("a", gigabytes: 5), installed("b", gigabytes: 5))
        let pool = ASRModelPool(budgetBytes: gigabytes(10), keptLoaded: [live], discover: { [a, b] }, load: loads.load)

        _ = try pool.lease(a)
        _ = try pool.lease(b)
        _ = try pool.lease(a)
        #expect(loads.names == ["a", "b", "a"])
        #expect(gigabytes(4) + loads.peakResidentBytes <= gigabytes(10))
    }

    /// A request between chunks still uses its model: another request's load must
    /// not evict it, and a third request for it reuses the copy in memory.
    @Test func aModelInUseIsNeitherEvictedNorLoadedTwice() throws {
        let server = TestServer(
            discovered: [installed("a", gigabytes: 5), installed("b", gigabytes: 5), installed("c", gigabytes: 5)],
            budgetGigabytes: 8
        )
        let models = server.manager.models
        let (a, b, c) = (
            try #require(models.model(named: "a")), try #require(models.model(named: "b")),
            try #require(models.model(named: "c"))
        )

        do {
            let first = try server.manager.batchService(for: a)
            let second = try server.manager.batchService(for: b)
            #expect(models.isLoaded(a))
            let third = try server.manager.batchService(for: a)
            #expect(server.loads.names == ["a", "b"])
            withExtendedLifetime((first, second, third)) {}
        }

        // Idle again, both make room for the next model.
        _ = try server.manager.batchService(for: c)
        #expect(server.loads.names == ["a", "b", "c"])
        #expect(!models.isLoaded(a) && !models.isLoaded(b) && models.isLoaded(c))
        #expect(server.loads.models.map(\.id) == ["c"])
    }

    @Test func aModelLargerThanTheBudgetIsRefusedUnlessItIsKeptLoaded() throws {
        let loads = LoadLog()
        let big = installed("big", gigabytes: 12)
        let kept = StubModel(descriptor: descriptor("kept-big", gigabytes: 12))
        let pool = ASRModelPool(budgetBytes: gigabytes(10), keptLoaded: [kept], discover: { [big] }, load: loads.load)

        #expect(throws: ASRModelPoolError.exceedsBudget(id: "big", weightBytes: gigabytes(12), budgetBytes: gigabytes(10))) {
            _ = try pool.lease(big)
        }
        #expect(loads.names.isEmpty)
        let keptModel = InstalledASRModel(descriptor: kept.descriptor)
        #expect(pool.refusal(for: keptModel) == nil)
        #expect(try pool.lease(keptModel).transcriber === kept)
    }

    @Test func requestsNameModelsByIdRepoOrDirectoryAndNanoNeverAnswersForTwoB() {
        let nano = InstalledASRModel(descriptor: ASRModelDescriptor(
            family: .cohereTranscribe2,
            directory: URL(fileURLWithPath: "/hub/models--CohereLabs--cohere-transcribe-2.0-nano/snapshots/5c711e6"),
            weightBytes: 0
        ))
        let pool = ASRModelPool(discover: { [nano] })
        #expect(nano.id == "cohere-transcribe-2-nano")
        for name in ["cohere-transcribe-2-nano", "CohereLabs/cohere-transcribe-2.0-nano", "CohereLabs--cohere-transcribe-2.0-nano"] {
            #expect(pool.model(named: name) == nano, "\(name)")
        }
        #expect(pool.model(named: "cohere-transcribe-2") == nil)
        #expect(pool.model(named: "CohereLabs/cohere-transcribe-2.0") == nil)
    }

    /// Keep-loaded models resolve at startup but load once the server is up: until
    /// then it answers, dictates, and lists them as kept but not loaded. One that is
    /// missing, unreadable or fails to load is logged and skipped.
    @Test func keepLoadedModelsLoadAfterTheServerIsUpAndBadOnesAreSkipped() throws {
        var logged: [String] = []
        let kept = resolveKeptModels(
            ["missing", "unreadable", "broken", "cohere", "/models/live"],
            roles: [descriptor("live")],
            resolve: { $0 == "missing" ? nil : URL(fileURLWithPath: $0.hasPrefix("/") ? $0 : "/models/\($0)") },
            describe: { url in
                guard url.lastPathComponent != "unreadable" else { throw ASRModelDescriptorError.missingConfig(url) }
                return descriptor(url.lastPathComponent, family: .cohereTranscribe2)
            },
            log: { logged.append($0) }
        )
        #expect(kept.map(\.id) == ["broken", "cohere"])
        #expect(logged.count == 2)

        let server = TestServer(discovered: [], keepLoaded: kept, loads: LoadLog(failingLoads: ["broken"]))
        let before = try listedModels(server)
        #expect(before["cohere"]?["keep_loaded"] as? Bool == true)
        #expect(before["cohere"]?["loaded"] as? Bool == false)
        let sid = server.manager.create().sessionID
        #expect(server.manager.stop(sid)?["text"] as? String == "from batch")
        #expect(server.loads.names.isEmpty)

        server.manager.loadKeptModels()
        #expect(server.loads.names == ["cohere"])
        let after = try listedModels(server)
        #expect(after["cohere"]?["loaded"] as? Bool == true)
        #expect(after["broken"]?["loaded"] as? Bool == false)
    }

    /// A `--batch-model` that is missing, fails to load or needs more than the model
    /// memory budget leaves the live model as the batch role, logged, and the server
    /// still serves. One that loads takes the role; the live model's own path reuses it.
    @Test func aBatchModelThatCannotServeLeavesTheLiveModelAsTheBatchRole() throws {
        let live = MockLiveASRModel(name: "live")
        var logged: [String] = []
        var loaded: [String] = []
        func role(_ path: String, budgetGigabytes: Double = 100) -> any BatchASRTranscriber {
            loadBatchRole(
                path: path, live: live, liveDirectory: live.descriptor.directory, budgetBytes: gigabytes(budgetGigabytes),
                describe: { url in
                    guard url.lastPathComponent != "missing" else { throw ASRModelDescriptorError.missingConfig(url) }
                    return descriptor(url.lastPathComponent, family: .cohereTranscribe2, gigabytes: 4)
                },
                load: { model in
                    loaded.append(model.name)
                    guard model.name != "broken" else { throw ASRModelRoleError.notBatchCapable(model) }
                    return StubModel(descriptor: model)
                },
                log: { logged.append($0) }
            )
        }

        #expect(role("/models/missing").descriptor == live.descriptor)
        #expect(role("/models/broken").descriptor == live.descriptor)
        #expect(role("/models/cohere", budgetGigabytes: 2).descriptor == live.descriptor)
        #expect(loaded == ["broken"])
        #expect(logged.count == 3)
        #expect(role("/models/live").descriptor == live.descriptor)
        #expect(role("/models/cohere").descriptor.name == "cohere")
        #expect(loaded == ["broken", "cohere"])
        #expect(logged.count == 3)

        // The real reader on a path with no checkpoint.
        let unreadable = loadBatchRole(
            path: "/nonexistent/yuwp-batch-model", live: live, liveDirectory: live.descriptor.directory,
            budgetBytes: gigabytes(100), log: { logged.append($0) }
        )
        #expect(unreadable.descriptor == live.descriptor)
    }

    /// A path that reaches a checkpoint through a symlink is the same model.
    @Test func aSymlinkedCheckpointIsTheSameModel() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let real = root.appendingPathComponent("real")
        let link = root.appendingPathComponent("link")
        try FileManager.default.createDirectory(at: real, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: real)

        let kept = StubModel(descriptor: ASRModelDescriptor(family: .cohereTranscribe2, directory: real, weightBytes: 0))
        let viaLink = InstalledASRModel(descriptor: ASRModelDescriptor(family: .cohereTranscribe2, directory: link, weightBytes: 0))
        let pool = ASRModelPool(keptLoaded: [kept], discover: { [viaLink] })
        #expect(pool.installedModels().count == 1)
        #expect(pool.isLoaded(viaLink))
    }

    // MARK: Per-request model

    @Test func aRequestedModelRunsTheRequestAndEveryFormatNamesIt() throws {
        let server = TestServer(discovered: [installed("nemotron", family: .nemotronTranscribe, timestampHead: true)])

        let json = server.batch(["model": "nemotron"])
        #expect(json.status == 200)
        #expect(try body(json)["text"] as? String == "from nemotron")
        #expect(try body(json)["model"] as? String == "nemotron")
        #expect(header(json, "X-Yuwp-Model") == "nemotron")

        let text = server.batch(["model": "nemotron", "response_format": "text"])
        #expect(String(decoding: text.body, as: UTF8.self) == "from nemotron")
        #expect(header(text, "X-Yuwp-Model") == "nemotron")

        // The configured batch role takes no timestamps; the requested model has its own head.
        let srt = server.batch(["model": "nemotron", "response_format": "srt"])
        #expect(srt.status == 200)
        #expect(String(decoding: srt.body, as: UTF8.self).contains("timed"))
        #expect(header(srt, "X-Yuwp-Model") == "nemotron")

        let configured = server.batch([:])
        #expect(try body(configured)["text"] as? String == "from batch")
        #expect(try body(configured)["model"] as? String == "batch")
        #expect(server.loads.names == ["nemotron"])
    }

    /// A Cohere checkpoint without its timing heads or alignment tokenizer has no native
    /// timestamps, so a request naming it is timed by the forced aligner on Cohere's
    /// transcript, even when the configured batch role has a timestamp head of its own.
    @Test(.enabled(
        if: !(ProcessInfo.processInfo.environment["ALIGNER_TEST"] ?? "").isEmpty, "Set ALIGNER_TEST=<model-dir> to run"
    ))
    func aRequestedModelWithoutTimestampsIsTimedByTheAligner() throws {
        let alignerDirectory = try #require(ProcessInfo.processInfo.environment["ALIGNER_TEST"])
        let aligner = try ForcedAligner.load(from: URL(fileURLWithPath: alignerDirectory))
        let audio = try loadAudioFile(
            URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("fixtures/jfk.wav")
        )
        let transcript = "And so, my fellow Americans, ask not what your country can do for you, "
            + "ask what you can do for your country."
        func server(_ loads: LoadLog = LoadLog(transcripts: ["cohere-transcribe-2": transcript])) -> TestServer {
            TestServer(
                discovered: [installed("CohereLabs--cohere-transcribe-2.0", family: .cohereTranscribe2)],
                aligner: aligner, audio: audio,
                batch: descriptor("nemotron", family: .nemotronTranscribe, timestampHead: true), loads: loads
            )
        }
        let timed = server()

        let json = timed.batch(["model": "cohere-transcribe-2"])
        #expect(json.status == 200)
        #expect(header(json, "X-Yuwp-Model") == "cohere-transcribe-2")
        #expect(try body(json)["model"] as? String == "cohere-transcribe-2")
        let segments = try #require(try body(json)["segments"] as? [[String: Any]])
        let times = segments.compactMap { segment -> (start: Double, end: Double)? in
            guard let start = segment["start"] as? Double, let end = segment["end"] as? Double else { return nil }
            return (start, end)
        }
        #expect(!segments.isEmpty && times.count == segments.count)
        #expect(times.allSatisfy { $0.start <= $0.end })
        #expect(zip(times, times.dropFirst()).allSatisfy { $0.start <= $1.start })
        let joined = segments.compactMap { $0["text"] as? String }.joined(separator: " ")
        #expect(letters(joined) == letters(transcript))

        let srt = timed.batch(["model": "cohere-transcribe-2", "response_format": "srt"])
        #expect(srt.status == 200)
        #expect(header(srt, "X-Yuwp-Model") == "cohere-transcribe-2")
        let cues = String(decoding: srt.body, as: UTF8.self)
        #expect(cues.contains(" --> "))
        #expect(cues.contains("my fellow Americans"))

        let cohere = try #require(timed.loads.models.first)
        #expect(timed.loads.names == ["cohere-transcribe-2"])
        #expect(!cohere.requests.isEmpty && cohere.requests.allSatisfy { $0.language == nil })
        #expect(timed.batchModel.requests.isEmpty)

        // A supplied transcript is aligned as it is: no model transcribes, none loads.
        let supplied = server(LoadLog())
        let response = supplied.batch(["model": "cohere-transcribe-2", "response_format": "srt", "text": transcript])
        #expect(response.status == 200)
        #expect(String(decoding: response.body, as: UTF8.self).contains("my fellow Americans"))
        #expect(supplied.loads.names.isEmpty)
        #expect(supplied.batchModel.requests.isEmpty)
    }

    /// Subtitles and verbose_json need word timing. A requested model without a
    /// timestamp head on a server without the aligner is refused before the upload
    /// is read or a model loads, even when the configured batch role has its own
    /// timestamps.
    @Test(arguments: ["srt", "vtt", "verbose_json"])
    func subtitlesWithoutTimingAreRefusedBeforeAnyLoad(format: String) throws {
        let server = TestServer(
            discovered: [installed("CohereLabs--cohere-transcribe-2.0", family: .cohereTranscribe2)],
            batch: descriptor("nemotron", family: .nemotronTranscribe, timestampHead: true)
        )
        let response = server.batch(["model": "cohere-transcribe-2", "response_format": format])
        #expect(response.status == 501)
        #expect(server.loads.names.isEmpty)
        #expect(server.audioReads.count == 0)
        #expect(server.batch(["response_format": format]).status == 200)
    }

    @Test func aModelThatFailsToLoadGetsAServerError() throws {
        let server = TestServer(discovered: [installed("broken")], loads: LoadLog(failingLoads: ["broken"]))
        let response = server.batch(["model": "broken"])
        let error = try #require(try body(response)["error"] as? [String: Any])
        #expect(response.status == 500)
        #expect(error["type"] as? String == "server_error")
        #expect(error["code"] as? String == "model_load_failed")
        #expect((error["message"] as? String)?.contains("broken") == true)
    }

    /// `/v1/info` reports Qwen3-ASR 0.6B bf16 as `qwen3-asr-0.6b`, the catalog id of
    /// its 4-bit sibling. Sending it back means this server's batch role.
    @Test func theServersModelIdMeansTheBatchRoleEvenWhenAnInstalledModelAnswersToIt() throws {
        let server = TestServer(
            discovered: [installed("mlx-community--Qwen3-ASR-0.6B-4bit")], activeModelID: "qwen3-asr-0.6b"
        )
        let response = server.batch(["model": "qwen3-asr-0.6b"])
        #expect(try body(response)["text"] as? String == "from batch")
        #expect(try body(response)["model"] as? String == "batch")
        #expect(server.loads.names.isEmpty)
    }

    /// A Cohere snapshot with its timing heads and alignment tokenizer times
    /// subtitles natively when a request names it, though the batch role cannot.
    @Test func aRequestedCohereSnapshotTimesSubtitlesWithItsOwnHeads() throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("ModelChoiceTests-\(UUID().uuidString)")
            .appendingPathComponent("CohereLabs--cohere-transcribe-2.0")
        defer { try? FileManager.default.removeItem(at: directory.deletingLastPathComponent()) }
        let tokenizer = directory.appendingPathComponent("alignment_tokenizer")
        try FileManager.default.createDirectory(at: tokenizer, withIntermediateDirectories: true)
        try JSONSerialization.data(withJSONObject: [
            "model_type": "cohere_asr_v2", "alignment_head_config": [String: Any](),
        ]).write(to: directory.appendingPathComponent("config.json"))
        try Data("{}".utf8).write(to: tokenizer.appendingPathComponent("tokenizer.json"))
        let cohere = InstalledASRModel(descriptor: try ASRModelDescriptor.resolve(at: directory))
        let server = TestServer(discovered: [cohere])

        let models = routeRequest(
            HTTPRequest(method: "GET", path: "/v1/models", headers: [:], body: Data()), context: server.context
        )
        let listed = try #require((try body(models)["data"] as? [[String: Any]])?.first {
            $0["id"] as? String == "cohere-transcribe-2"
        })
        let capabilities = try #require(listed["capabilities"] as? [String: Any])
        #expect(capabilities["native_timestamps"] as? Bool == true)

        let srt = server.batch(["model": "cohere-transcribe-2", "response_format": "srt"])
        #expect(srt.status == 200)
        #expect(String(decoding: srt.body, as: UTF8.self).contains("timed"))
        #expect(header(srt, "X-Yuwp-Model") == "cohere-transcribe-2")
    }

    @Test func capabilitiesAreCheckedAgainstTheRequestedModel() throws {
        let server = TestServer(discovered: [
            installed("nemotron", family: .nemotronTranscribe),
            installed("cohere", family: .cohereTranscribe2),
        ])

        #expect(server.batch(["model": "nemotron", "speaker_labels": "true"]).status == 200)
        let refused = server.batch(["model": "cohere", "speaker_labels": "true"])
        let error = try #require(try body(refused)["error"] as? [String: Any])
        #expect(refused.status == 400)
        #expect(error["param"] as? String == "speaker_labels")
        #expect((error["message"] as? String)?.contains("cohere-transcribe-2") == true)

        // A model without its timing heads is named as the requested model, not the batch role.
        let untimed = server.batch(["model": "cohere", "response_format": "srt", "timestamp_source": "native"])
        let message = try #require((try body(untimed)["error"] as? [String: Any])?["message"] as? String)
        #expect(untimed.status == 400)
        #expect(message.contains("the requested model cohere (cohere-transcribe-2)"))
        #expect(server.loads.names == ["nemotron"])
    }

    @Test(arguments: [
        ("whisper-1", 404, "model_not_found"),
        ("too-big", 400, "model_not_supported"),
    ])
    func unknownAndOversizeModelsAreRejectedBeforeAnyLoad(name: String, status: Int, code: String) throws {
        let server = TestServer(discovered: [installed("too-big", gigabytes: 200)], budgetGigabytes: 100)
        let response = server.batch(["model": name])
        let error = try #require(try body(response)["error"] as? [String: Any])
        #expect(response.status == status)
        #expect(error["code"] as? String == code)
        #expect(error["param"] as? String == "model")
        #expect(server.loads.names.isEmpty)
    }

    @Test func modelsListsRolesAndInstalledModelsWithTheirState() throws {
        let server = TestServer(discovered: [
            installed("cohere", family: .cohereTranscribe2, languages: ["ja", "zh"]),
        ])
        _ = server.batch(["model": "cohere"])

        let response = routeRequest(
            HTTPRequest(method: "GET", path: "/v1/models", headers: [:], body: Data()), context: server.context
        )
        let data = try #require(try body(response)["data"] as? [[String: Any]])
        let byID = Dictionary(uniqueKeysWithValues: data.map { ($0["id"] as? String ?? "", $0) })
        #expect(data.map { $0["id"] as? String } == ["live", "batch", "cohere"])
        #expect(byID["live"]?["roles"] as? [String] == ["live"])
        #expect(byID["batch"]?["default"] as? Bool == true)
        #expect(byID["batch"]?["keep_loaded"] as? Bool == true)
        let cohere = try #require(byID["cohere"])
        #expect(cohere["object"] as? String == "model")
        #expect(cohere["family"] as? String == "cohere-transcribe-2")
        #expect(cohere["loaded"] as? Bool == true)
        #expect(cohere["keep_loaded"] as? Bool == false)
        #expect(cohere["default"] as? Bool == false)
        let capabilities = try #require(cohere["capabilities"] as? [String: Any])
        #expect(capabilities["languages"] as? [String] == ["ja", "zh"])
        #expect(capabilities["context_hints"] as? Bool == false)
    }

    // MARK: Session model

    @Test func aSessionModelIdRunsTheStopPassAndTheStopNamesIt() throws {
        let server = TestServer(discovered: [nano()])
        let created = server.manager.create(model: "cohere-transcribe-2-nano")
        _ = server.manager.feed(created.sessionID, pcmData: Data(repeating: 0, count: 640))
        let stopped = try #require(server.manager.stop(created.sessionID))

        #expect(stopped["text"] as? String == "from cohere-transcribe-2-nano")
        #expect(stopped["batch_model"] as? String == "cohere-transcribe-2-nano")
        #expect(server.loads.names == ["cohere-transcribe-2-nano"])
        #expect(server.batchModel.requests.isEmpty)
    }

    /// Oppi sends its configured repo id; stale names, uninstalled ids and models
    /// over the budget keep the configured stop pass instead of failing the session.
    @Test(arguments: [
        "mlx-community/Qwen3-ASR-1.7B-bf16", "local", "cohere-transcribe-2", "cohere-transcribe-2-nano",
    ])
    func otherSessionModelsKeepTheConfiguredStopPass(model: String) throws {
        let server = TestServer(discovered: [nano(gigabytes: 200)], budgetGigabytes: 100)
        let sid = server.manager.create(model: model).sessionID
        let stopped = try #require(server.manager.stop(sid))

        #expect(stopped["text"] as? String == "from batch")
        #expect(stopped["batch_model"] as? String == "batch")
        #expect(server.loads.names.isEmpty)
    }

    @Test func realtimeTranscriptionModelPicksTheItemsStopPass() throws {
        let server = TestServer(discovered: [nano()])
        let sid = try #require(server.manager.createRealtimeItem(
            language: nil, systemContext: "Vocabulary: Yuwp", model: "cohere-transcribe-2-nano", liveLanguages: nil
        ))
        let stopped = try #require(server.manager.stop(sid))
        #expect(stopped["batch_model"] as? String == "cohere-transcribe-2-nano")
    }

    /// A realtime session runs live only on a kept Cohere model: asking never loads one,
    /// and one another session loaded on demand (evictable between items) is refused.
    @Test func liveItemsNeedAKeptCohereModel() throws {
        let server = TestServer(discovered: [nano()])
        #expect(server.manager.liveRefusal(model: nil) != nil)
        #expect(server.manager.liveRefusal(model: "not-a-model") != nil)
        #expect(server.manager.liveRefusal(model: "cohere-transcribe-2-nano")?.contains("not kept loaded") == true)
        #expect(server.loads.names.isEmpty)

        let created = server.manager.create(model: "cohere-transcribe-2-nano")
        _ = server.manager.feed(created.sessionID, pcmData: Data(repeating: 0, count: 640))
        _ = try #require(server.manager.stop(created.sessionID))
        #expect(server.loads.names == ["cohere-transcribe-2-nano"])
        #expect(server.manager.liveRefusal(model: "cohere-transcribe-2-nano")?.contains("not kept loaded") == true)
        #expect(server.manager.createRealtimeItem(
            language: nil, systemContext: nil, model: "cohere-transcribe-2-nano", liveLanguages: ["en"]
        ) == nil)
    }

    /// Hints a stop-pass model cannot read do not reach the final text, so create
    /// must not report them applied. With the final pass off they still apply.
    @Test func contextAppliedIsFalseWhenTheStopPassModelTakesNoContext() throws {
        func create(_ server: TestServer, model: String?) throws -> Bool? {
            var payload: [String: Any] = ["stream_config": ["contextual_strings": ["Yuwp"]]]
            payload["model"] = model
            let response = routeRequest(HTTPRequest(
                method: "POST", path: "/v1/audio/transcriptions/stream",
                headers: ["content-type": "application/json"],
                body: try JSONSerialization.data(withJSONObject: payload)
            ), context: server.context)
            return try body(response)["context_applied"] as? Bool
        }
        let server = TestServer(discovered: [nano()])
        #expect(try create(server, model: nil) == true)
        #expect(try create(server, model: "cohere-transcribe-2-nano") == false)
        #expect(try create(TestServer(discovered: [nano()], batchRetranscribe: false), model: "cohere-transcribe-2-nano") == true)
    }

    /// A final pass model without prompt context (Cohere) still leaves a dictation's
    /// hints to the live model. Create reports them unapplied: the final text is the
    /// final model's.
    @Test func hintsReachTheLiveModelWhenTheFinalPassModelTakesNone() throws {
        let live = MockLiveASRModel(name: "live")
        let server = TestServer(discovered: [], batch: descriptor("final", family: .cohereTranscribe2), live: live)
        let response = routeRequest(HTTPRequest(
            method: "POST", path: "/v1/audio/transcriptions/stream",
            headers: ["content-type": "application/json"],
            body: try JSONSerialization.data(withJSONObject: ["stream_config": ["contextual_strings": ["Yuwp", "Oppi"]]])
        ), context: server.context)
        #expect(response.status == 200)
        #expect(try body(response)["context_applied"] as? Bool == false)
        #expect(live.sessionHints == [["Yuwp", "Oppi"]])
    }

    /// Corrections while the user speaks stay on the live model; only the stop pass
    /// runs on the separate final model.
    @Test func midSessionCorrectionsStayOnTheLiveModel() throws {
        let server = TestServer(discovered: [], live: CorrectingLiveModel())
        let sid = server.manager.create().sessionID
        let fed = try #require(server.manager.feed(sid, pcmData: Data(count: 2 * ASRAudio.sampleRate * 2)))
        #expect(fed["text"] as? String == "corrected by live")
        let stopped = try #require(server.manager.stop(sid))
        #expect(stopped["text"] as? String == "from batch")
    }

    /// A live model without prompt context (Cohere) cannot read a dictation's hints,
    /// but the dictation still runs: create reports them unapplied, whatever the
    /// stop pass. Malformed hints are still refused.
    @Test(arguments: [true, false])
    func hintsTheLiveModelCannotReadAreIgnoredNotRefused(batchRetranscribe: Bool) throws {
        let server = TestServer(
            discovered: [], batchRetranscribe: batchRetranscribe,
            live: MockLiveASRModel(name: "live", family: .cohereTranscribe2)
        )
        func create(_ hints: [String]) throws -> HTTPResponse {
            routeRequest(HTTPRequest(
                method: "POST", path: "/v1/audio/transcriptions/stream",
                headers: ["content-type": "application/json"],
                body: try JSONSerialization.data(withJSONObject: ["stream_config": ["contextual_strings": hints]])
            ), context: server.context)
        }
        let created = try create(["Yuwp", "Oppi"])
        #expect(created.status == 200)
        #expect(try body(created)["context_applied"] as? Bool == false)
        let sid = try #require(try body(created)["session_id"] as? String)
        let stopped = routeRequest(HTTPRequest(
            method: "DELETE", path: "/v1/audio/transcriptions/stream/\(sid)", headers: [:], body: Data()
        ), context: server.context)
        #expect(stopped.status == 200)
        #expect((try body(stopped)["text"] as? String)?.isEmpty == false)

        let malformed = try create([" "])
        let error = try #require(try body(malformed)["error"] as? [String: Any])
        #expect(malformed.status == 400)
        #expect(error["param"] as? String == "stream_config.contextual_strings")
    }

#if YUWP_INTERNAL_DIAGNOSTICS
    /// R2T2's real stop path: `batch_model` names a model only when its text is the
    /// final text, and a stop model other than the live one, chosen by the session
    /// or configured, replaces the live text even when it is shorter.
    @Test(arguments: [
        // The chosen model's shorter text wins.
        ("cohere-transcribe-2-nano", nil, "from cohere-transcribe-2-nano", "cohere-transcribe-2-nano" as String?),
        // So does the configured final model's.
        (nil, nil, "from batch", "batch"),
        // A stop model that throws or returns nothing usable leaves the live text.
        ("cohere-transcribe-2-nano", "throws", seededLiveText, nil),
        ("cohere-transcribe-2-nano", " ", seededLiveText, nil),
    ] as [(String?, String?, String, String?)])
    func theStopNamesTheModelWhoseTextItReturns(
        model: String?, stopModelReply: String?, text: String, batchModel: String?
    ) throws {
        let loads = switch stopModelReply {
        case nil: LoadLog()
        case "throws": LoadLog(failingTranscripts: ["cohere-transcribe-2-nano"])
        case let reply?: LoadLog(transcripts: ["cohere-transcribe-2-nano": reply])
        }
        let server = TestServer(discovered: [nano()], loads: loads, live: try SeededLiveModel())
        let sid = server.manager.create(model: model).sessionID
        let stopped = try #require(server.manager.stop(sid))
        #expect(stopped["text"] as? String == text)
        #expect(stopped["batch_model"] as? String == batchModel)
    }

    /// A separate final model runs on every take, past the 12 s live-batch cap too,
    /// for both live decode loops (R2T2 stable prefix, Qwen3 rollback), and its text
    /// replaces the live text even when it is shorter.
    @Test(arguments: [ASRModelFamily.confucius4R2T2, .qwen3ASR], [2, 20])
    func aSeparateFinalModelReplacesTheLiveTextOnEveryTake(family: ASRModelFamily, seconds: Int) throws {
        let server = TestServer(
            discovered: [], batchReply: "short final", live: try SeededLiveModel(family: family, seconds: seconds)
        )
        let stopped = try #require(server.manager.stop(server.manager.create().sessionID))
        #expect(stopped["text"] as? String == "short final")
        #expect(stopped["batch_model"] as? String == "batch")
    }

    /// A final model that returns nothing usable (blank, or only R2T2's language
    /// header) leaves the live text, on a take long enough that the pass now runs.
    @Test(arguments: [ASRModelFamily.confucius4R2T2, .qwen3ASR], [" ", "language English<asr_text>"])
    func aSeparateFinalModelWithNothingUsableLeavesTheLiveText(family: ASRModelFamily, reply: String) throws {
        let server = TestServer(
            discovered: [], batchReply: reply, live: try SeededLiveModel(family: family, seconds: 20)
        )
        let stopped = try #require(server.manager.stop(server.manager.create().sessionID))
        #expect(stopped["text"] as? String == seededLiveText)
        #expect(stopped["batch_model"] == nil)
    }

    /// With the live model as the final pass, R2T2 keeps its rules: the pass runs only
    /// on takes up to 12 s, and its text never shortens the live text.
    @Test(arguments: [
        (2, seededLiveText + " and then some", seededLiveText + " and then some"),
        (2, "short", seededLiveText),
        (20, seededLiveText + " and then some", seededLiveText),
    ])
    func theLiveModelAsFinalPassKeepsR2T2sStopRules(seconds: Int, reply: String, text: String) throws {
        let server = TestServer(
            discovered: [], batchIsLive: true, live: try SeededLiveModel(seconds: seconds, reply: reply)
        )
        let stopped = try #require(server.manager.stop(server.manager.create().sessionID))
        #expect(stopped["text"] as? String == text)
    }
#endif
}

/// A live model whose session corrects its text mid-dictation through the batch
/// role it was given, as Qwen3's pause commits and stall refreshes do.
private final class CorrectingLiveModel: LiveASRModel, @unchecked Sendable {
    let descriptor = ASRModelDescriptor(
        family: .qwen3ASR, directory: URL(fileURLWithPath: "/models/live"), weightBytes: 0
    )

    func makeLiveSession(
        config: StreamConfig, language: String?, vocabularyHints: [String], systemContext: String?,
        batchTranscriber: (any BatchASRTranscriber)?
    ) -> any LiveTranscriptionSession {
        MockCorrectingSession(batch: batchTranscriber ?? self)
    }

    func transcribe(audio: [Float], request: BatchASRRequest) throws -> TranscriptionResult {
        TranscriptionResult(text: "corrected by live", language: nil, audioDuration: 0, processingTime: 0)
    }

    func warmup() throws {}
}

private final class MockCorrectingSession: LiveTranscriptionSession, @unchecked Sendable {
    private let batch: any BatchASRTranscriber
    private var text = ""

    init(batch: any BatchASRTranscriber) { self.batch = batch }

    func processChunk(_ audioChunk: [Float], speechHint: SpeechActivityHint?) -> ChunkResult {
        text = (try? batch.transcribe(audio: audioChunk, request: BatchASRRequest()))?.text ?? text
        return ChunkResult(text: text, isPartial: true)
    }

    func committedSegmentText() -> String { text }
    func activeSegmentText() -> String { "" }
    func finalText() -> String { text }

    func finishOnStop(pendingAudio: [Float], speechHint: SpeechActivityHint?) -> StopFinishResult {
        let batchText = (try? batch.transcribe(audio: pendingAudio, request: BatchASRRequest()))?.text
        text = batchText ?? text
        return StopFinishResult(
            text: text, skippedProvisionalDecode: false, usedFallbackDecode: false,
            pendingSampleCount: pendingAudio.count, sessionSampleCount: 0, stopPassAdopted: batchText != nil
        )
    }

    func finalize() -> String { finishOnStop(pendingAudio: [], speechHint: nil).text }
    var processedChunkCount: Int { 0 }
}

#if YUWP_INTERNAL_DIAGNOSTICS
private let seededLiveText = "a much longer live transcript that R2T2 streamed while the user spoke"

/// A real `StreamingSession` on a tiny Qwen3 model, seeded with `seconds` of speech
/// and its live text, so a stop runs the real finalize path: R2T2's stable prefix,
/// or Qwen3's rollback loop with its pause and stop batch passes.
private final class SeededLiveModel: LiveASRModel, @unchecked Sendable {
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
        let session = StreamingSession(transcriber: tiny, batchTranscriber: batchTranscriber, config: config)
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

private func nano(gigabytes value: Double = 1) -> InstalledASRModel {
    installed("CohereLabs--cohere-transcribe-2.0-nano", family: .cohereTranscribe2, gigabytes: value)
}

// MARK: - Helpers

/// A checkpoint whose transcript names it, so a test can tell which model ran.
/// Like Cohere, it reports a language only when the request gave one.
private final class StubModel: BatchASRTranscriber, @unchecked Sendable {
    let descriptor: ASRModelDescriptor
    private let text: String?
    private let fails: Bool
    private let onRelease: () -> Void
    private(set) var requests: [BatchASRRequest] = []

    init(descriptor: ASRModelDescriptor, text: String? = nil, fails: Bool = false, onRelease: @escaping () -> Void = {}) {
        self.descriptor = descriptor
        self.text = text
        self.fails = fails
        self.onRelease = onRelease
    }

    deinit { onRelease() }

    var id: String { InstalledASRModel(descriptor: descriptor).id }

    func transcribe(audio: [Float], request: BatchASRRequest) throws -> TranscriptionResult {
        requests.append(request)
        if fails { throw ASRModelDescriptorError.missingConfig(descriptor.directory) }
        return TranscriptionResult(
            text: text ?? "from \(id)", language: request.language, audioDuration: 1, processingTime: 0
        )
    }

    func timedTranscription(audio: [Float], request: BatchASRRequest, transcript: String?) throws -> TimedTranscription {
        TimedTranscription(
            result: TranscriptionResult(text: text ?? "from \(id)", language: request.language, audioDuration: 1, processingTime: 0),
            items: [ForcedAlignItem(text: "timed", startTime: 0.1, endTime: 0.6)]
        )
    }

    func warmup() throws {}
}

/// Loads stand-in models and tracks the weights they hold while alive.
private final class LoadLog: @unchecked Sendable {
    private final class WeakModel {
        weak var model: StubModel?
        init(_ model: StubModel) { self.model = model }
    }

    private let lock = NSLock()
    private var loadedNames: [String] = []
    private var loaded: [WeakModel] = []
    private var resident: Int64 = 0
    private var peak: Int64 = 0
    private let transcripts: [String: String]
    private let failingLoads: Set<String>
    private let failingTranscripts: Set<String>

    init(transcripts: [String: String] = [:], failingLoads: Set<String> = [], failingTranscripts: Set<String> = []) {
        self.transcripts = transcripts
        self.failingLoads = failingLoads
        self.failingTranscripts = failingTranscripts
    }

    var names: [String] { lock.withLock { loadedNames } }
    /// Loaded models still in memory.
    var models: [StubModel] { lock.withLock { loaded.compactMap(\.model) } }
    /// The most weight bytes loaded models held at once.
    var peakResidentBytes: Int64 { lock.withLock { peak } }

    var load: @Sendable (ASRModelDescriptor) throws -> any BatchASRTranscriber {
        { [self] descriptor in
            let id = InstalledASRModel(descriptor: descriptor).id
            if failingLoads.contains(id) { throw ASRModelDescriptorError.missingConfig(descriptor.directory) }
            let bytes = descriptor.weightBytes
            let model = StubModel(
                descriptor: descriptor, text: transcripts[id], fails: failingTranscripts.contains(id),
                onRelease: { [weak self] in self?.lock.withLock { self?.resident -= bytes } }
            )
            lock.withLock {
                loadedNames.append(id)
                loaded.append(WeakModel(model))
                resident += bytes
                peak = max(peak, resident)
            }
            return model
        }
    }
}

private final class Counter: @unchecked Sendable {
    private let lock = NSLock()
    private var value = 0
    var count: Int { lock.withLock { value } }
    func increment() { lock.withLock { value += 1 } }
}

private func gigabytes(_ value: Double) -> Int64 { Int64(value * 1e9) }

private func letters(_ text: String) -> String {
    String(text.lowercased().filter(\.isLetter))
}

private func descriptor(
    _ name: String, family: ASRModelFamily = .qwen3ASR, gigabytes value: Double = 1,
    timestampHead: Bool = false, languages: [String] = []
) -> ASRModelDescriptor {
    ASRModelDescriptor(
        family: family, directory: URL(fileURLWithPath: "/models/\(name)"), weightBytes: gigabytes(value),
        hasTimestampHead: timestampHead, languages: languages
    )
}

private func installed(
    _ name: String, family: ASRModelFamily = .qwen3ASR, gigabytes value: Double = 1,
    timestampHead: Bool = false, languages: [String] = []
) -> InstalledASRModel {
    InstalledASRModel(descriptor: descriptor(
        name, family: family, gigabytes: value, timestampHead: timestampHead, languages: languages
    ))
}

/// A live model, a separate batch role, and installed models that load on demand.
private struct TestServer {
    let loads: LoadLog
    let live: any LiveASRModel
    let batchModel: StubModel
    let manager: StreamingSessionManager
    let context: ASRRouteContext
    let audioReads = Counter()

    init(
        discovered: [InstalledASRModel], budgetGigabytes: Double = 100, batchRetranscribe: Bool = true,
        aligner: ForcedAligner? = nil, audio: [Float] = Array(repeating: 0, count: 16_000),
        batch: ASRModelDescriptor = descriptor("batch"), batchReply: String? = nil, batchIsLive: Bool = false,
        keepLoaded: [InstalledASRModel] = [],
        loads: LoadLog = LoadLog(), live: (any LiveASRModel)? = nil, activeModelID: String? = nil
    ) {
        self.loads = loads
        let live = live ?? MockLiveASRModel(name: "live")
        self.live = live
        batchModel = StubModel(descriptor: batch, text: batchReply)
        // `--batch-model` naming the live model: the server reuses the live weights.
        let batchRole: any BatchASRTranscriber = batchIsLive ? live : batchModel
        let models = ASRModelPool(
            budgetBytes: gigabytes(budgetGigabytes), keptLoaded: [live, batchRole], keepLoaded: keepLoaded,
            discover: { discovered }, load: loads.load
        )
        manager = StreamingSessionManager(
            transcriber: live, batchTranscriber: batchRole, models: models, batchRetranscribeEnabled: batchRetranscribe
        )
        let audioReads = audioReads
        context = ASRRouteContext(
            manager: manager, aligner: aligner, vad: nil,
            roles: ASRModelRoles(live: live.descriptor, batch: batchRole.descriptor),
            activeModelID: activeModelID,
            batchRetranscribeEnabled: batchRetranscribe,
            loadAudio: { _ in
                audioReads.increment()
                return audio
            }
        )
    }

    func batch(_ fields: [String: String]) -> HTTPResponse {
        let boundary = "Boundary-\(UUID().uuidString)"
        var text = ""
        for (name, value) in fields.sorted(by: { $0.key < $1.key }) {
            text += "--\(boundary)\r\nContent-Disposition: form-data; name=\"\(name)\"\r\n\r\n\(value)\r\n"
        }
        text += "--\(boundary)\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\n"
        text += "Content-Type: audio/wav\r\n\r\n\u{0}\r\n--\(boundary)--\r\n"
        return routeRequest(HTTPRequest(
            method: "POST", path: "/v1/audio/transcriptions",
            headers: ["content-type": "multipart/form-data; boundary=\(boundary)"], body: Data(text.utf8)
        ), context: context)
    }
}

/// `GET /v1/models`, by id.
private func listedModels(_ server: TestServer) throws -> [String: [String: Any]] {
    let response = routeRequest(
        HTTPRequest(method: "GET", path: "/v1/models", headers: [:], body: Data()), context: server.context
    )
    let data = try #require(try body(response)["data"] as? [[String: Any]])
    return Dictionary(uniqueKeysWithValues: data.map { ($0["id"] as? String ?? "", $0) })
}

private func body(_ response: HTTPResponse) throws -> [String: Any] {
    try #require(try JSONSerialization.jsonObject(with: response.body) as? [String: Any])
}

private func header(_ response: HTTPResponse, _ name: String) -> String? {
    response.headers.first { $0.name == name }?.value
}
