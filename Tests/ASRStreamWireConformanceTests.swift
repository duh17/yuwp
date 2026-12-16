import DictationCore
import Foundation
import Testing
@testable import ASRServerSupport
import NativeASR

#if canImport(Darwin)
import Darwin
#endif

/// Conformance between yuwp-asr's real HTTP payload builders and YuwpKit's
/// `asr-stream` wire schema and `ASRStreamWire` types.
///
/// The fixtures in `Tests/fixtures/wire/asr-stream/` are copied from YuwpKit
/// v0.3.0 (see the README there): the kit does not expose its wire fixtures as
/// a SwiftPM resource.
@Suite("ASR stream wire conformance")
struct ASRStreamWireConformanceTests {
    private static let fixturesDirectory = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()
        .appendingPathComponent("fixtures/wire/asr-stream", isDirectory: true)

    private func loadFixture(_ name: String) throws -> Data {
        try Data(contentsOf: Self.fixturesDirectory.appendingPathComponent(name))
    }

    private func loadSchema() throws -> ASRStreamSchema {
        try ASRStreamSchema(data: try loadFixture("schema.json"))
    }

    private func makeContext(
        manager: any ASRServing,
        roles: ASRModelRoles,
        vad: SileroVAD? = nil,
        batchRetranscribeEnabled: Bool = true
    ) -> ASRRouteContext {
        ASRRouteContext(
            manager: manager,
            aligner: nil,
            vad: vad,
            roles: roles,
            batchRetranscribeEnabled: batchRetranscribeEnabled,
            loadAudio: { _ in [] }
        )
    }

    // MARK: - Requests

    @Test("The server accepts every kit create-request fixture and answers in the kit shape")
    func serverAcceptsEveryCreateRequestFixture() throws {
        let schema = try loadSchema()
        let names = try FileManager.default
            .contentsOfDirectory(atPath: Self.fixturesDirectory.path)
            .filter { $0.hasPrefix("create-request-") && $0.hasSuffix(".json") }
            .sorted()
        #expect(names.contains("create-request-minimal.json"))
        #expect(names.contains("create-request-full.json"))

        let vad = try SileroVAD()
        let live = MockLiveASRModel(name: "wire-create")
        let manager = StreamingSessionManager(transcriber: live, vad: vad)
        let context = makeContext(
            manager: manager,
            roles: ASRModelRoles(live: live.descriptor),
            vad: vad
        )

        for name in names {
            let body = try loadFixture(name)
            _ = try JSONDecoder().decode(ASRStreamWire.CreateRequest.self, from: body)
            try schema.validate(body, as: "CreateRequest")

            let response = routeRequest(
                HTTPRequest(
                    method: "POST",
                    path: "/v1/audio/transcriptions/stream",
                    headers: ["content-type": "application/json"],
                    body: body
                ),
                context: context
            )
            #expect(response.status == 200, "\(name) was rejected")
            let created = try JSONDecoder().decode(ASRStreamWire.CreateResponse.self, from: response.body)
            try schema.validate(response.body, as: "CreateResponse")
            #expect(!created.sessionID.isEmpty)

            if name == "create-request-full.json" {
                #expect(created.contextApplied)
                #expect(created.endpointingApplied)
            } else if name == "create-request-minimal.json" {
                #expect(!created.contextApplied)
                #expect(!created.endpointingApplied)
            }
        }
    }

    // MARK: - Routing responses

    @Test("Create validation errors and routing errors conform to the kit error shape")
    func routeErrorPayloadsConform() throws {
        let schema = try loadSchema()
        let live = MockLiveASRModel(name: "wire-errors")
        let manager = StreamingSessionManager(transcriber: live)
        let context = makeContext(manager: manager, roles: ASRModelRoles(live: live.descriptor))

        // The stream-create validation error matches the kit's detail fixture.
        let expectedDetail = try JSONDecoder().decode(
            ASRStreamWire.ErrorResponse.self, from: try loadFixture("error-invalid-request.json")
        )
        let invalidEndpointing = routeRequest(
            HTTPRequest(
                method: "POST",
                path: "/v1/audio/transcriptions/stream",
                headers: ["content-type": "application/json"],
                body: Data(#"{"stream_config":{"endpointing_ms":700.5}}"#.utf8)
            ),
            context: context
        )
        #expect(invalidEndpointing.status == 400)
        let invalidEndpointingError = try JSONDecoder().decode(
            ASRStreamWire.ErrorResponse.self, from: invalidEndpointing.body
        )
        try schema.validate(invalidEndpointing.body, as: "ErrorResponse")
        #expect(invalidEndpointingError == expectedDetail)

        let malformedBodies: [(body: String, param: String)] = [
            ("{", "body"),
            ("[]", "body"),
            (#"{"stream_config": null}"#, "stream_config"),
            (#"{"stream_config":{"contextual_strings":"Yuwp"}}"#, "stream_config.contextual_strings"),
            (#"{"stream_config":{"contextual_strings":[" "]}}"#, "stream_config.contextual_strings"),
            (#"{"stream_config":{"default_hints":"no"}}"#, "stream_config.default_hints"),
        ]
        for (body, param) in malformedBodies {
            let response = routeRequest(
                HTTPRequest(
                    method: "POST",
                    path: "/v1/audio/transcriptions/stream",
                    headers: ["content-type": "application/json"],
                    body: Data(body.utf8)
                ),
                context: context
            )
            #expect(response.status == 400, "body=\(body)")
            let decoded = try JSONDecoder().decode(ASRStreamWire.ErrorResponse.self, from: response.body)
            try schema.validate(response.body, as: "ErrorResponse")
            guard case .detail(let detail) = decoded.error else {
                Issue.record("Expected ErrorDetail for body=\(body), got \(decoded)")
                continue
            }
            #expect(detail.type == "invalid_request_error")
            #expect(detail.param == param)
            #expect(!detail.message.isEmpty)
        }

        // Routing and session errors use the plain-string error envelope.
        #expect(
            try JSONDecoder().decode(ASRStreamWire.ErrorResponse.self, from: try loadFixture("error-string.json"))
                == ASRStreamWire.ErrorResponse(message: "session not found")
        )
        let routingErrors: [(request: HTTPRequest, status: Int, message: String)] = [
            (HTTPRequest(method: "POST", path: "/v1/audio/transcriptions/stream/missing", headers: [:], body: Data()), 404, "session not found"),
            (HTTPRequest(method: "DELETE", path: "/v1/audio/transcriptions/stream/missing", headers: [:], body: Data()), 404, "session not found"),
            (HTTPRequest(method: "DELETE", path: "/v1/audio/transcriptions/stream/missing?discard=true", headers: [:], body: Data()), 404, "session not found"),
            (HTTPRequest(method: "GET", path: "/v1/audio/transcriptions/stream", headers: [:], body: Data()), 405, "method not allowed"),
            (HTTPRequest(method: "POST", path: "/v1/audio/transcriptions/stream/", headers: [:], body: Data()), 400, "missing session_id"),
            (HTTPRequest(method: "POST", path: "/v1/audio/transcriptions/stream?language=%zz", headers: [:], body: Data()), 400, "malformed query string"),
        ]
        for (request, status, message) in routingErrors {
            let response = routeRequest(request, context: context)
            #expect(response.status == status, "\(request.method) \(request.path)")
            let decoded = try JSONDecoder().decode(ASRStreamWire.ErrorResponse.self, from: response.body)
            try schema.validate(response.body, as: "ErrorResponse")
            #expect(decoded == ASRStreamWire.ErrorResponse(message: message))
        }
    }

    @Test("Discard response conforms to the kit shape")
    func discardResponseConforms() throws {
        let schema = try loadSchema()
        let live = MockLiveASRModel(name: "wire-discard")
        let manager = StreamingSessionManager(transcriber: live)
        let context = makeContext(manager: manager, roles: ASRModelRoles(live: live.descriptor))

        let create = routeRequest(
            HTTPRequest(method: "POST", path: "/v1/audio/transcriptions/stream", headers: [:], body: Data()),
            context: context
        )
        let created = try JSONDecoder().decode(ASRStreamWire.CreateResponse.self, from: create.body)
        let discard = routeRequest(
            HTTPRequest(
                method: "DELETE",
                path: "/v1/audio/transcriptions/stream/\(created.sessionID)?discard=true",
                headers: [:],
                body: Data()
            ),
            context: context
        )
        #expect(discard.status == 200)
        let decoded = try JSONDecoder().decode(ASRStreamWire.DiscardResponse.self, from: discard.body)
        try schema.validate(discard.body, as: "DiscardResponse")
        #expect(decoded.sessionID == created.sessionID)
        #expect(decoded.discarded)
    }

    // MARK: - Live payloads

    @Test("Feed payloads, word deltas and segment commits conform to the kit shape")
    func feedPayloadsConform() throws {
        let schema = try loadSchema()
        let live = WireLiveModel(name: "wire-feed")
        let manager = StreamingSessionManager(transcriber: live, chunkSec: 0.2)
        let context = makeContext(manager: manager, roles: ASRModelRoles(live: live.descriptor))

        let create = routeRequest(
            HTTPRequest(method: "POST", path: "/v1/audio/transcriptions/stream", headers: [:], body: Data()),
            context: context
        )
        #expect(create.status == 200)
        let created = try JSONDecoder().decode(ASRStreamWire.CreateResponse.self, from: create.body)
        try schema.validate(create.body, as: "CreateResponse")

        let session = live.session
        session.committed = "And so my fellow Americans"
        session.active = "ask not"
        session.full = "And so my fellow Americans ask not"
        session.words = [
            LiveWord(word: "ask", start: 2.4, end: 2.72),
            LiveWord(word: "not", start: 2.72, end: 3.04),
        ]

        // 0.2 s of 16 kHz s16le mono PCM: one canonical chunk.
        let chunk = Data(repeating: 0, count: 6_400)
        let feedPath = "/v1/audio/transcriptions/stream/\(created.sessionID)"
        let first = routeRequest(
            HTTPRequest(method: "POST", path: feedPath, headers: [:], body: chunk), context: context
        )
        #expect(first.status == 200)
        let firstUpdate = try JSONDecoder().decode(ASRStreamWire.Update.self, from: first.body)
        try schema.validate(first.body, as: "Update")
        #expect(firstUpdate.text == "And so my fellow Americans ask not")
        #expect(firstUpdate.committedText == "And so my fellow Americans")
        #expect(firstUpdate.activeText == "ask not")
        #expect(firstUpdate.updateKind == .partial)
        #expect(!firstUpdate.isFinal)
        #expect(firstUpdate.batchCorrected == nil)
        #expect(firstUpdate.words == [
            ASRStreamWire.Word(word: "ask", start: 2.4, end: 2.72),
            ASRStreamWire.Word(word: "not", start: 2.72, end: 3.04),
        ])

        // A later pause commit reports segment_commit, batch_corrected, and only
        // the newly committed word.
        session.chunkBatchCorrected = true
        session.committed = "And so my fellow Americans, ask not what your country can do for you."
        session.active = ""
        session.full = session.committed
        session.words.append(LiveWord(word: "what", start: 3.04, end: 3.32))
        let second = routeRequest(
            HTTPRequest(method: "POST", path: feedPath, headers: [:], body: chunk), context: context
        )
        #expect(second.status == 200)
        let secondUpdate = try JSONDecoder().decode(ASRStreamWire.Update.self, from: second.body)
        try schema.validate(second.body, as: "Update")
        #expect(secondUpdate.updateKind == .segmentCommit)
        #expect(secondUpdate.batchCorrected == true)
        #expect(secondUpdate.words == [ASRStreamWire.Word(word: "what", start: 3.04, end: 3.32)])
    }

    @Test("Emoji pause_pass reaches the wire with UTF-16 offsets")
    func emojiPausePassConforms() throws {
        let schema = try loadSchema()
        let live = WireLiveModel(name: "wire-pause-emoji")
        let manager = StreamingSessionManager(transcriber: live, chunkSec: 0.2)
        let context = makeContext(manager: manager, roles: ASRModelRoles(live: live.descriptor))

        let create = routeRequest(
            HTTPRequest(method: "POST", path: "/v1/audio/transcriptions/stream", headers: [:], body: Data()),
            context: context
        )
        #expect(create.status == 200)
        let created = try JSONDecoder().decode(ASRStreamWire.CreateResponse.self, from: create.body)
        let feedPath = "/v1/audio/transcriptions/stream/\(created.sessionID)"
        let chunk = Data(repeating: 0, count: 6_400)
        let session = live.session

        // Live text before the pause pass revises the finished segment.
        session.committed = "👍 Great work on the blinker"
        session.full = session.committed
        let before = routeRequest(
            HTTPRequest(method: "POST", path: feedPath, headers: [:], body: chunk), context: context
        )
        #expect(before.status == 200)
        try schema.validate(before.body, as: "Update")

        // 👍 is one Character and two UTF-16 code units; the segment starts after
        // "👍 " (3 UTF-16 units) and settles at 27.
        session.committed = "👍 Great work on the linker"
        session.active = "next"
        session.full = "👍 Great work on the linker next"
        session.pausePass = LivePausePass(
            liveText: "Great work on the blinker",
            revisedText: "Great work on the linker",
            characterStart: 2,
            characterSettledPrefix: 26,
            durationMs: 31
        )
        let feed = routeRequest(
            HTTPRequest(method: "POST", path: feedPath, headers: [:], body: chunk), context: context
        )
        #expect(feed.status == 200)
        let update = try JSONDecoder().decode(ASRStreamWire.Update.self, from: feed.body)
        try schema.validate(feed.body, as: "Update")
        #expect(update.text == "👍 Great work on the linker next")
        #expect(update.committedText == "👍 Great work on the linker")
        #expect(update.activeText == "next")
        #expect(update.updateKind == .partial)
        #expect(update.batchCorrected == nil)
        #expect(update.pausePass == ASRStreamWire.PausePass(
            liveText: "Great work on the blinker",
            revisedText: "Great work on the linker",
            startUTF16: 3,
            settledPrefixUTF16: 27
        ))

        // The pass is emitted once, on the update for its step.
        session.pausePass = nil
        let next = routeRequest(
            HTTPRequest(method: "POST", path: feedPath, headers: [:], body: chunk), context: context
        )
        let nextUpdate = try JSONDecoder().decode(ASRStreamWire.Update.self, from: next.body)
        try schema.validate(next.body, as: "Update")
        #expect(nextUpdate.pausePass == nil)
    }

    @Test("CJK pause_pass reaches the wire with UTF-16 offsets")
    func cjkPausePassConforms() throws {
        let schema = try loadSchema()
        let live = WireLiveModel(name: "wire-pause-cjk")
        let manager = StreamingSessionManager(transcriber: live, chunkSec: 0.2)
        let context = makeContext(manager: manager, roles: ASRModelRoles(live: live.descriptor))

        let create = routeRequest(
            HTTPRequest(method: "POST", path: "/v1/audio/transcriptions/stream", headers: [:], body: Data()),
            context: context
        )
        #expect(create.status == 200)
        let created = try JSONDecoder().decode(ASRStreamWire.CreateResponse.self, from: create.body)
        let feedPath = "/v1/audio/transcriptions/stream/\(created.sessionID)"
        let chunk = Data(repeating: 0, count: 6_400)
        let session = live.session

        session.committed = "我们今天去测试接口"
        session.full = session.committed
        let before = routeRequest(
            HTTPRequest(method: "POST", path: feedPath, headers: [:], body: chunk), context: context
        )
        #expect(before.status == 200)
        try schema.validate(before.body, as: "Update")

        // "我们今天" is 4 UTF-16 units; the settled prefix is 9.
        session.committed = "我们今天去调试接口"
        session.active = "然后继续"
        session.full = "我们今天去调试接口然后继续"
        session.pausePass = LivePausePass(
            liveText: "去测试接口",
            revisedText: "去调试接口",
            characterStart: 4,
            characterSettledPrefix: 9,
            durationMs: 27
        )
        let feed = routeRequest(
            HTTPRequest(method: "POST", path: feedPath, headers: [:], body: chunk), context: context
        )
        #expect(feed.status == 200)
        let update = try JSONDecoder().decode(ASRStreamWire.Update.self, from: feed.body)
        try schema.validate(feed.body, as: "Update")
        #expect(update.text == "我们今天去调试接口然后继续")
        #expect(update.committedText == "我们今天去调试接口")
        #expect(update.activeText == "然后继续")
        #expect(update.updateKind == .partial)
        #expect(update.batchCorrected == nil)
        #expect(update.pausePass == ASRStreamWire.PausePass(
            liveText: "去测试接口",
            revisedText: "去调试接口",
            startUTF16: 4,
            settledPrefixUTF16: 9
        ))
        session.pausePass = nil
        let next = routeRequest(
            HTTPRequest(method: "POST", path: feedPath, headers: [:], body: chunk), context: context
        )
        let nextUpdate = try JSONDecoder().decode(ASRStreamWire.Update.self, from: next.body)
        try schema.validate(next.body, as: "Update")
        #expect(nextUpdate.pausePass == nil)
    }

    @Test("A second pause pass in one feed waits for the next update")
    func secondPausePassWaitsForNextUpdate() throws {
        let schema = try loadSchema()
        let live = WireLiveModel(name: "wire-pause-two")
        let manager = StreamingSessionManager(transcriber: live, chunkSec: 0.2)
        let context = makeContext(manager: manager, roles: ASRModelRoles(live: live.descriptor))

        let create = routeRequest(
            HTTPRequest(method: "POST", path: "/v1/audio/transcriptions/stream", headers: [:], body: Data()),
            context: context
        )
        #expect(create.status == 200)
        let created = try JSONDecoder().decode(ASRStreamWire.CreateResponse.self, from: create.body)
        let feedPath = "/v1/audio/transcriptions/stream/\(created.sessionID)"
        let chunk = Data(repeating: 0, count: 6_400)
        let session = live.session

        session.chunkSteps = [
            (
                full: "we saw the cat",
                committed: "we saw",
                active: "the cat",
                pausePass: LivePausePass(
                    liveText: "teh", revisedText: "the",
                    characterStart: 7, characterSettledPrefix: 10, durationMs: 12
                )
            ),
            (
                full: "we saw the cat again",
                committed: "we saw the cat",
                active: "again",
                pausePass: LivePausePass(
                    liveText: "agen", revisedText: "again",
                    characterStart: 15, characterSettledPrefix: 20, durationMs: 13
                )
            ),
        ]
        let feed = routeRequest(
            HTTPRequest(method: "POST", path: feedPath, headers: [:], body: Data(repeating: 0, count: 12_800)),
            context: context
        )
        #expect(feed.status == 200)
        let update = try JSONDecoder().decode(ASRStreamWire.Update.self, from: feed.body)
        try schema.validate(feed.body, as: "Update")
        #expect(update.text == "we saw the cat again")
        #expect(update.committedText == "we saw the cat")
        #expect(update.activeText == "again")
        #expect(update.pausePass == ASRStreamWire.PausePass(
            liveText: "teh", revisedText: "the", startUTF16: 7, settledPrefixUTF16: 10
        ))

        // The second pass's revised text is still in the text, so it reaches the next update.
        let next = routeRequest(
            HTTPRequest(method: "POST", path: feedPath, headers: [:], body: chunk),
            context: context
        )
        #expect(next.status == 200)
        let nextUpdate = try JSONDecoder().decode(ASRStreamWire.Update.self, from: next.body)
        try schema.validate(next.body, as: "Update")
        #expect(nextUpdate.pausePass == ASRStreamWire.PausePass(
            liveText: "agen", revisedText: "again", startUTF16: 15, settledPrefixUTF16: 20
        ))

        session.full = "we saw the cat again"
        session.committed = "we saw the cat again"
        session.active = ""
        let after = routeRequest(
            HTTPRequest(method: "POST", path: feedPath, headers: [:], body: chunk),
            context: context
        )
        let afterUpdate = try JSONDecoder().decode(ASRStreamWire.Update.self, from: after.body)
        #expect(afterUpdate.pausePass == nil)
    }

    @Test("A second pause pass is dropped when its revised text is not in the text")
    func secondPausePassDroppedWhenRevisedTextMissing() throws {
        let live = WireLiveModel(name: "wire-pause-drop")
        let manager = StreamingSessionManager(transcriber: live, chunkSec: 0.2)
        let context = makeContext(manager: manager, roles: ASRModelRoles(live: live.descriptor))

        let create = routeRequest(
            HTTPRequest(method: "POST", path: "/v1/audio/transcriptions/stream", headers: [:], body: Data()),
            context: context
        )
        #expect(create.status == 200)
        let created = try JSONDecoder().decode(ASRStreamWire.CreateResponse.self, from: create.body)
        let feedPath = "/v1/audio/transcriptions/stream/\(created.sessionID)"
        let chunk = Data(repeating: 0, count: 6_400)
        let session = live.session

        session.chunkSteps = [
            (
                full: "we saw the cat",
                committed: "we saw",
                active: "the cat",
                pausePass: LivePausePass(
                    liveText: "teh", revisedText: "the",
                    characterStart: 7, characterSettledPrefix: 10, durationMs: 12
                )
            ),
            (
                full: "we saw the cat again",
                committed: "we saw the cat",
                active: "again",
                pausePass: LivePausePass(
                    liveText: "agen", revisedText: "gone",
                    characterStart: 15, characterSettledPrefix: 20, durationMs: 13
                )
            ),
        ]
        let feed = routeRequest(
            HTTPRequest(method: "POST", path: feedPath, headers: [:], body: Data(repeating: 0, count: 12_800)),
            context: context
        )
        #expect(feed.status == 200)
        let update = try JSONDecoder().decode(ASRStreamWire.Update.self, from: feed.body)
        #expect(update.pausePass == ASRStreamWire.PausePass(
            liveText: "teh", revisedText: "the", startUTF16: 7, settledPrefixUTF16: 10
        ))

        session.committed = "we saw the cat again"
        session.active = ""
        let next = routeRequest(
            HTTPRequest(method: "POST", path: feedPath, headers: [:], body: chunk),
            context: context
        )
        let nextUpdate = try JSONDecoder().decode(ASRStreamWire.Update.self, from: next.body)
        #expect(nextUpdate.pausePass == nil)
    }

    @Test("Endpointing feed payloads conform to the kit shape")
    func endpointingFeedPayloadsConform() throws {
        let schema = try loadSchema()
        let vad = try SileroVAD()
        let live = WireLiveModel(name: "wire-endpointing")
        let manager = StreamingSessionManager(transcriber: live, vad: vad)
        let context = makeContext(manager: manager, roles: ASRModelRoles(live: live.descriptor), vad: vad)

        let createBody = try JSONSerialization.data(withJSONObject: ["stream_config": ["endpointing_ms": 700]])
        let create = routeRequest(
            HTTPRequest(
                method: "POST",
                path: "/v1/audio/transcriptions/stream",
                headers: ["content-type": "application/json"],
                body: createBody
            ),
            context: context
        )
        #expect(create.status == 200)
        let created = try JSONDecoder().decode(ASRStreamWire.CreateResponse.self, from: create.body)
        try schema.validate(create.body, as: "CreateResponse")
        #expect(created.endpointingApplied)

        let wav = try Data(
            contentsOf: URL(fileURLWithPath: #filePath)
                .deletingLastPathComponent()
                .appendingPathComponent("fixtures/jfk.wav")
        )
        var pcm = Data(wav.dropFirst(44))
        pcm.append(Data(repeating: 0, count: 32_000 * 2)) // 2 s of silence

        let feed = routeRequest(
            HTTPRequest(
                method: "POST",
                path: "/v1/audio/transcriptions/stream/\(created.sessionID)",
                headers: [:],
                body: pcm
            ),
            context: context
        )
        #expect(feed.status == 200)
        let update = try JSONDecoder().decode(ASRStreamWire.Update.self, from: feed.body)
        try schema.validate(feed.body, as: "Update")
        #expect(update.speechActive == false)
        #expect(update.speechFinal == true)
        #expect((update.trailingSilenceMs ?? 0) >= 700)
    }

    @Test("Stop payloads with and without batch_model conform to the kit shape")
    func stopPayloadsConform() throws {
        let schema = try loadSchema()

        // Separate batch role: its stop pass is adopted and named.
        let live = WireLiveModel(name: "wire-stop-live")
        live.session.stopPassAdopted = true
        let batch = MockBatchTranscriber(
            name: "wire-batch",
            text: "And so my fellow Americans, ask not what your country can do for you."
        )
        let manager = StreamingSessionManager(transcriber: live, batchTranscriber: batch)
        let context = makeContext(
            manager: manager,
            roles: ASRModelRoles(live: live.descriptor, batch: batch.descriptor)
        )

        let create = routeRequest(
            HTTPRequest(method: "POST", path: "/v1/audio/transcriptions/stream", headers: [:], body: Data()),
            context: context
        )
        let created = try JSONDecoder().decode(ASRStreamWire.CreateResponse.self, from: create.body)
        let stop = routeRequest(
            HTTPRequest(
                method: "DELETE",
                path: "/v1/audio/transcriptions/stream/\(created.sessionID)",
                headers: [:],
                body: Data()
            ),
            context: context
        )
        #expect(stop.status == 200)
        let stopped = try JSONDecoder().decode(ASRStreamWire.Update.self, from: stop.body)
        try schema.validate(stop.body, as: "Update")
        #expect(stopped.text == batch.text)
        #expect(stopped.committedText == batch.text)
        #expect(stopped.activeText.isEmpty)
        #expect(stopped.updateKind == .final)
        #expect(stopped.isFinal)
        #expect(stopped.batchModel == "wire-batch")
        #expect(stopped.words == nil)

        // Live text stood: no batch_model field.
        let liveOnly = WireLiveModel(name: "wire-stop-live-only")
        liveOnly.session.stopResultText = "live final"
        let liveOnlyManager = StreamingSessionManager(transcriber: liveOnly)
        let liveOnlyContext = makeContext(
            manager: liveOnlyManager,
            roles: ASRModelRoles(live: liveOnly.descriptor)
        )
        let liveOnlyCreate = routeRequest(
            HTTPRequest(method: "POST", path: "/v1/audio/transcriptions/stream", headers: [:], body: Data()),
            context: liveOnlyContext
        )
        let liveOnlyCreated = try JSONDecoder().decode(
            ASRStreamWire.CreateResponse.self, from: liveOnlyCreate.body
        )
        let liveOnlyStop = routeRequest(
            HTTPRequest(
                method: "DELETE",
                path: "/v1/audio/transcriptions/stream/\(liveOnlyCreated.sessionID)",
                headers: [:],
                body: Data()
            ),
            context: liveOnlyContext
        )
        #expect(liveOnlyStop.status == 200)
        let liveOnlyStopped = try JSONDecoder().decode(ASRStreamWire.Update.self, from: liveOnlyStop.body)
        try schema.validate(liveOnlyStop.body, as: "Update")
        #expect(liveOnlyStopped.text == "live final")
        #expect(liveOnlyStopped.updateKind == .final)
        #expect(liveOnlyStopped.isFinal)
        #expect(liveOnlyStopped.batchModel == nil)
    }

    // MARK: - 413

    @Test("Realtime item feed and stop read the typed update text")
    func realtimeItemFeedAndStopUseTypedUpdate() throws {
        let live = WireLiveModel(name: "wire-realtime")
        let manager = StreamingSessionManager(transcriber: live, chunkSec: 0.2)
        let sid = try #require(manager.createRealtimeItem(
            language: nil, systemContext: nil, model: nil, liveLanguages: nil
        ))
        let session = live.session
        session.committed = "I want"
        session.active = "to check"
        session.full = "I want to check"
        let chunk = Data(repeating: 0, count: 6_400)

        let fed = try #require(manager.feedRealtimeItem(sid, pcmData: chunk))
        #expect(fed.decodedChunks == 1)
        #expect(fed.text == "I want to check")

        session.stopResultText = "I want to check."
        let stopped = try #require(manager.stop(sid))
        #expect(stopped.text == "I want to check.")
        #expect(stopped.updateKind == .final)
        #expect(stopped.isFinal)
    }

    @Test("The 413 payload-too-large response conforms to the kit error shape")
    func payloadTooLargeResponseConforms() throws {
        let schema = try loadSchema()
        var pair: [Int32] = [-1, -1]
        #expect(socketpair(AF_UNIX, SOCK_STREAM, 0, &pair) == 0)
        var serverFD = pair[0]
        var clientFD = pair[1]
        defer {
            if serverFD >= 0 { close(serverFD) }
            if clientFD >= 0 { close(clientFD) }
        }

        let request = Data(
            "POST /v1/audio/transcriptions/stream HTTP/1.1\r\nHost: localhost\r\nContent-Length: \(ASRServerLimits.maxBodySize + 1)\r\n\r\n".utf8
        )
        writeAllToSocket(clientFD, request)

        let parsed = readRequest(fd: serverFD)
        #expect(parsed == nil)
        close(serverFD)
        serverFD = -1

        var responseData = Data()
        var buffer = [UInt8](repeating: 0, count: 4_096)
        while true {
            let count = read(clientFD, &buffer, buffer.count)
            if count <= 0 { break }
            responseData.append(contentsOf: buffer[..<count])
        }
        close(clientFD)
        clientFD = -1

        let separator = Data("\r\n\r\n".utf8)
        let headerEnd = try #require(responseData.range(of: separator))
        let header = String(decoding: responseData[..<headerEnd.lowerBound], as: UTF8.self)
        #expect(header.hasPrefix("HTTP/1.1 413 Payload Too Large"))
        let body = Data(responseData[headerEnd.upperBound...])
        let decoded = try JSONDecoder().decode(ASRStreamWire.ErrorResponse.self, from: body)
        try schema.validate(body, as: "ErrorResponse")
        #expect(
            decoded
                == ASRStreamWire.ErrorResponse(
                    message: "request body too large: \(ASRServerLimits.maxBodySize + 1) bytes (max \(ASRServerLimits.maxBodySize))"
                )
        )
    }
}

// MARK: - Test doubles

/// A live model whose single session lets a test set the transcript, words and
/// stop-pass outcome the server payload builders read.
private final class WireLiveModel: LiveASRModel, @unchecked Sendable {
    let descriptor: ASRModelDescriptor
    let session = WireLiveSession()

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

private final class WireLiveSession: LiveTranscriptionSession, @unchecked Sendable {
    var committed = ""
    var active = ""
    var full = ""
    var chunkBatchCorrected = false
    var words: [LiveWord] = []
    var stopPassAdopted = false
    var stopResultText = "wire final"
    var pausePass: LivePausePass?
    var chunkSteps: [(full: String, committed: String, active: String, pausePass: LivePausePass?)] = []
    var batch: (any BatchASRTranscriber)?

    func processChunk(_ audioChunk: [Float], speechHint: SpeechActivityHint?) -> ChunkResult {
        if !chunkSteps.isEmpty {
            let step = chunkSteps.removeFirst()
            full = step.full
            committed = step.committed
            active = step.active
            return ChunkResult(text: full, isPartial: true, pausePass: step.pausePass)
        }
        let pass = pausePass
        pausePass = nil
        return ChunkResult(
            text: full, isPartial: true, batchCorrected: chunkBatchCorrected, pausePass: pass
        )
    }

    func committedSegmentText() -> String { committed }
    func activeSegmentText() -> String { active }
    func finalText() -> String { full }
    var committedWords: [LiveWord] { words }
    var processedChunkCount: Int { 0 }

    func finishOnStop(pendingAudio: [Float], speechHint: SpeechActivityHint?) -> StopFinishResult {
        var adopted = false
        if stopPassAdopted, let batch,
           let result = try? batch.transcribe(audio: pendingAudio, request: BatchASRRequest()) {
            full = result.text
            committed = result.text
            active = ""
            adopted = true
        }
        if !adopted {
            full = stopResultText
            committed = stopResultText
            active = ""
        }
        return StopFinishResult(
            text: full,
            skippedProvisionalDecode: false,
            usedFallbackDecode: false,
            pendingSampleCount: pendingAudio.count,
            sessionSampleCount: 0,
            stopPassAdopted: adopted
        )
    }

    func finalize() -> String {
        finishOnStop(pendingAudio: [], speechHint: nil).text
    }
}

// MARK: - Kit schema validation

/// The subset of JSON Schema the kit's `asr-stream` schema uses, matching the
/// validator in YuwpKit's `ASRStreamWireFixtureTests`.
struct ASRStreamSchema {
    let defs: [String: Any]

    init(data: Data) throws {
        let root = try #require(try JSONSerialization.jsonObject(with: data) as? [String: Any])
        defs = try #require(root["$defs"] as? [String: Any])
    }

    func validate(_ data: Data, as defName: String) throws {
        let object = try JSONSerialization.jsonObject(with: data)
        let schema = try #require(defs[defName] as? [String: Any], "Missing $defs.\(defName)")
        let errors = Self.validate(value: object, schema: schema, defs: defs, path: defName)
        #expect(
            errors.isEmpty,
            "\(defName) does not conform to the kit schema:\n\(errors.joined(separator: "\n"))"
        )
    }

    private static func validate(
        value: Any,
        schema: [String: Any],
        defs: [String: Any],
        path: String
    ) -> [String] {
        var errors: [String] = []

        if let ref = schema["$ref"] as? String {
            guard ref.hasPrefix("#/$defs/") else {
                return ["\(path): unsupported $ref \(ref)"]
            }
            let name = String(ref.dropFirst("#/$defs/".count))
            guard let target = defs[name] as? [String: Any] else {
                return ["\(path): unresolved $ref \(ref)"]
            }
            errors.append(contentsOf: validate(value: value, schema: target, defs: defs, path: path))
        }

        if let oneOf = schema["oneOf"] as? [[String: Any]] {
            let matches = oneOf.contains { branch in
                validate(value: value, schema: branch, defs: defs, path: path).isEmpty
            }
            if !matches {
                errors.append("\(path): value does not match any oneOf branch")
            }
        }

        if let type = schema["type"] as? String {
            switch type {
            case "object":
                guard let object = value as? [String: Any] else {
                    errors.append("\(path): expected object")
                    return errors
                }
                let properties = schema["properties"] as? [String: Any] ?? [:]
                if let required = schema["required"] as? [String] {
                    for key in required where object[key] == nil {
                        errors.append("\(path): missing required key '\(key)'")
                    }
                }
                for key in object.keys.sorted() {
                    guard let propertySchema = properties[key] as? [String: Any] else {
                        errors.append("\(path): key '\(key)' is not listed in properties")
                        continue
                    }
                    errors.append(contentsOf: validate(
                        value: object[key]!,
                        schema: propertySchema,
                        defs: defs,
                        path: "\(path).\(key)"
                    ))
                }
            case "array":
                guard let array = value as? [Any] else {
                    errors.append("\(path): expected array")
                    return errors
                }
                if let itemSchema = schema["items"] as? [String: Any] {
                    for (index, item) in array.enumerated() {
                        errors.append(contentsOf: validate(
                            value: item,
                            schema: itemSchema,
                            defs: defs,
                            path: "\(path)[\(index)]"
                        ))
                    }
                }
            case "string":
                guard let text = value as? String else {
                    errors.append("\(path): expected string")
                    return errors
                }
                if let enumValues = schema["enum"] as? [String], !enumValues.contains(text) {
                    errors.append("\(path): '\(text)' is not one of \(enumValues)")
                }
            case "boolean":
                if !isJSONBool(value) {
                    errors.append("\(path): expected boolean")
                }
            case "integer":
                if !isJSONInteger(value) {
                    errors.append("\(path): expected integer")
                }
            case "number":
                if !isJSONNumber(value) {
                    errors.append("\(path): expected number")
                }
            default:
                errors.append("\(path): unsupported schema type \(type)")
            }
        }
        return errors
    }

    private static func isJSONBool(_ value: Any) -> Bool {
        guard let number = value as? NSNumber else { return false }
        return CFGetTypeID(number) == CFBooleanGetTypeID()
    }

    private static func isJSONNumber(_ value: Any) -> Bool {
        guard let number = value as? NSNumber else { return false }
        return CFGetTypeID(number) != CFBooleanGetTypeID()
    }

    private static func isJSONInteger(_ value: Any) -> Bool {
        guard let number = value as? NSNumber, isJSONNumber(number) else { return false }
        let double = number.doubleValue
        return double.isFinite && double.rounded() == double
    }
}

// MARK: - Socket helpers

private func writeAllToSocket(_ fd: Int32, _ data: Data) {
    data.withUnsafeBytes { buffer in
        guard let base = buffer.baseAddress else { return }
        var offset = 0
        while offset < data.count {
            let written = write(fd, base + offset, data.count - offset)
            if written <= 0 { break }
            offset += written
        }
    }
}
