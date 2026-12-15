@testable import FishRealtime
import Foundation
@preconcurrency import MLX
import Testing
import Tokenizers
@testable import yuwp_tts
import YuwpHTTPServerSupport

@Suite("Realtime voice server")
struct RealtimeVoiceServerTests {
    private final class Counts: @unchecked Sendable {
        private let lock = NSLock()
        private var loadCount = 0
        private var unloadCount = 0

        func load() { lock.lock(); loadCount += 1; lock.unlock() }
        func unload() { lock.lock(); unloadCount += 1; lock.unlock() }
        var loads: Int { lock.lock(); defer { lock.unlock() }; return loadCount }
        var unloads: Int { lock.lock(); defer { lock.unlock() }; return unloadCount }
    }

    private final class Model {}

    @Test func idleModelsUnloadAndTheNextCallLoadsThemAgain() throws {
        let counts = Counts()
        let models = IdleUnloadingResource<Model>(
            idleSeconds: 0.05, load: { counts.load(); return Model() }, didUnload: { counts.unload() }
        )
        var lease: IdleUnloadingResource<Model>.Lease? = try models.acquire()
        weak let first = lease?.value
        lease = nil
        let deadline = Date().addingTimeInterval(5)
        while counts.unloads == 0, Date() < deadline { Thread.sleep(forTimeInterval: 0.005) }
        #expect(counts.unloads == 1)
        #expect(!models.isLoaded)
        #expect(first == nil)

        lease = try models.acquire()
        #expect(counts.loads == 2)
        #expect(models.isLoaded)
        // A call that opens before the idle time is up keeps the models.
        lease = nil
        lease = try models.acquire()
        Thread.sleep(forTimeInterval: 0.2)
        #expect(counts.loads == 2)
        #expect(counts.unloads == 1)
        #expect(models.isLoaded)
        _ = lease
    }

    private final class Served: @unchecked Sendable {
        var request = ""
        var chunks = 0
        var stoppedAt: Date?
        var clientGone = false
    }

    /// Barge-in cancels the sentence being spoken: its HTTP request closes and the TTS server's
    /// writer sees the client gone at once, which is what stops its generation.
    @Test func cancelledSpeechClosesTheTTSRequest() throws {
        let listener = socket(AF_INET, SOCK_STREAM, 0)
        try #require(listener >= 0)
        defer { close(listener) }
        var address = sockaddr_in()
        address.sin_family = sa_family_t(AF_INET)
        address.sin_addr.s_addr = inet_addr("127.0.0.1")
        var length = socklen_t(MemoryLayout<sockaddr_in>.size)
        let bound = withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { bind(listener, $0, length) }
        }
        try #require(bound == 0)
        try #require(listen(listener, 4) == 0)
        _ = withUnsafeMutablePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { getsockname(listener, $0, &length) }
        }
        let port = UInt16(bigEndian: address.sin_port)

        let served = Served()
        let done = DispatchSemaphore(value: 0)
        Thread {
            let fd = accept(listener, nil, nil)
            guard fd >= 0 else { return }
            var request = Data()
            var buffer = [UInt8](repeating: 0, count: 4096)
            while true {
                let count = recv(fd, &buffer, buffer.count, 0)
                guard count > 0 else { break }
                request.append(contentsOf: buffer[..<count])
                let text = String(decoding: request, as: UTF8.self)
                if let head = text.range(of: "\r\n\r\n"),
                   let line = text.split(separator: "\r\n").first(where: { $0.lowercased().hasPrefix("content-length:") }),
                   let size = Int(line.split(separator: ":")[1].trimmingCharacters(in: .whitespaces)),
                   text[head.upperBound...].utf8.count >= size {
                    break
                }
            }
            served.request = String(decoding: request, as: UTF8.self)
            let response = streamingResponse(status: 200, contentType: "audio/pcm") { writer in
                while !writer.isClosed, served.chunks < 500 {
                    writer.write(Data(count: 960))
                    served.chunks += 1
                    usleep(20_000)
                }
                served.clientGone = writer.isClosed
                served.stoppedAt = Date()
            }
            writeHTTPResponse(fd: fd, response: response)
            close(fd)
            done.signal()
        }.start()

        let speech = HTTPSpeechSynthesizer(endpoint: try #require(URL(string: "http://127.0.0.1:\(port)")))
        let stream = speech.speak("Hello there.", voice: "elena")
        var heard = false
        let deadline = Date().addingTimeInterval(5)
        while !heard, Date() < deadline {
            if case .audio = stream.next(timeout: 0.1) { heard = true }
        }
        #expect(heard)
        let cancelledAt = Date()
        stream.cancel()
        #expect(done.wait(timeout: .now() + 2) == .success)

        #expect(served.request.contains("\"stream_format\":\"audio\""))
        #expect(served.request.contains("\"response_format\":\"pcm\""))
        #expect(served.request.contains("\"voice\":\"elena\""))
        #expect(served.clientGone)
        #expect(served.chunks < 100)
        #expect((served.stoppedAt?.timeIntervalSince(cancelledAt) ?? 9) < 0.5)
    }

    /// Without `--port`, the realtime server takes its own lane, never the TTS port it speaks through.
    @Test func realtimeServeDefaultsToItsOwnLane() {
        #expect(parseServeOptions(["--realtime", "--transport", "http"]).port == 7939)
        #expect(parseServeOptions(["--port", "17939", "--realtime"]).port == 17939)
        #expect(parseServeOptions(["--transport", "http", "--model", "m"]).port == 7937)
    }

    /// Two ATD snapshots downloaded: the one `refs/main` names, else the newest.
    @Test func atdSnapshotFollowsMainThenTheNewest() throws {
        let hub = FileManager.default.temporaryDirectory.appendingPathComponent("atd-hub-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: hub) }
        let repo = hub.appendingPathComponent("models--fishaudio--realtime1-mini-atd", isDirectory: true)
        for (revision, age) in [("old", -3_600.0), ("new", 0.0)] {
            let snapshot = repo.appendingPathComponent("snapshots/\(revision)", isDirectory: true)
            try FileManager.default.createDirectory(at: snapshot, withIntermediateDirectories: true)
            try Data("{}".utf8).write(to: snapshot.appendingPathComponent("model.safetensors.index.json"))
            try FileManager.default.setAttributes([.modificationDate: Date().addingTimeInterval(age)], ofItemAtPath: snapshot.path)
        }
        #expect(realtimeAtdURL(nil, hubCache: hub)?.lastPathComponent == "new")
        try FileManager.default.createDirectory(at: repo.appendingPathComponent("refs"), withIntermediateDirectories: true)
        try Data("old\n".utf8).write(to: repo.appendingPathComponent("refs/main"))
        #expect(realtimeAtdURL(nil, hubCache: hub)?.lastPathComponent == "old")
    }

    @Test func speechStaysOnThisMac() {
        #expect(realtimeTTSEndpoint(nil)?.absoluteString == "http://127.0.0.1:7937")
        #expect(realtimeTTSEndpoint("http://localhost:17938") != nil)
        #expect(realtimeTTSEndpoint("http://192.168.1.5:7937") == nil)
    }
}

/// A Thinker small enough for a unit test: the real tokenizer and chat format, random weights.
@Suite("Realtime1 draft rollback", .serialized)
struct Realtime1DraftRollbackTests {
    static let thinkerDirectory = realtimeThinkerURL(nil)

    private static func tinyThinker(_ directory: URL) async throws -> Realtime1Thinker {
        var root = try #require(JSONSerialization.jsonObject(with: Data(contentsOf: directory.appendingPathComponent("config.json"))) as? [String: Any])
        root["mlx_quantization"] = nil
        var text = try #require(root["text_config"] as? [String: Any])
        for (key, value) in [
            "hidden_size": 64, "head_dim": 32, "num_attention_heads": 2, "num_key_value_heads": 1,
            "linear_num_key_heads": 2, "linear_num_value_heads": 2, "linear_key_head_dim": 32, "linear_value_head_dim": 32,
            "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 32, "shared_expert_intermediate_size": 32,
            "intermediate_size": 32, "num_hidden_layers": 4,
        ] { text[key] = value }
        text["layer_types"] = ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
        text["mlp_layer_types"] = ["moe", "moe", "moe", "moe"]
        root["text_config"] = text
        var audio = try #require(root["audio_encoder_config"] as? [String: Any])
        for (key, value) in [
            "d_model": 64, "encoder_attention_heads": 2, "encoder_ffn_dim": 128, "encoder_layers": 2,
            "downsample_hidden_size": 16, "output_dim": 64,
        ] { audio[key] = value }
        root["audio_encoder_config"] = audio
        let config = try Realtime1Config.parse(JSONSerialization.data(withJSONObject: root))
        let model = Realtime1ThinkerModel(config)
        eval(model)
        let tokenizer = try await AutoTokenizer.from(modelFolder: directory)
        return try Realtime1Thinker(config: config, model: model, tokenizer: tokenizer)
    }

    /// The user pauses, a draft reply is decoded and kept, then they go on: once the draft is
    /// rolled back, the conversation the Thinker answers is exactly the one without the draft.
    @Test(.enabled(if: thinkerDirectory != nil))
    func discardedDraftLeavesTheConversationAsIfNoDraftRan() async throws {
        let thinker = try await Self.tinyThinker(try #require(Self.thinkerDirectory))
        var seed: UInt32 = 7
        let speech = (0 ..< 38_400).map { index -> Float in
            seed = seed &* 1_664_525 &+ 1_013_904_223
            return 0.3 * sin(Float(index) * 0.031) + 0.05 * (Float(seed >> 8) / Float(1 << 24) - 0.5)
        }
        let pause = 20_800
        var greedy = Realtime1Sampling()
        greedy.temperature = 0

        let straight = thinker.makeSession()
        try straight.setSystem(instructions: "Be brief.", tools: [])
        try straight.beginUserAudio()
        _ = try straight.feed(Array(speech[..<pause]))
        _ = try straight.feed(Array(speech[pause...]))
        _ = try straight.finishUserAudio()
        let expected = try straight.beginReply(sampling: greedy).firstTokenLogits()

        let drafted = thinker.makeSession()
        try drafted.setSystem(instructions: "Be brief.", tools: [])
        try drafted.beginUserAudio()
        _ = try drafted.feed(Array(speech[..<pause]))
        let checkpoint = try drafted.checkpointUserAudio()
        _ = try drafted.finishUserAudio()
        let draft = try drafted.beginReply(sampling: greedy)
        for _ in 0 ..< 4 { _ = draft.next() }
        draft.cancel()
        try drafted.addAssistant(Realtime1AssistantTurn(content: "A draft."))
        drafted.restore(checkpoint)
        _ = try drafted.feed(Array(speech[pause...]))
        _ = try drafted.finishUserAudio()
        let logits = try drafted.beginReply(sampling: greedy).firstTokenLogits()

        #expect(drafted.promptIDs == straight.promptIDs)
        #expect(drafted.messages.count == straight.messages.count)
        #expect(allClose(logits, expected, rtol: 1e-4, atol: 1e-4).item(Bool.self))
    }

    /// A function output comes in while the user is already asking the next thing: it goes before
    /// their spoken message, and the cache behind that message is rebuilt at once, while they still
    /// talk, whether it arrives before a draft or during one that is thrown away. The rest of the
    /// turn and its reply then prefill only their own tokens, and the Thinker answers exactly as if
    /// the output had come first.
    @Test(.enabled(if: thinkerDirectory != nil))
    func outputWhileTheUserSpeaksIsPrefilledBeforeTheirMessageAtOnce() async throws {
        let thinker = try await Self.tinyThinker(try #require(Self.thinkerDirectory))
        let speech = (0 ..< 38_400).map { 0.3 * sin(Float($0) * 0.029) }
        let pause = 20_800
        var greedy = Realtime1Sampling()
        greedy.temperature = 0
        let handOff = Realtime1AssistantTurn(content: "Let me check.", toolCalls: [
            Realtime1ToolCall(name: "delegate_to_pi", parameters: [.init(name: "request", value: "Check my notebook.")]),
        ])
        let output = "{\"status\":\"delegated\"}"
        func session() throws -> Realtime1Session {
            let session = thinker.makeSession()
            try session.setSystem(instructions: "Be brief.", tools: [])
            try session.addUserText("Check my notebook.")
            try session.addAssistant(handOff)
            try session.prefillMessages()
            return session
        }

        let straight = try session()
        try straight.addToolOutput(output)
        try straight.beginUserAudio()
        _ = try straight.feed(Array(speech[..<pause]))
        let straightRest = straight.prefilledTokens
        _ = try straight.feed(Array(speech[pause...]))
        _ = try straight.finishUserAudio()
        let expected = try straight.beginReply(sampling: greedy).firstTokenLogits()
        let restTokens = straight.prefilledTokens - straightRest

        enum Arrival { case beforeDraft, withoutDraft, duringDraft }
        for arrival in [Arrival.withoutDraft, .beforeDraft, .duringDraft] {
            let live = try session()
            try live.beginUserAudio()
            _ = try live.feed(Array(speech[..<pause]))
            if arrival != .duringDraft {
                try live.addToolOutput(output)
                #expect(live.needsRebuild)
                while live.needsRebuild { live.rebuildStep() }
            }
            if arrival != .withoutDraft {
                let checkpoint = try live.checkpointUserAudio()
                _ = try live.finishUserAudio()
                if arrival == .duringDraft { try live.addToolOutput(output) }
                let draft = try live.beginReply(sampling: greedy)
                for _ in 0 ..< 4 { _ = draft.next() }
                draft.cancel()
                try live.addAssistant(Realtime1AssistantTurn(content: "A draft."))
                live.restore(checkpoint)
                #expect(live.needsRebuild == (arrival == .duringDraft))
                while live.needsRebuild { live.rebuildStep() }
            }
            let liveRest = live.prefilledTokens
            _ = try live.feed(Array(speech[pause...]))
            _ = try live.finishUserAudio()
            let logits = try live.beginReply(sampling: greedy).firstTokenLogits()

            #expect(live.prefilledTokens - liveRest == restTokens, "\(arrival)")
            #expect(live.promptIDs == straight.promptIDs, "\(arrival)")
            #expect(live.messages.count == 4)
            #expect(allClose(logits, expected, rtol: 1e-4, atol: 1e-4).item(Bool.self), "\(arrival)")
        }
    }
}
