import ASRIPC
import DictationCore
import Foundation
import Testing
@testable import Yuwp

@Suite("yuwp-asr stdio transport", .serialized)
struct NativeASRStdioTransportTests {
    @Test func feedsBecomeSnapshotsAndStopReturnsTheTakesWords() async throws {
        let server = FakeStdioServer { request in
            switch request.command {
            case .create:
                ASRIPCResponse(id: request.id, ok: true, sessionID: "s1")
            case .feed where request.id == 2:
                ASRIPCResponse(
                    id: request.id, ok: true, text: "hello", committedText: "hello", activeText: "",
                    updateKind: "segment_commit", words: [ASRIPCWord(word: "hello", start: 0, end: 0.4)]
                )
            case .feed where request.id == 3:
                ASRIPCResponse(id: request.id, ok: true, text: "")
            case .feed:
                ASRIPCResponse(
                    id: request.id, ok: true, text: "hello wor", updateKind: "partial",
                    words: [ASRIPCWord(word: "wor", start: 0.5, end: 0.7)]
                )
            default:
                ASRIPCResponse(id: request.id, ok: true, text: "Hello world.", batchModel: "final-model")
            }
        }
        let stdio = NativeASRStdioTransport(bridge: server.bridge)
        let transport = LanguagePinnedTransport(base: stdio, language: "Chinese")

        _ = try await transport.start(vocabulary: ["Yuwp"], language: "zh")
        try await transport.sendAudio(Data(count: 3200))
        try await transport.sendAudio(Data(count: 3200))
        try await transport.sendAudio(Data(count: 3200))
        let final = try await transport.stop()

        let create = try #require(server.requests.first)
        #expect(create.command == .create)
        #expect(create.language == "Chinese")
        #expect(create.contextualStrings == ["Yuwp"])
        #expect(stdio.serverSessionID == "s1")

        var events: [String] = []
        for await event in transport.updates {
            if case .replaceFinalTranscript(let text, let snap, let committed, _) = event {
                events.append("\(text)|\(snap)|\(committed ?? "-")")
            }
        }
        #expect(events == ["hello|true|hello", "hello wor|false|-"])
        #expect(final.text == "Hello world.")
        #expect(final.batchModel == "final-model")
        #expect(final.words == [
            DictationWord(word: "hello", start: 0, end: 0.4),
            DictationWord(word: "wor", start: 0.5, end: 0.7),
        ])
    }

    @Test func aRejectedFeedKeepsTheTakeGoing() async throws {
        let server = FakeStdioServer { request in
            switch request.command {
            case .create:
                ASRIPCResponse(id: request.id, ok: true, sessionID: "s1")
            case .feed where request.id == 2:
                ASRIPCResponse(id: request.id, ok: false, error: "decode failed")
            default:
                ASRIPCResponse(id: request.id, ok: true, text: "still here")
            }
        }
        let transport = NativeASRStdioTransport(bridge: server.bridge)

        _ = try await transport.start(vocabulary: [], language: nil)
        try await transport.sendAudio(Data(count: 3200))
        try await transport.sendAudio(Data(count: 3200))
        let final = try await transport.stop()

        #expect(final.text == "still here")
        #expect(server.requests.map(\.command) == [.create, .feed, .feed, .stop])
    }

    @Test func aBrokenPipeEndsTheTake() async throws {
        let server = FakeStdioServer { request in
            ASRIPCResponse(id: request.id, ok: true, sessionID: "s1")
        }
        let transport = NativeASRStdioTransport(bridge: server.bridge)
        _ = try await transport.start(vocabulary: [], language: nil)

        server.bridge.close()

        await #expect(throws: NativeASRStdioBridge.Failure.closed) {
            try await transport.sendAudio(Data(count: 3200))
        }
    }

    /// Esc-cancel discards the server session, and the take releases its transport as soon as
    /// cancel returns. The discard must still reach the server while a feed round trip is in flight.
    @Test func discardIsSentAfterTheTransportIsReleased() async throws {
        let feedRelease = DispatchSemaphore(value: 0)
        let server = FakeStdioServer { request in
            switch request.command {
            case .create:
                return ASRIPCResponse(id: request.id, ok: true, sessionID: "s1")
            case .feed:
                feedRelease.wait()
                return ASRIPCResponse(id: request.id, ok: true, text: "")
            default:
                return ASRIPCResponse(id: request.id, ok: true)
            }
        }
        var transport: NativeASRStdioTransport? = NativeASRStdioTransport(bridge: server.bridge)
        _ = try await transport?.start(vocabulary: [], language: nil)

        let feed = Task { [weak transport] in
            try? await transport?.sendAudio(Data(count: 3200))
        }
        #expect(server.waitForRequest { $0.command == .feed } != nil)

        transport?.cancel()
        transport = nil
        feedRelease.signal()
        await feed.value

        let discard = server.waitForRequest { $0.command == .discard }
        #expect(discard?.sessionID == "s1", "discard never reached the server")
    }
}

/// Answers framed stdio requests on its own thread, recording each one.
private final class FakeStdioServer: @unchecked Sendable {
    let bridge: NativeASRStdioBridge
    private let condition = NSCondition()
    private var received: [ASRIPCRequest] = []

    init(respond: @escaping @Sendable (ASRIPCRequest) -> ASRIPCResponse) {
        let toServer = Pipe()
        let toClient = Pipe()
        bridge = NativeASRStdioBridge(
            inputHandle: toServer.fileHandleForWriting,
            outputHandle: toClient.fileHandleForReading
        )
        let input = toServer.fileHandleForReading
        let output = toClient.fileHandleForWriting
        Thread { [self] in
            while let request = Self.readRequest(from: input) {
                condition.lock()
                received.append(request)
                condition.broadcast()
                condition.unlock()
                guard let frame = try? ASRIPCCodec.encode(respond(request)) else { return }
                output.write(frame)
            }
        }.start()
    }

    var requests: [ASRIPCRequest] {
        condition.lock()
        defer { condition.unlock() }
        return received
    }

    func waitForRequest(timeout: TimeInterval = 5, _ matches: (ASRIPCRequest) -> Bool) -> ASRIPCRequest? {
        let deadline = Date().addingTimeInterval(timeout)
        condition.lock()
        defer { condition.unlock() }
        while true {
            if let match = received.first(where: matches) { return match }
            guard condition.wait(until: deadline) else { return received.first(where: matches) }
        }
    }

    /// The next request, or nil once the client closed its end.
    private static func readRequest(from input: FileHandle) -> ASRIPCRequest? {
        let header = input.readData(ofLength: ASRIPCFrameCodec.headerSize)
        guard let lengths = ASRIPCFrameCodec.decodeHeader(header) else { return nil }
        let metadata = input.readData(ofLength: lengths.metadataLength)
        _ = input.readData(ofLength: lengths.binaryLength)
        return try? ASRIPCCodec.decodeRequest(metadata: metadata)
    }
}
