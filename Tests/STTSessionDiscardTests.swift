import ASRIPC
import Foundation
import Testing
@testable import Yuwp

/// Esc-cancel discards the server session, and the app releases its STT session as soon as
/// cancel returns. The discard must still reach the server while the client queue is busy
/// with a feed round trip.
@Suite("STT session discard after release", .serialized)
struct STTSessionDiscardTests {
    @Test @MainActor func stdioDiscardIsSentAfterSessionIsReleased() throws {
        let toServer = Pipe()
        let toClient = Pipe()
        let server = FakeStdioServer(input: toServer.fileHandleForReading, output: toClient.fileHandleForWriting)
        var session: NativeASRStdioSession? = NativeASRStdioSession(bridge: NativeASRStdioBridge(
            inputHandle: toServer.fileHandleForWriting,
            outputHandle: toClient.fileHandleForReading
        ))

        session?.begin(language: nil, contextualStrings: [])
        let create = try #require(server.readRequest())
        #expect(create.command == .create)
        try server.reply(ASRIPCResponse(id: create.id, ok: true, sessionID: "s1"))

        session?.feedAudio(Data(count: 3200))
        let feed = try #require(server.readRequest())
        #expect(feed.command == .feed)

        // Cancel and release while the feed is still in flight.
        session?.discard()
        session = nil
        try server.reply(ASRIPCResponse(id: feed.id, ok: true, text: ""))

        let discard = try #require(server.readRequest(), "discard never reached the server")
        #expect(discard.command == .discard)
        #expect(discard.sessionID == "s1")
        try server.reply(ASRIPCResponse(id: discard.id, ok: true))
    }

    @Test @MainActor func httpDiscardIsSentAfterSessionIsReleased() throws {
        URLProtocol.registerClass(StubASRURLProtocol.self)
        defer { URLProtocol.unregisterClass(StubASRURLProtocol.self) }
        let stub = StubASRURLProtocol.state
        stub.reset()

        var session: NativeASRSession? = NativeASRSession(host: StubASRURLProtocol.host, port: 1)
        session?.begin(language: nil, contextualStrings: [])
        #expect(stub.waitForRequest { $0.method == "POST" && $0.path.hasSuffix("/stream") })

        session?.feedAudio(Data(count: 3200))
        #expect(stub.waitForRequest { $0.method == "POST" && $0.path.hasSuffix("/stream/h1") })

        // Cancel and release while the feed is still in flight.
        session?.discard()
        session = nil
        stub.releaseFeed()

        #expect(stub.waitForRequest {
            $0.method == "DELETE" && $0.path.hasSuffix("/stream/h1") && $0.query == "discard=true"
        }, "discard never reached the server")
    }
}

/// Answers framed stdio requests on the test's thread.
private struct FakeStdioServer {
    let input: FileHandle
    let output: FileHandle

    /// The next request, or nil once the client closed its end.
    func readRequest() -> ASRIPCRequest? {
        let header = input.readData(ofLength: ASRIPCFrameCodec.headerSize)
        guard let lengths = ASRIPCFrameCodec.decodeHeader(header) else { return nil }
        let metadata = input.readData(ofLength: lengths.metadataLength)
        _ = input.readData(ofLength: lengths.binaryLength)
        return try? ASRIPCCodec.decodeRequest(metadata: metadata)
    }

    func reply(_ response: ASRIPCResponse) throws {
        output.write(try ASRIPCCodec.encode(response))
    }
}

/// Serves the stream endpoints for one host; holds each feed until the test releases it.
private final class StubASRURLProtocol: URLProtocol, @unchecked Sendable {
    static let host = "stt-discard-test.invalid"
    static let state = StubState()

    struct Request: Sendable {
        let method: String
        let path: String
        let query: String?
    }

    final class StubState: @unchecked Sendable {
        private let condition = NSCondition()
        private var requests: [Request] = []
        private var feedReleased = false

        func reset() {
            condition.lock()
            requests = []
            feedReleased = false
            condition.unlock()
        }

        func record(_ request: Request) {
            condition.lock()
            requests.append(request)
            condition.broadcast()
            condition.unlock()
        }

        func releaseFeed() {
            condition.lock()
            feedReleased = true
            condition.broadcast()
            condition.unlock()
        }

        func waitForFeedRelease() {
            condition.lock()
            while !feedReleased { condition.wait() }
            condition.unlock()
        }

        func waitForRequest(timeout: TimeInterval = 5, _ matches: (Request) -> Bool) -> Bool {
            let deadline = Date().addingTimeInterval(timeout)
            condition.lock()
            defer { condition.unlock() }
            while !requests.contains(where: matches) {
                guard condition.wait(until: deadline) else { return requests.contains(where: matches) }
            }
            return true
        }
    }

    override class func canInit(with request: URLRequest) -> Bool {
        request.url?.host == host
    }

    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        guard let url = request.url else { return }
        let entry = Request(method: request.httpMethod ?? "GET", path: url.path, query: url.query)
        Self.state.record(entry)
        let body: [String: Any]
        switch entry.method {
        case "POST" where entry.path.hasSuffix("/stream"):
            body = ["session_id": "h1"]
        case "POST":
            Self.state.waitForFeedRelease()
            body = ["text": ""]
        default:
            body = ["session_id": "h1", "discarded": true]
        }
        let data = (try? JSONSerialization.data(withJSONObject: body)) ?? Data()
        if let response = HTTPURLResponse(url: url, statusCode: 200, httpVersion: "HTTP/1.1", headerFields: nil) {
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        }
        client?.urlProtocol(self, didLoad: data)
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
}
