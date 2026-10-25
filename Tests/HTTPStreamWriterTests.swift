import Foundation
import Testing
import YuwpHTTPServerSupport

/// A streaming TTS response stops generating when the client hangs up; these pin the signal it
/// relies on over a real connected socket.
@Suite("HTTP stream writer disconnect")
struct HTTPStreamWriterTests {
    private final class Observed: @unchecked Sendable {
        var openWhileConnected: Bool?
        var acceptedWhileConnected: Bool?
        var closedAfterHangUp: Bool?
        var acceptedAfterHangUp: Bool?
    }

    @Test func reportsClosedOnceTheClientHangsUp() throws {
        var fds: [Int32] = [0, 0]
        try #require(socketpair(AF_UNIX, SOCK_STREAM, 0, &fds) == 0)
        let (server, client) = (fds[0], fds[1])
        defer { close(server) }
        let observed = Observed()

        let response = streamingResponse(status: 200, contentType: "application/x-ndjson") { writer in
            observed.openWhileConnected = !writer.isClosed
            observed.acceptedWhileConnected = writer.write("{\"event\":\"audio\"}\n")
            close(client)
            observed.closedAfterHangUp = writer.isClosed
            observed.acceptedAfterHangUp = writer.write("{\"event\":\"audio\"}\n")
        }
        writeHTTPResponse(fd: server, response: response)

        #expect(observed.openWhileConnected == true)
        #expect(observed.acceptedWhileConnected == true)
        #expect(observed.closedAfterHangUp == true)
        #expect(observed.acceptedAfterHangUp == false)
    }

    /// A PCM stream that fails after audio started must not end like a clean short body.
    @Test func abortEndsTheBodyWithoutTheTerminatingChunk() {
        final class Sent: @unchecked Sendable { var finalChunk = false }
        let sent = Sent()
        let writer = HTTPStreamWriter(writeChunk: { _ in true }, writeFinalChunk: { sent.finalChunk = true })

        #expect(writer.write("audio"))
        writer.abort()
        #expect(writer.isClosed)
        #expect(!writer.write("more"))
        writer.finish()
        #expect(!sent.finalChunk)
    }

    @Test func reportsClosedAfterAFailedSend() {
        let writer = HTTPStreamWriter(writeChunk: { _ in false }, writeFinalChunk: {})

        #expect(!writer.isClosed)
        #expect(!writer.write("chunk"))
        #expect(writer.isClosed)
    }
}
