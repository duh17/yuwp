#if canImport(Darwin)
import Darwin
#else
import Glibc
#endif
import Foundation
import NativeASR

// `/v1/realtime` on the BSD-socket HTTP server: classify the request, finish the
// upgrade, then run the framed read loop for one `RealtimeTranscriptionSession`.

enum RealtimeEndpoint {
    static let path = "/v1/realtime"
    static let subprotocols = ["realtime"]
    /// One text event; PCM appends are base64 so this is ~6 MiB of audio.
    static let maxMessageBytes = 8 * 1024 * 1024
    /// Idle window with no client frame before the socket is closed.
    static let idleTimeoutSeconds = 15 * 60
    /// Bound on a single blocked write before the peer is treated as gone.
    static let sendTimeoutSeconds = 10
    /// How long a closing socket keeps reading so the peer sees our close frame, not a reset.
    static let closeLingerSeconds = 2

    enum Classification {
        case notRealtime
        case reject(HTTPResponse)
        case upgrade(accept: String, subprotocol: String?)
    }

    static func classify(_ request: HTTPRequest) -> Classification {
        let rawPath = request.path
        let path = rawPath.split(separator: "?").first.map(String.init) ?? rawPath
        guard path == Self.path else { return .notRealtime }
        guard request.method == "GET" else {
            return .reject(errorResponse(status: 405, "method not allowed; /v1/realtime is a WebSocket endpoint"))
        }
        if let intent = queryValue("intent", in: rawPath), intent != "transcription" {
            return .reject(errorResponse(
                status: 400,
                "Unsupported intent '\(intent)'. This server only serves transcription sessions (?intent=transcription)."
            ))
        }
        switch WebSocketHandshake.evaluate(
            method: request.method, headers: request.headers, supportedSubprotocols: subprotocols
        ) {
        case .upgrade(let accept, let subprotocol):
            return .upgrade(accept: accept, subprotocol: subprotocol)
        case .notUpgrade:
            return .reject(errorResponse(
                status: 426, "/v1/realtime requires a WebSocket upgrade (Upgrade: websocket)."
            ))
        case .unsupportedVersion:
            return .reject(errorResponse(status: 426, "Unsupported Sec-WebSocket-Version; use 13."))
        case .badRequest(let message):
            return .reject(errorResponse(status: 400, message))
        }
    }

    private static func errorResponse(status: Int, _ message: String) -> HTTPResponse {
        jsonResponse(status: status, ["error": ["message": message, "type": "invalid_request_error"]])
    }

    private static func queryValue(_ name: String, in rawPath: String) -> String? {
        guard let start = rawPath.firstIndex(of: "?") else { return nil }
        var components = URLComponents()
        components.percentEncodedQuery = String(rawPath[rawPath.index(after: start)...])
        return components.queryItems?.first { $0.name == name }?.value
    }
}

/// Tracks live realtime sockets so shutdown can wake their readers.
final class RealtimeConnectionRegistry: @unchecked Sendable {
    private let lock = NSLock()
    private var connections: [ObjectIdentifier: WebSocketConnection] = [:]

    func add(_ connection: WebSocketConnection) {
        lock.lock()
        connections[ObjectIdentifier(connection)] = connection
        lock.unlock()
    }

    func remove(_ connection: WebSocketConnection) {
        lock.lock()
        connections.removeValue(forKey: ObjectIdentifier(connection))
        lock.unlock()
    }

    func closeAll() {
        lock.lock()
        let open = Array(connections.values)
        lock.unlock()
        for connection in open { connection.shutdownForServerExit() }
    }
}

/// One upgraded socket: serialized writes and the blocking read loop. Owns `fd`
/// and closes it in `closeSocket`, so no other thread can touch a reused fd.
final class WebSocketConnection: @unchecked Sendable {
    private let fd: Int32
    private let lock = NSLock()
    private var writable = true
    private var isOpen = true

    init(fd: Int32) {
        self.fd = fd
    }

    @discardableResult
    func sendText(_ text: String) -> Bool {
        write(WebSocketFrameCodec.encode(opcode: .text, payload: Data(text.utf8)))
    }

    /// Raw bytes (the 101 response) before any frame.
    func sendRaw(_ data: Data) -> Bool {
        write(data)
    }

    /// Server exit: send 1001 and wake the reader, which then closes the socket.
    func shutdownForServerExit() {
        lock.lock()
        defer { lock.unlock() }
        guard isOpen else { return }
        sendCloseLocked(code: 1001, reason: "server shutting down")
        Darwin.shutdown(fd, SHUT_RDWR)
    }

    func closeSocket() {
        lock.lock()
        defer { lock.unlock() }
        writable = false
        guard isOpen else { return }
        isOpen = false
        Darwin.close(fd)
    }

    private func write(_ data: Data) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return writeLocked(data)
    }

    private func writeLocked(_ data: Data) -> Bool {
        guard writable else { return false }
        let ok = data.withUnsafeBytes { buffer -> Bool in
            guard let base = buffer.baseAddress else { return true }
            var offset = 0
            while offset < buffer.count {
                let count = Darwin.send(fd, base + offset, buffer.count - offset, 0)
                if count < 0, errno == EINTR { continue }
                if count <= 0 { return false }
                offset += count
            }
            return true
        }
        if !ok {
            // A peer that stopped reading for `sendTimeoutSeconds` is gone; wake the reader.
            writable = false
            Darwin.shutdown(fd, SHUT_RDWR)
        }
        return ok
    }

    /// Sends one close frame; no data frame follows it (RFC 6455 §5.5.1).
    private func sendCloseLocked(code: UInt16, reason: String) {
        _ = writeLocked(WebSocketFrameCodec.encode(
            opcode: .close, payload: WebSocketFrameCodec.closePayload(code: code, reason: reason)
        ))
        writable = false
    }

    /// Close handshake from our side: close frame, FIN, then read until the peer
    /// closes (or a short linger), so unread client data never turns into a reset
    /// that discards our close frame.
    private func finish(code: UInt16, reason: String = "") {
        lock.lock()
        sendCloseLocked(code: code, reason: reason)
        Darwin.shutdown(fd, SHUT_WR)
        lock.unlock()

        var timeout = timeval(tv_sec: RealtimeEndpoint.closeLingerSeconds, tv_usec: 0)
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, socklen_t(MemoryLayout<timeval>.size))
        let deadline = Date().addingTimeInterval(TimeInterval(RealtimeEndpoint.closeLingerSeconds))
        var scratch = [UInt8](repeating: 0, count: 4096)
        while Date() < deadline {
            let count = recv(fd, &scratch, scratch.count, 0)
            if count > 0 { continue }
            if count < 0, errno == EINTR { continue }
            return
        }
    }

    /// Blocking read loop; returns once the socket is done. The caller then closes it.
    func run(initialBytes: Data, session: RealtimeTranscriptionSession) {
        var timeout = timeval(tv_sec: RealtimeEndpoint.idleTimeoutSeconds, tv_usec: 0)
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, socklen_t(MemoryLayout<timeval>.size))
        var sendTimeout = timeval(tv_sec: RealtimeEndpoint.sendTimeoutSeconds, tv_usec: 0)
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &sendTimeout, socklen_t(MemoryLayout<timeval>.size))

        var decoder = WebSocketFrameDecoder(maxPayloadBytes: RealtimeEndpoint.maxMessageBytes)
        var assembler = WebSocketMessageAssembler(maxMessageBytes: RealtimeEndpoint.maxMessageBytes)
        decoder.append(initialBytes)
        var readBuffer = [UInt8](repeating: 0, count: 64 * 1024)

        while true {
            do {
                while let frame = try decoder.nextFrame() {
                    guard let message = try assembler.ingest(frame) else { continue }
                    switch message {
                    case .text(let text):
                        session.handle(text: text)
                    case .binary:
                        session.handleBinary()
                    case .ping(let payload):
                        _ = write(WebSocketFrameCodec.encode(opcode: .pong, payload: payload))
                    case .pong:
                        break
                    case .close(let code, _):
                        // Echo the peer's code; an empty close is answered with 1000.
                        finish(code: code ?? 1000)
                        return
                    }
                }
            } catch {
                finish(code: error.closeCode, reason: error.reason)
                return
            }

            let count = recv(fd, &readBuffer, readBuffer.count, 0)
            if count == 0 { return }
            if count < 0 {
                if errno == EINTR { continue }
                if errno == EAGAIN || errno == EWOULDBLOCK { finish(code: 1001, reason: "idle timeout") }
                return
            }
            decoder.append(Data(readBuffer[..<count]))
        }
    }
}

/// Serves upgraded `/v1/realtime` sockets for the HTTP server.
final class RealtimeTranscriptionServer: @unchecked Sendable {
    private let backend: any RealtimeASRServing
    private let vad: SileroVAD?
    private let registry = RealtimeConnectionRegistry()

    init(backend: any RealtimeASRServing, vad: SileroVAD?) {
        self.backend = backend
        self.vad = vad
    }

    /// Wakes every open realtime socket so shutdown can finish.
    func closeAll() {
        registry.closeAll()
    }

    /// Completes the 101 handshake and runs the session until the socket ends.
    /// Blocks, and closes `fd` before returning.
    func serve(fd: Int32, accept: String, subprotocol: String?, initialBytes: Data) {
        let connection = WebSocketConnection(fd: fd)
        defer { connection.closeSocket() }
        let response = WebSocketHandshake.switchingProtocolsResponse(accept: accept, subprotocol: subprotocol)
        guard connection.sendRaw(response) else { return }

        let session = RealtimeTranscriptionSession(
            backend: backend,
            scorer: vad.map { SileroRealtimeScorer(vad: $0) },
            send: { [connection] text in connection.sendText(text) }
        )
        registry.add(connection)
        defer { registry.remove(connection) }
        log("Realtime socket opened")
        session.start()
        connection.run(initialBytes: initialBytes, session: session)
        session.close()
        session.waitUntilIdle()
        log("Realtime socket closed")
    }
}
