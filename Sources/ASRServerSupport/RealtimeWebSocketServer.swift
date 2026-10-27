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
        guard let query = requestQueryParameters(rawPath) else {
            return .reject(errorResponse(status: 400, "Malformed query string."))
        }
        if let intent = query["intent"], intent != "transcription" {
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
            // RFC 9110 section 15.5.22: a 426 names the protocol to upgrade to.
            return .reject(errorResponse(
                status: 426, "/v1/realtime requires a WebSocket upgrade (Upgrade: websocket).",
                headers: [("Upgrade", "websocket"), ("Sec-WebSocket-Version", "13")]
            ))
        case .unsupportedVersion:
            // RFC 6455 section 4.4: list the versions this server speaks.
            return .reject(errorResponse(
                status: 426, "Unsupported Sec-WebSocket-Version; use 13.",
                headers: [("Sec-WebSocket-Version", "13")]
            ))
        case .badRequest(let message):
            return .reject(errorResponse(status: 400, message))
        }
    }

    static func errorResponse(
        status: Int, _ message: String, headers: [(name: String, value: String)] = []
    ) -> HTTPResponse {
        let json = jsonResponse(status: status, ["error": ["message": message, "type": "invalid_request_error"]])
        return HTTPResponse(status: status, contentType: json.contentType, body: json.body, headers: headers)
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
///
/// `writeLock` serializes frames and may be held through a blocking send (up to
/// `sendTimeoutSeconds`); `fdLock` is only ever held briefly, so shutdown never
/// waits behind a stuck writer. Lock order: `writeLock`, then `fdLock`.
final class WebSocketConnection: @unchecked Sendable {
    private let fd: Int32
    private let writeLock = NSLock()
    private var writable = true
    private let fdLock = NSLock()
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

    /// Server exit: best-effort 1001 without blocking, then wake the reader (and any
    /// writer stuck in `send`); the reader's thread closes the socket.
    func shutdownForServerExit() {
        // A writer mid-frame holds `writeLock`; skip the close frame rather than wait.
        if writeLock.try() {
            sendCloseLocked(code: 1001, reason: "server shutting down", flags: MSG_DONTWAIT)
            writeLock.unlock()
        }
        shutdownSocket(SHUT_RDWR)
    }

    func closeSocket() {
        writeLock.lock()
        writable = false
        fdLock.lock()
        if isOpen {
            isOpen = false
            Darwin.close(fd)
        }
        fdLock.unlock()
        writeLock.unlock()
    }

    private func shutdownSocket(_ how: Int32) {
        fdLock.lock()
        if isOpen { Darwin.shutdown(fd, how) }
        fdLock.unlock()
    }

    private func write(_ data: Data) -> Bool {
        writeLock.lock()
        defer { writeLock.unlock() }
        return writeLocked(data)
    }

    /// Holding `writeLock` keeps `fd` open: `closeSocket` needs that lock first.
    private func writeLocked(_ data: Data, flags: Int32 = 0) -> Bool {
        guard writable else { return false }
        let ok = data.withUnsafeBytes { buffer -> Bool in
            guard let base = buffer.baseAddress else { return true }
            var offset = 0
            while offset < buffer.count {
                let count = Darwin.send(fd, base + offset, buffer.count - offset, flags)
                if count < 0, errno == EINTR { continue }
                if count <= 0 { return false }
                offset += count
            }
            return true
        }
        if !ok {
            // A peer that stopped reading for `sendTimeoutSeconds` is gone; wake the reader.
            writable = false
            shutdownSocket(SHUT_RDWR)
        }
        return ok
    }

    /// Sends one close frame; no data frame follows it (RFC 6455 §5.5.1).
    private func sendCloseLocked(code: UInt16, reason: String, flags: Int32 = 0) {
        _ = writeLocked(
            WebSocketFrameCodec.encode(
                opcode: .close, payload: WebSocketFrameCodec.closePayload(code: code, reason: reason)
            ),
            flags: flags
        )
        writable = false
    }

    /// Close handshake from our side: close frame, FIN, then read until the peer
    /// closes (or a short linger), so unread client data never turns into a reset
    /// that discards our close frame.
    private func finish(code: UInt16, reason: String = "") {
        writeLock.lock()
        sendCloseLocked(code: code, reason: reason)
        writeLock.unlock()
        shutdownSocket(SHUT_WR)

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
    /// Open sockets beyond this get a 503 before the upgrade; each one holds a
    /// thread, and all of them share one serialized model.
    static let maxConnections = 8

    private let backend: any RealtimeASRServing
    private let vad: SileroVAD?
    private let smartTurn: SmartTurn?
    private let registry = RealtimeConnectionRegistry()
    private let slotLock = NSLock()
    private var activeConnections = 0

    /// `smartTurn` is the process-wide semantic_vad scorer; nil disables semantic_vad.
    init(backend: any RealtimeASRServing, vad: SileroVAD?, smartTurn: SmartTurn?) {
        self.backend = backend
        self.vad = vad
        self.smartTurn = smartTurn
    }

    /// Claims a socket slot for `serve`, which releases it. False at the cap.
    func reserveConnection() -> Bool {
        slotLock.lock()
        defer { slotLock.unlock() }
        guard activeConnections < Self.maxConnections else { return false }
        activeConnections += 1
        return true
    }

    static var capacityResponse: HTTPResponse {
        RealtimeEndpoint.errorResponse(
            status: 503, "Too many realtime sessions (max \(maxConnections)); try again later."
        )
    }

    /// Wakes every open realtime socket so shutdown can finish.
    func closeAll() {
        registry.closeAll()
    }

    /// Completes the 101 handshake and runs the session until the socket ends.
    /// Call only after `reserveConnection()` succeeded. Blocks, closes `fd`, and
    /// releases the slot before returning.
    func serve(fd: Int32, accept: String, subprotocol: String?, initialBytes: Data) {
        let connection = WebSocketConnection(fd: fd)
        defer {
            connection.closeSocket()
            slotLock.lock()
            activeConnections -= 1
            slotLock.unlock()
        }
        let response = WebSocketHandshake.switchingProtocolsResponse(accept: accept, subprotocol: subprotocol)
        guard connection.sendRaw(response) else { return }

        let session = RealtimeTranscriptionSession(
            backend: backend,
            scorer: vad.map { SileroRealtimeScorer(vad: $0) },
            turnScorer: smartTurn,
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
