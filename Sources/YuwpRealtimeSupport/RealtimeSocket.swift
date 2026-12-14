#if canImport(Darwin)
import Darwin
#else
import Glibc
#endif
import Foundation

// `/v1/realtime` on a BSD-socket HTTP server: classify the request, finish the
// upgrade, then run the framed read loop for one session. Shared by the
// yuwp-asr transcription socket and the yuwp-tts voice socket.

package enum RealtimeEndpoint {
    package static let path = "/v1/realtime"
    static let subprotocols = ["realtime"]
    /// One text event; PCM appends are base64 so this is ~6 MiB of audio.
    static let maxMessageBytes = 8 * 1024 * 1024
    /// Idle window with no client frame before the socket is closed.
    static let idleTimeoutSeconds = 15 * 60
    /// Bound on a single blocked write before the peer is treated as gone.
    static let sendTimeoutSeconds = 10
    /// How long a closing socket keeps reading so the peer sees our close frame, not a reset.
    static let closeLingerSeconds = 2

    /// An HTTP error answer, before any upgrade.
    package struct Rejection: Equatable {
        package var status: Int
        package var message: String
        package var headers: [Header] = []

        package init(status: Int, message: String, headers: [Header] = []) {
            self.status = status
            self.message = message
            self.headers = headers
        }

        package struct Header: Equatable {
            package var name: String
            package var value: String
        }
    }

    package enum Classification: Equatable {
        case notRealtime
        case reject(Rejection)
        case upgrade(accept: String, subprotocol: String?)
    }

    /// `checkQuery` returns a 400 message for a query this server does not serve.
    package static func classify(
        method: String,
        rawPath: String,
        headers: [String: String],
        checkQuery: ([String: String]) -> String?
    ) -> Classification {
        let path = rawPath.split(separator: "?").first.map(String.init) ?? rawPath
        guard path == Self.path else { return .notRealtime }
        guard method == "GET" else {
            return .reject(.init(status: 405, message: "method not allowed; /v1/realtime is a WebSocket endpoint"))
        }
        guard let query = requestQueryParameters(rawPath) else {
            return .reject(.init(status: 400, message: "Malformed query string."))
        }
        if let message = checkQuery(query) {
            return .reject(.init(status: 400, message: message))
        }
        switch WebSocketHandshake.evaluate(method: method, headers: headers, supportedSubprotocols: subprotocols) {
        case .upgrade(let accept, let subprotocol):
            return .upgrade(accept: accept, subprotocol: subprotocol)
        case .notUpgrade:
            // RFC 9110 section 15.5.22: a 426 names the protocol to upgrade to.
            return .reject(.init(
                status: 426, message: "/v1/realtime requires a WebSocket upgrade (Upgrade: websocket).",
                headers: [.init(name: "Upgrade", value: "websocket"), .init(name: "Sec-WebSocket-Version", value: "13")]
            ))
        case .unsupportedVersion:
            // RFC 6455 section 4.4: list the versions this server speaks.
            return .reject(.init(
                status: 426, message: "Unsupported Sec-WebSocket-Version; use 13.",
                headers: [.init(name: "Sec-WebSocket-Version", value: "13")]
            ))
        case .badRequest(let message):
            return .reject(.init(status: 400, message: message))
        }
    }

    /// The JSON body of a rejection.
    package static func errorBody(_ message: String) -> Data {
        let json: [String: Any] = ["error": ["message": message, "type": "invalid_request_error"]]
        return (try? JSONSerialization.data(withJSONObject: json)) ?? Data("{}".utf8)
    }
}

/// Percent-decoded query parameters of a request target (`/path?a=1&b=2`); the first
/// occurrence of a name wins. Nil when an escape is malformed (`%zz`). Unlike
/// `URLComponents.percentEncodedQuery`, which traps on characters such as `|`, this
/// accepts any query a client can send.
package func requestQueryParameters(_ rawPath: String) -> [String: String]? {
    guard let start = rawPath.firstIndex(of: "?") else { return [:] }
    var parameters: [String: String] = [:]
    for pair in rawPath[rawPath.index(after: start)...].split(separator: "&") {
        let parts = pair.split(separator: "=", maxSplits: 1, omittingEmptySubsequences: false)
        guard let name = String(parts[0]).removingPercentEncoding,
              let value = (parts.count > 1 ? String(parts[1]) : "").removingPercentEncoding
        else { return nil }
        if parameters[name] == nil { parameters[name] = value }
    }
    return parameters
}

/// What the read loop hands one upgraded socket's session.
package protocol RealtimeSocketSession: AnyObject {
    /// Sends `session.created`.
    func start()
    func handle(text: String)
    func handle(binary: Data)
    /// Socket gone: stop emitting and drop in-flight work.
    func close()
    /// Blocks until the session's queued work has run.
    func waitUntilIdle()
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
package final class WebSocketConnection: @unchecked Sendable {
    private let fd: Int32
    private let writeLock = NSLock()
    private var writable = true
    private let fdLock = NSLock()
    private var isOpen = true

    init(fd: Int32) {
        self.fd = fd
    }

    @discardableResult
    package func sendText(_ text: String) -> Bool {
        write(WebSocketFrameCodec.encode(opcode: .text, payload: Data(text.utf8)))
    }

    @discardableResult
    package func sendBinary(_ data: Data) -> Bool {
        write(WebSocketFrameCodec.encode(opcode: .binary, payload: data))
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
    func run(initialBytes: Data, session: any RealtimeSocketSession) {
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
                    case .binary(let data):
                        session.handle(binary: data)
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

/// Serves upgraded `/v1/realtime` sockets for an HTTP server: one thread per socket,
/// at most `maxConnections` at a time.
package final class RealtimeSocketServer: @unchecked Sendable {
    package let maxConnections: Int
    private let label: String
    private let log: @Sendable (String) -> Void
    private let makeSession: (WebSocketConnection) -> any RealtimeSocketSession
    private let registry = RealtimeConnectionRegistry()
    private let slotLock = NSLock()
    private var activeConnections = 0

    /// `makeSession` builds the session for a socket that just upgraded; it sends through the connection.
    package init(
        maxConnections: Int,
        label: String,
        log: @escaping @Sendable (String) -> Void,
        makeSession: @escaping (WebSocketConnection) -> any RealtimeSocketSession
    ) {
        self.maxConnections = maxConnections
        self.label = label
        self.log = log
        self.makeSession = makeSession
    }

    /// Claims a socket slot for `serve`, which releases it. False at the cap.
    package func reserveConnection() -> Bool {
        slotLock.lock()
        defer { slotLock.unlock() }
        guard activeConnections < maxConnections else { return false }
        activeConnections += 1
        return true
    }

    package var capacityRejection: RealtimeEndpoint.Rejection {
        .init(status: 503, message: "Too many \(label) sessions (max \(maxConnections)); try again later.")
    }

    /// Wakes every open realtime socket so shutdown can finish.
    package func closeAll() {
        registry.closeAll()
    }

    /// Completes the 101 handshake and runs the session until the socket ends.
    /// Call only after `reserveConnection()` succeeded. Blocks, closes `fd`, and
    /// releases the slot before returning.
    package func serve(fd: Int32, accept: String, subprotocol: String?, initialBytes: Data) {
        let connection = WebSocketConnection(fd: fd)
        defer {
            connection.closeSocket()
            slotLock.lock()
            activeConnections -= 1
            slotLock.unlock()
        }
        let response = WebSocketHandshake.switchingProtocolsResponse(accept: accept, subprotocol: subprotocol)
        guard connection.sendRaw(response) else { return }

        let session = makeSession(connection)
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
