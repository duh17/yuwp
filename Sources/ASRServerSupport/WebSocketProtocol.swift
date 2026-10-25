import CryptoKit
import Foundation

// Minimal RFC 6455 server side: handshake, frame codec, message reassembly.
// Pure value code with no sockets so the boundaries are testable; the socket
// loop lives in `WebSocketConnection`.

// MARK: - Handshake

enum WebSocketHandshake {
    static let guid = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

    enum Outcome: Equatable {
        /// Valid upgrade; `subprotocol` is the offered protocol we echo, if any.
        case upgrade(accept: String, subprotocol: String?)
        /// Not an upgrade request at all (plain HTTP).
        case notUpgrade
        case unsupportedVersion
        case badRequest(String)
    }

    /// `Sec-WebSocket-Accept` for a client key (RFC 6455 §4.2.2).
    static func acceptKey(for clientKey: String) -> String {
        Data(Insecure.SHA1.hash(data: Data((clientKey + guid).utf8))).base64EncodedString()
    }

    /// `supportedSubprotocols` are echoed when the client offers one, so browser
    /// clients that always request `realtime` still connect.
    static func evaluate(
        method: String,
        headers: [String: String],
        supportedSubprotocols: [String] = []
    ) -> Outcome {
        guard method == "GET" else { return .notUpgrade }
        guard headerTokens(headers["upgrade"]).contains("websocket") else { return .notUpgrade }
        guard headerTokens(headers["connection"]).contains("upgrade") else {
            return .badRequest("Connection header must contain 'Upgrade'.")
        }
        guard headers["sec-websocket-version"]?.trimmingCharacters(in: .whitespaces) == "13" else {
            return .unsupportedVersion
        }
        guard let key = headers["sec-websocket-key"]?.trimmingCharacters(in: .whitespaces),
              let decoded = Data(base64Encoded: key), decoded.count == 16
        else {
            return .badRequest("Sec-WebSocket-Key must be a base64-encoded 16-byte nonce.")
        }
        let offered = headerTokens(headers["sec-websocket-protocol"], lowercased: false)
        let subprotocol = offered.first { supportedSubprotocols.contains($0) }
        return .upgrade(accept: acceptKey(for: key), subprotocol: subprotocol)
    }

    static func switchingProtocolsResponse(accept: String, subprotocol: String?) -> Data {
        var head = "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
        head += "Sec-WebSocket-Accept: \(accept)\r\n"
        if let subprotocol { head += "Sec-WebSocket-Protocol: \(subprotocol)\r\n" }
        head += "\r\n"
        return Data(head.utf8)
    }

    private static func headerTokens(_ value: String?, lowercased: Bool = true) -> [String] {
        (value ?? "").split(separator: ",").map {
            let token = $0.trimmingCharacters(in: .whitespaces)
            return lowercased ? token.lowercased() : token
        }
    }
}

// MARK: - Frames

enum WebSocketOpcode: UInt8 {
    case continuation = 0x0
    case text = 0x1
    case binary = 0x2
    case close = 0x8
    case ping = 0x9
    case pong = 0xA

    var isControl: Bool { rawValue >= 0x8 }
}

struct WebSocketFrame: Equatable {
    var fin: Bool
    var opcode: WebSocketOpcode
    /// Unmasked payload.
    var payload: Data
}

/// A protocol violation that ends the connection with `closeCode`.
struct WebSocketProtocolError: Error, Equatable {
    var closeCode: UInt16
    var reason: String

    static func protocolViolation(_ reason: String) -> Self { Self(closeCode: 1002, reason: reason) }
    static func tooBig(_ reason: String) -> Self { Self(closeCode: 1009, reason: reason) }
    static func invalidPayload(_ reason: String) -> Self { Self(closeCode: 1007, reason: reason) }
}

enum WebSocketFrameCodec {
    /// Server-to-client frame (never masked).
    static func encode(opcode: WebSocketOpcode, payload: Data = Data(), fin: Bool = true) -> Data {
        var frame = Data()
        frame.reserveCapacity(payload.count + 10)
        frame.append((fin ? 0x80 : 0x00) | opcode.rawValue)
        switch payload.count {
        case 0...125:
            frame.append(UInt8(payload.count))
        case 126...0xFFFF:
            frame.append(126)
            frame.append(UInt8(payload.count >> 8))
            frame.append(UInt8(payload.count & 0xFF))
        default:
            frame.append(127)
            for shift in stride(from: 56, through: 0, by: -8) {
                frame.append(UInt8((UInt64(payload.count) >> UInt64(shift)) & 0xFF))
            }
        }
        frame.append(payload)
        return frame
    }

    static func closePayload(code: UInt16, reason: String = "") -> Data {
        var payload = Data([UInt8(code >> 8), UInt8(code & 0xFF)])
        // Control payloads are capped at 125 bytes; keep the reason within 123,
        // cut on a scalar boundary so it stays valid UTF-8.
        var length = 0
        for scalar in reason.unicodeScalars {
            let width = UTF8.width(scalar)
            guard length + width <= 123 else { break }
            length += width
        }
        payload.append(contentsOf: reason.utf8.prefix(length))
        return payload
    }
}

/// Incremental decoder for client-to-server frames.
struct WebSocketFrameDecoder {
    let maxPayloadBytes: Int
    private var buffer = Data()

    init(maxPayloadBytes: Int) {
        self.maxPayloadBytes = maxPayloadBytes
    }

    mutating func append(_ data: Data) {
        buffer.append(data)
    }

    /// Next complete frame, or nil when more bytes are needed.
    mutating func nextFrame() throws(WebSocketProtocolError) -> WebSocketFrame? {
        let bytes = buffer
        guard bytes.count >= 2 else { return nil }
        let base = bytes.startIndex
        let b0 = bytes[base]
        let b1 = bytes[base + 1]

        guard b0 & 0x70 == 0 else { throw .protocolViolation("reserved bits set") }
        guard let opcode = WebSocketOpcode(rawValue: b0 & 0x0F) else {
            throw .protocolViolation("unknown opcode")
        }
        let fin = b0 & 0x80 != 0
        guard b1 & 0x80 != 0 else { throw .protocolViolation("client frames must be masked") }

        var offset = 2
        var length = UInt64(b1 & 0x7F)
        if length == 126 {
            guard bytes.count >= offset + 2 else { return nil }
            length = UInt64(bytes[base + offset]) << 8 | UInt64(bytes[base + offset + 1])
            guard length >= 126 else { throw .protocolViolation("non-minimal length encoding") }
            offset += 2
        } else if length == 127 {
            guard bytes.count >= offset + 8 else { return nil }
            length = 0
            for index in 0..<8 { length = length << 8 | UInt64(bytes[base + offset + index]) }
            guard length >> 63 == 0 else { throw .protocolViolation("length high bit set") }
            guard length > 0xFFFF else { throw .protocolViolation("non-minimal length encoding") }
            offset += 8
        }

        if opcode.isControl {
            guard fin else { throw .protocolViolation("fragmented control frame") }
            guard length <= 125 else { throw .protocolViolation("control frame too long") }
        }
        guard length <= UInt64(maxPayloadBytes) else { throw .tooBig("frame exceeds \(maxPayloadBytes) bytes") }

        let payloadLength = Int(length)
        guard bytes.count >= offset + 4 + payloadLength else { return nil }
        let mask = (0..<4).map { bytes[base + offset + $0] }
        offset += 4
        var payload = Data(count: payloadLength)
        payload.withUnsafeMutableBytes { out in
            bytes.withUnsafeBytes { source in
                for index in 0..<payloadLength {
                    out[index] = source[offset + index] ^ mask[index & 3]
                }
            }
        }
        buffer = Data(bytes.dropFirst(offset + payloadLength))
        return WebSocketFrame(fin: fin, opcode: opcode, payload: payload)
    }
}

// MARK: - Messages

enum WebSocketMessage: Equatable {
    case text(String)
    case binary(Data)
    case ping(Data)
    case pong(Data)
    /// `code` is nil for an empty close payload.
    case close(code: UInt16?, reason: String)
}

/// Joins fragmented data frames and validates control and close payloads.
struct WebSocketMessageAssembler {
    let maxMessageBytes: Int
    private var fragmentOpcode: WebSocketOpcode?
    private var fragments = Data()

    init(maxMessageBytes: Int) {
        self.maxMessageBytes = maxMessageBytes
    }

    mutating func ingest(_ frame: WebSocketFrame) throws(WebSocketProtocolError) -> WebSocketMessage? {
        switch frame.opcode {
        case .ping:
            return .ping(frame.payload)
        case .pong:
            return .pong(frame.payload)
        case .close:
            return try Self.closeMessage(frame.payload)
        case .continuation:
            guard let opcode = fragmentOpcode else {
                throw .protocolViolation("continuation without a started message")
            }
            return try accumulate(frame, opcode: opcode)
        case .text, .binary:
            guard fragmentOpcode == nil else {
                throw .protocolViolation("new data frame while a fragmented message is open")
            }
            fragmentOpcode = frame.opcode
            return try accumulate(frame, opcode: frame.opcode)
        }
    }

    private mutating func accumulate(
        _ frame: WebSocketFrame,
        opcode: WebSocketOpcode
    ) throws(WebSocketProtocolError) -> WebSocketMessage? {
        guard fragments.count + frame.payload.count <= maxMessageBytes else {
            throw .tooBig("message exceeds \(maxMessageBytes) bytes")
        }
        fragments.append(frame.payload)
        guard frame.fin else { return nil }

        let payload = fragments
        fragments = Data()
        fragmentOpcode = nil
        if opcode == .binary { return .binary(payload) }
        guard let text = String(data: payload, encoding: .utf8) else {
            throw .invalidPayload("text message is not valid UTF-8")
        }
        return .text(text)
    }

    private static func closeMessage(_ payload: Data) throws(WebSocketProtocolError) -> WebSocketMessage {
        guard !payload.isEmpty else { return .close(code: nil, reason: "") }
        guard payload.count >= 2 else { throw .protocolViolation("close payload of one byte") }
        let code = UInt16(payload[payload.startIndex]) << 8 | UInt16(payload[payload.startIndex + 1])
        switch code {
        case 1000...1003, 1007...1014, 3000...4999: break
        default: throw .protocolViolation("invalid close code \(code)")
        }
        guard let reason = String(data: payload.dropFirst(2), encoding: .utf8) else {
            throw .invalidPayload("close reason is not valid UTF-8")
        }
        return .close(code: code, reason: reason)
    }
}
