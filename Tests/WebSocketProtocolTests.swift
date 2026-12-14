import Foundation
import Testing
@testable import YuwpRealtimeSupport

/// Client-to-server frame as a browser or `ws` client would send it.
func maskedClientFrame(
    opcode: WebSocketOpcode,
    payload: Data,
    fin: Bool = true,
    mask: [UInt8] = [0x37, 0xFA, 0x21, 0x3D],
    forceLengthBytes: Int? = nil
) -> Data {
    var frame = Data([(fin ? 0x80 : 0x00) | opcode.rawValue])
    let count = payload.count
    let lengthBytes = forceLengthBytes ?? (count <= 125 ? 0 : (count <= 0xFFFF ? 2 : 8))
    switch lengthBytes {
    case 0:
        frame.append(0x80 | UInt8(count))
    case 2:
        frame.append(0x80 | 126)
        frame.append(contentsOf: [UInt8(count >> 8), UInt8(count & 0xFF)])
    default:
        frame.append(0x80 | 127)
        for shift in stride(from: 56, through: 0, by: -8) {
            frame.append(UInt8((UInt64(count) >> UInt64(shift)) & 0xFF))
        }
    }
    frame.append(contentsOf: mask)
    for (index, byte) in payload.enumerated() { frame.append(byte ^ mask[index & 3]) }
    return frame
}

@Suite("WebSocket protocol")
struct WebSocketProtocolTests {
    @Test func acceptKeyMatchesRFC6455SampleHandshake() {
        #expect(WebSocketHandshake.acceptKey(for: "dGhlIHNhbXBsZSBub25jZQ==") == "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=")
    }

    @Test func handshakeClassifiesUpgradeAndNonUpgradeRequests() {
        let upgrade: [String: String] = [
            "upgrade": "WebSocket",
            "connection": "keep-alive, Upgrade",
            "sec-websocket-version": "13",
            "sec-websocket-key": "dGhlIHNhbXBsZSBub25jZQ==", // RFC 6455 "the sample nonce" gitleaks:allow
            "sec-websocket-protocol": "foo, realtime",
        ]
        #expect(
            WebSocketHandshake.evaluate(method: "GET", headers: upgrade, supportedSubprotocols: ["realtime"])
                == .upgrade(accept: "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=", subprotocol: "realtime")
        )
        #expect(
            WebSocketHandshake.evaluate(method: "GET", headers: upgrade)
                == .upgrade(accept: "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=", subprotocol: nil)
        )
        #expect(WebSocketHandshake.evaluate(method: "GET", headers: [:]) == .notUpgrade)
        #expect(WebSocketHandshake.evaluate(method: "POST", headers: upgrade) == .notUpgrade)

        var wrongVersion = upgrade
        wrongVersion["sec-websocket-version"] = "8"
        #expect(WebSocketHandshake.evaluate(method: "GET", headers: wrongVersion) == .unsupportedVersion)

        var shortKey = upgrade
        shortKey["sec-websocket-key"] = "c2hvcnQ="
        guard case .badRequest = WebSocketHandshake.evaluate(method: "GET", headers: shortKey) else {
            Issue.record("a key that is not a 16-byte nonce must be a bad request")
            return
        }
    }

    @Test func serverFramesUseMinimalLengthEncodings() {
        func header(_ count: Int) -> [UInt8] {
            Array(WebSocketFrameCodec.encode(opcode: .text, payload: Data(count: count)).prefix(10))
        }
        #expect(header(125).prefix(2) == [0x81, 125])
        #expect(header(126).prefix(4) == [0x81, 126, 0, 126])
        #expect(header(65_535).prefix(4) == [0x81, 126, 0xFF, 0xFF])
        #expect(header(65_536).prefix(10) == [0x81, 127, 0, 0, 0, 0, 0, 1, 0, 0])
        #expect(WebSocketFrameCodec.encode(opcode: .text, payload: Data(count: 65_536)).count == 65_536 + 10)
    }

    @Test(arguments: [0, 1, 125, 126, 65_535, 65_536])
    func decoderUnmasksPayloadsAcrossLengthBoundaries(length: Int) throws {
        let payload = Data((0 ..< length).map { UInt8(truncatingIfNeeded: $0 &* 7 &+ 3) })
        var decoder = WebSocketFrameDecoder(maxPayloadBytes: 1 << 20)
        decoder.append(maskedClientFrame(opcode: .binary, payload: payload))
        let frame = try #require(try decoder.nextFrame())
        #expect(frame == WebSocketFrame(fin: true, opcode: .binary, payload: payload))
        #expect(try decoder.nextFrame() == nil)
    }

    @Test func decoderWaitsForSplitFramesAndYieldsBackToBackFrames() throws {
        let first = maskedClientFrame(opcode: .text, payload: Data("hello".utf8))
        let second = maskedClientFrame(opcode: .ping, payload: Data("p".utf8))
        let wire = first + second
        var decoder = WebSocketFrameDecoder(maxPayloadBytes: 1024)
        var frames: [WebSocketFrame] = []
        for byte in wire {
            decoder.append(Data([byte]))
            while let frame = try decoder.nextFrame() { frames.append(frame) }
        }
        #expect(frames.map(\.opcode) == [.text, .ping])
        #expect(frames.map { String(decoding: $0.payload, as: UTF8.self) } == ["hello", "p"])
    }

    @Test func decoderRejectsProtocolViolations() {
        func firstError(_ wire: Data, max: Int = 1024) -> WebSocketProtocolError? {
            var decoder = WebSocketFrameDecoder(maxPayloadBytes: max)
            decoder.append(wire)
            do { _ = try decoder.nextFrame(); return nil } catch { return error }
        }
        // Unmasked client frame.
        #expect(firstError(Data([0x81, 0x01, 0x41]))?.closeCode == 1002)
        // Reserved bit.
        var reserved = maskedClientFrame(opcode: .text, payload: Data("a".utf8))
        reserved[0] |= 0x40
        #expect(firstError(reserved)?.closeCode == 1002)
        // Unknown opcode.
        var unknown = maskedClientFrame(opcode: .text, payload: Data("a".utf8))
        unknown[0] = 0x83
        #expect(firstError(unknown)?.closeCode == 1002)
        // Fragmented and oversized control frames.
        #expect(firstError(maskedClientFrame(opcode: .ping, payload: Data(), fin: false))?.closeCode == 1002)
        #expect(firstError(maskedClientFrame(opcode: .ping, payload: Data(count: 126)))?.closeCode == 1002)
        // Non-minimal length encodings.
        #expect(
            firstError(maskedClientFrame(opcode: .text, payload: Data(count: 5), forceLengthBytes: 2))?.closeCode == 1002
        )
        #expect(
            firstError(maskedClientFrame(opcode: .text, payload: Data(count: 200), forceLengthBytes: 8))?.closeCode == 1002
        )
        // Over the cap: rejected from the header alone, before the payload arrives.
        let header = Data([0x82, 0x80 | 127, 0, 0, 0, 0, 0, 0x10, 0, 0])
        #expect(firstError(header, max: 1024)?.closeCode == 1009)
    }

    @Test func assemblerJoinsFragmentsAndPassesControlFramesThrough() throws {
        var assembler = WebSocketMessageAssembler(maxMessageBytes: 1024)
        func frame(_ opcode: WebSocketOpcode, _ text: String, fin: Bool = true) -> WebSocketFrame {
            WebSocketFrame(fin: fin, opcode: opcode, payload: Data(text.utf8))
        }
        #expect(try assembler.ingest(frame(.text, "he", fin: false)) == nil)
        #expect(try assembler.ingest(frame(.ping, "x")) == .ping(Data("x".utf8)))
        #expect(try assembler.ingest(frame(.continuation, "l", fin: false)) == nil)
        #expect(try assembler.ingest(frame(.continuation, "lo")) == .text("hello"))
        #expect(try assembler.ingest(frame(.binary, "b")) == .binary(Data("b".utf8)))
    }

    @Test func assemblerRejectsBrokenFragmentation() {
        var assembler = WebSocketMessageAssembler(maxMessageBytes: 8)
        #expect(throws: WebSocketProtocolError.self) {
            try assembler.ingest(WebSocketFrame(fin: true, opcode: .continuation, payload: Data()))
        }
        _ = try? assembler.ingest(WebSocketFrame(fin: false, opcode: .text, payload: Data("ab".utf8)))
        #expect(throws: WebSocketProtocolError.self) {
            try assembler.ingest(WebSocketFrame(fin: true, opcode: .text, payload: Data("c".utf8)))
        }

        var capped = WebSocketMessageAssembler(maxMessageBytes: 8)
        _ = try? capped.ingest(WebSocketFrame(fin: false, opcode: .text, payload: Data(count: 6)))
        do {
            _ = try capped.ingest(WebSocketFrame(fin: true, opcode: .continuation, payload: Data(count: 6)))
            Issue.record("accumulated size over the cap must fail")
        } catch {
            #expect(error.closeCode == 1009)
        }

        var utf8 = WebSocketMessageAssembler(maxMessageBytes: 8)
        do {
            _ = try utf8.ingest(WebSocketFrame(fin: true, opcode: .text, payload: Data([0xFF, 0xFE])))
            Issue.record("invalid UTF-8 text must fail")
        } catch {
            #expect(error.closeCode == 1007)
        }
    }

    @Test func closeFramesCarryCodeAndReasonAndRejectInvalidCodes() throws {
        var assembler = WebSocketMessageAssembler(maxMessageBytes: 1024)
        let payload = WebSocketFrameCodec.closePayload(code: 1001, reason: "going away")
        #expect(
            try assembler.ingest(WebSocketFrame(fin: true, opcode: .close, payload: payload))
                == .close(code: 1001, reason: "going away")
        )
        #expect(
            try assembler.ingest(WebSocketFrame(fin: true, opcode: .close, payload: Data()))
                == .close(code: nil, reason: "")
        )
        for bad in [Data([0x03]), WebSocketFrameCodec.closePayload(code: 1005), WebSocketFrameCodec.closePayload(code: 999)] {
            #expect(throws: WebSocketProtocolError.self) {
                try assembler.ingest(WebSocketFrame(fin: true, opcode: .close, payload: bad))
            }
        }
        // A long reason is truncated to fit the 125-byte control limit without splitting a scalar.
        let long = WebSocketFrameCodec.closePayload(code: 1000, reason: String(repeating: "é", count: 100))
        #expect(long.count <= 125)
        #expect(String(data: long.dropFirst(2), encoding: .utf8) != nil)
    }
}
