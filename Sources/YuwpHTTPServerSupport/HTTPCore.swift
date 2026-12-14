import Foundation

public enum HTTPServerLimits {
    public static let defaultMaxBodySize = 100 * 1024 * 1024
}

public struct HTTPRequest: Sendable {
    public let method: String
    public let path: String
    public let headers: [String: String]
    public let body: Data

    public init(method: String, path: String, headers: [String: String], body: Data) {
        self.method = method
        self.path = path
        self.headers = headers
        self.body = body
    }
}

/// Writes a chunked response body. A failed send or a client that has hung up marks the writer
/// closed; generation loops poll `isClosed` so an abandoned request stops instead of holding
/// the GPU for nobody.
public final class HTTPStreamWriter: @unchecked Sendable {
    private let writeChunk: @Sendable (Data) -> Bool
    private let writeFinalChunk: @Sendable () -> Void
    private let peerClosed: @Sendable () -> Bool
    private let lock = NSLock()
    private var finished = false
    private var failed: Bool

    /// - Parameters:
    ///   - writeChunk: sends one chunk; returns false when the send failed.
    ///   - writeFinalChunk: sends the terminating zero-length chunk.
    ///   - peerClosed: true once the client has hung up, even before a send notices.
    ///   - closed: the writer starts closed (the response head could not be sent).
    public init(
        writeChunk: @escaping @Sendable (Data) -> Bool,
        writeFinalChunk: @escaping @Sendable () -> Void,
        peerClosed: @escaping @Sendable () -> Bool = { false },
        closed: Bool = false
    ) {
        self.writeChunk = writeChunk
        self.writeFinalChunk = writeFinalChunk
        self.peerClosed = peerClosed
        self.failed = closed
    }

    /// True after a failed send, `finish()` or `abort()`, or once the client has hung up.
    public var isClosed: Bool {
        lock.lock()
        defer { lock.unlock() }
        if failed || finished { return true }
        if peerClosed() { failed = true }
        return failed
    }

    /// Sends one chunk. Returns false when the stream is closed or the send failed.
    @discardableResult
    public func write(_ data: Data) -> Bool {
        guard !data.isEmpty else { return !isClosed }
        lock.lock()
        defer { lock.unlock() }
        guard !finished, !failed else { return false }
        if !writeChunk(data) { failed = true }
        return !failed
    }

    @discardableResult
    public func write(_ string: String) -> Bool {
        write(Data(string.utf8))
    }

    /// Ends the body with the terminating chunk, unless the connection already failed.
    public func finish() {
        lock.lock()
        defer { lock.unlock() }
        guard !finished else { return }
        finished = true
        if !failed { writeFinalChunk() }
    }

    /// Ends the body without the terminating chunk, so a client reading raw audio sees a truncated
    /// response instead of a clean short one. Use when generation fails after the 200 went out.
    public func abort() {
        lock.lock()
        defer { lock.unlock() }
        failed = true
    }
}

public struct HTTPResponse: Sendable {
    public let status: Int
    public let contentType: String
    public let body: Data
    public let stream: (@Sendable (HTTPStreamWriter) -> Void)?
    /// Extra response headers, e.g. `Upgrade` on a 426.
    public let headers: [(name: String, value: String)]

    public init(status: Int, contentType: String, body: Data, headers: [(name: String, value: String)] = []) {
        self.status = status
        self.contentType = contentType
        self.body = body
        self.stream = nil
        self.headers = headers
    }

    public init(status: Int, contentType: String, stream: @escaping @Sendable (HTTPStreamWriter) -> Void) {
        self.status = status
        self.contentType = contentType
        self.body = Data()
        self.stream = stream
        self.headers = []
    }
}

public struct MultipartPart: Sendable {
    public let name: String
    public let filename: String?
    public let contentType: String?
    public let body: Data

    public init(name: String, filename: String?, contentType: String?, body: Data) {
        self.name = name
        self.filename = filename
        self.contentType = contentType
        self.body = body
    }

    public var textValue: String? {
        String(data: body, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

public func parseMultipartBody(body: Data, contentTypeHeader: String) -> [MultipartPart]? {
    let boundaryPrefix = "boundary="
    guard let rawBoundary = contentTypeHeader
        .split(separator: ";")
        .map({ $0.trimmingCharacters(in: .whitespaces) })
        .first(where: { $0.hasPrefix(boundaryPrefix) })?
        .dropFirst(boundaryPrefix.count)
    else { return nil }

    let boundary = rawBoundary.trimmingCharacters(in: CharacterSet(charactersIn: "\""))
    let opening = Data("--\(boundary)\r\n".utf8)
    let nextBoundary = Data("\r\n--\(boundary)".utf8)
    let headerSeparator = Data("\r\n\r\n".utf8)
    guard body.starts(with: opening) else { return nil }

    var cursor = opening.endIndex
    var parts: [MultipartPart] = []

    while cursor <= body.endIndex {
        guard let headerRange = body.range(of: headerSeparator, in: cursor..<body.endIndex) else { return nil }
        let headerData = body[cursor..<headerRange.lowerBound]
        guard let headerText = String(data: headerData, encoding: .utf8) else { return nil }
        cursor = headerRange.upperBound

        guard let nextRange = body.range(of: nextBoundary, in: cursor..<body.endIndex) else { return nil }
        let partBody = Data(body[cursor..<nextRange.lowerBound])
        cursor = nextRange.upperBound

        var headers: [String: String] = [:]
        for line in headerText.split(separator: "\r\n", omittingEmptySubsequences: true) {
            guard let colon = line.firstIndex(of: ":") else { continue }
            let key = line[..<colon].trimmingCharacters(in: .whitespaces).lowercased()
            let value = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
            headers[key] = value
        }

        guard let disposition = headers["content-disposition"] else { return nil }
        let dispositionParams = parseHeaderParameters(disposition)
        guard disposition.lowercased().hasPrefix("form-data"), let name = dispositionParams["name"] else { return nil }
        parts.append(MultipartPart(name: name, filename: dispositionParams["filename"], contentType: headers["content-type"], body: partBody))

        if body[cursor...].starts(with: Data("--".utf8)) {
            return parts
        }
        guard body[cursor...].starts(with: Data("\r\n".utf8)) else { return nil }
        cursor += 2
    }

    return nil
}

public func parseHeaderParameters(_ header: String) -> [String: String] {
    var out: [String: String] = [:]
    for segment in header.split(separator: ";").dropFirst() {
        let trimmed = segment.trimmingCharacters(in: .whitespaces)
        guard let eq = trimmed.firstIndex(of: "=") else { continue }
        let key = trimmed[..<eq].lowercased()
        let value = trimmed[trimmed.index(after: eq)...].trimmingCharacters(in: CharacterSet(charactersIn: "\""))
        out[String(key)] = value
    }
    return out
}

public func jsonResponse(status: Int, _ json: [String: Any]) -> HTTPResponse {
    let body = (try? JSONSerialization.data(withJSONObject: json)) ?? Data("{}".utf8)
    return HTTPResponse(status: status, contentType: "application/json", body: body)
}

public func textResponse(status: Int, _ text: String, contentType: String = "text/plain; charset=utf-8") -> HTTPResponse {
    HTTPResponse(status: status, contentType: contentType, body: Data(text.utf8))
}

public func binaryResponse(status: Int, body: Data, contentType: String) -> HTTPResponse {
    HTTPResponse(status: status, contentType: contentType, body: body)
}

public func streamingResponse(
    status: Int = 200,
    contentType: String,
    _ stream: @escaping @Sendable (HTTPStreamWriter) -> Void
) -> HTTPResponse {
    HTTPResponse(status: status, contentType: contentType, stream: stream)
}

public func sanitizeFilename(_ filename: String) -> String {
    let trimmed = filename.trimmingCharacters(in: .whitespacesAndNewlines)
    if trimmed.isEmpty { return "upload.wav" }
    return URL(fileURLWithPath: trimmed).lastPathComponent
}

public func inferredFilename(contentType: String?) -> String {
    switch contentType?.lowercased() {
    case "audio/flac", "application/flac": return "upload.flac"
    case "audio/x-wav", "audio/wav", "audio/wave": return "upload.wav"
    case "audio/mpeg", "audio/mp3": return "upload.mp3"
    case "audio/mp4", "audio/m4a", "video/mp4": return "upload.m4a"
    default: return "upload.wav"
    }
}
