import Darwin
import Foundation

/// An append-only log file that stays bounded. Each line gets a local ISO 8601 timestamp. Once the
/// file reaches `maxBytes` it moves to `<name>.1`, replacing the previous one, and a fresh file
/// starts, so at most about twice `maxBytes` stays on disk.
final class RotatingLogFile: @unchecked Sendable {
    /// The `yuwp-asr serve` child's stderr, beside the TTS LaunchAgent's `~/Library/Logs/yuwp-tts.log`.
    static let asrServer = RotatingLogFile(
        url: FileManager.default.urls(for: .libraryDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("Logs/yuwp-asr.log"),
        maxBytes: 5 * 1024 * 1024
    )

    let url: URL
    let maxBytes: Int

    private let lock = NSLock()
    private var handle: FileHandle?
    private var size = 0
    private var atLineStart = true
    private let timestampStyle = Date.ISO8601FormatStyle(includingFractionalSeconds: true, timeZone: .current)

    init(url: URL, maxBytes: Int) {
        self.url = url
        self.maxBytes = maxBytes
    }

    /// Appends raw output; a line split across calls gets one timestamp.
    func append(_ data: Data) {
        guard !data.isEmpty else { return }
        lock.lock()
        defer { lock.unlock() }
        appendLocked(data)
    }

    /// Writes `message` as a line of its own, ending any partial line first.
    func note(_ message: String) {
        lock.lock()
        defer { lock.unlock() }
        appendLocked(Data(((atLineStart ? "" : "\n") + "--- \(message) ---\n").utf8))
    }

    private func appendLocked(_ data: Data) {
        let newline = UInt8(ascii: "\n")
        let stamp = Data((Date().formatted(timestampStyle) + " ").utf8)
        var stamped = Data(capacity: data.count + stamp.count)
        var start = data.startIndex
        while start < data.endIndex {
            if atLineStart { stamped.append(stamp) }
            let end = data[start...].firstIndex(of: newline).map { $0 + 1 } ?? data.endIndex
            stamped.append(data[start..<end])
            atLineStart = data[end - 1] == newline
            start = end
        }

        guard let handle = openHandle() else { return }
        do {
            try handle.write(contentsOf: stamped)
        } catch {
            closeHandle()
            return
        }
        size += stamped.count
        if size >= maxBytes {
            closeHandle()
            rotateFile()
        }
    }

    private func openHandle() -> FileHandle? {
        if let handle { return handle }
        let fileManager = FileManager.default
        if let existing = (try? fileManager.attributesOfItem(atPath: url.path))?[.size] as? Int,
           existing >= maxBytes {
            rotateFile()
        }
        try? fileManager.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let descriptor = Darwin.open(url.path, O_WRONLY | O_APPEND | O_CREAT | O_CLOEXEC, 0o644)
        guard descriptor >= 0 else { return nil }
        let opened = FileHandle(fileDescriptor: descriptor, closeOnDealloc: true)
        size = Int((try? opened.seekToEnd()) ?? 0)
        handle = opened
        return opened
    }

    private func closeHandle() {
        try? handle?.close()
        handle = nil
    }

    private func rotateFile() {
        let rotated = url.appendingPathExtension("1")
        try? FileManager.default.removeItem(at: rotated)
        try? FileManager.default.moveItem(at: url, to: rotated)
    }
}
