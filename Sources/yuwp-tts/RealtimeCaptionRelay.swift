import Foundation
import YuwpRealtimeSupport

// Live captions for a speech-to-speech socket. The user's turn audio, the same 16 kHz the Thinker
// hears, goes to the dictation server's transcription socket (yuwp-asr `/v1/realtime`) with manual
// commits at this session's own turn boundaries. Its items run live on the dictation server's
// already-loaded Cohere Transcribe 2 (`yuwp_live`), in English and Chinese; a server that cannot
// do that turns captions off. Its transcripts come back as
// `conversation.item.input_audio_transcription.updated` / `.completed` on this session's items.
// Captions are display only: they never reach the Thinker, and a missing or failed dictation
// server only turns them off.

/// Where a session's turn audio goes for captions. Called in turn order.
protocol RealtimeCaptioning: AnyObject, Sendable {
    func beginTurn(itemID: String)
    /// 16 kHz mono audio of the open turn.
    func append(_ samples: [Float])
    func endTurn()
    func close()
}

/// A client socket to the transcription server.
protocol CaptionTransport: AnyObject, Sendable {
    func send(_ text: String)
    func close()
}

/// The `ws://127.0.0.1:7936/v1/realtime?intent=transcription` default, or `--captions-endpoint`.
/// nil for an endpoint off this Mac: audio never leaves it.
func realtimeCaptionsEndpoint(_ raw: String?) -> URL? {
    let text = raw ?? "ws://127.0.0.1:7936/v1/realtime?intent=transcription"
    guard let url = URL(string: text), url.scheme == "ws",
          RealtimeVoiceServer.isLoopbackOrigin(text)
    else { return nil }
    return url
}

final class RealtimeCaptionRelay: RealtimeCaptioning, @unchecked Sendable {
    /// The transcription socket refuses a commit with less audio: such a turn is cleared instead.
    static let minCommitSamples = 1_600

    private let emit: @Sendable (String, [String: Any]) -> Void
    private let log: @Sendable (String) -> Void
    private let lock = NSLock()
    private var transport: (any CaptionTransport)?
    private var failed = false
    /// The transcription server applied this relay's session.update.
    private var configured = false
    private var turnOpen = false
    private var turnSamples = 0
    /// This session's items in commit order whose transcription item has not shown up yet.
    private var unmatched: [String] = []
    /// Transcription item → this session's item.
    private var items: [String: String] = [:]
    private var transcripts: [String: String] = [:]

    /// `connect` opens the transport; it reports each server event to `onText` and a lost or
    /// refused connection to `onFailure`. `emit` sends a caption event on the session's socket.
    init(
        connect: (_ onText: @escaping @Sendable (String) -> Void, _ onFailure: @escaping @Sendable (String) -> Void) -> any CaptionTransport,
        emit: @escaping @Sendable (String, [String: Any]) -> Void,
        log: @escaping @Sendable (String) -> Void
    ) {
        self.emit = emit
        self.log = log
        let transport = connect({ [weak self] in self?.receive($0) }, { [weak self] in self?.fail($0) })
        lock.lock()
        self.transport = transport
        lock.unlock()
        // Manual commits: this session decides the turns. Audio arrives at 16 kHz.
        send("session.update", ["session": [
            "type": "transcription",
            "audio": ["input": [
                "format": ["type": "audio/pcm", "rate": 16_000] as [String: Any],
                "transcription": Self.transcription,
                "turn_detection": NSNull(),
            ] as [String: Any]],
        ] as [String: Any]])
    }

    /// Cohere Transcribe 2, live, for English and Chinese: kana and Hangul stay out.
    static var transcription: [String: Any] {
        ["model": "cohere-transcribe-2", "yuwp_live": true, "yuwp_languages": ["en", "zh"]]
    }

    private func noteConfigured() {
        lock.lock()
        configured = true
        lock.unlock()
    }

    convenience init(
        endpoint: URL,
        emit: @escaping @Sendable (String, [String: Any]) -> Void,
        log: @escaping @Sendable (String) -> Void
    ) {
        self.init(
            connect: { WebSocketCaptionTransport(url: endpoint, onText: $0, onFailure: $1) },
            emit: emit, log: log
        )
    }

    func beginTurn(itemID: String) {
        lock.lock()
        defer { lock.unlock() }
        guard !failed else { return }
        turnOpen = true
        turnSamples = 0
        unmatched.append(itemID)
    }

    func append(_ samples: [Float]) {
        lock.lock()
        guard !failed, turnOpen, !samples.isEmpty else {
            lock.unlock()
            return
        }
        turnSamples += samples.count
        lock.unlock()
        send("input_audio_buffer.append", ["audio": pcm16LittleEndian(samples).base64EncodedString()])
    }

    func endTurn() {
        lock.lock()
        guard !failed, turnOpen else {
            lock.unlock()
            return
        }
        turnOpen = false
        let commits = turnSamples >= Self.minCommitSamples
        // A cleared turn's audio produces no transcription item.
        if !commits { unmatched.removeLast() }
        lock.unlock()
        send(commits ? "input_audio_buffer.commit" : "input_audio_buffer.clear", [:])
    }

    func close() {
        lock.lock()
        failed = true
        let transport = transport
        self.transport = nil
        lock.unlock()
        transport?.close()
    }

    private func send(_ type: String, _ fields: [String: Any]) {
        lock.lock()
        let transport = failed ? nil : transport
        lock.unlock()
        guard let transport, let text = RealtimeWire.encode(type, fields) else { return }
        transport.send(text)
    }

    /// The first failure turns captions off for this session, logged once.
    private func fail(_ reason: String) {
        lock.lock()
        let first = !failed
        failed = true
        let transport = transport
        self.transport = nil
        lock.unlock()
        transport?.close()
        if first { log("Live captions off for this call: \(reason)") }
    }

    private func receive(_ text: String) {
        guard let event = (try? JSONSerialization.jsonObject(with: Data(text.utf8))) as? [String: Any],
              let type = event["type"] as? String
        else { return }
        if type == "session.updated" { noteConfigured() }
        if type == "error" {
            let error = event["error"] as? [String: Any]
            let message = "transcription server error \(error?["code"] as? String ?? "-"): \(error?["message"] as? String ?? "")"
            lock.lock()
            let refused = !configured
            lock.unlock()
            // A refused session.update (Cohere not loaded there) would leave its own turn
            // detection on: no captions rather than captions out of step.
            if refused { fail(message) } else { log("Live captions: \(message)") }
            return
        }
        guard let output = caption(type: type, event: event) else { return }
        emit(output.type, output.fields)
    }

    /// A transcription event as this session's caption event, keeping the mapping.
    private func caption(type: String, event: [String: Any]) -> (type: String, fields: [String: Any])? {
        let prefix = "conversation.item.input_audio_transcription."
        guard type.hasPrefix(prefix), let source = event["item_id"] as? String else { return nil }
        lock.lock()
        defer { lock.unlock() }
        guard !failed else { return nil }
        // Transcription events for one item all come before the next item's, in commit order.
        if items[source] == nil {
            guard !unmatched.isEmpty else { return nil }
            items[source] = unmatched.removeFirst()
        }
        guard let itemID = items[source] else { return nil }
        switch type.dropFirst(prefix.count) {
        case "delta":
            guard let delta = event["delta"] as? String, !delta.isEmpty else { return nil }
            let transcript = (transcripts[itemID] ?? "") + delta
            transcripts[itemID] = transcript
            return ("conversation.item.input_audio_transcription.updated", [
                "item_id": itemID, "content_index": 0, "transcript": transcript,
            ])
        case "completed":
            items[source] = nil
            transcripts[itemID] = nil
            return ("conversation.item.input_audio_transcription.completed", [
                "item_id": itemID, "content_index": 0, "transcript": event["transcript"] as? String ?? "",
            ])
        case "failed":
            items[source] = nil
            transcripts[itemID] = nil
            return nil
        default:
            return nil
        }
    }
}

/// `URLSessionWebSocketTask` to the transcription server.
final class WebSocketCaptionTransport: CaptionTransport, @unchecked Sendable {
    private static let session = URLSession(configuration: .ephemeral)
    private let task: URLSessionWebSocketTask
    private let onText: @Sendable (String) -> Void
    private let onFailure: @Sendable (String) -> Void

    init(url: URL, onText: @escaping @Sendable (String) -> Void, onFailure: @escaping @Sendable (String) -> Void) {
        task = Self.session.webSocketTask(with: url)
        self.onText = onText
        self.onFailure = onFailure
        task.resume()
        receiveNext()
    }

    private func receiveNext() {
        task.receive { [self] result in
            switch result {
            case .success(.string(let text)):
                onText(text)
                receiveNext()
            case .success:
                receiveNext()
            case .failure(let error):
                onFailure("\(task.originalRequest?.url?.absoluteString ?? "transcription server") unreachable: \(error.localizedDescription)")
            }
        }
    }

    func send(_ text: String) {
        task.send(.string(text)) { [onFailure] error in
            if let error { onFailure("sending audio failed: \(error.localizedDescription)") }
        }
    }

    func close() {
        task.cancel(with: .normalClosure, reason: nil)
    }
}
