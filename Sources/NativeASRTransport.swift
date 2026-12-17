import ASRIPC
import DictationCore
import Foundation

/// `yuwp-asr`'s framed stdio IPC as a `DictationTransport`: Yuwp's default transport.
///
/// The bridge blocks on each request, so every call runs in order on one serial queue, off the
/// caller's thread. A feed the server rejects is logged and the next chunk goes on; a broken pipe
/// or timeout closes the bridge and throws, which ends the take's stream.
final class NativeASRStdioTransport: DictationTransport, @unchecked Sendable {
    private enum Phase {
        case idle
        case starting
        case active(sessionID: String)
        case stopping
        case stopped
        case cancelled
    }

    let updates: AsyncStream<DictationCore.DictationEvent>

    private let continuation: AsyncStream<DictationCore.DictationEvent>.Continuation
    private let bridge: NativeASRStdioBridge
    private let queue = DispatchQueue(label: "yuwp.asr-stdio-transport", qos: .userInitiated)
    private let lock = NSLock()
    private var phase = Phase.idle
    private var createdSessionID: String?
    /// The take's timed words, appended from each feed response; touched only on `queue`.
    private var words: [DictationWord] = []

    init(bridge: NativeASRStdioBridge) {
        self.bridge = bridge
        (updates, continuation) = AsyncStream.makeStream(of: DictationCore.DictationEvent.self)
    }

    /// The server's id for this take, once created; kept after stop for logs and recordings.
    var serverSessionID: String? {
        lock.withLock { createdSessionID }
    }

    func start(vocabulary: [String], language: String?) async throws -> DictationEngineInfo? {
        try lock.withLock {
            guard case .idle = phase else { throw NativeASRStdioBridge.Failure.closed }
            phase = .starting
        }
        let trimmed = language?.trimmingCharacters(in: .whitespacesAndNewlines)
        let language = (trimmed?.isEmpty == false) ? trimmed : nil
        do {
            try await onQueue { [self] in
                let response = try bridge.send(
                    .create,
                    language: language,
                    contextualStrings: vocabulary,
                    timeout: 10
                )
                guard let sessionID = response.sessionID else {
                    throw NativeASRStdioBridge.Failure.invalidResponse("create returned no session_id")
                }
                let cancelled = lock.withLock { () -> Bool in
                    if case .cancelled = phase { return true }
                    phase = .active(sessionID: sessionID)
                    createdSessionID = sessionID
                    return false
                }
                if cancelled {
                    _ = try? bridge.send(.discard, sessionID: sessionID, timeout: 10)
                    throw CancellationError()
                }
            }
        } catch {
            lock.withLock {
                if case .starting = phase { phase = .stopped }
            }
            continuation.finish()
            throw error
        }
        return nil
    }

    func sendAudio(_ pcm16: Data) async throws {
        guard !pcm16.isEmpty else { return }
        try await onQueue { [self] in
            guard let sessionID = activeSessionID() else { throw NativeASRStdioBridge.Failure.closed }
            let response: ASRIPCResponse
            do {
                response = try bridge.send(.feed, sessionID: sessionID, binary: pcm16, timeout: 30)
            } catch NativeASRStdioBridge.Failure.server {
                return
            }
            if let delta = response.words {
                words.append(contentsOf: delta.map { DictationWord(word: $0.word, start: $0.start, end: $0.end) })
            }
            guard let text = response.text, !text.isEmpty, activeSessionID() == sessionID else { return }
            continuation.yield(.replaceFinalTranscript(
                text,
                snap: Self.isSnap(updateKind: response.updateKind),
                committedText: response.committedText,
                activeText: response.activeText
            ))
        }
    }

    func stop() async throws -> DictationTransportFinal {
        defer { continuation.finish() }
        let sessionID = try lock.withLock { () throws -> String in
            guard case .active(let sessionID) = phase else { throw NativeASRStdioBridge.Failure.closed }
            phase = .stopping
            return sessionID
        }
        return try await onQueue { [self] in
            defer {
                lock.withLock {
                    if case .stopping = phase { phase = .stopped }
                }
            }
            let response = try bridge.send(.stop, sessionID: sessionID, timeout: 30)
            return DictationTransportFinal(
                text: response.text ?? "",
                committedText: response.committedText,
                activeText: response.activeText,
                words: words.isEmpty ? nil : words,
                batchModel: response.batchModel
            )
        }
    }

    /// Drops the server session without a final pass. Captures `self` strongly: the take releases
    /// its transport right after cancelling, and the server must still hear the discard.
    func cancel() {
        let discardID = lock.withLock { () -> String? in
            switch phase {
            case .idle, .starting:
                phase = .cancelled
                return nil
            case .active(let sessionID):
                phase = .cancelled
                return sessionID
            case .stopping, .stopped, .cancelled:
                return nil
            }
        }
        continuation.finish()
        guard let discardID else { return }
        queue.async { [self] in
            _ = try? bridge.send(.discard, sessionID: discardID, timeout: 10)
        }
    }

    private func activeSessionID() -> String? {
        lock.withLock {
            guard case .active(let sessionID) = phase else { return nil }
            return sessionID
        }
    }

    /// Segment commits (and a `final` kind) settle the preview; unknown kinds read as partials.
    private static func isSnap(updateKind: String?) -> Bool {
        updateKind == "segment_commit" || updateKind == "final"
    }

    private func onQueue<T: Sendable>(_ work: @escaping @Sendable () throws -> T) async throws -> T {
        try await withCheckedThrowingContinuation { continuation in
            queue.async {
                continuation.resume(with: Result { try work() })
            }
        }
    }
}

/// A take's transport with Yuwp's language hint pinned.
///
/// Yuwp's hint is a model language name ("Chinese") that `yuwp-asr` hands to the model verbatim.
/// `RemoteDictationEngine` derives an ISO code from the take's locale instead ("zh"), so each
/// take's transport sends the app's own string, or none in mixed mode.
final class LanguagePinnedTransport: DictationTransport {
    private let base: any DictationTransport
    private let language: String?

    init(base: any DictationTransport, language: String?) {
        self.base = base
        self.language = language
    }

    var updates: AsyncStream<DictationCore.DictationEvent> { base.updates }

    func start(vocabulary: [String], language _: String?) async throws -> DictationEngineInfo? {
        try await base.start(vocabulary: vocabulary, language: language)
    }

    func sendAudio(_ pcm16: Data) async throws {
        try await base.sendAudio(pcm16)
    }

    func stop() async throws -> DictationTransportFinal {
        try await base.stop()
    }

    func cancel() {
        base.cancel()
    }
}
