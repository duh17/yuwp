import Foundation
import NativeASR

// One OpenAI Realtime *transcription* session over an already-upgraded socket.
//
// The socket reader calls `handle(text:)`. Audio is resampled and scored by
// Silero (and, for semantic_vad, Smart Turn) on that thread so speech_started /
// speech_stopped fire as audio arrives, decided on the audio timeline; ASR work for each item runs on a per-session serial queue, one
// `StreamingSessionManager` session per item, so a slow decode never stalls the
// reader and items complete in commit order.

/// The slice of `StreamingSessionManager` a realtime item needs.
struct RealtimeFeedResult {
    /// The item's live text after this feed.
    var text: String
    /// Chunks decoded by this feed; 0 when the audio is still short of a chunk.
    var decodedChunks: Int
}

protocol RealtimeASRServing: AnyObject, Sendable {
    /// `model` is the client's `transcription.model`; an installed Yuwp model id
    /// picks the item's stop-pass model, anything else keeps the configured one.
    func createRealtimeItem(language: String?, systemContext: String?, model: String?) -> String
    func feedRealtimeItem(_ sid: String, pcmData: Data) -> RealtimeFeedResult?
    func stop(_ sid: String) -> [String: Any]?
    @discardableResult func discard(_ sid: String) -> Bool
}

/// Per-connection Silero scoring over whole 36 ms frames, with its own LSTM state.
protocol RealtimeVoiceActivityScoring: AnyObject {
    /// `frames.count` is a multiple of `SileroVAD.chunkSize`; one probability per frame, nil on failure.
    func score(frames: [Float]) -> [Float?]
}

/// End-of-turn scoring for semantic_vad, shared by all sockets.
protocol RealtimeTurnCompletionScoring: AnyObject, Sendable {
    /// P(turn complete) for the turn so far: 16 kHz mono PCM from speech start.
    func completionProbability(_ samples: [Float]) throws -> Float
}

extension SmartTurn: RealtimeTurnCompletionScoring {}

final class SileroRealtimeScorer: RealtimeVoiceActivityScoring {
    private let vad: SileroVAD
    private var state = SileroVAD.StreamState()

    init(vad: SileroVAD) {
        self.vad = vad
    }

    func score(frames: [Float]) -> [Float?] {
        vadLock.lock()
        defer { vadLock.unlock() }
        let (activity, next) = vad.processStream(frames, state: state)
        state = next
        return activity.frameProbabilities
    }
}

/// ASR-side state of one item. Created and mutated on the session's serial queue
/// except `cancelled`.
private final class RealtimeItemJob: @unchecked Sendable {
    let id: String
    let language: String?
    let systemContext: String?
    let model: String?
    var sessionID: String?
    var emitted = ""
    /// The previous decode's partial text, for `RealtimeStableText`.
    var lastPartial = ""
    var sampleCount = 0
    var failed = false
    private let lock = NSLock()
    private var isCancelled = false

    init(id: String, language: String?, systemContext: String?, model: String?) {
        self.model = model
        self.id = id
        self.language = language
        self.systemContext = systemContext
    }

    var cancelled: Bool {
        lock.lock()
        defer { lock.unlock() }
        return isCancelled
    }

    func cancel() {
        lock.lock()
        isCancelled = true
        lock.unlock()
    }
}

final class RealtimeTranscriptionSession: @unchecked Sendable {
    private static let frameSamples = RealtimeTurnDetector.frameSamples
    private static let sampleRate = RealtimeTurnDetector.sampleRate

    private struct OpenItem {
        let job: RealtimeItemJob
        var sampleCount = 0
    }

    /// Audio queued for ASR beyond which the reader stops reading the socket,
    /// so a client sending faster than ASR runs gets TCP backpressure instead
    /// of an unbounded queue.
    static let maxQueuedSamples = 5 * RealtimeTurnDetector.sampleRate

    private let backend: any RealtimeASRServing
    private let send: @Sendable (String) -> Void
    private let sessionID = "sess_" + RealtimeTranscriptionSession.randomID()
    private let queue = DispatchQueue(label: "yuwp.realtime.session")
    private let backlog = NSCondition()
    private var queuedSamples = 0
    private let closedLock = NSLock()
    private var closed = false

    // Reader-side state, guarded by `stateLock`.
    private let stateLock = NSLock()
    private let scorer: (any RealtimeVoiceActivityScoring)?
    private let turnScorer: (any RealtimeTurnCompletionScoring)?
    private var config: RealtimeSessionConfig
    private var resampler = PCMResampler24kTo16k()
    /// Sub-frame remainder awaiting the next append (server VAD only).
    private var pending: [Float] = []
    /// Pre-speech audio kept for `prefix_padding_ms`.
    private var ring: [Float] = []
    private var detector: RealtimeTurnDetector
    /// Semantic VAD: the open turn's audio from speech start (prefix padding
    /// included) through the latest frame, trimmed to the scorer's window.
    private var turnAudio: [Float] = []
    /// Samples (16 kHz) scored so far: the server-VAD timeline.
    private var consumedSamples = 0
    private var openItem: OpenItem?
    private var lastCommittedItemID: String?

    /// `scorer` is nil when no VAD is loaded; the session then defaults to manual commit.
    /// `turnScorer` is nil when Smart Turn is not loaded; semantic_vad is then refused.
    init(
        backend: any RealtimeASRServing,
        scorer: (any RealtimeVoiceActivityScoring)?,
        turnScorer: (any RealtimeTurnCompletionScoring)?,
        send: @escaping @Sendable (String) -> Void
    ) {
        self.backend = backend
        self.scorer = scorer
        self.turnScorer = turnScorer
        self.send = send
        var initial = RealtimeSessionConfig()
        if scorer == nil { initial.turnDetection = nil }
        self.config = initial
        self.detector = Self.makeDetector(initial.turnDetection)
    }

    // MARK: Lifecycle

    func start() {
        stateLock.lock()
        defer { stateLock.unlock() }
        emit("session.created", ["session": config.sessionJSON(id: sessionID)])
    }

    /// Socket gone: stop emitting, drop the open item, and let queued ASR work abandon its sessions.
    func close() {
        closedLock.lock()
        closed = true
        closedLock.unlock()
        stateLock.lock()
        if let item = openItem {
            item.job.cancel()
            queue.async { [backend] in
                if let sid = item.job.sessionID { backend.discard(sid) }
            }
        }
        openItem = nil
        stateLock.unlock()
    }

    /// Blocks until queued ASR work has run. For shutdown and tests.
    func waitUntilIdle() {
        queue.sync {}
    }

    private var isClosed: Bool {
        closedLock.lock()
        defer { closedLock.unlock() }
        return closed
    }

    // MARK: Client events

    func handleBinary() {
        stateLock.lock()
        defer { stateLock.unlock() }
        guard !isClosed else { return }
        emitError(RealtimeEventError(
            "Binary frames are not supported; send JSON text events.", code: "invalid_frame"
        ), clientEventID: nil)
    }

    func handle(text: String) {
        stateLock.lock()
        defer { stateLock.unlock() }
        guard !isClosed else { return }
        guard let data = text.data(using: .utf8),
              let event = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
        else {
            emitError(RealtimeEventError("Event must be a JSON object.", code: "invalid_json"), clientEventID: nil)
            return
        }
        let clientEventID = event["event_id"] as? String
        guard let type = event["type"] as? String else {
            emitError(RealtimeEventError("Event is missing 'type'.", code: "missing_type", param: "type"),
                      clientEventID: clientEventID)
            return
        }
        do {
            switch type {
            case "session.update": try handleSessionUpdate(event)
            case "input_audio_buffer.append": try handleAppend(event)
            case "input_audio_buffer.commit": try handleCommit()
            case "input_audio_buffer.clear": handleClear()
            default:
                throw RealtimeEventError(
                    "Unknown or unsupported event type '\(type)'.", code: "unknown_event", param: "type"
                )
            }
        } catch let error as RealtimeEventError {
            emitError(error, clientEventID: clientEventID)
        } catch {
            emitError(RealtimeEventError("\(error)", code: "internal_error"), clientEventID: clientEventID)
        }
    }

    private func handleSessionUpdate(_ event: [String: Any]) throws {
        let updated: RealtimeSessionConfig
        switch RealtimeSessionConfigParser.applying(
            update: event, to: config,
            vadAvailable: scorer != nil, semanticVADAvailable: scorer != nil && turnScorer != nil
        ) {
        case .success(let next): updated = next
        case .failure(let error): throw error
        }

        let restartsAudio = updated.sampleRate != config.sampleRate || updated.turnDetection != config.turnDetection
        if restartsAudio {
            if openItem != nil {
                throw RealtimeEventError(
                    "Cannot change the audio format or turn_detection while an input audio item is open; "
                        + "commit or clear it first.",
                    code: "session_busy", param: "session.audio.input"
                )
            }
            resampler = PCMResampler24kTo16k()
            pending.removeAll()
            ring.removeAll()
            turnAudio.removeAll()
            detector = Self.makeDetector(updated.turnDetection)
        }
        config = updated
        emit("session.updated", ["session": config.sessionJSON(id: sessionID)])
    }

    private func handleAppend(_ event: [String: Any]) throws {
        guard let encoded = event["audio"] as? String, let data = Data(base64Encoded: encoded) else {
            throw RealtimeEventError("audio must be a base64 string.", code: "invalid_value", param: "audio")
        }
        guard data.count % 2 == 0 else {
            throw RealtimeEventError(
                "audio must be whole PCM16 samples (even byte count).", code: "invalid_value", param: "audio"
            )
        }
        guard !data.isEmpty else { return }

        let wire: [Float] = data.withUnsafeBytes { raw in
            (0 ..< data.count / 2).map { index in
                Float(Int16(littleEndian: raw.loadUnaligned(fromByteOffset: index * 2, as: Int16.self))) / 32768
            }
        }
        let samples = config.sampleRate == 24_000 ? resampler.process(wire) : wire
        guard !samples.isEmpty else { return }

        if let turnDetection = config.turnDetection, let scorer {
            ingestWithVAD(samples, turnDetection: turnDetection, scorer: scorer)
        } else {
            appendToItem(samples)
        }

        backlog.lock()
        while queuedSamples > Self.maxQueuedSamples { backlog.wait() }
        backlog.unlock()
    }

    private func handleCommit() throws {
        // Flush the sub-frame remainder into an open turn so the cut loses no audio.
        if config.turnDetection != nil, openItem != nil, !pending.isEmpty {
            consumedSamples += pending.count
            appendToItem(pending)
            pending.removeAll()
        }
        guard let item = openItem, item.sampleCount >= RealtimeLimits.minCommitSamples16k else {
            throw RealtimeEventError(
                "Error committing input audio buffer: buffer too small. Expected at least 100ms of audio.",
                code: "input_audio_buffer_commit_empty"
            )
        }
        detector.reset()
        ring.removeAll()
        turnAudio.removeAll(keepingCapacity: true)
        commit(item)
    }

    private func handleClear() {
        if let item = openItem {
            item.job.cancel()
            queue.async { [backend] in
                if let sid = item.job.sessionID { backend.discard(sid) }
            }
        }
        openItem = nil
        pending.removeAll()
        ring.removeAll()
        turnAudio.removeAll(keepingCapacity: true)
        detector.reset()
        emit("input_audio_buffer.cleared", [:])
    }

    // MARK: Audio routing

    private static func makeDetector(_ turnDetection: RealtimeSessionConfig.TurnDetection?) -> RealtimeTurnDetector {
        let detection = turnDetection ?? .init()
        switch detection.kind {
        case .serverVAD:
            return RealtimeTurnDetector(threshold: detection.threshold, silenceDurationMs: detection.silenceDurationMs)
        case .semanticVAD(let eagerness):
            return RealtimeTurnDetector(threshold: detection.threshold, semantic: .forEagerness(eagerness))
        }
    }

    /// Keeps the open turn's audio for Smart Turn, which scores only the last
    /// window; trimming at twice the window keeps the shifts rare.
    private func appendTurnAudio(_ frame: ArraySlice<Float>) {
        turnAudio.append(contentsOf: frame)
        if turnAudio.count > 2 * SmartTurn.windowSampleCount {
            turnAudio.removeFirst(turnAudio.count - SmartTurn.windowSampleCount)
        }
    }

    /// Semantic VAD decision point: P(complete) for the open turn, nil on failure.
    private func scoreOpenTurn(silenceSamples: Int) -> Float? {
        guard let turnScorer else { return nil }
        let started = DispatchTime.now().uptimeNanoseconds
        do {
            let probability = try turnScorer.completionProbability(turnAudio)
            if diagnosticLoggingEnabled {
                let elapsedMs = Double(DispatchTime.now().uptimeNanoseconds - started) / 1e6
                log(String(
                    format: "Realtime semantic VAD %@: P(complete)=%.3f after %d ms silence (%.1f ms)",
                    openItem?.job.id ?? "-", probability, silenceSamples * 1_000 / Self.sampleRate, elapsedMs
                ))
            }
            return probability
        } catch {
            log("Realtime semantic VAD \(openItem?.job.id ?? "-"): Smart Turn failed after "
                + "\(silenceSamples * 1_000 / Self.sampleRate) ms silence: \(error)")
            return nil
        }
    }

    private func ingestWithVAD(
        _ samples: [Float],
        turnDetection: RealtimeSessionConfig.TurnDetection,
        scorer: any RealtimeVoiceActivityScoring
    ) {
        pending.append(contentsOf: samples)
        let frameCount = pending.count / Self.frameSamples
        guard frameCount > 0 else { return }
        let scored = Array(pending.prefix(frameCount * Self.frameSamples))
        pending.removeFirst(scored.count)
        let probabilities = scorer.score(frames: scored)
        let prefixSamples = turnDetection.prefixPaddingMs * Self.sampleRate / 1_000
        let tracksTurn = if case .semanticVAD = turnDetection.kind { true } else { false }

        // Audio for the open item accumulates here and is queued once per append.
        var outbound: [Float] = []
        func flushOutbound() {
            guard !outbound.isEmpty else { return }
            appendToItem(outbound)
            outbound.removeAll(keepingCapacity: true)
        }

        for index in 0 ..< frameCount {
            let frame = scored[(index * Self.frameSamples) ..< ((index + 1) * Self.frameSamples)]
            let frameStart = consumedSamples
            consumedSamples += Self.frameSamples
            let probability = index < probabilities.count ? probabilities[index] : nil
            // A decision scores the turn through this frame.
            if tracksTurn, detector.active { appendTurnAudio(frame) }

            switch detector.ingest(
                probability: probability, frameEnd: consumedSamples,
                scoreTurn: { scoreOpenTurn(silenceSamples: $0) }
            ) {
            case .speechStarted:
                let startSample = frameStart - ring.count
                openNewItem()
                emit("input_audio_buffer.speech_started", [
                    "audio_start_ms": startSample * 1_000 / Self.sampleRate,
                    "item_id": openItem?.job.id ?? "",
                ])
                outbound.append(contentsOf: ring)
                outbound.append(contentsOf: frame)
                if tracksTurn {
                    turnAudio.removeAll(keepingCapacity: true)
                    appendTurnAudio(ring[...])
                    appendTurnAudio(frame)
                }
                ring.removeAll()
            case .speechStopped:
                outbound.append(contentsOf: frame)
                flushOutbound()
                turnAudio.removeAll(keepingCapacity: true)
                guard let item = openItem else { break }
                emit("input_audio_buffer.speech_stopped", [
                    "audio_end_ms": consumedSamples * 1_000 / Self.sampleRate,
                    "item_id": item.job.id,
                ])
                commit(item)
            case .turnPending(let completion, let remainingSilence):
                outbound.append(contentsOf: frame)
                guard config.emitsTurnDetectionEvents, let item = openItem else { break }
                emit("input_audio_buffer.turn_pending", [
                    "item_id": item.job.id,
                    "audio_end_ms": consumedSamples * 1_000 / Self.sampleRate,
                    "probability": (Double(completion) * 1_000).rounded() / 1_000,
                    "max_wait_ms": remainingSilence * 1_000 / Self.sampleRate,
                ])
            case .turnResumed:
                outbound.append(contentsOf: frame)
                guard config.emitsTurnDetectionEvents, let item = openItem else { break }
                emit("input_audio_buffer.turn_resumed", [
                    "item_id": item.job.id,
                    "audio_ms": frameStart * 1_000 / Self.sampleRate,
                ])
            case nil:
                if detector.active {
                    outbound.append(contentsOf: frame)
                } else {
                    ring.append(contentsOf: frame)
                    if ring.count > prefixSamples { ring.removeFirst(ring.count - prefixSamples) }
                }
            }
        }
        flushOutbound()
    }

    private func openNewItem() {
        openItem = OpenItem(job: RealtimeItemJob(
            id: "item_" + Self.randomID(),
            language: config.language,
            systemContext: config.prompt,
            model: config.model
        ))
    }

    /// Adds 16 kHz audio to the open item, opening one in manual mode.
    private func appendToItem(_ samples: [Float]) {
        if openItem == nil { openNewItem() }
        guard var item = openItem else { return }
        item.sampleCount += samples.count
        openItem = item
        let job = item.job
        backlog.lock()
        queuedSamples += samples.count
        backlog.unlock()
        queue.async { [self] in
            feedItem(job, samples)
            backlog.lock()
            queuedSamples -= samples.count
            backlog.broadcast()
            backlog.unlock()
        }
    }

    private func commit(_ item: OpenItem) {
        emit("input_audio_buffer.committed", [
            "previous_item_id": lastCommittedItemID.map { $0 as Any } ?? NSNull(),
            "item_id": item.job.id,
        ])
        lastCommittedItemID = item.job.id
        openItem = nil
        let job = item.job
        queue.async { [self] in finishItem(job) }
    }

    // MARK: ASR queue (serial)

    private func feedItem(_ job: RealtimeItemJob, _ samples: [Float]) {
        guard !job.cancelled, !isClosed, !job.failed else {
            abandon(job)
            return
        }
        let sid = job.sessionID ?? backend.createRealtimeItem(
            language: job.language, systemContext: job.systemContext, model: job.model
        )
        job.sessionID = sid
        job.sampleCount += samples.count
        guard let fed = backend.feedRealtimeItem(sid, pcmData: Self.pcm16(samples)) else {
            job.failed = true
            return
        }
        // Clear or close may have landed during the decode.
        guard !job.cancelled, !isClosed else {
            abandon(job)
            return
        }
        // Agreement needs two decodes; a feed short of a chunk repeats the last text.
        guard fed.decodedChunks > 0 else { return }
        let stable = RealtimeStableText.prefix(previous: job.lastPartial, current: fed.text)
        job.lastPartial = fed.text
        emitDelta(job, text: stable)
    }

    private func finishItem(_ job: RealtimeItemJob) {
        guard !isClosed, !job.cancelled else {
            abandon(job)
            return
        }
        guard !job.failed, let sid = job.sessionID, let payload = backend.stop(sid) else {
            if let sid = job.sessionID { backend.discard(sid) }
            emit("conversation.item.input_audio_transcription.failed", [
                "item_id": job.id,
                "content_index": 0,
                "error": [
                    "type": "server_error", "code": "transcription_failed",
                    "message": "The transcription session for this item was lost.",
                ] as [String: Any],
            ])
            return
        }
        let transcript = payload["text"] as? String ?? ""
        emitDelta(job, text: transcript)
        emit("conversation.item.input_audio_transcription.completed", [
            "item_id": job.id,
            "content_index": 0,
            "transcript": transcript,
            "usage": [
                "type": "duration",
                "seconds": Double(job.sampleCount) / Double(Self.sampleRate),
            ] as [String: Any],
        ])
    }

    private func abandon(_ job: RealtimeItemJob) {
        if let sid = job.sessionID {
            backend.discard(sid)
            job.sessionID = nil
        }
        job.failed = true
    }

    /// Append-only: only text that extends what was already sent goes out. Live
    /// text reaches here through `RealtimeStableText`, so it rarely diverges;
    /// `completed` carries the final decode either way.
    private func emitDelta(_ job: RealtimeItemJob, text: String) {
        guard text.utf8.count > job.emitted.utf8.count, text.utf8.starts(with: job.emitted.utf8) else { return }
        let delta = String(decoding: text.utf8.dropFirst(job.emitted.utf8.count), as: UTF8.self)
        job.emitted = text
        emit("conversation.item.input_audio_transcription.delta", [
            "item_id": job.id, "content_index": 0, "delta": delta,
        ])
    }

    private static func pcm16(_ samples: [Float]) -> Data {
        var data = Data(count: samples.count * 2)
        data.withUnsafeMutableBytes { raw in
            for (index, sample) in samples.enumerated() {
                let scaled = (max(-1, min(1, sample)) * 32767).rounded()
                raw.storeBytes(of: Int16(scaled).littleEndian, toByteOffset: index * 2, as: Int16.self)
            }
        }
        return data
    }

    // MARK: Events out

    private func emitError(_ error: RealtimeEventError, clientEventID: String?) {
        var body: [String: Any] = [
            "type": error.type,
            "code": error.code,
            "message": error.message,
            "event_id": clientEventID.map { $0 as Any } ?? NSNull(),
        ]
        body["param"] = error.param.map { $0 as Any } ?? NSNull()
        emit("error", ["error": body])
    }

    private func emit(_ type: String, _ fields: [String: Any]) {
        guard !isClosed else { return }
        var event = fields
        event["type"] = type
        event["event_id"] = "event_" + Self.randomID()
        guard let data = try? JSONSerialization.data(withJSONObject: event, options: [.withoutEscapingSlashes]),
              let text = String(data: data, encoding: .utf8)
        else { return }
        send(text)
    }

    private static func randomID() -> String {
        String(UUID().uuidString.replacingOccurrences(of: "-", with: "").lowercased().prefix(24))
    }
}

/// The part of a streaming partial that is safe to send as an append-only delta.
///
/// Live text revises its tail: R2T2 releases the newest word early and can rewrite
/// it ("life" → "live"), a pause can add a sentence period that the next word
/// removes, and a short start can come out in the wrong script before the model
/// settles. Deltas cannot be retracted, so only text that two consecutive decodes
/// agree on, cut where a word ends and more text follows, goes out: the last word
/// of the current partial is always held back.
enum RealtimeStableText {
    static func prefix(previous: String, current: String) -> String {
        let previous = Array(previous)
        let current = Array(current)
        var end = 0
        while end < previous.count, end < current.count, previous[end] == current[end] { end += 1 }
        while end > 0, !endsWord(current, at: end) { end -= 1 }
        return String(current[..<end])
    }

    /// Whether `text[..<index]` ends a word that more text follows.
    private static func endsWord(_ text: [Character], at index: Int) -> Bool {
        guard index < text.count else { return false }
        if text[index].isWhitespace { return true }
        // Chinese and Japanese are written without spaces: each character stands alone.
        return isUnspacedScript(text[index - 1]) && isUnspacedScript(text[index])
    }

    private static func isUnspacedScript(_ character: Character) -> Bool {
        guard let scalar = character.unicodeScalars.first?.value else { return false }
        switch scalar {
        case 0x3000 ... 0x30FF, // CJK punctuation, Hiragana, Katakana
             0x3400 ... 0x4DBF, 0x4E00 ... 0x9FFF, 0xF900 ... 0xFAFF, // CJK ideographs
             0xFF00 ... 0xFFEF, // fullwidth forms
             0x20000 ... 0x2FA1F:
            return true
        default:
            return false
        }
    }
}
