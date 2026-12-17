import DictationCore
import Foundation

// MARK: - STT Provider Protocol

/// Manages the lifecycle of an STT backend (model loading, connections, etc.).
/// One provider lives for the app's lifetime.
///
/// Implementations:
///   - `NativeASRProvider` — local yuwp-asr serve (Qwen3-ASR via MLX)
/// Provider lifecycle and visible state are app-owned, so the API is main-actor isolated.
@MainActor
protocol SttProvider: AnyObject, Sendable {
    var isReady: Bool { get }
    var onReady: (@MainActor @Sendable () -> Void)? { get set }
    var onError: (@MainActor @Sendable (String) -> Void)? { get set }
    func start()
    func shutdown()
}

// MARK: - Text Injection Protocol

/// Text injection abstraction. Real implementation: `TextInjector`.
@MainActor
protocol TextInjecting: AnyObject {
    var surfaceMode: DictationSurfaceMode { get }
    var targetPosition: NSPoint { get }
    func captureTarget()
    func inject(_ text: String)
    func commit(_ text: String)
    /// Removes live-injected preview text from the target without inserting anything.
    func discard()
    func release()
}

// MARK: - Session Events

enum DictationSurfaceMode: Sendable, Equatable {
    case nativeField
    case terminal
    case bubbleClipboard

    var liveInjectsTarget: Bool {
        self != .bubbleClipboard
    }

    func bubbleStyle(hasVisibleText: Bool) -> DictationBubbleStyle {
        switch self {
        case .bubbleClipboard:
            hasVisibleText ? .transcript : .compact
        case .nativeField, .terminal:
            .compact
        }
    }
}

enum DictationBubbleStyle: Sendable, Equatable {
    case compact
    case transcript
}

struct DictationPresentationState: Equatable {
    let surfaceMode: DictationSurfaceMode
    let bubbleStyle: DictationBubbleStyle
    let displayText: String
    /// Stable text already segment-committed by ASR.
    let committedText: String
    /// In-flight tail still subject to ASR correction.
    let activeText: String
    let caretPosition: NSPoint
}

/// Events emitted by DictationSession for UI consumption.
enum DictationEvent: Equatable {
    /// Session-level presentation update for the floating bubble.
    case presentation(DictationPresentationState)
    /// Audio level update for waveform visualization.
    case audioLevel(Float)
    /// Final transcript committed — session is done.
    case finished
}

/// Orchestrates a single dictation session: hotkey toggle → record → transcribe → inject.
///
/// Owns the dictation state machine but not the UI. The take runs on one session of a
/// `DictationEngine` (the app's is `RemoteDictationEngine` on yuwp-asr), which owns capture and
/// the transport. Live snapshots go to the target or the bubble; the text the engine holds when
/// its events end after Stop is the final text. Emits `DictationEvent`s that the caller
/// (AppDelegate) maps to MicPanel and status icon updates.
@MainActor
final class DictationSession {
    private enum Phase {
        case idle
        case active
        /// Stop asked the engine for its final text; updates land in the take silently.
        case stopping
        case failing
        case cancelling
        case finalized
    }

    let textInjector: any TextInjecting
    private let engine: any DictationEngine
    private let request: DictationTakeRequest
    private let capture: YuwpCaptureSignals
    private let clock: any DictationClock
    private var engineSession: (any DictationEngineSession)?
    private let typewriter = TypewriterAnimator()
    private var take = DictationTake()
    private var levelsTask: Task<Void, Never>?
    private var typewriterDriveTask: Task<Void, Never>?
    private var finalTimeoutTask: Task<Void, Never>?
    private var maxDurationTask: Task<Void, Never>?
    private var phase: Phase = .idle
    private var didEmitListening = false
    /// Cancel won: Stop hands back no recording.
    private var discarded = false
    private static let maxDurationSeconds: UInt64 = 5 * 60 // 5 minutes
    /// How long Stop waits for the final text before committing the last live text.
    private static let finalTimeoutNanoseconds: UInt64 = 10_000_000_000

    /// Callback for events — set by AppDelegate to update UI.
    var onEvent: ((DictationEvent) -> Void)?

    /// Called with the resolved final transcript before target commit/finalization.
    var onFinalTranscript: ((String) -> Void)?

    /// Called when session needs external stop (e.g., max duration).
    /// Set by AppDelegate to trigger stopDictation().
    var onRequestStop: (() -> Void)?

    var isActive: Bool {
        phase == .active
    }

    init(
        engine: any DictationEngine,
        request: DictationTakeRequest,
        capture: YuwpCaptureSignals,
        textInjector: any TextInjecting,
        clock: any DictationClock = SystemDictationClock()
    ) {
        self.engine = engine
        self.request = request
        self.capture = capture
        self.textInjector = textInjector
        self.clock = clock
    }

    /// Start a dictation session. Captures the focused element, then starts the engine's take.
    func start() async {
        // A session stopped or cancelled before its delayed start never starts.
        guard phase == .idle else { return }
        phase = .active
        didEmitListening = false

        textInjector.captureTarget()

        take.reset()

        capture.onWarning = { [weak self] warning in
            self?.handleWarning(warning)
        }
        capture.onMicOpened = { [weak self] in
            self?.emitListeningIfNeeded()
        }

        let session: any DictationEngineSession
        do {
            let preparation = try await engine.prepare(request)
            guard phase == .active else { return }
            session = try engine.makeSession(request, preparation: preparation, clock: clock)
        } catch {
            guard phase == .active else { return }
            yuwpLog("Dictation engine unavailable (\(error.localizedDescription)) — aborting session")
            finalize()
            return
        }
        engineSession = session
        Task { [weak self] in
            await self?.consumeEvents(of: session)
        }
        let levels = session.levels
        levelsTask = Task { [weak self] in
            for await frame in levels {
                guard let self, self.phase == .active else { return }
                self.onEvent?(.audioLevel(frame.level))
            }
        }

        do {
            _ = try await session.start()
        } catch {
            // Stop, cancel, or a failure from the event stream may already own the take.
            guard phase == .active else { return }
            yuwpLog("Audio capture failed to start (\(error.localizedDescription)) — aborting session")
            finalize()
            return
        }

        // Stop, cancel, or failure may have run while capture was starting.
        guard phase == .active else { return }

        emitListeningIfNeeded()

        // Safety net: auto-stop after max duration
        maxDurationTask = Task { @MainActor [weak self] in
            try? await Task.sleep(nanoseconds: Self.maxDurationSeconds * 1_000_000_000)
            guard let self, self.phase == .active else { return }
            yuwpLog("Max session duration (\(Self.maxDurationSeconds)s) reached — auto-stopping")
            self.onRequestStop?()
        }
    }

    /// Stop recording and wait for the final transcription.
    /// Returns the take's kept audio for archival (WAV saving) when the request kept it.
    @discardableResult
    func stop() async -> DictationKeptAudio? {
        guard prepareStop() else { return nil }
        return await finishStop()
    }

    /// Synchronously transition out of `.active` (detaching capture signals and cancelling timers)
    /// before launching the async engine stop. Synchronous `@MainActor` callers should use this
    /// instead of wrapping `await stop()` in a `Task` so queued jobs cannot observe `.active`.
    @discardableResult
    func beginStop() -> Task<DictationKeptAudio?, Never>? {
        guard prepareStop() else { return nil }
        return Task { @MainActor in
            await self.finishStop()
        }
    }

    /// Abandon the dictation: no final pass, no commit, no transcript; live-typed text is removed.
    /// Also finishes a session whose start is still pending.
    func cancel() async {
        guard prepareCancel() else { return }
        await finishCancel()
    }

    /// Synchronously transition into `.cancelling` (detaching capture signals and cancelling timers)
    /// before launching the async engine cancel. Synchronous `@MainActor` callers should use this
    /// instead of wrapping `await cancel()` in a `Task` so queued jobs cannot observe `.active`.
    @discardableResult
    func beginCancel() -> Task<Void, Never>? {
        guard prepareCancel() else { return nil }
        return Task { @MainActor in
            await self.finishCancel()
        }
    }

    private func prepareStop() -> Bool {
        switch phase {
        case .idle:
            yuwpLog("Stop before start — finishing without capture")
            detachCapture()
            finalize()
            return false
        case .active:
            phase = .stopping
            detachCapture()
            cancelTimers()
            return true
        case .stopping, .failing, .cancelling, .finalized:
            return false
        }
    }

    private func finishStop() async -> DictationKeptAudio? {
        guard let session = engineSession else {
            // Stopped while the engine was being prepared: nothing was captured.
            commitFinalText()
            return nil
        }

        yuwpLog("Waiting for final result...")
        finalTimeoutTask = Task { @MainActor [weak self] in
            try? await Task.sleep(nanoseconds: Self.finalTimeoutNanoseconds)
            guard !Task.isCancelled else { return }
            self?.finalResultTimedOut()
        }

        await session.stop()
        return discarded ? nil : session.keptAudio
    }

    private func prepareCancel() -> Bool {
        switch phase {
        case .finalized, .cancelling:
            return false
        case .idle:
            phase = .cancelling
            detachCapture()
            yuwpLog("Dictation cancelled")
            finalize()
            return false
        case .active, .stopping, .failing:
            phase = .cancelling
            discarded = true
            detachCapture()
            cancelTimers()
            return true
        }
    }

    private func finishCancel() async {
        await engineSession?.cancel()
        guard phase == .cancelling else { return }
        textInjector.discard()
        yuwpLog("Dictation cancelled")
        finalize()
    }

    /// Handle a missing final result after stop; separate from the timer for deterministic testing.
    func finalResultTimedOut() {
        guard phase == .stopping else { return }
        yuwpLog("Final result timeout — committing last live text before release")
        commitLastLiveText()
        finalize()
    }

    // MARK: - Engine Events

    private func consumeEvents(of session: any DictationEngineSession) async {
        do {
            for try await event in session.events {
                handle(event)
            }
            await eventsEnded(failure: nil)
        } catch {
            await eventsEnded(failure: error)
        }
    }

    private func handle(_ event: DictationCore.DictationEvent) {
        switch event {
        case .replaceFinalTranscript(let text, let snap, let committedText, let activeText):
            handleSnapshot(text, snap: snap, committedText: committedText, activeText: activeText)
        case .partialTranscript(let text):
            handleSnapshot(text, snap: false, committedText: nil, activeText: nil)
        case .engineLost(let error):
            guard phase == .active else { return }
            yuwpLog("ASR connection lost (\(error.localizedDescription)) — stopping session")
            onRequestStop?()
        case .transcriptIncomplete:
            yuwpLog("ASR final text may miss part of the take")
        case .backendResolved, .appendFinalTranscript, .pausePass, .captureLimitReached:
            // Yuwp's transports send full snapshots; the panel shows no pause-pass revisions.
            break
        }
    }

    private func handleSnapshot(_ text: String, snap: Bool, committedText: String?, activeText: String?) {
        if !snap {
            let incoming = text.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !incoming.isEmpty, incoming.lowercased() != "none" else { return }
        }

        switch phase {
        case .active:
            break
        case .stopping:
            // Stop's trailing updates and its final text; the take commits when the events end.
            take.applySnapshot(text, snap: snap, committedText: committedText, activeText: activeText)
            return
        case .idle, .failing, .cancelling, .finalized:
            return
        }

        let hadVisiblePreview = !typewriter.displayText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        take.applySnapshot(text, snap: snap, committedText: committedText, activeText: activeText)
        let text = take.text
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed.lowercased() != "none" else { return }

        if textInjector.surfaceMode.liveInjectsTarget {
            typewriter.commitCurrentAnimation()
            textInjector.inject(text)
            emitPresentation(displayText: "", committedText: "", activeText: "")
            return
        }

        typewriter.update(fullText: text)
        if snap && !hadVisiblePreview {
            typewriter.commitCurrentAnimation()
        }
        emitPresentation(
            displayText: typewriter.displayText,
            committedText: take.committed,
            activeText: take.active
        )

        driveTypewriterDisplay()
    }

    /// The engine's events end once Stop has its final text, or when the take fails.
    private func eventsEnded(failure: Error?) async {
        switch phase {
        case .stopping:
            if let failure {
                yuwpLog("STT error: \(failure.localizedDescription) — committing last live text")
                commitLastLiveText()
                finalize()
            } else {
                commitFinalText()
            }
        case .active:
            phase = .failing
            detachCapture()
            cancelTimers()
            let message = failure?.localizedDescription ?? "ASR stream ended"
            yuwpLog("STT error: \(message) — stopping session")
            await engineSession?.cancel()
            guard phase == .failing else { return }
            commitLastLiveText()
            finalize()
        case .idle, .failing, .cancelling, .finalized:
            return
        }
    }

    // MARK: - Private

    private func handleWarning(_ warning: CaptureWarning) {
        guard phase == .active else { return }
        switch warning {
        case .routeChanged:
            yuwpLog("Audio route changed — stopping session")
        case .silentInput(let seconds):
            yuwpLog("Dead mic detected (\(seconds)s silence) — stopping session")
        case .captureLost(let reason):
            yuwpLog("Audio capture lost (\(reason)) — stopping session")
        }
        onRequestStop?()
    }

    private func detachCapture() {
        capture.onWarning = nil
        capture.onMicOpened = nil
        levelsTask?.cancel()
        levelsTask = nil
    }

    private func cancelTimers() {
        maxDurationTask?.cancel()
        maxDurationTask = nil
        finalTimeoutTask?.cancel()
        finalTimeoutTask = nil
        typewriterDriveTask?.cancel()
        typewriterDriveTask = nil
    }

    private func emitListeningIfNeeded() {
        guard phase == .active, !didEmitListening else { return }
        didEmitListening = true
        emitPresentation(displayText: "", committedText: "", activeText: "")
        yuwpLog("Listening...")
    }

    /// Commits the take as Stop left it, even when empty.
    private func commitFinalText() {
        let text = take.text
        typewriter.commitCurrentAnimation()
        onFinalTranscript?(text)
        textInjector.commit(text)
        finalize()
    }

    private func commitLastLiveText() {
        let text = take.text
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, trimmed.lowercased() != "none" else { return }
        typewriter.commitCurrentAnimation()
        onFinalTranscript?(text)
        textInjector.commit(text)
    }

    private func finalize() {
        guard phase != .finalized else { return }
        phase = .finalized
        detachCapture()
        cancelTimers()
        take.reset()
        typewriter.reset()
        textInjector.release()
        onEvent?(.finished)
    }

    private func emitPresentation(displayText: String, committedText: String, activeText: String) {
        let visibleText = !displayText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        let surfaceMode = textInjector.surfaceMode
        onEvent?(
            .presentation(
                DictationPresentationState(
                    surfaceMode: surfaceMode,
                    bubbleStyle: surfaceMode.bubbleStyle(hasVisibleText: visibleText),
                    displayText: displayText,
                    committedText: committedText,
                    activeText: activeText,
                    caretPosition: textInjector.targetPosition
                )
            )
        )
    }

    private func driveTypewriterDisplay() {
        guard typewriter.isAnimating, phase == .active else { return }
        typewriterDriveTask?.cancel()
        typewriterDriveTask = Task { @MainActor in
            while typewriter.isAnimating {
                try? await Task.sleep(nanoseconds: 16_000_000)
                guard !Task.isCancelled, self.phase == .active else { break }
                emitPresentation(
                    displayText: typewriter.displayText,
                    committedText: self.take.committed,
                    activeText: self.take.active
                )
            }

            guard !Task.isCancelled, self.phase == .active else { return }
            emitPresentation(
                displayText: typewriter.displayText,
                committedText: self.take.committed,
                activeText: self.take.active
            )
        }
    }
}

// MARK: - WAV Writer

enum WAVWriter {
    /// Encode a take's kept mono s16le PCM as a WAV file.
    static func write(_ audio: DictationKeptAudio, to url: URL) throws {
        let sampleRate = UInt32(audio.sampleRate)
        let channels: UInt16 = 1
        let bitsPerSample: UInt16 = 16
        let byteRate = sampleRate * UInt32(channels) * UInt32(bitsPerSample / 8)
        let blockAlign = channels * (bitsPerSample / 8)
        let dataSize = UInt32(audio.pcm16.count)

        var wav = Data()
        wav.append(contentsOf: "RIFF".utf8)
        wav.append(withUnsafeBytes(of: (36 + dataSize).littleEndian) { Data($0) })
        wav.append(contentsOf: "WAVE".utf8)
        wav.append(contentsOf: "fmt ".utf8)
        wav.append(withUnsafeBytes(of: UInt32(16).littleEndian) { Data($0) })
        wav.append(withUnsafeBytes(of: UInt16(1).littleEndian) { Data($0) })
        wav.append(withUnsafeBytes(of: channels.littleEndian) { Data($0) })
        wav.append(withUnsafeBytes(of: sampleRate.littleEndian) { Data($0) })
        wav.append(withUnsafeBytes(of: byteRate.littleEndian) { Data($0) })
        wav.append(withUnsafeBytes(of: blockAlign.littleEndian) { Data($0) })
        wav.append(withUnsafeBytes(of: bitsPerSample.littleEndian) { Data($0) })
        wav.append(contentsOf: "data".utf8)
        wav.append(withUnsafeBytes(of: dataSize.littleEndian) { Data($0) })
        wav.append(audio.pcm16)

        try wav.write(to: url)
    }
}
