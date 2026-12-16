import DictationCore
import Foundation

// MARK: - STT Provider Protocols

/// Manages the lifecycle of an STT backend (model loading, connections, etc.).
/// One provider lives for the app's lifetime. Creates sessions for each dictation.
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
    func makeSession() -> any SttSession
}

/// A single dictation recording cycle. Created by `SttProvider.makeSession()`.
///
/// Feeds raw PCM audio and emits partial/final transcripts via callbacks.
/// Each session is used once (begin → feed → end or discard), then dropped.
/// `feedAudio` is not actor-isolated — called from the real-time audio thread.
protocol SttSession: AnyObject, Sendable {
    var onUpdate: ((TranscriptUpdate) -> Void)? { get set }
    var onError: ((String) -> Void)? { get set }
    var debugSessionID: String? { get }
    @MainActor func begin(language: String?)
    func feedAudio(_ pcmData: Data)
    /// Runs the final pass and emits one `.final` update.
    func end()
    /// Drops the server session without a final pass or saved recording; emits nothing.
    func discard()
}

// MARK: - Audio & Text Injection Protocols

/// Audio capture abstraction. Real implementation: `YuwpDictationCapture`, which runs the
/// microphone through YuwpKit's `DictationMicrophone` and `YuwpDictationAudioSession`.
@MainActor
protocol AudioCapturing: AnyObject {
    var onAudioLevel: (@Sendable (Float) -> Void)? { get set }
    var onWarning: (@Sendable (CaptureWarning) -> Void)? { get set }
    /// Fires once the underlying engine has started, before first-audio wait completes.
    var onEngineStarted: (@MainActor () -> Void)? { get set }
    @discardableResult
    func start(onBuffer: @escaping @Sendable (Data) -> Void) async -> Bool
    func stop(flush: Bool) async -> Data?
}

extension AudioCapturing {
    func stop() async -> Data? {
        await stop(flush: true)
    }
}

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
/// Owns the dictation state machine but not the UI. Emits `DictationEvent`s
/// that the caller (AppDelegate) maps to MicPanel and status icon updates.
///
/// Testable: inject mock SttProvider, TextInjector, AudioCapturing.
@MainActor
final class DictationSession {
    private enum Phase {
        case idle
        case active
        case stopping
        case waitingFinal
        case failing
        case cancelling
        case finalized
    }

    let textInjector: any TextInjecting
    private let audioCapture: any AudioCapturing
    private let sttSession: any SttSession
    private let typewriter = TypewriterAnimator()
    private var take = DictationTake()
    private var typewriterDriveTask: Task<Void, Never>?
    private var finalTimeoutTask: Task<Void, Never>?
    private var maxDurationTask: Task<Void, Never>?
    private var phase: Phase = .idle
    private var didEmitListening = false
    private let languageHint: String?
    private static let maxDurationSeconds: UInt64 = 5 * 60 // 5 minutes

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

    var debugSessionID: String? {
        sttSession.debugSessionID
    }

    init(
        sttSession: any SttSession,
        textInjector: any TextInjecting,
        audioCapture: any AudioCapturing,
        languageHint: String? = nil
    ) {
        self.sttSession = sttSession
        self.textInjector = textInjector
        self.audioCapture = audioCapture
        let trimmed = languageHint?.trimmingCharacters(in: .whitespacesAndNewlines)
        self.languageHint = (trimmed?.isEmpty == false) ? trimmed : nil
    }

    /// Start a dictation session. Captures the focused element, begins audio + STT.
    func start() async {
        // A session stopped or cancelled before its delayed start never starts.
        guard phase == .idle else { return }
        phase = .active
        didEmitListening = false

        textInjector.captureTarget()

        take.reset()

        sttSession.onUpdate = { [weak self] update in
            Task { @MainActor in self?.handleUpdate(update) }
        }
        sttSession.onError = { [weak self] msg in
            Task { @MainActor in await self?.handleFailure(msg) }
        }
        sttSession.begin(language: languageHint)

        audioCapture.onAudioLevel = { [weak self] level in
            Task { @MainActor in
                guard let self, self.phase == .active else { return }
                self.onEvent?(.audioLevel(level))
            }
        }

        audioCapture.onWarning = { [weak self] warning in
            Task { @MainActor in
                guard let self, self.phase == .active else { return }
                switch warning {
                case .routeChanged:
                    yuwpLog("Audio route changed — stopping session")
                    self.onRequestStop?()
                case .silentInput(let seconds):
                    yuwpLog("Dead mic detected (\(seconds)s silence) — stopping session")
                    self.onRequestStop?()
                case .captureLost(let reason):
                    yuwpLog("Audio capture lost (\(reason)) — stopping session")
                    self.onRequestStop?()
                }
            }
        }

        audioCapture.onEngineStarted = { [weak self] in
            self?.emitListeningIfNeeded()
        }

        let started = await audioCapture.start { [weak self] buffer in
            self?.sttSession.feedAudio(buffer)
        }

        // Stop, cancel, or failure may have run while capture was starting.
        guard phase == .active else { return }

        if !started {
            yuwpLog("Audio capture failed to start — aborting session")
            detachAudioCallbacks()
            sttSession.end()
            finalize()
            return
        }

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
    /// Returns the captured PCM data for archival (WAV saving).
    @discardableResult
    func stop() async -> Data? {
        guard prepareStop() else { return nil }
        return await finishStop()
    }

    /// Synchronously transition out of `.active` (detaching audio callbacks and cancelling timers)
    /// before launching async capture teardown. Synchronous `@MainActor` callers should use this
    /// instead of wrapping `await stop()` in a `Task` so queued jobs cannot observe `.active`.
    @discardableResult
    func beginStop() -> Task<Data?, Never>? {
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

    /// Synchronously transition into `.cancelling` (detaching audio callbacks and cancelling timers)
    /// before launching async capture teardown. Synchronous `@MainActor` callers should use this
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
            detachAudioCallbacks()
            finalize()
            return false
        case .active:
            phase = .stopping
            detachAudioCallbacks()
            cancelTimers()
            return true
        case .stopping, .waitingFinal, .failing, .cancelling, .finalized:
            return false
        }
    }

    private func finishStop() async -> Data? {
        let pcmData = await audioCapture.stop(flush: true)
        guard phase == .stopping else { return nil }

        phase = .waitingFinal
        sttSession.end()

        yuwpLog("Waiting for final result...")

        if phase == .waitingFinal {
            // Timeout: if STT doesn't send final within 10s, clean up
            finalTimeoutTask = Task { @MainActor [weak self] in
                try? await Task.sleep(nanoseconds: 10_000_000_000)
                guard !Task.isCancelled else { return }
                self?.finalResultTimedOut()
            }
        }

        return pcmData
    }

    private func prepareCancel() -> Bool {
        switch phase {
        case .finalized, .cancelling:
            return false
        case .idle:
            phase = .cancelling
            detachAudioCallbacks()
            yuwpLog("Dictation cancelled")
            finalize()
            return false
        case .active, .stopping, .waitingFinal, .failing:
            phase = .cancelling
            detachAudioCallbacks()
            cancelTimers()
            return true
        }
    }

    private func finishCancel() async {
        _ = await audioCapture.stop(flush: false)
        guard phase == .cancelling else { return }
        sttSession.discard()
        textInjector.discard()
        yuwpLog("Dictation cancelled")
        finalize()
    }

    /// Handle a missing final result after stop; separate from the timer for deterministic testing.
    func finalResultTimedOut() {
        guard phase == .waitingFinal else { return }
        yuwpLog("Final result timeout — committing last live text before release")
        commitLastLiveText()
        finalize()
    }

    // MARK: - STT Callbacks

    private func handleUpdate(_ update: TranscriptUpdate) {
        switch phase {
        case .active:
            guard !update.kind.commitsTargetText else { return }
        case .waitingFinal:
            guard update.kind.commitsTargetText else { return }
        case .idle, .stopping, .failing, .cancelling, .finalized:
            return
        }

        if update.kind == .partial {
            let incoming = update.text.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !incoming.isEmpty, incoming.lowercased() != "none" else { return }
        }
        let hadVisiblePreview = !typewriter.displayText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        let update = Self.preservingLastLiveText(update, lastLiveText: take.text)
        take.apply(update)
        let text = take.text
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)

        if update.kind.commitsTargetText {
            finalTimeoutTask?.cancel()
            finalTimeoutTask = nil

            typewriter.commitCurrentAnimation()
            onFinalTranscript?(text)
            textInjector.commit(text)
            finalize()
            return
        }

        guard !trimmed.isEmpty, trimmed.lowercased() != "none" else { return }

        if textInjector.surfaceMode.liveInjectsTarget {
            typewriter.commitCurrentAnimation()
            textInjector.inject(text)
            emitPresentation(displayText: "", committedText: "", activeText: "")
            return
        }

        typewriter.update(fullText: text)
        if update.kind.settlesPreviewImmediately
            || (update.kind == .segmentCommit && !hadVisiblePreview) {
            typewriter.commitCurrentAnimation()
        }
        emitPresentation(
            displayText: typewriter.displayText,
            committedText: take.committed,
            activeText: take.active
        )

        driveTypewriterDisplay()
    }

    // MARK: - Private

    private func handleFailure(_ message: String) async {
        switch phase {
        case .active:
            phase = .failing
            detachAudioCallbacks()
            cancelTimers()
            yuwpLog("STT error: \(message) — stopping session")
            _ = await audioCapture.stop(flush: false)
            guard phase == .failing else { return }
            sttSession.end()
            commitLastLiveText()
            finalize()
        case .waitingFinal:
            phase = .failing
            detachAudioCallbacks()
            cancelTimers()
            yuwpLog("STT error: \(message) — stopping session")
            commitLastLiveText()
            finalize()
        case .idle, .stopping, .failing, .cancelling, .finalized:
            return
        }
    }

    private func detachAudioCallbacks() {
        audioCapture.onAudioLevel = nil
        audioCapture.onWarning = nil
        audioCapture.onEngineStarted = nil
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
        detachAudioCallbacks()
        cancelTimers()
        take.reset()
        typewriter.reset()
        textInjector.release()
        onEvent?(.finished)
    }

    /// Failed or empty `.final` must not wipe the last live transcript.
    private static func preservingLastLiveText(
        _ update: TranscriptUpdate,
        lastLiveText: String
    ) -> TranscriptUpdate {
        guard update.kind == .final else { return update }
        let incoming = update.text.trimmingCharacters(in: .whitespacesAndNewlines)
        if !incoming.isEmpty { return update }
        let live = lastLiveText.trimmingCharacters(in: .whitespacesAndNewlines)
        if live.isEmpty { return update }
        return TranscriptUpdate(kind: .final, text: lastLiveText)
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
    /// Encode 16kHz mono s16le PCM data as a WAV file.
    static func write(_ pcmData: Data, to url: URL) throws {
        let sampleRate: UInt32 = 16000
        let channels: UInt16 = 1
        let bitsPerSample: UInt16 = 16
        let byteRate = sampleRate * UInt32(channels) * UInt32(bitsPerSample / 8)
        let blockAlign = channels * (bitsPerSample / 8)
        let dataSize = UInt32(pcmData.count)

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
        wav.append(pcmData)

        try wav.write(to: url)
    }
}
