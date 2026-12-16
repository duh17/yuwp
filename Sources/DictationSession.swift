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
    let textInjector: any TextInjecting
    private let audioCapture: any AudioCapturing
    private let sttSession: any SttSession
    private let typewriter = TypewriterAnimator()
    private var take = DictationTake()
    private var typewriterDriveTask: Task<Void, Never>?
    private var finalTimeoutTask: Task<Void, Never>?
    private var maxDurationTask: Task<Void, Never>?
    private var didStart = false
    private var didFinalize = false
    private let languageHint: String?
    private static let maxDurationSeconds: UInt64 = 5 * 60 // 5 minutes

    /// Callback for events — set by AppDelegate to update UI.
    var onEvent: ((DictationEvent) -> Void)?

    /// Called with the resolved final transcript before target commit/finalization.
    var onFinalTranscript: ((String) -> Void)?

    /// Called when session needs external stop (e.g., max duration).
    /// Set by AppDelegate to trigger stopDictation().
    var onRequestStop: (() -> Void)?

    private(set) var isActive = false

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
        guard !didStart, !didFinalize else { return }
        didStart = true
        isActive = true

        textInjector.captureTarget()

        take.reset()

        // Wire STT callbacks
        sttSession.onUpdate = { [weak self] update in
            Task { @MainActor in self?.handleUpdate(update) }
        }
        sttSession.onError = { [weak self] msg in
            Task { @MainActor in await self?.handleFailure(msg) }
        }
        sttSession.begin(language: languageHint)

        audioCapture.onAudioLevel = { [weak self] level in
            Task { @MainActor in
                self?.onEvent?(.audioLevel(level))
            }
        }

        audioCapture.onWarning = { [weak self] warning in
            Task { @MainActor in
                guard let self else { return }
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

        let started = await audioCapture.start { [weak self] buffer in
            self?.sttSession.feedAudio(buffer)
        }

        // Stop or cancel may have run while capture was starting.
        guard !didFinalize, isActive else { return }

        if !started {
            yuwpLog("Audio capture failed to start — aborting session")
            isActive = false
            sttSession.end()
            finalize()
            return
        }

        emitPresentation(displayText: "", committedText: "", activeText: "")
        yuwpLog("Listening...")

        // Safety net: auto-stop after max duration
        maxDurationTask = Task { @MainActor [weak self] in
            try? await Task.sleep(nanoseconds: Self.maxDurationSeconds * 1_000_000_000)
            guard let self, self.isActive else { return }
            yuwpLog("Max session duration (\(Self.maxDurationSeconds)s) reached — auto-stopping")
            self.onRequestStop?()
        }
    }

    /// Stop recording and wait for the final transcription.
    /// Returns the captured PCM data for archival (WAV saving).
    @discardableResult
    func stop() async -> Data? {
        guard isActive else {
            if !didStart {
                yuwpLog("Stop before start — finishing without capture")
                finalize()
            }
            return nil
        }
        isActive = false

        maxDurationTask?.cancel()
        maxDurationTask = nil
        let pcmData = await audioCapture.stop()
        sttSession.end()
        typewriterDriveTask?.cancel()
        typewriterDriveTask = nil

        yuwpLog("Waiting for final result...")

        // Timeout: if STT doesn't send final within 10s, clean up
        finalTimeoutTask = Task { @MainActor [weak self] in
            try? await Task.sleep(nanoseconds: 10_000_000_000)
            guard !Task.isCancelled else { return }
            self?.finalResultTimedOut()
        }

        return pcmData
    }

    /// Abandon the dictation: no final pass, no commit, no transcript; live-typed text is removed.
    /// Also finishes a session whose start is still pending.
    func cancel() async {
        guard !didFinalize else { return }
        if isActive {
            isActive = false
            _ = await audioCapture.stop()
            sttSession.discard()
            textInjector.discard()
        }
        yuwpLog("Dictation cancelled")
        finalize()
    }

    /// Handle a missing final result after stop; separate from the timer for deterministic testing.
    func finalResultTimedOut() {
        guard !isActive, !didFinalize else { return }
        yuwpLog("Final result timeout — committing last live text before release")
        commitLastLiveText()
        finalize()
    }

    // MARK: - STT Callbacks

    private func handleUpdate(_ update: TranscriptUpdate) {
        guard !didFinalize else { return }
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
        guard !didFinalize else { return }

        yuwpLog("STT error: \(message) — stopping session")
        if isActive {
            isActive = false
            maxDurationTask?.cancel()
            maxDurationTask = nil
            finalTimeoutTask?.cancel()
            finalTimeoutTask = nil
            typewriterDriveTask?.cancel()
            typewriterDriveTask = nil
            _ = await audioCapture.stop()
            sttSession.end()
        }

        commitLastLiveText()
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
        guard !didFinalize else { return }
        didFinalize = true
        maxDurationTask?.cancel()
        maxDurationTask = nil
        finalTimeoutTask?.cancel()
        finalTimeoutTask = nil
        typewriterDriveTask?.cancel()
        typewriterDriveTask = nil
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
        guard typewriter.isAnimating else { return }
        typewriterDriveTask?.cancel()
        typewriterDriveTask = Task { @MainActor in
            while typewriter.isAnimating {
                try? await Task.sleep(nanoseconds: 16_000_000)
                guard !Task.isCancelled else { break }
                emitPresentation(
                    displayText: typewriter.displayText,
                    committedText: self.take.committed,
                    activeText: self.take.active
                )
            }

            guard !Task.isCancelled else { return }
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
