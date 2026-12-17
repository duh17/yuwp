@preconcurrency import AVFoundation
import Accelerate
import DictationAudio
import DictationCore
import Foundation

/// What a take's microphone reports to its `DictationSession`: capture warnings and the moment the
/// mic opens. The session sets both when it starts and clears them when it leaves `.active`.
@MainActor
final class YuwpCaptureSignals {
    var onWarning: ((CaptureWarning) -> Void)?
    var onMicOpened: (() -> Void)?
}

/// Wraps the engine's capture feed with Yuwp's level scale (RMS / 0.12) and dead-mic warning.
/// Levels and warnings follow the tap's own 100 ms chunks, like the 16 kHz chunks they used to.
final class YuwpLevelFeed: DictationCaptureFeed, @unchecked Sendable {
    private let inner: any DictationCaptureFeed
    private let onWarning: @MainActor @Sendable (CaptureWarning) -> Void
    private var warningTracker = CaptureWarningTracker()

    init(wrapping inner: any DictationCaptureFeed, onWarning: @escaping @MainActor @Sendable (CaptureWarning) -> Void) {
        self.inner = inner
        self.onWarning = onWarning
    }

    func feed(_ buffer: AVAudioPCMBuffer, at time: AVAudioTime?, nativeLevel: Float) -> Float? {
        guard inner.feed(buffer, at: time, nativeLevel: nativeLevel) != nil else { return nil }
        let rms = Self.rms(of: buffer)
        for warning in warningTracker.ingest(rms: rms) {
            Task { @MainActor [onWarning] in onWarning(warning) }
        }
        return min(rms / 0.12, 1.0)
    }

    func flush() {
        inner.flush()
    }

    /// Not passed on: a lost chunk stops the take with a final pass over the audio already sent,
    /// where the engine would fail the take and keep only the live text.
    func captureLost(_ error: Error) {
        let message = error.localizedDescription
        Task { @MainActor [onWarning] in onWarning(.captureLost(message)) }
    }

    /// RMS of the first channel: the one the 16 kHz mono conversion keeps.
    private static func rms(of buffer: AVAudioPCMBuffer) -> Float {
        guard let samples = buffer.floatChannelData?[0], buffer.frameLength > 0 else { return 0 }
        var rms: Float = 0
        vDSP_rmsqv(samples, 1, &rms, vDSP_Length(buffer.frameLength))
        return rms
    }
}

/// One take's microphone: `DictationMicrophone` on `YuwpDictationAudioSession`, with Yuwp's level
/// scale, dead-mic and route warnings, and capture-lost handling kept app-side.
@MainActor
final class YuwpMicrophone: DictationAudioSource {
    typealias SourceFactory = @MainActor (YuwpDictationAudioSession, DictationAudioHooks) -> any DictationAudioSource

    private let session: YuwpDictationAudioSession
    private let source: any DictationAudioSource
    private let onWarning: @MainActor @Sendable (CaptureWarning) -> Void
    private var feedFormat: AVAudioFormat?

    init(
        inputCatalog: any AudioInputCatalog,
        inputSelection: AudioInputSelection,
        signals: YuwpCaptureSignals,
        makeSource: SourceFactory = { session, hooks in
            DictationMicrophone(session: session, hooks: hooks)
        }
    ) {
        let onWarning: @MainActor @Sendable (CaptureWarning) -> Void = { [weak signals] warning in
            Self.log(warning)
            signals?.onWarning?(warning)
        }
        let session = YuwpDictationAudioSession(
            inputCatalog: inputCatalog,
            inputSelection: inputSelection,
            onWarning: onWarning
        )
        let hooks = DictationAudioHooks(
            onMicOpened: { [weak session, weak signals] in
                let notify: @MainActor () -> Void = {
                    session?.markEngineStarted()
                    signals?.onMicOpened?()
                }
                if Thread.isMainThread {
                    MainActor.assumeIsolated(notify)
                } else {
                    Task { @MainActor in notify() }
                }
                return nil
            }
        )
        self.session = session
        self.onWarning = onWarning
        source = makeSource(session, hooks)
    }

    var levels: AsyncStream<DictationLevelFrame> { source.levels }
    var metadata: [String: String] { source.metadata }

    func start(
        feeding makeFeed: @escaping @MainActor (AVAudioFormat) throws -> any DictationCaptureFeed,
        format: DictationCaptureFormat
    ) async throws -> DictationStartTimings {
        let onWarning = onWarning
        let timings = try await source.start(
            feeding: { [weak self] inputFormat in
                self?.feedFormat = inputFormat
                return YuwpLevelFeed(wrapping: try makeFeed(inputFormat), onWarning: onWarning)
            },
            format: format
        )
        let deviceLabel = session.selectedDevice.map { " [\($0.name)]" } ?? ""
        let formatLabel = feedFormat.map {
            " (capture \(Int($0.sampleRate))Hz/\($0.channelCount)ch -> 16kHz mono)"
        } ?? ""
        yuwpLog("Audio capture started\(deviceLabel)\(formatLabel)")
        return timings
    }

    func rebuild() async throws {
        try await source.rebuild()
    }

    func stop(flush: Bool) async {
        await source.stop(flush: flush)
        yuwpLog("Audio capture stopped")
    }

    private static func log(_ warning: CaptureWarning) {
        switch warning {
        case .routeChanged:
            yuwpLog("Audio route changed mid-session")
        case .silentInput(let seconds):
            yuwpLog("Warning: \(seconds)s of dead silence — mic may not be working")
        case .captureLost(let reason):
            yuwpLog("Audio capture lost mid-session: \(reason)")
        }
    }
}
