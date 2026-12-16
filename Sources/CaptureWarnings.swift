import Foundation

/// Warnings emitted by microphone capture for the session to handle.
/// Yuwp keeps these because DictationAudio's capture source reports levels and audio but no
/// route-change or dead-mic warnings.
enum CaptureWarning: Sendable, Equatable {
    /// Audio hardware route changed (mic plugged/unplugged).
    /// The engine may still work, or it may need a restart.
    case routeChanged
    /// Consecutive silent buffers detected — mic may be dead.
    /// Fires once after `seconds` of silence, not repeatedly.
    case silentInput(seconds: Double)
    /// Speech was detected, then silence for `seconds`. Used for auto-stop mode.
    case speechPause(seconds: Double)
}

/// Tracks capture warnings from the converted PCM stream and the engine's route changes.
struct CaptureWarningTracker {
    /// RMS below this for a 100ms buffer means functionally silent (codec conflict, dead mic)
    static let deadMicRmsThreshold: Float = 0.0005
    /// Fire warning after this many seconds of dead silence
    static let silenceWarningSeconds: Double = 2.0
    /// Buffers per second at ~100ms tap interval
    static let buffersPerSecond: Int = 10
    /// RMS below this after speech = "user stopped talking"
    static let speechPauseRmsThreshold: Float = 0.005
    /// RMS above this = speech detected
    static let speechDetectRmsThreshold: Float = 0.01
    /// Ignore route changes during the first second — engine startup can trigger spurious notifications.
    static let routeChangeGracePeriod: Double = 1.0

    var speechPauseTimeout: Double?

    private(set) var consecutiveSilentBuffers = 0
    private(set) var silenceWarningFired = false
    private(set) var hasDetectedSpeech = false
    private(set) var consecutivePauseBuffers = 0
    private(set) var speechPauseFired = false

    mutating func reset() {
        consecutiveSilentBuffers = 0
        silenceWarningFired = false
        hasDetectedSpeech = false
        consecutivePauseBuffers = 0
        speechPauseFired = false
    }

    mutating func ingest(rms: Float) -> [CaptureWarning] {
        var warnings: [CaptureWarning] = []
        if let warning = trackSilence(rms: rms) {
            warnings.append(warning)
        }
        if let warning = trackSpeechPause(rms: rms) {
            warnings.append(warning)
        }
        return warnings
    }

    static func warningForRouteChange(elapsedSinceStart: Double) -> CaptureWarning? {
        elapsedSinceStart >= routeChangeGracePeriod ? .routeChanged : nil
    }

    static func bufferThreshold(for seconds: Double) -> Int {
        max(1, Int(ceil(seconds * Double(buffersPerSecond))))
    }

    private mutating func trackSilence(rms: Float) -> CaptureWarning? {
        guard !hasDetectedSpeech else {
            consecutiveSilentBuffers = 0
            return nil
        }

        if rms < Self.deadMicRmsThreshold {
            consecutiveSilentBuffers += 1
            let threshold = Self.bufferThreshold(for: Self.silenceWarningSeconds)
            if consecutiveSilentBuffers >= threshold, !silenceWarningFired {
                silenceWarningFired = true
                return .silentInput(seconds: Self.silenceWarningSeconds)
            }
        } else {
            consecutiveSilentBuffers = 0
            // Don't reset silenceWarningFired — only warn once per session.
        }
        return nil
    }

    private mutating func trackSpeechPause(rms: Float) -> CaptureWarning? {
        if rms >= Self.speechDetectRmsThreshold {
            hasDetectedSpeech = true
            consecutiveSilentBuffers = 0
            consecutivePauseBuffers = 0
            return nil
        }

        guard let timeout = speechPauseTimeout, !speechPauseFired, hasDetectedSpeech else { return nil }

        guard rms < Self.speechPauseRmsThreshold else {
            consecutivePauseBuffers = 0
            return nil
        }

        consecutivePauseBuffers += 1
        let threshold = Self.bufferThreshold(for: timeout)
        if consecutivePauseBuffers >= threshold {
            speechPauseFired = true
            return .speechPause(seconds: timeout)
        }

        return nil
    }
}
