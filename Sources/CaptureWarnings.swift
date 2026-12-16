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
    /// Audio input was lost mid-take (ring buffer overflow or chunk allocation failure).
    case captureLost(String)
}

/// Tracks capture warnings from the converted PCM stream and the engine's route changes.
struct CaptureWarningTracker {
    /// RMS below this for a 100ms buffer means functionally silent (codec conflict, dead mic)
    static let deadMicRmsThreshold: Float = 0.0005
    /// Fire warning after this many seconds of dead silence
    static let silenceWarningSeconds: Double = 2.0
    /// Buffers per second at ~100ms tap interval
    static let buffersPerSecond: Int = 10
    /// RMS above this = speech detected
    static let speechDetectRmsThreshold: Float = 0.01
    /// Ignore route changes during the first second — engine startup can trigger spurious notifications.
    static let routeChangeGracePeriod: Double = 1.0

    private(set) var consecutiveSilentBuffers = 0
    private(set) var silenceWarningFired = false
    private(set) var hasDetectedSpeech = false

    mutating func ingest(rms: Float) -> [CaptureWarning] {
        if rms >= Self.speechDetectRmsThreshold {
            hasDetectedSpeech = true
            consecutiveSilentBuffers = 0
            return []
        }

        guard !hasDetectedSpeech else {
            consecutiveSilentBuffers = 0
            return []
        }

        if rms < Self.deadMicRmsThreshold {
            consecutiveSilentBuffers += 1
            let threshold = Self.bufferThreshold(for: Self.silenceWarningSeconds)
            if consecutiveSilentBuffers >= threshold, !silenceWarningFired {
                silenceWarningFired = true
                return [.silentInput(seconds: Self.silenceWarningSeconds)]
            }
        } else {
            consecutiveSilentBuffers = 0
            // Don't reset silenceWarningFired — only warn once per session.
        }
        return []
    }

    static func warningForRouteChange(elapsedSinceStart: Double) -> CaptureWarning? {
        elapsedSinceStart >= routeChangeGracePeriod ? .routeChanged : nil
    }

    static func bufferThreshold(for seconds: Double) -> Int {
        max(1, Int(ceil(seconds * Double(buffersPerSecond))))
    }
}
