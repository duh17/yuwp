import Testing
@testable import ASRServerSupport
import NativeASR

@Suite("Speech endpoint tracker")
struct SpeechEndpointTrackerTests {
    /// 36 ms Silero frames needed to cover `ms` of audio.
    private func frames(_ probability: Float?, ms: Int) -> [Float?] {
        let frameMs = Double(SileroVAD.chunkSize) * 1_000 / Double(SileroVAD.sampleRate)
        return Array(repeating: probability, count: Int((Double(ms) / frameMs).rounded(.up)))
    }

    @Test func silenceBeforeAnySpeechNeverEndsAnUtterance() {
        var tracker = SpeechEndpointTracker(endpointingMs: 0)
        let ended = tracker.ingest(frames(0.1, ms: 3_000))
        #expect(!ended)
        #expect(!tracker.speechActive)
        #expect(tracker.trailingSilenceMs == nil)
    }

    @Test func speechFinalFiresOnceWhenTrailingSilenceReachesEndpointing() {
        var tracker = SpeechEndpointTracker(endpointingMs: 700)
        let duringSpeech = tracker.ingest(frames(0.9, ms: 1_000))
        #expect(!duringSpeech)
        #expect(tracker.speechActive)
        #expect(tracker.trailingSilenceMs == 0)

        let shortPause = tracker.ingest(frames(0.05, ms: 600))
        #expect(!shortPause)
        #expect(!tracker.speechActive)
        #expect((600 ..< 700).contains(tracker.trailingSilenceMs ?? -1))

        let reached = tracker.ingest(frames(0.05, ms: 160))
        #expect(reached)
        #expect((tracker.trailingSilenceMs ?? 0) >= 700)
        // The same pause must not end the utterance again.
        let samePause = tracker.ingest(frames(0.05, ms: 2_000))
        #expect(!samePause)
    }

    @Test func hysteresisKeepsSpeechActiveBetweenEndAndStartThresholds() {
        var tracker = SpeechEndpointTracker(endpointingMs: 0)
        _ = tracker.ingest(frames(0.9, ms: 200))
        // Below the start threshold but above the end threshold: still speaking.
        let wobble = tracker.ingest(frames(0.4, ms: 1_000))
        #expect(!wobble)
        #expect(tracker.speechActive)
        #expect(tracker.trailingSilenceMs == 0)
        let drop = tracker.ingest(frames(0.3, ms: 36))
        #expect(drop)
        #expect(!tracker.speechActive)
        // Not enough to restart speech after it ended.
        _ = tracker.ingest(frames(0.45, ms: 500))
        #expect(!tracker.speechActive)
    }

    @Test func resumedSpeechCancelsPendingEndAndOpensNextUtterance() {
        var tracker = SpeechEndpointTracker(endpointingMs: 700)
        _ = tracker.ingest(frames(0.9, ms: 500))
        let firstPause = tracker.ingest(frames(0.05, ms: 500))
        #expect(!firstPause)
        // Speaker continues mid-pause: no end yet, silence resets.
        let resumed = tracker.ingest(frames(0.9, ms: 300))
        #expect(!resumed)
        #expect(tracker.trailingSilenceMs == 0)
        let secondPause = tracker.ingest(frames(0.05, ms: 500))
        #expect(!secondPause)
        let firstEnd = tracker.ingest(frames(0.05, ms: 300))
        #expect(firstEnd)

        _ = tracker.ingest(frames(0.9, ms: 300))
        let nextEnd = tracker.ingest(frames(0.05, ms: 800))
        #expect(nextEnd)
    }

    @Test func failedFramesAreNotCountedAsSilenceWhileSpeaking() {
        var tracker = SpeechEndpointTracker(endpointingMs: 300)
        _ = tracker.ingest(frames(0.9, ms: 200))
        let failed = tracker.ingest(frames(nil, ms: 1_000))
        #expect(!failed)
        #expect(tracker.speechActive)
        #expect(tracker.trailingSilenceMs == 0)
    }
}
