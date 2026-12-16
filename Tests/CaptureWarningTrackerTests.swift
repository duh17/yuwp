import Testing
@testable import Yuwp

@Suite("Capture warning tracker")
struct CaptureWarningTrackerTests {
    private struct ReferenceWarningTracker {
        var consecutiveSilentBuffers = 0
        var silenceWarningFired = false
        var hasDetectedSpeech = false

        mutating func ingest(rms: Float) -> [CaptureWarning] {
            if rms >= CaptureWarningTracker.speechDetectRmsThreshold {
                hasDetectedSpeech = true
                consecutiveSilentBuffers = 0
                return []
            }

            if !hasDetectedSpeech {
                if rms < CaptureWarningTracker.deadMicRmsThreshold {
                    consecutiveSilentBuffers += 1
                    let threshold = CaptureWarningTracker.bufferThreshold(
                        for: CaptureWarningTracker.silenceWarningSeconds
                    )
                    if consecutiveSilentBuffers >= threshold, !silenceWarningFired {
                        silenceWarningFired = true
                        return [.silentInput(seconds: CaptureWarningTracker.silenceWarningSeconds)]
                    }
                } else {
                    consecutiveSilentBuffers = 0
                }
            } else {
                consecutiveSilentBuffers = 0
            }

            return []
        }
    }

    private struct SeededGenerator {
        private var state: UInt64

        init(seed: Int) {
            self.state = UInt64(truncatingIfNeeded: seed) &+ 0x9E3779B97F4A7C15
        }

        mutating func next() -> UInt64 {
            state &+= 0x9E3779B97F4A7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
            z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
            return z ^ (z >> 31)
        }

        mutating func nextInt(upperBound: Int) -> Int {
            Int(next() % UInt64(upperBound))
        }

        mutating func nextFloat(in range: ClosedRange<Float>) -> Float {
            let unit = Float(next() & 0xFFFF) / Float(0xFFFF)
            return range.lowerBound + (range.upperBound - range.lowerBound) * unit
        }
    }

    private var silenceThresholdBuffers: Int {
        CaptureWarningTracker.bufferThreshold(for: CaptureWarningTracker.silenceWarningSeconds)
    }

    private func collectWarnings(
        tracker: inout CaptureWarningTracker,
        rms: Float,
        count: Int
    ) -> [CaptureWarning] {
        var warnings: [CaptureWarning] = []
        for _ in 0..<count {
            warnings.append(contentsOf: tracker.ingest(rms: rms))
        }
        return warnings
    }

    private func nextRms(_ generator: inout SeededGenerator) -> Float {
        switch generator.nextInt(upperBound: 6) {
        case 0:
            return 0
        case 1:
            return CaptureWarningTracker.deadMicRmsThreshold * 0.5
        case 2:
            return CaptureWarningTracker.deadMicRmsThreshold * 1.5
        case 3:
            return CaptureWarningTracker.speechDetectRmsThreshold * 0.5
        case 4:
            return CaptureWarningTracker.speechDetectRmsThreshold
        default:
            return generator.nextFloat(in: 0 ... 0.03)
        }
    }

    @Test func silentInputWarningFiresOnceAfterThreshold() {
        var tracker = CaptureWarningTracker()

        var warnings = collectWarnings(tracker: &tracker, rms: 0, count: silenceThresholdBuffers)
        #expect(warnings == [.silentInput(seconds: CaptureWarningTracker.silenceWarningSeconds)])
        #expect(tracker.silenceWarningFired)

        warnings.append(contentsOf: collectWarnings(tracker: &tracker, rms: 0, count: silenceThresholdBuffers))
        #expect(warnings.count == 1)
    }

    @Test func audibleBufferResetsSilentCounterBeforeWarning() {
        var tracker = CaptureWarningTracker()

        _ = collectWarnings(tracker: &tracker, rms: 0, count: silenceThresholdBuffers - 1)
        #expect(tracker.consecutiveSilentBuffers == silenceThresholdBuffers - 1)
        #expect(!tracker.silenceWarningFired)

        _ = tracker.ingest(rms: CaptureWarningTracker.deadMicRmsThreshold * 4)
        #expect(tracker.consecutiveSilentBuffers == 0)
        #expect(!tracker.silenceWarningFired)

        let warnings = collectWarnings(tracker: &tracker, rms: 0, count: silenceThresholdBuffers)
        #expect(warnings == [.silentInput(seconds: CaptureWarningTracker.silenceWarningSeconds)])
    }

    @Test func deadMicWarningDoesNotFireAfterSpeechWasDetected() {
        var tracker = CaptureWarningTracker()

        _ = tracker.ingest(rms: CaptureWarningTracker.speechDetectRmsThreshold)
        #expect(tracker.hasDetectedSpeech)

        let warnings = collectWarnings(tracker: &tracker, rms: 0, count: silenceThresholdBuffers + 5)
        #expect(warnings.isEmpty)
    }

    @Test func routeChangeGracePeriodSuppressesStartupNoise() {
        #expect(CaptureWarningTracker.warningForRouteChange(elapsedSinceStart: 0.2) == nil)
        #expect(
            CaptureWarningTracker.warningForRouteChange(
                elapsedSinceStart: CaptureWarningTracker.routeChangeGracePeriod
            ) == .routeChanged
        )
        #expect(CaptureWarningTracker.warningForRouteChange(elapsedSinceStart: 3.0) == .routeChanged)
    }

    @Test(arguments: Array(0..<24))
    func warningTrackerFuzzMatchesReferenceModel(seed: Int) {
        var actual = CaptureWarningTracker()
        var expected = ReferenceWarningTracker()
        var generator = SeededGenerator(seed: seed)

        for step in 0..<400 {
            let rms = nextRms(&generator)
            let actualWarnings = actual.ingest(rms: rms)
            let expectedWarnings = expected.ingest(rms: rms)

            #expect(
                actualWarnings == expectedWarnings,
                Comment(rawValue: "seed=\(seed) step=\(step) warnings actual=\(actualWarnings) expected=\(expectedWarnings)")
            )
            #expect(
                actual.consecutiveSilentBuffers == expected.consecutiveSilentBuffers,
                Comment(rawValue: "seed=\(seed) step=\(step) consecutiveSilentBuffers actual=\(actual.consecutiveSilentBuffers) expected=\(expected.consecutiveSilentBuffers)")
            )
            #expect(
                actual.silenceWarningFired == expected.silenceWarningFired,
                Comment(rawValue: "seed=\(seed) step=\(step) silenceWarningFired mismatch")
            )
            #expect(
                actual.hasDetectedSpeech == expected.hasDetectedSpeech,
                Comment(rawValue: "seed=\(seed) step=\(step) hasDetectedSpeech mismatch")
            )
        }
    }

    @Test @MainActor func stopReturnsNilWhenNotRunning() async {
        let capture = YuwpDictationCapture()
        #expect(await capture.stop() == nil)
    }
}
