@preconcurrency import AVFoundation
import DictationAudio
import DictationCore
import Foundation
import Testing
@testable import Yuwp

@Suite("Dictation capture")
@MainActor
struct DictationCaptureTests {
    /// The engine's own feed: keeps every buffer unless told to drop them.
    private final class EngineFeed: DictationCaptureFeed {
        var keeps = true
        var lost: [String] = []

        func feed(_ buffer: AVAudioPCMBuffer, at _: AVAudioTime?, nativeLevel: Float) -> Float? {
            keeps ? nativeLevel : nil
        }

        func flush() {}

        func captureLost(_ error: Error) {
            lost.append(error.localizedDescription)
        }
    }

    private struct StaticCatalog: AudioInputCatalog {
        let devices: [AudioInputDeviceDescriptor]

        func availableInputDevices() -> [AudioInputDeviceDescriptor] {
            devices
        }

        func resolve(_ selection: AudioInputSelection) -> AudioInputDeviceDescriptor? {
            devices.first
        }
    }

    /// Opens the mic through the hooks and builds one feed, like `DictationMicrophone`.
    private final class HookedSource: DictationAudioSource {
        let levels: AsyncStream<DictationLevelFrame>
        private let hooks: DictationAudioHooks
        var feed: (any DictationCaptureFeed)?
        var stopped = false

        init(hooks: DictationAudioHooks) {
            self.hooks = hooks
            levels = AsyncStream { $0.finish() }
        }

        func start(
            feeding makeFeed: @escaping @MainActor (AVAudioFormat) throws -> any DictationCaptureFeed,
            format _: DictationCaptureFormat
        ) async throws -> DictationStartTimings {
            _ = hooks.onMicOpened?()
            feed = try makeFeed(try DictationMicrophone.speechFormat())
            return DictationStartTimings()
        }

        func rebuild() async throws {}

        func stop(flush _: Bool) async {
            stopped = true
        }
    }

    private static func chunk(amplitude: Float, frames: Int = 1_600) -> AVAudioPCMBuffer {
        FakeAudioSource.speechBuffer(frames: frames, amplitude: amplitude)
    }

    // MARK: - YuwpLevelFeed

    @Test func levelFeedScalesRmsLevelsAndClampsToOne() throws {
        let feed = YuwpLevelFeed(wrapping: EngineFeed(), onWarning: { _ in })

        let silentLevel = try #require(feed.feed(Self.chunk(amplitude: 0), at: nil, nativeLevel: 0.9))
        #expect(silentLevel == 0)

        // Constant amplitude 0.06 -> RMS = 0.06 -> level = 0.06 / 0.12 = 0.5.
        let midLevel = try #require(feed.feed(Self.chunk(amplitude: 0.06), at: nil, nativeLevel: 0))
        #expect(abs(midLevel - 0.5) < 0.01)

        // Loud amplitude 0.5 -> clamped to 1.0.
        let loudLevel = try #require(feed.feed(Self.chunk(amplitude: 0.5), at: nil, nativeLevel: 0))
        #expect(loudLevel == 1.0)
    }

    @Test func levelFeedShowsNoLevelForAudioTheEngineDidNotKeep() async {
        let inner = EngineFeed()
        inner.keeps = false
        var warnings: [CaptureWarning] = []
        let feed = YuwpLevelFeed(wrapping: inner, onWarning: { warnings.append($0) })
        let threshold = CaptureWarningTracker.bufferThreshold(for: CaptureWarningTracker.silenceWarningSeconds)

        for _ in 0..<(threshold + 5) {
            #expect(feed.feed(Self.chunk(amplitude: 0), at: nil, nativeLevel: 0.5) == nil)
        }
        for _ in 0..<5 { await Task.yield() }

        #expect(warnings.isEmpty)
    }

    @Test func levelFeedEmitsSilentInputOnceAfterThreshold() async {
        var warnings: [CaptureWarning] = []
        let feed = YuwpLevelFeed(wrapping: EngineFeed(), onWarning: { warnings.append($0) })
        let silent = Self.chunk(amplitude: 0)
        let threshold = CaptureWarningTracker.bufferThreshold(for: CaptureWarningTracker.silenceWarningSeconds)

        for _ in 0..<(threshold - 1) {
            _ = feed.feed(silent, at: nil, nativeLevel: 0)
        }
        for _ in 0..<5 { await Task.yield() }
        #expect(warnings.isEmpty)

        for _ in 0..<6 {
            _ = feed.feed(silent, at: nil, nativeLevel: 0)
        }
        await waitForCondition { !warnings.isEmpty }
        for _ in 0..<5 { await Task.yield() }
        #expect(warnings == [.silentInput(seconds: CaptureWarningTracker.silenceWarningSeconds)])
    }

    @Test func levelFeedTurnsCaptureLossIntoAWarningInsteadOfFailingTheTake() async {
        let inner = EngineFeed()
        var warnings: [CaptureWarning] = []
        let feed = YuwpLevelFeed(wrapping: inner, onWarning: { warnings.append($0) })

        feed.captureLost(DictationCaptureError.captureBufferOverflow)
        await waitForCondition { !warnings.isEmpty }

        #expect(inner.lost.isEmpty)
        guard case .captureLost(let reason) = warnings.first else {
            Issue.record("Expected .captureLost warning, got \(warnings)")
            return
        }
        #expect(!reason.isEmpty)
    }

    // MARK: - YuwpMicrophone

    @Test func microphoneWrapsTheEnginesFeedAndReportsTheOpenedMic() async throws {
        var source: HookedSource?
        let signals = YuwpCaptureSignals()
        var micOpened = 0
        signals.onMicOpened = { micOpened += 1 }
        var warnings: [CaptureWarning] = []
        signals.onWarning = { warnings.append($0) }
        let microphone = YuwpMicrophone(
            inputCatalog: StaticCatalog(devices: []),
            inputSelection: .systemDefault,
            signals: signals,
            makeSource: { _, hooks in
                let created = HookedSource(hooks: hooks)
                source = created
                return created
            }
        )
        let inner = EngineFeed()

        _ = try await microphone.start(feeding: { _ in inner }, format: DictationCaptureFormat())
        let feed = try #require(source?.feed)
        #expect(micOpened == 1)

        feed.captureLost(DictationCaptureError.captureBufferOverflow)
        await waitForCondition { !warnings.isEmpty }
        #expect(warnings.count == 1)

        await microphone.stop(flush: true)
        #expect(source?.stopped == true)
    }
}
