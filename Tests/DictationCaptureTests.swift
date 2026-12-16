@preconcurrency import AVFoundation
import CoreAudio
import DictationAudio
import DictationCore
import Foundation
import Testing
@testable import Yuwp

@Suite("Dictation capture")
struct DictationCaptureTests {
    private final class LockedCollector<T: Sendable>: @unchecked Sendable {
        private let lock = NSLock()
        private var items: [T] = []

        func append(_ item: T) {
            lock.lock()
            items.append(item)
            lock.unlock()
        }

        func snapshot() -> [T] {
            lock.lock()
            defer { lock.unlock() }
            return items
        }
    }

    private struct StaticCatalog: AudioInputCatalog {
        let devices: [AudioInputDeviceDescriptor]

        func availableInputDevices() -> [AudioInputDeviceDescriptor] {
            devices
        }

        func resolve(_ selection: AudioInputSelection) -> AudioInputDeviceDescriptor? {
            switch selection {
            case .systemDefault:
                devices.first(where: \.isDefault) ?? devices.first
            case .device(let uid):
                devices.first(where: { $0.uid == uid })
            }
        }
    }

    @MainActor
    private final class AsyncGate {
        private var isOpen = false
        private var waiters: [CheckedContinuation<Void, Never>] = []

        func wait() async {
            guard !isOpen else { return }
            await withCheckedContinuation { continuation in
                waiters.append(continuation)
            }
        }

        func open() {
            guard !isOpen else { return }
            isOpen = true
            let pending = waiters
            waiters.removeAll()
            for waiter in pending {
                waiter.resume()
            }
        }
    }

    @MainActor
    private final class FakeAudioSource: DictationAudioSource {
        let levels: AsyncStream<DictationLevelFrame>
        private let levelContinuation: AsyncStream<DictationLevelFrame>.Continuation
        private let session: YuwpDictationAudioSession
        private let hooks: DictationAudioHooks

        var startCallCount = 0
        var stopCallCount = 0
        var lastStopFlush: Bool?
        var feed: (any DictationCaptureFeed)?

        var startGate: AsyncGate?
        var stopGate: AsyncGate?
        var onStartEntered: (@MainActor () -> Void)?
        var onStopEntered: (@MainActor (Bool) -> Void)?
        var openMicOnStartCount = 1
        var feedBuffersOnStart: [AVAudioPCMBuffer] = []
        var feedBuffersOnFlush: [AVAudioPCMBuffer] = []
        var format: AVAudioFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: 16_000,
            channels: 1,
            interleaved: false
        )!

        init(session: YuwpDictationAudioSession, hooks: DictationAudioHooks) {
            self.session = session
            self.hooks = hooks
            (levels, levelContinuation) = AsyncStream.makeStream(of: DictationLevelFrame.self)
        }

        func start(
            feeding makeFeed: @escaping @MainActor (AVAudioFormat) throws -> any DictationCaptureFeed,
            format _: DictationCaptureFormat
        ) async throws -> DictationStartTimings {
            startCallCount += 1
            let createdFeed = try makeFeed(format)
            feed = createdFeed
            for _ in 0..<openMicOnStartCount {
                _ = hooks.onMicOpened?()
            }
            for buffer in feedBuffersOnStart {
                _ = createdFeed.feed(buffer, at: nil, nativeLevel: 0)
            }
            onStartEntered?()
            if let startGate {
                await withTaskCancellationHandler {
                    await startGate.wait()
                } onCancel: {
                    Task { @MainActor in startGate.open() }
                }
                try Task.checkCancellation()
            }
            return DictationStartTimings()
        }

        func rebuild() async throws {}

        func stop(flush: Bool) async {
            stopCallCount += 1
            lastStopFlush = flush
            onStopEntered?(flush)
            if let stopGate {
                await stopGate.wait()
            }
            if flush, let feed {
                for buffer in feedBuffersOnFlush {
                    _ = feed.feed(buffer, at: nil, nativeLevel: 0)
                }
                feed.flush()
            }
            session.captureEnded()
            levelContinuation.finish()
        }
    }

    private static let sampleDevice = AudioInputDeviceDescriptor(
        audioObjectID: 1,
        uid: "test-mic",
        name: "Test Mic",
        transport: .builtIn,
        isDefault: true
    )

    private static func makeFloatBuffer(
        sampleRate: Double,
        channels: AVAudioChannelCount,
        frames: Int,
        fill: (Int, Int) -> Float
    ) -> AVAudioPCMBuffer {
        let format = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: sampleRate,
            channels: channels,
            interleaved: false
        )!
        let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(frames))!
        buffer.frameLength = AVAudioFrameCount(frames)
        let channelData = buffer.floatChannelData!
        for ch in 0..<Int(channels) {
            for frame in 0..<frames {
                channelData[ch][frame] = fill(ch, frame)
            }
        }
        return buffer
    }

    private static func int16Samples(from data: Data) -> [Int16] {
        data.withUnsafeBytes { raw in
            let bound = raw.bindMemory(to: Int16.self)
            return Array(bound)
        }
    }

    // MARK: - YuwpCaptureFeed

    @Test func captureFeedConverts48kHzStereoTo16kHzMonoInt16AndDrainsFlushTail() throws {
        let inputFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: 48_000,
            channels: 2,
            interleaved: false
        )!
        let recording = CaptureRecordingBuffer()
        let pcmChunks = LockedCollector<Data>()
        let feed = try YuwpCaptureFeed(
            inputFormat: inputFormat,
            recording: recording,
            onPCM: { pcmChunks.append($0) },
            onWarning: { _ in }
        )

        // Feed 3 x 100ms chunks (300ms at 48kHz = 14,400 frames -> ~4,800 frames at 16kHz).
        let framesPerChunk = 4_800
        for chunkIndex in 0..<3 {
            let offset = chunkIndex * framesPerChunk
            let buffer = Self.makeFloatBuffer(sampleRate: 48_000, channels: 2, frames: framesPerChunk) { _, frame in
                let t = Double(offset + frame) / 48_000.0
                return Float(sin(2.0 * .pi * 440.0 * t)) * 0.25
            }
            let level = feed.feed(buffer, at: nil, nativeLevel: 0)
            #expect(level != nil)
        }

        let chunksBeforeFlush = pcmChunks.snapshot()
        let bytesBeforeFlush = chunksBeforeFlush.reduce(0) { $0 + $1.count }

        feed.flush()

        let chunksAfterFlush = pcmChunks.snapshot()
        let totalStreamed = chunksAfterFlush.reduce(Data()) { $0 + $1 }
        let recorded = recording.take()

        // Recording buffer matches the exact concatenated streamed PCM in order, and take() clears it.
        #expect(recorded == totalStreamed)
        #expect(recording.take().isEmpty)

        // Flush drains any converter filter tail (total bytes >= pre-flush, and 48->16kHz yields ~4800 samples).
        #expect(totalStreamed.count >= bytesBeforeFlush)
        let samples = Self.int16Samples(from: recorded)
        #expect(samples.count >= 4_700 && samples.count <= 4_900)
        // Verify non-silent converted Int16 waveform.
        let peak = samples.map { abs(Int($0)) }.max() ?? 0
        #expect(peak > 4_000)
    }

    @Test func captureFeedPreservesBufferOrderAndCompleteness() throws {
        let inputFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: 16_000,
            channels: 1,
            interleaved: false
        )!
        let recording = CaptureRecordingBuffer()
        let pcmChunks = LockedCollector<Data>()
        let feed = try YuwpCaptureFeed(
            inputFormat: inputFormat,
            recording: recording,
            onPCM: { pcmChunks.append($0) },
            onWarning: { _ in }
        )

        let amplitudes: [Float] = [0.1, 0.2, 0.3, 0.4]
        for amp in amplitudes {
            let buffer = Self.makeFloatBuffer(sampleRate: 16_000, channels: 1, frames: 160) { _, _ in amp }
            _ = feed.feed(buffer, at: nil, nativeLevel: 0)
        }
        feed.flush()

        let chunks = pcmChunks.snapshot()
        #expect(chunks.count == amplitudes.count)
        let recorded = recording.take()
        #expect(recorded == chunks.reduce(Data()) { $0 + $1 })

        let samples = Self.int16Samples(from: recorded)
        #expect(samples.count == amplitudes.count * 160)
        for (index, amp) in amplitudes.enumerated() {
            let expected = Int16((amp * 32768.0).rounded())
            let sample = samples[index * 160 + 80]
            #expect(abs(Int(sample) - Int(expected)) <= 2)
        }
    }

    @Test func captureFeedScalesRmsLevelsAndClampsToOne() throws {
        let inputFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: 16_000,
            channels: 1,
            interleaved: false
        )!
        let feed = try YuwpCaptureFeed(
            inputFormat: inputFormat,
            recording: CaptureRecordingBuffer(),
            onPCM: { _ in },
            onWarning: { _ in }
        )

        let silent = Self.makeFloatBuffer(sampleRate: 16_000, channels: 1, frames: 1600) { _, _ in 0 }
        let silentLevel = try #require(feed.feed(silent, at: nil, nativeLevel: 0.9))
        #expect(silentLevel == 0)

        // Constant amplitude 0.06 -> RMS = 0.06 -> level = 0.06 / 0.12 = 0.5.
        let mid = Self.makeFloatBuffer(sampleRate: 16_000, channels: 1, frames: 1600) { _, _ in 0.06 }
        let midLevel = try #require(feed.feed(mid, at: nil, nativeLevel: 0))
        #expect(abs(midLevel - 0.5) < 0.01)

        // Loud amplitude 0.5 -> clamped to 1.0.
        let loud = Self.makeFloatBuffer(sampleRate: 16_000, channels: 1, frames: 1600) { _, _ in 0.5 }
        let loudLevel = try #require(feed.feed(loud, at: nil, nativeLevel: 0))
        #expect(loudLevel == 1.0)
    }

    @Test @MainActor func captureFeedEmitsSilentInputOnceAfterThreshold() async throws {
        let inputFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: 16_000,
            channels: 1,
            interleaved: false
        )!
        var warnings: [CaptureWarning] = []
        let feed = try YuwpCaptureFeed(
            inputFormat: inputFormat,
            recording: CaptureRecordingBuffer(),
            onPCM: { _ in },
            onWarning: { warnings.append($0) }
        )

        let silentChunk = Self.makeFloatBuffer(sampleRate: 16_000, channels: 1, frames: 1600) { _, _ in 0 }
        let threshold = CaptureWarningTracker.bufferThreshold(for: CaptureWarningTracker.silenceWarningSeconds)

        for _ in 0..<(threshold - 1) {
            _ = feed.feed(silentChunk, at: nil, nativeLevel: 0)
        }
        await Task.yield()
        #expect(warnings.isEmpty)

        // Threshold chunk triggers .silentInput once.
        _ = feed.feed(silentChunk, at: nil, nativeLevel: 0)
        for _ in 0..<5 {
            _ = feed.feed(silentChunk, at: nil, nativeLevel: 0)
        }
        await Task.yield()
        #expect(warnings == [.silentInput(seconds: CaptureWarningTracker.silenceWarningSeconds)])
    }

    @Test @MainActor func captureFeedSurfacesCaptureLostThroughOnWarning() async throws {
        let inputFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: 16_000,
            channels: 1,
            interleaved: false
        )!
        var warnings: [CaptureWarning] = []
        let feed = try YuwpCaptureFeed(
            inputFormat: inputFormat,
            recording: CaptureRecordingBuffer(),
            onPCM: { _ in },
            onWarning: { warnings.append($0) }
        )

        feed.captureLost(DictationCaptureError.captureBufferOverflow)
        await Task.yield()

        #expect(warnings.count == 1)
        if case .captureLost(let reason) = warnings.first {
            #expect(!reason.isEmpty)
        } else {
            Issue.record("Expected .captureLost warning, got \(warnings)")
        }
    }

    // MARK: - YuwpDictationCapture lifecycle & races

    @Test @MainActor func overlappingStartWaitsForPriorStopAndIsolatesRecordingBuffers() async throws {
        let stop1Entered = AsyncGate()
        let stop1Release = AsyncGate()
        var createdSources: [FakeAudioSource] = []

        let take1Initial = Self.makeFloatBuffer(sampleRate: 16_000, channels: 1, frames: 160) { _, _ in 0.1 }
        let take1Tail = Self.makeFloatBuffer(sampleRate: 16_000, channels: 1, frames: 160) { _, _ in 0.2 }
        let take2Initial = Self.makeFloatBuffer(sampleRate: 16_000, channels: 1, frames: 160) { _, _ in 0.5 }

        let capture = YuwpDictationCapture(
            inputCatalog: StaticCatalog(devices: [Self.sampleDevice]),
            makeSource: { session, hooks in
                let source = FakeAudioSource(session: session, hooks: hooks)
                if createdSources.isEmpty {
                    source.feedBuffersOnStart = [take1Initial]
                    source.feedBuffersOnFlush = [take1Tail]
                    source.stopGate = stop1Release
                    source.onStopEntered = { _ in stop1Entered.open() }
                } else {
                    source.feedBuffersOnStart = [take2Initial]
                }
                createdSources.append(source)
                return source
            }
        )

        #expect(await capture.start { _ in })
        #expect(createdSources.count == 1)

        // Begin stopping take 1 (suspends inside source1.stop(flush: true)).
        let stop1Task = Task { await capture.stop(flush: true) }
        await stop1Entered.wait()

        // Start take 2 while take 1's stop is still in flight.
        let start2Task = Task { await capture.start { _ in } }
        await Task.yield()
        await Task.yield()

        // Take 2 must NOT start source2 until take 1 finishes stopping.
        #expect(createdSources.count == 2)
        #expect(createdSources[1].startCallCount == 0)

        // Release take 1's stop: its flush tail lands in take 1's PCM only, then take 2 starts.
        stop1Release.open()
        let take1PCM = try #require(await stop1Task.value)
        #expect(await start2Task.value)
        #expect(createdSources[1].startCallCount == 1)

        let take2PCM = try #require(await capture.stop(flush: true))

        // Take 1 has 2 chunks (320 samples = 640 bytes); take 2 has 1 chunk (160 samples = 320 bytes).
        #expect(take1PCM.count == 640)
        #expect(take2PCM.count == 320)

        let take1Samples = Self.int16Samples(from: take1PCM)
        let take2Samples = Self.int16Samples(from: take2PCM)
        #expect(abs(Int(take1Samples[80]) - Int((0.1 * 32768.0).rounded())) <= 2)
        #expect(abs(Int(take1Samples[240]) - Int((0.2 * 32768.0).rounded())) <= 2)
        #expect(abs(Int(take2Samples[80]) - Int((0.5 * 32768.0).rounded())) <= 2)
    }

    @Test @MainActor func concurrentSecondStopJoinsInFlightStop() async {
        let stopEntered = AsyncGate()
        let stopRelease = AsyncGate()
        var sourceRef: FakeAudioSource?

        let chunk = Self.makeFloatBuffer(sampleRate: 16_000, channels: 1, frames: 160) { _, _ in 0.25 }
        let capture = YuwpDictationCapture(
            inputCatalog: StaticCatalog(devices: [Self.sampleDevice]),
            makeSource: { session, hooks in
                let source = FakeAudioSource(session: session, hooks: hooks)
                source.feedBuffersOnStart = [chunk]
                source.stopGate = stopRelease
                source.onStopEntered = { _ in stopEntered.open() }
                sourceRef = source
                return source
            }
        )

        #expect(await capture.start { _ in })

        let stop1 = Task { await capture.stop(flush: true) }
        await stopEntered.wait()

        var secondStopReturned = false
        let stop2 = Task { () -> Data? in
            let data = await capture.stop(flush: true)
            secondStopReturned = true
            return data
        }
        await Task.yield()
        await Task.yield()

        // Second stop must wait for the first stop to finish tearing down.
        #expect(!secondStopReturned)

        stopRelease.open()
        let data1 = await stop1.value
        let data2 = await stop2.value

        #expect(secondStopReturned)
        #expect(sourceRef?.stopCallCount == 1)
        #expect(data1?.count == 320)
        #expect(data2 == nil)
    }

    @Test @MainActor func stopDuringStartCancelsAndCleansUpWithoutLeaking() async {
        let startEntered = AsyncGate()
        let startGate = AsyncGate()
        var sourceRef: FakeAudioSource?

        let capture = YuwpDictationCapture(
            inputCatalog: StaticCatalog(devices: [Self.sampleDevice]),
            makeSource: { session, hooks in
                let source = FakeAudioSource(session: session, hooks: hooks)
                source.startGate = startGate
                source.onStartEntered = { startEntered.open() }
                sourceRef = source
                return source
            }
        )

        let startTask = Task { await capture.start { _ in } }
        await startEntered.wait()

        let stopData = await capture.stop(flush: false)
        let started = await startTask.value

        #expect(!started)
        #expect(stopData == nil)
        #expect(sourceRef?.stopCallCount == 1)
        #expect(sourceRef?.lastStopFlush == false)
    }

    @Test @MainActor func stopOnQueuedTakeCancelsBeforeSourceStarts() async {
        let stop1Entered = AsyncGate()
        let stop1Release = AsyncGate()
        var createdSources: [FakeAudioSource] = []

        let capture = YuwpDictationCapture(
            inputCatalog: StaticCatalog(devices: [Self.sampleDevice]),
            makeSource: { session, hooks in
                let source = FakeAudioSource(session: session, hooks: hooks)
                if createdSources.isEmpty {
                    source.stopGate = stop1Release
                    source.onStopEntered = { _ in stop1Entered.open() }
                }
                createdSources.append(source)
                return source
            }
        )

        #expect(await capture.start { _ in })

        let stop1 = Task { await capture.stop(flush: true) }
        await stop1Entered.wait()

        let start2 = Task { await capture.start { _ in } }
        await Task.yield()

        // Cancel take 2 before take 1 finishes stopping.
        let stop2 = Task { await capture.stop(flush: false) }
        await Task.yield()

        stop1Release.open()
        _ = await stop1.value
        let started2 = await start2.value
        let data2 = await stop2.value

        #expect(!started2)
        #expect(data2 == nil)
        #expect(createdSources.count == 2)
        #expect(createdSources[1].startCallCount == 0)
    }

    @Test @MainActor func stopWithFlushFalseSkipsTailFlushAndReturnsNil() async {
        var sourceRef: FakeAudioSource?
        let initial = Self.makeFloatBuffer(sampleRate: 16_000, channels: 1, frames: 160) { _, _ in 0.2 }
        let tail = Self.makeFloatBuffer(sampleRate: 16_000, channels: 1, frames: 160) { _, _ in 0.4 }
        let streamed = LockedCollector<Data>()

        let capture = YuwpDictationCapture(
            inputCatalog: StaticCatalog(devices: [Self.sampleDevice]),
            makeSource: { session, hooks in
                let source = FakeAudioSource(session: session, hooks: hooks)
                source.feedBuffersOnStart = [initial]
                source.feedBuffersOnFlush = [tail]
                sourceRef = source
                return source
            }
        )

        #expect(await capture.start { streamed.append($0) })
        let chunksBeforeStop = streamed.snapshot().count
        let pcm = await capture.stop(flush: false)

        #expect(pcm == nil)
        #expect(sourceRef?.lastStopFlush == false)
        #expect(streamed.snapshot().count == chunksBeforeStop)
    }

    @Test @MainActor func onEngineStartedFiresOnceWhenMicOpensBeforeStartReturns() async {
        let startEntered = AsyncGate()
        let startGate = AsyncGate()
        var engineStartedCount = 0

        let capture = YuwpDictationCapture(
            inputCatalog: StaticCatalog(devices: [Self.sampleDevice]),
            makeSource: { session, hooks in
                let source = FakeAudioSource(session: session, hooks: hooks)
                source.openMicOnStartCount = 2 // simulate a retry calling onMicOpened twice
                source.startGate = startGate
                source.onStartEntered = { startEntered.open() }
                return source
            }
        )
        capture.onEngineStarted = { engineStartedCount += 1 }

        let startTask = Task { await capture.start { _ in } }
        await startEntered.wait()

        // Fired before start() finishes waiting for first audio, and deduplicated across retries.
        #expect(engineStartedCount == 1)

        startGate.open()
        #expect(await startTask.value)
        #expect(engineStartedCount == 1)

        _ = await capture.stop(flush: false)
    }
}
