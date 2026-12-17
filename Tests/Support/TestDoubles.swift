@preconcurrency import AVFoundation
import CohereASR
import DictationAudio
import DictationCore
import DictationRemote
import Foundation
import Testing
@testable import ASRServerSupport
import NativeASR
@testable import Yuwp

// MARK: - Fake Dictation Engine

/// An engine whose one session the test drives directly: snapshots, the final text, failures.
final class FakeDictationEngine: DictationEngine, @unchecked Sendable {
    let id = DictationEngineID(rawValue: "fake")
    let capabilities = DictationEngineCapabilities()
    let session: FakeEngineSession
    private(set) var requests: [DictationTakeRequest] = []

    @MainActor
    init(session: FakeEngineSession = FakeEngineSession()) {
        self.session = session
    }

    func prewarm(_ request: DictationTakeRequest) async throws {}

    func prepare(_ request: DictationTakeRequest) async throws -> DictationPreparation {
        DictationPreparation(transcriptionLocale: request.locale)
    }

    func makeSession(
        _ request: DictationTakeRequest,
        preparation _: DictationPreparation,
        clock _: any DictationClock
    ) throws -> any DictationEngineSession {
        requests.append(request)
        return session
    }

    func unload() async {}
}

@MainActor
final class FakeEngineSession: DictationEngineSession {
    let events: AsyncThrowingStream<DictationCore.DictationEvent, Error>
    let levels: AsyncStream<DictationLevelFrame>
    private let eventContinuation: AsyncThrowingStream<DictationCore.DictationEvent, Error>.Continuation
    private let levelContinuation: AsyncStream<DictationLevelFrame>.Continuation

    var metrics: DictationEngineMetrics?
    var finalPassReport = DictationFinalPassReport()
    var keptAudio: DictationKeptAudio?
    var finalWords: [DictationWord]?

    var startCallCount = 0
    var stopCallCount = 0
    var cancelCallCount = 0
    var startError: Error?
    /// Kept audio the session holds once Stop returns.
    var keptAudioOnStop: DictationKeptAudio?
    var onStartSuspend: (@MainActor () async -> Void)?
    var onStopSuspend: (@MainActor () async -> Void)?
    var onCancelSuspend: (@MainActor () async -> Void)?

    init() {
        (events, eventContinuation) = AsyncThrowingStream.makeStream(of: DictationCore.DictationEvent.self)
        (levels, levelContinuation) = AsyncStream.makeStream(of: DictationLevelFrame.self)
    }

    func start() async throws -> DictationStartTimings {
        startCallCount += 1
        await onStartSuspend?()
        if let startError {
            eventContinuation.finish(throwing: startError)
            throw startError
        }
        return DictationStartTimings()
    }

    func rebuildCapture() async throws {}

    func stop() async {
        stopCallCount += 1
        await onStopSuspend?()
        keptAudio = keptAudioOnStop
    }

    func cancel() async {
        cancelCallCount += 1
        await onCancelSuspend?()
        keptAudio = nil
        eventContinuation.finish()
        levelContinuation.finish()
    }

    // Test helpers

    func simulatePartial(_ text: String) {
        eventContinuation.yield(.replaceFinalTranscript(text, snap: false))
    }

    func simulateSegmentCommit(_ text: String) {
        eventContinuation.yield(.replaceFinalTranscript(text, snap: true))
    }

    /// The engine's Stop result: a nonblank final replaces the take, then the events end.
    func simulateFinal(_ text: String) {
        if !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            eventContinuation.yield(.replaceFinalTranscript(text, snap: true))
        }
        eventContinuation.finish()
    }

    func simulateEngineLost() {
        eventContinuation.yield(.engineLost(RemoteFakeError.lost))
    }

    func simulateError(_ message: String) {
        eventContinuation.finish(throwing: RemoteFakeError.failed(message))
    }

    func simulateLevel(_ level: Float) {
        levelContinuation.yield(DictationLevelFrame(level: level))
    }
}

enum RemoteFakeError: Error, Equatable {
    case lost
    case failed(String)
}

// MARK: - Remote engine parts

/// A `DictationTransport` the test feeds updates into; Stop returns `final`.
final class FakeStreamTransport: DictationTransport, @unchecked Sendable {
    let updates: AsyncStream<DictationCore.DictationEvent>
    private let continuation: AsyncStream<DictationCore.DictationEvent>.Continuation
    private let lock = NSLock()
    private var _final = DictationTransportFinal(text: "")
    private var _sentBytes = 0
    private var _cancelCount = 0
    private var _stopCount = 0
    private var _languages: [String?] = []

    init() {
        (updates, continuation) = AsyncStream.makeStream(of: DictationCore.DictationEvent.self)
    }

    var final: DictationTransportFinal {
        get { lock.withLock { _final } }
        set { lock.withLock { _final = newValue } }
    }

    var sentBytes: Int { lock.withLock { _sentBytes } }
    var cancelCount: Int { lock.withLock { _cancelCount } }
    var stopCount: Int { lock.withLock { _stopCount } }
    var languages: [String?] { lock.withLock { _languages } }

    func yield(_ event: DictationCore.DictationEvent) {
        continuation.yield(event)
    }

    func start(vocabulary _: [String], language: String?) async throws -> DictationEngineInfo? {
        lock.withLock { _languages.append(language) }
        return nil
    }

    func sendAudio(_ pcm16: Data) async throws {
        lock.withLock { _sentBytes += pcm16.count }
    }

    func stop() async throws -> DictationTransportFinal {
        defer { continuation.finish() }
        return lock.withLock {
            _stopCount += 1
            return _final
        }
    }

    func cancel() {
        lock.withLock { _cancelCount += 1 }
        continuation.finish()
    }
}

/// A microphone stand-in: feeds the given 16 kHz mono buffers into the engine's feed on start.
@MainActor
final class FakeAudioSource: DictationAudioSource {
    let levels: AsyncStream<DictationLevelFrame>
    private let levelContinuation: AsyncStream<DictationLevelFrame>.Continuation
    var buffersOnStart: [AVAudioPCMBuffer] = []
    private(set) var stopFlushes: [Bool] = []

    init(buffersOnStart: [AVAudioPCMBuffer] = []) {
        self.buffersOnStart = buffersOnStart
        (levels, levelContinuation) = AsyncStream.makeStream(of: DictationLevelFrame.self)
    }

    func start(
        feeding makeFeed: @escaping @MainActor (AVAudioFormat) throws -> any DictationCaptureFeed,
        format: DictationCaptureFormat
    ) async throws -> DictationStartTimings {
        let inputFormat = try format.format ?? DictationMicrophone.speechFormat()
        let feed = try makeFeed(inputFormat)
        for buffer in buffersOnStart {
            if let level = feed.feed(buffer, at: nil, nativeLevel: 0) {
                levelContinuation.yield(DictationLevelFrame(level: level))
            }
        }
        return DictationStartTimings()
    }

    func rebuild() async throws {}

    func stop(flush: Bool) async {
        stopFlushes.append(flush)
        levelContinuation.finish()
    }

    /// 16 kHz mono Float32 at a constant amplitude.
    static func speechBuffer(frames: Int, amplitude: Float) -> AVAudioPCMBuffer {
        let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16_000, channels: 1, interleaved: false)!
        let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(frames))!
        buffer.frameLength = AVAudioFrameCount(frames)
        for frame in 0..<frames {
            buffer.floatChannelData![0][frame] = amplitude
        }
        return buffer
    }
}

/// One take on the app's real engine: `RemoteDictationEngine` over a fake transport and microphone.
@MainActor
struct RemoteTake {
    let transport = FakeStreamTransport()
    let source: FakeAudioSource
    let signals = YuwpCaptureSignals()
    let session: DictationSession

    init(textInjector: any TextInjecting, keepAudio: Bool = false, buffers: [AVAudioPCMBuffer] = []) {
        let transport = transport
        let source = FakeAudioSource(buffersOnStart: buffers)
        self.source = source
        let engine = RemoteDictationEngine(
            id: DictationEngineID(rawValue: "yuwp-asr"),
            audio: { source },
            transport: { LanguagePinnedTransport(base: transport, language: "Chinese") }
        )
        session = DictationSession(
            engine: engine,
            request: DictationTakeRequest(locale: Locale(identifier: "en_US"), keepAudio: keepAudio),
            capture: signals,
            textInjector: textInjector
        )
    }
}

/// Polls until `condition` holds. The deadline only guards against a hang: in a full parallel
/// run the main actor can stall for longer than an animation frame.
@MainActor
func waitForCondition(
    timeoutNanoseconds: UInt64 = 5_000_000_000,
    pollNanoseconds: UInt64 = 5_000_000,
    _ condition: () -> Bool
) async {
    let deadline = DispatchTime.now().uptimeNanoseconds + timeoutNanoseconds
    while DispatchTime.now().uptimeNanoseconds < deadline {
        if condition() { return }
        try? await Task.sleep(nanoseconds: pollNanoseconds)
    }
}

// MARK: - Mock Text Injector

@MainActor
final class MockTextInjector: TextInjecting {
    var surfaceMode: DictationSurfaceMode = .nativeField
    var targetPosition: NSPoint = .zero

    var captureCallCount = 0
    var injectCallCount = 0
    var commitCallCount = 0
    var releaseCallCount = 0
    var discardCallCount = 0
    var lastInjected: String?
    var lastCommitted: String?
    var onCommit: (() -> Void)?

    func captureTarget() {
        captureCallCount += 1
    }

    func inject(_ text: String) {
        injectCallCount += 1
        lastInjected = text
    }

    func commit(_ text: String) {
        commitCallCount += 1
        lastCommitted = text
        onCommit?()
    }

    func discard() {
        discardCallCount += 1
    }

    func release() {
        releaseCallCount += 1
    }
}

// MARK: - Event Collector

@MainActor
final class EventCollector {
    var events: [Yuwp.DictationEvent] = []

    var presentations: [DictationPresentationState] {
        events.compactMap { event in
            guard case .presentation(let state) = event else { return nil }
            return state
        }
    }

    func handler(_ event: Yuwp.DictationEvent) {
        events.append(event)
    }
}

// MARK: - ASR roles

/// The batch role as a server hands it to a live session. Records the audio of
/// every stop pass, so a test can tell which model produced the final text.
final class MockBatchTranscriber: BatchASRTranscriber, @unchecked Sendable {
    let name: String
    let text: String
    let descriptor: ASRModelDescriptor
    private(set) var passes: [Int] = []

    init(name: String, text: String) {
        self.name = name
        self.text = text
        descriptor = ASRModelDescriptor(
            family: .qwen3ASR, directory: URL(fileURLWithPath: "/models/\(name)"), weightBytes: 0
        )
    }

    func transcribe(audio: [Float], request: BatchASRRequest) throws -> TranscriptionResult {
        passes.append(audio.count)
        return TranscriptionResult(
            text: text, language: request.language, audioDuration: 0, processingTime: 0
        )
    }

    func warmup() throws {}
}

/// A batch model that counts Cohere residency refreshes from the server's feed path.
final class ResidencyRefreshBatchTranscriber: BatchASRTranscriber, CohereResidencyRefreshing, @unchecked Sendable {
    let descriptor: ASRModelDescriptor
    private(set) var refreshCount = 0

    init(name: String) {
        descriptor = ASRModelDescriptor(
            family: .cohereTranscribe2, directory: URL(fileURLWithPath: "/models/\(name)"), weightBytes: 0
        )
    }

    func refreshResidency() { refreshCount += 1 }

    func transcribe(audio: [Float], request: BatchASRRequest) throws -> TranscriptionResult {
        TranscriptionResult(text: "batch", language: request.language, audioDuration: 0, processingTime: 0)
    }

    func warmup() throws {}
}

/// A live model that records the batch role the server gave each session.
final class MockLiveASRModel: LiveASRModel, CohereResidencyRefreshing, @unchecked Sendable {
    let name: String
    let descriptor: ASRModelDescriptor
    private(set) var sessionBatches: [String?] = []
    private(set) var sessionLanguages: [String?] = []
    private(set) var sessionHints: [[String]] = []
    private(set) var refreshCount = 0

    func refreshResidency() { refreshCount += 1 }

    init(name: String, family: ASRModelFamily = .qwen3ASR) {
        self.name = name
        descriptor = ASRModelDescriptor(
            family: family, directory: URL(fileURLWithPath: "/models/\(name)"), weightBytes: 0
        )
    }

    func makeLiveSession(
        config: StreamConfig,
        language: String?,
        vocabularyHints: [String],
        systemContext: String?,
        batchTranscriber: (any BatchASRTranscriber)?
    ) -> any LiveTranscriptionSession {
        sessionBatches.append(batchTranscriber?.descriptor.directory.lastPathComponent)
        sessionLanguages.append(language)
        sessionHints.append(vocabularyHints)
        return MockLiveSession(live: self, batch: batchTranscriber)
    }

    func transcribe(audio: [Float], request: BatchASRRequest) throws -> TranscriptionResult {
        TranscriptionResult(text: "live", language: request.language, audioDuration: 0, processingTime: 0)
    }

    func warmup() throws {}
}

/// A live session whose stop pass reports the batch role it was given, the way
/// `StreamingSession` does (`batchTranscriber ?? transcriber`).
final class MockLiveSession: LiveTranscriptionSession, @unchecked Sendable {
    private let live: MockLiveASRModel
    private let batch: (any BatchASRTranscriber)?
    private var text = ""

    init(live: MockLiveASRModel, batch: (any BatchASRTranscriber)?) {
        self.live = live
        self.batch = batch
    }

    func processChunk(_ audioChunk: [Float], speechHint: SpeechActivityHint?) -> ChunkResult {
        ChunkResult(text: text, isPartial: true)
    }

    func committedSegmentText() -> String { text }
    func activeSegmentText() -> String { "" }
    func finalText() -> String { text }

    func finishOnStop(pendingAudio: [Float], speechHint: SpeechActivityHint?) -> StopFinishResult {
        let batcher: any BatchASRTranscriber = batch ?? live
        let batchText = (try? batcher.transcribe(audio: [], request: BatchASRRequest()))?.text
        text = batchText ?? ""
        return StopFinishResult(
            text: text, skippedProvisionalDecode: false, usedFallbackDecode: false,
            pendingSampleCount: pendingAudio.count, sessionSampleCount: 0, stopPassAdopted: batchText != nil
        )
    }

    func finalize() -> String { finishOnStop(pendingAudio: [], speechHint: nil).text }
    var processedChunkCount: Int { 0 }
}
