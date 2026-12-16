import CohereASR
import Foundation
import Testing
@testable import ASRServerSupport
import NativeASR
@testable import Yuwp

// MARK: - Mock STT Session

final class MockSttSession: SttSession, @unchecked Sendable {
    var onUpdate: ((TranscriptUpdate) -> Void)? {
        didSet { onUpdateWriteCount += 1 }
    }
    var onError: ((String) -> Void)? {
        didSet { onErrorWriteCount += 1 }
    }
    var debugSessionID: String?

    var onUpdateWriteCount = 0
    var onErrorWriteCount = 0
    var beginCallCount = 0
    var beginLanguage: String?
    var feedCallCount = 0
    var feedBytes = 0
    var endCallCount = 0
    var discardCallCount = 0

    func begin(language: String?) {
        beginCallCount += 1
        beginLanguage = language
    }

    func feedAudio(_ pcmData: Data) {
        feedCallCount += 1
        feedBytes += pcmData.count
    }

    func end() {
        endCallCount += 1
    }

    func discard() {
        discardCallCount += 1
    }

    // Test helpers

    func simulatePartial(_ text: String) {
        onUpdate?(TranscriptUpdate(kind: .partial, text: text))
    }

    func simulateSegmentCommit(_ text: String) {
        onUpdate?(TranscriptUpdate(kind: .segmentCommit, text: text))
    }

    func simulateFinal(_ text: String) {
        onUpdate?(TranscriptUpdate(kind: .final, text: text))
    }

    func simulateError(_ msg: String) {
        onError?(msg)
    }
}

// MARK: - Mock Audio Capture

@MainActor
final class MockAudioCapture: AudioCapturing {
    var onAudioLevel: (@Sendable (Float) -> Void)?
    var onWarning: (@Sendable (CaptureWarning) -> Void)?
    var onEngineStarted: (@MainActor () -> Void)?

    var startCallCount = 0
    var stopCallCount = 0
    var lastStopFlush: Bool?
    var onBufferCallback: ((@Sendable (Data) -> Void))?
    var stopReturnData: Data?
    var startShouldSucceed = true
    var notifyEngineStartedDuringStart = false
    var onStartSuspend: (@MainActor () async -> Void)?
    var onStopSuspend: (@MainActor () async -> Void)?

    @discardableResult
    func start(onBuffer: @escaping @Sendable (Data) -> Void) async -> Bool {
        startCallCount += 1
        if startShouldSucceed {
            onBufferCallback = onBuffer
            if notifyEngineStartedDuringStart {
                onEngineStarted?()
            }
        }
        await onStartSuspend?()
        return startShouldSucceed
    }

    func stop(flush: Bool) async -> Data? {
        stopCallCount += 1
        lastStopFlush = flush
        onBufferCallback = nil
        await onStopSuspend?()
        return flush ? stopReturnData : nil
    }

    func simulateBuffer(_ data: Data) {
        onBufferCallback?(data)
    }

    func simulateAudioLevel(_ level: Float) {
        onAudioLevel?(level)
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
    var events: [DictationEvent] = []

    var presentations: [DictationPresentationState] {
        events.compactMap { event in
            guard case .presentation(let state) = event else { return nil }
            return state
        }
    }

    func handler(_ event: DictationEvent) {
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
