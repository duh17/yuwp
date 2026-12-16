@preconcurrency import AVFoundation
import DictationAudio
import DictationCore
import Foundation

/// One take's recorded 16kHz mono Int16 PCM, shared between the capture feed's consumer
/// thread and `stop` on the main actor.
final class CaptureRecordingBuffer: @unchecked Sendable {
    private let lock = NSLock()
    private var data = Data()

    func append(_ chunk: Data) {
        lock.lock()
        data.append(chunk)
        lock.unlock()
    }

    func take() -> Data {
        lock.lock()
        defer { lock.unlock() }
        let result = data
        data = Data()
        return result
    }
}

/// Turns `DictationMicrophone`'s native-rate Float32 chunks into Yuwp's 16kHz mono Int16 PCM,
/// accumulates the recording and reports Yuwp's normalized level and capture warnings.
final class YuwpCaptureFeed: DictationCaptureFeed, @unchecked Sendable {
    private let converter: DictationAudioConverter
    private let recording: CaptureRecordingBuffer
    private let onPCM: @Sendable (Data) -> Void
    private let onWarning: @MainActor @Sendable (CaptureWarning) -> Void
    private var warningTracker = CaptureWarningTracker()

    init(
        inputFormat: AVAudioFormat,
        recording: CaptureRecordingBuffer,
        onPCM: @escaping @Sendable (Data) -> Void,
        onWarning: @escaping @MainActor @Sendable (CaptureWarning) -> Void
    ) throws {
        guard let targetFormat = AVAudioFormat(
            commonFormat: .pcmFormatInt16,
            sampleRate: 16_000,
            channels: 1,
            interleaved: true
        ) else {
            throw DictationCaptureError.invalidAudioFormat("Cannot create 16kHz mono format")
        }
        converter = try DictationAudioConverter(from: inputFormat, to: targetFormat)
        self.recording = recording
        self.onPCM = onPCM
        self.onWarning = onWarning
    }

    func feed(_ buffer: AVAudioPCMBuffer, at _: AVAudioTime?, nativeLevel _: Float) -> Float? {
        do {
            guard let output = try converter.convert(buffer) else { return nil }
            return deliver(output)
        } catch {
            yuwpLog("Audio conversion error: \(error)")
            return nil
        }
    }

    func flush() {
        do {
            try converter.flush { [self] buffer in
                _ = deliver(buffer)
                return true
            }
        } catch {
            yuwpLog("Audio conversion error: \(error)")
        }
    }

    func captureLost(_ error: Error) {
        let message = error.localizedDescription
        yuwpLog("Audio capture lost: \(message)")
        Task { @MainActor [onWarning] in
            onWarning(.captureLost(message))
        }
    }

    private func deliver(_ output: AVAudioPCMBuffer) -> Float? {
        guard let channelData = output.int16ChannelData else { return nil }
        let frameCount = Int(output.frameLength)
        guard frameCount > 0 else { return nil }
        let data = Data(bytes: channelData[0], count: frameCount * 2)

        let samples = channelData[0]
        var sumSq: Float = 0
        for i in 0..<frameCount {
            let sample = Float(samples[i]) / 32768.0
            sumSq += sample * sample
        }
        let rms = sqrt(sumSq / Float(frameCount))
        let level = min(rms / 0.12, 1.0)

        for warning in warningTracker.ingest(rms: rms) {
            Task { @MainActor [onWarning] in onWarning(warning) }
        }
        recording.append(data)
        onPCM(data)
        return level
    }
}

/// Yuwp's microphone capture: one fresh `DictationMicrophone` and `YuwpDictationAudioSession`
/// per take, with Yuwp's recording buffer, level scaling and dead-mic/route warnings kept app-side.
@MainActor
final class YuwpDictationCapture: AudioCapturing {
    typealias SourceFactory = @MainActor (YuwpDictationAudioSession, DictationAudioHooks) -> any DictationAudioSource

    @MainActor
    private final class ActiveTake {
        let id: UInt64
        let source: any DictationAudioSource
        let session: YuwpDictationAudioSession
        let recording: CaptureRecordingBuffer
        var levelTask: Task<Void, Never>?
        var feedFormat: AVAudioFormat?
        var isRunning = false
        var didNotifyEngineStarted = false

        init(
            id: UInt64,
            source: any DictationAudioSource,
            session: YuwpDictationAudioSession,
            recording: CaptureRecordingBuffer
        ) {
            self.id = id
            self.source = source
            self.session = session
            self.recording = recording
        }
    }

    private let inputCatalog: any AudioInputCatalog
    private let makeSource: SourceFactory
    /// Read at each take's start.
    var inputSelection: AudioInputSelection

    var onAudioLevel: (@Sendable (Float) -> Void)?
    var onWarning: (@Sendable (CaptureWarning) -> Void)?
    var onEngineStarted: (@MainActor () -> Void)?

    private var nextTakeID: UInt64 = 0
    private var activeTake: ActiveTake?
    private var startTask: (id: UInt64, task: Task<Bool, Never>)?
    private var stopTask: (id: UInt64, task: Task<Data?, Never>)?

    init(
        inputCatalog: any AudioInputCatalog = SystemAudioInputCatalog(),
        inputSelection: AudioInputSelection = .systemDefault,
        makeSource: @escaping SourceFactory = { session, hooks in
            DictationMicrophone(session: session, hooks: hooks)
        }
    ) {
        self.inputCatalog = inputCatalog
        self.inputSelection = inputSelection
        self.makeSource = makeSource
    }

    @discardableResult
    func start(onBuffer: @escaping @Sendable (Data) -> Void) async -> Bool {
        guard activeTake == nil, startTask == nil else {
            yuwpLog("Audio capture already running — skipping start")
            return false
        }

        nextTakeID &+= 1
        let takeID = nextTakeID
        let recording = CaptureRecordingBuffer()
        let warningHandler: @MainActor @Sendable (CaptureWarning) -> Void = { [weak self] warning in
            guard let self, self.activeTake?.id == takeID else { return }
            self.emitWarning(warning)
        }
        let session = YuwpDictationAudioSession(
            inputCatalog: inputCatalog,
            inputSelection: inputSelection,
            onWarning: warningHandler
        )
        let hooks = DictationAudioHooks(
            onMicOpened: { [weak self] in
                let notify: @MainActor () -> Void = {
                    guard let self, let take = self.activeTake, take.id == takeID else { return }
                    take.session.markEngineStarted()
                    if !take.didNotifyEngineStarted {
                        take.didNotifyEngineStarted = true
                        self.onEngineStarted?()
                    }
                }
                if Thread.isMainThread {
                    MainActor.assumeIsolated(notify)
                } else {
                    Task { @MainActor in notify() }
                }
                return nil
            }
        )
        let source = makeSource(session, hooks)
        let take = ActiveTake(id: takeID, source: source, session: session, recording: recording)
        let priorStop = stopTask?.task
        activeTake = take

        let task = Task<Bool, Never> { @MainActor [weak self] in
            if let priorStop {
                _ = await priorStop.value
            }
            guard let self, self.activeTake?.id == takeID else {
                session.captureEnded()
                return false
            }
            if Task.isCancelled {
                session.captureEnded()
                self.activeTake = nil
                return false
            }

            self.startLevels(for: take)
            do {
                _ = try await source.start(
                    feeding: { format in
                        take.feedFormat = format
                        return try YuwpCaptureFeed(
                            inputFormat: format,
                            recording: recording,
                            onPCM: onBuffer,
                            onWarning: warningHandler
                        )
                    },
                    format: DictationCaptureFormat(format: nil, waitForPreferredRoute: false)
                )
            } catch {
                if !(error is CancellationError) {
                    yuwpLog("Failed to start audio engine: \(error)")
                }
                take.levelTask?.cancel()
                take.levelTask = nil
                await source.stop(flush: false)
                session.captureEnded()
                if self.activeTake?.id == takeID {
                    self.activeTake = nil
                }
                return false
            }

            if Task.isCancelled {
                if self.stopTask?.id == takeID, self.activeTake?.id == takeID {
                    take.isRunning = true
                } else {
                    take.levelTask?.cancel()
                    take.levelTask = nil
                    await source.stop(flush: false)
                    session.captureEnded()
                    if self.activeTake?.id == takeID {
                        self.activeTake = nil
                    }
                }
                return false
            }

            guard self.activeTake?.id == takeID else {
                take.levelTask?.cancel()
                take.levelTask = nil
                await source.stop(flush: false)
                session.captureEnded()
                return false
            }

            take.isRunning = true
            let deviceLabel = session.selectedDevice.map { " [\($0.name)]" } ?? ""
            let formatLabel = take.feedFormat.map {
                " (capture \(Int($0.sampleRate))Hz/\($0.channelCount)ch -> 16kHz mono)"
            } ?? ""
            yuwpLog("Audio capture started\(deviceLabel)\(formatLabel)")
            return true
        }
        startTask = (id: takeID, task: task)
        let started = await task.value
        if startTask?.id == takeID {
            startTask = nil
        }
        return started
    }

    func stop(flush: Bool) async -> Data? {
        let targetID = activeTake?.id ?? startTask?.id
        guard let targetID else {
            if let existingStop = stopTask?.task {
                _ = await existingStop.value
            }
            return nil
        }

        if let existingStop = stopTask, existingStop.id == targetID {
            _ = await existingStop.task.value
            return nil
        }

        let priorStop = stopTask?.task
        let pendingStart = startTask?.id == targetID ? startTask : nil
        let claimedTake: ActiveTake?
        if let pendingStart {
            pendingStart.task.cancel()
            claimedTake = nil
        } else if let take = activeTake, take.id == targetID {
            activeTake = nil
            claimedTake = take
        } else {
            claimedTake = nil
        }

        let task = Task<Data?, Never> { @MainActor [weak self] in
            if let priorStop {
                _ = await priorStop.value
            }
            if let pendingStart {
                _ = await pendingStart.task.value
                if self?.startTask?.id == pendingStart.id {
                    self?.startTask = nil
                }
            }
            let take: ActiveTake?
            if let claimedTake {
                take = claimedTake
            } else if let self, let active = self.activeTake, active.id == targetID {
                self.activeTake = nil
                take = active
            } else {
                take = nil
            }
            guard let take else { return nil }

            take.levelTask?.cancel()
            take.levelTask = nil

            let wasRunning = take.isRunning
            take.isRunning = false
            if wasRunning {
                await take.source.stop(flush: flush)
            }
            take.session.captureEnded()

            guard wasRunning else { return nil }
            let pcmData = take.recording.take()
            let sampleCount = pcmData.count / 2
            yuwpLog("Audio capture stopped (\(sampleCount) samples, \(String(format: "%.1f", Double(sampleCount) / 16_000))s)")
            guard flush else { return nil }
            return pcmData.isEmpty ? nil : pcmData
        }

        stopTask = (id: targetID, task: task)
        let result = await task.value
        if stopTask?.id == targetID {
            stopTask = nil
        }
        return result
    }

    private func startLevels(for take: ActiveTake) {
        take.levelTask?.cancel()
        let takeID = take.id
        let levels = take.source.levels
        take.levelTask = Task { @MainActor [weak self] in
            for await frame in levels {
                guard !Task.isCancelled, let self, self.activeTake?.id == takeID else { return }
                self.onAudioLevel?(frame.level)
            }
        }
    }

    private func emitWarning(_ warning: CaptureWarning) {
        switch warning {
        case .routeChanged:
            yuwpLog("Audio route changed mid-session")
        case .silentInput(let seconds):
            yuwpLog("Warning: \(seconds)s of dead silence — mic may not be working")
        case .captureLost(let reason):
            yuwpLog("Audio capture lost mid-session: \(reason)")
        }
        onWarning?(warning)
    }
}
