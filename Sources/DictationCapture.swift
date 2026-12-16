@preconcurrency import AVFoundation
import DictationAudio
import DictationCore
import Foundation

/// One take's recorded 16kHz mono Int16 PCM, shared between the capture feed's consumer
/// thread and `stop` on the main actor.
final class CaptureRecordingBuffer: @unchecked Sendable {
    private let lock = NSLock()
    private var data = Data()

    func reset() {
        lock.lock()
        data = Data()
        lock.unlock()
    }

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
    private let inputCatalog: any AudioInputCatalog
    /// Read at each take's start, matching the old AudioCapture selection behavior.
    var inputSelection: AudioInputSelection

    var onAudioLevel: (@Sendable (Float) -> Void)?
    var onWarning: (@Sendable (CaptureWarning) -> Void)?

    private var source: (any DictationAudioSource)?
    private var audioSession: YuwpDictationAudioSession?
    private var levelTask: Task<Void, Never>?
    private var startTask: Task<Bool, Never>?
    private var recording = CaptureRecordingBuffer()
    private var feedFormat: AVAudioFormat?
    private var isRunning = false

    init(
        inputCatalog: any AudioInputCatalog = SystemAudioInputCatalog(),
        inputSelection: AudioInputSelection = .systemDefault
    ) {
        self.inputCatalog = inputCatalog
        self.inputSelection = inputSelection
    }

    @discardableResult
    func start(onBuffer: @escaping @Sendable (Data) -> Void) async -> Bool {
        guard !isRunning, startTask == nil else {
            yuwpLog("Audio capture already running — skipping start")
            return false
        }
        recording.reset()
        feedFormat = nil

        let warningHandler: @MainActor @Sendable (CaptureWarning) -> Void = { [weak self] warning in
            self?.emitWarning(warning)
        }
        let session = YuwpDictationAudioSession(
            inputCatalog: inputCatalog,
            inputSelection: inputSelection,
            onWarning: warningHandler
        )
        let source = DictationMicrophone(session: session)
        audioSession = session
        self.source = source
        startLevels(from: source)
        let recordingBuffer = recording

        let task = Task { @MainActor [weak self] in
            guard let self else { return false }
            do {
                _ = try await source.start(
                    feeding: { [weak self] format in
                        self?.feedFormat = format
                        return try YuwpCaptureFeed(
                            inputFormat: format,
                            recording: recordingBuffer,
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
                self.levelTask?.cancel()
                self.levelTask = nil
                session.captureEnded()
                if self.source === source {
                    self.source = nil
                }
                self.audioSession = nil
                return false
            }
            self.isRunning = true
            let deviceLabel = session.selectedDevice.map { " [\($0.name)]" } ?? ""
            let formatLabel = self.feedFormat.map {
                " (hw \(Int($0.sampleRate))Hz/\($0.channelCount)ch -> 16kHz mono)"
            } ?? ""
            yuwpLog("Audio capture started\(deviceLabel)\(formatLabel)")
            return true
        }
        startTask = task
        let started = await task.value
        startTask = nil
        return started
    }

    func stop() async -> Data? {
        if let task = startTask {
            task.cancel()
            _ = await task.value
            startTask = nil
        }
        guard isRunning else { return nil }
        isRunning = false
        levelTask?.cancel()
        levelTask = nil
        let source = self.source
        self.source = nil
        if let source {
            await source.stop(flush: true)
        }
        audioSession?.captureEnded()
        audioSession = nil

        let pcmData = recording.take()
        let sampleCount = pcmData.count / 2
        yuwpLog("Audio capture stopped (\(sampleCount) samples, \(String(format: "%.1f", Double(sampleCount) / 16_000))s)")
        return pcmData.isEmpty ? nil : pcmData
    }

    private func startLevels(from source: any DictationAudioSource) {
        levelTask?.cancel()
        let levels = source.levels
        levelTask = Task { @MainActor [weak self] in
            for await frame in levels {
                guard !Task.isCancelled, let self else { return }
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
