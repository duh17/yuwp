@preconcurrency import AVFoundation
import AudioToolbox
import CoreAudio
import DictationAudio
import DictationCore
import Foundation

/// Where `configure(_:)` applies the selected input device: the engine's input audio unit,
/// or a fake in tests.
@MainActor
protocol AudioInputDeviceTarget {
    /// Applies `deviceID` to the target; nil when it has no audio unit to configure.
    func applyInputDevice(_ deviceID: AudioObjectID) -> OSStatus?
}

@MainActor
struct EngineInputDeviceTarget: AudioInputDeviceTarget {
    let engine: AVAudioEngine

    func applyInputDevice(_ deviceID: AudioObjectID) -> OSStatus? {
        guard let audioUnit = engine.inputNode.audioUnit else { return nil }
        var deviceID = deviceID
        let size = UInt32(MemoryLayout<AudioObjectID>.size)
        return AudioUnitSetProperty(
            audioUnit,
            kAudioOutputUnitProperty_CurrentDevice,
            kAudioUnitScope_Global,
            0,
            &deviceID,
            size
        )
    }
}

/// Yuwp's audio session for `DictationAudio`: picks the configured input device on each
/// attempt and reports mid-take route changes as Yuwp capture warnings.
@MainActor
final class YuwpDictationAudioSession: DictationAudioSession {
    private let inputCatalog: any AudioInputCatalog
    private let inputSelection: AudioInputSelection
    private let onWarning: @MainActor @Sendable (CaptureWarning) -> Void
    private let makeDeviceTarget: @MainActor (AVAudioEngine) -> any AudioInputDeviceTarget

    private var routeObserver: NSObjectProtocol?
    private var startTime: CFAbsoluteTime = 0

    private(set) var selectedDevice: AudioInputDeviceDescriptor?

    init(
        inputCatalog: any AudioInputCatalog,
        inputSelection: AudioInputSelection,
        onWarning: @escaping @MainActor @Sendable (CaptureWarning) -> Void = { _ in },
        makeDeviceTarget: @escaping @MainActor (AVAudioEngine) -> any AudioInputDeviceTarget = {
            EngineInputDeviceTarget(engine: $0)
        }
    ) {
        self.inputCatalog = inputCatalog
        self.inputSelection = inputSelection
        self.onWarning = onWarning
        self.makeDeviceTarget = makeDeviceTarget
    }

    func configure(_ engine: AVAudioEngine) throws {
        try configure(target: makeDeviceTarget(engine))
        observeRouteChanges(of: engine)
    }

    /// Device selection alone, without an engine's notification center, for tests.
    func configure(target: any AudioInputDeviceTarget) throws {
        selectedDevice = nil
        let availableInputs = inputCatalog.availableInputDevices()
        guard !availableInputs.isEmpty else {
            yuwpLog("No audio input device found — cannot start capture")
            throw DictationCaptureError.audioCaptureUnavailable
        }
        selectInputDevice(target: target, availableInputs: availableInputs)
    }

    func prepareForCapture(_ format: DictationCaptureFormat) async throws -> DictationRouteInfo {
        // Fail before DictationMicrophone spends its retry/backoff on a missing input device.
        if inputCatalog.availableInputDevices().isEmpty {
            yuwpLog("No audio input device found — cannot start capture")
            throw DictationCaptureError.audioCaptureUnavailable
        }
        return DictationRouteInfo()
    }

    func captureEnded() {
        removeRouteObserver()
    }

    var interruptions: AsyncStream<DictationInterruption> {
        AsyncStream { continuation in continuation.finish() }
    }

    private func selectInputDevice(
        target: any AudioInputDeviceTarget,
        availableInputs: [AudioInputDeviceDescriptor]
    ) {
        let requestedDevice = inputCatalog.resolve(inputSelection)
        let defaultDevice = availableInputs.first(where: \.isDefault) ?? availableInputs.first

        let targetDevice: AudioInputDeviceDescriptor?
        switch inputSelection {
        case .systemDefault:
            targetDevice = defaultDevice
        case .device(let uid):
            if let requestedDevice {
                targetDevice = requestedDevice
            } else {
                yuwpLog("Selected input device unavailable (\(uid)) — falling back to system default")
                targetDevice = defaultDevice
            }
        }

        guard let targetDevice else { return }
        guard let status = target.applyInputDevice(targetDevice.audioObjectID) else {
            yuwpLog("Input audio unit unavailable — using current system input device")
            return
        }
        guard status == noErr else {
            yuwpLog("Failed to select input device \(targetDevice.name) (status \(status)) — using current system input")
            return
        }

        selectedDevice = targetDevice
        if case .device = inputSelection {
            yuwpLog("Using input device: \(targetDevice.detailText)")
        }
    }

    // MARK: - Audio Route Change

    private func observeRouteChanges(of engine: AVAudioEngine) {
        removeRouteObserver()
        startTime = CFAbsoluteTimeGetCurrent()
        routeObserver = NotificationCenter.default.addObserver(
            forName: .AVAudioEngineConfigurationChange,
            object: engine,
            queue: nil
        ) { [weak self, weak engine] _ in
            Task { @MainActor [weak self, weak engine] in
                guard let self, let engine, engine.isRunning else { return }
                let elapsed = CFAbsoluteTimeGetCurrent() - self.startTime
                guard let warning = CaptureWarningTracker.warningForRouteChange(elapsedSinceStart: elapsed) else {
                    yuwpLog("Audio route change ignored (startup, \(String(format: "%.1f", elapsed))s)")
                    return
                }
                self.onWarning(warning)
            }
        }
    }

    private func removeRouteObserver() {
        if let routeObserver {
            NotificationCenter.default.removeObserver(routeObserver)
            self.routeObserver = nil
        }
    }
}
