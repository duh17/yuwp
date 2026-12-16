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

/// Removes its `NotificationCenter` observer on explicit invalidation or `deinit`.
private final class NotificationObserverToken: @unchecked Sendable {
    private let lock = NSLock()
    private let center: NotificationCenter
    private var token: NSObjectProtocol?

    init(center: NotificationCenter, token: NSObjectProtocol) {
        self.center = center
        self.token = token
    }

    func invalidate() {
        lock.lock()
        let token = self.token
        self.token = nil
        lock.unlock()
        if let token {
            center.removeObserver(token)
        }
    }

    deinit {
        invalidate()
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
    private let notificationCenter: NotificationCenter
    private let now: @MainActor () -> CFAbsoluteTime

    private var routeObserver: NotificationObserverToken?
    private var isObservingRouteChanges = false
    private var routeObservationID: UInt64 = 0
    private var startTime: CFAbsoluteTime = 0
    private var preparedAvailableInputs: [AudioInputDeviceDescriptor]?

    private(set) var selectedDevice: AudioInputDeviceDescriptor?

    init(
        inputCatalog: any AudioInputCatalog,
        inputSelection: AudioInputSelection,
        onWarning: @escaping @MainActor @Sendable (CaptureWarning) -> Void = { _ in },
        makeDeviceTarget: @escaping @MainActor (AVAudioEngine) -> any AudioInputDeviceTarget = {
            EngineInputDeviceTarget(engine: $0)
        },
        notificationCenter: NotificationCenter = .default,
        now: @escaping @MainActor () -> CFAbsoluteTime = { CFAbsoluteTimeGetCurrent() }
    ) {
        self.inputCatalog = inputCatalog
        self.inputSelection = inputSelection
        self.onWarning = onWarning
        self.makeDeviceTarget = makeDeviceTarget
        self.notificationCenter = notificationCenter
        self.now = now
    }

    func configure(_ engine: AVAudioEngine) throws {
        try configure(target: makeDeviceTarget(engine))
        observeRouteChanges(of: engine)
    }

    /// Device selection alone, without an engine's notification center, for tests.
    func configure(target: any AudioInputDeviceTarget) throws {
        selectedDevice = nil
        let availableInputs: [AudioInputDeviceDescriptor]
        if let cached = preparedAvailableInputs {
            availableInputs = cached
            preparedAvailableInputs = nil
        } else {
            availableInputs = inputCatalog.availableInputDevices()
        }
        guard !availableInputs.isEmpty else {
            yuwpLog("No audio input device found — cannot start capture")
            throw DictationCaptureError.audioCaptureUnavailable
        }
        selectInputDevice(target: target, availableInputs: availableInputs)
    }

    func prepareForCapture(_ format: DictationCaptureFormat) async throws -> DictationRouteInfo {
        // Fail before DictationMicrophone spends its retry/backoff on a missing input device.
        let availableInputs = inputCatalog.availableInputDevices()
        guard !availableInputs.isEmpty else {
            preparedAvailableInputs = nil
            yuwpLog("No audio input device found — cannot start capture")
            throw DictationCaptureError.audioCaptureUnavailable
        }
        preparedAvailableInputs = availableInputs
        return DictationRouteInfo()
    }

    /// Stamps the route-change grace period origin once `AVAudioEngine.start()` succeeds.
    func markEngineStarted() {
        startTime = now()
    }

    func captureEnded() {
        preparedAvailableInputs = nil
        removeRouteObserver()
    }

    var interruptions: AsyncStream<DictationInterruption> {
        AsyncStream { continuation in continuation.finish() }
    }

    private func selectInputDevice(
        target: any AudioInputDeviceTarget,
        availableInputs: [AudioInputDeviceDescriptor]
    ) {
        let defaultDevice = availableInputs.first(where: \.isDefault) ?? availableInputs.first

        let targetDevice: AudioInputDeviceDescriptor?
        switch inputSelection {
        case .systemDefault:
            targetDevice = defaultDevice
        case .device(let uid):
            if let requestedDevice = availableInputs.first(where: { $0.uid == uid }) {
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
        routeObservationID &+= 1
        let observationID = routeObservationID
        isObservingRouteChanges = true
        startTime = now()
        let token = notificationCenter.addObserver(
            forName: .AVAudioEngineConfigurationChange,
            object: engine,
            queue: nil
        ) { [weak self] _ in
            Task { @MainActor [weak self] in
                guard let self,
                      self.isObservingRouteChanges,
                      self.routeObservationID == observationID else { return }
                let elapsed = self.now() - self.startTime
                guard let warning = CaptureWarningTracker.warningForRouteChange(elapsedSinceStart: elapsed) else {
                    yuwpLog("Audio route change ignored (startup, \(String(format: "%.1f", elapsed))s)")
                    return
                }
                self.onWarning(warning)
            }
        }
        routeObserver = NotificationObserverToken(center: notificationCenter, token: token)
    }

    private func removeRouteObserver() {
        isObservingRouteChanges = false
        routeObservationID &+= 1
        routeObserver?.invalidate()
        routeObserver = nil
    }
}
