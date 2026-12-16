import AVFoundation
import CoreAudio
import DictationAudio
import DictationCore
import Testing
@testable import Yuwp

@Suite("Yuwp dictation audio session")
@MainActor
struct YuwpDictationAudioSessionTests {
    private final class FakeCatalog: AudioInputCatalog, @unchecked Sendable {
        let devices: [AudioInputDeviceDescriptor]
        private let lock = NSLock()
        private var _availableCallCount = 0
        private var _resolveCallCount = 0

        init(devices: [AudioInputDeviceDescriptor]) {
            self.devices = devices
        }

        var availableCallCount: Int {
            lock.lock()
            defer { lock.unlock() }
            return _availableCallCount
        }

        var resolveCallCount: Int {
            lock.lock()
            defer { lock.unlock() }
            return _resolveCallCount
        }

        func availableInputDevices() -> [AudioInputDeviceDescriptor] {
            lock.lock()
            _availableCallCount += 1
            lock.unlock()
            return devices
        }

        func resolve(_ selection: AudioInputSelection) -> AudioInputDeviceDescriptor? {
            lock.lock()
            _resolveCallCount += 1
            lock.unlock()
            switch selection {
            case .systemDefault:
                return devices.first(where: \.isDefault) ?? devices.first
            case .device(let uid):
                return devices.first(where: { $0.uid == uid })
            }
        }
    }

    private final class FakeInputDeviceTarget: AudioInputDeviceTarget {
        var appliedDeviceIDs: [AudioObjectID] = []
        var status: OSStatus? = noErr

        func applyInputDevice(_ deviceID: AudioObjectID) -> OSStatus? {
            appliedDeviceIDs.append(deviceID)
            return status
        }
    }

    private let devices: [AudioInputDeviceDescriptor] = [
        AudioInputDeviceDescriptor(
            audioObjectID: 1,
            uid: "default-mic",
            name: "Studio Display Microphone",
            transport: .builtIn,
            isDefault: true
        ),
        AudioInputDeviceDescriptor(
            audioObjectID: 2,
            uid: "usb-mic",
            name: "USB Audio",
            transport: .usb,
            isDefault: false
        ),
    ]

    @Test func configureSelectsConfiguredInputDevice() throws {
        let target = FakeInputDeviceTarget()
        let session = YuwpDictationAudioSession(
            inputCatalog: FakeCatalog(devices: devices),
            inputSelection: .device(uid: "usb-mic"),
            makeDeviceTarget: { _ in target }
        )

        try session.configure(AVAudioEngine())
        defer { session.captureEnded() }

        #expect(target.appliedDeviceIDs == [2])
        #expect(session.selectedDevice?.uid == "usb-mic")
    }

    @Test func configureSelectsSystemDefaultForSystemDefaultSelection() throws {
        let target = FakeInputDeviceTarget()
        let session = YuwpDictationAudioSession(
            inputCatalog: FakeCatalog(devices: devices),
            inputSelection: .systemDefault
        )

        try session.configure(target: target)

        #expect(target.appliedDeviceIDs == [1])
        #expect(session.selectedDevice?.uid == "default-mic")
    }

    @Test func configureFallsBackToSystemDefaultWhenSelectedDeviceIsUnavailable() throws {
        let target = FakeInputDeviceTarget()
        let session = YuwpDictationAudioSession(
            inputCatalog: FakeCatalog(devices: devices),
            inputSelection: .device(uid: "missing-mic")
        )

        try session.configure(target: target)

        #expect(target.appliedDeviceIDs == [1])
        #expect(session.selectedDevice?.uid == "default-mic")
    }

    @Test func configureThrowsWhenNoInputDevicesExist() {
        let target = FakeInputDeviceTarget()
        let session = YuwpDictationAudioSession(
            inputCatalog: FakeCatalog(devices: []),
            inputSelection: .systemDefault
        )

        #expect(throws: DictationCaptureError.audioCaptureUnavailable) {
            try session.configure(target: target)
        }
        #expect(target.appliedDeviceIDs.isEmpty)
    }

    @Test func prepareAndConfigureScanInputDevicesOncePerTakeStart() async throws {
        let catalog = FakeCatalog(devices: devices)
        let target = FakeInputDeviceTarget()
        let session = YuwpDictationAudioSession(
            inputCatalog: catalog,
            inputSelection: .device(uid: "usb-mic")
        )

        _ = try await session.prepareForCapture(DictationCaptureFormat())
        try session.configure(target: target)

        #expect(catalog.availableCallCount == 1)
        #expect(catalog.resolveCallCount == 0)
        #expect(target.appliedDeviceIDs == [2])
        #expect(session.selectedDevice?.uid == "usb-mic")

        // A retry calls configure(_:) again without prepareForCapture and gets a fresh scan.
        try session.configure(target: target)
        #expect(catalog.availableCallCount == 2)
        #expect(catalog.resolveCallCount == 0)
    }

    @MainActor
    private final class FakeClock {
        var now: CFAbsoluteTime

        init(_ now: CFAbsoluteTime) {
            self.now = now
        }
    }

    @Test func postedConfigurationChangeDeliversRouteChangedEvenWhenEngineStoppedItself() async throws {
        let center = NotificationCenter()
        let target = FakeInputDeviceTarget()
        let engine = AVAudioEngine()
        let clock = FakeClock(100.0)
        var warnings: [CaptureWarning] = []

        let session = YuwpDictationAudioSession(
            inputCatalog: FakeCatalog(devices: devices),
            inputSelection: .systemDefault,
            onWarning: { warnings.append($0) },
            makeDeviceTarget: { _ in target },
            notificationCenter: center,
            now: { clock.now }
        )

        try session.configure(engine)
        defer { session.captureEnded() }

        // Simulate engine.start() taking 1.5s before succeeding: grace period starts after start.
        clock.now = 101.5
        session.markEngineStarted()
        #expect(!engine.isRunning)

        // Within startup grace period after engine start -> ignored.
        clock.now = 102.0
        center.post(name: .AVAudioEngineConfigurationChange, object: engine)
        await Task.yield()
        #expect(warnings.isEmpty)

        // Past startup grace period with engine.isRunning == false (engine stopped itself) -> fires.
        clock.now = 102.6
        center.post(name: .AVAudioEngineConfigurationChange, object: engine)
        await Task.yield()
        #expect(warnings == [.routeChanged])

        // After captureEnded() -> observer is detached and no further warnings fire.
        session.captureEnded()
        clock.now = 105.0
        center.post(name: .AVAudioEngineConfigurationChange, object: engine)
        await Task.yield()
        #expect(warnings == [.routeChanged])
    }

    @Test func routeObserverCleansUpOnDeinitWithoutCaptureEnded() async throws {
        let center = NotificationCenter()
        let target = FakeInputDeviceTarget()
        let engine = AVAudioEngine()
        let clock = FakeClock(10.0)
        var warnings: [CaptureWarning] = []

        do {
            let session = YuwpDictationAudioSession(
                inputCatalog: FakeCatalog(devices: devices),
                inputSelection: .systemDefault,
                onWarning: { warnings.append($0) },
                makeDeviceTarget: { _ in target },
                notificationCenter: center,
                now: { clock.now }
            )
            try session.configure(engine)
            session.markEngineStarted()
        }

        clock.now = 15.0
        center.post(name: .AVAudioEngineConfigurationChange, object: engine)
        await Task.yield()
        #expect(warnings.isEmpty)
    }
}
