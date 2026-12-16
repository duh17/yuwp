import AVFoundation
import CoreAudio
import DictationAudio
import DictationCore
import Testing
@testable import Yuwp

@Suite("Yuwp dictation audio session")
@MainActor
struct YuwpDictationAudioSessionTests {
    private struct FakeCatalog: AudioInputCatalog {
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
}
