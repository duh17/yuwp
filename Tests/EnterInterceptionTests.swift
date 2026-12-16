import CoreGraphics
import Foundation
import Testing
@testable import Yuwp

/// Tests for Enter and Esc interception during dictation.
///
/// The event tap callback is called directly with synthetic key events; creating
/// events needs no permission. Serialized because `sessionActive` is process-global.
@Suite("Enter and Esc interception during dictation", .serialized)
struct EnterInterceptionTests {

    // MARK: - Event tap callback

    /// True when the tap swallows the key-down for `keyCode`.
    @MainActor
    private func tapSwallows(keyCode: CGKeyCode, flags: CGEventFlags = [], sessionActive: Bool) throws -> Bool {
        HotkeyManager.sessionActive = sessionActive
        defer { HotkeyManager.sessionActive = false }
        let event = try #require(CGEvent(keyboardEventSource: nil, virtualKey: keyCode, keyDown: true))
        event.flags = flags
        let proxy = try #require(OpaquePointer(bitPattern: 1))
        guard let passed = HotkeyManager.eventTapCallback(proxy, .keyDown, event, nil) else { return true }
        passed.release()
        return false
    }

    @Test(arguments: [CGKeyCode(53), 36, 76]) // Esc, Return, keypad Enter
    @MainActor
    func sessionKeysAreSwallowedOnlyWhileListening(keyCode: CGKeyCode) throws {
        #expect(try tapSwallows(keyCode: keyCode, sessionActive: true))
        #expect(try !tapSwallows(keyCode: keyCode, sessionActive: false))
    }

    @Test(arguments: [CGEventFlags.maskCommand, .maskAlternate, .maskControl])
    @MainActor
    func modifiedEscPassesThroughWhileListening(modifier: CGEventFlags) throws {
        #expect(try !tapSwallows(keyCode: 53, flags: modifier, sessionActive: true))
    }

    @Test @MainActor func shiftEscIsSwallowedWhileListening() throws {
        #expect(try tapSwallows(keyCode: 53, flags: .maskShift, sessionActive: true))
    }

    @Test @MainActor func otherKeysPassThroughWhileListening() throws {
        #expect(try !tapSwallows(keyCode: 0, sessionActive: true)) // A
    }

    // MARK: - onEnterDuringSession callback

    @Test @MainActor func onEnterDuringSessionCallbackFires() {
        final class Counter: @unchecked Sendable { var n = 0 }
        let manager = HotkeyManager()
        let c = Counter()
        manager.onEnterDuringSession = { c.n += 1 }

        // Simulate the callback firing (as it would from the CGEvent tap)
        manager.onEnterDuringSession?()

        #expect(c.n == 1)
    }

    @Test @MainActor func onEnterDuringSessionCanBeRewired() {
        final class Counter: @unchecked Sendable { var n = 0 }
        let manager = HotkeyManager()
        let c = Counter()

        manager.onEnterDuringSession = { c.n += 1 }
        manager.onEnterDuringSession?()
        #expect(c.n == 1)

        manager.onEnterDuringSession = { c.n += 10 }
        manager.onEnterDuringSession?()
        #expect(c.n == 11)
    }

    // MARK: - Enter interception + replay flow (via DictationSession + mocks)

    /// Verifies the complete Enter-intercept sequence:
    /// Enter fires → pendingEnter flag is set → session stops → on .finished,
    /// Enter would be replayed (we verify the flag is consumed).
    ///
    /// We simulate this with a small coordinator that mirrors AppDelegate's logic.
    @Test @MainActor func enterInterceptStopsSessionAndSetsFlag() async {
        let stt = MockSttSession()
        let audio = MockAudioCapture()
        let injector = MockTextInjector()

        let session = DictationSession(
            sttSession: stt,
            textInjector: injector,
            audioCapture: audio
        )

        var pendingEnter = false
        var finishedFired = false
        var enterReplayedAfterFinish = false

        session.onEvent = { event in
            if case .finished = event {
                finishedFired = true
                if pendingEnter {
                    pendingEnter = false
                    enterReplayedAfterFinish = true
                }
            }
        }

        // Start dictation
        await session.start()
        #expect(session.isActive)

        // Simulate Enter pressed during session (what HotkeyManager fires)
        pendingEnter = true
        _ = await session.stop()
        #expect(!session.isActive)

        // Final arrives after stop (batch correction completes)
        stt.simulateFinal("hello world")
        await Task.yield()

        #expect(finishedFired)
        #expect(enterReplayedAfterFinish, "Enter should be replayed once .finished fires")
        #expect(!pendingEnter, "Flag should be consumed")
    }

    @Test @MainActor func enterBeforeAnySpeechStillReplays() async {
        // Edge case: user presses Enter immediately, no partials yet.
        let stt = MockSttSession()
        let audio = MockAudioCapture()
        let injector = MockTextInjector()

        let session = DictationSession(
            sttSession: stt,
            textInjector: injector,
            audioCapture: audio
        )

        var pendingEnter = false
        var enterReplayedAfterFinish = false

        session.onEvent = { event in
            if case .finished = event, pendingEnter {
                pendingEnter = false
                enterReplayedAfterFinish = true
            }
        }

        await session.start()

        // Enter immediately, no audio, no partials
        pendingEnter = true
        _ = await session.stop()

        stt.simulateFinal("")
        await Task.yield()

        #expect(enterReplayedAfterFinish)
    }

    @Test @MainActor func normalStopWithoutEnterDoesNotReplay() async {
        let stt = MockSttSession()
        let audio = MockAudioCapture()
        let injector = MockTextInjector()

        let session = DictationSession(
            sttSession: stt,
            textInjector: injector,
            audioCapture: audio
        )

        var pendingEnter = false  // NOT set — normal hotkey stop
        var enterReplayed = false

        session.onEvent = { event in
            if case .finished = event, pendingEnter {
                pendingEnter = false
                enterReplayed = true
            }
        }

        await session.start()
        _ = await session.stop()

        stt.simulateFinal("hello")
        await Task.yield()

        #expect(!enterReplayed, "Enter should NOT be replayed on a normal stop")
    }
}
