import Testing
@testable import Yuwp

@Suite("Dictation hotkey behavior")
struct DictationHotkeyBehaviorTests {
    @Test(arguments: [false, true])
    func tapStartsAndNextTapStops(holdToTalk: Bool) {
        var behavior = DictationHotkeyBehavior()

        #expect(behavior.handle(.pressed(at: 10), isSessionActive: false, holdToTalk: holdToTalk) == .start)
        #expect(behavior.handle(.released(at: 10.1), isSessionActive: true, holdToTalk: holdToTalk) == .none)
        #expect(behavior.handle(.pressed(at: 12), isSessionActive: true, holdToTalk: holdToTalk) == .stop)
        #expect(behavior.handle(.released(at: 12.1), isSessionActive: false, holdToTalk: holdToTalk) == .none)
    }

    @Test(arguments: [(0.39, DictationHotkeyAction.none), (0.40, .stop), (3.0, .stop)])
    func holdReleaseStopsAtThreshold(heldFor: Double, expected: DictationHotkeyAction) {
        var behavior = DictationHotkeyBehavior()

        #expect(behavior.handle(.pressed(at: 0), isSessionActive: false, holdToTalk: true) == .start)
        #expect(behavior.handle(.released(at: heldFor), isSessionActive: true, holdToTalk: true) == expected)
    }

    @Test func shortHoldKeepsListeningUntilNextPress() {
        var behavior = DictationHotkeyBehavior()

        _ = behavior.handle(.pressed(at: 0), isSessionActive: false, holdToTalk: true)
        #expect(behavior.handle(.released(at: 0.3), isSessionActive: true, holdToTalk: true) == .none)
        // The next long press stops on press, and its release does nothing more.
        #expect(behavior.handle(.pressed(at: 5), isSessionActive: true, holdToTalk: true) == .stop)
        #expect(behavior.handle(.released(at: 6), isSessionActive: false, holdToTalk: true) == .none)
    }

    @Test func toggleModeIgnoresReleaseAfterLongHold() {
        var behavior = DictationHotkeyBehavior()

        _ = behavior.handle(.pressed(at: 0), isSessionActive: false, holdToTalk: false)
        #expect(behavior.handle(.released(at: 2), isSessionActive: true, holdToTalk: false) == .none)
    }

    @Test func releaseAfterRefusedStartDoesNothing() {
        var behavior = DictationHotkeyBehavior()

        // Start refused (permission, model loading): the session never became active.
        _ = behavior.handle(.pressed(at: 0), isSessionActive: false, holdToTalk: true)
        #expect(behavior.handle(.released(at: 1), isSessionActive: false, holdToTalk: true) == .none)
        #expect(behavior.handle(.pressed(at: 2), isSessionActive: false, holdToTalk: true) == .start)
    }

    @Test func releaseAfterSessionEndedByEnterDoesNothing() {
        var behavior = DictationHotkeyBehavior()

        _ = behavior.handle(.pressed(at: 0), isSessionActive: false, holdToTalk: true)
        behavior.sessionDidEnd() // Enter, max duration or a dead mic stopped it while held.
        #expect(behavior.handle(.released(at: 1), isSessionActive: false, holdToTalk: true) == .none)
        #expect(behavior.handle(.pressed(at: 2), isSessionActive: false, holdToTalk: true) == .start)
    }

    @Test func escapeCancelsWhileHeldAndReleaseDoesNothing() {
        var behavior = DictationHotkeyBehavior()

        _ = behavior.handle(.pressed(at: 0), isSessionActive: false, holdToTalk: true)
        #expect(behavior.handle(.escape, isSessionActive: true, holdToTalk: true) == .cancel)
        #expect(behavior.handle(.released(at: 1), isSessionActive: false, holdToTalk: true) == .none)
    }

    @Test(arguments: [false, true])
    func escapeWhenIdleDoesNothing(holdToTalk: Bool) {
        var behavior = DictationHotkeyBehavior()

        #expect(behavior.handle(.escape, isSessionActive: false, holdToTalk: holdToTalk) == .none)
    }

    @Test func repeatedPressWhileHoldingIsIgnored() {
        var behavior = DictationHotkeyBehavior()

        _ = behavior.handle(.pressed(at: 0), isSessionActive: false, holdToTalk: true)
        #expect(behavior.handle(.pressed(at: 0.5), isSessionActive: true, holdToTalk: true) == .none)
        #expect(behavior.handle(.pressed(at: 0.6), isSessionActive: true, holdToTalk: true) == .none)
        #expect(behavior.handle(.released(at: 1), isSessionActive: true, holdToTalk: true) == .stop)
    }
}
