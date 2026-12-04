import Foundation

enum ShortcutCommand: String, Sendable {
    case dictation
}

enum ShortcutPhase: Sendable, Equatable {
    case pressed
    case released
}

struct ShortcutEvent: Sendable, Equatable {
    let command: ShortcutCommand
    let phase: ShortcutPhase
    /// `CFAbsoluteTimeGetCurrent()` stamped in the C callback, before the main-actor hop.
    let timestamp: TimeInterval
}

enum DictationHotkeyInput: Sendable, Equatable {
    case pressed(at: TimeInterval)
    case released(at: TimeInterval)
    case escape
}

enum DictationHotkeyAction: Equatable {
    case start
    case stop
    case cancel
    case none
}

/// Maps shortcut presses, releases and Esc to dictation actions.
///
/// A press toggles. With hold-to-talk on, releasing the press that started the session
/// stops it too, but only after a hold of at least `KeyBindingTiming.holdThreshold`;
/// a quicker tap keeps listening until the next press.
struct DictationHotkeyBehavior: Equatable {
    /// Press time of the hold-to-talk press that started the current session, until its release.
    private var holdStartedAt: TimeInterval?

    mutating func handle(
        _ input: DictationHotkeyInput,
        isSessionActive: Bool,
        holdToTalk: Bool
    ) -> DictationHotkeyAction {
        switch input {
        case .pressed(let timestamp):
            if isSessionActive {
                // A press while the starting press is still held is a key repeat, not a tap.
                guard holdStartedAt == nil else { return .none }
                return .stop
            }
            holdStartedAt = holdToTalk ? timestamp : nil
            return .start

        case .released(let timestamp):
            guard let startedAt = holdStartedAt else { return .none }
            holdStartedAt = nil
            guard isSessionActive, timestamp - startedAt >= KeyBindingTiming.holdThreshold else { return .none }
            return .stop

        case .escape:
            holdStartedAt = nil
            return isSessionActive ? .cancel : .none
        }
    }

    mutating func sessionDidEnd() {
        holdStartedAt = nil
    }
}
