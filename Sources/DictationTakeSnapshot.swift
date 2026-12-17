import DictationCore
import Foundation

/// Yuwp's ASR stream sends full snapshots (with an optional committed/active split). Apply each
/// one, trimmed, as a replacement and let `DictationTake` keep its own protected prefix and snap
/// rules across updates; the take is reset only at take start and end.
extension DictationTake {
    mutating func applySnapshot(
        _ text: String,
        snap: Bool,
        committedText: String? = nil,
        activeText: String? = nil
    ) {
        apply(
            .replaceFinalTranscript(
                text.trimmingCharacters(in: .whitespacesAndNewlines),
                snap: snap,
                committedText: committedText,
                activeText: activeText
            ),
            at: ContinuousClock().now
        )
    }
}
