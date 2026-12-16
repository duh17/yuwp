import DictationCore
import Foundation

/// The semantic kind of a transcript update delivered to clients.
enum TranscriptUpdateKind: String, Sendable, Codable, Equatable {
    case partial = "partial"
    case segmentCommit = "segment_commit"
    case final = "final"

    /// Preview behavior: only final updates should force an immediate settle.
    /// Segment commits still go through the typewriter path so append-heavy
    /// speech feels continuous instead of jumping a whole sentence at once.
    var settlesPreviewImmediately: Bool {
        self == .final
    }

    /// Default target behavior: only final updates should commit/finish the target surface.
    var commitsTargetText: Bool {
        self == .final
    }
}

/// A client-facing transcript update.
///
/// `text` is always the full visible transcript. When available, the server may
/// also provide the explicit `committedText` / `activeText` split. Until then,
/// the client can derive a best-effort split from prior segment commits.
struct TranscriptUpdate: Sendable, Codable, Equatable {
    let kind: TranscriptUpdateKind
    let text: String
    let committedText: String?
    let activeText: String?

    init(
        kind: TranscriptUpdateKind,
        text: String,
        committedText: String? = nil,
        activeText: String? = nil
    ) {
        self.kind = kind
        self.text = text
        self.committedText = committedText
        self.activeText = activeText
    }
}

/// Yuwp's wire sends full snapshots (with an optional committed/active split), while
/// `DictationTake` holds longer-lived tracking and corrections. Each update replaces the
/// displayed snapshot, so clear the take's protected boundary before applying it as a
/// replacement; this keeps the committed/active split and text identical to the old
/// `TranscriptState` reducer.
extension DictationTake {
    mutating func apply(_ update: TranscriptUpdate) {
        let now = ContinuousClock().now
        switch update.kind {
        case .partial:
            let trimmedText = update.text.trimmingCharacters(in: .whitespacesAndNewlines)
            let split: (committed: String, active: String)
            if update.committedText != nil || update.activeText != nil {
                split = (
                    update.committedText?.trimmingCharacters(in: .whitespacesAndNewlines) ?? "",
                    update.activeText?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
                )
            } else if !committed.isEmpty {
                if trimmedText == committed {
                    split = (committed, "")
                } else {
                    let separator = committed + " "
                    if trimmedText.hasPrefix(separator) {
                        split = (
                            committed,
                            String(trimmedText.dropFirst(separator.count))
                        )
                    } else {
                        split = ("", trimmedText)
                    }
                }
            } else {
                split = ("", trimmedText)
            }
            let fullText = Self.joinedTranscriptText(split.committed, split.active)
            reset()
            apply(
                .replaceFinalTranscript(
                    fullText,
                    snap: false,
                    committedText: split.committed,
                    activeText: split.active
                ),
                at: now
            )

        case .segmentCommit, .final:
            let text = update.text.trimmingCharacters(in: .whitespacesAndNewlines)
            reset()
            apply(.replaceFinalTranscript(text, snap: true), at: now)
        }
    }

    /// Joins committed and active pieces the way Yuwp's wire has always done: one space
    /// between nonempty trimmed pieces. `DictationTextRules.join` matches this for spaced
    /// scripts; where the kit drops the space between CJK pieces, keep the wire's space.
    private static func joinedTranscriptText(_ committed: String, _ active: String) -> String {
        let trimmedActive = active.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmedActive.isEmpty { return committed }
        if committed.isEmpty { return trimmedActive }
        let wireJoin = committed + " " + trimmedActive
        let kitJoin = DictationTextRules.join(committed, active)
        return kitJoin == wireJoin ? kitJoin : wireJoin
    }
}
