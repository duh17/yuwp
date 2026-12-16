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

/// Yuwp's wire sends full snapshots (with an optional committed/active split). Apply each
/// one as a replacement and let `DictationTake` keep its own protected prefix and snap
/// rules across updates; the take is reset only at take start and end.
extension DictationTake {
    mutating func apply(_ update: TranscriptUpdate) {
        let text = update.text.trimmingCharacters(in: .whitespacesAndNewlines)
        apply(
            .replaceFinalTranscript(
                text,
                snap: update.kind != .partial,
                committedText: update.committedText,
                activeText: update.activeText
            ),
            at: ContinuousClock().now
        )
    }
}
