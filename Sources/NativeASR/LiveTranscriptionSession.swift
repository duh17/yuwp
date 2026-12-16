// The live role's surface: what the ASR server drives, independent of family.
//
// `StreamingSession` is Qwen3's incremental KV-reuse session; Cohere's
// `CohereKitLiveSession` drives CohereKit's window re-decode session. The server
// only needs these members, so it holds the protocol, never a concrete session.

import Foundation

/// One live dictation session. Not thread-safe: the server serializes calls
/// through its inference lock.
public protocol LiveTranscriptionSession: AnyObject, Sendable {
    func processChunk(_ audioChunk: [Float], speechHint: SpeechActivityHint?) -> ChunkResult
    /// The part of the transcript the model will not rewrite.
    func committedSegmentText() -> String
    /// The uncommitted tail shown after `committedSegmentText()`.
    func activeSegmentText() -> String
    /// Committed text plus the active tail: the full visible transcript.
    func finalText() -> String
    func finishOnStop(pendingAudio: [Float], speechHint: SpeechActivityHint?) -> StopFinishResult
    /// Finish with no pending audio: the same text `finishOnStop` would return.
    func finalize() -> String
    var processedChunkCount: Int { get }
    /// The committed words with their times, for a session whose model times
    /// them; empty otherwise.
    var committedWords: [LiveWord] { get }
}

extension LiveTranscriptionSession {
    public var committedWords: [LiveWord] { [] }
}

/// A committed live word and where it was spoken, in seconds from the session's start.
public struct LiveWord: Sendable, Equatable {
    public let word: String
    public let start: Double
    public let end: Double

    public init(word: String, start: Double, end: Double) {
        self.word = word
        self.start = start
        self.end = end
    }
}

/// A finished segment revised by a live pause pass. Offsets are Character offsets
/// into the session's displayed text after the step that produced it; the server
/// converts them to UTF-16 once, through `DictationRevision`.
public struct LivePausePass: Sendable, Equatable {
    public let liveText: String
    public let revisedText: String
    public let characterStart: Int
    public let characterSettledPrefix: Int
    public let durationMs: Double

    public init(
        liveText: String,
        revisedText: String,
        characterStart: Int,
        characterSettledPrefix: Int,
        durationMs: Double
    ) {
        self.liveText = liveText
        self.revisedText = revisedText
        self.characterStart = characterStart
        self.characterSettledPrefix = characterSettledPrefix
        self.durationMs = durationMs
    }
}

/// A server's batch role for one session. While `runsSeparateStopModel` is true,
/// the stop pass runs on a model other than the live model (a separate
/// `--batch-model`, or one the session chose): it runs on every take whatever its
/// length, and its usable text replaces the live text.
public protocol StopPassBatchRole: BatchASRTranscriber {
    var runsSeparateStopModel: Bool { get }
}

/// A model that can fill the live role, and its factory for one session.
/// Live models are also batch transcribers, so a server can reuse the loaded
/// weights for the stop-time final pass.
public protocol LiveASRModel: AnyObject, BatchASRTranscriber {
    /// - Parameter batchTranscriber: the server's batch role for the stop-time
    ///   final pass, or nil when that pass is off (`--disable-batch-retranscribe`).
    ///   Passing it keeps `--batch-model` honoured for every family.
    func makeLiveSession(
        config: StreamConfig,
        language: String?,
        vocabularyHints: [String],
        systemContext: String?,
        batchTranscriber: (any BatchASRTranscriber)?
    ) -> any LiveTranscriptionSession
}
