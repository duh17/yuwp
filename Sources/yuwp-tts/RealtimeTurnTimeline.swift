import Foundation
import YuwpRealtimeSupport

/// Server VAD's Silero scorer, keeping where the last frame at or over `threshold` ends on the audio
/// timeline. Used under the session's lock.
final class VoicedFrameScorer: RealtimeVoiceActivityScoring {
    private let base: any RealtimeVoiceActivityScoring
    /// Where the frames of the next `score` call start.
    var firstSample = 0
    var threshold: Float = 0.5
    private(set) var lastVoicedEnd: Int?

    init(_ base: any RealtimeVoiceActivityScoring) {
        self.base = base
    }

    func score(frames: [Float]) -> [Float?] {
        let probabilities = base.score(frames: frames)
        if !probabilities.isEmpty, let last = probabilities.lastIndex(where: { ($0 ?? 0) >= threshold }) {
            lastVoicedEnd = firstSample + (last + 1) * frames.count / probabilities.count
        }
        return probabilities
    }
}

/// Stage times of one reply, on the wall clock, from the engine.
struct RealtimeReplyStages {
    var firstToken: Date?
    var thinkEnd: Date?
    var thinkTokens = 0
    var firstSpoken: Date?
    var firstSentence: Date?
    var ttsFirstByte: Date?
}

/// One user turn of a speech-to-speech socket on the wall clock, from its start of speech until the
/// next turn opens or the socket closes: everything that happens in between (the reply, a
/// delegation and Pi's answer, captions, backchannels, the barge-in that ends it) is this turn's.
/// `line` is the `turn-summary` log line: ms offsets from the true end of the user's speech.
struct RealtimeTurnTimeline {
    let index: Int
    let itemID: String
    /// What placed speech start and end: "atd" (its per-chunk voice tokens) or "silero" (its frames).
    let speechSource: String
    var speechStart: Date
    /// The end of the last voiced audio of the turn, on the socket's audio-arrival clock.
    var speechEnd: Date
    var committed: Date?
    /// What ended the turn: "atd" (`user_turn_end`), "timeout" (no voice for a while) or "vad".
    var endBy: String?
    /// The eager end of turn that began the latest draft.
    var atdEager: Date?
    var atdResumed: [Date] = []
    var draftsDiscarded = 0
    /// The response that answers the turn.
    var replyID: String?
    var replyWasDraft = false
    var stages = RealtimeReplyStages()
    var firstAudio: Date?
    /// When the reply's audio sent so far ends playing on the client (24 kHz from its first byte).
    var playoutEnd: Date?
    var delegateSent: Date?
    var toolOutput: Date?
    var piSays: Date?
    /// The first response the client asked for after `[Pi says]`.
    var piResponseID: String?
    var piFirstAudio: Date?
    var piPlayoutEnd: Date?
    var captionFirst: Date?
    /// The last caption update before the commit, and its text.
    var captionLastBeforeCommit: Date?
    var captionAtCommit = ""
    var captionCompleted: Date?
    var captionFinal: String?
    /// The next turn opened over the assistant.
    var bargeIn: Date?
    var backchannels = 0
    /// Responses cut short, and why: "barge_in" or "closed". Discarded drafts are `draftsDiscarded`.
    var cancelled: [String] = []

    init(index: Int, itemID: String, speechSource: String, speechStart: Date, speechEnd: Date) {
        self.index = index
        self.itemID = itemID
        self.speechSource = speechSource
        self.speechStart = speechStart
        self.speechEnd = speechEnd
    }

    var line: String {
        var fields: [String] = []
        func add(_ key: String, _ value: String) { fields.append("\"\(key)\":\(value)") }
        func add(_ key: String, _ date: Date?) {
            if let date { add(key, String(Int((date.timeIntervalSince(speechEnd) * 1_000).rounded()))) }
        }
        func add(_ key: String, text: String) {
            add(key + "_chars", String(text.count))
            add(key + "_words", String(text.split(whereSeparator: \.isWhitespace).count))
        }
        add("turn", String(index))
        add("speech", "\"\(speechSource)\"")
        add("speech_end_at", String(Int((speechEnd.timeIntervalSince1970 * 1_000).rounded())))
        add("speech_start", speechStart)
        add("atd_eager", atdEager)
        if !atdResumed.isEmpty {
            add("atd_resumed", "[" + atdResumed.map { String(Int(($0.timeIntervalSince(speechEnd) * 1_000).rounded())) }
                .joined(separator: ",") + "]")
        }
        add("atd_end", committed)
        if let endBy { add("end_by", "\"\(endBy)\"") }
        add("drafts_discarded", String(draftsDiscarded))
        if replyID != nil { add("draft", replyWasDraft ? "true" : "false") }
        add("first_token", stages.firstToken)
        add("think_end", stages.thinkEnd)
        if stages.firstToken != nil { add("think_tokens", String(stages.thinkTokens)) }
        add("first_spoken", stages.firstSpoken)
        add("first_sentence", stages.firstSentence)
        add("tts_first_byte", stages.ttsFirstByte)
        add("first_audio", firstAudio)
        add("playout_end", playoutEnd)
        add("delegate_sent", delegateSent)
        add("tool_output", toolOutput)
        add("pi_says_received", piSays)
        add("pi_first_audio", piFirstAudio)
        add("pi_playout_end", piPlayoutEnd)
        add("caption_first", captionFirst)
        add("caption_last_before_commit", captionLastBeforeCommit)
        add("caption_completed", captionCompleted)
        if captionFirst != nil || captionCompleted != nil { add("caption_commit", text: captionAtCommit) }
        if let captionFinal { add("caption_final", text: captionFinal) }
        add("barge_in", bargeIn)
        add("backchannels", String(backchannels))
        if !cancelled.isEmpty { add("cancelled", "[" + cancelled.map { "\"\($0)\"" }.joined(separator: ",") + "]") }
        return "turn-summary {" + fields.joined(separator: ",") + "}"
    }
}
