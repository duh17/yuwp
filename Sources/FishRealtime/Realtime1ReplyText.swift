import Foundation

/// Splits a streaming Thinker reply (the prompt opens `<think>`) into its reasoning and speakable
/// chunks of the spoken part after `</think>`, so speech can start at the first complete sentence.
///
/// Speech ends where a tool call or other markup starts: what comes before it is said at once (a
/// short "Let me check." before a hand-off), the markup and anything after it never are.
public struct Realtime1ReplyText: Sendable {
    public private(set) var text = ""
    private var emitted = 0
    private var blocked = false

    static let closeThink = "</think>"
    static let markers = ["<think", "</think", "<tool", "</tool", "<function", "</function", "<parameter", "</parameter", "<|"]
    static let sentenceEnds: Set<Character> = [".", "!", "?", "。", "！", "？", "\n"]

    public init() {}

    public var thinking: String {
        let body = text.range(of: Self.closeThink).map { String(text[..<$0.lowerBound]) } ?? text
        return body.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// The spoken part so far; nil while still reasoning.
    public var spoken: String? {
        guard let close = text.range(of: Self.closeThink) else { return nil }
        return String(text[close.upperBound...].drop(while: \.isWhitespace))
    }

    /// The spoken part has reached a tool call: a reply cut off from here still hands off.
    public var reachedToolCall: Bool {
        spoken?.contains(Self.openCall) == true
    }

    /// Every tool call the spoken part opened is complete.
    public var toolCallsClosed: Bool {
        guard let spoken else { return true }
        return spoken.components(separatedBy: Self.closeCall).count >= spoken.components(separatedBy: Self.openCall).count
    }

    static let openCall = "<tool_call>"
    static let closeCall = "</tool_call>"

    /// Takes the whole decoded reply so far; returns speakable chunks it completed.
    public mutating func update(_ decoded: String) -> [String] {
        text = decoded
        return take(final: false)
    }

    /// End of the reply: the unspoken rest, if any.
    public mutating func finish() -> [String] {
        take(final: true)
    }

    private mutating func take(final: Bool) -> [String] {
        guard !blocked, let spoken else { return [] }
        var speakable = Substring(spoken)
        var final = final
        if let markup = Self.markers.compactMap({ spoken.range(of: $0, options: .caseInsensitive)?.lowerBound }).min() {
            speakable = spoken[..<markup]
            blocked = true
            final = true
        }
        let remaining = speakable.dropFirst(emitted)
        var cut: Substring.Index?
        if final {
            cut = remaining.endIndex
        } else {
            // A sentence ends at a terminator followed by whitespace and then more text that is not
            // markup, so text that runs into a tool call is said whole once the markup starts.
            var index = remaining.startIndex
            while index < remaining.endIndex {
                let next = remaining.index(after: index)
                if Self.sentenceEnds.contains(remaining[index]),
                   let following = remaining[next...].firstIndex(where: { !$0.isWhitespace }),
                   following > next || remaining[index] == "\n",
                   remaining[following] != "<" {
                    cut = next
                }
                index = next
            }
        }
        guard let cut else { return [] }
        emitted += remaining.distance(from: remaining.startIndex, to: cut)
        let chunk = remaining[..<cut].trimmingCharacters(in: .whitespacesAndNewlines)
        return chunk.isEmpty ? [] : [chunk]
    }
}
