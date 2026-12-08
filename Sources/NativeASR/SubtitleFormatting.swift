import Foundation

public struct Subtitle: Equatable, Sendable, Codable {
    public let index: Int
    public let start: Double
    public let end: Double
    public let text: String

    public init(index: Int, start: Double, end: Double, text: String) {
        self.index = index
        self.start = start
        self.end = end
        self.text = text
    }
}

public enum SubtitleFormattingDefaults {
    public static let maxWordsPerLine = 8
    public static let maxDuration = 5.0
    public static let pauseThreshold = 0.5
    public static let compactScriptMaxUnitsPerSubtitle = 12
    public static let compactScriptPauseThreshold = 0.6
    public static let sentenceEndChars: Set<Character> = [".", "!", "?", "。", "！", "？"]
    public static let compactScriptSentenceEndChars: Set<Character> = [".", "!", "?", "。", "！", "？", "；", "：", "…"]
}

public protocol SubtitleStitchingStrategy: Sendable {
    var id: String { get }
    var maxUnitsPerSubtitle: Int { get }
    var maxDuration: Double { get }
    var pauseThreshold: Double { get }
    var sentenceEndChars: Set<Character> { get }
    func unitCount(for item: ForcedAlignItem) -> Int
}

public struct WordSubtitleStitchingStrategy: SubtitleStitchingStrategy {
    public let id = "word"
    public let maxUnitsPerSubtitle: Int
    public let maxDuration: Double
    public let pauseThreshold: Double
    public let sentenceEndChars: Set<Character>

    public init(
        maxUnitsPerSubtitle: Int = SubtitleFormattingDefaults.maxWordsPerLine,
        maxDuration: Double = SubtitleFormattingDefaults.maxDuration,
        pauseThreshold: Double = SubtitleFormattingDefaults.pauseThreshold,
        sentenceEndChars: Set<Character> = SubtitleFormattingDefaults.sentenceEndChars
    ) {
        self.maxUnitsPerSubtitle = maxUnitsPerSubtitle
        self.maxDuration = maxDuration
        self.pauseThreshold = pauseThreshold
        self.sentenceEndChars = sentenceEndChars
    }

    public func unitCount(for item: ForcedAlignItem) -> Int { 1 }
}

public struct CompactScriptSubtitleStitchingStrategy: SubtitleStitchingStrategy {
    public let id = "compact-script"
    public let maxUnitsPerSubtitle: Int
    public let maxDuration: Double
    public let pauseThreshold: Double
    public let sentenceEndChars: Set<Character>

    public init(
        maxUnitsPerSubtitle: Int = SubtitleFormattingDefaults.compactScriptMaxUnitsPerSubtitle,
        maxDuration: Double = SubtitleFormattingDefaults.maxDuration,
        pauseThreshold: Double = SubtitleFormattingDefaults.compactScriptPauseThreshold,
        sentenceEndChars: Set<Character> = SubtitleFormattingDefaults.compactScriptSentenceEndChars
    ) {
        self.maxUnitsPerSubtitle = maxUnitsPerSubtitle
        self.maxDuration = maxDuration
        self.pauseThreshold = pauseThreshold
        self.sentenceEndChars = sentenceEndChars
    }

    public func unitCount(for item: ForcedAlignItem) -> Int { 1 }
}

public struct SubtitleStitchingRegistry: Sendable {
    public let fallbackStrategy: any SubtitleStitchingStrategy
    public let exactStrategies: [String: any SubtitleStitchingStrategy]

    public init(
        fallbackStrategy: any SubtitleStitchingStrategy = WordSubtitleStitchingStrategy(),
        exactStrategies: [String: any SubtitleStitchingStrategy] = [
            "zh": CompactScriptSubtitleStitchingStrategy(),
            "yue": CompactScriptSubtitleStitchingStrategy(),
            "ja": CompactScriptSubtitleStitchingStrategy(),
        ]
    ) {
        self.fallbackStrategy = fallbackStrategy
        self.exactStrategies = exactStrategies
    }

    public func strategy(for language: String?) -> any SubtitleStitchingStrategy {
        guard let normalized = normalizeLanguageCode(language)?.lowercased() else {
            return fallbackStrategy
        }
        return exactStrategies[normalized] ?? fallbackStrategy
    }

    public static let `default` = SubtitleStitchingRegistry()
}

public struct SubtitleJSONSegment: Sendable, Codable {
    public let start: Double
    public let end: Double
    public let text: String

    public init(start: Double, end: Double, text: String) {
        self.start = start
        self.end = end
        self.text = text
    }
}

public struct SubtitleDebugPayload: Sendable, Codable {
    public let text: String
    public let language: String?
    public let duration: Double
    public let segments: [SubtitleJSONSegment]?
    public let debug: BatchSubtitleDebug?
    public let processingTime: Double?
    public let rtf: Double?
    public let speedMultiplier: Double?

    public init(
        text: String,
        language: String?,
        duration: Double,
        segments: [SubtitleJSONSegment]? = nil,
        debug: BatchSubtitleDebug? = nil,
        processingTime: Double? = nil,
        rtf: Double? = nil,
        speedMultiplier: Double? = nil
    ) {
        self.text = text
        self.language = language
        self.duration = duration
        self.segments = segments
        self.debug = debug
        self.processingTime = processingTime
        self.rtf = rtf
        self.speedMultiplier = speedMultiplier
    }
}

public func groupSubtitles(
    _ items: [ForcedAlignItem],
    language: String?,
    registry: SubtitleStitchingRegistry = .default
) -> [Subtitle] {
    groupSubtitles(items, strategy: registry.strategy(for: language))
}

public func groupSubtitles(
    _ items: [ForcedAlignItem],
    maxWordsPerLine: Int = SubtitleFormattingDefaults.maxWordsPerLine,
    maxDuration: Double = SubtitleFormattingDefaults.maxDuration,
    pauseThreshold: Double = SubtitleFormattingDefaults.pauseThreshold,
    sentenceEndChars: Set<Character> = SubtitleFormattingDefaults.sentenceEndChars
) -> [Subtitle] {
    groupSubtitles(
        items,
        strategy: WordSubtitleStitchingStrategy(
            maxUnitsPerSubtitle: maxWordsPerLine,
            maxDuration: maxDuration,
            pauseThreshold: pauseThreshold,
            sentenceEndChars: sentenceEndChars
        )
    )
}

public func groupSubtitles(
    _ items: [ForcedAlignItem],
    strategy: any SubtitleStitchingStrategy
) -> [Subtitle] {
    subtitleCues(attachUntimedItems(items), strategy: strategy).enumerated().map { index, cue in
        cueSubtitle(cue, index: index + 1)
    }
}

/// Timed words cut into cues by `strategy`; every cue is a non-empty run of `words`.
private func subtitleCues(
    _ words: [ForcedAlignItem],
    strategy: any SubtitleStitchingStrategy
) -> [ArraySlice<ForcedAlignItem>] {
    var cues: [ArraySlice<ForcedAlignItem>] = []
    var cueStart = 0
    var units = 0
    for (index, item) in words.enumerated() {
        units += max(1, strategy.unitCount(for: item))

        let duration = item.endTime - words[cueStart].startTime
        let atUnitLimit = units >= strategy.maxUnitsPerSubtitle
        let atDurationLimit = duration >= strategy.maxDuration
        let atSentenceEnd = item.text.last.map { strategy.sentenceEndChars.contains($0) } ?? false
        let hasPause = index + 1 < words.count && (words[index + 1].startTime - item.endTime) >= strategy.pauseThreshold

        if atUnitLimit || atDurationLimit || atSentenceEnd || hasPause {
            cues.append(words[cueStart ... index])
            cueStart = index + 1
            units = 0
        }
    }
    if cueStart < words.count { cues.append(words[cueStart...]) }
    return cues
}

private func cueSubtitle(_ cue: ArraySlice<ForcedAlignItem>, index: Int) -> Subtitle {
    Subtitle(index: index, start: cue[cue.startIndex].startTime, end: cue[cue.endIndex - 1].endTime,
             text: AlignedTextRenderer.render(tokens: cue.map(\.text)))
}

/// Zero-duration model tokens have no acoustic span. Attach their text to the
/// nearer timed token before grouping so they cannot extend a cue's bounds.
/// Without any timed token, keep the words in the transcript/debug only.
private func attachUntimedItems(_ items: [ForcedAlignItem]) -> [ForcedAlignItem] {
    let anchors = items.indices.filter { index in
        let item = items[index]
        return item.startTime.isFinite && item.endTime.isFinite
            && item.endTime - item.startTime >= 0.001
    }
    guard !anchors.isEmpty else { return [] }

    var words = [[String]](repeating: [], count: anchors.count)
    var next = 0
    for (index, item) in items.enumerated() {
        while next < anchors.count && anchors[next] < index { next += 1 }
        if next < anchors.count && anchors[next] == index {
            words[next].append(item.text)
            continue
        }
        let before = next > 0 ? next - 1 : nil
        let after = next < anchors.count ? next : nil
        let target: Int
        if let before, let after {
            let left = items[anchors[before]]
            let right = items[anchors[after]]
            let leftGap = item.startTime.isFinite ? max(0, item.startTime - left.endTime) : Double(index - anchors[before])
            let rightGap = item.endTime.isFinite ? max(0, right.startTime - item.endTime) : Double(anchors[after] - index)
            target = leftGap <= rightGap ? before : after
        } else {
            target = before ?? after ?? 0
        }
        words[target].append(item.text)
    }
    return anchors.enumerated().map { anchor, originalIndex in
        let item = items[originalIndex]
        return ForcedAlignItem(text: AlignedTextRenderer.render(tokens: words[anchor]),
                               startTime: item.startTime, endTime: item.endTime,
                               alignText: words[anchor].count == 1 ? item.alignText : nil)
    }
}

public func subtitleItems(from debug: BatchSubtitleDebug) -> [ForcedAlignItem] {
    debug.chunks.flatMap { chunk in
        chunk.items.map { item in
            ForcedAlignItem(text: item.text, startTime: item.start, endTime: item.end, alignText: item.alignText)
        }
    }
}

public func restitchSubtitles(
    from payload: SubtitleDebugPayload,
    language: String? = nil,
    registry: SubtitleStitchingRegistry = .default
) -> [Subtitle] {
    guard let debug = payload.debug else {
        return (payload.segments ?? []).enumerated().map { index, segment in
            Subtitle(index: index + 1, start: segment.start, end: segment.end, text: segment.text)
        }
    }
    return groupSubtitles(subtitleItems(from: debug), language: language ?? payload.language, registry: registry)
}

private func milliseconds(_ seconds: Double) -> Int {
    max(0, Int((seconds * 1000).rounded()))
}

private func formatTime(_ seconds: Double, separator: String = ",") -> String {
    formatTime(milliseconds: milliseconds(seconds), separator: separator)
}

private func formatTime(milliseconds totalMs: Int, separator: String) -> String {
    let ms = totalMs % 1000
    let s = (totalMs / 1000) % 60
    let m = (totalMs / 60000) % 60
    let h = totalMs / 3600000
    return String(format: "%02d:%02d:%02d%@%03d", h, m, s, separator, ms)
}

private func formatLRCTime(_ seconds: Double) -> String {
    let totalCentiseconds = max(0, Int((seconds * 100).rounded()))
    let centiseconds = totalCentiseconds % 100
    let totalSeconds = totalCentiseconds / 100
    let secondsPart = totalSeconds % 60
    let minutesPart = totalSeconds / 60
    return String(format: "%02d:%02d.%02d", minutesPart, secondsPart, centiseconds)
}

public func formatSRT(_ subtitles: [Subtitle]) -> String {
    subtitles.map { sub in
        "\(sub.index)\n\(formatTime(sub.start)) --> \(formatTime(sub.end))\n\(sub.text)"
    }.joined(separator: "\n\n")
}

public func formatVTT(_ subtitles: [Subtitle]) -> String {
    "WEBVTT\n\n" + subtitles.map { sub in
        "\(formatTime(sub.start, separator: ".")) --> \(formatTime(sub.end, separator: "."))\n\(sub.text)"
    }.joined(separator: "\n\n")
}

/// WebVTT for word-by-word (karaoke) highlighting: the cues `formatVTT` shows, with
/// an inline `<hh:mm:ss.ttt>` timestamp before each word after the first. In Chinese
/// and Japanese a token of several characters is split per character and its time
/// shared out evenly (`splitPerCharacter`); a NOTE block says so when that happened.
public func formatKaraokeVTT(
    _ items: [ForcedAlignItem],
    language: String?,
    registry: SubtitleStitchingRegistry = .default
) -> String {
    let perCharacter = timesCharacters(language)
    var interpolated = false
    let cues = subtitleCues(attachUntimedItems(items), strategy: registry.strategy(for: language)).map { cue in
        let start = milliseconds(cue[cue.startIndex].startTime)
        let end = milliseconds(cue[cue.endIndex - 1].endTime)
        var text = ""
        var previous: String?
        var lastTag = start
        for word in cue {
            let pieces = perCharacter ? splitPerCharacter(word) : [word]
            if pieces.count > 1 { interpolated = true }
            for piece in pieces {
                let pieceText = piece.text.trimmingCharacters(in: .whitespacesAndNewlines)
                guard !pieceText.isEmpty else { continue }
                if let previous {
                    text += AlignedTextRenderer.separator(between: previous, and: pieceText)
                    // WebVTT wants each timestamp after the cue start and the one
                    // before it, and before the cue end; a word that would break
                    // that shares the previous word's highlight.
                    let tag = milliseconds(piece.startTime)
                    if tag > lastTag, tag < end {
                        text += "<\(formatTime(milliseconds: tag, separator: "."))>"
                        lastTag = tag
                    }
                }
                text += escapedCueText(pieceText)
                previous = pieceText
            }
        }
        return "\(formatTime(milliseconds: start, separator: ".")) --> \(formatTime(milliseconds: end, separator: "."))\n\(text)"
    }
    let note = interpolated
        ? "NOTE\nTimes inside multi-character tokens are interpolated evenly per character.\n\n"
        : ""
    return "WEBVTT\n\n" + note + cues.joined(separator: "\n\n")
}

/// A Chinese or Japanese token of several characters as one piece per character,
/// the token's time shared out evenly. Punctuation and other non-CJK characters
/// stay with the character before them (leading ones with the first). A token
/// with fewer than two CJK characters, or with whitespace, comes back whole.
public func splitPerCharacter(_ item: ForcedAlignItem) -> [ForcedAlignItem] {
    let text = item.text.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !text.contains(where: \.isWhitespace) else { return [item] }
    var pieces: [String] = []
    var leading = ""
    for character in text {
        if ScriptClassifier.isCompactScript(character), !character.isPunctuation {
            pieces.append(leading + String(character))
            leading = ""
        } else if pieces.isEmpty {
            leading.append(character)
        } else {
            pieces[pieces.count - 1].append(character)
        }
    }
    guard pieces.count > 1 else { return [item] }
    let duration = item.endTime - item.startTime
    let count = Double(pieces.count)
    return pieces.enumerated().map { index, piece in
        ForcedAlignItem(
            text: piece,
            startTime: item.startTime + duration * Double(index) / count,
            endTime: index == pieces.count - 1 ? item.endTime : item.startTime + duration * Double(index + 1) / count
        )
    }
}

/// Chinese (and Cantonese) and Japanese karaoke highlights each character.
private func timesCharacters(_ language: String?) -> Bool {
    guard let code = normalizeLanguageCode(language)?.lowercased() else { return false }
    let primary = code.split(separator: "-").first.map(String.init) ?? code
    return ["ja", "zh", "yue"].contains(primary)
}

private func escapedCueText(_ text: String) -> String {
    text.replacingOccurrences(of: "&", with: "&amp;")
        .replacingOccurrences(of: "<", with: "&lt;")
        .replacingOccurrences(of: ">", with: "&gt;")
}

public func formatLRC(_ subtitles: [Subtitle]) -> String {
    subtitles.map { sub in
        "[\(formatLRCTime(sub.start))]\(sub.text)"
    }.joined(separator: "\n")
}

public func normalizeLanguageCode(_ language: String?) -> String? {
    guard let language else { return nil }
    let trimmed = language.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !trimmed.isEmpty else { return nil }

    let normalized = trimmed
        .replacingOccurrences(of: "_", with: "-")
        .lowercased()

    let aliases: [String: String] = [
        "auto": "auto",
        "english": "en",
        "chinese": "zh",
        "mandarin": "zh",
        "cantonese": "yue",
        "japanese": "ja",
        "korean": "ko",
        "french": "fr",
        "german": "de",
        "greek": "el",
        "spanish": "es",
        "portuguese": "pt",
        "russian": "ru",
        "arabic": "ar",
        "hindi": "hi",
        "thai": "th",
        "vietnamese": "vi",
        "indonesian": "id",
        "malay": "ms",
        "turkish": "tr",
        "italian": "it",
        "dutch": "nl",
        "polish": "pl",
        "ukrainian": "uk",
    ]
    if let alias = aliases[normalized] { return alias }

    let parts = normalized.split(separator: "-", omittingEmptySubsequences: true)
    guard let first = parts.first,
          (2...3).contains(first.count),
          first.allSatisfy(\.isLetter)
    else {
        return normalized
    }

    var output = [String(first)]
    for part in parts.dropFirst() {
        let piece = String(part)
        if piece.count == 2, piece.allSatisfy(\.isLetter) {
            output.append(piece.uppercased())
        } else {
            output.append(piece.lowercased())
        }
    }
    return output.joined(separator: "-")
}

/// OpenAI's `verbose_json` transcription. `segments` are the subtitle cues and
/// `words` the timed words they are cut from, each token as the model timed it.
/// OpenAI's decoder statistics (`seek`, `tokens`, `avg_logprob`, ...) have no
/// counterpart here and are left out.
public func formatVerboseJSON(
    transcript: String,
    language: String,
    duration: Double,
    items: [ForcedAlignItem],
    segments: Bool,
    words: Bool,
    registry: SubtitleStitchingRegistry = .default
) -> Data {
    let timedWords = attachUntimedItems(items)
    var payload: [String: Any] = [
        "task": "transcribe",
        "language": normalizeLanguageCode(language) ?? language,
        "duration": duration,
        "text": transcript,
    ]
    if segments {
        payload["segments"] = subtitleCues(timedWords, strategy: registry.strategy(for: language))
            .enumerated().map { index, cue -> [String: Any] in
                let subtitle = cueSubtitle(cue, index: index)
                return ["id": subtitle.index, "start": subtitle.start, "end": subtitle.end, "text": subtitle.text]
            }
    }
    if words {
        payload["words"] = timedWords.map { ["word": $0.text, "start": $0.startTime, "end": $0.endTime] }
    }
    return (try? JSONSerialization.data(withJSONObject: payload)) ?? Data("{}".utf8)
}

public func formatSubtitleJSON(
    transcript: String,
    language: String,
    duration: Double,
    subtitles: [Subtitle],
    debug: BatchSubtitleDebug? = nil
) -> Data {
    let segments: [[String: Any]] = subtitles.map { sub in
        ["start": sub.start, "end": sub.end, "text": sub.text]
    }
    var payload: [String: Any] = [
        "text": transcript,
        "language": normalizeLanguageCode(language) ?? language,
        "duration": duration,
        "segments": segments,
    ]
    if let debug, let debugData = try? JSONEncoder().encode(debug), let debugJSON = try? JSONSerialization.jsonObject(with: debugData) {
        payload["debug"] = debugJSON
    }
    return (try? JSONSerialization.data(withJSONObject: payload)) ?? Data("{}".utf8)
}
