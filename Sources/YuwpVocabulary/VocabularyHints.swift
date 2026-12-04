import Foundation

/// Caps shared by stream `contextual_strings`, Yuwp's dictionary file and the merged hint list.
public enum VocabularyHintLimits {
    public static let maxPhraseCount = 100
    public static let maxPhraseUTF8ByteCount = 256
    public static let maxAggregateUTF8ByteCount = 8192
}

/// Shared wire blank policy for vocabulary phrases.
/// Unicode White_Space plus U+200B and U+FEFF. Not Foundation `whitespacesAndNewlines`.
public enum ASRContextualText: Sendable {
    public static func isBlankScalar(_ scalar: Unicode.Scalar) -> Bool {
        if scalar.properties.isWhitespace { return true }
        switch scalar.value {
        case 0x200B, 0xFEFF:
            return true
        default:
            return false
        }
    }

    public static func isBlankPhrase(_ text: String) -> Bool {
        text.unicodeScalars.allSatisfy(isBlankScalar)
    }
}

public enum VocabularyPhraseError: Error, Equatable, Sendable {
    case emptyOrWhitespace
    case controlCharacters
    case tooLong
}

public enum VocabularyHints {
    /// One phrase against the `contextual_strings` rules, on the raw string.
    public static func validate(_ phrase: String) -> VocabularyPhraseError? {
        if phrase.unicodeScalars.contains(where: { $0.properties.generalCategory == .control }) {
            return .controlCharacters
        }
        if phrase.utf8.count > VocabularyHintLimits.maxPhraseUTF8ByteCount { return .tooLong }
        if ASRContextualText.isBlankPhrase(phrase) { return .emptyOrWhitespace }
        return nil
    }

    /// Duplicate key: phrases that differ only in case are the same hint.
    public static func duplicateKey(_ phrase: String) -> String {
        phrase.lowercased()
    }

    /// Joins hint lists in priority order. Drops invalid phrases and case-insensitive repeats
    /// (the first spelling wins), skips a phrase that would pass the byte cap, and stops at the
    /// phrase cap, so earlier lists win when trimming. `dropped` counts every phrase left out.
    public static func merge(_ lists: [String]...) -> (phrases: [String], dropped: Int) {
        var kept: [String] = []
        var seen = Set<String>()
        var aggregate = 0
        var dropped = 0
        for phrase in lists.joined() {
            guard validate(phrase) == nil else {
                dropped += 1
                continue
            }
            let key = duplicateKey(phrase)
            guard !seen.contains(key) else { continue }
            guard kept.count < VocabularyHintLimits.maxPhraseCount,
                  aggregate + phrase.utf8.count <= VocabularyHintLimits.maxAggregateUTF8ByteCount
            else {
                dropped += 1
                continue
            }
            seen.insert(key)
            kept.append(phrase)
            aggregate += phrase.utf8.count
        }
        return (kept, dropped)
    }
}

/// Where Yuwp's own dictionary and Oppi's saved dictation dictionary live.
public enum VocabularyFiles {
    /// `YUWP_DICTIONARY_PATH`, else `~/Library/Application Support/Yuwp/dictionary.json`.
    public static func yuwpDictionaryURL(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> URL {
        if let override = nonEmpty(environment["YUWP_DICTIONARY_PATH"]) {
            return URL(fileURLWithPath: (override as NSString).expandingTildeInPath)
        }
        return home(environment)
            .appendingPathComponent("Library/Application Support/Yuwp/dictionary.json")
    }

    /// Oppi's saved dictionary under `OPPI_DATA_DIR`, else `~/.config/oppi`.
    public static func oppiDictionaryURL(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> URL {
        let root = nonEmpty(environment["OPPI_DATA_DIR"]).map { URL(fileURLWithPath: $0, isDirectory: true) }
            ?? home(environment).appendingPathComponent(".config/oppi", isDirectory: true)
        return root.appendingPathComponent("settings/dictation-dictionary.json")
    }

    /// The global phrases of Oppi's dictionary, trimmed; nil when the file is missing or unreadable.
    public static func oppiPhrases(at url: URL) -> [String]? {
        guard let data = FileManager.default.contents(atPath: url.path) else { return nil }
        return (try? JSONDecoder().decode(OppiRecord.self, from: data))?.global.phrases
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
    }

    private static func nonEmpty(_ value: String?) -> String? {
        guard let trimmed = value?.trimmingCharacters(in: .whitespacesAndNewlines), !trimmed.isEmpty else {
            return nil
        }
        return trimmed
    }

    private static func home(_ environment: [String: String]) -> URL {
        nonEmpty(environment["HOME"]).map { URL(fileURLWithPath: $0, isDirectory: true) }
            ?? FileManager.default.homeDirectoryForCurrentUser
    }

    private struct OppiRecord: Decodable {
        var global: List
        struct List: Decodable {
            var phrases: [String]
        }
    }
}

/// The effective dictionary hints: Yuwp's file, then Oppi's global list, merged and capped.
/// Re-reads a file only when its modification date or size changes.
public final class VocabularyHintSource: @unchecked Sendable {
    public let yuwpURL: URL
    public let oppiURL: URL
    private let log: @Sendable (String) -> Void
    private let lock = NSLock()
    private var stamps: [FileStamp?] = []
    private var cached: [String] = []

    public init(yuwpURL: URL, oppiURL: URL, log: @escaping @Sendable (String) -> Void = { _ in }) {
        self.yuwpURL = yuwpURL
        self.oppiURL = oppiURL
        self.log = log
    }

    public convenience init(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        log: @escaping @Sendable (String) -> Void = { _ in }
    ) {
        self.init(
            yuwpURL: VocabularyFiles.yuwpDictionaryURL(environment: environment),
            oppiURL: VocabularyFiles.oppiDictionaryURL(environment: environment),
            log: log
        )
    }

    public func phrases() -> [String] {
        lock.lock()
        defer { lock.unlock() }
        let current = [FileStamp(yuwpURL), FileStamp(oppiURL)]
        guard current != stamps else { return cached }
        stamps = current
        let yuwp: [String]
        do {
            yuwp = try YuwpDictionaryFile(url: yuwpURL).read()
        } catch {
            log("Dictionary hints: ignoring \(yuwpURL.path): \(error)")
            yuwp = []
        }
        let oppi = VocabularyFiles.oppiPhrases(at: oppiURL) ?? []
        let merged = VocabularyHints.merge(yuwp, oppi)
        cached = merged.phrases
        if merged.dropped > 0 {
            log(
                "Dictionary hints: kept \(merged.phrases.count) phrases, left out \(merged.dropped) "
                    + "(invalid, or past \(VocabularyHintLimits.maxPhraseCount) phrases / "
                    + "\(VocabularyHintLimits.maxAggregateUTF8ByteCount) bytes)"
            )
        }
        return cached
    }

    /// Client phrases first, then the dictionary, under the same caps.
    public func merged(with client: [String]) -> [String] {
        VocabularyHints.merge(client, phrases()).phrases
    }

    private struct FileStamp: Equatable {
        let modified: Date?
        let size: Int?

        init?(_ url: URL) {
            guard let attributes = try? FileManager.default.attributesOfItem(atPath: url.path) else { return nil }
            modified = attributes[.modificationDate] as? Date
            size = (attributes[.size] as? NSNumber)?.intValue
        }
    }
}
