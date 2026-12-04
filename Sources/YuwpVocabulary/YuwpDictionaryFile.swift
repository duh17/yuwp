import Foundation

/// Yuwp's own dictionary: `{"phrases": [...]}`, created on the first add.
public struct YuwpDictionaryFile: Sendable {
    public let url: URL

    public init(url: URL) {
        self.url = url
    }

    /// The stored phrases; empty when the file does not exist yet.
    public func read() throws -> [String] {
        guard FileManager.default.fileExists(atPath: url.path) else { return [] }
        do {
            return try JSONDecoder().decode(Record.self, from: Data(contentsOf: url)).phrases
        } catch {
            throw YuwpDictionaryError.unreadable(
                "\(url.path) is not a Yuwp dictionary (expected {\"phrases\": [...]}): \(error.localizedDescription)"
            )
        }
    }

    /// Adds phrases not already present (case-insensitively). Validates every phrase and the
    /// file's caps before writing; on any error the file is left as it was.
    public func add(_ phrases: [String]) throws -> YuwpDictionaryChange {
        try locked { try addUnlocked(phrases) }
    }

    /// Removes phrases that match case-insensitively; `removed` holds the stored spelling.
    public func remove(_ phrases: [String]) throws -> YuwpDictionaryChange {
        try locked { try removeUnlocked(phrases) }
    }

    private func addUnlocked(_ phrases: [String]) throws -> YuwpDictionaryChange {
        var stored = try read()
        var keys = Set(stored.map(VocabularyHints.duplicateKey))
        var change = YuwpDictionaryChange(phrases: [])
        for raw in phrases {
            let phrase = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            if let error = VocabularyHints.validate(phrase) {
                throw YuwpDictionaryError.invalidPhrase(raw, error)
            }
            if keys.insert(VocabularyHints.duplicateKey(phrase)).inserted {
                stored.append(phrase)
                change.added.append(phrase)
            } else {
                change.unchanged.append(phrase)
            }
        }
        if stored.count > VocabularyHintLimits.maxPhraseCount {
            throw YuwpDictionaryError.tooManyPhrases(stored.count)
        }
        let bytes = stored.reduce(0) { $0 + $1.utf8.count }
        if bytes > VocabularyHintLimits.maxAggregateUTF8ByteCount {
            throw YuwpDictionaryError.tooManyBytes(bytes)
        }
        if !change.added.isEmpty { try write(stored) }
        change.phrases = stored
        return change
    }

    private func removeUnlocked(_ phrases: [String]) throws -> YuwpDictionaryChange {
        var stored = try read()
        var change = YuwpDictionaryChange(phrases: [])
        for raw in phrases {
            let phrase = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            let key = VocabularyHints.duplicateKey(phrase)
            if let index = stored.firstIndex(where: { VocabularyHints.duplicateKey($0) == key }) {
                change.removed.append(stored.remove(at: index))
            } else {
                change.unchanged.append(phrase)
            }
        }
        if !change.removed.isEmpty { try write(stored) }
        change.phrases = stored
        return change
    }

    /// Runs a read-modify-write under an exclusive flock on `<dictionary>.lock`, so concurrent
    /// edits from any process (or thread: each open has its own lock) never drop an update.
    private func locked<T>(_ body: () throws -> T) throws -> T {
        let lockPath = url.path + ".lock"
        let fd: Int32
        do {
            try FileManager.default.createDirectory(
                at: url.deletingLastPathComponent(), withIntermediateDirectories: true
            )
            fd = open(lockPath, O_CREAT | O_RDWR | O_CLOEXEC, 0o644)
            guard fd >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
        } catch {
            throw YuwpDictionaryError.writeFailed("could not open \(lockPath): \(error.localizedDescription)")
        }
        defer { close(fd) }
        while flock(fd, LOCK_EX) != 0 {
            guard errno == EINTR else {
                throw YuwpDictionaryError.writeFailed("could not lock \(lockPath): \(String(cString: strerror(errno)))")
            }
        }
        return try body()
    }

    /// Temp file plus rename, so a reader never sees a half-written dictionary.
    private func write(_ phrases: [String]) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .withoutEscapingSlashes]
        do {
            var data = try encoder.encode(Record(phrases: phrases))
            data.append(0x0A)
            try data.write(to: url, options: .atomic)
        } catch {
            throw YuwpDictionaryError.writeFailed("could not write \(url.path): \(error.localizedDescription)")
        }
    }

    private struct Record: Codable {
        var phrases: [String]
    }
}

public struct YuwpDictionaryChange: Equatable, Sendable {
    public var phrases: [String]
    public var added: [String] = []
    public var removed: [String] = []
    public var unchanged: [String] = []
}

public enum YuwpDictionaryError: Error, Equatable, Sendable {
    case unreadable(String)
    case writeFailed(String)
    case invalidPhrase(String, VocabularyPhraseError)
    case tooManyPhrases(Int)
    case tooManyBytes(Int)
}

/// `yuwp-asr dict`: list, add and remove phrases in Yuwp's dictionary.
public enum YuwpDictionaryCLI {
    public struct Output: Equatable, Sendable {
        public let exitCode: Int32
        public let stdout: String
        public let stderr: String
    }

    public static let usage = """
    Usage: yuwp-asr dict <command> [--json] [--] [phrase ...]

    Yuwp's dictionary: phrases sent to the speech model as recognition hints
    (not replacements) for every dictation. Oppi's saved dictation dictionary
    is merged in after it.

    Commands:
      list                  Print the phrases, one per line
      add <phrase>...       Add phrases; ones already present (any case) are unchanged
      remove <phrase>...    Remove phrases (any case); missing ones are unchanged
      path                  Print the dictionary file path

    Options:
      --json                Print {path, phrases, added, removed, unchanged} as JSON
                            (errors as {error: {code, message}})
      --                    Treat every later argument as a phrase

    Limits: \(VocabularyHintLimits.maxPhraseCount) phrases, \(VocabularyHintLimits.maxPhraseUTF8ByteCount) UTF-8 bytes per phrase, \(VocabularyHintLimits.maxAggregateUTF8ByteCount) bytes total;
    no empty phrases or control characters.
    File: $YUWP_DICTIONARY_PATH, else ~/Library/Application Support/Yuwp/dictionary.json

    Exit codes:
      0  success, including adds and removes that changed nothing
      1  the dictionary file could not be read or written
      2  usage error or invalid phrase
      3  the add would pass the phrase or byte limit
    """

    public static func run(
        _ arguments: [String],
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Output {
        var json = false
        var words: [String] = []
        var optionsEnded = false
        for argument in arguments {
            if optionsEnded {
                words.append(argument)
            } else if argument == "--" {
                optionsEnded = true
            } else if argument == "--json" {
                json = true
            } else if argument == "--help" || argument == "-h" {
                return Output(exitCode: 0, stdout: usage + "\n", stderr: "")
            } else if argument.hasPrefix("-") {
                return failure(json, code: "usage", "unknown option \(argument)", exitCode: 2)
            } else {
                words.append(argument)
            }
        }
        guard let command = words.first else {
            return failure(json, code: "usage", "missing command (list, add, remove, path)", exitCode: 2)
        }
        let phrases = Array(words.dropFirst())
        let file = YuwpDictionaryFile(url: VocabularyFiles.yuwpDictionaryURL(environment: environment))

        do {
            switch command {
            case "list":
                guard phrases.isEmpty else { return failure(json, code: "usage", "list takes no phrases", exitCode: 2) }
                return report(json, file: file, change: YuwpDictionaryChange(phrases: try file.read()))
            case "add", "remove":
                guard !phrases.isEmpty else {
                    return failure(json, code: "usage", "\(command) needs at least one phrase", exitCode: 2)
                }
                let change = command == "add" ? try file.add(phrases) : try file.remove(phrases)
                return report(json, file: file, change: change)
            case "path":
                guard phrases.isEmpty else { return failure(json, code: "usage", "path takes no phrases", exitCode: 2) }
                return Output(
                    exitCode: 0,
                    stdout: json ? encode(["path": file.url.path]) : file.url.path + "\n",
                    stderr: ""
                )
            case "help":
                return Output(exitCode: 0, stdout: usage + "\n", stderr: "")
            default:
                return failure(json, code: "usage", "unknown command \(command)", exitCode: 2)
            }
        } catch let error as YuwpDictionaryError {
            return failure(json, error)
        } catch {
            return failure(json, code: "file_error", error.localizedDescription, exitCode: 1)
        }
    }

    private static func report(_ json: Bool, file: YuwpDictionaryFile, change: YuwpDictionaryChange) -> Output {
        if json {
            return Output(exitCode: 0, stdout: encode([
                "path": file.url.path,
                "phrases": change.phrases,
                "added": change.added,
                "removed": change.removed,
                "unchanged": change.unchanged,
            ]), stderr: "")
        }
        var lines = change.added.map { "added: \($0)" }
            + change.removed.map { "removed: \($0)" }
            + change.unchanged.map { "unchanged: \($0)" }
        if lines.isEmpty {
            lines = change.phrases
        } else {
            lines.append("\(change.phrases.count) phrases in \(file.url.path)")
        }
        return Output(exitCode: 0, stdout: lines.map { $0 + "\n" }.joined(), stderr: "")
    }

    private static func failure(_ json: Bool, _ error: YuwpDictionaryError) -> Output {
        let maxPhrases = VocabularyHintLimits.maxPhraseCount
        let maxBytes = VocabularyHintLimits.maxAggregateUTF8ByteCount
        switch error {
        case .unreadable(let message), .writeFailed(let message):
            return failure(json, code: "file_error", message, exitCode: 1)
        case .invalidPhrase(let phrase, let reason):
            let why = switch reason {
            case .emptyOrWhitespace: "is empty or whitespace-only"
            case .controlCharacters: "contains control characters"
            case .tooLong: "is longer than \(VocabularyHintLimits.maxPhraseUTF8ByteCount) UTF-8 bytes"
            }
            return failure(json, code: "invalid_phrase", "phrase \(quoted(phrase)) \(why); nothing was added", exitCode: 2)
        case .tooManyPhrases(let count):
            return failure(
                json, code: "limit_exceeded",
                "the dictionary would hold \(count) phrases, over the \(maxPhrases)-phrase limit; "
                    + "nothing was added. Remove some with `yuwp-asr dict remove`.",
                exitCode: 3
            )
        case .tooManyBytes(let bytes):
            return failure(
                json, code: "limit_exceeded",
                "the dictionary would hold \(bytes) UTF-8 bytes, over the \(maxBytes)-byte limit; "
                    + "nothing was added. Remove some with `yuwp-asr dict remove`.",
                exitCode: 3
            )
        }
    }

    private static func failure(_ json: Bool, code: String, _ message: String, exitCode: Int32) -> Output {
        if json {
            return Output(exitCode: exitCode, stdout: encode(["error": ["code": code, "message": message]]), stderr: "")
        }
        return Output(exitCode: exitCode, stdout: "", stderr: "yuwp-asr dict: \(message)\n")
    }

    private static func quoted(_ phrase: String) -> String {
        String(data: (try? JSONSerialization.data(withJSONObject: [phrase], options: .fragmentsAllowed)) ?? Data(), encoding: .utf8)
            .map { String($0.dropFirst().dropLast()) } ?? phrase
    }

    private static func encode(_ object: [String: Any]) -> String {
        let data = (try? JSONSerialization.data(
            withJSONObject: object, options: [.sortedKeys, .withoutEscapingSlashes]
        )) ?? Data()
        return (String(data: data, encoding: .utf8) ?? "") + "\n"
    }
}
