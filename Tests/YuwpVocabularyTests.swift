import Foundation
import Testing
import YuwpVocabulary

/// A scratch directory per test; nothing touches the real dictionary files.
private struct Scratch {
    let dir: URL
    var yuwpURL: URL { dir.appendingPathComponent("Yuwp/dictionary.json") }
    var oppiDataDir: URL { dir.appendingPathComponent("oppi", isDirectory: true) }
    var oppiURL: URL { oppiDataDir.appendingPathComponent("settings/dictation-dictionary.json") }
    var environment: [String: String] {
        ["YUWP_DICTIONARY_PATH": yuwpURL.path, "OPPI_DATA_DIR": oppiDataDir.path, "HOME": dir.path]
    }

    init() throws {
        dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("yuwp-dict-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    }

    func remove() {
        try? FileManager.default.removeItem(at: dir)
    }

    func dict(_ arguments: String...) -> YuwpDictionaryCLI.Output {
        YuwpDictionaryCLI.run(arguments, environment: environment)
    }

    func json(_ arguments: String...) throws -> (exitCode: Int32, object: [String: Any]) {
        let output = YuwpDictionaryCLI.run(arguments + ["--json"], environment: environment)
        let object = try #require(
            try JSONSerialization.jsonObject(with: Data(output.stdout.utf8)) as? [String: Any]
        )
        return (output.exitCode, object)
    }

    func writeYuwp(_ phrases: [String]) throws {
        try FileManager.default.createDirectory(at: yuwpURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        try JSONSerialization.data(withJSONObject: ["phrases": phrases]).write(to: yuwpURL)
    }

    func writeOppi(_ phrases: [String]) throws {
        try FileManager.default.createDirectory(at: oppiURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        let record: [String: Any] = ["version": 1, "global": ["revision": 1, "phrases": phrases], "workspaces": [:]]
        try JSONSerialization.data(withJSONObject: record).write(to: oppiURL)
    }

    func storedPhrases() throws -> [String] {
        let object = try JSONSerialization.jsonObject(with: Data(contentsOf: yuwpURL)) as? [String: Any]
        return try #require(object?["phrases"] as? [String])
    }
}

@Suite("yuwp-asr dict")
struct YuwpDictionaryCLITests {
    @Test func addListRemoveAreIdempotentAndCaseInsensitive() throws {
        let scratch = try Scratch()
        defer { scratch.remove() }

        let added = try scratch.json("add", "Fable", "  clanker farm ")
        #expect(added.exitCode == 0)
        #expect(added.object["path"] as? String == scratch.yuwpURL.path)
        #expect(added.object["phrases"] as? [String] == ["Fable", "clanker farm"])
        #expect(added.object["added"] as? [String] == ["Fable", "clanker farm"])
        #expect(added.object["removed"] as? [String] == [])
        #expect(added.object["unchanged"] as? [String] == [])

        let again = try scratch.json("add", "FABLE", "Oppi", "oppi")
        #expect(again.exitCode == 0)
        #expect(again.object["added"] as? [String] == ["Oppi"])
        #expect(again.object["unchanged"] as? [String] == ["FABLE", "oppi"])
        #expect(try scratch.storedPhrases() == ["Fable", "clanker farm", "Oppi"])

        let before = try Data(contentsOf: scratch.yuwpURL)
        let noop = try scratch.json("add", "fable")
        #expect(noop.exitCode == 0)
        #expect(noop.object["added"] as? [String] == [])
        #expect(try Data(contentsOf: scratch.yuwpURL) == before)

        let removed = try scratch.json("remove", "CLANKER FARM", "missing")
        #expect(removed.exitCode == 0)
        #expect(removed.object["removed"] as? [String] == ["clanker farm"])
        #expect(removed.object["unchanged"] as? [String] == ["missing"])
        #expect(removed.object["phrases"] as? [String] == ["Fable", "Oppi"])

        let list = scratch.dict("list")
        #expect(list.exitCode == 0)
        #expect(list.stdout == "Fable\nOppi\n")
        #expect(try scratch.json("list").object["phrases"] as? [String] == ["Fable", "Oppi"])
        #expect(scratch.dict("path").stdout == scratch.yuwpURL.path + "\n")
    }

    @Test func missingFileListsEmptyAndRemoveDoesNotCreateIt() throws {
        let scratch = try Scratch()
        defer { scratch.remove() }

        #expect(try scratch.json("list").object["phrases"] as? [String] == [])
        let removed = try scratch.json("remove", "Fable")
        #expect(removed.exitCode == 0)
        #expect(removed.object["unchanged"] as? [String] == ["Fable"])
        #expect(!FileManager.default.fileExists(atPath: scratch.yuwpURL.path))
    }

    @Test func invalidPhrasesAreRejectedWithoutWriting() throws {
        let scratch = try Scratch()
        defer { scratch.remove() }

        for bad in ["   ", "\u{200B}", "bell\u{0007}", String(repeating: "a", count: 257)] {
            let result = try scratch.json("add", "fine", bad)
            #expect(result.exitCode == 2)
            let error = try #require(result.object["error"] as? [String: Any])
            #expect(error["code"] as? String == "invalid_phrase")
            #expect(!FileManager.default.fileExists(atPath: scratch.yuwpURL.path))
        }
        let text = scratch.dict("add", "line\nbreak")
        #expect(text.exitCode == 2)
        #expect(text.stdout.isEmpty)
        #expect(text.stderr.contains("control characters"))
    }

    @Test func addPastPhraseOrByteCapIsRefused() throws {
        let scratch = try Scratch()
        defer { scratch.remove() }

        try scratch.writeYuwp((1...100).map { "phrase \($0)" })
        let overCount = try scratch.json("add", "one more")
        #expect(overCount.exitCode == 3)
        #expect((overCount.object["error"] as? [String: Any])?["code"] as? String == "limit_exceeded")
        #expect(try scratch.storedPhrases().count == 100)
        // An add that changes nothing never trips the cap.
        #expect(try scratch.json("add", "PHRASE 7").exitCode == 0)

        let long = (1...32).map { "\($0)" + String(repeating: "x", count: 250 - "\($0)".count) }
        try scratch.writeYuwp(long)
        let overBytes = scratch.dict("add", "y" + String(repeating: "z", count: 249))
        #expect(overBytes.exitCode == 3)
        #expect(overBytes.stderr.contains("8192"))
        #expect(try scratch.storedPhrases() == long)
    }

    @Test func corruptFileIsNeverOverwrittenAndWritesLeaveNoTempFiles() throws {
        let scratch = try Scratch()
        defer { scratch.remove() }

        #expect(scratch.dict("add", "Fable").exitCode == 0)
        let entries = try FileManager.default.contentsOfDirectory(atPath: scratch.yuwpURL.deletingLastPathComponent().path)
        #expect(entries.sorted() == ["dictionary.json", "dictionary.json.lock"])

        try Data("not json".utf8).write(to: scratch.yuwpURL)
        let result = try scratch.json("add", "Oppi")
        #expect(result.exitCode == 1)
        #expect((result.object["error"] as? [String: Any])?["code"] as? String == "file_error")
        #expect(try String(contentsOf: scratch.yuwpURL, encoding: .utf8) == "not json")
        #expect(scratch.dict("list").exitCode == 1)
    }

    @Test func concurrentAddsKeepEveryPhrase() throws {
        let scratch = try Scratch()
        defer { scratch.remove() }
        let file = YuwpDictionaryFile(url: scratch.yuwpURL)

        DispatchQueue.concurrentPerform(iterations: 20) { index in
            _ = try? file.add(["word\(index)"])
        }
        #expect(Set(try scratch.storedPhrases()) == Set((0..<20).map { "word\($0)" }))
    }

    @Test func usageErrorsAndDoubleDash() throws {
        let scratch = try Scratch()
        defer { scratch.remove() }

        #expect(scratch.dict().exitCode == 2)
        #expect(scratch.dict("add").exitCode == 2)
        #expect(scratch.dict("rename", "x").exitCode == 2)
        #expect(scratch.dict("add", "-x").exitCode == 2)
        #expect(scratch.dict("list", "extra").exitCode == 2)
        #expect(scratch.dict("--help").exitCode == 0)

        let dashed = scratch.dict("add", "--", "-x", "--json")
        #expect(dashed.exitCode == 0)
        #expect(dashed.stdout.hasPrefix("added: -x\nadded: --json\n"))
    }
}

@Suite("Dictionary hint merge")
struct VocabularyHintSourceTests {
    @Test func yuwpFileComesFirstThenOppiDeduplicatedCaseInsensitively() throws {
        let scratch = try Scratch()
        defer { scratch.remove() }
        try scratch.writeYuwp(["Yuwp", "Fable"])
        try scratch.writeOppi(["yuwp", " Oppi ", "  ", "Astra", "OPPI", " fable"])

        let source = VocabularyHintSource(environment: scratch.environment)
        #expect(source.phrases() == ["Yuwp", "Fable", "Oppi", "Astra"])
    }

    @Test func missingOrCorruptFilesGiveNoHints() throws {
        let scratch = try Scratch()
        defer { scratch.remove() }
        let source = VocabularyHintSource(environment: scratch.environment)
        #expect(source.phrases().isEmpty)

        try FileManager.default.createDirectory(at: scratch.yuwpURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data("{".utf8).write(to: scratch.yuwpURL)
        try FileManager.default.createDirectory(at: scratch.oppiURL.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data("{\"global\": 3}".utf8).write(to: scratch.oppiURL)
        #expect(source.phrases().isEmpty)

        try scratch.writeOppi(["Oppi"])
        #expect(source.phrases() == ["Oppi"])
    }

    @Test func trimmingKeepsYuwpPhrasesOverOppi() throws {
        let scratch = try Scratch()
        defer { scratch.remove() }
        let yuwp = (1...80).map { "yuwp \($0)" }
        try scratch.writeYuwp(yuwp)
        try scratch.writeOppi((1...40).map { "oppi \($0)" })

        let phrases = VocabularyHintSource(environment: scratch.environment).phrases()
        #expect(phrases.count == VocabularyHintLimits.maxPhraseCount)
        #expect(Array(phrases.prefix(80)) == yuwp)
        #expect(phrases.last == "oppi 20")

        let bytes = (1...40).map { "\($0)" + String(repeating: "b", count: 250 - "\($0)".count) }
        try scratch.writeYuwp(bytes)
        let byteCapped = VocabularyHintSource(environment: scratch.environment).phrases()
        // The 33rd long phrase would pass 8192 bytes; short Oppi phrases still fill the rest.
        #expect(Array(byteCapped.prefix(33)) == Array(bytes.prefix(32)) + ["oppi 1"])
        #expect(byteCapped.dropFirst(32).allSatisfy { $0.hasPrefix("oppi ") })
        #expect(byteCapped.reduce(0) { $0 + $1.utf8.count } <= VocabularyHintLimits.maxAggregateUTF8ByteCount)
    }

    @Test func rereadsWhenTheFileChanges() throws {
        let scratch = try Scratch()
        defer { scratch.remove() }
        let source = VocabularyHintSource(environment: scratch.environment)
        #expect(scratch.dict("add", "Fable").exitCode == 0)
        #expect(source.phrases() == ["Fable"])
        #expect(scratch.dict("add", "clanker farm").exitCode == 0)
        #expect(source.phrases() == ["Fable", "clanker farm"])
    }

    @Test func clientHintsComeFirstUnderTheSameCaps() throws {
        let scratch = try Scratch()
        defer { scratch.remove() }
        try scratch.writeYuwp(["Fable", "Oppi"] + (1...20).map { "file \($0)" })
        let source = VocabularyHintSource(environment: scratch.environment)

        #expect(Array(source.merged(with: ["oppi", "Client"]).prefix(4)) == ["oppi", "Client", "Fable", "file 1"])
        let client = (1...90).map { "client \($0)" }
        let merged = source.merged(with: client)
        #expect(merged.count == VocabularyHintLimits.maxPhraseCount)
        #expect(Array(merged.prefix(90)) == client)
        #expect(merged.last == "file 8")
    }

    @Test func pathsHonorOverridesAndDefaults() {
        #expect(
            VocabularyFiles.yuwpDictionaryURL(environment: ["HOME": "/Users/x"]).path
                == "/Users/x/Library/Application Support/Yuwp/dictionary.json"
        )
        #expect(VocabularyFiles.yuwpDictionaryURL(environment: ["YUWP_DICTIONARY_PATH": "/tmp/d.json"]).path == "/tmp/d.json")
        #expect(
            VocabularyFiles.oppiDictionaryURL(environment: ["HOME": "/Users/x"]).path
                == "/Users/x/.config/oppi/settings/dictation-dictionary.json"
        )
        #expect(
            VocabularyFiles.oppiDictionaryURL(environment: ["OPPI_DATA_DIR": "/tmp/oppi-data"]).path
                == "/tmp/oppi-data/settings/dictation-dictionary.json"
        )
    }
}
