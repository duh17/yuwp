import Foundation
import Testing
@testable import Yuwp

@Suite("RotatingLogFile")
struct RotatingLogFileTests {
    private func makeDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("RotatingLogFileTests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        return directory
    }

    private func size(of url: URL) -> Int {
        ((try? FileManager.default.attributesOfItem(atPath: url.path))?[.size] as? Int) ?? 0
    }

    @Test func stampsEachLineOnceAcrossChunks() throws {
        let directory = try makeDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let log = RotatingLogFile(url: directory.appendingPathComponent("Logs/asr.log"), maxBytes: 1 << 20)

        log.append(Data("first ha".utf8))
        log.append(Data("lf\nsecond\nthird".utf8))
        log.note("exited")

        let lines = try String(contentsOf: log.url, encoding: .utf8)
            .split(separator: "\n", omittingEmptySubsequences: false)
        #expect(lines.count == 5)
        #expect(lines.last == "")
        let stampStyle = Date.ISO8601FormatStyle(includingFractionalSeconds: true)
        let bodies = try lines.dropLast().map { line -> Substring in
            let space = try #require(line.firstIndex(of: " "))
            _ = try stampStyle.parse(String(line[..<space]))
            return line[line.index(after: space)...]
        }
        #expect(bodies == ["first half", "second", "third", "--- exited ---"])
    }

    @Test func staysBoundedAndKeepsTheNewestOutput() throws {
        let directory = try makeDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let maxBytes = 4096
        let log = RotatingLogFile(url: directory.appendingPathComponent("asr.log"), maxBytes: maxBytes)
        let rotated = log.url.appendingPathExtension("1")

        for index in 0..<1000 {
            log.append(Data("line \(index) \(String(repeating: "x", count: 60))\n".utf8))
        }

        let line = 100
        #expect(size(of: log.url) < maxBytes + line)
        #expect(size(of: rotated) < maxBytes + line)
        #expect(size(of: rotated) >= maxBytes)
        let names = try FileManager.default.contentsOfDirectory(atPath: directory.path).sorted()
        #expect(names == ["asr.log", "asr.log.1"])
        let newest = try String(contentsOf: log.url, encoding: .utf8)
        #expect(newest.contains("line 999 "))
    }

    @Test func rotatesAnOversizedFileLeftByAnEarlierRun() throws {
        let directory = try makeDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let url = directory.appendingPathComponent("asr.log")
        try Data(repeating: UInt8(ascii: "o"), count: 2048).write(to: url)

        let log = RotatingLogFile(url: url, maxBytes: 1024)
        log.note("starting")

        #expect(size(of: url.appendingPathExtension("1")) == 2048)
        #expect(try String(contentsOf: url, encoding: .utf8).hasSuffix("--- starting ---\n"))
    }
}
