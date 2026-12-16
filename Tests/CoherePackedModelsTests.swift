import CohereKit
import Foundation
import Testing

@testable import CohereASR

/// The converted copy Yuwp keeps per Cohere model is reused only while it is in CohereKit's
/// current packed format and came from the snapshot on disk now.
@Suite("Cohere packed model store")
struct CoherePackedModelsTests {
    private func scratch() throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("yuwp-cohere-packed-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        return directory
    }

    private func writeCopy(at directory: URL, version: Int, source: CoherePackedModels.SourceIdentity) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try Data(#"{"version":\#(version),"format":"nano8","totalWeightBytes":0,"tensors":[]}"#.utf8)
            .write(to: directory.appendingPathComponent("cohere-packed.json"))
        try JSONEncoder().encode(source).write(to: directory.appendingPathComponent(CoherePackedModels.sourceFileName))
    }

    @Test func aCopyIsReusedOnlyInTheCurrentFormatFromTheSameSnapshot() throws {
        let root = try scratch()
        defer { try? FileManager.default.removeItem(at: root) }
        let snapshot = root.appendingPathComponent("snapshot", isDirectory: true)
        try FileManager.default.createDirectory(at: snapshot, withIntermediateDirectories: true)
        try Data(count: 16).write(to: snapshot.appendingPathComponent("model.safetensors"))
        let source = try CoherePackedModels.sourceIdentity(of: snapshot)
        let copy = root.appendingPathComponent("copy", isDirectory: true)

        try writeCopy(at: copy, version: CohereConverter.currentFormatVersion, source: source)
        #expect(CoherePackedModels.isCurrent(copy, source: source))

        try writeCopy(at: copy, version: CohereConverter.currentFormatVersion - 1, source: source)
        #expect(!CoherePackedModels.isCurrent(copy, source: source))

        try writeCopy(at: copy, version: CohereConverter.currentFormatVersion, source: source)
        try Data(count: 32).write(to: snapshot.appendingPathComponent("model.safetensors"))
        #expect(!CoherePackedModels.isCurrent(copy, source: try CoherePackedModels.sourceIdentity(of: snapshot)))
    }

    /// A server killed mid-conversion leaves its staging folder (about 2 GB for the 2B); the
    /// next load removes it, but never one a live process is still writing.
    @Test func stagingOfAGoneProcessIsRemoved() throws {
        let root = try scratch()
        defer { try? FileManager.default.removeItem(at: root) }
        let fm = FileManager.default
        let exited = Process()
        exited.executableURL = URL(fileURLWithPath: "/usr/bin/true")
        try exited.run()
        exited.waitUntilExit()
        let gone = exited.processIdentifier
        let target = root.appendingPathComponent("org--model-nano8", isDirectory: true)
        let names = [
            "org--model-nano8.\(gone)", "org--model-nano8.\(gone).partial",
            "org--model-nano8.\(getpid())", "org--model-nano8.1", "org--model-nano8", "other.\(gone)",
        ]
        for name in names {
            try fm.createDirectory(at: root.appendingPathComponent(name), withIntermediateDirectories: true)
        }

        CoherePackedModels.removeAbandonedStaging(of: target)

        #expect(Set(try fm.contentsOfDirectory(atPath: root.path)) == Set(names.dropFirst(2)))
    }
}
