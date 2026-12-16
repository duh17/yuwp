// The one seam between a Cohere checkpoint and what CohereKit loads.
//
// `CohereEngine` loads only a packed directory that `CohereConverter` writes from the
// official full-precision Hugging Face snapshot. Yuwp keeps one converted copy per Cohere
// model under its models folder (`converted/`), made on first use; the official snapshot
// is never touched. The copy is made again when CohereKit's packed format version changes
// or the snapshot it came from changes. Nothing converted or quantized is ever downloaded.
//
// Everything else in Yuwp holds the official snapshot (`ASRModelDescriptor.directory`);
// only `CohereKitTranscriber.load` asks this seam for the directory to hand CohereKit, so a
// load-from-snapshot path in CohereKit could replace it in one place.

import CohereKit
import Foundation
import NativeASR

public enum CoherePackedModels {
    /// `~/Library/Application Support/Yuwp/models/converted`.
    public static var defaultRoot: URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/Yuwp/models/converted", isDirectory: true)
    }

    /// The format every copy here is in (per-row int8 encoder blocks and decoder).
    static let format = CohereModelFormat.nano8
    /// Written last into a finished copy: which snapshot it came from.
    static let sourceFileName = ".yuwp-source.json"

    /// The packed directory for `descriptor`'s official snapshot, converted now when no
    /// current copy exists. Concurrent servers each convert into their own staging name
    /// and the first rename wins. A conversion logs its progress, so the app sees a slow
    /// first start as a server still at work.
    public static func directory(
        for descriptor: ASRModelDescriptor,
        root: URL = defaultRoot,
        log: @Sendable (String) -> Void
    ) throws -> URL {
        let snapshot = descriptor.directory
        let target = root.appendingPathComponent("\(descriptor.name)-\(format.rawValue)", isDirectory: true)
        removeAbandonedStaging(of: target)
        let source = try sourceIdentity(of: snapshot)
        if isCurrent(target, source: source) { return target }

        log("Converting \(descriptor.name) for first use on CohereKit into \(target.path) (format \(CohereConverter.currentFormatVersion))...")
        let started = Date()
        let fm = FileManager.default
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        let staging = root.appendingPathComponent(
            "\(target.lastPathComponent).\(ProcessInfo.processInfo.processIdentifier)", isDirectory: true
        )
        try? fm.removeItem(at: staging)
        do {
            let tenths = ProgressTenths()
            try CohereConverter.convert(snapshot: snapshot, to: staging, format: format) { fraction in
                if let tenth = tenths.advance(to: fraction) { log("Converting \(descriptor.name): \(tenth * 10)%") }
            }
            try JSONEncoder().encode(source).write(to: staging.appendingPathComponent(sourceFileName))
            if isCurrent(target, source: source) {
                // Another server finished first.
                try fm.removeItem(at: staging)
            } else {
                do {
                    if fm.fileExists(atPath: target.path) { try fm.removeItem(at: target) }
                    try fm.moveItem(at: staging, to: target)
                } catch where isCurrent(target, source: source) {
                    // Another server moved its copy in between the check and the rename.
                    try fm.removeItem(at: staging)
                }
            }
        } catch {
            try? fm.removeItem(at: staging)
            throw error
        }
        log(String(format: "Converted \(descriptor.name) in %.1fs", Date().timeIntervalSince(started)))
        return target
    }

    /// Removes the `<target>.<pid>` staging folders, and the converter's
    /// `<target>.<pid>.partial`, of conversions whose process is gone: killed or crashed
    /// mid-conversion.
    static func removeAbandonedStaging(of target: URL) {
        let fm = FileManager.default
        let root = target.deletingLastPathComponent()
        let prefix = target.lastPathComponent + "."
        guard let names = try? fm.contentsOfDirectory(atPath: root.path) else { return }
        for name in names where name.hasPrefix(prefix) {
            var rest = name.dropFirst(prefix.count)
            if rest.hasSuffix(".partial") { rest = rest.dropLast(".partial".count) }
            guard let pid = Int32(rest), kill(pid, 0) == -1, errno == ESRCH else { continue }
            try? fm.removeItem(at: root.appendingPathComponent(name, isDirectory: true))
        }
    }

    /// The snapshot a copy came from: its real path and its weights' size and modification time.
    struct SourceIdentity: Codable, Equatable {
        let snapshot: String
        let weightsBytes: Int64
        let weightsModified: Double
    }

    static func sourceIdentity(of snapshot: URL) throws -> SourceIdentity {
        let weights = snapshot.appendingPathComponent("model.safetensors").resolvingSymlinksInPath()
        let attributes = try FileManager.default.attributesOfItem(atPath: weights.path)
        return SourceIdentity(
            snapshot: snapshot.resolvingSymlinksInPath().path,
            weightsBytes: (attributes[.size] as? NSNumber)?.int64Value ?? 0,
            weightsModified: (attributes[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0
        )
    }

    static func isCurrent(_ directory: URL, source: SourceIdentity) -> Bool {
        guard CohereConverter.manifestVersion(at: directory) == CohereConverter.currentFormatVersion,
              let data = FileManager.default.contents(
                  atPath: directory.appendingPathComponent(sourceFileName).path
              ),
              let recorded = try? JSONDecoder().decode(SourceIdentity.self, from: data)
        else { return false }
        return recorded == source
    }

    /// Which tenth of a conversion was last logged; the converter reports progress from
    /// its own thread.
    private final class ProgressTenths: @unchecked Sendable {
        private let lock = NSLock()
        private var logged = 0

        /// The new tenth `fraction` reached, or nil when it is still in the logged one.
        func advance(to fraction: Double) -> Int? {
            let tenth = Int(fraction * 10)
            return lock.withLock {
                guard tenth > logged else { return nil }
                logged = tenth
                return tenth
            }
        }
    }
}
