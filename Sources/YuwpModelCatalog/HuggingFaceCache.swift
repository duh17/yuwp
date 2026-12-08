import Foundation

/// Where Hugging Face snapshots live on this Mac. Settings and `yuwp-asr` both
/// look here, so they see the same models.
public enum HuggingFaceCache {
    /// Hub roots in lookup order: `$HF_HOME/hub`, `$HUGGINGFACE_HUB_CACHE`,
    /// `~/.cache/huggingface/hub`, then `~/Library/Caches/huggingface/hub`.
    public static func hubRoots(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        home: URL = FileManager.default.homeDirectoryForCurrentUser
    ) -> [URL] {
        var roots: [URL] = []
        if let hfHome = environment["HF_HOME"], !hfHome.isEmpty {
            roots.append(URL(fileURLWithPath: hfHome).appendingPathComponent("hub", isDirectory: true))
        }
        if let hubCache = environment["HUGGINGFACE_HUB_CACHE"], !hubCache.isEmpty {
            roots.append(URL(fileURLWithPath: hubCache, isDirectory: true))
        }
        roots.append(home.appendingPathComponent(".cache/huggingface/hub", isDirectory: true))
        roots.append(home.appendingPathComponent("Library/Caches/huggingface/hub", isDirectory: true))
        var seen = Set<String>()
        return roots.filter { seen.insert($0.standardizedFileURL.path).inserted }
    }

    /// The newest snapshot of `repoId` (`org/name`) that `isValid` accepts, from
    /// the first root that has one.
    public static func snapshot(
        forRepoId repoId: String, roots: [URL] = hubRoots(), isValid: (URL) -> Bool
    ) -> URL? {
        let parts = repoId.split(separator: "/", maxSplits: 1).map(String.init)
        guard parts.count == 2 else { return nil }
        for root in roots {
            let snapshotsDir = root
                .appendingPathComponent("models--\(parts[0])--\(parts[1])", isDirectory: true)
                .appendingPathComponent("snapshots", isDirectory: true)
            guard let snapshots = try? FileManager.default.contentsOfDirectory(
                at: snapshotsDir,
                includingPropertiesForKeys: [.contentModificationDateKey],
                options: [.skipsHiddenFiles]
            ) else { continue }
            let modified = { (url: URL) in
                (try? url.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
            }
            if let match = snapshots.sorted(by: { modified($0) > modified($1) }).first(where: isValid) {
                return match
            }
        }
        return nil
    }
}
