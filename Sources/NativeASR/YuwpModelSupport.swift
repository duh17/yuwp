import Foundation
import YuwpModelCatalog

public enum YuwpModelSupport {
    public static let yuwpDefaultsDomain = "com.yuwp.app"
    public static let defaultModelSpec = "mlx-community/Qwen3-ASR-0.6B-4bit"
    public static let defaultAlignerSpec = "mlx-community/Qwen3-ForcedAligner-0.6B-8bit"
    /// The id `/v1/info` has always reported as `model_id`: any Qwen3-ASR 0.6B or
    /// 1.7B spec maps to its size, whatever the quantization.
    public static func publicModelID(for spec: String?) -> String? {
        guard let spec else { return nil }
        let normalized = spec.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !normalized.isEmpty else { return nil }
        if normalized.contains("qwen3-asr-0.6b") { return "qwen3-asr-0.6b" }
        if normalized.contains("qwen3-asr-1.7b") { return "qwen3-asr-1.7b" }
        return nil
    }

    public static func resolveConfiguredModelURL(explicitSpec: String?) -> URL? {
        if let resolved = resolveModelSpec(explicitSpec) { return resolved }
        if let resolved = resolveModelSpec(defaultYuwpModelSpec()) { return resolved }
        return resolveModelSpec(defaultModelSpec)
    }

    public static func defaultAlignerURL() -> URL? {
        resolveModelSpec(defaultAlignerSpec)
    }

    public static func defaultYuwpModelSpec() -> String? {
        guard let domain = UserDefaults.standard.persistentDomain(forName: yuwpDefaultsDomain) else { return nil }
        let candidates = [
            domain["transcriptionModel"] as? String,
            domain["streamingModel"] as? String,
            domain["batchModel"] as? String,
        ]
        return candidates
            .compactMap { $0?.trimmingCharacters(in: .whitespacesAndNewlines) }
            .first(where: { !$0.isEmpty })
    }

    public static func resolveModelSpec(_ spec: String?) -> URL? {
        guard let spec else { return nil }
        let trimmed = spec.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }

        if looksLikePath(trimmed) {
            let expanded = NSString(string: trimmed).expandingTildeInPath
            let url = URL(fileURLWithPath: expanded).standardizedFileURL
            return isValidModelDirectory(url) ? url : nil
        }

        if isRepoId(trimmed) {
            let managed = managedModelDirectory(for: trimmed)
            if isValidModelDirectory(managed) { return managed }
            if let cached = huggingFaceSnapshot(for: trimmed) { return cached }
        }

        return nil
    }

    private static func looksLikePath(_ spec: String) -> Bool {
        spec.hasPrefix("/") || spec.hasPrefix("~") || spec.hasPrefix(".")
    }

    private static func isRepoId(_ spec: String) -> Bool {
        let parts = spec.split(separator: "/")
        return parts.count == 2 && !parts[0].isEmpty && !parts[1].isEmpty
    }

    private static func managedModelDirectory(for repoId: String) -> URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/Yuwp/models", isDirectory: true)
            .appendingPathComponent(repoId.replacingOccurrences(of: "/", with: "--"), isDirectory: true)
    }

    private static func huggingFaceSnapshot(for repoId: String) -> URL? {
        HuggingFaceCache.snapshot(forRepoId: repoId, isValid: isValidModelDirectory(_:))
    }

    /// config.json, single-file or sharded safetensors, and a BPE vocabulary or tokenizer.json.
    private static func isValidModelDirectory(_ directory: URL) -> Bool {
        let exists: (String) -> Bool = { FileManager.default.fileExists(atPath: directory.appendingPathComponent($0).path) }
        return exists("config.json")
            && (exists("model.safetensors") || exists("model.safetensors.index.json"))
            && ((exists("vocab.json") && exists("merges.txt")) || exists("tokenizer.json"))
    }
}
