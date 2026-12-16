import Foundation

/// The files one download fetches from its Hugging Face repo. An entry ending in
/// `/*` names every file under that folder.
public struct ASRModelDownloadFiles: Sendable, Equatable {
    public let required: [String]
    public let optional: [String]

    /// Qwen3-ASR and R2T2: a BPE vocabulary next to the weights.
    public static let qwenLayout = ASRModelDownloadFiles(
        required: ["config.json", "model.safetensors", "vocab.json", "merges.txt"],
        optional: [
            "chat_template.json",
            "generation_config.json",
            "preprocessor_config.json",
            "tokenizer_config.json",
            "README.md",
        ]
    )

    /// Cohere Transcribe 2: one `tokenizer.json`, the prompt slots in
    /// `processor_config.json`, and the word-timing tokenizer.
    public static let cohereLayout = ASRModelDownloadFiles(
        required: ["config.json", "model.safetensors", "tokenizer.json"],
        optional: [
            "processor_config.json",
            "generation_config.json",
            "special_tokens_map.json",
            "tokenizer_config.json",
            "chat_template.jinja",
            "README.md",
            "alignment_tokenizer/*",
        ]
    )

    public init(required: [String], optional: [String]) {
        self.required = required
        self.optional = optional
    }

    /// The repo files this download takes, sorted.
    public func selected(from repoFiles: [String]) -> [String] {
        let patterns = required + optional
        return repoFiles.filter { file in
            patterns.contains { pattern in
                pattern.hasSuffix("/*") ? file.hasPrefix(pattern.dropLast()) : file == pattern
            }
        }.sorted()
    }
}

/// Cohere Transcribe 2 runs on CohereKit, a Metal 4 engine: macOS 26 or later. Below it Yuwp
/// has no Cohere engine at all. The catalog hides the Cohere entries (`ASRModelCatalog.available`)
/// and `yuwp-asr` refuses to load one, so a Cohere batch role falls back to the live model.
public enum CohereRuntime {
    public static var isSupported: Bool {
        ProcessInfo.processInfo.isOperatingSystemAtLeast(
            OperatingSystemVersion(majorVersion: 26, minorVersion: 0, patchVersion: 0)
        )
    }
}

/// One model Yuwp knows by a stable public id.
public struct ASRModelCatalogEntry: Sendable, Equatable {
    /// What clients send as `model` and `/v1/models` lists.
    public let id: String
    public let repoId: String
    public let label: String
    /// Whether it can be the dictation (live) model.
    public let canLive: Bool
    /// What Settings downloads; nil when Settings does not offer it.
    public let download: ASRModelDownloadFiles?
    /// Downloads from Settings' Models list as a final pass model, and only then dictates
    /// (Cohere Transcribe 2 and Nano): the dictation picker offers it once it is installed.
    public let finalPassDownload: Bool
    /// Runs on CohereKit, so only where `CohereRuntime.isSupported`.
    public let needsCohereRuntime: Bool

    public init(
        id: String, repoId: String, label: String, canLive: Bool, download: ASRModelDownloadFiles?,
        finalPassDownload: Bool = false, needsCohereRuntime: Bool = false
    ) {
        self.id = id
        self.repoId = repoId
        self.label = label
        self.canLive = canLive
        self.download = download
        self.finalPassDownload = finalPassDownload
        self.needsCohereRuntime = needsCohereRuntime
    }
}

/// The models Yuwp names, in the order Settings and `/v1/models` show them.
/// Lookups are exact: one repo maps to one id and never to another entry's.
public enum ASRModelCatalog {
    public static let entries: [ASRModelCatalogEntry] = [
        .init(
            id: "qwen3-asr-0.6b", repoId: "mlx-community/Qwen3-ASR-0.6B-4bit",
            label: "Qwen3-ASR 0.6B 4-bit (fast)", canLive: true, download: .qwenLayout
        ),
        .init(
            id: "qwen3-asr-0.6b-bf16", repoId: "mlx-community/Qwen3-ASR-0.6B-bf16",
            label: "Qwen3-ASR 0.6B bf16", canLive: true, download: .qwenLayout
        ),
        .init(
            id: "qwen3-asr-1.7b-4bit", repoId: "mlx-community/Qwen3-ASR-1.7B-4bit",
            label: "Qwen3-ASR 1.7B 4-bit", canLive: true, download: .qwenLayout
        ),
        .init(
            id: "qwen3-asr-1.7b", repoId: "mlx-community/Qwen3-ASR-1.7B-bf16",
            label: "Qwen3-ASR 1.7B bf16 (accurate)", canLive: true, download: .qwenLayout
        ),
        .init(
            id: "r2t2-8bit", repoId: "mlx-community/Confucius4-R2T2-8bit",
            label: "R2T2 8-bit", canLive: true, download: .qwenLayout
        ),
        .init(
            id: "r2t2-bf16", repoId: "mlx-community/Confucius4-R2T2-bf16",
            label: "R2T2 bf16", canLive: true, download: .qwenLayout
        ),
        .init(
            id: "cohere-transcribe-2", repoId: "CohereLabs/cohere-transcribe-2.0",
            label: "Cohere Transcribe 2", canLive: true, download: .cohereLayout,
            finalPassDownload: true, needsCohereRuntime: true
        ),
        .init(
            id: "cohere-transcribe-2-nano", repoId: "CohereLabs/cohere-transcribe-2.0-nano",
            label: "Cohere Transcribe 2 Nano", canLive: true, download: .cohereLayout,
            finalPassDownload: true, needsCohereRuntime: true
        ),
        .init(
            id: "nemotron-3.5-transcribe", repoId: "nativ-community/Nemotron-3.5-Transcribe-30B-A4B-EA-4bit",
            label: "Nemotron 3.5 Transcribe", canLive: false, download: nil
        ),
    ]

    /// The entries this Mac can run: every one but the Cohere models below macOS 26.
    public static var available: [ASRModelCatalogEntry] {
        available(cohereSupported: CohereRuntime.isSupported)
    }

    public static func available(cohereSupported: Bool) -> [ASRModelCatalogEntry] {
        entries.filter { cohereSupported || !$0.needsCohereRuntime }
    }

    /// The entry a public id or a repo id names, ignoring case.
    public static func entry(named name: String) -> ASRModelCatalogEntry? {
        let key = name.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        guard !key.isEmpty else { return nil }
        return entries.first { $0.id == key || $0.repoId.lowercased() == key }
    }

    /// The entry an installed directory holds: Yuwp's managed `org--name` folder or
    /// a Hugging Face snapshot (`models--org--name/snapshots/<revision>`).
    public static func entry(forDirectoryPath path: String) -> ASRModelCatalogEntry? {
        let components = path.split(separator: "/").map(String.init)
        guard var folder = components.last else { return nil }
        if components.count >= 3, components[components.count - 2] == "snapshots",
           components[components.count - 3].hasPrefix("models--") {
            folder = String(components[components.count - 3].dropFirst("models--".count))
        }
        guard let separator = folder.range(of: "--") else { return nil }
        let repoId = folder[..<separator.lowerBound] + "/" + folder[separator.upperBound...]
        return entries.first { $0.repoId.lowercased() == repoId.lowercased() }
    }
}
