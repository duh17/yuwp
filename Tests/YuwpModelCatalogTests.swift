import Foundation
import Testing
import YuwpModelCatalog

@Suite("Model catalog")
struct YuwpModelCatalogTests {
    /// The Nano repo name extends the 2B one; a prefix or substring rule would
    /// label one as the other in `/v1/models`, Settings and request lookups.
    @Test func cohereNanoAndTwoBillionNeverCross() {
        let hub = "/Users/me/.cache/huggingface/hub"
        let managed = "/Users/me/Library/Application Support/Yuwp/models"
        let cases: [(name: String, path: String, id: String)] = [
            ("CohereLabs/cohere-transcribe-2.0", "\(hub)/models--CohereLabs--cohere-transcribe-2.0/snapshots/48365bd",
             "cohere-transcribe-2"),
            ("CohereLabs/cohere-transcribe-2.0-nano",
             "\(hub)/models--CohereLabs--cohere-transcribe-2.0-nano/snapshots/5c711e6", "cohere-transcribe-2-nano"),
        ]
        for item in cases {
            #expect(ASRModelCatalog.entry(named: item.name)?.id == item.id)
            #expect(ASRModelCatalog.entry(named: item.id)?.id == item.id)
            #expect(ASRModelCatalog.entry(forDirectoryPath: item.path)?.id == item.id)
            let folder = item.name.replacingOccurrences(of: "/", with: "--")
            #expect(ASRModelCatalog.entry(forDirectoryPath: "\(managed)/\(folder)")?.id == item.id)
        }
        // A converted copy outside the repo layout is not either official entry.
        #expect(ASRModelCatalog.entry(forDirectoryPath: "\(managed)/cohere-transcribe-2.0-mlx-bf16") == nil)
        #expect(ASRModelCatalog.entry(named: "CohereLabs/cohere-transcribe-2.0-nano-extra") == nil)
    }

    /// Below macOS 26 there is no Cohere engine: both Cohere models leave the catalog this
    /// Mac offers, and every other model stays.
    @Test func cohereModelsNeedTheCohereRuntime() {
        let cohere: Set = ["cohere-transcribe-2", "cohere-transcribe-2-nano"]
        let all = Set(ASRModelCatalog.entries.map(\.id))
        #expect(Set(ASRModelCatalog.available(cohereSupported: true).map(\.id)) == all)
        #expect(Set(ASRModelCatalog.available(cohereSupported: false).map(\.id)) == all.subtracting(cohere))
    }

    @Test func everyIdAndRepoIsUnique() {
        let ids = ASRModelCatalog.entries.map(\.id)
        let repos = ASRModelCatalog.entries.map { $0.repoId.lowercased() }
        #expect(Set(ids).count == ids.count)
        #expect(Set(repos).count == repos.count)
    }

    /// `HF_HOME` and `HUGGINGFACE_HUB_CACHE` come before the default caches, so
    /// Settings and the server find a model in a custom cache alike.
    @Test func huggingFaceRootsHonourTheEnvironment() {
        let home = URL(fileURLWithPath: "/Users/me")
        #expect(HuggingFaceCache.hubRoots(
            environment: ["HF_HOME": "/Volumes/hf", "HUGGINGFACE_HUB_CACHE": "/Volumes/hub"], home: home
        ).map(\.path) == [
            "/Volumes/hf/hub", "/Volumes/hub", "/Users/me/.cache/huggingface/hub", "/Users/me/Library/Caches/huggingface/hub",
        ])
        #expect(HuggingFaceCache.hubRoots(environment: ["HF_HOME": ""], home: home).map(\.path) == [
            "/Users/me/.cache/huggingface/hub", "/Users/me/Library/Caches/huggingface/hub",
        ])
    }

    /// Cohere downloads take the word-timing tokenizer folder, and none of the
    /// repo's other assets (tests, audio samples, fp8 scales).
    @Test func cohereDownloadTakesTheAlignmentTokenizerFolder() throws {
        let repoFiles = [
            "README.md", "config.json", "model.safetensors", "tokenizer.json", "processor_config.json",
            "fp8_scales.safetensors", "assets/sample.wav", "tests/test_model.py",
            "alignment_tokenizer/tokenizer.json", "alignment_tokenizer/tokenizer_config.json",
        ]
        let files = try #require(ASRModelCatalog.entry(named: "cohere-transcribe-2-nano")?.download)
        #expect(files.selected(from: repoFiles) == [
            "README.md", "alignment_tokenizer/tokenizer.json", "alignment_tokenizer/tokenizer_config.json",
            "config.json", "model.safetensors", "processor_config.json", "tokenizer.json",
        ])
    }
}
