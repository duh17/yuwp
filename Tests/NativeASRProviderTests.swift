import Foundation
import Testing
@testable import Yuwp

@Suite("NativeASRSession response parsing")
struct NativeASRProviderTests {
    @Test func explicitUpdateKindAndSplitFieldsArePreserved() {
        let update = NativeASRSession.parseTranscriptUpdate(
            [
                "text": "Hello world testing",
                "update_kind": "partial",
                "committed_text": "Hello world",
                "active_text": "testing",
            ],
            fallbackKind: .final
        )

        #expect(update == TranscriptUpdate(
            kind: .partial,
            text: "Hello world testing",
            committedText: "Hello world",
            activeText: "testing"
        ))
    }

    @Test func batchCorrectedFallbackMapsPartialToSegmentCommit() {
        let update = NativeASRSession.parseTranscriptUpdate(
            [
                "text": "Hello world.",
                "batch_corrected": true,
            ],
            fallbackKind: .partial
        )

        #expect(update?.kind == .segmentCommit)
        #expect(update?.text == "Hello world.")
    }

    @Test func invalidUpdateKindFallsBackGracefully() {
        let update = NativeASRSession.parseTranscriptUpdate(
            [
                "text": "final words",
                "update_kind": "chaos_mode",
            ],
            fallbackKind: .final
        )

        #expect(update?.kind == .final)
        #expect(update?.text == "final words")
    }

    @Test func missingTextReturnsNil() {
        let update = NativeASRSession.parseTranscriptUpdate(
            ["update_kind": "partial"],
            fallbackKind: .partial
        )

        #expect(update == nil)
    }

    @Test func failedStopKeepsLastLiveText() {
        let update = NativeASRSession.finalUpdatePreservingLiveText(
            stopUpdate: nil,
            lastLiveText: "hello world"
        )

        #expect(update == TranscriptUpdate(kind: .final, text: "hello world"))
    }

    @Test(arguments: ["", "   "])
    func emptyStopKeepsLastLiveText(empty: String) {
        let update = NativeASRSession.finalUpdatePreservingLiveText(
            stopUpdate: TranscriptUpdate(kind: .final, text: empty),
            lastLiveText: "hello world"
        )

        #expect(update.kind == .final)
        #expect(update.text == "hello world")
    }

    @Test func nonemptyStopKeepsServerFinal() {
        let update = NativeASRSession.finalUpdatePreservingLiveText(
            stopUpdate: TranscriptUpdate(kind: .final, text: "hello world today"),
            lastLiveText: "hello world"
        )

        #expect(update == TranscriptUpdate(kind: .final, text: "hello world today"))
    }

    @Test func emptyStopWithoutLiveTextStaysEmpty() {
        let update = NativeASRSession.finalUpdatePreservingLiveText(
            stopUpdate: nil,
            lastLiveText: ""
        )

        #expect(update == TranscriptUpdate(kind: .final, text: ""))
    }
}

@Suite("Yuwp build layout")
struct YuwpBuildLayoutTests {
    @Test func developmentASRBinarySearchIncludesSwiftBuildProducts() {
        let root = URL(fileURLWithPath: "/tmp/yuwp-repo", isDirectory: true)
        let paths = YuwpBuildLayout.developmentExecutableCandidates(
            named: "yuwp-asr",
            repositoryRoot: root
        ).map(\.path)

        #expect(paths.contains { $0.hasSuffix(".build/out/Products/Release/yuwp-asr") })
        #expect(paths.contains { $0.hasSuffix(".build/out/Products/Debug/yuwp-asr") })
        #expect(paths.contains { $0.hasSuffix(".build/arm64-apple-macosx/release/yuwp-asr") })
        #expect(paths.contains { $0.hasSuffix(".build/arm64-apple-macosx/debug/yuwp-asr") })
    }
}

@Suite("NativeASRProvider server launch")
struct NativeASRProviderServerLaunchTests {
    @Test func installedAlignerIsPassedToHTTPServer() {
        let arguments = NativeASRProvider.argumentsByAddingAligner(
            to: ["serve", "--transport", "http"],
            alignerModelPath: "/models/aligner"
        )

        #expect(arguments.suffix(2) == ["--aligner-model", "/models/aligner"])
    }

    /// Only ticked models that are on this Mac are kept loaded, and the dictation
    /// model (always loaded) and duplicates are not passed again.
    @Test func keepLoadedIsPassedOnlyForInstalledModels() {
        let installed = ["CohereLabs/cohere-transcribe-2.0": "/models/cohere", "/models/live": "/models/live"]
        let arguments = NativeASRProvider.keepLoadedArguments(
            ["CohereLabs/cohere-transcribe-2.0-nano", "CohereLabs/cohere-transcribe-2.0", "/models/live",
             "CohereLabs/cohere-transcribe-2.0"],
            transcriptionModelPath: "/models/live",
            resolve: { installed[$0] }
        )
        #expect(arguments == ["--keep-loaded", "/models/cohere"])
    }

    /// "Same as live model" passes the dictation model as `--batch-model`, as before the
    /// setting existed, and so does a final pass model that has become the dictation model;
    /// another final pass model on this Mac is passed instead. A missing one falls back to
    /// the dictation model, logged, and with the final pass off neither is passed.
    @Test(arguments: [
        (true, nil, ["--batch-model", "/models/live"], false),
        (true, "CohereLabs/cohere-transcribe-2.0", ["--batch-model", "/models/cohere"], false),
        (true, "mlx-community/Confucius4-R2T2-8bit", ["--batch-model", "/models/live"], false),
        (true, "CohereLabs/cohere-transcribe-2.0-nano", ["--batch-model", "/models/live"], true),
        (false, "CohereLabs/cohere-transcribe-2.0", ["--disable-batch-retranscribe"], false),
        (false, nil, ["--disable-batch-retranscribe"], false),
    ] as [(Bool, String?, [String], Bool)])
    func finalPassModelSettingPicksTheServersBatchModel(
        batchCommitEnabled: Bool, finalPassModel: String?, expected: [String], logsFallback: Bool
    ) {
        let installed = [
            "CohereLabs/cohere-transcribe-2.0": "/models/cohere",
            "mlx-community/Confucius4-R2T2-8bit": "/models/live",
        ]
        var logged: [String] = []
        #expect(NativeASRProvider.batchRoleArguments(
            batchCommitEnabled: batchCommitEnabled,
            finalPassModel: finalPassModel,
            transcriptionModelPath: "/models/live",
            resolve: { installed[$0] },
            log: { logged.append($0) }
        ) == expected)
        #expect(logged.count == (logsFallback ? 1 : 0))
    }

    /// A Cohere download installs a batch model; it never replaces the dictation model.
    @Test func onlyDictationCapableDownloadsBecomeTheDictationModel() {
        #expect(AppDelegate.downloadBecomesDictationModel("mlx-community/Confucius4-R2T2-8bit"))
        #expect(AppDelegate.downloadBecomesDictationModel("someone/custom-qwen3-asr"))
        #expect(!AppDelegate.downloadBecomesDictationModel("CohereLabs/cohere-transcribe-2.0"))
        #expect(!AppDelegate.downloadBecomesDictationModel("CohereLabs/cohere-transcribe-2.0-nano"))
        #expect(!AppDelegate.downloadBecomesDictationModel(NativeASRProvider.defaultAlignerModel))
    }

    @Test func missingAlignerLeavesServerArgumentsUnchanged() {
        let original = ["serve", "--transport", "http"]
        #expect(NativeASRProvider.argumentsByAddingAligner(
            to: original,
            alignerModelPath: nil
        ) == original)
    }
}

@Suite("NativeASRProvider lifecycle")
struct NativeASRProviderLifecycleTests {
    @Test func offModeTransitionsToDisabledSynchronously() async {
        await MainActor.run {
            let provider = NativeASRProvider()
            var states: [ASRServerState] = []

            provider.serverMode = .off
            provider.onStateChange = { states.append($0) }

            provider.start()

            #expect(provider.state == .disabled)
            #expect(states == [.disabled])
        }
    }

    @Test func missingModelSurfacesImmediateErrorAndCallback() async {
        await MainActor.run {
            let provider = NativeASRProvider()
            let missingModel = "missing-model-\(UUID().uuidString)"
            var states: [ASRServerState] = []
            var errors: [String] = []

            provider.transcriptionModel = missingModel
            provider.onStateChange = { states.append($0) }
            provider.onError = { errors.append($0) }

            provider.start()

            #expect(provider.state == .error("Transcription model not found"))
            #expect(states.last == .error("Transcription model not found"))
            #expect(errors == ["Transcription model not found"])
        }
    }
}
