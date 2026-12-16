import ASRIPC
import Foundation
import Testing
@testable import Yuwp
import YuwpModelCatalog

@Suite("SettingsStore")
struct SettingsStoreTests {
    @Test @MainActor func experimentalInsertionTogglesUpdateSnapshotAndCallbacks() {
        let store = SettingsStore(snapshot: makeSnapshot())
        var textFieldValue: Bool?
        var terminalValue: Bool?
        store.onExperimentalDirectTextFieldInsertionChange = { textFieldValue = $0 }
        store.onExperimentalDirectTerminalInsertionChange = { terminalValue = $0 }

        store.setExperimentalDirectTextFieldInsertionEnabled(true)
        store.setExperimentalDirectTerminalInsertionEnabled(true)

        #expect(store.snapshot.experimentalDirectTextFieldInsertionEnabled)
        #expect(store.snapshot.experimentalDirectTerminalInsertionEnabled)
        #expect(textFieldValue == true)
        #expect(terminalValue == true)
    }

    @Test @MainActor func diagnosticLoggingToggleUpdatesSnapshotAndCallback() {
        let store = SettingsStore(snapshot: makeSnapshot())
        var value: Bool?
        store.onDiagnosticLoggingChange = { value = $0 }

        store.setDiagnosticLoggingEnabled(true)

        #expect(store.snapshot.diagnosticLoggingEnabled)
        #expect(value == true)
    }

    @Test @MainActor func dictationLanguageSettingsUpdateSnapshotAndCallbacks() {
        let store = SettingsStore(snapshot: makeSnapshot())
        var mode: DictationLanguageMode?
        var language: String?
        store.onDictationLanguageModeChange = { mode = $0 }
        store.onFixedDictationLanguageChange = { language = $0 }

        store.setDictationLanguageMode(.fixed)
        store.setFixedDictationLanguage("Chinese")

        #expect(store.snapshot.dictationLanguageMode == .fixed)
        #expect(store.snapshot.fixedDictationLanguage == "Chinese")
        #expect(mode == .fixed)
        #expect(language == "Chinese")
    }

    @Test @MainActor func selectingCustomMicPanelSeedsDefaultCustomValues() {
        let store = SettingsStore(snapshot: makeSnapshot())
        var received: MicPanelAnimationConfig?
        store.onMicPanelAnimationChange = { received = $0 }

        store.setMicPanelAnimationSelection(.custom)

        #expect(store.snapshot.micPanelAnimation.selection == .custom)
        #expect(store.snapshot.micPanelAnimation.custom == .default)
        #expect(received?.selection == .custom)
        #expect(received?.custom == .default)
    }

    @Test @MainActor func updatingCustomMicPanelClampsValues() {
        let store = SettingsStore(snapshot: makeSnapshot())

        store.updateMicPanelAnimationCustom {
            $0.smoothingAttack = 9
            $0.glowAlphaScale = -1
        }

        #expect(store.snapshot.micPanelAnimation.selection == .custom)
        #expect(store.snapshot.micPanelAnimation.custom?.smoothingAttack == 1.0)
        #expect(store.snapshot.micPanelAnimation.custom?.glowAlphaScale == 0.0)
    }

    @Test @MainActor func invalidServerPortShowsInlineMessageWithoutCallingHandler() {
        let store = SettingsStore(snapshot: makeSnapshot())
        var receivedPort: UInt16?
        store.onServerPortChange = { receivedPort = $0 }

        for draft in ["70000", "0", "abc", ""] {
            store.serverPortDraft = draft
            store.applyServerPortDraft()
            #expect(store.serverPortValidationMessage != nil)
            #expect(!store.canApplyServerPortDraft)
        }
        #expect(receivedPort == nil)

        store.serverPortDraft = " 7940 "
        #expect(store.serverPortValidationMessage == nil)
        store.applyServerPortDraft()
        #expect(receivedPort == 7940)
        #expect(store.serverPortDraft == "7940")
    }

    @Test @MainActor func unchangedServerPortIsNotReapplied() {
        let store = SettingsStore(snapshot: makeSnapshot())
        var receivedPort: UInt16?
        store.onServerPortChange = { receivedPort = $0 }

        store.applyServerPortDraft()

        #expect(!store.canApplyServerPortDraft)
        #expect(receivedPort == nil)
    }

    @Test @MainActor func chimeOtherAndCustomWithoutFileAskForAFile() {
        let store = SettingsStore(snapshot: makeSnapshot())
        var chooseRoles: [DictationChimeRole] = []
        var receivedStart: DictationChimeConfig?
        store.onChooseCustomChime = { chooseRoles.append($0) }
        store.onStartChimeChange = { receivedStart = $0 }

        store.selectChime(SettingsStore.otherChoiceTag, for: .start)
        store.selectChime(DictationChimeSelection.custom.rawValue, for: .stop)
        store.selectChime(DictationChimeSelection.none.rawValue, for: .start)

        #expect(chooseRoles == [.start, .stop])
        #expect(receivedStart?.selection == DictationChimeSelection.none)
    }

    @Test @MainActor func chimeSelectionAndPreviewRouteByRole() {
        let store = SettingsStore(snapshot: makeSnapshot())
        var receivedStart: DictationChimeConfig?
        var receivedStop: DictationChimeConfig?
        var previewRole: DictationChimeRole?
        var previewConfig: DictationChimeConfig?

        store.onStartChimeChange = { receivedStart = $0 }
        store.onStopChimeChange = { receivedStop = $0 }
        store.onPreviewChime = { role, config in
            previewRole = role
            previewConfig = config
        }

        store.setChimeSelection(.soft, for: .start)
        store.setChimeSelection(.mechanical, for: .stop)
        store.previewChime(.stop)

        #expect(store.snapshot.startChime.selection == .soft)
        #expect(store.snapshot.stopChime.selection == .mechanical)
        #expect(receivedStart?.selection == .soft)
        #expect(receivedStop?.selection == .mechanical)
        #expect(previewRole == .stop)
        #expect(previewConfig?.selection == .mechanical)
    }

    @Test @MainActor func downloadableModelsIncludeR2T2AndQwen() {
        let repoIds = DownloadableASRModel.supported.map(\.repoId)
        #expect(repoIds.contains("mlx-community/Qwen3-ASR-0.6B-4bit"))
        #expect(repoIds.contains("mlx-community/Qwen3-ASR-1.7B-bf16"))
        #expect(repoIds.contains("mlx-community/Confucius4-R2T2-8bit"))
        #expect(repoIds.contains("mlx-community/Confucius4-R2T2-bf16"))
    }

    @Test @MainActor func modelMenuSplitsInstalledAndDownloadableModels() {
        var snapshot = makeSnapshot(transcriptionModel: "mlx-community/Confucius4-R2T2-8bit")
        snapshot.installedModelRepoIds = ["mlx-community/Confucius4-R2T2-8bit", "mlx-community/Qwen3-ASR-0.6B-4bit"]
        snapshot.transcriptionModelInstalled = true
        let store = SettingsStore(snapshot: snapshot)

        let installed = store.installedModelChoices.map(\.spec)
        let downloadable = store.downloadableModelChoices.map(\.spec)
        #expect(installed == ["mlx-community/Qwen3-ASR-0.6B-4bit", "mlx-community/Confucius4-R2T2-8bit"])
        #expect(Set(installed + downloadable) == Set(
            DownloadableASRModel.supported.filter { $0.canLive && !$0.finalPassDownload }.map(\.repoId)
        ))
        #expect(Set(installed).isDisjoint(with: downloadable))
    }

    /// The dictation model leads the Models list and is always in memory; other
    /// installed models can be kept in memory; Cohere models not yet on this Mac
    /// offer a download.
    @Test @MainActor func modelsListKeepsInstalledModelsInMemoryAndOffersCohereDownloads() {
        var snapshot = makeSnapshot(transcriptionModel: "mlx-community/Confucius4-R2T2-8bit")
        snapshot.installedModelRepoIds = ["mlx-community/Confucius4-R2T2-8bit", "CohereLabs/cohere-transcribe-2.0"]
        snapshot.modelListDownload = ModelDownloadActivity(repoId: "CohereLabs/cohere-transcribe-2.0-nano", status: "40%")
        let store = SettingsStore(snapshot: snapshot)
        var changes: [[String]] = []
        store.onKeepLoadedModelsChange = { changes.append($0) }

        #expect(store.modelListRows.map(\.state) == [
            .dictation, .installed(keptLoaded: false), .downloading(status: "40%"),
        ])
        #expect(store.modelListRows.map(\.repoId) == [
            "mlx-community/Confucius4-R2T2-8bit", "CohereLabs/cohere-transcribe-2.0", "CohereLabs/cohere-transcribe-2.0-nano",
        ])

        store.setKeepLoaded(true, repoId: "CohereLabs/cohere-transcribe-2.0")
        #expect(store.modelListRows[1].state == .installed(keptLoaded: true))
        store.setKeepLoaded(false, repoId: "CohereLabs/cohere-transcribe-2.0")
        #expect(changes == [["CohereLabs/cohere-transcribe-2.0"], []])
    }

    /// The final pass picker offers the installed models that can run it, Cohere's
    /// batch-only ones included, never the dictation model itself; a chosen model that
    /// is gone stays listed as missing. The chosen one is always in memory.
    @Test @MainActor func finalPassModelPickerOffersInstalledBatchModels() {
        let (twoB, nano) = ("CohereLabs/cohere-transcribe-2.0", "CohereLabs/cohere-transcribe-2.0-nano")
        var snapshot = makeSnapshot(transcriptionModel: "mlx-community/Confucius4-R2T2-8bit")
        snapshot.installedModelRepoIds = ["mlx-community/Confucius4-R2T2-8bit", twoB, nano]
        var store = SettingsStore(snapshot: snapshot)
        var changes: [String?] = []
        store.onFinalPassModelChange = { changes.append($0) }

        #expect(store.finalPassModelChoices.map(\.spec) == [twoB, nano])
        store.setFinalPassModel(twoB)
        #expect(store.modelListRows.first { $0.repoId == twoB }?.state == .finalPass)
        #expect(store.modelListRows.first { $0.repoId == nano }?.state == .installed(keptLoaded: false))
        store.setFinalPassModel(nil)
        #expect(changes == [twoB, nil])

        snapshot.installedModelRepoIds = ["mlx-community/Confucius4-R2T2-8bit"]
        snapshot.finalPassModel = twoB
        store = SettingsStore(snapshot: snapshot)
        #expect(store.finalPassModelChoices.map(\.spec) == [twoB])
        #expect(store.finalPassModelChoices.first?.title.hasSuffix("(missing)") == true)
    }

    /// A final pass model that later became the dictation model reads as "Same as live
    /// model": the server reuses the live model then, so Settings neither lists it as
    /// missing nor promises a pass that replaces the live text.
    @Test @MainActor func aFinalPassModelThatIsTheDictationModelReadsAsSameAsLive() {
        let (r2t2, twoB) = ("mlx-community/Confucius4-R2T2-8bit", "CohereLabs/cohere-transcribe-2.0")
        var snapshot = makeSnapshot(transcriptionModel: r2t2)
        snapshot.installedModelRepoIds = [r2t2, twoB]
        snapshot.finalPassModel = r2t2
        let store = SettingsStore(snapshot: snapshot)

        #expect(store.finalPassModel == nil)
        #expect(store.finalPassModelChoices.map(\.spec) == [twoB])
        #expect(store.finalPassModelDescriptionText == "The dictation model checks its own text.")
    }

    /// A dictation model chosen as a local folder of a catalog model is listed once.
    @Test @MainActor func aDictationFolderOfACatalogModelIsListedOnce() {
        let folder = "/Users/me/Library/Application Support/Yuwp/models/mlx-community--Confucius4-R2T2-8bit"
        var snapshot = makeSnapshot(transcriptionModel: folder)
        snapshot.installedModelRepoIds = ["mlx-community/Confucius4-R2T2-8bit", "CohereLabs/cohere-transcribe-2.0"]
        let rows = SettingsStore(snapshot: snapshot).modelListRows.filter { $0.state != .downloadable }

        #expect(rows.map(\.repoId) == [folder, "CohereLabs/cohere-transcribe-2.0"])
        #expect(rows.first?.title == ASRModelCatalog.entry(named: "r2t2-8bit")?.label)
    }

    /// Cohere Transcribe 2 and Nano download from the Models list, never from the
    /// dictation picker; once on this Mac the picker offers them.
    @Test @MainActor func cohereDictatesOnceTheModelsListInstalledIt() {
        let cohere = ["CohereLabs/cohere-transcribe-2.0", "CohereLabs/cohere-transcribe-2.0-nano"]
        var snapshot = makeSnapshot()
        snapshot.transcriptionModelInstalled = true
        let absent = SettingsStore(snapshot: snapshot)
        #expect(Set((absent.installedModelChoices + absent.downloadableModelChoices).map(\.spec)).isDisjoint(with: cohere))

        snapshot.installedModelRepoIds = Set(cohere)
        let installed = SettingsStore(snapshot: snapshot)
        #expect(Set(installed.installedModelChoices.map(\.spec)).isSuperset(of: cohere))
    }

    @Test @MainActor func customModelStaysInMenuAndIsMarkedMissing() {
        var snapshot = makeSnapshot(transcriptionModel: "/tmp/yuwp-tests-no-such-model")
        snapshot.transcriptionModelInstalled = false
        let store = SettingsStore(snapshot: snapshot)

        #expect(store.installedModelChoices.last?.spec == "/tmp/yuwp-tests-no-such-model")
        #expect(store.installedModelChoices.last?.title.hasSuffix("(missing)") == true)
    }

    @Test @MainActor func selectingModelsSwitchesDownloadsOrAsksForOther() {
        var snapshot = makeSnapshot()
        snapshot.installedModelRepoIds = ["mlx-community/Qwen3-ASR-0.6B-4bit", "mlx-community/Confucius4-R2T2-8bit"]
        snapshot.transcriptionModelInstalled = true
        let store = SettingsStore(snapshot: snapshot)
        var applied: [String] = []
        var downloaded: [String] = []
        store.onApplyModelSpec = { applied.append($0) }
        store.onDownloadModel = { downloaded.append($0) }

        #expect(!store.selectModel("mlx-community/Qwen3-ASR-0.6B-4bit"))
        #expect(!store.selectModel("mlx-community/Confucius4-R2T2-8bit"))
        #expect(!store.selectModel("mlx-community/Qwen3-ASR-1.7B-bf16"))
        #expect(store.selectModel(SettingsStore.otherChoiceTag))

        #expect(applied == ["mlx-community/Confucius4-R2T2-8bit"])
        #expect(downloaded == ["mlx-community/Qwen3-ASR-1.7B-bf16"])
    }

    @Test func recommendedModelFollowsMemory() {
        let gib: UInt64 = 1 << 30
        #expect(DownloadableASRModel.recommendedRepoId(physicalMemory: 8 * gib) == "mlx-community/Qwen3-ASR-0.6B-4bit")
        #expect(DownloadableASRModel.recommendedRepoId(physicalMemory: 16 * gib) == "mlx-community/Qwen3-ASR-1.7B-bf16")
        #expect(DownloadableASRModel.recommendedRepoId(physicalMemory: 512 * gib) == "mlx-community/Qwen3-ASR-1.7B-bf16")
        for memory in [8 * gib, 64 * gib] {
            let repoId = DownloadableASRModel.recommendedRepoId(physicalMemory: memory)
            #expect(DownloadableASRModel.supported.contains { $0.repoId == repoId })
        }
    }

    @Test @MainActor func onlyTheRecommendedModelIsMarked() {
        var snapshot = makeSnapshot()
        snapshot.installedModelRepoIds = ["mlx-community/Qwen3-ASR-0.6B-4bit"]
        snapshot.transcriptionModelInstalled = true
        snapshot.recommendedModelRepoId = "mlx-community/Qwen3-ASR-1.7B-bf16"
        let store = SettingsStore(snapshot: snapshot)

        let marked = (store.installedModelChoices + store.downloadableModelChoices)
            .filter { $0.title.contains("Recommended for this Mac") }
            .map(\.spec)
        #expect(marked == ["mlx-community/Qwen3-ASR-1.7B-bf16"])
    }

    @Test @MainActor func missingConfiguredModelOffersDownloadOfThatModel() {
        var snapshot = makeSnapshot(transcriptionModel: "mlx-community/Confucius4-R2T2-8bit")
        snapshot.installedModelRepoIds = ["mlx-community/Qwen3-ASR-0.6B-4bit"]
        snapshot.transcriptionModelInstalled = false
        snapshot.recommendedModelRepoId = "mlx-community/Qwen3-ASR-1.7B-bf16"
        let store = SettingsStore(snapshot: snapshot)
        var downloaded: [String] = []
        store.onDownloadModel = { downloaded.append($0) }

        #expect(store.modelDownloadRepoId == "mlx-community/Confucius4-R2T2-8bit")
        #expect(store.modelDownloadButtonTitle == "Download")
        #expect(store.installedModelChoices.map(\.spec) == ["mlx-community/Qwen3-ASR-0.6B-4bit"])
        store.downloadMissingModel()
        #expect(downloaded == ["mlx-community/Confucius4-R2T2-8bit"])

        snapshot.transcriptionDownloadStatus = "Confucius4-R2T2-8bit 10% — Downloading…"
        snapshot.isModelDownloadInProgress = true
        store.sync(snapshot)
        #expect(store.modelDownloadButtonTitle == "Downloading…")
        store.downloadMissingModel()
        #expect(downloaded.count == 1)

        snapshot.transcriptionDownloadStatus = nil
        snapshot.isModelDownloadInProgress = false
        snapshot.transcriptionModelInstalled = true
        store.sync(snapshot)
        #expect(store.modelDownloadRepoId == nil)

        let missingFolder = makeSnapshot(transcriptionModel: "/tmp/yuwp-tests-no-such-model")
        #expect(SettingsStore(snapshot: missingFolder).modelDownloadRepoId == nil)
    }

    @Test @MainActor func firstDownloadGetsTheRecommendedModel() {
        var snapshot = makeSnapshot()
        snapshot.installedModelRepoIds = []
        snapshot.transcriptionModelInstalled = false
        snapshot.recommendedModelRepoId = "mlx-community/Qwen3-ASR-1.7B-bf16"
        let store = SettingsStore(snapshot: snapshot)
        var downloaded: [String] = []
        store.onDownloadModel = { downloaded.append($0) }

        #expect(store.modelDownloadRepoId == "mlx-community/Qwen3-ASR-1.7B-bf16")
        #expect(store.modelDownloadButtonTitle == "Download Recommended")
        store.downloadMissingModel()
        #expect(downloaded == ["mlx-community/Qwen3-ASR-1.7B-bf16"])

        snapshot.transcriptionDownloadStatus = "Qwen3-ASR-1.7B-bf16 10% — Downloading…"
        snapshot.isModelDownloadInProgress = true
        store.sync(snapshot)
        #expect(store.modelDownloadButtonTitle == "Downloading…")
        store.downloadMissingModel()
        #expect(downloaded.count == 1)
    }

    @Test @MainActor func longVocabularyShowsPreviewUntilShowAll() {
        var snapshot = makeSnapshot()
        snapshot.vocabularyHints = (1...60).map { "Phrase number \($0)" }
        let store = SettingsStore(snapshot: snapshot)

        #expect(store.vocabularyNeedsShowAll)
        #expect(store.vocabularyText(showingAll: false).count < store.vocabularyText(showingAll: true).count)
        #expect(store.vocabularyText(showingAll: true) == snapshot.vocabularyHints.joined(separator: ", "))

        snapshot.vocabularyHints = ["Yuwp", "Oppi"]
        store.sync(snapshot)
        #expect(!store.vocabularyNeedsShowAll)
        #expect(store.vocabularyText(showingAll: false) == "Yuwp, Oppi")
    }

    @Test @MainActor func vocabularyCopyNamesTheEditCommandAndFile() {
        var snapshot = makeSnapshot()
        snapshot.vocabularyFilePath = NSHomeDirectory() + "/Library/Application Support/Yuwp/dictionary.json"
        snapshot.vocabularyToolPath = "/Applications/Yuwp.app/Contents/MacOS/yuwp-asr"
        let store = SettingsStore(snapshot: snapshot)

        #expect(store.vocabularyHintsStatusText.hasPrefix(
            "No phrases yet. Yuwp sends its dictionary, then Oppi's global list, as recognition hints with every dictation"
        ))
        #expect(store.vocabularyEditText == """
        /Applications/Yuwp.app/Contents/MacOS/yuwp-asr dict add "Phrase"
        /Applications/Yuwp.app/Contents/MacOS/yuwp-asr dict remove "Phrase"
        /Applications/Yuwp.app/Contents/MacOS/yuwp-asr dict list
        File: ~/Library/Application Support/Yuwp/dictionary.json
        """)

        snapshot.vocabularyHints = ["Fable", "Oppi"]
        snapshot.vocabularyToolPath = "/Volumes/My Disk/Yuwp.app/Contents/MacOS/yuwp-asr"
        store.sync(snapshot)
        #expect(store.vocabularyHintsStatusText.hasPrefix("2 phrases from Yuwp's dictionary"))
        #expect(store.vocabularyEditText.hasPrefix("'/Volumes/My Disk/Yuwp.app/Contents/MacOS/yuwp-asr' dict add"))
    }

    @Test @MainActor func languagePopUpMapsToModeAndFixedLanguage() {
        let store = SettingsStore(snapshot: makeSnapshot())
        var modes: [DictationLanguageMode] = []
        var languages: [String] = []
        store.onDictationLanguageModeChange = { modes.append($0) }
        store.onFixedDictationLanguageChange = { languages.append($0) }

        store.setLanguageChoice(.fixed("Chinese"))
        #expect(store.languageChoice == .fixed("Chinese"))
        store.setLanguageChoice(.followInputSource)
        #expect(store.languageChoice == .followInputSource)
        store.setLanguageChoice(.automatic)
        #expect(store.languageChoice == .automatic)

        #expect(modes == [.fixed, .followInputSource, .mixed])
        #expect(languages == ["Chinese"])
    }

    @Test @MainActor func alignerDownloadStatusShowsInWordTimestampsRow() {
        var snapshot = makeSnapshot()
        snapshot.alignerDownloadStatus = "Word-level alignment model 55% — Downloading model.safetensors…"
        snapshot.isModelDownloadInProgress = true

        let store = SettingsStore(snapshot: snapshot)

        #expect(store.modelStatusText != snapshot.alignerDownloadStatus)
        #expect(store.alignerDescriptionText == snapshot.alignerDownloadStatus)
        #expect(store.alignerDownloadButtonTitle == "Downloading…")
        #expect(!store.canDownloadAligner)
    }

    @Test @MainActor func wordTimestampsSayHTTPOnlyUnderStandardIO() {
        var snapshot = makeSnapshot()
        snapshot.asrTransport = .stdio
        #expect(SettingsStore(snapshot: snapshot).alignerDescriptionText.contains("Network (HTTP)"))

        snapshot.asrTransport = .http
        #expect(!SettingsStore(snapshot: snapshot).alignerDescriptionText.contains("Network (HTTP)"))
    }

    @Test @MainActor func serverRestartIsReportedInline() {
        var snapshot = makeSnapshot()
        snapshot.providerState = .ready
        let store = SettingsStore(snapshot: snapshot)
        #expect(store.serverActivityText == nil)

        snapshot.providerState = .starting
        store.sync(snapshot)
        #expect(store.serverActivityText?.inProgress == true)

        snapshot.providerState = .ready
        store.sync(snapshot)
        #expect(store.serverActivityText?.text == "Transcription server ready.")

        snapshot.providerState = .error("Transcription model not found")
        store.sync(snapshot)
        #expect(store.serverActivityText?.isError == true)
    }

    @Test @MainActor func serverReadyStatusClearsWhenWindowCloses() {
        var snapshot = makeSnapshot()
        snapshot.providerState = .starting
        let store = SettingsStore(snapshot: snapshot)
        store.isWindowVisible = true
        snapshot.providerState = .ready
        store.sync(snapshot)
        #expect(store.serverActivityText?.text == "Transcription server ready.")

        store.isWindowVisible = false

        #expect(store.serverActivityText == nil)
    }

    @Test @MainActor func dictationServerEndpointFollowsModeAndTransport() {
        var snapshot = makeSnapshot()
        snapshot.providerState = .ready
        snapshot.asrTransport = .http
        #expect(SettingsStore(snapshot: snapshot).dictationServerStatusText == "Ready on 127.0.0.1:7936")

        snapshot.asrTransport = .stdio
        #expect(SettingsStore(snapshot: snapshot).dictationServerStatusText == "Ready over Standard I/O")

        snapshot.serverMode = .allInterfaces
        #expect(SettingsStore(snapshot: snapshot).dictationServerStatusText == "Ready on 0.0.0.0:7936")
    }

    @Test @MainActor func setASRTransportUpdatesSnapshotAndCallback() {
        let store = SettingsStore(snapshot: makeSnapshot())
        var callback: ASRIPCTransport?
        store.onASRTransportChange = { callback = $0 }

        store.setASRTransport(.stdio)

        #expect(store.snapshot.asrTransport == .stdio)
        #expect(callback == .stdio)
    }

    private func makeSnapshot(transcriptionModel: String = "mlx-community/Qwen3-ASR-0.6B-4bit") -> SettingsSnapshot {
        SettingsSnapshot(
            dictationBinding: .ctrlBacktick,
            audioInputSelection: .systemDefault,
            availableAudioInputs: [],
            dictationLanguageMode: .mixed,
            fixedDictationLanguage: "English",
            supportedDictationLanguages: DictationLanguageCatalog.fallbackSupportedLanguages,
            serverMode: .localhost,
            serverPort: 7936,
            asrTransport: .http,
            transcriptionModel: transcriptionModel,
            batchCommitEnabled: true,
            transcriptionDownloadStatus: nil,
            alignerDownloadStatus: nil,
            isModelDownloadInProgress: false,
            alignerModelRepoId: "mlx-community/Qwen3-ForcedAligner-0.6B-8bit",
            alignerInstalled: false,
            saveRecordings: false,
            diagnosticLoggingEnabled: false,
            recordingsDir: FileManager.default.temporaryDirectory.appendingPathComponent("yuwp-tests-recordings", isDirectory: true),
            usingDefaultRecordingsDir: true,
            micPanelAnimation: .default,
            startChime: .default,
            stopChime: .default
        )
    }
}
