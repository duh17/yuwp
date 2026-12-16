import ASRIPC
import Combine
import Foundation
import YuwpModelCatalog

struct SettingsSnapshot: Sendable, Equatable {
    var dictationBinding: KeyBinding
    var dictationHoldToTalk: Bool = false
    var audioInputSelection: AudioInputSelection
    var availableAudioInputs: [AudioInputDeviceDescriptor]
    var dictationLanguageMode: DictationLanguageMode
    var fixedDictationLanguage: String
    var supportedDictationLanguages: [String]
    var experimentalDirectTextFieldInsertionEnabled: Bool = false
    var experimentalDirectTerminalInsertionEnabled: Bool = false

    var serverMode: ServerMode
    var serverPort: UInt16
    var asrTransport: ASRIPCTransport
    var providerState: ASRServerState = .stopped

    var transcriptionModel: String
    /// Repo ids from `DownloadableASRModel.supported` that resolve to a local model.
    var installedModelRepoIds: Set<String> = []
    /// `DownloadableASRModel.recommendedRepoId` for this Mac's memory.
    var recommendedModelRepoId: String?
    var transcriptionModelInstalled: Bool = false
    /// Repo ids the server keeps in memory beside the dictation model.
    var keepLoadedModels: [String] = []
    /// A batch-only model downloading from the Models list.
    var modelListDownload: ModelDownloadActivity?
    var batchCommitEnabled: Bool
    /// The model that runs the final pass; nil runs it on the dictation model.
    var finalPassModel: String? = nil
    var transcriptionDownloadStatus: String?
    var alignerDownloadStatus: String?
    var isModelDownloadInProgress: Bool
    var alignerModelRepoId: String
    var alignerInstalled: Bool

    var saveRecordings: Bool
    var diagnosticLoggingEnabled: Bool
    var recordingsDir: URL
    var usingDefaultRecordingsDir: Bool

    var micPanelAnimation: MicPanelAnimationConfig
    var startChime: DictationChimeConfig
    var stopChime: DictationChimeConfig
    var vocabularyHints: [String] = []
    /// Yuwp's dictionary file, which `yuwp-asr dict` edits.
    var vocabularyFilePath = ""
    /// The yuwp-asr binary Settings tells people to run.
    var vocabularyToolPath = "yuwp-asr"
}

/// Which models are on this Mac, as Settings shows them. The app reads the disk for this only when
/// Settings opens, after a download and on a model change.
struct SettingsInstalledModels: Equatable {
    var repoIds: Set<String> = []
    var transcriptionModelInstalled = false
    var alignerInstalled = false
}

/// One entry in the Transcription model pop-up.
struct TranscriptionModelChoice: Equatable, Identifiable {
    let spec: String
    let title: String
    var id: String { spec }
}

/// One row of the Transcription pane's Models list.
struct ModelListRow: Equatable, Identifiable {
    enum State: Equatable {
        /// The dictation model, always in memory.
        case dictation
        /// The final pass model, always in memory while the final pass is on.
        case finalPass
        case installed(keptLoaded: Bool)
        case downloadable
        case downloading(status: String)
    }

    let repoId: String
    let title: String
    let state: State
    var id: String { repoId }
}

/// One entry in the Language pop-up: a language mode, or a fixed language.
enum DictationLanguageChoice: Hashable {
    case automatic
    case followInputSource
    case fixed(String)
}

/// A local server's reachability, probed only while the Advanced pane is visible.
enum LocalServerReachability: Equatable {
    case unknown
    case running
    case notRunning
}

@MainActor
final class SettingsStore: ObservableObject {
    /// Pop-up tag for the "Other…" item of the model and sound pop-ups.
    static let otherChoiceTag = "__other__"
    static let speechServerPort: UInt16 = 7937
    static let dramaServerPort: UInt16 = 7938

    @Published private(set) var snapshot: SettingsSnapshot
    @Published var serverPortDraft: String
    @Published var transcriptionModelDraft: String
    @Published var isWindowVisible = false {
        didSet {
            if !isWindowVisible { clearServerRestart() }
        }
    }
    /// The tallest a pane may be and still fit the window on its screen; taller panes scroll.
    @Published var maxPaneHeight: CGFloat = .infinity
    @Published private(set) var speechServer: LocalServerReachability = .unknown
    @Published private(set) var dramaServer: LocalServerReachability = .unknown
    /// Set once the transcription server is seen starting, so the pane can confirm the restart;
    /// cleared a few seconds after it is ready and when the window closes.
    @Published private(set) var observedServerRestart = false
    private var serverReadyDismissal: Task<Void, Never>?
    static let serverReadyStatusDuration: Duration = .seconds(4)
    /// About three lines of the Vocabulary row; "Show All" reveals the rest.
    static let vocabularyPreviewCharacters = 200

    var onDictationBindingChange: ((KeyBinding) -> Void)?
    var onDictationBindingRecordingChange: ((Bool) -> Void)?
    var onDictationHoldToTalkChange: ((Bool) -> Void)?
    var onAudioInputSelectionChange: ((AudioInputSelection) -> Void)?
    var onDictationLanguageModeChange: ((DictationLanguageMode) -> Void)?
    var onFixedDictationLanguageChange: ((String) -> Void)?
    var onExperimentalDirectTextFieldInsertionChange: ((Bool) -> Void)?
    var onExperimentalDirectTerminalInsertionChange: ((Bool) -> Void)?
    var onServerModeChange: ((ServerMode) -> Void)?
    var onASRTransportChange: ((ASRIPCTransport) -> Void)?
    var onServerPortChange: ((UInt16) -> Void)?
    var onSaveRecordingsChange: ((Bool) -> Void)?
    var onDiagnosticLoggingChange: ((Bool) -> Void)?
    var onShowLogs: (() -> Void)?
    var onChooseRecordingsDirectory: (() -> Void)?
    var onResetRecordingsDirectory: (() -> Void)?
    var onRevealRecordingsDirectory: (() -> Void)?
    var onChooseModelDirectory: (() -> Void)?
    var onBatchCommitChange: ((Bool) -> Void)?
    var onFinalPassModelChange: ((String?) -> Void)?
    var onKeepLoadedModelsChange: (([String]) -> Void)?
    var onApplyModelSpec: ((String) -> Void)?
    var onDownloadModel: ((String) -> Void)?
    var onMicPanelAnimationChange: ((MicPanelAnimationConfig) -> Void)?
    var onStartChimeChange: ((DictationChimeConfig) -> Void)?
    var onStopChimeChange: ((DictationChimeConfig) -> Void)?
    var onChooseCustomChime: ((DictationChimeRole) -> Void)?
    var onPreviewChime: ((DictationChimeRole, DictationChimeConfig) -> Void)?

    init(snapshot: SettingsSnapshot) {
        self.snapshot = snapshot
        self.serverPortDraft = "\(snapshot.serverPort)"
        self.transcriptionModelDraft = snapshot.transcriptionModel
        self.observedServerRestart = snapshot.providerState == .starting
    }

    func sync(_ snapshot: SettingsSnapshot) {
        let previous = self.snapshot
        guard snapshot != previous else { return }
        self.snapshot = snapshot

        if serverPortDraft == "\(previous.serverPort)" {
            serverPortDraft = "\(snapshot.serverPort)"
        }
        if transcriptionModelDraft == previous.transcriptionModel {
            transcriptionModelDraft = snapshot.transcriptionModel
        }
        if snapshot.providerState == .starting {
            serverReadyDismissal?.cancel()
            observedServerRestart = true
        } else if observedServerRestart, snapshot.providerState == .ready, previous.providerState != .ready {
            serverReadyDismissal = Task { [weak self] in
                try? await Task.sleep(for: Self.serverReadyStatusDuration)
                guard !Task.isCancelled else { return }
                self?.observedServerRestart = false
            }
        }
    }

    private func clearServerRestart() {
        serverReadyDismissal?.cancel()
        serverReadyDismissal = nil
        observedServerRestart = false
    }

    // MARK: - General

    var audioInputSelections: [AudioInputSelection] {
        var selections: [AudioInputSelection] = [.systemDefault] + snapshot.availableAudioInputs.map(\.selection)
        if case .device = snapshot.audioInputSelection,
           !snapshot.availableAudioInputs.contains(where: { $0.selection == snapshot.audioInputSelection }) {
            selections.append(snapshot.audioInputSelection)
        }
        return selections
    }

    var audioInputDescriptionText: String {
        switch snapshot.audioInputSelection {
        case .systemDefault:
            if let defaultDevice = snapshot.availableAudioInputs.first(where: \.isDefault) {
                return "Follows the macOS default input, now \(defaultDevice.detailText)."
            }
            return "Follows the macOS default input."
        case .device(let uid):
            if snapshot.availableAudioInputs.contains(where: { $0.uid == uid }) {
                return ""
            }
            return "This microphone is disconnected. Yuwp uses the system default until it returns."
        }
    }

    var micPanelAnimationSelection: MicPanelAnimationSelection {
        snapshot.micPanelAnimation.selection
    }

    var micPanelAnimationCustom: MicPanelAnimationCustom {
        snapshot.micPanelAnimation.customOrDefault
    }

    func chimeConfig(for role: DictationChimeRole) -> DictationChimeConfig {
        switch role {
        case .start: snapshot.startChime
        case .stop: snapshot.stopChime
        }
    }

    /// The name of the imported sound, offered in the pop-up once one exists.
    func customChimeDisplayName(for role: DictationChimeRole) -> String? {
        chimeConfig(for: role).customAsset?.displayName
    }

    // MARK: - Transcription

    /// Models that can dictate; batch-only ones never appear in the dictation picker.
    private var dictationModels: [DownloadableASRModel] {
        DownloadableASRModel.supported.filter(\.canLive)
    }

    var installedModelChoices: [TranscriptionModelChoice] {
        var choices = dictationModels
            .filter { snapshot.installedModelRepoIds.contains($0.repoId) }
            .map { TranscriptionModelChoice(spec: $0.repoId, title: choiceTitle($0)) }
        let current = snapshot.transcriptionModel
        if !DownloadableASRModel.supported.contains(where: { $0.repoId == current }) {
            let name = ModelLocator.displayName(for: current)
            choices.append(TranscriptionModelChoice(
                spec: current,
                title: snapshot.transcriptionModelInstalled ? name : "\(name) (missing)"
            ))
        }
        return choices
    }

    /// Final pass models (Cohere) download from the Models list, not from the picker.
    var downloadableModelChoices: [TranscriptionModelChoice] {
        dictationModels
            .filter { !snapshot.installedModelRepoIds.contains($0.repoId) && !$0.finalPassDownload }
            .map { TranscriptionModelChoice(spec: $0.repoId, title: choiceTitle($0) + "…") }
    }

    private func choiceTitle(_ model: DownloadableASRModel) -> String {
        model.repoId == snapshot.recommendedModelRepoId ? "\(model.label) — Recommended for this Mac" : model.label
    }

    var modelStatusText: String {
        if let status = snapshot.transcriptionDownloadStatus {
            return status
        }
        if !snapshot.transcriptionModelInstalled {
            let name = ModelLocator.displayName(for: snapshot.transcriptionModel)
            if recommendsInsteadOfConfigured {
                return "\(name) is not on this Mac. Download the recommended model, or choose another."
            }
            return configuredModelDownloadRepoId == nil
                ? "\(name) is not on this Mac. Choose another model."
                : "\(name) is not on this Mac. Download it, or choose another model."
        }
        return "Choosing a model that isn't on this Mac downloads it first."
    }

    /// True when this Mac has no ASR model at all, so the row offers the model marked "Recommended
    /// for this Mac" instead of the configured one.
    private var recommendsInsteadOfConfigured: Bool {
        !dictationModels.contains { snapshot.installedModelRepoIds.contains($0.repoId) }
            && !snapshot.transcriptionModelInstalled
            && snapshot.recommendedModelRepoId != nil
    }

    /// The configured model when it is a Hugging Face repo id that isn't on this Mac yet.
    private var configuredModelDownloadRepoId: String? {
        guard !snapshot.transcriptionModelInstalled, ModelLocator.isRepoId(snapshot.transcriptionModel) else { return nil }
        return snapshot.transcriptionModel
    }

    /// The model the row's Download button gets: the recommended one when no ASR model is on this Mac,
    /// otherwise the configured model.
    var modelDownloadRepoId: String? {
        recommendsInsteadOfConfigured ? snapshot.recommendedModelRepoId : configuredModelDownloadRepoId
    }

    var modelDownloadButtonTitle: String {
        guard snapshot.transcriptionDownloadStatus == nil else { return "Downloading…" }
        return recommendsInsteadOfConfigured ? "Download Recommended" : "Download"
    }

    var canDownloadModel: Bool {
        modelDownloadRepoId != nil && !snapshot.isModelDownloadInProgress
    }

    func downloadMissingModel() {
        guard canDownloadModel, let repoId = modelDownloadRepoId else { return }
        downloadModel(repoId: repoId)
    }

    /// Installed models switch at once, others download first, and "Other…" asks for a folder or repo id.
    /// Returns true when the caller should ask for a custom model.
    @discardableResult
    func selectModel(_ spec: String) -> Bool {
        if spec == Self.otherChoiceTag {
            transcriptionModelDraft = snapshot.transcriptionModel
            return true
        }
        guard spec != snapshot.transcriptionModel || !snapshot.transcriptionModelInstalled else { return false }
        if snapshot.installedModelRepoIds.contains(spec) || !DownloadableASRModel.supported.contains(where: { $0.repoId == spec }) {
            onApplyModelSpec?(spec)
        } else {
            downloadModel(repoId: spec)
        }
        return false
    }

    /// The catalog entry of the dictation model, also when it is a local folder of one.
    private var dictationEntry: ASRModelCatalogEntry? {
        let dictation = snapshot.transcriptionModel
        return ASRModelCatalog.entries.first { $0.repoId == dictation }
            ?? ASRModelCatalog.entry(forDirectoryPath: dictation)
    }

    /// The final pass model as the server runs it: nil ("Same as live model") also when the
    /// chosen model has since become the dictation model.
    var finalPassModel: String? {
        guard let model = snapshot.finalPassModel, model != snapshot.transcriptionModel else { return nil }
        if let dictationEntry, ASRModelCatalog.entry(named: model)?.repoId == dictationEntry.repoId { return nil }
        return model
    }

    /// The catalog models on this Mac that can run the final pass, besides the dictation model;
    /// a configured model that is gone stays listed as missing.
    var finalPassModelChoices: [TranscriptionModelChoice] {
        let dictationRepoId = dictationEntry?.repoId
        var choices = ASRModelCatalog.entries
            .filter { $0.repoId != dictationRepoId && snapshot.installedModelRepoIds.contains($0.repoId) }
            .map { TranscriptionModelChoice(spec: $0.repoId, title: $0.label) }
        if let current = finalPassModel, !choices.contains(where: { $0.spec == current }) {
            let name = ASRModelCatalog.entry(named: current)?.label ?? ModelLocator.displayName(for: current)
            choices.append(TranscriptionModelChoice(spec: current, title: "\(name) (missing)"))
        }
        return choices
    }

    var finalPassModelDescriptionText: String {
        guard snapshot.batchCommitEnabled else { return "Turn on the final accuracy pass to choose its model." }
        guard let model = finalPassModel else {
            return "The dictation model checks its own text."
        }
        if ASRModelCatalog.entry(named: model)?.needsCohereRuntime == true, !CohereRuntime.isSupported {
            return "Needs macOS 26 or later, so the dictation model checks its own text."
        }
        guard snapshot.installedModelRepoIds.contains(model) else {
            return "Not on this Mac, so the dictation model checks its own text. Download it from Models."
        }
        return "Transcribes every dictation again when you stop; its text replaces the live text. Stays in memory."
    }

    /// The dictation model, then the other models on this Mac, then the final pass models
    /// Settings can download (Cohere Transcribe 2 and Nano, on macOS 26 and later).
    var modelListRows: [ModelListRow] {
        let dictation = snapshot.transcriptionModel
        // A local folder of a catalog model is that model, not a second row.
        let dictationEntry = self.dictationEntry
        let dictationTitle = dictationEntry?.label ?? ModelLocator.displayName(for: dictation)
        var rows = [ModelListRow(repoId: dictation, title: dictationTitle, state: .dictation)]
        var downloadable: [ModelListRow] = []
        let finalPassModel = snapshot.batchCommitEnabled ? self.finalPassModel : nil
        for entry in ASRModelCatalog.available where entry.repoId != dictationEntry?.repoId {
            if entry.repoId == finalPassModel, snapshot.installedModelRepoIds.contains(entry.repoId) {
                rows.append(ModelListRow(repoId: entry.repoId, title: entry.label, state: .finalPass))
            } else if snapshot.installedModelRepoIds.contains(entry.repoId) {
                rows.append(ModelListRow(
                    repoId: entry.repoId, title: entry.label,
                    state: .installed(keptLoaded: snapshot.keepLoadedModels.contains(entry.repoId))
                ))
            } else if entry.finalPassDownload, entry.download != nil {
                let status = snapshot.modelListDownload.flatMap { $0.repoId == entry.repoId ? $0.status : nil }
                downloadable.append(ModelListRow(
                    repoId: entry.repoId, title: entry.label,
                    state: status.map { .downloading(status: $0) } ?? .downloadable
                ))
            }
        }
        return rows + downloadable
    }

    func setKeepLoaded(_ keep: Bool, repoId: String) {
        var models = snapshot.keepLoadedModels.filter { $0 != repoId }
        if keep { models.append(repoId) }
        snapshot.keepLoadedModels = models
        onKeepLoadedModelsChange?(models)
    }

    var languageChoice: DictationLanguageChoice {
        switch snapshot.dictationLanguageMode {
        case .mixed: .automatic
        case .followInputSource: .followInputSource
        case .fixed: .fixed(snapshot.fixedDictationLanguage)
        }
    }

    var languageDescriptionText: String {
        switch snapshot.dictationLanguageMode {
        case .mixed, .followInputSource:
            snapshot.dictationLanguageMode.summary
        case .fixed:
            "Every dictation is recognized as \(snapshot.fixedDictationLanguage)."
        }
    }

    var supportedDictationLanguages: [String] {
        snapshot.supportedDictationLanguages
    }

    func setLanguageChoice(_ choice: DictationLanguageChoice) {
        switch choice {
        case .automatic:
            setDictationLanguageMode(.mixed)
        case .followInputSource:
            setDictationLanguageMode(.followInputSource)
        case .fixed(let language):
            setFixedDictationLanguage(language)
            setDictationLanguageMode(.fixed)
        }
    }

    /// True when the vocabulary is longer than the row's preview.
    var vocabularyNeedsShowAll: Bool {
        vocabularyPreviewCount < snapshot.vocabularyHints.count
    }

    func vocabularyText(showingAll: Bool) -> String {
        guard !showingAll, vocabularyNeedsShowAll else {
            return snapshot.vocabularyHints.joined(separator: ", ")
        }
        return snapshot.vocabularyHints.prefix(vocabularyPreviewCount).joined(separator: ", ") + ", …"
    }

    private var vocabularyPreviewCount: Int {
        var length = 0
        for (index, phrase) in snapshot.vocabularyHints.enumerated() {
            length += phrase.count + 2
            if length > Self.vocabularyPreviewCharacters { return max(index, 1) }
        }
        return snapshot.vocabularyHints.count
    }

    var vocabularyHintsStatusText: String {
        let summary = snapshot.vocabularyHints.isEmpty
            ? "No phrases yet. Yuwp sends its dictionary, then Oppi's global list, "
                + "as recognition hints with every dictation, not replacements."
            : "\(snapshot.vocabularyHints.count) phrases from Yuwp's dictionary, then the global list "
                + "in Oppi's dictation dictionary, sent with every dictation as recognition hints, not replacements."
        return summary + " Edit Yuwp's dictionary in Terminal; Oppi's list stays in Oppi."
    }

    /// The commands that edit Yuwp's dictionary, and where it lives.
    var vocabularyEditText: String {
        let tool = Self.shellQuoted(snapshot.vocabularyToolPath)
        let file = (snapshot.vocabularyFilePath as NSString).abbreviatingWithTildeInPath
        return """
        \(tool) dict add "Phrase"
        \(tool) dict remove "Phrase"
        \(tool) dict list
        File: \(file)
        """
    }

    private static func shellQuoted(_ path: String) -> String {
        let safe = CharacterSet(charactersIn: "/._-+:@%").union(.alphanumerics)
        guard path.unicodeScalars.contains(where: { !safe.contains($0) }) else { return path }
        return "'" + path.replacingOccurrences(of: "'", with: "'\\''") + "'"
    }

    /// Inline transcription-server status after a setting restarts it; nil when there is nothing to say.
    var serverActivityText: (text: String, isError: Bool, inProgress: Bool)? {
        switch snapshot.providerState {
        case .starting:
            return ("Restarting the transcription server…", false, true)
        case .error(let message):
            return ("Transcription server: \(message)", true, false)
        case .ready where observedServerRestart:
            return ("Transcription server ready.", false, false)
        default:
            return nil
        }
    }

    // MARK: - Advanced

    var serverModeDescriptionText: String {
        switch snapshot.serverMode {
        case .off:
            return "Dictation doesn't work while the server is off."
        case .localhost:
            return "Yuwp's dictation and other apps on this Mac can use it."
        case .allInterfaces:
            return "Devices on your local network can also send audio to this Mac. It has no password or encryption; use this only on networks you trust."
        }
    }

    var serverPortValidationMessage: String? {
        let trimmed = serverPortDraft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let value = Int(trimmed), (1...65_535).contains(value) else {
            return "Enter a port from 1 to 65535."
        }
        return nil
    }

    var canApplyServerPortDraft: Bool {
        serverPortValidationMessage == nil
            && Int(serverPortDraft.trimmingCharacters(in: .whitespacesAndNewlines)) != Int(snapshot.serverPort)
    }

    var asrTransportDescriptionText: String {
        if snapshot.serverMode == .allInterfaces {
            return "The local network setting always uses Network (HTTP)."
        }
        switch snapshot.asrTransport {
        case .http:
            return "Live Voice, realtime clients, other apps and word timestamps reach the server at 127.0.0.1:\(snapshot.serverPort)."
        case .stdio:
            return "Only Yuwp's dictation talks to the server, and no port is open. Other apps and word timestamps need Network (HTTP)."
        }
    }

    var alignerDescriptionText: String {
        if let status = snapshot.alignerDownloadStatus {
            return status
        }
        let purpose = "Adds word timing to transcripts and subtitles (SRT, VTT, verbose JSON)."
        if snapshot.asrTransport == .stdio, snapshot.serverMode != .allInterfaces {
            return purpose + " Works only when Advanced → Connection is Network (HTTP)."
        }
        return purpose
    }

    var alignerDownloadButtonTitle: String {
        if snapshot.alignerDownloadStatus != nil {
            return "Downloading…"
        }
        return snapshot.alignerInstalled ? "Installed" : "Download"
    }

    var canDownloadAligner: Bool {
        !snapshot.alignerInstalled && !snapshot.isModelDownloadInProgress
    }

    var recordingsPathText: String {
        let home = NSHomeDirectory()
        let path = snapshot.recordingsDir.path.hasPrefix(home)
            ? "~" + String(snapshot.recordingsDir.path.dropFirst(home.count))
            : snapshot.recordingsDir.path
        return snapshot.usingDefaultRecordingsDir ? "\(path) (default)" : path
    }

    var dictationServerStatusText: String {
        switch snapshot.providerState {
        case .disabled: "Off"
        case .stopped: "Not running"
        case .starting: "Starting…"
        case .ready:
            switch ServerRuntimePolicy.effectiveTransport(serverMode: snapshot.serverMode, requestedTransport: snapshot.asrTransport) {
            case .http: "Ready on \(snapshot.serverMode.bindHost ?? snapshot.serverMode.clientHost):\(snapshot.serverPort)"
            case .stdio: "Ready over Standard I/O"
            }
        case .error(let message): message
        }
    }

    func refreshLocalServers() async {
        async let speech = LocalServerProbe.reachability(port: Self.speechServerPort)
        async let drama = LocalServerProbe.reachability(port: Self.dramaServerPort)
        let (speechState, dramaState) = await (speech, drama)
        speechServer = speechState
        dramaServer = dramaState
    }

    // MARK: - Actions

    func setDictationBinding(_ binding: KeyBinding) {
        snapshot.dictationBinding = binding
        onDictationBindingChange?(binding)
    }

    func setDictationBindingRecording(_ isRecording: Bool) {
        onDictationBindingRecordingChange?(isRecording)
    }

    func setDictationHoldToTalk(_ enabled: Bool) {
        snapshot.dictationHoldToTalk = enabled
        onDictationHoldToTalkChange?(enabled)
    }

    func setAudioInputSelection(_ selection: AudioInputSelection) {
        snapshot.audioInputSelection = selection
        onAudioInputSelectionChange?(selection)
    }

    func setDictationLanguageMode(_ mode: DictationLanguageMode) {
        snapshot.dictationLanguageMode = mode
        onDictationLanguageModeChange?(mode)
    }

    func setFixedDictationLanguage(_ language: String) {
        guard snapshot.fixedDictationLanguage != language else { return }
        snapshot.fixedDictationLanguage = language
        onFixedDictationLanguageChange?(language)
    }

    func setExperimentalDirectTextFieldInsertionEnabled(_ enabled: Bool) {
        snapshot.experimentalDirectTextFieldInsertionEnabled = enabled
        onExperimentalDirectTextFieldInsertionChange?(enabled)
    }

    func setExperimentalDirectTerminalInsertionEnabled(_ enabled: Bool) {
        snapshot.experimentalDirectTerminalInsertionEnabled = enabled
        onExperimentalDirectTerminalInsertionChange?(enabled)
    }

    func setServerMode(_ mode: ServerMode) {
        snapshot.serverMode = mode
        onServerModeChange?(mode)
    }

    func setASRTransport(_ transport: ASRIPCTransport) {
        snapshot.asrTransport = transport
        onASRTransportChange?(transport)
    }

    func applyServerPortDraft() {
        guard canApplyServerPortDraft,
              let port = UInt16(serverPortDraft.trimmingCharacters(in: .whitespacesAndNewlines))
        else { return }
        onServerPortChange?(port)
        serverPortDraft = "\(port)"
    }

    func setSaveRecordings(_ enabled: Bool) {
        snapshot.saveRecordings = enabled
        onSaveRecordingsChange?(enabled)
    }

    func setDiagnosticLoggingEnabled(_ enabled: Bool) {
        snapshot.diagnosticLoggingEnabled = enabled
        onDiagnosticLoggingChange?(enabled)
    }

    func showLogs() {
        onShowLogs?()
    }

    func chooseRecordingsDirectory() {
        onChooseRecordingsDirectory?()
    }

    func resetRecordingsDirectory() {
        onResetRecordingsDirectory?()
    }

    func revealRecordingsDirectory() {
        onRevealRecordingsDirectory?()
    }

    func setBatchCommitEnabled(_ enabled: Bool) {
        snapshot.batchCommitEnabled = enabled
        onBatchCommitChange?(enabled)
    }

    /// nil runs the final pass on the dictation model.
    func setFinalPassModel(_ spec: String?) {
        guard spec != snapshot.finalPassModel else { return }
        snapshot.finalPassModel = spec
        onFinalPassModelChange?(spec)
    }

    func applyTranscriptionModelDraft() {
        onApplyModelSpec?(transcriptionModelDraft)
    }

    func chooseModelDirectory() {
        onChooseModelDirectory?()
    }

    func downloadModel(repoId: String) {
        guard !repoId.isEmpty else { return }
        onDownloadModel?(repoId)
    }

    func setMicPanelAnimationSelection(_ selection: MicPanelAnimationSelection) {
        var config = snapshot.micPanelAnimation
        config.selection = selection
        if selection == .custom, config.custom == nil {
            config.custom = .default
        }
        snapshot.micPanelAnimation = config
        onMicPanelAnimationChange?(config)
    }

    func updateMicPanelAnimationCustom(_ update: (inout MicPanelAnimationCustom) -> Void) {
        var config = snapshot.micPanelAnimation
        config.selection = .custom
        var custom = config.customOrDefault
        update(&custom)
        config.custom = custom.clamped
        snapshot.micPanelAnimation = config
        onMicPanelAnimationChange?(config)
    }

    /// Built-in sounds apply at once; "Other…" (or Custom with no file yet) asks for a file.
    func selectChime(_ tag: String, for role: DictationChimeRole) {
        guard tag != Self.otherChoiceTag, let selection = DictationChimeSelection(rawValue: tag) else {
            onChooseCustomChime?(role)
            return
        }
        if selection == .custom, chimeConfig(for: role).customAsset == nil {
            onChooseCustomChime?(role)
            return
        }
        setChimeSelection(selection, for: role)
    }

    func setChimeSelection(_ selection: DictationChimeSelection, for role: DictationChimeRole) {
        var config = chimeConfig(for: role)
        config.selection = selection
        switch role {
        case .start:
            snapshot.startChime = config
            onStartChimeChange?(config)
        case .stop:
            snapshot.stopChime = config
            onStopChimeChange?(config)
        }
    }

    func previewChime(_ role: DictationChimeRole) {
        onPreviewChime?(role, chimeConfig(for: role))
    }
}

/// A short `GET /v1/info` against a loopback port; anything that answers HTTP counts as running.
enum LocalServerProbe {
    private static let session: URLSession = {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.timeoutIntervalForRequest = 1
        configuration.timeoutIntervalForResource = 1
        return URLSession(configuration: configuration)
    }()

    static func reachability(port: UInt16) async -> LocalServerReachability {
        guard let url = URL(string: "http://127.0.0.1:\(port)/v1/info") else { return .notRunning }
        do {
            let (_, response) = try await session.data(from: url)
            return response is HTTPURLResponse ? .running : .notRunning
        } catch {
            return .notRunning
        }
    }
}
