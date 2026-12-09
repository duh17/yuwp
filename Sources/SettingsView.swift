import ASRIPC
import SwiftUI

private let settingsPaneWidth: CGFloat = 540

/// A pane's grouped form, sized to its content so the window fits each pane. A pane taller than
/// `maxHeight` (the screen's room for it) is capped there and scrolls.
private struct SettingsForm<Content: View>: View {
    let maxHeight: CGFloat
    @ViewBuilder let content: Content

    var body: some View {
        ViewThatFits(in: .vertical) {
            form
                .scrollDisabled(true)
                .fixedSize(horizontal: false, vertical: true)
            form
        }
        .frame(width: settingsPaneWidth)
        .frame(maxHeight: maxHeight)
    }

    private var form: some View {
        Form {
            content
        }
        .formStyle(.grouped)
    }
}

// MARK: - General

struct GeneralSettingsPane: View {
    @ObservedObject var store: SettingsStore

    var body: some View {
        SettingsForm(maxHeight: store.maxPaneHeight) {
            Section {
                LabeledContent("Shortcut") {
                    ShortcutRecorderRepresentable(
                        binding: Binding(
                            get: { store.snapshot.dictationBinding },
                            set: { store.setDictationBinding($0) }
                        ),
                        defaultBinding: .ctrlBacktick,
                        onRecordingChange: { store.setDictationBindingRecording($0) }
                    )
                    .frame(width: 330, height: 24)
                }
                .help("Press to start and stop dictation; Esc cancels without inserting text. Record a modifier twice to make it a double-tap shortcut.")

                Toggle(isOn: Binding(
                    get: { store.snapshot.dictationHoldToTalk },
                    set: { store.setDictationHoldToTalk($0) }
                )) {
                    Text("Hold to talk")
                    Text(isDoubleTapShortcut
                        ? "Not available with a double-tap shortcut."
                        : "Hold the shortcut while you speak; release to finish. A quick tap still starts and stops.")
                }
                .disabled(isDoubleTapShortcut)

                Picker(selection: Binding(
                    get: { store.snapshot.audioInputSelection.persistenceString },
                    set: { store.setAudioInputSelection(AudioInputSelection(persistenceString: $0)) }
                )) {
                    ForEach(store.audioInputSelections, id: \.persistenceString) { selection in
                        Text(audioInputTitle(for: selection)).tag(selection.persistenceString)
                    }
                } label: {
                    titled("Microphone", store.audioInputDescriptionText)
                }
            }

            Section {
                chimePicker(for: .start)
                chimePicker(for: .stop)
            }

            Section {
                Picker(selection: Binding(
                    get: { store.micPanelAnimationSelection },
                    set: { store.setMicPanelAnimationSelection($0) }
                )) {
                    ForEach(MicPanelAnimationSelection.allCases, id: \.self) { selection in
                        Text(selection.title).tag(selection)
                    }
                } label: {
                    titled("Mic panel animation", store.micPanelAnimationSelection.summary)
                }
                if store.micPanelAnimationSelection == .custom {
                    customAnimationSlider("Attack", \.smoothingAttack, 0.05...1.0)
                    customAnimationSlider("Decay", \.smoothingDecay, 0.02...1.0)
                    customAnimationSlider("Motion", \.idleBarAmplitude, 0.0...6.0)
                    customAnimationSlider("Energy", \.levelBarScale, 0.2...1.8)
                    customAnimationSlider("Glow", \.glowAlphaScale, 0.0...0.8)
                }
            }

            Section("Experimental") {
                Toggle(isOn: Binding(
                    get: { store.snapshot.experimentalDirectTextFieldInsertionEnabled },
                    set: { store.setExperimentalDirectTextFieldInsertionEnabled($0) }
                )) {
                    Text("Type directly into text fields")
                    Text("Off (recommended): Yuwp shows a preview bubble and pastes when you finish.")
                }
                Toggle(isOn: Binding(
                    get: { store.snapshot.experimentalDirectTerminalInsertionEnabled },
                    set: { store.setExperimentalDirectTerminalInsertionEnabled($0) }
                )) {
                    Text("Type directly into terminals")
                    Text("Off (recommended): terminals also get the preview bubble and a paste instead of simulated keypresses.")
                }
            }
        }
    }

    private var isDoubleTapShortcut: Bool {
        store.snapshot.dictationBinding.activation == .doubleTap
    }

    private func chimePicker(for role: DictationChimeRole) -> some View {
        LabeledContent(role.title) {
            HStack {
                Picker(role.title, selection: Binding(
                    get: { store.chimeConfig(for: role).selection.rawValue },
                    set: { store.selectChime($0, for: role) }
                )) {
                    ForEach(DictationChimeSelection.allCases.filter { $0 != .custom }, id: \.self) { selection in
                        Text(selection.title).tag(selection.rawValue)
                    }
                    if let name = store.customChimeDisplayName(for: role) {
                        Divider()
                        Text(name).tag(DictationChimeSelection.custom.rawValue)
                    }
                    Divider()
                    Text("Other…").tag(SettingsStore.otherChoiceTag)
                }
                .labelsHidden()
                .fixedSize()

                Button("Preview") { store.previewChime(role) }
                    .disabled(store.chimeConfig(for: role).selection == .none)
            }
        }
    }

    private func customAnimationSlider(
        _ title: String,
        _ keyPath: WritableKeyPath<MicPanelAnimationCustom, Double>,
        _ range: ClosedRange<Double>
    ) -> some View {
        Slider(
            value: Binding(
                get: { store.micPanelAnimationCustom[keyPath: keyPath] },
                set: { value in store.updateMicPanelAnimationCustom { $0[keyPath: keyPath] = value } }
            ),
            in: range
        ) {
            Text(title)
        }
    }

    private func audioInputTitle(for selection: AudioInputSelection) -> String {
        switch selection {
        case .systemDefault:
            return "System Default"
        case .device(let uid):
            return store.snapshot.availableAudioInputs.first(where: { $0.uid == uid })?.menuTitle ?? "Disconnected microphone"
        }
    }
}

// MARK: - Transcription

struct TranscriptionSettingsPane: View {
    @ObservedObject var store: SettingsStore
    @State private var isChoosingOtherModel = false
    @State private var showsAllVocabulary = false

    var body: some View {
        SettingsForm(maxHeight: store.maxPaneHeight) {
            Section {
                LabeledContent {
                    HStack {
                        Picker("Model", selection: Binding(
                            get: { store.snapshot.transcriptionModel },
                            set: { spec in
                                if store.selectModel(spec) { isChoosingOtherModel = true }
                            }
                        )) {
                            if !store.installedModelChoices.isEmpty {
                                Section("On this Mac") {
                                    ForEach(store.installedModelChoices) { choice in
                                        Text(choice.title).tag(choice.spec)
                                    }
                                }
                            }
                            if !store.downloadableModelChoices.isEmpty {
                                Section("Download") {
                                    ForEach(store.downloadableModelChoices) { choice in
                                        Text(choice.title).tag(choice.spec)
                                    }
                                }
                            }
                            Divider()
                            Text("Other…").tag(SettingsStore.otherChoiceTag)
                        }
                        .labelsHidden()
                        .fixedSize()
                        .disabled(store.snapshot.isModelDownloadInProgress)

                        if store.modelDownloadRepoId != nil {
                            Button(store.modelDownloadButtonTitle) { store.downloadMissingModel() }
                                .disabled(!store.canDownloadModel)
                        }
                    }
                } label: {
                    titled("Model", store.snapshot.transcriptionDownloadStatus == nil ? store.modelStatusText : "")
                }

                if store.snapshot.transcriptionDownloadStatus != nil {
                    HStack {
                        ProgressView().controlSize(.small)
                        footnote(store.modelStatusText)
                    }
                }

                Toggle(isOn: Binding(
                    get: { store.snapshot.batchCommitEnabled },
                    set: { store.setBatchCommitEnabled($0) }
                )) {
                    Text("Final accuracy pass")
                    Text("Transcribes each finished segment again for better accuracy. Adds a little delay before text commits.")
                }

                Picker(selection: Binding(
                    get: { store.snapshot.finalPassModel ?? "" },
                    set: { store.setFinalPassModel($0.isEmpty ? nil : $0) }
                )) {
                    Text("Same as live model").tag("")
                    if !store.finalPassModelChoices.isEmpty {
                        Divider()
                        ForEach(store.finalPassModelChoices) { choice in
                            Text(choice.title).tag(choice.spec)
                        }
                    }
                } label: {
                    titled("Final pass model", store.finalPassModelDescriptionText)
                }
                .disabled(!store.snapshot.batchCommitEnabled)

                ServerActivityRow(store: store)
            }

            Section {
                ForEach(store.modelListRows) { row in
                    modelRow(row)
                }
            } header: {
                Text("Models")
            } footer: {
                footnote("Apps that name a model kept in memory get it without waiting for it to load. Other models load when an app asks for them.")
            }

            Section {
                Picker(selection: Binding(
                    get: { store.languageChoice },
                    set: { store.setLanguageChoice($0) }
                )) {
                    Text(DictationLanguageMode.mixed.title).tag(DictationLanguageChoice.automatic)
                    Text(DictationLanguageMode.followInputSource.title).tag(DictationLanguageChoice.followInputSource)
                    Divider()
                    ForEach(store.supportedDictationLanguages, id: \.self) { language in
                        Text(language).tag(DictationLanguageChoice.fixed(language))
                    }
                } label: {
                    titled("Language", store.languageDescriptionText)
                }
            }

            Section {
                VStack(alignment: .leading, spacing: 6) {
                    Text("Vocabulary")
                    Text(store.vocabularyText(showingAll: showsAllVocabulary))
                        .font(.callout)
                        .textSelection(.enabled)
                        .lineLimit(showsAllVocabulary ? nil : 3)
                        .fixedSize(horizontal: false, vertical: true)
                    if store.vocabularyNeedsShowAll {
                        Button(showsAllVocabulary ? "Show Less" : "Show All") { showsAllVocabulary.toggle() }
                            .buttonStyle(.link)
                    }
                    footnote(store.vocabularyHintsStatusText)
                    Text(store.vocabularyEditText)
                        .font(.footnote.monospaced())
                        .foregroundStyle(.secondary)
                        .textSelection(.enabled)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }

            Section {
                LabeledContent {
                    Button(store.alignerDownloadButtonTitle) {
                        store.downloadModel(repoId: store.snapshot.alignerModelRepoId)
                    }
                    .disabled(!store.canDownloadAligner)
                } label: {
                    Text("Word timestamps")
                    Text(store.alignerDescriptionText)
                }
            }
        }
        .sheet(isPresented: $isChoosingOtherModel) {
            OtherModelSheet(store: store, isPresented: $isChoosingOtherModel)
        }
    }

    @ViewBuilder
    private func modelRow(_ row: ModelListRow) -> some View {
        switch row.state {
        case .dictation:
            LabeledContent {
                Text("Always in memory").foregroundStyle(.secondary)
            } label: {
                titled(row.title, "Dictation model")
            }
        case .finalPass:
            LabeledContent {
                Text("Always in memory").foregroundStyle(.secondary)
            } label: {
                titled(row.title, "Final pass model")
            }
        case .installed(let keptLoaded):
            LabeledContent(row.title) {
                Toggle("Keep in memory", isOn: Binding(
                    get: { keptLoaded },
                    set: { store.setKeepLoaded($0, repoId: row.repoId) }
                ))
                .toggleStyle(.checkbox)
            }
        case .downloadable:
            LabeledContent {
                Button("Download") { store.downloadModel(repoId: row.repoId) }
                    .disabled(store.snapshot.isModelDownloadInProgress)
            } label: {
                titled(row.title, "For files and apps that ask for it; dictation keeps its model.")
            }
        case .downloading(let status):
            LabeledContent {
                ProgressView().controlSize(.small)
            } label: {
                titled(row.title, status)
            }
        }
    }
}

private struct OtherModelSheet: View {
    @ObservedObject var store: SettingsStore
    @Binding var isPresented: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Use Another Model")
                .font(.headline)
            Text("Enter a Hugging Face repo id or the path to a model folder.")
                .foregroundStyle(.secondary)
            TextField("mlx-community/Qwen3-ASR-1.7B-bf16", text: $store.transcriptionModelDraft)
                .textFieldStyle(.roundedBorder)
                .frame(width: 400)
                .onSubmit(use)
            HStack {
                Button("Choose Folder…") {
                    isPresented = false
                    store.chooseModelDirectory()
                }
                Spacer()
                Button("Cancel", role: .cancel) { isPresented = false }
                    .keyboardShortcut(.cancelAction)
                Button("Use", action: use)
                    .keyboardShortcut(.defaultAction)
                    .disabled(store.transcriptionModelDraft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
        }
        .padding(20)
    }

    private func use() {
        isPresented = false
        store.applyTranscriptionModelDraft()
    }
}

// MARK: - Advanced

struct AdvancedSettingsPane: View {
    @ObservedObject var store: SettingsStore

    var body: some View {
        SettingsForm(maxHeight: store.maxPaneHeight) {
            Section("Server") {
                Picker(selection: Binding(
                    get: { store.snapshot.serverMode },
                    set: { store.setServerMode($0) }
                )) {
                    ForEach(ServerMode.allCases, id: \.self) { mode in
                        Text(mode.settingsTitle).tag(mode)
                    }
                } label: {
                    titled("Transcription server", store.serverModeDescriptionText)
                }

                Picker(selection: Binding(
                    get: { store.snapshot.asrTransport },
                    set: { store.setASRTransport($0) }
                )) {
                    ForEach(ASRIPCTransport.allCases, id: \.self) { transport in
                        Text(transport.settingsTitle).tag(transport)
                    }
                } label: {
                    titled("Connection", store.asrTransportDescriptionText)
                }
                .disabled(store.snapshot.serverMode == .allInterfaces)

                LabeledContent {
                    HStack {
                        TextField("Port", text: $store.serverPortDraft, prompt: Text("\(ASRIPCDefaults.defaultHTTPPort)"))
                            .labelsHidden()
                            .multilineTextAlignment(.trailing)
                            .frame(width: 80)
                            .onSubmit { store.applyServerPortDraft() }
                        Button("Apply") { store.applyServerPortDraft() }
                            .disabled(!store.canApplyServerPortDraft)
                    }
                } label: {
                    Text("Port")
                    Text("Where other apps connect over Network (HTTP).")
                }
                .disabled(store.snapshot.serverMode == .off)
                if let message = store.serverPortValidationMessage {
                    Label(message, systemImage: "exclamationmark.triangle.fill")
                        .font(.footnote)
                        .foregroundStyle(.red)
                }
            }

            Section {
                Toggle(isOn: Binding(
                    get: { store.snapshot.saveRecordings },
                    set: { store.setSaveRecordings($0) }
                )) {
                    Text("Save recordings")
                    Text("Keeps each dictation's audio and transcript.")
                }
                LabeledContent {
                    HStack {
                        Button("Choose…") { store.chooseRecordingsDirectory() }
                        Button("Reveal") { store.revealRecordingsDirectory() }
                        Button("Reset") { store.resetRecordingsDirectory() }
                            .disabled(store.snapshot.usingDefaultRecordingsDir)
                    }
                } label: {
                    Text("Location")
                    Text(store.recordingsPathText)
                        .truncationMode(.middle)
                }
                .disabled(!store.snapshot.saveRecordings)
            }

            Section {
                Toggle(isOn: Binding(
                    get: { store.snapshot.diagnosticLoggingEnabled },
                    set: { store.setDiagnosticLoggingEnabled($0) }
                )) {
                    Text("Diagnostic logging")
                    Text("Writes detailed server messages to yuwp-asr.log in ~/Library/Logs. When off, the log keeps little beyond server exits and errors.")
                }
                LabeledContent("Logs") {
                    Button("Show Logs") { store.showLogs() }
                }
            }

            Section("Local servers") {
                LabeledContent("Dictation", value: store.dictationServerStatusText)
                LabeledContent("Speech :\(String(SettingsStore.speechServerPort))", value: reachabilityText(store.speechServer))
                LabeledContent("Drama 3 :\(String(SettingsStore.dramaServerPort))", value: reachabilityText(store.dramaServer))
            }

            Section("Privacy") {
                VStack(alignment: .leading, spacing: 6) {
                    Text("Your audio and transcripts stay on this Mac. Yuwp uses the internet or your network only to:")
                    Label("Download models from Hugging Face when you choose one", systemImage: "arrow.down.circle")
                    Label("Check GitHub for app updates and install them (Sparkle)", systemImage: "arrow.triangle.2.circlepath")
                    Label("Accept audio from your local network, only when the transcription server is on for it", systemImage: "network")
                    footnote("Dictation and the Local servers status above never leave this Mac.")
                }
            }
        }
        .task(id: store.isWindowVisible) {
            guard store.isWindowVisible else { return }
            while !Task.isCancelled {
                await store.refreshLocalServers()
                try? await Task.sleep(for: .seconds(3))
            }
        }
    }

    private func reachabilityText(_ state: LocalServerReachability) -> String {
        switch state {
        case .unknown: "Checking…"
        case .running: "Running"
        case .notRunning: "Not running"
        }
    }
}

// MARK: - Shared rows

/// Restart feedback for settings that relaunch the transcription server.
private struct ServerActivityRow: View {
    @ObservedObject var store: SettingsStore

    var body: some View {
        if let activity = store.serverActivityText {
            HStack(spacing: 6) {
                if activity.inProgress {
                    ProgressView().controlSize(.small)
                } else {
                    Image(systemName: activity.isError ? "exclamationmark.triangle.fill" : "checkmark.circle.fill")
                        .foregroundStyle(activity.isError ? .red : .green)
                }
                Text(activity.text)
                    .font(.footnote)
                    .foregroundStyle(activity.isError ? .red : .secondary)
            }
        }
    }
}

/// A form row label: the title, plus a secondary description line when there is one.
@ViewBuilder
private func titled(_ title: String, _ description: String) -> some View {
    Text(title)
    if !description.isEmpty {
        Text(description)
    }
}

@ViewBuilder
private func footnote(_ text: String) -> some View {
    if !text.isEmpty {
        Text(text)
            .font(.footnote)
            .foregroundStyle(.secondary)
            .fixedSize(horizontal: false, vertical: true)
    }
}
