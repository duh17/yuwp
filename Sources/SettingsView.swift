import ASRIPC
import SwiftUI

private let settingsPaneWidth: CGFloat = 540

/// A pane's grouped form, sized to its content so the window fits each pane.
private struct SettingsForm<Content: View>: View {
    @ViewBuilder let content: Content

    var body: some View {
        Form {
            content
        }
        .formStyle(.grouped)
        .scrollDisabled(true)
        .frame(width: settingsPaneWidth)
        .fixedSize(horizontal: false, vertical: true)
    }
}

// MARK: - General

struct GeneralSettingsPane: View {
    @ObservedObject var store: SettingsStore

    var body: some View {
        SettingsForm {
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
                .help("Press to start and stop dictation. Record a modifier twice to make it a double-tap shortcut.")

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
        }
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
            return store.snapshot.availableAudioInputs.first(where: { $0.uid == uid })?.menuTitle ?? "Unavailable device"
        }
    }
}

// MARK: - Transcription

struct TranscriptionSettingsPane: View {
    @ObservedObject var store: SettingsStore
    @State private var isChoosingOtherModel = false

    var body: some View {
        SettingsForm {
            Section {
                Picker(selection: Binding(
                    get: { store.snapshot.transcriptionModel },
                    set: { spec in
                        if store.selectModel(spec) { isChoosingOtherModel = true }
                    }
                )) {
                    Section("On this Mac") {
                        ForEach(store.installedModelChoices) { choice in
                            Text(choice.title).tag(choice.spec)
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
                } label: {
                    titled("Model", store.snapshot.transcriptionDownloadStatus == nil ? store.modelStatusText : "")
                }
                .disabled(store.snapshot.isModelDownloadInProgress)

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

                ServerActivityRow(store: store)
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
                    Text(store.snapshot.vocabularyHints.joined(separator: ", "))
                        .font(.callout)
                        .textSelection(.enabled)
                        .fixedSize(horizontal: false, vertical: true)
                    footnote(store.vocabularyHintsStatusText)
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
        .sheet(isPresented: $isChoosingOtherModel) {
            OtherModelSheet(store: store, isPresented: $isChoosingOtherModel)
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
        SettingsForm {
            Section("Transcription server") {
                Picker(selection: Binding(
                    get: { store.snapshot.serverMode },
                    set: { store.setServerMode($0) }
                )) {
                    ForEach(ServerMode.allCases, id: \.self) { mode in
                        Text(mode.description).tag(mode)
                    }
                } label: {
                    titled("Availability", store.serverModeDescriptionText)
                }

                LabeledContent("Port") {
                    HStack {
                        TextField("Port", text: $store.serverPortDraft, prompt: Text("\(ASRIPCDefaults.defaultHTTPPort)"))
                            .labelsHidden()
                            .multilineTextAlignment(.trailing)
                            .frame(width: 80)
                            .onSubmit { store.applyServerPortDraft() }
                        Button("Apply") { store.applyServerPortDraft() }
                            .disabled(!store.canApplyServerPortDraft)
                    }
                }
                .disabled(store.snapshot.serverMode == .off)
                if let message = store.serverPortValidationMessage {
                    Label(message, systemImage: "exclamationmark.triangle.fill")
                        .font(.footnote)
                        .foregroundStyle(.red)
                }

                Picker(selection: Binding(
                    get: { store.snapshot.asrTransport },
                    set: { store.setASRTransport($0) }
                )) {
                    ForEach(ASRIPCTransport.allCases, id: \.self) { transport in
                        Text(transport.settingsTitle).tag(transport)
                    }
                } label: {
                    titled("Transport", store.asrTransportDescriptionText)
                }
                .disabled(store.snapshot.serverMode == .allInterfaces)

                ServerActivityRow(store: store)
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
