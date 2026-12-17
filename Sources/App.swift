import ASRIPC
import AppKit
import AVFoundation
import Carbon.HIToolbox
import DictationCore
import DictationRemote
import Sparkle
import UniformTypeIdentifiers
import YuwpModelCatalog
import YuwpVocabulary

// Yuwp — system-wide voice dictation for macOS
// Press hotkey → speak → text streams into any focused text field
// Powered by Qwen3-ASR via native yuwp-asr serve

private final class DiagnosticLogState: @unchecked Sendable {
    private let lock = NSLock()
    private var enabled = false

    func setEnabled(_ value: Bool) {
        lock.lock()
        enabled = value
        lock.unlock()
    }

    func isEnabled() -> Bool {
        lock.lock()
        let value = enabled
        lock.unlock()
        return value
    }
}

private let yuwpDiagnosticLogState = DiagnosticLogState()

func setYuwpDiagnosticLoggingEnabled(_ enabled: Bool) {
    yuwpDiagnosticLogState.setEnabled(enabled)
}

private func isYuwpDiagnosticLoggingEnabled() -> Bool {
    yuwpDiagnosticLogState.isEnabled()
}

/// Log to stderr when diagnostic logging is enabled.
func yuwpLog(_ msg: String) {
    guard isYuwpDiagnosticLoggingEnabled() else { return }
    FileHandle.standardError.write(Data("[yuwp] \(msg)\n".utf8))
}

@main
struct YuwpApp {
    static func main() {
        let app = NSApplication.shared
        let delegate = AppDelegate()
        app.delegate = delegate
        app.setActivationPolicy(.accessory) // Menu bar only, no dock icon
        app.run()
    }
}

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate, NSMenuDelegate {
    // Infrastructure — live for the app's lifetime
    private lazy var updaterController: SPUStandardUpdaterController? = makeUpdaterController()
    private let hotkeyManager = HotkeyManager()
    private let audioInputCatalog = SystemAudioInputCatalog()
    private let asrProvider: NativeASRProvider = {
        let p = NativeASRProvider(port: Config.shared.serverPort)
        p.serverMode = Config.shared.serverMode
        p.asrTransport = Config.shared.asrTransport
        p.transcriptionModel = Config.shared.transcriptionModel
        p.keepLoadedModels = Config.shared.keepLoadedModels
        p.batchCommitEnabled = Config.shared.batchCommitEnabled
        p.finalPassModel = Config.shared.finalPassModel
        p.diagnosticLoggingEnabled = Config.shared.diagnosticLoggingEnabled
        return p
    }()
    private let micPanel = MicPanel()
    private let chimePlayer = DictationChimePlayer()

    /// Per-session recording archival state tied to one `DictationSession` instance so
    /// async `stop()` and `onFinalTranscript` callbacks never read or overwrite another take's state.
    @MainActor
    private final class SessionRecordingState {
        let transcriptionModel: String
        let dictationLanguageMode: DictationLanguageMode
        let languageHint: String?
        let recordingsDir: URL
        /// The server's id for the take, for the recording's metadata and log line.
        let sessionID: @Sendable () -> String?
        var artifact: RecordingArtifactHandle?
        var transcript: String?

        init(
            transcriptionModel: String,
            dictationLanguageMode: DictationLanguageMode,
            languageHint: String?,
            recordingsDir: URL,
            sessionID: @escaping @Sendable () -> String?
        ) {
            self.transcriptionModel = transcriptionModel
            self.dictationLanguageMode = dictationLanguageMode
            self.languageHint = languageHint
            self.recordingsDir = recordingsDir
            self.sessionID = sessionID
        }
    }

    // Per-dictation session (created on start, torn down on stop)
    private var session: DictationSession?
    private var sessionRecording: SessionRecordingState?
    private var appState = AppState()

    // Menu bar state
    private var statusItem: NSStatusItem!
    private var statusMenuItem: NSMenuItem!
    private var audioInputMenuItem: NSMenuItem!
    private var audioInputSubmenu: NSMenu!
    private var saveRecordingsMenuItem: NSMenuItem!
    private var updateMenuItem: NSMenuItem?
    private var sparkleUpdateAvailable = false
    private var settingsWindowController: SettingsWindowController?
    /// Disk and device state shown in Settings, read when Settings opens, after a download, on a model
    /// change and on a microphone change; never on every `send`, which runs for each audio level update.
    private var settingsInstalledModels = SettingsInstalledModels()
    private var settingsAudioInputs: [AudioInputDeviceDescriptor] = []
    private var settingsVocabularyHints: [String] = []
    /// Read only for Settings; yuwp-asr applies the same hints to every stream itself.
    private let vocabularyHintSource = VocabularyHintSource()
    private var permissionTimer: Timer?
    private var hotkeyRecordingActive = false
    private let onboardingModelPromptKey = "didShowOnboardingModelPrompt"

    /// `YUWP_SETTINGS_PREVIEW=1` opens Settings without starting `yuwp-asr`, the hotkey,
    /// the event tap, permission prompts or onboarding, so a second copy can run beside
    /// the installed app (screenshots, UI work).
    private let isSettingsPreview = ProcessInfo.processInfo.environment["YUWP_SETTINGS_PREVIEW"] == "1"

    // MARK: - Lifecycle

    func applicationDidFinishLaunching(_ notification: Notification) {
        setYuwpDiagnosticLoggingEnabled(Config.shared.diagnosticLoggingEnabled)
        normalizeStartupConfiguration()
        syncAppStateFromConfig()
        micPanel.animationConfig = Config.shared.micPanelAnimation
        setupMainMenuShortcuts()
        setupMenuBar()
        syncRuntimeUI()
        updateStatus()
        setupSessionKeyInterception()
        startSttProvider()
        syncMicrophonePermissionStatus()
        if !isSettingsPreview {
            checkPermission()
        }

        let env = ProcessInfo.processInfo.environment
        let shouldOpenSettings = isSettingsPreview
            || env["YUWP_OPEN_SETTINGS_ON_LAUNCH"] == "1"
            || env["YUWP_SETTINGS_SNAPSHOT_PATH"] != nil
        if shouldOpenSettings {
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.4) { [weak self] in
                self?.openSettings()
                self?.triggerAutoDownloadIfRequested()
                self?.captureSettingsSnapshotIfRequested()
            }
        } else {
            maybeOpenSettingsForFirstRunModelOnboarding()
            triggerAutoDownloadIfRequested()
        }
    }

    func applicationWillTerminate(_ notification: Notification) {
        asrProvider.shutdown()
    }

    private func captureSettingsSnapshotIfRequested() {
        let env = ProcessInfo.processInfo.environment
        guard let path = env["YUWP_SETTINGS_SNAPSHOT_PATH"], !path.isEmpty else { return }
        let delay = env["YUWP_SETTINGS_SNAPSHOT_DELAY"].flatMap(Double.init) ?? 0.5
        DispatchQueue.main.asyncAfter(deadline: .now() + delay) { [weak self] in
            self?.captureSettingsSnapshot(to: path)
        }
    }

    private func maybeOpenSettingsForFirstRunModelOnboarding() {
        guard !UserDefaults.standard.bool(forKey: onboardingModelPromptKey) else { return }
        guard !appState.missingConfiguredModelLabels.isEmpty else { return }

        UserDefaults.standard.set(true, forKey: onboardingModelPromptKey)
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.45) { [weak self] in
            self?.showSettings(pane: .transcription)
        }
    }

    private func triggerAutoDownloadIfRequested() {
        let env = ProcessInfo.processInfo.environment
        guard let repoId = env["YUWP_AUTO_DOWNLOAD_MODEL_REPO_ID"]?.trimmingCharacters(in: .whitespacesAndNewlines), !repoId.isEmpty else {
            return
        }
        Task { await downloadModel(repoId: repoId) }
    }

    private func captureSettingsSnapshot(to path: String) {
        defer { NSApp.terminate(nil) }

        // The frame view above the content view includes the title bar and the pane toolbar.
        guard let contentView = settingsWindowController?.window?.contentView else {
            yuwpLog("Failed to capture settings snapshot — no settings content view")
            return
        }
        let view = contentView.superview ?? contentView

        view.layoutSubtreeIfNeeded()
        let bounds = view.bounds
        guard let rep = view.bitmapImageRepForCachingDisplay(in: bounds) else {
            yuwpLog("Failed to capture settings snapshot — bitmap rep unavailable")
            return
        }

        view.cacheDisplay(in: bounds, to: rep)
        guard let data = rep.representation(using: .png, properties: [:]) else {
            yuwpLog("Failed to capture settings snapshot — PNG encoding failed")
            return
        }

        do {
            try data.write(to: URL(fileURLWithPath: path))
            yuwpLog("Saved settings snapshot to: \(path)")
        } catch {
            yuwpLog("Failed to write settings snapshot: \(error.localizedDescription)")
        }
    }

    private func makeUpdaterController() -> SPUStandardUpdaterController? {
        let info = Bundle.main.infoDictionary ?? [:]
        let feedURL = (info["SUFeedURL"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        let publicKey = (info["SUPublicEDKey"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        guard !feedURL.isEmpty, !publicKey.isEmpty else {
            yuwpLog("Sparkle disabled — missing SUFeedURL or SUPublicEDKey")
            return nil
        }
        return SPUStandardUpdaterController(
            startingUpdater: true, updaterDelegate: nil, userDriverDelegate: self
        )
    }

    private func setSparkleUpdateAvailable(_ available: Bool) {
        sparkleUpdateAvailable = available
        updateMenuItem?.title = available ? "Update Available..." : "Check for Updates..."
    }

    private func syncAppStateFromConfig() {
        appState.settings = AppSettingsState(
            serverMode: Config.shared.serverMode,
            asrTransport: Config.shared.asrTransport,
            holdToTalk: Config.shared.dictationHoldToTalk
        )
        appState.missingConfiguredModelLabels = Self.requiredDictationModelLabels(
            transcriptionModel: Config.shared.transcriptionModel
        )
    }

    private func send(_ action: AppAction) {
        let effects = appState.send(action, dictationBindingDescription: Config.shared.dictationBinding.description)
        syncRuntimeUI()
        updateStatus()
        syncSettingsWindow()
        run(effects)
    }

    private func syncRuntimeUI() {
        HotkeyManager.sessionActive = appState.sessionPhase.isCapturingAudio
        statusItem?.button?.image = statusBarIconImage(
            listening: appState.sessionPhase == .listening,
            accessibilityDescription: appState.sessionPhase == .listening ? "Yuwp — Listening" : "Yuwp"
        )
    }

    private func statusBarIconImage(listening: Bool, accessibilityDescription: String) -> NSImage? {
        guard let symbol = NSImage(
            systemSymbolName: listening ? "waveform.circle.fill" : "waveform",
            accessibilityDescription: accessibilityDescription
        ) else {
            return nil
        }
        let config = NSImage.SymbolConfiguration(pointSize: 14, weight: .regular)
        let configured = symbol.withSymbolConfiguration(config) ?? symbol
        configured.isTemplate = true
        return configured
    }

    private func run(_ effects: [AppEffect]) {
        for effect in effects {
            switch effect {
            case .startDictation:
                performStartDictation()
            case .stopDictation:
                performStopDictation()
            case .cancelDictation:
                session?.beginCancel()
            case .replayEnter:
                replayEnterKey()
            case .requestMicrophonePermission:
                requestMicPermission()
            case .presentMicPanel(let state):
                micPanel.present(state)
            case .updateMicLevel(let level):
                micPanel.updateAudioLevel(level)
            case .hideMicPanel:
                micPanel.hide()
            case .log(let message):
                yuwpLog(message)
            }
        }
    }

    // MARK: - Hotkey Toggle

    private func normalizeStartupConfiguration() {
        let shared = Config.shared
        shared.transcriptionModel = shared.transcriptionModel
        shared.batchCommitEnabled = shared.batchCommitEnabled
        if shared.serverMode == .allInterfaces, shared.asrTransport == .stdio {
            shared.asrTransport = .http
        } else {
            shared.asrTransport = shared.asrTransport
        }
        asrProvider.transcriptionModel = shared.transcriptionModel
        asrProvider.keepLoadedModels = shared.keepLoadedModels
        asrProvider.batchCommitEnabled = shared.batchCommitEnabled
        asrProvider.finalPassModel = shared.finalPassModel
        asrProvider.asrTransport = shared.asrTransport
        asrProvider.serverMode = shared.serverMode
        asrProvider.port = shared.serverPort
        asrProvider.diagnosticLoggingEnabled = shared.diagnosticLoggingEnabled
        asrProvider.saveRecordings = shared.saveRecordings
        asrProvider.recordingsDir = shared.recordingsDir
    }

    private func setupSessionKeyInterception() {
        hotkeyManager.onEnterDuringSession = { [weak self] in
            Task { @MainActor in
                self?.send(.enterIntercepted)
            }
        }

        hotkeyManager.onEscapeDuringSession = { [weak self] in
            Task { @MainActor in
                self?.send(.escapeIntercepted)
            }
        }
    }

    private func handleShortcutEvent(_ event: ShortcutEvent) {
        send(.shortcutReceived(event))
    }

    private func performStartDictation() {
        guard session == nil else { return }

        let injectorPolicy = TextInjectorFactory.InjectionPolicy(
            allowTextFieldDirectInjection: Config.shared.experimentalDirectTextFieldInsertionEnabled,
            allowTerminalDirectInjection: Config.shared.experimentalDirectTerminalInsertionEnabled
        )
        let injector = TextInjectorFactory.capture(policy: injectorPolicy)
        let languageHint = resolveDictationLanguageHint()
        let takeTransport = asrProvider.takeTransport(language: languageHint)
        let recording = SessionRecordingState(
            transcriptionModel: Config.shared.transcriptionModel,
            dictationLanguageMode: Config.shared.dictationLanguageMode,
            languageHint: languageHint,
            recordingsDir: Config.shared.recordingsDir,
            sessionID: takeTransport.sessionID
        )
        sessionRecording = recording
        let signals = YuwpCaptureSignals()
        let inputCatalog = audioInputCatalog
        let inputSelection = Config.shared.audioInputSelection
        let engine = RemoteDictationEngine(
            id: DictationEngineID(rawValue: "yuwp-asr"),
            audio: {
                YuwpMicrophone(inputCatalog: inputCatalog, inputSelection: inputSelection, signals: signals)
            },
            transport: takeTransport.make
        )
        // The transport sends the language hint itself; the locale only satisfies the engine API.
        let request = DictationTakeRequest(locale: .current, keepAudio: Config.shared.saveRecordings)
        let s = DictationSession(engine: engine, request: request, capture: signals, textInjector: injector)
        s.onEvent = { [weak self, weak s] event in
            guard let self, let s else { return }
            self.handleSessionEvent(event, for: s)
        }
        s.onFinalTranscript = { [weak self] transcript in
            self?.handleFinalTranscript(transcript, for: recording)
        }
        s.onRequestStop = { [weak self, weak s] in
            Task { @MainActor in
                guard let self, let s, self.session === s else { return }
                self.send(.sessionStopRequested)
            }
        }
        session = s
        let startChime = Config.shared.startChime
        chimePlayer.play(.start)

        // Give the start cue a brief head start before audio capture spins up.
        // Capture startup can mask/cut the cue tail if we start immediately.
        if startChime.selection == .none {
            Task { @MainActor [weak self, weak s] in
                guard let self, let s, self.session === s else { return }
                await s.start()
            }
        } else {
            let leadInMs: UInt64 = switch startChime.selection {
            case .mechanical: 260
            case .soft: 160
            case .systemDefault: 180
            case .custom: 200
            case .none: 0
            }
            Task { @MainActor [weak self, weak s] in
                try? await Task.sleep(for: .milliseconds(leadInMs))
                guard let self, let s, self.session === s else { return }
                await s.start()
            }
        }
    }

    private func performStopDictation() {
        guard let s = session else { return }
        let recording = sessionRecording
        chimePlayer.play(.stop)
        guard let stopTask = s.beginStop() else { return }
        Task { @MainActor [weak self] in
            let keptAudio = await stopTask.value
            guard let self, let recording, let keptAudio, !keptAudio.pcm16.isEmpty else { return }
            recording.artifact = self.saveRecording(keptAudio, sessionID: recording.sessionID(), recording: recording)
            self.flushPendingRecordingTranscriptIfPossible(for: recording)
        }
    }

    // MARK: - Session Events → UI

    private func handleSessionEvent(_ event: DictationEvent, for sourceSession: DictationSession) {
        guard session === sourceSession else { return }
        if case .finished = event {
            session = nil
            sessionRecording = nil
        }
        send(.sessionEvent(event))
    }

    private func handleFinalTranscript(_ transcript: String, for recording: SessionRecordingState) {
        recording.transcript = transcript
        flushPendingRecordingTranscriptIfPossible(for: recording)
    }

    private func flushPendingRecordingTranscriptIfPossible(for recording: SessionRecordingState) {
        guard let artifact = recording.artifact,
              let transcript = recording.transcript else { return }

        do {
            try RecordingArtifactWriter.writeTranscript(transcript, for: artifact)
            recording.transcript = nil
            yuwpLog("Transcript saved: path=\(artifact.transcriptURL.path)")
        } catch {
            yuwpLog("Failed to save transcript artifact: \(error)")
        }
    }

    // MARK: - STT Provider

    private func startSttProvider() {
        asrProvider.onStateChange = { [weak self] state in
            Task { @MainActor in
                self?.send(.providerStateChanged(state))
            }
        }
        asrProvider.onError = { error in
            yuwpLog("STT error: \(error)")
        }
        if !isSettingsPreview {
            asrProvider.start()
        }
    }

    // MARK: - Microphone Permission

    private func syncMicrophonePermissionStatus() {
        let status = AVCaptureDevice.authorizationStatus(for: .audio)
        send(.microphonePermissionChanged(microphonePermissionState(for: status)))
    }

    private func requestMicPermission() {
        let status = AVCaptureDevice.authorizationStatus(for: .audio)
        switch status {
        case .authorized:
            send(.microphonePermissionChanged(.granted))
            yuwpLog("Microphone permission already granted")

        case .denied, .restricted:
            send(.microphonePermissionChanged(.denied))
            yuwpLog("Microphone permission denied")

        case .notDetermined:
            send(.microphonePermissionChanged(.notDetermined))
            AVCaptureDevice.requestAccess(for: .audio) { granted in
                Task { @MainActor in
                    self.send(.microphonePermissionChanged(granted ? .granted : .denied))
                    if granted {
                        yuwpLog("Microphone permission granted — press your shortcut again to start dictation")
                    } else {
                        yuwpLog("Microphone permission denied")
                    }
                }
            }

        @unknown default:
            send(.microphonePermissionChanged(.denied))
            yuwpLog("Microphone permission status unknown — treating as denied")
        }
    }

    private func microphonePermissionState(for status: AVAuthorizationStatus) -> MicrophonePermissionState {
        switch status {
        case .authorized:
            return .granted
        case .denied, .restricted:
            return .denied
        case .notDetermined:
            return .notDetermined
        @unknown default:
            return .denied
        }
    }

    // MARK: - Accessibility Permission

    private func checkPermission() {
        hotkeyManager.onShortcutEvent = { [weak self] event in
            Task { @MainActor in self?.handleShortcutEvent(event) }
        }

        if hotkeyManager.start() {
            onPermissionGranted()
        } else {
            send(.accessibilityPermissionChanged(false))
            updateStatus()
            yuwpLog("Accessibility permission required — choose 'Grant Accessibility Permission' from the menu")

            permissionTimer?.invalidate()
            permissionTimer = Timer.scheduledTimer(withTimeInterval: 2.0, repeats: true) {
                [weak self] _ in
                Task { @MainActor in
                    guard let self else { return }
                    if self.hotkeyManager.start() {
                        self.permissionTimer?.invalidate()
                        self.permissionTimer = nil
                        self.onPermissionGranted()
                    }
                }
            }
        }
    }

    private func onPermissionGranted() {
        send(.accessibilityPermissionChanged(true))
    }

    @objc private func openAccessibilitySettings() {
        let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility")!
        NSWorkspace.shared.open(url)
    }

    @objc private func openMicrophoneSettings() {
        let url = URL(string: "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone")!
        NSWorkspace.shared.open(url)
    }

    // MARK: - Menu Bar

    private func setupMainMenuShortcuts() {
        let mainMenu = NSMenu(title: "MainMenu")

        let appMenuItem = NSMenuItem(title: "Yuwp", action: nil, keyEquivalent: "")
        let appMenu = NSMenu(title: "Yuwp")

        let settingsShortcutItem = NSMenuItem(title: "Settings…", action: #selector(openSettings), keyEquivalent: ",")
        settingsShortcutItem.keyEquivalentModifierMask = [.command]
        settingsShortcutItem.target = self
        appMenu.addItem(settingsShortcutItem)
        appMenu.addItem(.separator())

        let quitShortcutItem = NSMenuItem(title: "Quit Yuwp", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        quitShortcutItem.keyEquivalentModifierMask = [.command]
        quitShortcutItem.target = NSApp
        appMenu.addItem(quitShortcutItem)

        appMenuItem.submenu = appMenu
        mainMenu.addItem(appMenuItem)

        let windowMenuItem = NSMenuItem(title: "Window", action: nil, keyEquivalent: "")
        let windowMenu = NSMenu(title: "Window")

        let closeWindowItem = NSMenuItem(title: "Close Window", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
        closeWindowItem.keyEquivalentModifierMask = [.command]
        windowMenu.addItem(closeWindowItem)

        windowMenuItem.submenu = windowMenu
        mainMenu.addItem(windowMenuItem)

        NSApp.windowsMenu = windowMenu
        NSApp.mainMenu = mainMenu
    }

    private func setupMenuBar() {
        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
        guard let button = statusItem.button else { return }
        button.image = statusBarIconImage(listening: false, accessibilityDescription: "Yuwp")

        let menu = NSMenu()
        menu.delegate = self

        statusMenuItem = NSMenuItem(title: "Loading model...", action: nil, keyEquivalent: "")
        statusMenuItem.isEnabled = false
        menu.addItem(statusMenuItem)
        menu.addItem(.separator())

        let settingsItem = makeMenuItem(
            title: "Settings…",
            symbolName: "gearshape",
            action: #selector(openSettings),
            keyEquivalent: ",",
            target: self
        )
        menu.addItem(settingsItem)

        audioInputMenuItem = makeMenuItem(title: "Input Device", symbolName: "mic", action: nil, keyEquivalent: "")
        audioInputSubmenu = NSMenu(title: "Input Device")
        audioInputMenuItem.submenu = audioInputSubmenu
        menu.addItem(audioInputMenuItem)
        rebuildAudioInputMenu()

        menu.addItem(.separator())

        saveRecordingsMenuItem = makeMenuItem(
            title: "Save Recordings",
            symbolName: "record.circle",
            action: #selector(toggleSaveRecordings(_:)),
            keyEquivalent: "",
            target: self
        )
        updateSaveRecordingsMenuItem()
        menu.addItem(saveRecordingsMenuItem)

        if let updaterController {
            menu.addItem(.separator())
            let updateItem = makeMenuItem(
                title: sparkleUpdateAvailable ? "Update Available..." : "Check for Updates...",
                symbolName: "arrow.trianglehead.clockwise",
                action: #selector(SPUStandardUpdaterController.checkForUpdates(_:)),
                keyEquivalent: "",
                target: updaterController
            )
            updateMenuItem = updateItem
            menu.addItem(updateItem)
        }

        menu.addItem(.separator())
        let quitItem = makeMenuItem(
            title: "Quit Yuwp",
            symbolName: "xmark.square",
            action: #selector(NSApplication.terminate(_:)),
            keyEquivalent: "q",
            target: NSApp
        )
        menu.addItem(quitItem)

        statusItem.menu = menu
    }

    private func makeMenuItem(
        title: String,
        symbolName: String,
        action: Selector?,
        keyEquivalent: String,
        target: AnyObject? = nil
    ) -> NSMenuItem {
        let item = NSMenuItem(title: title, action: action, keyEquivalent: keyEquivalent)
        item.target = target
        item.image = menuSymbol(named: symbolName, accessibilityDescription: title)
        return item
    }

    private func menuSymbol(named symbolName: String, accessibilityDescription: String) -> NSImage? {
        guard let symbol = NSImage(systemSymbolName: symbolName, accessibilityDescription: accessibilityDescription) else {
            return nil
        }
        let configuration = NSImage.SymbolConfiguration(pointSize: 14, weight: .regular)
        let configured = symbol.withSymbolConfiguration(configuration) ?? symbol
        configured.isTemplate = true
        return configured
    }

    private func updateSaveRecordingsMenuItem() {
        guard let saveRecordingsMenuItem else { return }
        let enabled = Config.shared.saveRecordings
        saveRecordingsMenuItem.state = .off
        saveRecordingsMenuItem.image = menuSymbol(
            named: enabled ? "record.circle.fill" : "record.circle",
            accessibilityDescription: saveRecordingsMenuItem.title
        )
    }

    @objc private func openSettings() {
        showSettings(pane: nil)
    }

    private func showSettings(pane: SettingsPane?) {
        refreshInstalledModels()
        refreshSettingsAudioInputs()
        settingsVocabularyHints = vocabularyHintSource.phrases()
        let controller = settingsWindowController ?? SettingsWindowController(store: SettingsStore(snapshot: makeSettingsSnapshot()))
        if settingsWindowController == nil {
            let store = controller.store
            controller.onBecomeKey = { [weak self] in
                self?.refreshSettingsAudioInputs()
            }
            store.onDictationBindingChange = { [weak self] binding in
                self?.applyDictationBinding(binding)
            }
            store.onDictationBindingRecordingChange = { [weak self] isRecording in
                self?.setHotkeyRecordingActive(isRecording)
            }
            store.onDictationHoldToTalkChange = { [weak self] enabled in
                self?.applyDictationHoldToTalk(enabled)
            }
            store.onAudioInputSelectionChange = { [weak self] selection in
                self?.applyAudioInputSelection(selection)
            }
            store.onDictationLanguageModeChange = { [weak self] mode in
                self?.applyDictationLanguageMode(mode)
            }
            store.onFixedDictationLanguageChange = { [weak self] language in
                self?.applyFixedDictationLanguage(language)
            }
            store.onExperimentalDirectTextFieldInsertionChange = { [weak self] enabled in
                self?.applyExperimentalDirectTextFieldInsertion(enabled)
            }
            store.onExperimentalDirectTerminalInsertionChange = { [weak self] enabled in
                self?.applyExperimentalDirectTerminalInsertion(enabled)
            }
            store.onServerModeChange = { [weak self] mode in
                self?.applyServerMode(mode)
            }
            store.onASRTransportChange = { [weak self] transport in
                self?.applyASRTransport(transport)
            }
            store.onServerPortChange = { [weak self] port in
                self?.applyServerPort(port)
            }
            store.onSaveRecordingsChange = { [weak self] enabled in
                self?.applySaveRecordings(enabled)
            }
            store.onDiagnosticLoggingChange = { [weak self] enabled in
                self?.applyDiagnosticLogging(enabled)
            }
            store.onShowLogs = {
                Self.showLogs()
            }
            store.onChooseRecordingsDirectory = { [weak self] in
                self?.chooseRecordingsDirectory()
            }
            store.onResetRecordingsDirectory = { [weak self] in
                self?.resetRecordingsDirectory()
            }
            store.onRevealRecordingsDirectory = { [weak self] in
                self?.revealRecordingsDirectory()
            }
            store.onChooseModelDirectory = { [weak self] in
                self?.chooseTranscriptionModelDirectory()
            }
            store.onBatchCommitChange = { [weak self] enabled in
                self?.setBatchCommitEnabled(enabled)
            }
            store.onFinalPassModelChange = { [weak self] spec in
                self?.applyFinalPassModel(spec)
            }
            store.onApplyModelSpec = { [weak self] spec in
                self?.applyModelSpec(spec)
            }
            store.onDownloadModel = { [weak self] repoId in
                guard let self else { return }
                Task {
                    await self.downloadModel(
                        repoId: repoId, activateForTranscription: Self.downloadBecomesDictationModel(repoId)
                    )
                }
            }
            store.onKeepLoadedModelsChange = { [weak self] models in
                self?.applyKeepLoadedModels(models)
            }
            store.onMicPanelAnimationChange = { [weak self] config in
                self?.applyMicPanelAnimation(config)
            }
            store.onStartChimeChange = { [weak self] config in
                self?.applyChimeConfig(config, role: .start)
            }
            store.onStopChimeChange = { [weak self] config in
                self?.applyChimeConfig(config, role: .stop)
            }
            store.onChooseCustomChime = { [weak self] role in
                self?.chooseCustomChime(for: role)
            }
            store.onPreviewChime = { [weak self] role, config in
                self?.previewChime(role: role, config: config)
            }
            settingsWindowController = controller
        }

        if let pane {
            controller.select(pane)
        }
        syncSettingsWindow(controller)
        controller.showWindow(nil)
        controller.window?.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    private func applyDictationBinding(_ binding: KeyBinding) {
        guard Config.shared.dictationBinding != binding else { return }
        Config.shared.dictationBinding = binding
        defer { syncSettingsWindow() }

        if hotkeyRecordingActive {
            yuwpLog("Dictation shortcut changed to: \(binding.description)")
            return
        }

        if appState.hasAccessibilityPermission, hotkeyManager.restart() {
            yuwpLog("Dictation shortcut changed to: \(binding.description)")
        }
    }

    private func setHotkeyRecordingActive(_ isRecording: Bool) {
        guard hotkeyRecordingActive != isRecording else { return }
        hotkeyRecordingActive = isRecording

        guard appState.hasAccessibilityPermission else { return }

        if isRecording {
            hotkeyManager.stop()
            return
        }

        if !hotkeyManager.start() {
            yuwpLog("Failed to restore dictation shortcut after recording")
        }
    }

    /// Reads the microphone list again and shows it: called when Settings opens or becomes key,
    /// so a microphone plugged in meanwhile appears without reopening the window.
    private func refreshSettingsAudioInputs() {
        settingsAudioInputs = audioInputCatalog.availableInputDevices()
        syncSettingsWindow()
    }

    private func applyAudioInputSelection(_ selection: AudioInputSelection) {
        guard Config.shared.audioInputSelection != selection else {
            syncSettingsWindow()
            return
        }

        let devices = audioInputCatalog.availableInputDevices()
        settingsAudioInputs = devices
        Config.shared.audioInputSelection = selection

        if session?.isActive == true {
            yuwpLog("Input device changed during dictation — stopping current session")
            send(.sessionStopRequested)
        }

        syncSettingsWindow()
        yuwpLog("Input device changed to: \(selection.summary(using: devices))")
    }

    private func applyDictationLanguageMode(_ mode: DictationLanguageMode) {
        guard Config.shared.dictationLanguageMode != mode else { return }
        Config.shared.dictationLanguageMode = mode
        syncSettingsWindow()
        yuwpLog("Dictation language mode changed to: \(mode.title)")
    }

    private func applyFixedDictationLanguage(_ language: String) {
        guard Config.shared.fixedDictationLanguage != language else { return }
        Config.shared.fixedDictationLanguage = language
        syncSettingsWindow()
        yuwpLog("Fixed dictation language changed to: \(Config.shared.fixedDictationLanguage)")
    }

    private func resolveDictationLanguageHint() -> String? {
        let supported = Config.shared.supportedDictationLanguages

        let hint: String? = switch Config.shared.dictationLanguageMode {
        case .mixed:
            nil
        case .fixed:
            Config.shared.fixedDictationLanguage
        case .followInputSource:
            currentInputSourceLanguage(supportedLanguages: supported)
        }

        if let hint {
            yuwpLog("Dictation language hint: \(hint)")
        } else {
            yuwpLog("Dictation language hint: auto")
        }

        return hint
    }

    private func currentInputSourceLanguage(supportedLanguages: [String]) -> String? {
        guard let source = TISCopyCurrentKeyboardInputSource()?.takeRetainedValue() else {
            return nil
        }

        let sourceID = Self.tisStringProperty(source, key: kTISPropertyInputSourceID)
        let modeID = Self.tisStringProperty(source, key: kTISPropertyInputModeID)
        let tags = Self.tisStringArrayProperty(source, key: kTISPropertyInputSourceLanguages) ?? []

        return DictationLanguageCatalog.languageForInputSource(
            languageTags: tags,
            sourceID: sourceID,
            inputModeID: modeID,
            supportedLanguages: supportedLanguages
        )
    }

    private static func tisStringProperty(_ source: TISInputSource, key: CFString) -> String? {
        guard let raw = TISGetInputSourceProperty(source, key) else { return nil }
        return Unmanaged<CFTypeRef>.fromOpaque(raw).takeUnretainedValue() as? String
    }

    private static func tisStringArrayProperty(_ source: TISInputSource, key: CFString) -> [String]? {
        guard let raw = TISGetInputSourceProperty(source, key) else { return nil }
        return Unmanaged<CFTypeRef>.fromOpaque(raw).takeUnretainedValue() as? [String]
    }

    private func applyServerMode(_ mode: ServerMode) {
        guard mode != Config.shared.serverMode else { return }

        if mode == .allInterfaces,
           Config.shared.serverMode != .allInterfaces,
           !confirmLocalNetworkServerMode() {
            syncSettingsWindow()
            yuwpLog("Server mode change cancelled: local network mode not confirmed")
            return
        }

        let previousTransport = Config.shared.asrTransport
        let effectiveTransport = ServerRuntimePolicy.effectiveTransport(
            serverMode: mode,
            requestedTransport: previousTransport
        )

        Config.shared.serverMode = mode
        asrProvider.serverMode = mode
        Config.shared.asrTransport = effectiveTransport
        asrProvider.asrTransport = effectiveTransport

        if effectiveTransport != previousTransport {
            yuwpLog("ASR transport switched to HTTP because local network mode requires HTTP")
        }

        syncAppStateFromConfig()
        restartProviderForSettingsChange()
        yuwpLog("Server mode changed to: \(mode.description)")
    }

    private func applyASRTransport(_ transport: ASRIPCTransport) {
        guard transport != Config.shared.asrTransport else { return }

        if !ServerRuntimePolicy.canUseTransport(transport, in: Config.shared.serverMode) {
            showAlert(
                title: "Private pipe unavailable on your local network",
                message: "Other devices connect over Network (HTTP). Set the transcription server to \"On, for this Mac only\" to use a private pipe."
            )
            syncSettingsWindow()
            return
        }

        Config.shared.asrTransport = transport
        asrProvider.asrTransport = transport
        syncAppStateFromConfig()
        restartProviderForSettingsChange()
        yuwpLog("ASR transport changed to: \(transport.settingsTitle)")
    }

    private func confirmLocalNetworkServerMode() -> Bool {
        let alert = NSAlert()
        alert.alertStyle = .warning
        alert.messageText = "Expose transcription server to your local network?"
        alert.informativeText = "Local network mode binds Yuwp to 0.0.0.0:\(Config.shared.serverPort). Any device on your local network can send audio and receive transcripts from this Mac. The API is currently unauthenticated and unencrypted. Only enable this on trusted networks."
        alert.addButton(withTitle: "Enable Local Network")
        alert.addButton(withTitle: "Cancel")
        return alert.runModal() == .alertFirstButtonReturn
    }

    private func applyDictationHoldToTalk(_ enabled: Bool) {
        guard enabled != Config.shared.dictationHoldToTalk else { return }
        Config.shared.dictationHoldToTalk = enabled
        appState.settings.holdToTalk = enabled
        syncSettingsWindow()
        yuwpLog("Hold to talk \(enabled ? "enabled" : "disabled")")
    }

    private func applyExperimentalDirectTextFieldInsertion(_ enabled: Bool) {
        guard enabled != Config.shared.experimentalDirectTextFieldInsertionEnabled else { return }
        Config.shared.experimentalDirectTextFieldInsertionEnabled = enabled
        syncSettingsWindow()
        yuwpLog("Experimental direct text-field insertion \(enabled ? "enabled" : "disabled") (applies next dictation session)")
    }

    private func applyExperimentalDirectTerminalInsertion(_ enabled: Bool) {
        guard enabled != Config.shared.experimentalDirectTerminalInsertionEnabled else { return }
        Config.shared.experimentalDirectTerminalInsertionEnabled = enabled
        syncSettingsWindow()
        yuwpLog("Experimental direct terminal insertion \(enabled ? "enabled" : "disabled") (applies next dictation session)")
    }

    private func applyServerPort(_ port: UInt16) {
        guard port != Config.shared.serverPort else { return }
        Config.shared.serverPort = port
        asrProvider.port = port

        if !ServerRuntimePolicy.shouldRestartProviderForPortChange(
            serverMode: Config.shared.serverMode,
            transport: Config.shared.asrTransport
        ) {
            syncSettingsWindow()
            yuwpLog("Server port set to \(port) (applies when HTTP transport is active)")
            return
        }

        restartProviderForSettingsChange()
        yuwpLog("Server port changed to: \(port)")
    }

    private func restartProviderForSettingsChange() {
        if session?.isActive == true { send(.sessionStopRequested) }
        asrProvider.shutdown()
        if !isSettingsPreview {
            asrProvider.start()
        }
        updateStatus()
        syncSettingsWindow()
    }

    private func applyMicPanelAnimation(_ config: MicPanelAnimationConfig) {
        guard Config.shared.micPanelAnimation != config else {
            syncSettingsWindow()
            return
        }
        Config.shared.micPanelAnimation = config
        micPanel.animationConfig = config
        syncSettingsWindow()
        yuwpLog("Mic panel animation changed to: \(config.selection.title)")
    }

    private func applyChimeConfig(_ config: DictationChimeConfig, role: DictationChimeRole) {
        let current = switch role {
        case .start: Config.shared.startChime
        case .stop: Config.shared.stopChime
        }
        guard current != config else {
            syncSettingsWindow()
            return
        }

        switch role {
        case .start:
            Config.shared.startChime = config
        case .stop:
            Config.shared.stopChime = config
        }

        syncSettingsWindow()
        yuwpLog("\(role.title) changed to: \(config.selection.title)")
    }

    private func chooseCustomChime(for role: DictationChimeRole) {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = false
        panel.canChooseFiles = true
        panel.allowsMultipleSelection = false
        panel.allowedContentTypes = [.audio]
        panel.message = "Choose an audio file for \(role.title.lowercased())."

        guard panel.runModal() == .OK, let url = panel.url else {
            syncSettingsWindow()
            return
        }

        do {
            let asset = try DictationChimeAssetManager.importSound(from: url)
            var config = switch role {
            case .start: Config.shared.startChime
            case .stop: Config.shared.stopChime
            }
            config.selection = .custom
            config.customAsset = asset
            applyChimeConfig(config, role: role)
        } catch {
            showAlert(title: "Sound import failed", message: error.localizedDescription)
            syncSettingsWindow()
        }
    }

    private func previewChime(role: DictationChimeRole, config: DictationChimeConfig) {
        chimePlayer.play(role, config: config)
    }

    /// Pushes current settings into the Settings window: always for `controller` (about to show),
    /// otherwise only while the window is open. The status menu rebuilds its own device list on open.
    private func syncSettingsWindow(_ controller: SettingsWindowController? = nil) {
        updateSaveRecordingsMenuItem()
        guard let target = controller ?? settingsWindowController,
              controller != nil || target.store.isWindowVisible
        else { return }
        target.sync(makeSettingsSnapshot())
    }

    private func refreshInstalledModels() {
        let installedRepoIds = Set(
            // Below macOS 26 the Cohere models are not offered anywhere, installed or not.
            ASRModelCatalog.available.map(\.repoId).filter { ModelLocator.resolve($0) != nil }
        )
        let transcriptionModel = Config.shared.transcriptionModel
        settingsInstalledModels = SettingsInstalledModels(
            repoIds: installedRepoIds,
            transcriptionModelInstalled: installedRepoIds.contains(transcriptionModel)
                || ModelLocator.resolve(transcriptionModel) != nil,
            alignerInstalled: ModelLocator.resolve(NativeASRProvider.defaultAlignerModel) != nil
        )
    }

    private func makeSettingsSnapshot() -> SettingsSnapshot {
        let alignerRepoId = NativeASRProvider.defaultAlignerModel
        let activeDownload = appState.activeModelDownload
        // A batch-only model downloads from the Models list and reports there.
        let modelListDownload = activeDownload.flatMap {
            Self.downloadBecomesDictationModel($0.repoId) || $0.repoId == alignerRepoId ? nil : $0
        }
        let transcriptionDownloadStatus = activeDownload?.repoId == alignerRepoId || modelListDownload != nil
            ? nil : activeDownload?.status
        let alignerDownloadStatus = activeDownload?.repoId == alignerRepoId ? activeDownload?.status : nil

        return SettingsSnapshot(
            dictationBinding: Config.shared.dictationBinding,
            dictationHoldToTalk: Config.shared.dictationHoldToTalk,
            audioInputSelection: Config.shared.audioInputSelection,
            availableAudioInputs: settingsAudioInputs,
            dictationLanguageMode: Config.shared.dictationLanguageMode,
            fixedDictationLanguage: Config.shared.fixedDictationLanguage,
            supportedDictationLanguages: Config.shared.supportedDictationLanguages,
            experimentalDirectTextFieldInsertionEnabled: Config.shared.experimentalDirectTextFieldInsertionEnabled,
            experimentalDirectTerminalInsertionEnabled: Config.shared.experimentalDirectTerminalInsertionEnabled,
            serverMode: Config.shared.serverMode,
            serverPort: Config.shared.serverPort,
            asrTransport: Config.shared.asrTransport,
            providerState: appState.providerState,
            transcriptionModel: Config.shared.transcriptionModel,
            installedModelRepoIds: settingsInstalledModels.repoIds,
            recommendedModelRepoId: DownloadableASRModel.recommendedRepoId(physicalMemory: ProcessInfo.processInfo.physicalMemory),
            transcriptionModelInstalled: settingsInstalledModels.transcriptionModelInstalled,
            keepLoadedModels: Config.shared.keepLoadedModels,
            modelListDownload: modelListDownload,
            batchCommitEnabled: Config.shared.batchCommitEnabled,
            finalPassModel: Config.shared.finalPassModel,
            transcriptionDownloadStatus: transcriptionDownloadStatus,
            alignerDownloadStatus: alignerDownloadStatus,
            isModelDownloadInProgress: activeDownload != nil,
            alignerModelRepoId: alignerRepoId,
            alignerInstalled: settingsInstalledModels.alignerInstalled,
            saveRecordings: Config.shared.saveRecordings,
            diagnosticLoggingEnabled: Config.shared.diagnosticLoggingEnabled,
            recordingsDir: Config.shared.recordingsDir,
            usingDefaultRecordingsDir: Config.shared.usesDefaultRecordingsDir,
            micPanelAnimation: Config.shared.micPanelAnimation,
            startChime: Config.shared.startChime,
            stopChime: Config.shared.stopChime,
            vocabularyHints: settingsVocabularyHints,
            vocabularyFilePath: vocabularyHintSource.yuwpURL.path,
            vocabularyToolPath: NativeASRProvider.findServerBinary() ?? "yuwp-asr"
        )
    }

    private func rebuildAudioInputMenu() {
        guard let audioInputSubmenu else { return }
        let availableInputs = audioInputCatalog.availableInputDevices()
        let selection = Config.shared.audioInputSelection
        audioInputSubmenu.removeAllItems()

        let systemDefaultTitle: String
        if let defaultDevice = availableInputs.first(where: \.isDefault) {
            systemDefaultTitle = "System Default — \(defaultDevice.name)"
        } else {
            systemDefaultTitle = "System Default"
        }
        let systemDefaultItem = NSMenuItem(
            title: systemDefaultTitle,
            action: #selector(selectAudioInputFromMenu(_:)),
            keyEquivalent: ""
        )
        systemDefaultItem.target = self
        systemDefaultItem.state = selection == .systemDefault ? .on : .off
        systemDefaultItem.representedObject = AudioInputSelection.systemDefault.persistenceString as NSString
        audioInputSubmenu.addItem(systemDefaultItem)

        if !availableInputs.isEmpty {
            audioInputSubmenu.addItem(.separator())
        }

        for device in availableInputs {
            let item = NSMenuItem(title: device.menuTitle, action: #selector(selectAudioInputFromMenu(_:)), keyEquivalent: "")
            item.target = self
            item.state = selection == device.selection ? .on : .off
            item.representedObject = device.selection.persistenceString as NSString
            audioInputSubmenu.addItem(item)
        }

        if case .device(let uid) = selection, !availableInputs.contains(where: { $0.uid == uid }) {
            audioInputSubmenu.addItem(.separator())
            let unavailable = NSMenuItem(title: "Unavailable device — using system default for now", action: nil, keyEquivalent: "")
            unavailable.isEnabled = false
            audioInputSubmenu.addItem(unavailable)
        }
    }

    @objc private func selectAudioInputFromMenu(_ sender: NSMenuItem) {
        let raw = sender.representedObject as? String
        applyAudioInputSelection(AudioInputSelection(persistenceString: raw))
    }

    func menuWillOpen(_ menu: NSMenu) {
        guard menu == statusItem?.menu else { return }
        rebuildAudioInputMenu()
    }

    // MARK: - Status

    private func updateStatus() {
        let status = appState.statusDisplay(port: asrProvider.port)
        statusMenuItem.title = status.title
        statusMenuItem.image = menuSymbol(named: status.symbolName, accessibilityDescription: status.title)
        statusMenuItem.isEnabled = status.isEnabled
        switch status.behavior {
        case .none:
            statusMenuItem.action = nil
            statusMenuItem.target = nil
        case .openAccessibilitySettings:
            statusMenuItem.action = #selector(openAccessibilitySettings)
            statusMenuItem.target = self
        case .openMicrophoneSettings:
            statusMenuItem.action = #selector(openMicrophoneSettings)
            statusMenuItem.target = self
        case .openSettings:
            statusMenuItem.action = #selector(openModelSettings)
            statusMenuItem.target = self
        }
    }

    /// The "Model missing" status item opens the pane where the model is downloaded.
    @objc private func openModelSettings() {
        showSettings(pane: .transcription)
    }

    nonisolated static func requiredDictationModelLabels(transcriptionModel: String) -> [String] {
        ModelLocator.resolve(transcriptionModel) == nil ? ["Model"] : []
    }

    // MARK: - Models

    private func setBatchCommitEnabled(_ newValue: Bool) {
        if newValue, ModelLocator.resolve(Config.shared.transcriptionModel) == nil {
            showAlert(
                title: "Model missing",
                message: "Pick or download a valid model before enabling the final accuracy pass."
            )
            syncSettingsWindow()
            return
        }
        guard Config.shared.batchCommitEnabled != newValue else { return }
        applyModelConfig(batchCommitEnabled: newValue)
        yuwpLog("Final accuracy pass \(newValue ? "enabled" : "disabled")")
    }

    private func applyModelSpec(_ spec: String) {
        let trimmed = spec.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            syncSettingsWindow()
            return
        }

        if ModelLocator.resolve(trimmed) != nil {
            applyModelConfig(transcriptionModel: trimmed)
            yuwpLog("Model changed to: \(trimmed)")
            return
        }

        if ModelLocator.isRepoId(trimmed) {
            let alert = NSAlert()
            alert.messageText = "Download model from Hugging Face?"
            alert.informativeText = "Yuwp couldn't find `\(trimmed)` locally. Download it now into Application Support so the app can manage it directly? This same model is used for live decoding and the optional final accuracy pass."
            alert.addButton(withTitle: "Download")
            alert.addButton(withTitle: "Save Anyway")
            alert.addButton(withTitle: "Cancel")
            switch alert.runModal() {
            case .alertFirstButtonReturn:
                Task { await downloadModel(repoId: trimmed) }
            case .alertSecondButtonReturn:
                applyModelConfig(transcriptionModel: trimmed)
            default:
                syncSettingsWindow()
            }
            return
        }

        showAlert(
            title: "Model folder not found",
            message: "Yuwp couldn't find a valid model directory at `\(trimmed)`. Pick a folder with config.json, model.safetensors, vocab.json, and merges.txt."
        )
        syncSettingsWindow()
    }

    private func chooseTranscriptionModelDirectory() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        panel.directoryURL = ModelLocator.localDirectory(for: Config.shared.transcriptionModel)
            ?? ModelLocator.managedRoot()
        panel.message = "Choose a model folder containing config.json, model.safetensors, vocab.json, and merges.txt."

        guard panel.runModal() == .OK, let url = panel.url else {
            syncSettingsWindow()
            return
        }

        let path = url.standardizedFileURL.path
        applyModelSpec(path)
    }

    private func applyModelConfig(
        transcriptionModel: String? = nil,
        batchCommitEnabled: Bool? = nil
    ) {
        if let transcriptionModel {
            Config.shared.transcriptionModel = transcriptionModel
            asrProvider.transcriptionModel = transcriptionModel
        }
        if let batchCommitEnabled {
            Config.shared.batchCommitEnabled = batchCommitEnabled
            asrProvider.batchCommitEnabled = batchCommitEnabled
        }

        refreshInstalledModels()
        syncAppStateFromConfig()
        restartProviderForSettingsChange()
    }

    /// Runs the final pass on this model (nil: the dictation model) and restarts the server to load it.
    private func applyFinalPassModel(_ spec: String?) {
        guard spec != Config.shared.finalPassModel else {
            syncSettingsWindow()
            return
        }
        Config.shared.finalPassModel = spec
        asrProvider.finalPassModel = spec
        syncSettingsWindow()
        restartProviderForSettingsChange()
        yuwpLog("Final pass model: \(spec ?? "same as live model")")
    }

    /// Keeps these models in memory beside the dictation model and restarts the server to load them.
    private func applyKeepLoadedModels(_ models: [String]) {
        guard models != Config.shared.keepLoadedModels else {
            syncSettingsWindow()
            return
        }
        Config.shared.keepLoadedModels = models
        asrProvider.keepLoadedModels = models
        syncSettingsWindow()
        restartProviderForSettingsChange()
        yuwpLog("Models kept in memory: \(models.isEmpty ? "none" : models.joined(separator: ", "))")
    }

    /// A downloaded model becomes the dictation model unless it is the aligner or a final
    /// pass model (Cohere Transcribe 2), which the Models list downloads.
    nonisolated static func downloadBecomesDictationModel(_ repoId: String) -> Bool {
        repoId != NativeASRProvider.defaultAlignerModel
            && ASRModelCatalog.entry(named: repoId)?.finalPassDownload != true
    }

    private func showAlert(title: String, message: String) {
        let alert = NSAlert()
        alert.messageText = title
        alert.informativeText = message
        alert.addButton(withTitle: "OK")
        alert.runModal()
    }

    private func downloadStatusLabel(for repoId: String) -> String {
        if repoId == NativeASRProvider.defaultAlignerModel {
            return "Word-level alignment model"
        }
        if let entry = DownloadableASRModel.entry(forRepoId: repoId), entry.finalPassDownload {
            return entry.label
        }
        return ModelLocator.shortRepoName(repoId)
    }

    private func downloadModel(repoId: String, activateForTranscription: Bool = true) async {
        let statusLabel = downloadStatusLabel(for: repoId)
        send(.modelDownloadStatusChanged(repoId: repoId, status: "Preparing \(statusLabel)…"))

        do {
            let _ = try await ModelDownloadManager.shared.download(repoId: repoId) { [weak self] progress, status in
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    let pct = Int(progress * 100)
                    let message = "\(statusLabel) \(pct)% — \(status)"
                    yuwpLog("Model download progress: \(message)")
                    self.send(.modelDownloadStatusChanged(repoId: repoId, status: message))
                }
            }

            send(.modelDownloadStatusChanged(repoId: repoId, status: nil))
            if activateForTranscription {
                applyModelConfig(transcriptionModel: repoId)
            } else if repoId == NativeASRProvider.defaultAlignerModel {
                refreshInstalledModels()
                syncAppStateFromConfig()
                restartProviderForSettingsChange()
            } else {
                // The server finds a new model on its next request; only the final pass
                // model needs a restart, to load it as the batch role.
                refreshInstalledModels()
                syncSettingsWindow()
                if Config.shared.batchCommitEnabled, repoId == Config.shared.finalPassModel {
                    restartProviderForSettingsChange()
                }
            }
            yuwpLog("Downloaded model: \(repoId)")
        } catch {
            send(.modelDownloadStatusChanged(repoId: repoId, status: nil))
            syncSettingsWindow()
            showAlert(title: "Model download failed", message: error.localizedDescription)
            yuwpLog("Model download failed: \(repoId) — \(error.localizedDescription)")
        }
    }

    // MARK: - Recording Settings

    @objc private func toggleSaveRecordings(_ sender: NSMenuItem) {
        applySaveRecordings(!Config.shared.saveRecordings)
    }

    private func applySaveRecordings(_ enabled: Bool) {
        guard Config.shared.saveRecordings != enabled else {
            syncSettingsWindow()
            return
        }
        Config.shared.saveRecordings = enabled
        asrProvider.saveRecordings = enabled
        restartProviderForSettingsChange()
        syncSettingsWindow()
        yuwpLog("Save recordings \(enabled ? "enabled" : "disabled")")
    }

    private func applyDiagnosticLogging(_ enabled: Bool) {
        guard Config.shared.diagnosticLoggingEnabled != enabled else {
            syncSettingsWindow()
            return
        }

        Config.shared.diagnosticLoggingEnabled = enabled
        setYuwpDiagnosticLoggingEnabled(enabled)
        asrProvider.diagnosticLoggingEnabled = enabled
        restartProviderForSettingsChange()
        syncSettingsWindow()

        if enabled {
            yuwpLog("Diagnostic logging enabled")
        }
    }

    private func chooseRecordingsDirectory() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        panel.directoryURL = Config.shared.recordingsDir
        panel.message = "Choose where Yuwp should save recorded audio files."
        if panel.runModal() == .OK, let url = panel.url {
            Config.shared.setRecordingsDir(url)
            asrProvider.recordingsDir = Config.shared.recordingsDir
            restartProviderForSettingsChange()
            syncSettingsWindow()
            yuwpLog("Recordings location changed to: \(Config.shared.recordingsDir.path)")
        }
    }

    private func resetRecordingsDirectory() {
        Config.shared.resetRecordingsDir()
        asrProvider.recordingsDir = Config.shared.recordingsDir
        restartProviderForSettingsChange()
        syncSettingsWindow()
        yuwpLog("Recordings location reset to default: \(Config.shared.defaultRecordingsDir.path)")
    }

    private func revealRecordingsDirectory() {
        NSWorkspace.shared.activateFileViewerSelecting([Config.shared.recordingsDir])
    }

    /// Reveals the server logs in Finder: yuwp-asr.log, and the TTS lane's yuwp-tts.log when present.
    private static func showLogs() {
        let asrLog = RotatingLogFile.asrServer.url
        let logsDir = asrLog.deletingLastPathComponent()
        let logs = [asrLog, logsDir.appendingPathComponent("yuwp-tts.log")]
            .filter { FileManager.default.fileExists(atPath: $0.path) }
        if logs.isEmpty {
            NSWorkspace.shared.open(logsDir)
        } else {
            NSWorkspace.shared.activateFileViewerSelecting(logs)
        }
    }

    // MARK: - Enter Replay

    /// Post a Return key event to the focused app after dictation commits.
    private func replayEnterKey() {
        let returnKeyCode: CGKeyCode = 36
        if let down = CGEvent(keyboardEventSource: nil, virtualKey: returnKeyCode, keyDown: true) {
            down.post(tap: .cgSessionEventTap)
        }
        if let up = CGEvent(keyboardEventSource: nil, virtualKey: returnKeyCode, keyDown: false) {
            up.post(tap: .cgSessionEventTap)
        }
        yuwpLog("Enter replayed after commit")
    }

    // MARK: - Recording

    private func saveRecording(
        _ audio: DictationKeptAudio,
        sessionID: String?,
        recording: SessionRecordingState
    ) -> RecordingArtifactHandle? {
        let context = RecordingArtifactContext(
            sessionID: sessionID,
            transcriptionModel: recording.transcriptionModel,
            dictationLanguageMode: recording.dictationLanguageMode,
            languageHint: recording.languageHint
        )

        do {
            let artifact = try RecordingArtifactWriter.writeRecording(
                audio: audio,
                directory: recording.recordingsDir,
                context: context
            )
            let sid = sessionID ?? "unknown"
            yuwpLog(
                "Recording saved: sid=\(sid) path=\(artifact.audioURL.path) "
                    + "(\(String(format: "%.1f", artifact.durationSeconds))s)"
            )
            return artifact
        } catch {
            yuwpLog("Failed to save recording: \(error)")
            return nil
        }
    }
}

extension AppDelegate: SPUStandardUserDriverDelegate {
    nonisolated var supportsGentleScheduledUpdateReminders: Bool { true }

    nonisolated func standardUserDriverShouldHandleShowingScheduledUpdate(
        _ update: SUAppcastItem,
        andInImmediateFocus immediateFocus: Bool
    ) -> Bool {
        immediateFocus
    }

    nonisolated func standardUserDriverWillHandleShowingUpdate(
        _ handleShowingUpdate: Bool,
        forUpdate update: SUAppcastItem,
        state: SPUUserUpdateState
    ) {
        guard !handleShowingUpdate else { return }
        Task { @MainActor in
            self.setSparkleUpdateAvailable(true)
        }
    }

    nonisolated func standardUserDriverDidReceiveUserAttention(forUpdate update: SUAppcastItem) {
        Task { @MainActor in
            self.setSparkleUpdateAvailable(false)
        }
    }

    nonisolated func standardUserDriverWillFinishUpdateSession() {
        Task { @MainActor in
            self.setSparkleUpdateAvailable(false)
        }
    }
}
