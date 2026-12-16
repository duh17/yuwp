import ASRIPC
import Foundation
import Testing
@testable import Yuwp
import YuwpModelCatalog

@Suite("AppState")
struct AppStateTests {
    @Test func shortcutStartsListeningWhenProviderIsReady() {
        var state = AppState(
            settings: AppSettingsState(serverMode: .localhost),
            hasAccessibilityPermission: true,
            microphonePermission: .granted,
            providerState: .ready
        )

        let effects = state.send(.shortcutReceived(ShortcutEvent(command: .dictation, phase: .pressed, timestamp: 0)))

        #expect(state.sessionPhase == .listening)
        #expect(effects == [.startDictation])
    }

    @Test func shortcutWhileStoppingDoesNotStartAnotherSession() {
        var state = AppState(
            settings: AppSettingsState(serverMode: .localhost),
            hasAccessibilityPermission: true,
            providerState: .ready,
            sessionPhase: .stopping
        )

        let effects = state.send(.shortcutReceived(ShortcutEvent(command: .dictation, phase: .pressed, timestamp: 0)))

        #expect(state.sessionPhase == .stopping)
        #expect(effects.isEmpty)
    }

    @Test func enterInterceptedStopsThenFinishedReplaysEnter() {
        var state = AppState(
            settings: AppSettingsState(serverMode: .localhost),
            hasAccessibilityPermission: true,
            providerState: .ready,
            sessionPhase: .listening
        )

        let stopEffects = state.send(.enterIntercepted)

        #expect(state.sessionPhase == .stopping)
        #expect(state.pendingEnterReplay)
        #expect(stopEffects == [
            .log("Enter intercepted — stopping dictation, will replay Enter after commit"),
            .stopDictation,
            .hideMicPanel,
        ])

        let finishEffects = state.send(.sessionEvent(.finished))

        #expect(state.sessionPhase == .idle)
        #expect(!state.pendingEnterReplay)
        #expect(finishEffects == [.hideMicPanel, .replayEnter])
    }

    @Test func escapeCancelsWithoutReplayingEnter() {
        var state = AppState(
            settings: AppSettingsState(serverMode: .localhost),
            hasAccessibilityPermission: true,
            providerState: .ready,
            sessionPhase: .listening
        )

        let cancelEffects = state.send(.escapeIntercepted)

        #expect(state.sessionPhase == .stopping)
        #expect(!state.pendingEnterReplay)
        #expect(cancelEffects == [
            .log("Escape pressed — cancelling dictation"),
            .cancelDictation,
            .hideMicPanel,
        ])

        let finishEffects = state.send(.sessionEvent(.finished))

        #expect(state.sessionPhase == .idle)
        #expect(finishEffects == [.hideMicPanel])
    }

    @Test(arguments: [AppSessionPhase.idle, .stopping])
    func escapeOutsideListeningDoesNothing(phase: AppSessionPhase) {
        var state = AppState(
            settings: AppSettingsState(serverMode: .localhost),
            hasAccessibilityPermission: true,
            providerState: .ready,
            sessionPhase: phase
        )

        #expect(state.send(.escapeIntercepted).isEmpty)
        #expect(state.sessionPhase == phase)
    }

    @Test(arguments: [AppSessionPhase.idle, .stopping])
    func presentationAndAudioLevelOutsideListeningAreIgnored(phase: AppSessionPhase) {
        var state = AppState(
            settings: AppSettingsState(serverMode: .localhost),
            hasAccessibilityPermission: true,
            providerState: .ready,
            sessionPhase: phase
        )
        let presentation = DictationPresentationState(
            surfaceMode: .bubbleClipboard,
            bubbleStyle: .transcript,
            displayText: "late update",
            committedText: "",
            activeText: "late update",
            caretPosition: .zero
        )

        #expect(state.send(.sessionEvent(.presentation(presentation))).isEmpty)
        #expect(state.send(.sessionEvent(.audioLevel(0.5))).isEmpty)
        #expect(state.sessionPhase == phase)
    }

    @Test func presentationAndAudioLevelDuringListeningUpdateMicPanel() {
        var state = AppState(
            settings: AppSettingsState(serverMode: .localhost),
            hasAccessibilityPermission: true,
            providerState: .ready,
            sessionPhase: .listening
        )
        let presentation = DictationPresentationState(
            surfaceMode: .bubbleClipboard,
            bubbleStyle: .transcript,
            displayText: "hello",
            committedText: "",
            activeText: "hello",
            caretPosition: .zero
        )

        #expect(state.send(.sessionEvent(.presentation(presentation))) == [.presentMicPanel(presentation)])
        #expect(state.send(.sessionEvent(.audioLevel(0.4))) == [.updateMicLevel(0.4)])
    }

    @Test func holdToTalkReleaseStopsAfterThreshold() {
        var state = AppState(
            settings: AppSettingsState(serverMode: .localhost, holdToTalk: true),
            hasAccessibilityPermission: true,
            microphonePermission: .granted,
            providerState: .ready
        )

        #expect(state.send(.shortcutReceived(ShortcutEvent(command: .dictation, phase: .pressed, timestamp: 100))) == [.startDictation])
        let releaseEffects = state.send(.shortcutReceived(ShortcutEvent(command: .dictation, phase: .released, timestamp: 101)))

        #expect(state.sessionPhase == .stopping)
        #expect(releaseEffects == [.stopDictation, .hideMicPanel])
    }

    @Test func shortcutLogsMissingModelWhileProviderIsUnavailable() {
        var state = AppState(
            settings: AppSettingsState(serverMode: .localhost),
            hasAccessibilityPermission: true,
            microphonePermission: .granted,
            providerState: .starting,
            missingConfiguredModelLabels: ["Model"]
        )

        let effects = state.send(.shortcutReceived(ShortcutEvent(command: .dictation, phase: .pressed, timestamp: 0)))

        #expect(state.sessionPhase == .idle)
        #expect(effects == [
            .log("Model missing — open Settings → Transcription to download it")
        ])
    }

    @Test func shortcutRequestsMicrophonePermissionWhenUndetermined() {
        var state = AppState(
            settings: AppSettingsState(serverMode: .localhost),
            hasAccessibilityPermission: true,
            microphonePermission: .notDetermined,
            providerState: .ready
        )

        let effects = state.send(.shortcutReceived(ShortcutEvent(command: .dictation, phase: .pressed, timestamp: 0)))

        #expect(state.sessionPhase == .idle)
        #expect(effects == [
            .log("Microphone permission required — requesting access"),
            .requestMicrophonePermission,
        ])
    }

    @Test func shortcutLogsWhenMicrophonePermissionDenied() {
        var state = AppState(
            settings: AppSettingsState(serverMode: .localhost),
            hasAccessibilityPermission: true,
            microphonePermission: .denied,
            providerState: .ready
        )

        let effects = state.send(.shortcutReceived(ShortcutEvent(command: .dictation, phase: .pressed, timestamp: 0)))

        #expect(state.sessionPhase == .idle)
        #expect(effects == [
            .log("Microphone permission denied — open System Settings → Privacy & Security → Microphone")
        ])
    }

    @Test func providerReadyLogsReadiness() {
        var state = AppState()

        let effects = state.send(.providerStateChanged(.ready))

        #expect(state.providerState == .ready)
        #expect(effects == [.log("STT provider ready")])
    }

    @Test func statusDisplayUsesReducerState() {
        let state = AppState(
            settings: AppSettingsState(serverMode: .allInterfaces),
            hasAccessibilityPermission: true,
            providerState: .ready,
            sessionPhase: .idle,
            pendingEnterReplay: false,
            activeModelDownload: nil,
            missingConfiguredModelLabels: []
        )

        let status = state.statusDisplay(port: 7936)

        #expect(status == AppStatusDisplay(
            title: "Ready (0.0.0.0:7936)",
            symbolName: "checkmark.circle.fill",
            isEnabled: false,
            behavior: .none
        ))
    }

    @Test func statusDisplayShowsStdioWhenConfiguredForLocalhost() {
        let state = AppState(
            settings: AppSettingsState(serverMode: .localhost, asrTransport: .stdio),
            hasAccessibilityPermission: true,
            providerState: .ready
        )

        let status = state.statusDisplay(port: 7936)

        #expect(status == AppStatusDisplay(
            title: "Ready (stdio)",
            symbolName: "checkmark.circle.fill",
            isEnabled: false,
            behavior: .none
        ))
    }

    @Test func statusDisplayShowsMicrophoneActionWhenDenied() {
        let state = AppState(
            settings: AppSettingsState(serverMode: .localhost),
            hasAccessibilityPermission: true,
            microphonePermission: .denied,
            providerState: .ready
        )

        let status = state.statusDisplay(port: 7936)

        #expect(status == AppStatusDisplay(
            title: "Grant Microphone Permission",
            symbolName: "mic.slash.fill",
            isEnabled: true,
            behavior: .openMicrophoneSettings
        ))
    }

    @Test func statusDisplayShowsSettingsActionWhenModelMissing() {
        let state = AppState(
            settings: AppSettingsState(serverMode: .localhost),
            hasAccessibilityPermission: true,
            providerState: .ready,
            missingConfiguredModelLabels: ["Model"]
        )

        let status = state.statusDisplay(port: 7936)

        #expect(status == AppStatusDisplay(
            title: "Model missing",
            symbolName: "exclamationmark.triangle.fill",
            isEnabled: true,
            behavior: .openSettings
        ))
    }

    @Test func modelDownloadStatusTracksRepoLifecycle() {
        var state = AppState()

        _ = state.send(.modelDownloadStatusChanged(repoId: "repo-a", status: "Downloading…"))
        #expect(state.activeModelDownload == ModelDownloadActivity(repoId: "repo-a", status: "Downloading…"))

        _ = state.send(.modelDownloadStatusChanged(repoId: "repo-b", status: nil))
        #expect(state.activeModelDownload == ModelDownloadActivity(repoId: "repo-a", status: "Downloading…"))

        _ = state.send(.modelDownloadStatusChanged(repoId: "repo-a", status: nil))
        #expect(state.activeModelDownload == nil)
    }

    @Test func statusDisplayShowsHttpEndpointOnLocalhostWhenUsingHTTPTransport() {
        let state = AppState(
            settings: AppSettingsState(serverMode: .localhost, asrTransport: .http),
            hasAccessibilityPermission: true,
            providerState: .ready
        )

        let status = state.statusDisplay(port: 7936)

        #expect(status == AppStatusDisplay(
            title: "Ready (127.0.0.1:7936)",
            symbolName: "checkmark.circle.fill",
            isEnabled: false,
            behavior: .none
        ))
    }

    @Test func serverRuntimePolicyBehaviorIsConsistent() {
        #expect(ServerRuntimePolicy.effectiveTransport(serverMode: .localhost, requestedTransport: .stdio) == .stdio)
        #expect(ServerRuntimePolicy.effectiveTransport(serverMode: .localhost, requestedTransport: .http) == .http)
        #expect(ServerRuntimePolicy.effectiveTransport(serverMode: .allInterfaces, requestedTransport: .stdio) == .http)
        #expect(ServerRuntimePolicy.effectiveTransport(serverMode: .allInterfaces, requestedTransport: .http) == .http)

        #expect(ServerRuntimePolicy.canUseTransport(.stdio, in: .localhost))
        #expect(ServerRuntimePolicy.canUseTransport(.http, in: .localhost))
        #expect(ServerRuntimePolicy.canUseTransport(.http, in: .allInterfaces))
        #expect(!ServerRuntimePolicy.canUseTransport(.stdio, in: .allInterfaces))

        #expect(!ServerRuntimePolicy.shouldRestartProviderForPortChange(serverMode: .localhost, transport: .stdio))
        #expect(ServerRuntimePolicy.shouldRestartProviderForPortChange(serverMode: .localhost, transport: .http))
        #expect(ServerRuntimePolicy.shouldRestartProviderForPortChange(serverMode: .allInterfaces, transport: .http))
        #expect(ServerRuntimePolicy.shouldRestartProviderForPortChange(serverMode: .allInterfaces, transport: .stdio))
    }
}

@Suite("App model requirements")
struct AppModelRequirementsTests {
    @Test func requiredDictationModelLabelsOnlyGateOnTranscriptionModel() throws {
        let modelDir = try makeTemporaryModelDirectory()
        defer { try? FileManager.default.removeItem(at: modelDir) }

        #expect(AppDelegate.requiredDictationModelLabels(transcriptionModel: modelDir.path).isEmpty)
        #expect(AppDelegate.requiredDictationModelLabels(
            transcriptionModel: "missing-model-\(UUID().uuidString)"
        ) == ["Model"])
    }
}

private func makeTemporaryModelDirectory() throws -> URL {
    let url = FileManager.default.temporaryDirectory
        .appendingPathComponent("yuwp-model-test-\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    for file in ASRModelDownloadFiles.qwenLayout.required {
        _ = FileManager.default.createFile(atPath: url.appendingPathComponent(file).path, contents: Data())
    }
    return url
}
