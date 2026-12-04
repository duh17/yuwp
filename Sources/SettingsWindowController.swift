import AppKit
import SwiftUI

enum SettingsPane: String, CaseIterable {
    case general
    case transcription
    case advanced

    var title: String {
        switch self {
        case .general: "General"
        case .transcription: "Transcription"
        case .advanced: "Advanced"
        }
    }

    var systemImage: String {
        switch self {
        case .general: "gearshape"
        case .transcription: "waveform"
        case .advanced: "gearshape.2"
        }
    }
}

/// The standard macOS Settings window: a non-customizable toolbar of panes, the window title
/// following the visible pane, and the last-viewed pane restored on the next open.
@MainActor
final class SettingsWindowController: NSWindowController, NSWindowDelegate {
    private static let selectedPaneKey = "settingsSelectedPane"

    let store: SettingsStore
    /// Called when the window becomes key, so the app can reread what it shows from the system.
    var onBecomeKey: (() -> Void)?

    init(store: SettingsStore) {
        self.store = store

        let tabs = SettingsTabViewController()
        tabs.tabStyle = .toolbar
        tabs.addPane(.general, view: GeneralSettingsPane(store: store))
        tabs.addPane(.transcription, view: TranscriptionSettingsPane(store: store))
        tabs.addPane(.advanced, view: AdvancedSettingsPane(store: store))
        tabs.selectedTabViewItemIndex = SettingsPane.allCases.firstIndex(of: Self.initialPane()) ?? 0
        tabs.onSelectPane = { pane in
            UserDefaults.standard.set(pane.rawValue, forKey: Self.selectedPaneKey)
        }

        let window = NSWindow(contentViewController: tabs)
        window.styleMask = [.titled, .closable]
        super.init(window: window)
        window.delegate = self
        window.center()
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) {
        fatalError("init(coder:) has not been implemented")
    }

    private static func initialPane() -> SettingsPane {
        let requested = ProcessInfo.processInfo.environment["YUWP_SETTINGS_INITIAL_SECTION"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        return requested.flatMap(SettingsPane.init(rawValue:))
            ?? UserDefaults.standard.string(forKey: selectedPaneKey).flatMap(SettingsPane.init(rawValue:))
            ?? .general
    }

    func select(_ pane: SettingsPane) {
        guard let tabs = contentViewController as? SettingsTabViewController,
              let index = SettingsPane.allCases.firstIndex(of: pane)
        else { return }
        tabs.selectedTabViewItemIndex = index
    }

    override func showWindow(_ sender: Any?) {
        updateMaxPaneHeight()
        super.showWindow(sender)
        store.isWindowVisible = true
    }

    func windowWillClose(_ notification: Notification) {
        store.isWindowVisible = false
    }

    func windowDidBecomeKey(_ notification: Notification) {
        onBecomeKey?()
    }

    func windowDidChangeScreen(_ notification: Notification) {
        updateMaxPaneHeight()
    }

    /// Caps each pane so the window, title bar and toolbar included, fits the screen's visible frame.
    private func updateMaxPaneHeight() {
        guard let window, let screen = window.screen ?? NSScreen.main else { return }
        let chromeHeight = window.frame.height - (window.contentView?.frame.height ?? 0)
        store.maxPaneHeight = screen.visibleFrame.height - chromeHeight
    }

    func sync(_ snapshot: SettingsSnapshot) {
        store.sync(snapshot)
    }
}

@MainActor
private final class SettingsTabViewController: NSTabViewController {
    var onSelectPane: ((SettingsPane) -> Void)?

    func addPane<Content: View>(_ pane: SettingsPane, view: Content) {
        let host = NSHostingController(rootView: view)
        host.sizingOptions = [.preferredContentSize]
        host.title = pane.title
        let item = NSTabViewItem(viewController: host)
        item.identifier = pane.rawValue
        item.label = pane.title
        item.image = NSImage(systemSymbolName: pane.systemImage, accessibilityDescription: pane.title)
        addTabViewItem(item)
    }

    override func tabView(_ tabView: NSTabView, didSelect tabViewItem: NSTabViewItem?) {
        super.tabView(tabView, didSelect: tabViewItem)
        if let raw = tabViewItem?.identifier as? String, let pane = SettingsPane(rawValue: raw) {
            onSelectPane?(pane)
        }
    }
}
