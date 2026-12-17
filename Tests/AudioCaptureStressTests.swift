@preconcurrency import AVFoundation
import DictationAudio
import Foundation
import Testing
@testable import Yuwp

@Suite(
    "Audio Capture Stress",
    .tags(.integration),
    .enabled(
        if: ProcessInfo.processInfo.environment["AUDIO_STRESS_TEST"] != nil,
        "Set AUDIO_STRESS_TEST=1 (requires microphone permission)."
    )
)
@MainActor
struct AudioCaptureStressTests {
    private enum StressFailure: Error, CustomStringConvertible {
        case noInputDevices
        case startTimedOut(iteration: Int, selection: String, timeoutMs: Int)
        case stopTimedOut(iteration: Int, selection: String, timeoutMs: Int)
        case startReturnedFalse(iteration: Int, selection: String)

        var description: String {
            switch self {
            case .noInputDevices:
                "No audio input devices were discovered"
            case .startTimedOut(let iteration, let selection, let timeoutMs):
                "start() timed out (iteration=\(iteration), selection=\(selection), timeoutMs=\(timeoutMs))"
            case .stopTimedOut(let iteration, let selection, let timeoutMs):
                "stop() timed out (iteration=\(iteration), selection=\(selection), timeoutMs=\(timeoutMs))"
            case .startReturnedFalse(let iteration, let selection):
                "start() returned false (iteration=\(iteration), selection=\(selection))"
            }
        }
    }

    private final class LockedBox<T>: @unchecked Sendable {
        private let lock = NSLock()
        private var storage: T?

        func set(_ value: T) {
            lock.lock()
            storage = value
            lock.unlock()
        }

        func get() -> T? {
            lock.lock()
            defer { lock.unlock() }
            return storage
        }
    }

    private let catalog = SystemAudioInputCatalog()
    private let baseIterations: Int
    private let holdSeconds: TimeInterval
    private let settleSeconds: TimeInterval
    private let startTimeoutMs: Int
    private let stopTimeoutMs: Int

    init() {
        let env = ProcessInfo.processInfo.environment

        baseIterations = max(1, Self.intEnv(env, "AUDIO_STRESS_ITERATIONS", default: 60))
        holdSeconds = TimeInterval(max(20, Self.intEnv(env, "AUDIO_STRESS_HOLD_MS", default: 250))) / 1000.0
        settleSeconds = TimeInterval(max(0, Self.intEnv(env, "AUDIO_STRESS_SETTLE_MS", default: 50))) / 1000.0
        startTimeoutMs = max(250, Self.intEnv(env, "AUDIO_STRESS_START_TIMEOUT_MS", default: 4000))
        stopTimeoutMs = max(250, Self.intEnv(env, "AUDIO_STRESS_STOP_TIMEOUT_MS", default: 4000))
    }

    @Test func rapidStartStopOnSystemDefault() async throws {
        try await runLoop(
            selections: [.systemDefault],
            iterations: baseIterations
        )
    }

    @Test func startStopWhileSwitchingInputSelections() async throws {
        let devices = catalog.availableInputDevices()
        guard !devices.isEmpty else {
            throw StressFailure.noInputDevices
        }

        var selections: [AudioInputSelection] = [.systemDefault]
        selections.append(contentsOf: devices.map(\.selection))

        // Ensure each discovered selection is exercised multiple times.
        let iterations = max(baseIterations, selections.count * 20)
        try await runLoop(
            selections: selections,
            iterations: iterations
        )
    }

    private func runLoop(
        selections: [AudioInputSelection],
        iterations: Int
    ) async throws {
        guard !selections.isEmpty else { throw StressFailure.noInputDevices }

        for iteration in 0..<iterations {
            let selection = selections[iteration % selections.count]
            let selectionLabel = selection.persistenceString
            let capture = YuwpMicrophone(
                inputCatalog: catalog,
                inputSelection: selection,
                signals: YuwpCaptureSignals()
            )

            let started = try await startWithTimeout(
                capture,
                iteration: iteration,
                selectionLabel: selectionLabel
            )
            guard started else {
                throw StressFailure.startReturnedFalse(
                    iteration: iteration,
                    selection: selectionLabel
                )
            }

            try await Task.sleep(for: .seconds(holdSeconds))
            try await stopWithTimeout(
                capture,
                iteration: iteration,
                selectionLabel: selectionLabel
            )
            if settleSeconds > 0 {
                try await Task.sleep(for: .seconds(settleSeconds))
            }
        }
    }

    private func startWithTimeout(
        _ capture: YuwpMicrophone,
        iteration: Int,
        selectionLabel: String
    ) async throws -> Bool {
        let result = LockedBox<Bool>()
        let task = Task { @MainActor in
            do {
                // The format and route wait RemoteDictationEngine asks for.
                _ = try await capture.start(
                    feeding: { _ in DiscardingFeed() },
                    format: DictationCaptureFormat(
                        format: try DictationMicrophone.speechFormat(),
                        waitForPreferredRoute: true
                    )
                )
                result.set(true)
            } catch {
                result.set(false)
            }
        }
        let deadline = ContinuousClock.now + .milliseconds(startTimeoutMs)
        while result.get() == nil, ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(10))
        }
        guard let started = result.get() else {
            task.cancel()
            throw StressFailure.startTimedOut(
                iteration: iteration,
                selection: selectionLabel,
                timeoutMs: startTimeoutMs
            )
        }
        return started
    }

    private func stopWithTimeout(
        _ capture: YuwpMicrophone,
        iteration: Int,
        selectionLabel: String
    ) async throws {
        let finished = LockedBox<Bool>()
        let task = Task { @MainActor in
            await capture.stop(flush: true)
            finished.set(true)
        }
        let deadline = ContinuousClock.now + .milliseconds(stopTimeoutMs)
        while finished.get() == nil, ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(10))
        }
        guard finished.get() != nil else {
            task.cancel()
            throw StressFailure.stopTimedOut(
                iteration: iteration,
                selection: selectionLabel,
                timeoutMs: stopTimeoutMs
            )
        }
    }

    private final class DiscardingFeed: DictationCaptureFeed {
        func feed(_: AVAudioPCMBuffer, at _: AVAudioTime?, nativeLevel: Float) -> Float? { nativeLevel }
        func flush() {}
        func captureLost(_: Error) {}
    }

    private static func intEnv(
        _ env: [String: String],
        _ key: String,
        default defaultValue: Int
    ) -> Int {
        guard let raw = env[key], let value = Int(raw) else { return defaultValue }
        return value
    }
}
