import DictationCore
import Foundation
import Testing
@testable import Yuwp

@Suite("DictationSession")
@MainActor
struct DictationSessionTests {

    // MARK: - Helpers

    private struct Harness {
        let session: DictationSession
        let engine: FakeEngineSession
        let signals: YuwpCaptureSignals
        let injector: MockTextInjector
        let events: EventCollector
        let requests: () -> [DictationTakeRequest]
    }

    private func makeSession() -> Harness {
        let engine = FakeDictationEngine()
        let signals = YuwpCaptureSignals()
        let injector = MockTextInjector()
        let events = EventCollector()
        let session = DictationSession(
            engine: engine,
            request: DictationTakeRequest(locale: Locale(identifier: "en_US")),
            capture: signals,
            textInjector: injector
        )
        session.onEvent = { events.handler($0) }
        return Harness(
            session: session,
            engine: engine.session,
            signals: signals,
            injector: injector,
            events: events,
            requests: { engine.requests }
        )
    }

    /// A partial the test waits for: once it is injected or shown, every event before it ran.
    private func sendSentinel(_ h: Harness) async {
        h.engine.simulatePartial("sentinel")
        await waitForCondition {
            h.injector.lastInjected == "sentinel" || h.events.presentations.last?.displayText.isEmpty == false
        }
    }

    private func finished(_ h: Harness) -> Int {
        h.events.events.filter { $0 == .finished }.count
    }

    // MARK: - Start

    @Test func startCapturesTargetAndStartsTheEngineSession() async {
        let h = makeSession()

        await h.session.start()

        #expect(h.session.isActive)
        #expect(h.injector.captureCallCount == 1)
        #expect(h.engine.startCallCount == 1)
        #expect(h.events.presentations.last?.bubbleStyle == .compact)
        #expect(h.events.presentations.last?.surfaceMode == .nativeField)
    }

    @Test func startIsIdempotent() async {
        let h = makeSession()

        await h.session.start()
        await h.session.start()

        #expect(h.engine.startCallCount == 1)
        #expect(h.requests().count == 1)
    }

    // MARK: - Stop

    @Test func stopReturnsTheEnginesKeptAudio() async {
        let h = makeSession()
        h.engine.keptAudioOnStop = DictationKeptAudio(pcm16: Data([1, 2, 3, 4]))

        await h.session.start()
        let kept = await h.session.stop()

        #expect(!h.session.isActive)
        #expect(h.engine.stopCallCount == 1)
        #expect(kept?.pcm16 == Data([1, 2, 3, 4]))
    }

    @Test func stopIsGuardedWhenNotActive() async {
        let h = makeSession()

        let kept = await h.session.stop()

        #expect(kept == nil)
        #expect(h.engine.stopCallCount == 0)
    }

    @Test func stopBeforeDelayedStartFinishesAndBlocksTheStart() async {
        let h = makeSession()

        _ = await h.session.stop()
        await h.session.start()

        #expect(h.events.events == [.finished])
        #expect(!h.session.isActive)
        #expect(h.requests().isEmpty)
    }

    // MARK: - Cancel

    @Test func cancelDiscardsWithoutFinalPassOrCommit() async {
        let h = makeSession()
        var finalTranscripts: [String] = []
        h.session.onFinalTranscript = { finalTranscripts.append($0) }

        await h.session.start()
        h.engine.simulatePartial("hello there")
        await waitForCondition { h.injector.injectCallCount == 1 }
        #expect(h.injector.injectCallCount == 1)

        await h.session.cancel()

        #expect(!h.session.isActive)
        #expect(h.engine.cancelCallCount == 1)
        #expect(h.engine.stopCallCount == 0)
        #expect(h.injector.discardCallCount == 1)
        #expect(h.injector.commitCallCount == 0)
        #expect(h.injector.releaseCallCount == 1)
        #expect(finished(h) == 1)

        // The final-result timeout does not commit the last live text either.
        h.session.finalResultTimedOut()
        #expect(h.injector.commitCallCount == 0)
        #expect(finalTranscripts.isEmpty)
        #expect(finished(h) == 1)
    }

    @Test func cancelBeforeDelayedStartFinishesAndBlocksTheStart() async {
        let h = makeSession()

        await h.session.cancel()
        await h.session.start()

        #expect(h.events.events == [.finished])
        #expect(h.requests().isEmpty)
        #expect(h.engine.cancelCallCount == 0)
        #expect(h.injector.discardCallCount == 0)
    }

    // MARK: - Live Snapshots

    @Test func partialResultInjectsFullTextIntoLiveSurface() async {
        let h = makeSession()
        h.injector.surfaceMode = .nativeField
        await h.session.start()

        h.engine.simulatePartial("Hello world")
        await waitForCondition { h.injector.lastInjected == "Hello world" }

        #expect(h.injector.lastInjected == "Hello world")
        #expect(h.events.presentations.last?.bubbleStyle == .compact)
        #expect(h.events.presentations.last?.displayText == "")
    }

    @Test func partialResultFiltersEmptyText() async {
        let h = makeSession()
        await h.session.start()

        for text in ["", "   ", "None", "none"] {
            h.engine.simulatePartial(text)
        }
        await sendSentinel(h)

        #expect(h.injector.injectCallCount == 1)
        #expect(h.events.presentations.count == 2) // listening + sentinel
    }

    @Test func bubbleClipboardPartialShowsTranscriptBubble() async {
        let h = makeSession()
        h.injector.surfaceMode = .bubbleClipboard
        await h.session.start()

        h.engine.simulatePartial("hello this is long enough to animate quickly")
        await waitForCondition {
            h.events.presentations.contains(where: { $0.bubbleStyle == .transcript })
        }

        let transcriptStates = h.events.presentations.filter { $0.bubbleStyle == .transcript }
        #expect(!transcriptStates.isEmpty)
        #expect(!(transcriptStates.last?.displayText.isEmpty ?? true))
        #expect(h.injector.injectCallCount == 0)
    }

    @Test func liveSurfacePartialKeepsCompactBubble() async {
        let h = makeSession()
        h.injector.surfaceMode = .terminal
        h.injector.targetPosition = NSPoint(x: 100, y: 200)
        await h.session.start()

        h.engine.simulatePartial("Hello")
        await waitForCondition { h.injector.lastInjected == "Hello" }

        #expect(h.events.presentations.last?.surfaceMode == .terminal)
        #expect(h.events.presentations.last?.bubbleStyle == .compact)
        #expect(h.events.presentations.last?.displayText == "")
        #expect(h.events.presentations.last?.caretPosition == NSPoint(x: 100, y: 200))
    }

    @Test func segmentCommitContinuesTypewriterAndEventuallyReachesCommittedText() async {
        let h = makeSession()
        h.injector.surfaceMode = .bubbleClipboard
        await h.session.start()

        h.engine.simulatePartial("hello im testing this")
        h.engine.simulateSegmentCommit("Hello, I'm testing this.")

        await waitForCondition {
            h.events.presentations.last?.displayText == "Hello, I'm testing this."
        }
        #expect(h.injector.injectCallCount == 0)
        #expect(h.events.presentations.last?.bubbleStyle == .transcript)
        #expect(h.events.presentations.last?.displayText == "Hello, I'm testing this.")
    }

    @Test func partialRewriteStillProgressesInsteadOfFreezingPreview() async {
        let h = makeSession()
        h.injector.surfaceMode = .bubbleClipboard
        await h.session.start()

        h.engine.simulatePartial("So the final.")
        h.engine.simulatePartial("So the final output is actually good.")

        await waitForCondition {
            h.events.presentations.last?.displayText.contains("output") == true
        }
        #expect(h.events.presentations.last?.displayText.contains("output") == true)
    }

    @Test func segmentCommitInjectsCommittedTextIntoLiveSurface() async {
        let h = makeSession()
        h.injector.surfaceMode = .terminal
        await h.session.start()

        h.engine.simulateSegmentCommit("Hello world")
        await waitForCondition { h.injector.lastInjected == "Hello world" }

        #expect(h.injector.lastInjected == "Hello world")
        #expect(h.events.presentations.last?.bubbleStyle == .compact)
        #expect(h.events.presentations.last?.surfaceMode == .terminal)
    }

    @Test func segmentCommitWithoutRecentPartialStillAnimatesToCompletion() async {
        let h = makeSession()
        h.injector.surfaceMode = .bubbleClipboard
        await h.session.start()

        h.engine.simulateSegmentCommit("So the final output is actually good.")

        await waitForCondition {
            h.events.presentations.last?.displayText == "So the final output is actually good."
        }
        #expect(h.events.presentations.last?.displayText == "So the final output is actually good.")
    }

    @Test func multiplePartialsAllInjected() async {
        let h = makeSession()
        h.injector.surfaceMode = .terminal
        await h.session.start()

        for text in ["H", "He", "Hel", "Hell", "Hello"] {
            h.engine.simulatePartial(text)
        }
        await waitForCondition { h.injector.lastInjected == "Hello" }

        #expect(h.injector.injectCallCount == 5)
        #expect(h.injector.lastInjected == "Hello")
    }

    // MARK: - Final Result

    @Test func finalResultCommitsTextAndFinishes() async {
        let h = makeSession()
        await h.session.start()
        _ = await h.session.stop()

        h.engine.simulateFinal("Hello world")
        await waitForCondition { finished(h) == 1 }

        #expect(h.injector.commitCallCount == 1)
        #expect(h.injector.lastCommitted == "Hello world")
        #expect(h.injector.releaseCallCount == 1)
    }

    @Test func finalResultReportsTranscriptBeforeCommit() async {
        let h = makeSession()
        var callbackTranscript: String?
        var commitHadCallback = false
        h.injector.onCommit = { commitHadCallback = callbackTranscript != nil }
        h.session.onFinalTranscript = { callbackTranscript = $0 }

        await h.session.start()
        _ = await h.session.stop()
        h.engine.simulateFinal("Hello world")
        await waitForCondition { finished(h) == 1 }

        #expect(callbackTranscript == "Hello world")
        #expect(commitHadCallback)
    }

    @Test func finalCommitOverridesPartials() async {
        let h = makeSession()
        await h.session.start()
        h.engine.simulatePartial("Helo wrld")
        await waitForCondition { h.injector.lastInjected == "Helo wrld" }

        _ = await h.session.stop()
        h.engine.simulateFinal("Hello world")
        await waitForCondition { finished(h) == 1 }

        #expect(h.injector.lastCommitted == "Hello world")
    }

    @Test(arguments: ["", "   "])
    func emptyFinalKeepsLastLiveText(emptyFinal: String) async {
        let h = makeSession()
        var finalTranscript: String?
        h.session.onFinalTranscript = { finalTranscript = $0 }

        await h.session.start()
        h.engine.simulatePartial("hello world")
        await waitForCondition { h.injector.lastInjected == "hello world" }

        _ = await h.session.stop()
        h.engine.simulateFinal(emptyFinal)
        await waitForCondition { finished(h) == 1 }

        #expect(h.injector.commitCallCount == 1)
        #expect(h.injector.lastCommitted == "hello world")
        #expect(finalTranscript == "hello world")
    }

    @Test func emptyTakeCommitsEmptyFinal() async {
        let h = makeSession()
        var finalTranscript: String?
        h.session.onFinalTranscript = { finalTranscript = $0 }

        await h.session.start()
        _ = await h.session.stop()
        h.engine.simulateFinal("")
        await waitForCondition { finished(h) == 1 }

        #expect(finalTranscript == "")
        #expect(h.injector.lastCommitted == "")
    }

    @Test func missingFinalCommitsLastLiveBubbleTextBeforeRelease() async {
        let h = makeSession()
        h.injector.surfaceMode = .bubbleClipboard
        var finalTranscript: String?
        var callbackBeforeCommit = false
        var commitBeforeRelease = false
        h.session.onFinalTranscript = { finalTranscript = $0 }
        h.injector.onCommit = {
            callbackBeforeCommit = finalTranscript == "Hello from Oppi"
            commitBeforeRelease = h.injector.releaseCallCount == 0
        }

        await h.session.start()
        h.engine.simulatePartial("Hello from Oppi")
        await waitForCondition {
            h.events.presentations.contains(where: { $0.bubbleStyle == .transcript })
        }
        _ = await h.session.stop()
        #expect(h.injector.injectCallCount == 0)

        h.session.finalResultTimedOut()

        #expect(h.injector.commitCallCount == 1)
        #expect(h.injector.lastCommitted == "Hello from Oppi")
        #expect(finalTranscript == "Hello from Oppi")
        #expect(callbackBeforeCommit)
        #expect(commitBeforeRelease)
        #expect(h.injector.releaseCallCount == 1)
        #expect(finished(h) == 1)

        h.engine.simulateFinal("late final")
        await Task.yield()
        #expect(h.injector.commitCallCount == 1)
    }

    @Test(arguments: ["", "   ", "none", "NONE"])
    func missingFinalDoesNotCommitEmptyOrNone(text: String) async {
        let h = makeSession()
        h.injector.surfaceMode = .bubbleClipboard
        var reported = false
        h.session.onFinalTranscript = { _ in reported = true }
        await h.session.start()
        h.engine.simulatePartial(text)
        _ = await h.session.stop()
        h.session.finalResultTimedOut()

        #expect(h.injector.commitCallCount == 0)
        #expect(!reported)
        #expect(h.injector.releaseCallCount == 1)
    }

    @Test(arguments: [DictationSurfaceMode.nativeField, .terminal, .bubbleClipboard], ["", "none"])
    func timeoutCommitsFullUsablePartialAfterInvalidPartial(
        surface: DictationSurfaceMode, invalid: String
    ) async {
        let h = makeSession()
        h.injector.surfaceMode = surface
        let fullText = "A complete live transcript that is long enough to still be animating"
        var reported: String?
        h.session.onFinalTranscript = { reported = $0 }
        await h.session.start()
        h.engine.simulatePartial(fullText)
        if surface == .bubbleClipboard {
            await waitForCondition { h.events.presentations.last?.displayText.isEmpty == false }
            #expect(h.events.presentations.last?.displayText != fullText)
        } else {
            await waitForCondition { h.injector.lastInjected == fullText }
        }

        h.engine.simulatePartial(invalid)
        _ = await h.session.stop()
        h.session.finalResultTimedOut()

        #expect(h.injector.commitCallCount == 1)
        #expect(h.injector.lastCommitted == fullText)
        #expect(reported == fullText)
        #expect(h.injector.releaseCallCount == 1)
        #expect(finished(h) == 1)
    }

    @Test(arguments: [DictationSurfaceMode.nativeField, .terminal, .bubbleClipboard], ["", "none"])
    func errorCommitsFullUsablePartialAfterInvalidPartial(
        surface: DictationSurfaceMode, invalid: String
    ) async {
        let h = makeSession()
        h.injector.surfaceMode = surface
        let fullText = "A complete live transcript that is long enough to still be animating"
        var reported: String?
        h.session.onFinalTranscript = { reported = $0 }
        await h.session.start()
        h.engine.simulatePartial(fullText)
        if surface == .bubbleClipboard {
            await waitForCondition { h.events.presentations.last?.displayText.isEmpty == false }
            #expect(h.events.presentations.last?.displayText != fullText)
        } else {
            await waitForCondition { h.injector.lastInjected == fullText }
        }

        h.engine.simulatePartial(invalid)
        h.engine.simulateError("decoder crashed")
        await waitForCondition { finished(h) == 1 }

        #expect(h.engine.cancelCallCount == 1)
        #expect(h.injector.commitCallCount == 1)
        #expect(h.injector.lastCommitted == fullText)
        #expect(reported == fullText)
        #expect(h.injector.releaseCallCount == 1)
    }

    @Test func missingFinalUsesVisibleBubbleTextWhenLatestPartialIsNone() async {
        let h = makeSession()
        h.injector.surfaceMode = .bubbleClipboard
        await h.session.start()
        h.engine.simulateSegmentCommit("Hello from Oppi")
        await waitForCondition { h.events.presentations.last?.displayText == "Hello from Oppi" }
        #expect(h.events.presentations.last?.displayText == "Hello from Oppi")
        h.engine.simulatePartial("none")
        _ = await h.session.stop()
        h.session.finalResultTimedOut()

        #expect(h.injector.lastCommitted == "Hello from Oppi")
    }

    @Test func errorCommitsLastLiveBubbleTextBeforeRelease() async {
        let h = makeSession()
        h.injector.surfaceMode = .bubbleClipboard
        var finalTranscript: String?
        var callbackBeforeCommit = false
        var commitBeforeRelease = false
        h.session.onFinalTranscript = { finalTranscript = $0 }
        h.injector.onCommit = {
            callbackBeforeCommit = finalTranscript == "Hello from Oppi"
            commitBeforeRelease = h.injector.releaseCallCount == 0
        }

        await h.session.start()
        h.engine.simulatePartial("Hello from Oppi")
        await waitForCondition {
            h.events.presentations.contains(where: { $0.bubbleStyle == .transcript })
        }

        h.engine.simulateError("decoder crashed")
        await waitForCondition { finished(h) == 1 }

        #expect(h.engine.cancelCallCount == 1)
        #expect(h.injector.commitCallCount == 1)
        #expect(h.injector.lastCommitted == "Hello from Oppi")
        #expect(finalTranscript == "Hello from Oppi")
        #expect(callbackBeforeCommit)
        #expect(commitBeforeRelease)
        #expect(h.injector.releaseCallCount == 1)
    }

    @Test func errorDuringStopCommitsLastLiveText() async {
        let h = makeSession()
        await h.session.start()
        h.engine.simulatePartial("hello there")
        await waitForCondition { h.injector.lastInjected == "hello there" }

        _ = await h.session.stop()
        h.engine.simulateError("stop failed")
        await waitForCondition { finished(h) == 1 }

        #expect(h.injector.lastCommitted == "hello there")
        #expect(h.injector.releaseCallCount == 1)
    }

    // MARK: - Engine Start Failure and Loss

    @Test func startAbortsWhenTheEngineFailsToStart() async {
        let h = makeSession()
        h.engine.startError = RemoteFakeError.failed("no microphone")

        await h.session.start()
        await waitForCondition { finished(h) == 1 }

        #expect(!h.session.isActive)
        #expect(h.injector.releaseCallCount == 1)
        #expect(h.injector.commitCallCount == 0)
        #expect(h.events.presentations.isEmpty)
        #expect(finished(h) == 1)
    }

    @Test func errorStopsTheSession() async {
        let h = makeSession()

        await h.session.start()
        h.engine.simulateError("decoder crashed")
        await waitForCondition { finished(h) == 1 }

        #expect(!h.session.isActive)
        #expect(h.engine.cancelCallCount == 1)
        #expect(h.engine.stopCallCount == 0)
        #expect(h.injector.releaseCallCount == 1)
    }

    @Test func lostEngineRequestsStop() async {
        let h = makeSession()
        var stopRequested = false
        h.session.onRequestStop = { stopRequested = true }
        await h.session.start()

        h.engine.simulateEngineLost()
        await waitForCondition { stopRequested }

        #expect(stopRequested)
        #expect(h.session.isActive)
    }

    // MARK: - Full Session Lifecycle

    @Test func fullLifecycleWithLiveInjection() async {
        let h = makeSession()
        h.injector.surfaceMode = .nativeField
        h.injector.targetPosition = NSPoint(x: 50, y: 50)

        await h.session.start()
        #expect(h.session.isActive)
        #expect(h.injector.captureCallCount == 1)
        #expect(h.events.presentations.last?.bubbleStyle == .compact)

        h.engine.simulatePartial("Hello")
        await waitForCondition { h.injector.lastInjected == "Hello" }
        #expect(h.events.presentations.filter { $0.bubbleStyle == .transcript }.isEmpty)

        h.engine.simulatePartial("Hello world")
        await waitForCondition { h.injector.lastInjected == "Hello world" }
        #expect(h.injector.injectCallCount == 2)

        _ = await h.session.stop()
        #expect(!h.session.isActive)

        h.engine.simulateFinal("Hello, world.")
        await waitForCondition { finished(h) == 1 }
        #expect(h.injector.commitCallCount == 1)
        #expect(h.injector.lastCommitted == "Hello, world.")
        #expect(h.injector.releaseCallCount == 1)
    }

    @Test func fullLifecycleWithClipboardFallback() async {
        let h = makeSession()
        h.injector.surfaceMode = .bubbleClipboard

        await h.session.start()
        #expect(h.events.presentations.last?.bubbleStyle == .compact)

        h.engine.simulatePartial("hello this is long enough to animate quickly")
        await waitForCondition {
            h.events.presentations.contains(where: { $0.bubbleStyle == .transcript })
        }
        #expect(h.injector.injectCallCount == 0)

        _ = await h.session.stop()
        h.engine.simulateFinal("Hello")
        await waitForCondition { finished(h) == 1 }
        #expect(h.injector.commitCallCount == 1)
        #expect(h.injector.lastCommitted == "Hello")
    }

    @Test func onRequestStopCallbackWorks() async {
        let h = makeSession()
        var stopRequested = false
        h.session.onRequestStop = { stopRequested = true }

        await h.session.start()
        #expect(h.session.isActive)

        h.session.onRequestStop?()
        #expect(stopRequested)
    }

    // MARK: - Repeated Sessions

    @Test func threeConsecutiveSessionsAllStartAndFinish() async {
        let injector = MockTextInjector()
        for i in 1...3 {
            let engine = FakeDictationEngine()
            let session = DictationSession(
                engine: engine,
                request: DictationTakeRequest(locale: Locale(identifier: "en_US")),
                capture: YuwpCaptureSignals(),
                textInjector: injector
            )
            let events = EventCollector()
            session.onEvent = { events.handler($0) }

            await session.start()
            #expect(session.isActive, "Session \(i) should be active after start")

            engine.session.simulatePartial("hello")
            _ = await session.stop()
            engine.session.simulateFinal("hello")
            await waitForCondition { events.events.contains(.finished) }

            #expect(!session.isActive, "Session \(i) should be inactive after final")
            #expect(events.events.contains(.finished), "Session \(i) should have finished")
        }
        #expect(injector.commitCallCount == 3)
    }

    // MARK: - Levels and Capture Warnings

    @Test func audioLevelForwardedAsEvent() async {
        let h = makeSession()
        await h.session.start()

        h.engine.simulateLevel(0.75)
        await waitForCondition { h.events.events.contains(.audioLevel(0.75)) }

        #expect(h.events.events.contains(.audioLevel(0.75)))
    }

    @Test(arguments: [
        CaptureWarning.routeChanged,
        .silentInput(seconds: 2.0),
        .captureLost("ring buffer overflow"),
    ])
    func captureWarningRequestsStop(warning: CaptureWarning) async {
        let h = makeSession()
        var stopRequested = false
        h.session.onRequestStop = { stopRequested = true }
        await h.session.start()

        h.signals.onWarning?(warning)

        #expect(stopRequested)
    }

    @Test func stopDetachesCaptureSignals() async {
        let h = makeSession()
        await h.session.start()
        #expect(h.signals.onWarning != nil)

        _ = await h.session.stop()

        #expect(h.signals.onWarning == nil)
        #expect(h.signals.onMicOpened == nil)
    }

    // MARK: - Async Start / Stop Suspension Races

    @MainActor
    private final class AsyncGate {
        private var isOpen = false
        private var waiters: [CheckedContinuation<Void, Never>] = []

        func wait() async {
            guard !isOpen else { return }
            await withCheckedContinuation { continuation in
                waiters.append(continuation)
            }
        }

        func open() {
            guard !isOpen else { return }
            isOpen = true
            let pending = waiters
            waiters.removeAll()
            for waiter in pending {
                waiter.resume()
            }
        }
    }

    @Test func micOpenedEmitsListeningPresentationBeforeStartReturns() async {
        let h = makeSession()
        let startEntered = AsyncGate()
        let startRelease = AsyncGate()
        h.engine.onStartSuspend = {
            h.signals.onMicOpened?()
            startEntered.open()
            await startRelease.wait()
        }

        let startTask = Task { await h.session.start() }
        await startEntered.wait()

        // Presentation is emitted as soon as the mic opens, before first audio arrives.
        #expect(h.events.presentations.count == 1)
        #expect(h.events.presentations.last?.bubbleStyle == .compact)

        startRelease.open()
        await startTask.value

        // Returning from start() must not emit a duplicate listening presentation.
        #expect(h.events.presentations.count == 1)
    }

    @Test func stopDuringSuspendedStartStopsTheEngineAndCommitsItsFinal() async {
        let h = makeSession()
        let startEntered = AsyncGate()
        let startRelease = AsyncGate()
        h.engine.onStartSuspend = {
            startEntered.open()
            await startRelease.wait()
        }

        let startTask = Task { await h.session.start() }
        await startEntered.wait()

        let kept = await h.session.stop()
        #expect(kept == nil)
        #expect(!h.session.isActive)
        #expect(h.engine.stopCallCount == 1)
        #expect(!h.events.events.contains(.finished))

        // Unblock start(); it must not re-activate or emit listening.
        startRelease.open()
        await startTask.value
        #expect(!h.session.isActive)
        #expect(h.events.presentations.isEmpty)

        h.engine.simulateFinal("after stop")
        await waitForCondition { finished(h) == 1 }
        #expect(h.injector.lastCommitted == "after stop")
    }

    @Test func cancelDuringSuspendedStartDiscardsWithoutCommit() async {
        let h = makeSession()
        let startEntered = AsyncGate()
        let startRelease = AsyncGate()
        h.engine.onStartSuspend = {
            startEntered.open()
            await startRelease.wait()
        }

        let startTask = Task { await h.session.start() }
        await startEntered.wait()

        await h.session.cancel()

        #expect(!h.session.isActive)
        #expect(h.engine.cancelCallCount == 1)
        #expect(h.engine.stopCallCount == 0)
        #expect(h.injector.discardCallCount == 1)
        #expect(h.injector.commitCallCount == 0)
        #expect(h.events.events == [.finished])

        // Resuming start() after cancel must be a complete no-op.
        startRelease.open()
        await startTask.value
        #expect(h.events.events == [.finished])
        #expect(h.events.presentations.isEmpty)
    }

    @Test func liveUpdatesDuringStopDoNotInjectAndTheFinalCommitsOnce() async {
        let h = makeSession()
        let stopEntered = AsyncGate()
        let stopRelease = AsyncGate()
        h.engine.keptAudioOnStop = DictationKeptAudio(pcm16: Data([1, 2, 3, 4]))
        h.engine.onStopSuspend = {
            stopEntered.open()
            await stopRelease.wait()
        }

        await h.session.start()
        h.engine.simulatePartial("hello")
        await waitForCondition { h.injector.lastInjected == "hello" }
        let presentationsBeforeStop = h.events.presentations.count
        let injectsBeforeStop = h.injector.injectCallCount

        let stopTask = Task { await h.session.stop() }
        await stopEntered.wait()

        // Stop's trailing updates land in the take without touching the target or the panel.
        h.engine.simulatePartial("late partial")
        h.engine.simulateSegmentCommit("late segment")
        h.engine.simulateFinal("Hello, world.")
        await waitForCondition { finished(h) == 1 }

        #expect(h.events.presentations.count == presentationsBeforeStop)
        #expect(h.injector.injectCallCount == injectsBeforeStop)
        #expect(h.injector.commitCallCount == 1)
        #expect(h.injector.lastCommitted == "Hello, world.")

        stopRelease.open()
        let kept = await stopTask.value
        #expect(kept?.pcm16 == Data([1, 2, 3, 4]))
        #expect(finished(h) == 1)
    }

    @Test func updatesDuringSuspendedCancelDoNotCommitOrReshowPanel() async {
        let h = makeSession()
        let cancelEntered = AsyncGate()
        let cancelRelease = AsyncGate()
        var finalTranscripts: [String] = []
        h.session.onFinalTranscript = { finalTranscripts.append($0) }
        h.engine.onCancelSuspend = {
            cancelEntered.open()
            await cancelRelease.wait()
        }

        await h.session.start()
        h.engine.simulatePartial("draft text")
        await waitForCondition { h.injector.lastInjected == "draft text" }
        let presentationsBeforeCancel = h.events.presentations.count
        let injectsBeforeCancel = h.injector.injectCallCount

        let cancelTask = Task { await h.session.cancel() }
        await cancelEntered.wait()

        h.engine.simulatePartial("should not inject")
        h.engine.simulateFinal("should not commit")
        for _ in 0..<10 { await Task.yield() }

        #expect(h.events.presentations.count == presentationsBeforeCancel)
        #expect(h.injector.injectCallCount == injectsBeforeCancel)
        #expect(h.injector.commitCallCount == 0)
        #expect(finalTranscripts.isEmpty)
        #expect(!h.events.events.contains(.finished))

        cancelRelease.open()
        await cancelTask.value

        #expect(h.engine.stopCallCount == 0)
        #expect(h.injector.discardCallCount == 1)
        #expect(h.injector.commitCallCount == 0)
        #expect(finalTranscripts.isEmpty)
        #expect(finished(h) == 1)
    }

    @Test func cancelDuringSuspendedStopDiscardsTheRecordingAndText() async {
        let h = makeSession()
        let stopEntered = AsyncGate()
        let stopRelease = AsyncGate()
        h.engine.keptAudioOnStop = DictationKeptAudio(pcm16: Data([9, 8, 7, 6]))
        h.engine.onStopSuspend = {
            stopEntered.open()
            await stopRelease.wait()
        }

        await h.session.start()
        h.engine.simulatePartial("hello")
        await waitForCondition { h.injector.lastInjected == "hello" }

        let stopTask = Task { await h.session.stop() }
        await stopEntered.wait()

        await h.session.cancel()
        stopRelease.open()
        let kept = await stopTask.value

        #expect(kept == nil)
        #expect(h.engine.cancelCallCount == 1)
        #expect(h.injector.discardCallCount == 1)
        #expect(h.injector.commitCallCount == 0)
        #expect(finished(h) == 1)
    }

    @Test func cancelDuringSuspendedFailureDiscardsWithoutCommitting() async {
        let h = makeSession()
        let cancelEntered = AsyncGate()
        let cancelRelease = AsyncGate()
        var finalTranscripts: [String] = []
        h.session.onFinalTranscript = { finalTranscripts.append($0) }
        h.engine.onCancelSuspend = {
            cancelEntered.open()
            await cancelRelease.wait()
        }

        await h.session.start()
        h.engine.simulatePartial("live preview")
        await waitForCondition { h.injector.lastInjected == "live preview" }

        h.engine.simulateError("decoder crashed")
        await cancelEntered.wait()

        let cancelTask = Task { await h.session.cancel() }
        await Task.yield()

        cancelRelease.open()
        await cancelTask.value
        for _ in 0..<10 { await Task.yield() }

        #expect(h.engine.stopCallCount == 0)
        #expect(h.injector.discardCallCount == 1)
        #expect(h.injector.commitCallCount == 0)
        #expect(finalTranscripts.isEmpty)
        #expect(finished(h) == 1)
    }

    @Test func beginStopBlocksQueuedPartialInjectionAndTypewriterBeforeTeardownRuns() async throws {
        // 1. Live injection: a partial already queued ahead of stop must not inject.
        let live = makeSession()
        live.injector.surfaceMode = .nativeField
        await live.session.start()
        live.engine.simulatePartial("before stop")
        await waitForCondition { live.injector.lastInjected == "before stop" }
        let injectsBeforeStop = live.injector.injectCallCount
        let presentationsBeforeStop = live.events.presentations.count

        live.engine.simulatePartial("queued late partial")
        let liveStopTask = try #require(live.session.beginStop())
        #expect(!live.session.isActive)

        _ = await liveStopTask.value
        live.engine.simulateFinal("Final text.")
        await waitForCondition { finished(live) == 1 }
        #expect(live.injector.injectCallCount == injectsBeforeStop)
        #expect(live.events.presentations.count == presentationsBeforeStop)
        #expect(live.injector.lastCommitted == "Final text.")

        // 2. Bubble clipboard: the typewriter timer must not emit presentations after beginStop().
        let bubble = makeSession()
        bubble.injector.surfaceMode = .bubbleClipboard
        let stopRelease = AsyncGate()
        bubble.engine.onStopSuspend = { await stopRelease.wait() }
        await bubble.session.start()
        bubble.engine.simulatePartial("A long transcript that keeps the typewriter timer running across ticks")
        await waitForCondition {
            bubble.events.presentations.contains(where: { $0.bubbleStyle == .transcript })
        }
        let bubblePresentationsBeforeStop = bubble.events.presentations.count

        bubble.engine.simulatePartial("queued partial right before stop")
        let bubbleStopTask = try #require(bubble.session.beginStop())
        #expect(!bubble.session.isActive)

        // Wait past multiple 16ms typewriter ticks while the engine stop is still pending.
        try? await Task.sleep(nanoseconds: 50_000_000)
        #expect(bubble.events.presentations.count == bubblePresentationsBeforeStop)

        stopRelease.open()
        _ = await bubbleStopTask.value
        #expect(bubble.events.presentations.count == bubblePresentationsBeforeStop)
    }

    @Test func beginCancelBlocksQueuedFailureFromCommittingCancelledText() async throws {
        let h = makeSession()
        var finalTranscripts: [String] = []
        h.session.onFinalTranscript = { finalTranscripts.append($0) }

        await h.session.start()
        h.engine.simulatePartial("draft that must be cancelled")
        await waitForCondition { h.injector.lastInjected == "draft that must be cancelled" }

        // Queue a failure without yielding, then synchronously cancel: the failure must not
        // commit the cancelled draft.
        h.engine.simulateError("queued failure before cancel")
        let cancelTask = try #require(h.session.beginCancel())
        #expect(!h.session.isActive)

        await cancelTask.value
        for _ in 0..<10 { await Task.yield() }

        #expect(h.engine.stopCallCount == 0)
        #expect(h.injector.discardCallCount == 1)
        #expect(h.injector.commitCallCount == 0)
        #expect(finalTranscripts.isEmpty)
        #expect(finished(h) == 1)
    }
}
