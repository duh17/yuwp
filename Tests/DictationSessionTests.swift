import Foundation
import Testing
@testable import Yuwp

@Suite("DictationSession")
@MainActor
struct DictationSessionTests {

    // MARK: - Helpers

    private func makeSession() -> (
        session: DictationSession,
        stt: MockSttSession,
        audio: MockAudioCapture,
        injector: MockTextInjector,
        events: EventCollector
    ) {
        let stt = MockSttSession()
        let audio = MockAudioCapture()
        let injector = MockTextInjector()
        let events = EventCollector()

        let session = DictationSession(
            sttSession: stt,
            textInjector: injector,
            audioCapture: audio
        )
        session.onEvent = { events.handler($0) }

        return (session, stt, audio, injector, events)
    }

    /// Polls until `condition` holds. The deadline only guards against a hang: in a full parallel
    /// run the main actor can stall for longer than an animation frame.
    private func waitForCondition(
        timeoutNanoseconds: UInt64 = 5_000_000_000,
        pollNanoseconds: UInt64 = 20_000_000,
        _ condition: @escaping () -> Bool
    ) async {
        let deadline = DispatchTime.now().uptimeNanoseconds + timeoutNanoseconds
        while DispatchTime.now().uptimeNanoseconds < deadline {
            if condition() { return }
            try? await Task.sleep(nanoseconds: pollNanoseconds)
            await Task.yield()
        }
    }

    // MARK: - Start

    @Test func startCapturesTargetAndBeginsSession() async {
        let (session, stt, audio, injector, events) = makeSession()

        await session.start()

        #expect(session.isActive)
        #expect(injector.captureCallCount == 1)
        #expect(stt.beginCallCount == 1)
        #expect(audio.startCallCount == 1)
        #expect(events.presentations.last?.bubbleStyle == .compact)
        #expect(events.presentations.last?.surfaceMode == .nativeField)
    }

    @Test func startIsIdempotent() async {
        let (session, stt, _, _, _) = makeSession()

        await session.start()
        await session.start() // second call should no-op

        #expect(stt.beginCallCount == 1)
    }

    @Test func startPassesLanguageHintToSttSession() async {
        let stt = MockSttSession()
        let audio = MockAudioCapture()
        let injector = MockTextInjector()
        let session = DictationSession(
            sttSession: stt,
            textInjector: injector,
            audioCapture: audio,
            languageHint: "Chinese"
        )

        await session.start()

        #expect(stt.beginLanguage == "Chinese")
    }

    @Test func debugSessionIDPassesThroughFromSttSession() async {
        let (session, stt, _, _, _) = makeSession()
        stt.debugSessionID = "abc123"

        #expect(session.debugSessionID == "abc123")
    }

    // MARK: - Stop

    @Test func stopEndsSessionAndReturnsAudio() async {
        let (session, stt, audio, _, _) = makeSession()
        audio.stopReturnData = Data([1, 2, 3, 4])

        await session.start()
        let pcm = await session.stop()

        #expect(!session.isActive)
        #expect(stt.endCallCount == 1)
        #expect(audio.stopCallCount == 1)
        #expect(pcm?.count == 4)
    }

    @Test func stopIsGuardedWhenNotActive() async {
        let (session, stt, _, _, _) = makeSession()

        let pcm = await session.stop()

        #expect(pcm == nil)
        #expect(stt.endCallCount == 0)
    }

    @Test func stopBeforeDelayedStartFinishesAndBlocksTheStart() async {
        let (session, stt, audio, _, events) = makeSession()

        _ = await session.stop()
        await session.start()

        #expect(events.events == [.finished])
        #expect(!session.isActive)
        #expect(audio.startCallCount == 0)
        #expect(stt.beginCallCount == 0)
    }

    // MARK: - Cancel

    @Test func cancelDiscardsWithoutFinalPassOrCommit() async {
        let (session, stt, audio, injector, events) = makeSession()
        var finalTranscripts: [String] = []
        session.onFinalTranscript = { finalTranscripts.append($0) }

        await session.start()
        stt.simulatePartial("hello there")
        await Task.yield()
        #expect(injector.injectCallCount == 1)

        await session.cancel()

        #expect(!session.isActive)
        #expect(audio.stopCallCount == 1)
        #expect(stt.discardCallCount == 1)
        #expect(stt.endCallCount == 0)
        #expect(injector.discardCallCount == 1)
        #expect(injector.commitCallCount == 0)
        #expect(injector.releaseCallCount == 1)
        #expect(events.events.filter { $0 == .finished }.count == 1)

        // A final that was already in flight is dropped.
        stt.simulateFinal("hello there")
        await Task.yield()
        #expect(injector.commitCallCount == 0)
        #expect(finalTranscripts.isEmpty)
        #expect(events.events.filter { $0 == .finished }.count == 1)

        // The final-result timeout does not commit the last live text either.
        session.finalResultTimedOut()
        #expect(injector.commitCallCount == 0)
    }

    @Test func cancelBeforeDelayedStartFinishesAndBlocksTheStart() async {
        let (session, stt, audio, injector, events) = makeSession()

        await session.cancel()
        await session.start()

        #expect(events.events == [.finished])
        #expect(audio.startCallCount == 0)
        #expect(stt.beginCallCount == 0)
        #expect(stt.discardCallCount == 0)
        #expect(injector.discardCallCount == 0)
    }

    // MARK: - Partial Results

    @Test func partialResultInjectsFullTextIntoLiveSurface() async {
        let (session, stt, _, injector, events) = makeSession()
        injector.surfaceMode = .nativeField
        await session.start()

        stt.simulatePartial("Hello world")
        await Task.yield()

        #expect(injector.injectCallCount >= 1)
        #expect(injector.lastInjected == "Hello world")
        #expect(events.presentations.last?.bubbleStyle == .compact)
        #expect(events.presentations.last?.displayText == "")
    }

    @Test func partialResultFiltersEmptyText() async {
        let (session, stt, _, injector, events) = makeSession()
        await session.start()

        stt.simulatePartial("")
        await Task.yield()
        stt.simulatePartial("   ")
        await Task.yield()
        stt.simulatePartial("None")
        await Task.yield()
        stt.simulatePartial("none")
        await Task.yield()

        #expect(injector.injectCallCount == 0)
        #expect(events.presentations.count == 1) // initial compact state only
    }

    @Test func bubbleClipboardPartialShowsTranscriptBubble() async {
        let (session, stt, _, injector, events) = makeSession()
        injector.surfaceMode = .bubbleClipboard
        await session.start()

        stt.simulatePartial("hello this is long enough to animate quickly")
        await waitForCondition {
            events.presentations.contains(where: { $0.bubbleStyle == .transcript })
        }

        let transcriptStates = events.presentations.filter { $0.bubbleStyle == .transcript }
        #expect(!transcriptStates.isEmpty)
        #expect(!(transcriptStates.last?.displayText.isEmpty ?? true))
        #expect(injector.injectCallCount == 0)
    }

    @Test func liveSurfacePartialKeepsCompactBubble() async {
        let (session, stt, _, injector, events) = makeSession()
        injector.surfaceMode = .terminal
        injector.targetPosition = NSPoint(x: 100, y: 200)
        await session.start()

        stt.simulatePartial("Hello")
        await Task.yield()

        #expect(events.presentations.last?.surfaceMode == .terminal)
        #expect(events.presentations.last?.bubbleStyle == .compact)
        #expect(events.presentations.last?.displayText == "")
        #expect(events.presentations.last?.caretPosition == NSPoint(x: 100, y: 200))
    }

    // MARK: - Segment Commits

    @Test func segmentCommitContinuesTypewriterAndEventuallyReachesCommittedText() async {
        let (session, stt, _, injector, events) = makeSession()
        injector.surfaceMode = .bubbleClipboard
        await session.start()

        stt.simulatePartial("hello im testing this")
        await Task.yield()
        stt.simulateSegmentCommit("Hello, I'm testing this.")
        await Task.yield()

        #expect(injector.injectCallCount == 0)
        #expect(events.presentations.last?.bubbleStyle == .transcript)

        await waitForCondition(timeoutNanoseconds: 1_500_000_000) {
            events.presentations.last?.displayText == "Hello, I'm testing this."
        }
        #expect(events.presentations.last?.displayText == "Hello, I'm testing this.")
    }

    @Test func partialRewriteStillProgressesInsteadOfFreezingPreview() async {
        let (session, stt, _, injector, events) = makeSession()
        injector.surfaceMode = .bubbleClipboard
        await session.start()

        stt.simulatePartial("So the final.")
        await Task.yield()
        stt.simulatePartial("So the final output is actually good.")
        await Task.yield()

        await waitForCondition(timeoutNanoseconds: 1_500_000_000) {
            events.presentations.last?.displayText.contains("output") == true
        }

        #expect(events.presentations.last?.displayText.contains("output") == true)
    }

    @Test func segmentCommitInjectsCommittedTextIntoLiveSurface() async {
        let (session, stt, _, injector, events) = makeSession()
        injector.surfaceMode = .terminal
        injector.targetPosition = NSPoint(x: 100, y: 200)
        await session.start()

        stt.simulateSegmentCommit("Hello world")
        await Task.yield()

        #expect(injector.lastInjected == "Hello world")
        #expect(events.presentations.last?.bubbleStyle == .compact)
        #expect(events.presentations.last?.surfaceMode == .terminal)
    }

    @Test func segmentCommitWithoutRecentPartialStillAnimatesToCompletion() async {
        let (session, stt, _, injector, events) = makeSession()
        injector.surfaceMode = .bubbleClipboard
        await session.start()

        stt.simulateSegmentCommit("So the final output is actually good.")
        await Task.yield()

        await waitForCondition(timeoutNanoseconds: 2_000_000_000) {
            events.presentations.last?.displayText == "So the final output is actually good."
        }

        #expect(events.presentations.last?.displayText == "So the final output is actually good.")
    }

    // MARK: - Final Result

    @Test func finalResultCommitsTextAndFinishes() async {
        let (session, stt, _, injector, events) = makeSession()
        await session.start()
        _ = await session.stop()

        stt.simulateFinal("Hello world")
        await Task.yield()

        #expect(injector.commitCallCount == 1)
        #expect(injector.lastCommitted == "Hello world")
        #expect(injector.releaseCallCount == 1)
        #expect(events.events.contains(.finished))
    }

    @Test func finalResultReportsTranscriptBeforeCommit() async {
        let (session, stt, _, injector, _) = makeSession()
        var callbackTranscript: String?
        var commitHadCallback = false
        injector.onCommit = {
            commitHadCallback = callbackTranscript != nil
        }
        session.onFinalTranscript = { callbackTranscript = $0 }

        await session.start()
        _ = await session.stop()

        stt.simulateFinal("Hello world")
        await Task.yield()

        #expect(callbackTranscript == "Hello world")
        #expect(commitHadCallback)
    }

    @Test func finalResultAfterStopReleasesInjector() async {
        let (session, stt, _, injector, _) = makeSession()
        await session.start()
        _ = await session.stop()

        stt.simulateFinal("Done")
        await Task.yield()

        #expect(injector.commitCallCount == 1)
        #expect(injector.releaseCallCount == 1)
    }

    @Test(arguments: ["", "   "])
    func emptyFinalKeepsLastLiveText(emptyFinal: String) async {
        let (session, stt, _, injector, events) = makeSession()
        var finalTranscript: String?
        session.onFinalTranscript = { finalTranscript = $0 }

        await session.start()
        stt.simulatePartial("hello world")
        await Task.yield()
        #expect(injector.lastInjected == "hello world")

        _ = await session.stop()
        stt.simulateFinal(emptyFinal)
        await Task.yield()

        #expect(injector.commitCallCount == 1)
        #expect(injector.lastCommitted == "hello world")
        #expect(finalTranscript == "hello world")
        #expect(events.events.contains(.finished))
    }

    @Test func missingFinalCommitsLastLiveBubbleTextBeforeRelease() async {
        let (session, stt, _, injector, events) = makeSession()
        injector.surfaceMode = .bubbleClipboard
        var finalTranscript: String?
        var callbackBeforeCommit = false
        var commitBeforeRelease = false
        session.onFinalTranscript = { finalTranscript = $0 }
        injector.onCommit = {
            callbackBeforeCommit = finalTranscript == "Hello from Oppi"
            commitBeforeRelease = injector.releaseCallCount == 0
        }

        await session.start()
        stt.simulatePartial("Hello from Oppi")
        await waitForCondition {
            events.presentations.contains(where: { $0.bubbleStyle == .transcript })
        }
        _ = await session.stop()
        #expect(injector.injectCallCount == 0)

        session.finalResultTimedOut()

        #expect(injector.commitCallCount == 1)
        #expect(injector.lastCommitted == "Hello from Oppi")
        #expect(finalTranscript == "Hello from Oppi")
        #expect(callbackBeforeCommit)
        #expect(commitBeforeRelease)
        #expect(injector.releaseCallCount == 1)
        #expect(events.events.filter { $0 == .finished }.count == 1)

        stt.simulateFinal("late final")
        await Task.yield()
        #expect(injector.commitCallCount == 1)
    }

    @Test(arguments: ["", "   ", "none", "NONE"])
    func missingFinalDoesNotCommitEmptyOrNone(text: String) async {
        let (session, stt, _, injector, _) = makeSession()
        injector.surfaceMode = .bubbleClipboard
        var reported = false
        session.onFinalTranscript = { _ in reported = true }
        await session.start()
        stt.simulatePartial(text)
        await Task.yield()
        _ = await session.stop()
        session.finalResultTimedOut()

        #expect(injector.commitCallCount == 0)
        #expect(!reported)
        #expect(injector.releaseCallCount == 1)
    }

    @Test(arguments: [DictationSurfaceMode.nativeField, .terminal, .bubbleClipboard], ["", "none"])
    func timeoutCommitsFullUsablePartialAfterInvalidPartial(
        surface: DictationSurfaceMode, invalid: String
    ) async {
        let (session, stt, _, injector, events) = makeSession()
        injector.surfaceMode = surface
        let fullText = "A complete live transcript that is long enough to still be animating"
        var reported: String?
        session.onFinalTranscript = { reported = $0 }
        await session.start()
        stt.simulatePartial(fullText)
        if surface == .bubbleClipboard {
            await waitForCondition {
                events.presentations.last?.displayText.isEmpty == false
            }
            #expect(events.presentations.last?.displayText.isEmpty == false)
            #expect(events.presentations.last?.displayText != fullText)
        } else {
            await waitForCondition { injector.lastInjected == fullText }
            #expect(injector.lastInjected == fullText)
        }

        stt.simulatePartial(invalid)
        await Task.yield()
        _ = await session.stop()
        session.finalResultTimedOut()

        #expect(injector.commitCallCount == 1)
        #expect(injector.lastCommitted == fullText)
        #expect(reported == fullText)
        #expect(injector.releaseCallCount == 1)
        #expect(events.events.filter { $0 == .finished }.count == 1)
    }

    @Test(arguments: [DictationSurfaceMode.nativeField, .terminal, .bubbleClipboard], ["", "none"])
    func errorCommitsFullUsablePartialAfterInvalidPartial(
        surface: DictationSurfaceMode, invalid: String
    ) async {
        let (session, stt, audio, injector, events) = makeSession()
        injector.surfaceMode = surface
        let fullText = "A complete live transcript that is long enough to still be animating"
        var reported: String?
        session.onFinalTranscript = { reported = $0 }
        await session.start()
        stt.simulatePartial(fullText)
        if surface == .bubbleClipboard {
            await waitForCondition {
                events.presentations.last?.displayText.isEmpty == false
            }
            #expect(events.presentations.last?.displayText.isEmpty == false)
            #expect(events.presentations.last?.displayText != fullText)
        } else {
            await waitForCondition { injector.lastInjected == fullText }
            #expect(injector.lastInjected == fullText)
        }

        stt.simulatePartial(invalid)
        await Task.yield()
        stt.simulateError("decoder crashed")
        await waitForCondition { events.events.contains(.finished) }

        #expect(audio.stopCallCount == 1)
        #expect(injector.commitCallCount == 1)
        #expect(injector.lastCommitted == fullText)
        #expect(reported == fullText)
        #expect(injector.releaseCallCount == 1)
    }

    @Test func missingFinalUsesVisibleBubbleTextWhenLatestPartialIsNone() async {
        let (session, stt, _, injector, events) = makeSession()
        injector.surfaceMode = .bubbleClipboard
        await session.start()
        stt.simulateSegmentCommit("Hello from Oppi")
        await waitForCondition {
            events.presentations.last?.displayText == "Hello from Oppi"
        }
        #expect(events.presentations.last?.displayText == "Hello from Oppi")
        stt.simulatePartial("none")
        await Task.yield()
        _ = await session.stop()
        session.finalResultTimedOut()

        #expect(injector.lastCommitted == "Hello from Oppi")
    }

    @Test func sttErrorCommitsLastLiveBubbleTextBeforeRelease() async {
        let (session, stt, audio, injector, events) = makeSession()
        injector.surfaceMode = .bubbleClipboard
        var finalTranscript: String?
        var callbackBeforeCommit = false
        var commitBeforeRelease = false
        session.onFinalTranscript = { finalTranscript = $0 }
        injector.onCommit = {
            callbackBeforeCommit = finalTranscript == "Hello from Oppi"
            commitBeforeRelease = injector.releaseCallCount == 0
        }

        await session.start()
        stt.simulatePartial("Hello from Oppi")
        await waitForCondition {
            events.presentations.contains(where: { $0.bubbleStyle == .transcript })
        }
        #expect(injector.injectCallCount == 0)

        stt.simulateError("decoder crashed")
        await waitForCondition { events.events.contains(.finished) }

        #expect(audio.stopCallCount == 1)
        #expect(injector.commitCallCount == 1)
        #expect(injector.lastCommitted == "Hello from Oppi")
        #expect(finalTranscript == "Hello from Oppi")
        #expect(callbackBeforeCommit)
        #expect(commitBeforeRelease)
        #expect(injector.releaseCallCount == 1)
    }

    // MARK: - Audio Start Failure

    @Test func startAbortsWhenAudioCaptureFails() async {
        let (session, stt, audio, injector, events) = makeSession()
        audio.startShouldSucceed = false

        await session.start()

        // Session should have aborted
        #expect(!session.isActive)
        #expect(stt.endCallCount == 1) // stt session cleaned up
        #expect(injector.releaseCallCount == 1) // injector released
        #expect(events.presentations.isEmpty)
        #expect(events.events.contains(.finished))
    }

    @Test func sttErrorStopsSessionAndPreventsFurtherAudio() async {
        let (session, stt, audio, injector, events) = makeSession()

        await session.start()
        stt.simulateError("decoder crashed")
        await Task.yield()

        audio.simulateBuffer(Data([1, 2, 3, 4]))
        await Task.yield()

        #expect(!session.isActive)
        #expect(audio.stopCallCount == 1)
        #expect(stt.endCallCount == 1)
        #expect(injector.releaseCallCount == 1)
        #expect(stt.feedCallCount == 0)
        #expect(events.events.contains(.finished))
    }

    // MARK: - Full Session Lifecycle

    @Test func fullLifecycleWithLiveInjection() async {
        let (session, stt, audio, injector, events) = makeSession()
        injector.surfaceMode = .nativeField
        injector.targetPosition = NSPoint(x: 50, y: 50)

        // Start
        await session.start()
        #expect(session.isActive)
        #expect(injector.captureCallCount == 1)
        #expect(events.presentations.last?.bubbleStyle == .compact)

        // Stream audio
        audio.simulateBuffer(Data([1, 2, 3, 4]))
        #expect(stt.feedCallCount == 1)

        // Partials arrive — inject into target, keep compact bubble
        stt.simulatePartial("Hello")
        await Task.yield()
        #expect(injector.injectCallCount >= 1)
        #expect(injector.lastInjected == "Hello")
        #expect(events.presentations.filter { $0.bubbleStyle == .transcript }.isEmpty)

        // More partials
        stt.simulatePartial("Hello world")
        await Task.yield()
        #expect(injector.injectCallCount >= 2)
        #expect(injector.lastInjected == "Hello world")

        // Stop
        _ = await session.stop()
        #expect(!session.isActive)

        // Final arrives with batch-corrected text
        stt.simulateFinal("Hello, world.")
        await Task.yield()
        #expect(injector.commitCallCount == 1)
        #expect(injector.lastCommitted == "Hello, world.")
        #expect(injector.releaseCallCount == 1)
        #expect(events.events.contains(.finished))
    }

    @Test func fullLifecycleWithClipboardFallback() async {
        let (session, stt, audio, injector, events) = makeSession()
        injector.surfaceMode = .bubbleClipboard

        // Start
        await session.start()
        #expect(events.presentations.last?.bubbleStyle == .compact)

        // Stream audio
        audio.simulateBuffer(Data([1, 2, 3, 4]))

        // Partials — bubble becomes the live transcript surface, target stays untouched
        stt.simulatePartial("hello this is long enough to animate quickly")
        await waitForCondition {
            events.presentations.contains(where: { $0.bubbleStyle == .transcript })
        }
        #expect(events.presentations.contains(where: { $0.bubbleStyle == .transcript }))
        #expect(injector.injectCallCount == 0)

        // Stop + final
        _ = await session.stop()
        stt.simulateFinal("Hello")
        await Task.yield()
        #expect(injector.commitCallCount == 1)
        #expect(injector.lastCommitted == "Hello")
        #expect(events.events.contains(.finished))
    }

    @Test func multiplePartialsAllInjected() async {
        let (session, stt, _, injector, _) = makeSession()
        injector.surfaceMode = .terminal
        await session.start()

        stt.simulatePartial("H")
        await Task.yield()
        stt.simulatePartial("He")
        await Task.yield()
        stt.simulatePartial("Hel")
        await Task.yield()
        stt.simulatePartial("Hell")
        await Task.yield()
        stt.simulatePartial("Hello")
        await Task.yield()

        // Each partial should trigger an inject call
        #expect(injector.injectCallCount >= 5)
        #expect(injector.lastInjected == "Hello")
    }

    @Test func finalCommitOverridesPartials() async {
        let (session, stt, _, injector, _) = makeSession()
        await session.start()

        // Stream partials with typos
        stt.simulatePartial("Helo wrld")
        await Task.yield()

        _ = await session.stop()

        // Final has batch-corrected text
        stt.simulateFinal("Hello world")
        await Task.yield()

        // Commit should use the final text, not the last partial
        #expect(injector.lastCommitted == "Hello world")
    }

    @Test func onRequestStopCallbackWorks() async {
        let (session, _, _, _, _) = makeSession()
        var stopRequested = false
        session.onRequestStop = { stopRequested = true }

        await session.start()
        #expect(session.isActive)

        // Simulate the max duration firing
        session.onRequestStop?()
        #expect(stopRequested)
    }

    // MARK: - Repeated Sessions

    @Test func threeConsecutiveSessionsAllStart() async {
        let stt = MockSttSession()
        let audio = MockAudioCapture()
        let injector = MockTextInjector()

        for i in 1...3 {
            let session = DictationSession(
                sttSession: stt,
                textInjector: injector,
                audioCapture: audio
            )
            let events = EventCollector()
            session.onEvent = { events.handler($0) }

            await session.start()
            #expect(session.isActive, "Session \(i) should be active after start")
            #expect(audio.startCallCount == i, "Audio start should be called for session \(i)")

            // Simulate some audio + partial
            audio.simulateBuffer(Data([1, 2]))
            stt.simulatePartial("hello")
            await Task.yield()

            // Stop and finalize
            _ = await session.stop()
            stt.simulateFinal("hello")
            await Task.yield()

            #expect(!session.isActive, "Session \(i) should be inactive after final")
            #expect(events.events.contains(.finished), "Session \(i) should have finished")
        }
    }

    @Test func rapidStartStopStartDoesNotHang() async {
        let (session, stt, audio, _, events) = makeSession()

        // Start and immediately stop (0 audio, like key repeat scenario)
        await session.start()
        _ = await session.stop()
        stt.simulateFinal("")
        await Task.yield()
        #expect(events.events.contains(.finished))

        // Second session on same components should work
        let session2 = DictationSession(
            sttSession: stt,
            textInjector: MockTextInjector(),
            audioCapture: audio
        )
        let events2 = EventCollector()
        session2.onEvent = { events2.handler($0) }

        await session2.start()
        #expect(session2.isActive, "Second session should start after rapid stop")
        #expect(audio.startCallCount == 2)

        _ = await session2.stop()
        stt.simulateFinal("ok")
        await Task.yield()
        #expect(events2.events.contains(.finished))
    }

    // MARK: - Audio Forwarding

    @Test func audioBuffersForwardedToSttSession() async {
        let (session, stt, audio, _, _) = makeSession()
        await session.start()

        let pcm = Data([0, 1, 2, 3])
        audio.simulateBuffer(pcm)

        #expect(stt.feedCallCount == 1)
        #expect(stt.feedBytes == 4)
    }

    @Test func audioLevelForwardedAsEvent() async {
        let (session, _, audio, _, events) = makeSession()
        await session.start()

        audio.simulateAudioLevel(0.75)
        await Task.yield()

        #expect(events.events.contains(.audioLevel(0.75)))
    }

    // MARK: - Audio Warnings

    @Test func routeChangeRequestsStop() async {
        let (session, _, audio, _, _) = makeSession()
        var stopRequested = false
        session.onRequestStop = { stopRequested = true }
        await session.start()

        audio.onWarning?(.routeChanged)
        await Task.yield()

        #expect(stopRequested)
    }

    @Test func silentInputRequestsStop() async {
        let (session, _, audio, _, _) = makeSession()
        var stopRequested = false
        session.onRequestStop = { stopRequested = true }
        await session.start()

        audio.onWarning?(.silentInput(seconds: 2.0))
        await Task.yield()

        #expect(stopRequested)
    }

    @Test func captureLostWarningRequestsStop() async {
        let (session, _, audio, _, _) = makeSession()
        var stopRequested = false
        session.onRequestStop = { stopRequested = true }
        await session.start()

        audio.onWarning?(.captureLost("ring buffer overflow"))
        await Task.yield()

        #expect(stopRequested)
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

    @Test func engineStartedEmitsListeningPresentationBeforeStartReturns() async {
        let (session, _, audio, _, events) = makeSession()
        let startEntered = AsyncGate()
        let startRelease = AsyncGate()
        audio.notifyEngineStartedDuringStart = true
        audio.onStartSuspend = {
            startEntered.open()
            await startRelease.wait()
        }

        let startTask = Task { await session.start() }
        await startEntered.wait()

        // Presentation is emitted as soon as engine.start() succeeds, before first audio arrives.
        #expect(events.presentations.count == 1)
        #expect(events.presentations.last?.bubbleStyle == .compact)

        startRelease.open()
        await startTask.value

        // Returning from start() must not emit a duplicate listening presentation.
        #expect(events.presentations.count == 1)
    }

    @Test func stopDuringSuspendedStartStopsCaptureAndEndsStt() async {
        let (session, stt, audio, injector, events) = makeSession()
        let startEntered = AsyncGate()
        let startRelease = AsyncGate()
        audio.onStartSuspend = {
            startEntered.open()
            await startRelease.wait()
        }

        let startTask = Task { await session.start() }
        await startEntered.wait()

        let pcm = await session.stop()
        #expect(pcm == nil)
        #expect(!session.isActive)
        #expect(audio.stopCallCount == 1)
        #expect(audio.lastStopFlush == true)
        #expect(stt.endCallCount == 1)
        #expect(!events.events.contains(.finished))

        // Unblock start(); it must not re-activate or emit listening.
        startRelease.open()
        await startTask.value
        #expect(!session.isActive)
        #expect(events.presentations.isEmpty)

        // Final still commits cleanly.
        stt.simulateFinal("after stop")
        await Task.yield()
        #expect(injector.lastCommitted == "after stop")
        #expect(events.events.contains(.finished))
    }

    @Test func cancelDuringSuspendedStartDiscardsWithoutCommit() async {
        let (session, stt, audio, injector, events) = makeSession()
        let startEntered = AsyncGate()
        let startRelease = AsyncGate()
        audio.onStartSuspend = {
            startEntered.open()
            await startRelease.wait()
        }

        let startTask = Task { await session.start() }
        await startEntered.wait()

        await session.cancel()

        #expect(!session.isActive)
        #expect(audio.stopCallCount == 1)
        #expect(audio.lastStopFlush == false)
        #expect(stt.discardCallCount == 1)
        #expect(stt.endCallCount == 0)
        #expect(injector.discardCallCount == 1)
        #expect(injector.commitCallCount == 0)
        #expect(events.events == [.finished])

        // Resuming start() after cancel must be a complete no-op.
        startRelease.open()
        await startTask.value
        #expect(events.events == [.finished])
        #expect(events.presentations.isEmpty)
    }

    @Test func sttUpdatesDuringSuspendedStopDoNotFinalizeOrReshowPanel() async {
        let (session, stt, audio, injector, events) = makeSession()
        let stopEntered = AsyncGate()
        let stopRelease = AsyncGate()
        audio.stopReturnData = Data([1, 2, 3, 4])
        audio.onStopSuspend = {
            stopEntered.open()
            await stopRelease.wait()
        }

        await session.start()
        stt.simulatePartial("hello")
        await Task.yield()
        let presentationsBeforeStop = events.presentations.count
        let injectsBeforeStop = injector.injectCallCount

        let stopTask = Task { await session.stop() }
        await stopEntered.wait()

        // While audioCapture.stop() is suspended, STT callbacks remain attached (never mutated
        // after start) and DictationSession's phase gate ignores all updates and errors.
        #expect(stt.onUpdate != nil)
        #expect(stt.onError != nil)
        #expect(stt.onUpdateWriteCount == 1)
        #expect(stt.onErrorWriteCount == 1)
        stt.simulatePartial("late partial")
        stt.simulateSegmentCommit("late segment")
        stt.simulateFinal("early final")
        stt.simulateError("mid-stop error")
        await Task.yield()
        await Task.yield()

        #expect(events.presentations.count == presentationsBeforeStop)
        #expect(injector.injectCallCount == injectsBeforeStop)
        #expect(injector.commitCallCount == 0)
        #expect(!events.events.contains(.finished))
        #expect(stt.endCallCount == 0)

        // Once audioCapture.stop() resumes, stop() calls stt.end() and enters .waitingFinal:
        // partials and segment commits are still ignored, while the real .final commits.
        stopRelease.open()
        let pcm = await stopTask.value
        #expect(pcm == Data([1, 2, 3, 4]))
        #expect(stt.endCallCount == 1)
        #expect(!events.events.contains(.finished))
        #expect(stt.onUpdateWriteCount == 1)
        #expect(stt.onErrorWriteCount == 1)

        stt.simulatePartial("waiting-final partial")
        stt.simulateSegmentCommit("waiting-final segment")
        await Task.yield()
        #expect(events.presentations.count == presentationsBeforeStop)
        #expect(injector.injectCallCount == injectsBeforeStop)
        #expect(injector.commitCallCount == 0)

        stt.simulateFinal("Hello, world.")
        await Task.yield()
        #expect(injector.commitCallCount == 1)
        #expect(injector.lastCommitted == "Hello, world.")
        #expect(events.events.filter { $0 == .finished }.count == 1)
        #expect(stt.onUpdateWriteCount == 1)
        #expect(stt.onErrorWriteCount == 1)

        // Late updates after finalization are also dropped without mutating callbacks.
        stt.simulatePartial("post-final partial")
        stt.simulateFinal("post-final duplicate")
        stt.simulateError("post-final error")
        await Task.yield()
        #expect(injector.commitCallCount == 1)
        #expect(injector.injectCallCount == injectsBeforeStop)
        #expect(events.events.filter { $0 == .finished }.count == 1)
        #expect(stt.onUpdateWriteCount == 1)
        #expect(stt.onErrorWriteCount == 1)
    }

    @Test func sttCallbacksAreNeverMutatedAfterStartAcrossCancelAndTimeout() async {
        let (cancelled, cancelStt, _, _, _) = makeSession()
        await cancelled.start()
        #expect(cancelStt.onUpdateWriteCount == 1)
        #expect(cancelStt.onErrorWriteCount == 1)
        await cancelled.cancel()
        #expect(cancelStt.onUpdateWriteCount == 1)
        #expect(cancelStt.onErrorWriteCount == 1)

        let (timedOut, timeoutStt, _, _, _) = makeSession()
        await timedOut.start()
        _ = await timedOut.stop()
        timedOut.finalResultTimedOut()
        #expect(timeoutStt.onUpdateWriteCount == 1)
        #expect(timeoutStt.onErrorWriteCount == 1)

        let (failed, failStt, _, _, failEvents) = makeSession()
        await failed.start()
        failStt.simulateError("boom")
        await waitForCondition { failEvents.events.contains(.finished) }
        #expect(failStt.onUpdateWriteCount == 1)
        #expect(failStt.onErrorWriteCount == 1)
    }

    @Test func sttUpdatesDuringSuspendedCancelDoNotCommitOrReshowPanel() async {
        let (session, stt, audio, injector, events) = makeSession()
        let stopEntered = AsyncGate()
        let stopRelease = AsyncGate()
        var finalTranscripts: [String] = []
        session.onFinalTranscript = { finalTranscripts.append($0) }
        audio.onStopSuspend = {
            stopEntered.open()
            await stopRelease.wait()
        }

        await session.start()
        stt.simulatePartial("draft text")
        await Task.yield()
        let presentationsBeforeCancel = events.presentations.count
        let injectsBeforeCancel = injector.injectCallCount

        let cancelTask = Task { await session.cancel() }
        await stopEntered.wait()

        // STT updates arriving while cancel() awaits audioCapture.stop(flush: false) must be dropped.
        stt.simulatePartial("should not inject")
        stt.simulateFinal("should not commit")
        stt.simulateError("should not commit on error")
        await Task.yield()
        await Task.yield()

        #expect(events.presentations.count == presentationsBeforeCancel)
        #expect(injector.injectCallCount == injectsBeforeCancel)
        #expect(injector.commitCallCount == 0)
        #expect(finalTranscripts.isEmpty)
        #expect(!events.events.contains(.finished))

        stopRelease.open()
        await cancelTask.value

        #expect(audio.lastStopFlush == false)
        #expect(stt.discardCallCount == 1)
        #expect(stt.endCallCount == 0)
        #expect(injector.discardCallCount == 1)
        #expect(injector.commitCallCount == 0)
        #expect(finalTranscripts.isEmpty)
        #expect(events.events.filter { $0 == .finished }.count == 1)
    }

    @Test func cancelDuringSuspendedStopPreventsEndAndDiscards() async {
        let (session, stt, audio, injector, events) = makeSession()
        let stopEntered = AsyncGate()
        let stopRelease = AsyncGate()
        audio.stopReturnData = Data([9, 8, 7, 6])
        audio.onStopSuspend = {
            stopEntered.open()
            await stopRelease.wait()
        }

        await session.start()
        stt.simulatePartial("hello")
        await Task.yield()

        let stopTask = Task { await session.stop() }
        await stopEntered.wait()

        let cancelTask = Task { await session.cancel() }
        await Task.yield()

        stopRelease.open()
        let pcm = await stopTask.value
        await cancelTask.value

        #expect(pcm == nil)
        #expect(stt.endCallCount == 0)
        #expect(stt.discardCallCount == 1)
        #expect(injector.discardCallCount == 1)
        #expect(injector.commitCallCount == 0)
        #expect(events.events.filter { $0 == .finished }.count == 1)
    }

    @Test func cancelDuringSuspendedFailureDiscardsWithoutCommitting() async {
        let (session, stt, audio, injector, events) = makeSession()
        let stopEntered = AsyncGate()
        let stopRelease = AsyncGate()
        var finalTranscripts: [String] = []
        session.onFinalTranscript = { finalTranscripts.append($0) }
        audio.onStopSuspend = {
            stopEntered.open()
            await stopRelease.wait()
        }

        await session.start()
        stt.simulatePartial("live preview")
        await Task.yield()

        stt.simulateError("decoder crashed")
        await stopEntered.wait()

        let cancelTask = Task { await session.cancel() }
        await Task.yield()

        stopRelease.open()
        await cancelTask.value
        await Task.yield()

        #expect(stt.endCallCount == 0)
        #expect(stt.discardCallCount == 1)
        #expect(injector.discardCallCount == 1)
        #expect(injector.commitCallCount == 0)
        #expect(finalTranscripts.isEmpty)
        #expect(events.events.filter { $0 == .finished }.count == 1)
    }

    @Test func beginStopBlocksQueuedPartialInjectionAndTypewriterBeforeTeardownRuns() async throws {
        // 1. Live injection: a partial already queued on MainActor ahead of stop teardown must not inject.
        let (liveSession, liveStt, liveAudio, liveInjector, liveEvents) = makeSession()
        liveInjector.surfaceMode = .nativeField
        liveAudio.stopReturnData = Data([5, 6, 7, 8])
        await liveSession.start()
        liveStt.simulatePartial("before stop")
        await Task.yield()
        let injectsBeforeStop = liveInjector.injectCallCount
        let presentationsBeforeStop = liveEvents.presentations.count

        // Queue a partial without yielding, then call beginStop() synchronously.
        liveStt.simulatePartial("queued late partial")
        let liveStopTask = try #require(liveSession.beginStop())
        #expect(!liveSession.isActive)

        let pcm = await liveStopTask.value
        await Task.yield()
        #expect(pcm == Data([5, 6, 7, 8]))
        #expect(liveInjector.injectCallCount == injectsBeforeStop)
        #expect(liveInjector.lastInjected == "before stop")
        #expect(liveEvents.presentations.count == presentationsBeforeStop)
        #expect(liveStt.endCallCount == 1)

        liveStt.simulateFinal("Final text.")
        await Task.yield()
        #expect(liveInjector.lastCommitted == "Final text.")
        #expect(liveEvents.events.filter { $0 == .finished }.count == 1)

        // 2. Bubble clipboard: typewriter timer and queued partial must not emit presentation after beginStop().
        let (bubbleSession, bubbleStt, bubbleAudio, bubbleInjector, bubbleEvents) = makeSession()
        bubbleInjector.surfaceMode = .bubbleClipboard
        let stopRelease = AsyncGate()
        bubbleAudio.onStopSuspend = {
            await stopRelease.wait()
        }
        await bubbleSession.start()
        bubbleStt.simulatePartial("A long transcript that keeps the typewriter timer running across ticks")
        await waitForCondition {
            bubbleEvents.presentations.contains(where: { $0.bubbleStyle == .transcript })
        }
        let bubblePresentationsBeforeStop = bubbleEvents.presentations.count

        bubbleStt.simulatePartial("queued partial right before stop")
        let bubbleStopTask = try #require(bubbleSession.beginStop())
        #expect(!bubbleSession.isActive)

        // Wait past multiple 16ms typewriter ticks while capture stop is still pending.
        try? await Task.sleep(nanoseconds: 50_000_000)
        #expect(bubbleEvents.presentations.count == bubblePresentationsBeforeStop)

        stopRelease.open()
        _ = await bubbleStopTask.value
        #expect(bubbleEvents.presentations.count == bubblePresentationsBeforeStop)
    }

    @Test func beginCancelBlocksQueuedFailureFromCommittingCancelledText() async throws {
        let (session, stt, _, injector, events) = makeSession()
        var finalTranscripts: [String] = []
        session.onFinalTranscript = { finalTranscripts.append($0) }

        await session.start()
        stt.simulatePartial("draft that must be cancelled")
        await Task.yield()

        // Enqueue an STT failure on MainActor without yielding, then synchronously call beginCancel().
        // Without a synchronous phase transition, the queued failure could run before cancel() enters,
        // enter .failing, and commit the cancelled draft text.
        stt.simulateError("queued failure before cancel")
        let cancelTask = try #require(session.beginCancel())
        #expect(!session.isActive)

        await cancelTask.value
        await Task.yield()

        #expect(stt.endCallCount == 0)
        #expect(stt.discardCallCount == 1)
        #expect(injector.discardCallCount == 1)
        #expect(injector.commitCallCount == 0)
        #expect(finalTranscripts.isEmpty)
        #expect(events.events.filter { $0 == .finished }.count == 1)
    }
}
