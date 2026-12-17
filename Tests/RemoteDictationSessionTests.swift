import DictationCore
import Foundation
import Testing
@testable import Yuwp

/// A take on the app's real engine (`RemoteDictationEngine`) over a fake transport and microphone.
@Suite("DictationSession on RemoteDictationEngine")
@MainActor
struct RemoteDictationSessionTests {
    private func finished(_ events: EventCollector) -> Bool {
        events.events.contains(.finished)
    }

    @Test(arguments: [true, false])
    func saveRecordingsKeepsTheTakesAudio(keepAudio: Bool) async {
        let injector = MockTextInjector()
        let chunk = FakeAudioSource.speechBuffer(frames: 1_600, amplitude: 0.25)
        let take = RemoteTake(textInjector: injector, keepAudio: keepAudio, buffers: [chunk, chunk, chunk])
        let events = EventCollector()
        take.session.onEvent = { events.handler($0) }
        take.transport.final = DictationTransportFinal(text: "Hello.")

        await take.session.start()
        let kept = await take.session.stop()
        await waitForCondition { finished(events) }

        #expect(injector.lastCommitted == "Hello.")
        #expect(take.transport.sentBytes == 9_600)
        #expect(take.transport.languages == ["Chinese"])
        if keepAudio {
            #expect(kept?.sampleRate == 16_000)
            #expect(kept?.pcm16.count == 9_600)
            let samples = kept.map { Array($0.pcm16.withUnsafeBytes { $0.bindMemory(to: Int16.self) }) } ?? []
            #expect(abs(Int(samples[800]) - Int(0.25 * Float(Int16.max))) <= 1)
        } else {
            #expect(kept == nil)
        }
    }

    @Test func emptyServerFinalKeepsTheLastLiveText() async {
        let injector = MockTextInjector()
        let take = RemoteTake(textInjector: injector)
        let events = EventCollector()
        take.session.onEvent = { events.handler($0) }

        await take.session.start()
        take.transport.yield(.replaceFinalTranscript("hello world", snap: false))
        await waitForCondition { injector.lastInjected == "hello world" }
        take.transport.final = DictationTransportFinal(text: "  ")
        _ = await take.session.stop()
        await waitForCondition { finished(events) }

        #expect(injector.commitCallCount == 1)
        #expect(injector.lastCommitted == "hello world")
    }

    @Test func lostServerStopsTheTakeAndCommitsTheLiveText() async {
        let injector = MockTextInjector()
        let take = RemoteTake(textInjector: injector)
        let events = EventCollector()
        take.session.onEvent = { events.handler($0) }
        var stopRequested = false
        take.session.onRequestStop = { stopRequested = true }

        await take.session.start()
        take.transport.yield(.replaceFinalTranscript("hello there", snap: false))
        await waitForCondition { injector.lastInjected == "hello there" }
        take.transport.yield(.engineLost(RemoteFakeError.lost))
        await waitForCondition { stopRequested }
        #expect(stopRequested)

        _ = await take.session.stop()
        await waitForCondition { finished(events) }

        #expect(take.transport.stopCount == 0)
        #expect(injector.lastCommitted == "hello there")
    }

    @Test func cancelDiscardsTheServerSession() async {
        let injector = MockTextInjector()
        let take = RemoteTake(textInjector: injector, keepAudio: true)
        let events = EventCollector()
        take.session.onEvent = { events.handler($0) }

        await take.session.start()
        take.transport.yield(.replaceFinalTranscript("draft", snap: false))
        await waitForCondition { injector.lastInjected == "draft" }
        await take.session.cancel()

        #expect(take.transport.cancelCount == 1)
        #expect(take.transport.stopCount == 0)
        #expect(take.source.stopFlushes == [false])
        #expect(injector.discardCallCount == 1)
        #expect(injector.commitCallCount == 0)
        #expect(finished(events))
    }
}
