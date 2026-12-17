import DictationCore
import DictationTesting
import Foundation
import Testing
@testable import Yuwp

@Suite("Terminal injection regressions")
struct TerminalInjectionRegressionTests {
    @Test @MainActor func mixedLanguageTraceCommitsExpectedFinalText() async throws {
        let trace = try loadTraceFixture("terminal-trace-mixed-language.json")
        let terminal = ImmediateTerminalBuffer()
        let harness = makeHarness(
            transport: terminal.transport,
            bulkInserter: BulkInsertProxy { terminal.paste($0) },
            terminalText: { terminal.snapshot() }
        )

        try await replay(trace: trace, into: harness)
        harness.drainInjector()

        #expect(harness.terminalText() == trace.finalText)
        #expect(harness.finishCount == 1)
    }

    @Test @MainActor func longTailCorrectionTraceCommitsExpectedFinalText() async throws {
        let trace = try loadTraceFixture("terminal-trace-long-tail-correction.json")
        let terminal = ImmediateTerminalBuffer()
        let harness = makeHarness(
            transport: terminal.transport,
            bulkInserter: BulkInsertProxy { terminal.paste($0) },
            terminalText: { terminal.snapshot() }
        )

        try await replay(trace: trace, into: harness)
        harness.drainInjector()

        #expect(harness.terminalText() == trace.finalText)
        #expect(harness.finishCount == 1)
    }

    /// Replays each terminal trace through `DictationTraceRow` and the app's
    /// snapshot adapter at every step. The expected committed/active/text triples
    /// were recorded from master's `TranscriptState` before the take adoption.
    @Test func terminalTracesMatchRecordedMasterSteps() throws {
        for fixture in Self.recordedTraces {
            let trace = try loadTraceFixture(fixture.name)
            let rows = trace.updates.enumerated().map { index, update in
                DictationTraceRow(
                    offsetMs: Double(index) * 100,
                    event: .replaceFinalTranscript(
                        text: update.text,
                        snap: update.kind != .partial,
                        committed: update.committedText,
                        active: update.activeText,
                        words: nil
                    )
                )
            }
            #expect(rows.count == fixture.steps.count, "\(fixture.name): step count")

            var take = DictationTake()
            for (index, row) in rows.enumerated() {
                guard case .replaceFinalTranscript(let text, let snap, let committed, let active, _) = row.event else {
                    Issue.record("\(fixture.name) step \(index): expected a replaceFinalTranscript row")
                    continue
                }
                let update = trace.updates[index]
                #expect(snap == (update.kind != .partial), "\(fixture.name) step \(index): snap")
                take.applySnapshot(text, snap: snap, committedText: committed, activeText: active)
                let expected = fixture.steps[index]
                #expect(take.committed == expected.committed, "\(fixture.name) step \(index): committed")
                #expect(take.active == expected.active, "\(fixture.name) step \(index): active")
                #expect(take.text == expected.text, "\(fixture.name) step \(index): text")
            }
        }
    }

    private static let recordedTraces: [(name: String, steps: [RecordedStep])] = [
        (
            name: "terminal-trace-mixed-language.json",
            steps: [
                RecordedStep(
                    committed: "",
                    active: "Hello.",
                    text: "Hello."
                ),
                RecordedStep(
                    committed: "Hello.",
                    active: "",
                    text: "Hello."
                ),
                RecordedStep(
                    committed: "Hello.",
                    active: "We're testing live dictation in the terminal. It works so far. It works with mixed languages. 现在我说中文。",
                    text: "Hello. We're testing live dictation in the terminal. It works so far. It works with mixed languages. 现在我说中文。"
                ),
                RecordedStep(
                    committed: "Hello.",
                    active: "We're testing live dictation in the terminal. It works so far. It works with mixed languages. 现在我说中文，现在应该都是可以先打。然后，如果有错误，会删除之前的，然后打后面的。",
                    text: "Hello. We're testing live dictation in the terminal. It works so far. It works with mixed languages. 现在我说中文，现在应该都是可以先打。然后，如果有错误，会删除之前的，然后打后面的。"
                ),
                RecordedStep(
                    committed: "Hello.",
                    active: "We're testing live dictation in the terminal. It works so far. It works with mixed languages. 现在我说中文，现在应该都是可以先打。然后，如果有错误，会删除之前的，然后打后面的。Okay, now I'm switching back to English again. So far, it works great. Already, time to stop",
                    text: "Hello. We're testing live dictation in the terminal. It works so far. It works with mixed languages. 现在我说中文，现在应该都是可以先打。然后，如果有错误，会删除之前的，然后打后面的。Okay, now I'm switching back to English again. So far, it works great. Already, time to stop"
                ),
                RecordedStep(
                    committed: "Hello. We're testing live dictation in the terminal. It works so far. It works with mixed languages. Now I'll say Chinese. Now, should be able to type. Then, if there's any mistakes, it will delete the previous one and type the new one. Okay, now I'm switching back to English again. So far, it works great. Alrighty, time to stop.",
                    active: "",
                    text: "Hello. We're testing live dictation in the terminal. It works so far. It works with mixed languages. Now I'll say Chinese. Now, should be able to type. Then, if there's any mistakes, it will delete the previous one and type the new one. Okay, now I'm switching back to English again. So far, it works great. Alrighty, time to stop."
                ),
            ]
        ),
        (
            name: "terminal-trace-long-tail-correction.json",
            steps: [
                RecordedStep(
                    committed: "",
                    active: "Okay.",
                    text: "Okay."
                ),
                RecordedStep(
                    committed: "",
                    active: "Okay, now look at this messages we just did dictation in, and you can see the final transcribe created a duplication. Can you check the log and see where this happens? This is in the terminal.",
                    text: "Okay, now look at this messages we just did dictation in, and you can see the final transcribe created a duplication. Can you check the log and see where this happens? This is in the terminal."
                ),
                RecordedStep(
                    committed: "",
                    active: "Okay, now look at this messages we just did dictation in, and you can see the final transcribe created a duplication. Can you check the log and see where this happens? This is in the terminal keyboard input",
                    text: "Okay, now look at this messages we just did dictation in, and you can see the final transcribe created a duplication. Can you check the log and see where this happens? This is in the terminal keyboard input"
                ),
                RecordedStep(
                    committed: "",
                    active: "Okay, now look at this messages we just did dictation in, and you can see the final transcribe created a duplication. Can you check the log and see where this happens? This is in the terminal keyboard embed injection. Let's see why this happens",
                    text: "Okay, now look at this messages we just did dictation in, and you can see the final transcribe created a duplication. Can you check the log and see where this happens? This is in the terminal keyboard embed injection. Let's see why this happens"
                ),
                RecordedStep(
                    committed: "Okay, now look at this messages we just did dictation in, and you can see the final transcribe created a duplication. Can you check the log and see where this happens? This is in the terminal keyboard event injection. Let's see why this happens.",
                    active: "",
                    text: "Okay, now look at this messages we just did dictation in, and you can see the final transcribe created a duplication. Can you check the log and see where this happens? This is in the terminal keyboard event injection. Let's see why this happens."
                ),
            ]
        ),
    ]

    @Test func longTailCorrectionRequiresLargeRewriteAtCommit() throws {
        let trace = try loadTraceFixture("terminal-trace-long-tail-correction.json")
        let previous = try #require(trace.updates.dropLast().last?.text)
        let finalText = try #require(trace.updates.last?.text)

        let (backspaces, suffix) = CGEventInjector.diff(old: previous, new: finalText)

        #expect(backspaces == 42)
        #expect(suffix == "vent injection. Let's see why this happens.")
    }

    @Test func mixedLanguageTraceRequiresLargeRewriteAtCommit() throws {
        let trace = try loadTraceFixture("terminal-trace-mixed-language.json")
        let previous = try #require(trace.updates.dropLast().last?.text)
        let finalText = try #require(trace.updates.last?.text)

        let (backspaces, suffix) = CGEventInjector.diff(old: previous, new: finalText)

        #expect(backspaces == 133)
        #expect(suffix.count == 230)
        #expect(suffix.hasPrefix("Now I'll say Chinese."))
    }

    @Test @MainActor func finishedCanArriveBeforeBufferedTerminalAppliesQueuedEvents() async throws {
        let trace = try loadTraceFixture("terminal-trace-long-tail-correction.json")
        let terminal = BufferedTerminalBuffer()
        let harness = makeHarness(
            transport: terminal.transport,
            bulkInserter: BulkInsertProxy { terminal.paste($0) },
            terminalText: { terminal.snapshot() }
        )
        var submittedAtFinish: String?
        harness.session.onEvent = { event in
            if case .finished = event {
                harness.finishCount += 1
                submittedAtFinish = terminal.snapshot()
            }
        }

        try await replay(trace: trace, into: harness)

        let snapshot = try #require(submittedAtFinish)
        #expect(snapshot != trace.finalText)

        terminal.flushAll()
        #expect(terminal.snapshot() == trace.finalText)
        #expect(harness.finishCount == 1)
    }

    // MARK: - Helpers

    @MainActor
    private func makeHarness(
        transport: CGEventTransport,
        bulkInserter: (any ClipboardPasting)?,
        terminalText: @escaping @MainActor () -> String
    ) -> SessionHarness {
        let queue = DispatchQueue(label: "test.cg.inject.regression")
        let injector = CGEventInjector(
            eventQueue: queue,
            transport: transport,
            bulkInserter: bulkInserter
        )
        let take = RemoteTake(textInjector: injector)
        let box = FinishCounterBox()
        take.session.onEvent = { event in
            if case .finished = event {
                box.count += 1
            }
        }
        return SessionHarness(
            take: take,
            eventQueue: queue,
            finishCounter: box,
            terminalText: terminalText
        )
    }

    /// Plays the trace's live updates through the transport of a take on `RemoteDictationEngine`,
    /// then stops: the trace's last update is what the server's stop returns.
    @MainActor
    private func replay(trace: TranscriptTraceFixture, into harness: SessionHarness) async throws {
        let updates = trace.updates
        let final = try #require(updates.last)
        let transport = harness.take.transport

        await harness.session.start()
        for update in updates.dropLast() {
            transport.yield(.replaceFinalTranscript(
                update.text,
                snap: update.kind != .partial,
                committedText: update.committedText,
                activeText: update.activeText
            ))
            await Task.yield()
        }

        transport.final = DictationTransportFinal(
            text: final.text,
            committedText: final.committedText,
            activeText: final.activeText
        )
        _ = await harness.session.stop()
        await waitForCondition { harness.finishCount == 1 }
    }

    private func loadTraceFixture(_ name: String) throws -> TranscriptTraceFixture {
        let url = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("fixtures")
            .appendingPathComponent(name)
        let data = try Data(contentsOf: url)
        return try JSONDecoder().decode(TranscriptTraceFixture.self, from: data)
    }
}

// MARK: - Fixture model

private struct RecordedStep {
    let committed: String
    let active: String
    let text: String
}

private struct TranscriptTraceFixture: Decodable {
    let finalText: String
    let updates: [TraceUpdate]
}

private struct TraceUpdate: Decodable {
    enum Kind: String, Decodable {
        case partial
        case segmentCommit = "segment_commit"
        case final
    }

    let kind: Kind
    let text: String
    let committedText: String?
    let activeText: String?
}

// MARK: - Harness

@MainActor
private struct SessionHarness {
    let take: RemoteTake
    let eventQueue: DispatchQueue
    let finishCounter: FinishCounterBox
    let terminalText: @MainActor () -> String

    var session: DictationSession { take.session }

    var finishCount: Int {
        get { finishCounter.count }
        nonmutating set { finishCounter.count = newValue }
    }

    func drainInjector() {
        eventQueue.sync {}
    }
}

@MainActor
private final class FinishCounterBox {
    var count = 0
}

// MARK: - Terminal models

@MainActor
private final class BulkInsertProxy: ClipboardPasting {
    private let handler: @Sendable (String) -> Void

    init(handler: @escaping @Sendable (String) -> Void) {
        self.handler = handler
    }

    func pasteViaClipboard(_ text: String) {
        handler(text)
    }
}

private final class ImmediateTerminalBuffer: @unchecked Sendable {
    private let lock = NSLock()
    private var buffer = ""

    lazy var transport: CGEventTransport = CGEventTransport(
        postText: { [weak self] text, shouldContinue in
            guard let self, shouldContinue() else { return }
            self.type(text)
        },
        postBackspaces: { [weak self] count, shouldContinue in
            guard let self, shouldContinue() else { return }
            self.backspace(count)
        }
    )

    func snapshot() -> String {
        lock.lock()
        defer { lock.unlock() }
        return buffer
    }

    func paste(_ text: String) {
        type(text)
    }

    private func type(_ text: String) {
        lock.lock()
        buffer += text
        lock.unlock()
    }

    private func backspace(_ count: Int) {
        lock.lock()
        defer { lock.unlock() }
        for _ in 0..<count where !buffer.isEmpty {
            buffer.removeLast()
        }
    }
}

private final class BufferedTerminalBuffer: @unchecked Sendable {
    private let lock = NSLock()
    private var buffer = ""
    private var pending: [() -> Void] = []

    lazy var transport: CGEventTransport = CGEventTransport(
        postText: { [weak self] text, shouldContinue in
            guard let self, shouldContinue() else { return }
            self.enqueue { self.type(text) }
        },
        postBackspaces: { [weak self] count, shouldContinue in
            guard let self, shouldContinue() else { return }
            self.enqueue { self.backspace(count) }
        }
    )

    func snapshot() -> String {
        lock.lock()
        defer { lock.unlock() }
        return buffer
    }

    func flushAll() {
        while true {
            let op: (() -> Void)? = {
                lock.lock()
                defer { lock.unlock() }
                guard !pending.isEmpty else { return nil }
                return pending.removeFirst()
            }()
            guard let op else { return }
            op()
        }
    }

    func paste(_ text: String) {
        enqueue { self.type(text) }
    }

    private func enqueue(_ operation: @escaping () -> Void) {
        lock.lock()
        pending.append(operation)
        lock.unlock()
    }

    private func type(_ text: String) {
        lock.lock()
        buffer += text
        lock.unlock()
    }

    private func backspace(_ count: Int) {
        lock.lock()
        defer { lock.unlock() }
        for _ in 0..<count where !buffer.isEmpty {
            buffer.removeLast()
        }
    }
}
