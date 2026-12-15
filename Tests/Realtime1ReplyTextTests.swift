import FishRealtime
import Testing

@Suite("Realtime1 reply splitting")
struct Realtime1ReplyTextTests {
    @Test func speaksOnlyAfterThinkingAndAtCompleteSentences() {
        var reply = Realtime1ReplyText()
        #expect(reply.update("The user asks. Paris.").isEmpty)
        #expect(reply.update("The user asks. Paris.\n</think>\n\nIt's Paris.").isEmpty)
        #expect(reply.update("The user asks. Paris.\n</think>\n\nIt's Paris. It is about 3.") == ["It's Paris."])
        #expect(reply.update("The user asks. Paris.\n</think>\n\nIt's Paris. It is about 3.5 hours away").isEmpty)
        #expect(reply.thinking == "The user asks. Paris.")
        #expect(reply.finish() == ["It is about 3.5 hours away"])
    }

    @Test func speaksTheTextBeforeAToolCallAndNeverTheCall() {
        var reply = Realtime1ReplyText()
        #expect(reply.update("x</think>\n\nLet me check. ").isEmpty)
        // The call starting ends the spoken part: it goes out at once, not at the end of the reply.
        #expect(reply.update("x</think>\n\nLet me check. <tool_call>") == ["Let me check."])
        #expect(reply.update("x</think>\n\nLet me check. <tool_call>\n<function=lookup>\nDone. Ok.").isEmpty)
        #expect(reply.finish().isEmpty)
    }

    @Test func earlierSentencesAreNotRepeatedWhenACallFollows() {
        var reply = Realtime1ReplyText()
        #expect(reply.update("x</think>\n\nSure thing. One sec") == ["Sure thing."])
        #expect(reply.update("x</think>\n\nSure thing. One sec\n<TOOL_CALL>") == ["One sec"])
        #expect(reply.finish().isEmpty)
    }

    /// A reply cut off from its `<tool_call>` on still hands off: it decodes until every call it
    /// began is complete.
    @Test func tracksWhetherAToolCallBeganAndIsComplete() {
        var reply = Realtime1ReplyText()
        _ = reply.update("Let me <tool_call> it.\n</think>\n\nLet me check.")
        #expect(!reply.reachedToolCall)
        #expect(reply.toolCallsClosed)
        _ = reply.update("x</think>\n\nLet me check.\n<tool_call>\n<function=delegate_to_pi>\n<parameter=request>\nCheck")
        #expect(reply.reachedToolCall)
        #expect(!reply.toolCallsClosed)
        _ = reply.update("x</think>\n\nLet me check.\n<tool_call>\n<function=delegate_to_pi>\n</function>\n</tool_call>")
        #expect(reply.toolCallsClosed)
        _ = reply.update("x</think>\n\nLet me check.\n<tool_call>\n</tool_call>\n<tool_call>\n<function=a>")
        #expect(!reply.toolCallsClosed)
    }

    @Test func aBareToolCallSaysNothing() {
        var reply = Realtime1ReplyText()
        #expect(reply.update("x</think>\n\n<tool_call>\n<function=lookup>").isEmpty)
        #expect(reply.finish().isEmpty)
    }
}
