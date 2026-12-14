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

    @Test func toolCallIsNeverSpoken() {
        var reply = Realtime1ReplyText()
        #expect(reply.update("x</think>\n\nLet me check. ").isEmpty)
        #expect(reply.update("x</think>\n\nLet me check. <tool_call>\n<function=lookup>").isEmpty)
        #expect(reply.finish().isEmpty)
    }
}
