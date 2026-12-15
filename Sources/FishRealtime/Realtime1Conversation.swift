import Foundation

/// One `<tool_call>` of a Thinker reply: the function and its parameters as written, in order.
public struct Realtime1ToolCall: Sendable, Equatable {
    public var name: String
    public var parameters: [Parameter]

    public struct Parameter: Sendable, Equatable {
        public var name: String
        public var value: String

        public init(name: String, value: String) {
            self.name = name
            self.value = value
        }
    }

    public init(name: String, parameters: [Parameter]) {
        self.name = name
        self.parameters = parameters
    }
}

/// An assistant turn as the conversation keeps it.
public struct Realtime1AssistantTurn: Sendable, Equatable {
    /// The `<think>` text; the prompt keeps it only until the next user query.
    public var reasoning: String
    /// What the assistant said, without markup.
    public var content: String
    public var toolCalls: [Realtime1ToolCall]

    public init(reasoning: String = "", content: String, toolCalls: [Realtime1ToolCall] = []) {
        self.reasoning = reasoning
        self.content = content
        self.toolCalls = toolCalls
    }

    /// Splits a decoded reply (the prompt opened `<think>`): reasoning, the text before any tool
    /// call, and every complete `<tool_call>`. A call cut off by the token limit is dropped.
    public init(decoded text: String) {
        let body: Substring
        if let close = text.range(of: "</think>") {
            reasoning = text[..<close.lowerBound].trimmingCharacters(in: .whitespacesAndNewlines)
            body = text[close.upperBound...]
        } else {
            // Still reasoning when the reply ended: nothing was said.
            reasoning = text.trimmingCharacters(in: .whitespacesAndNewlines)
            body = ""
        }
        let firstCall = body.range(of: "<tool_call>")
        content = body[..<(firstCall?.lowerBound ?? body.endIndex)].trimmingCharacters(in: .whitespacesAndNewlines)
        toolCalls = []
        var rest = body[(firstCall?.lowerBound ?? body.endIndex)...]
        while let open = rest.range(of: "<tool_call>"), let close = rest.range(of: "</tool_call>", range: open.upperBound ..< rest.endIndex) {
            if let call = Self.parseCall(rest[open.upperBound ..< close.lowerBound]) { toolCalls.append(call) }
            rest = rest[close.upperBound...]
        }
    }

    /// `<function=NAME>` then `<parameter=KEY>\nVALUE\n</parameter>` blocks, then `</function>`.
    private static func parseCall(_ text: Substring) -> Realtime1ToolCall? {
        guard let open = text.range(of: "<function="),
              let nameEnd = text.range(of: ">", range: open.upperBound ..< text.endIndex),
              let end = text.range(of: "</function>", range: nameEnd.upperBound ..< text.endIndex)
        else { return nil }
        let name = text[open.upperBound ..< nameEnd.lowerBound].trimmingCharacters(in: .whitespaces)
        guard !name.isEmpty else { return nil }
        var parameters: [Realtime1ToolCall.Parameter] = []
        var rest = text[nameEnd.upperBound ..< end.lowerBound]
        while let start = rest.range(of: "<parameter="),
              let keyEnd = rest.range(of: ">", range: start.upperBound ..< rest.endIndex),
              let close = rest.range(of: "</parameter>", range: keyEnd.upperBound ..< rest.endIndex) {
            var value = rest[keyEnd.upperBound ..< close.lowerBound]
            // The format puts the value on its own lines.
            if value.hasPrefix("\n") { value = value.dropFirst() }
            if value.hasSuffix("\n") { value = value.dropLast() }
            let key = rest[start.upperBound ..< keyEnd.lowerBound].trimmingCharacters(in: .whitespaces)
            parameters.append(.init(name: key, value: String(value)))
            rest = rest[close.upperBound...]
        }
        return Realtime1ToolCall(name: name, parameters: parameters)
    }
}

/// A message after the system prompt.
public enum Realtime1Message {
    /// A typed user message.
    case user(String)
    /// A spoken user message: its encoded audio rows, one array per 1 s conv block.
    case userAudio(Realtime1UserAudio)
    case assistant(Realtime1AssistantTurn)
    /// A function result, sent back as `<tool_response>`.
    case tool(String)

    var isUserQuery: Bool {
        switch self {
        case .user, .userAudio: true
        case .assistant, .tool: false
        }
    }
}

/// The conversation's messages. Typed messages and tool results that arrive while a spoken user
/// message is open wait, and go before it once it ends, whether it is kept or dropped: the user
/// item exists from its commit on, as in OpenAI Realtime, so the Thinker answers what the user
/// said last, not a `[Pi says]` update that came in while they talked.
struct Realtime1MessageList {
    private(set) var messages: [Realtime1Message] = []
    private(set) var isAudioOpen = false
    private var waiting: [Realtime1Message] = []

    mutating func append(_ message: Realtime1Message) {
        if isAudioOpen { waiting.append(message) } else { messages.append(message) }
    }

    mutating func openAudio() {
        isAudioOpen = true
    }

    /// Ends the open spoken message: `audio` when it is kept, nil when it is dropped.
    mutating func closeAudio(_ audio: Realtime1UserAudio?) {
        isAudioOpen = false
        messages += waiting
        waiting.removeAll()
        if let audio { messages.append(.userAudio(audio)) }
    }

    mutating func removeFirst(_ count: Int) {
        messages.removeFirst(count)
    }
}

/// A finished spoken user message, kept so the prompt can be rebuilt without re-encoding.
public final class Realtime1UserAudio {
    public let id = UUID()
    let blocks: [Realtime1EncodedBlock]
    public let seconds: Double

    init(blocks: [Realtime1EncodedBlock], seconds: Double) {
        self.blocks = blocks
        self.seconds = seconds
    }
}

/// The Fish chat template (`chat_template.jinja`) in the pieces the session prefills, one block per
/// message so a cache can be rewound to any message boundary.
public enum Realtime1Prompt {
    public static let generationPrompt = "<|im_start|>assistant\n<think>\n"

    static let toolsHeader = "# Tools\n\nYou have access to the following functions:\n\n<tools>"
    static let toolsFooter = "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
        + "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
        + "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n"
        + "</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n"
        + "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
        + "- Required parameters MUST be specified\n"
        + "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
        + "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
        + "</IMPORTANT>"

    /// The system block: `tools` are each function's JSON as the template's `tojson` writes it.
    /// Nil when there is neither.
    public static func system(instructions: String?, tools: [String]) -> String? {
        let content = instructions?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        guard !tools.isEmpty else {
            return instructions == nil ? nil : "<|im_start|>system\n\(content)<|im_end|>\n"
        }
        var text = "<|im_start|>system\n" + toolsHeader
        for tool in tools { text += "\n" + tool }
        text += toolsFooter
        if !content.isEmpty { text += "\n\n" + content }
        return text + "<|im_end|>\n"
    }

    /// Text of message `index`, or nil for a spoken user message. Assistant turns after the last
    /// user query keep their reasoning; earlier ones drop it, as the template renders history.
    static func text(of messages: [Realtime1Message], at index: Int, lastQuery: Int) -> String? {
        switch messages[index] {
        case .user(let text):
            return "<|im_start|>user\n" + text.trimmingCharacters(in: .whitespacesAndNewlines) + "<|im_end|>\n"
        case .userAudio:
            return nil
        case .assistant(let turn):
            var text = "<|im_start|>assistant\n"
            if index > lastQuery { text += "<think>\n" + turn.reasoning + "\n</think>\n\n" }
            text += turn.content
            for (callIndex, call) in turn.toolCalls.enumerated() {
                if callIndex == 0 {
                    text += turn.content.isEmpty ? "" : "\n\n"
                } else {
                    text += "\n"
                }
                text += "<tool_call>\n<function=\(call.name)>\n"
                for parameter in call.parameters {
                    text += "<parameter=\(parameter.name)>\n\(parameter.value)\n</parameter>\n"
                }
                text += "</function>\n</tool_call>"
            }
            return text + "<|im_end|>\n"
        case .tool(let output):
            let previousIsTool = if index > 0, case .tool = messages[index - 1] { true } else { false }
            let nextIsTool = if index + 1 < messages.count, case .tool = messages[index + 1] { true } else { false }
            return (previousIsTool ? "" : "<|im_start|>user")
                + "\n<tool_response>\n" + output.trimmingCharacters(in: .whitespacesAndNewlines) + "\n</tool_response>"
                + (nextIsTool ? "" : "<|im_end|>\n")
        }
    }

    static func lastQueryIndex(_ messages: [Realtime1Message]) -> Int {
        messages.lastIndex { $0.isUserQuery } ?? -1
    }

    /// The whole prompt as text, spoken messages as `<|audio_pad|>` placeholders: what the template
    /// renders for the same conversation with the generation prompt.
    public static func render(system: String?, messages: [Realtime1Message]) -> String {
        let lastQuery = lastQueryIndex(messages)
        var prompt = system ?? ""
        for index in messages.indices {
            if let text = text(of: messages, at: index, lastQuery: lastQuery) {
                prompt += text
            } else if case .userAudio(let audio) = messages[index] {
                prompt += "<|im_start|>user\n"
                for block in audio.blocks {
                    prompt += "<|audio_start|>" + String(repeating: "<|audio_pad|>", count: block.rowCount) + "<|audio_end|>"
                }
                prompt += "<|im_end|>\n"
            }
        }
        return prompt + generationPrompt
    }
}
