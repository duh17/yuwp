// apple-fm-cleanup: run Apple's on-device Foundation Model (SystemLanguageModel.default) as a
// dictation cleanup pass for `benchmarks/llm_cleanup_bench.py --mode fm-*`.
//
// Built by the bench with `swiftc -O` into a git-ignored scratch dir under the dictation data
// root. It uses FoundationModels directly (not /usr/bin/fm).
//
// Usage: apple-fm-cleanup --mode text|guided --guardrails default|permissive
//            --instructions-file <file> [--max-tokens 2048]
// It checks `SystemLanguageModel.availability` first: when the model is not available it prints
// `{"availability": "..."}` on stdout and exits 3. Otherwise it runs one untimed warm-up call,
// prints `{"ready": true, "context_size": N}`, then reads `{"id", "text"}` JSONL on stdin and
// writes one result line per request: `{"id", "text", "latency_s", "ttft_s", "prompt_tokens",
// "cached_prompt_tokens", "completion_tokens", "error_kind", "error"}`. Each request runs in a
// fresh session (instructions + the transcript as the prompt), greedy sampling, streamed so the
// time to the first non-empty snapshot is the TTFT. A failed call reports `error_kind`
// (context_overflow, guardrail, refusal, unsupported_language, timeout, rate_limited, other)
// and no text.

import Foundation
import FoundationModels

@Generable
struct CleanedTranscript {
    @Guide(description: "The corrected transcript text")
    var text: String
}

enum Mode: String { case text, guided }

struct Request: Decodable {
    let id: String
    let text: String
}

struct Result: Encodable {
    let id: String
    var text: String?
    var latency_s: Double
    var ttft_s: Double?
    var prompt_tokens: Int?
    var cached_prompt_tokens: Int?
    var completion_tokens: Int?
    var error_kind: String?
    var error: String?
}

func argument(_ name: String, _ arguments: [String]) -> String? {
    guard let index = arguments.firstIndex(of: name), index + 1 < arguments.count else { return nil }
    return arguments[index + 1]
}

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(2)
}

func emit<T: Encodable>(_ value: T) {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
    guard let data = try? encoder.encode(value) else { fail("could not encode result") }
    FileHandle.standardOutput.write(data + Data("\n".utf8))
}

func seconds(_ duration: Duration) -> Double {
    let parts = duration.components
    return Double(parts.seconds) + Double(parts.attoseconds) / 1e18
}

func errorKind(_ error: Error) -> String {
    if let error = error as? LanguageModelError {
        switch error {
        case .contextSizeExceeded: return "context_overflow"
        case .guardrailViolation: return "guardrail"
        case .refusal: return "refusal"
        case .unsupportedLanguageOrLocale: return "unsupported_language"
        case .timeout: return "timeout"
        case .rateLimited: return "rate_limited"
        default: return "other"
        }
    }
    return "other"
}

let arguments = CommandLine.arguments
guard let mode = argument("--mode", arguments).flatMap(Mode.init(rawValue:)) else {
    fail("--mode text|guided is required")
}
let guardrails: SystemLanguageModel.Guardrails
switch argument("--guardrails", arguments) ?? "default" {
case "default": guardrails = .default
case "permissive": guardrails = .permissiveContentTransformations
case let other: fail("unknown --guardrails \(other)")
}
guard let instructionsPath = argument("--instructions-file", arguments),
      let instructions = try? String(contentsOfFile: instructionsPath, encoding: .utf8)
else { fail("--instructions-file <file> is required and must be readable") }
let maxTokens = argument("--max-tokens", arguments).flatMap(Int.init) ?? 2048

let model = SystemLanguageModel(useCase: .general, guardrails: guardrails)
if case .unavailable(let reason) = model.availability {
    emit(["availability": "unavailable(\(reason))"])
    exit(3)
}
let options = GenerationOptions(samplingMode: .greedy, maximumResponseTokens: maxTokens)

func clean(_ request: Request) async -> Result {
    let session = LanguageModelSession(model: model, instructions: instructions)
    let clock = ContinuousClock()
    let start = clock.now
    var result = Result(id: request.id, latency_s: 0)
    do {
        let usage: LanguageModelSession.Usage
        switch mode {
        case .text:
            let stream = session.streamResponse(to: request.text, options: options)
            for try await snapshot in stream where result.ttft_s == nil && !snapshot.content.isEmpty {
                result.ttft_s = seconds(clock.now - start)
            }
            let response = try await stream.collect()
            result.text = response.content
            usage = response.usage
        case .guided:
            let stream = session.streamResponse(
                to: request.text, generating: CleanedTranscript.self, options: options
            )
            for try await snapshot in stream
            where result.ttft_s == nil && !(snapshot.content.text ?? "").isEmpty {
                result.ttft_s = seconds(clock.now - start)
            }
            let response = try await stream.collect()
            result.text = response.content.text
            usage = response.usage
        }
        result.latency_s = seconds(clock.now - start)
        result.prompt_tokens = usage.input.totalTokenCount
        result.cached_prompt_tokens = usage.input.cachedTokenCount
        result.completion_tokens = usage.output.totalTokenCount
    } catch {
        result.latency_s = seconds(clock.now - start)
        result.text = nil
        result.error_kind = errorKind(error)
        result.error = String(describing: error).prefix(300).description
    }
    return result
}

// Load the model before timing, as the oMLX side is already resident.
_ = await clean(Request(id: "warmup", text: "Testing one two three."))
emit(ReadyLine(ready: true, context_size: model.contextSize))

struct ReadyLine: Encodable {
    let ready: Bool
    let context_size: Int
}

let decoder = JSONDecoder()
while let line = readLine(strippingNewline: true) {
    if line.isEmpty { continue }
    guard let request = try? decoder.decode(Request.self, from: Data(line.utf8)) else {
        fail("bad request line")
    }
    emit(await clean(request))
}
