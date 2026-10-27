import Foundation
import NativeASR

// Audio helpers for the realtime transcription endpoint: a streaming 24 kHz to
// 16 kHz resampler and the server-VAD / semantic-VAD turn detector over Silero
// frame scores.

/// Streaming 3:2 polyphase resampler (24 kHz in, 16 kHz out) with a Kaiser
/// windowed-sinc low-pass at 7.2 kHz, so content above the 8 kHz output
/// Nyquist is attenuated instead of aliased. State carries across `process`
/// calls; output sample `n` is centered on input time `n * 1.5`, so there is no
/// group delay, only a ~1.5 ms lookahead.
struct PCMResampler24kTo16k {
    private static let up = 2
    private static let down = 3
    /// Half-width of the filter at the 48 kHz intermediate rate.
    private static let halfTaps = 72
    private static let kernel: [Float] = makeKernel()

    private var history: [Float] = []
    /// Absolute input index of `history[0]`.
    private var historyStart = 0
    private var nextOutput = 0

    mutating func process(_ input: [Float]) -> [Float] {
        guard !input.isEmpty else { return [] }
        history.append(contentsOf: input)
        let inputEnd = historyStart + history.count
        let kernel = Self.kernel
        let half = Self.halfTaps

        var output: [Float] = []
        output.reserveCapacity(input.count * 2 / 3 + 1)
        while true {
            let center = nextOutput * Self.down
            let lastInput = floorDiv(center + half, Self.up)
            guard lastInput < inputEnd else { break }
            let firstInput = ceilDiv(center - half, Self.up)
            var sum: Float = 0
            var index = max(firstInput, historyStart)
            while index <= lastInput {
                sum += kernel[center - index * Self.up + half] * history[index - historyStart]
                index += 1
            }
            output.append(sum)
            nextOutput += 1
        }

        let keepFrom = max(historyStart, ceilDiv(nextOutput * Self.down - half, Self.up))
        if keepFrom > historyStart {
            history.removeFirst(keepFrom - historyStart)
            historyStart = keepFrom
        }
        return output
    }

    private static func makeKernel() -> [Float] {
        let cutoff = 2.0 * Double.pi * 7_200.0 / 48_000.0
        let beta = 8.0
        let norm = besselI0(beta)
        return (-halfTaps...halfTaps).map { k in
            let x = Double(k)
            let sinc = k == 0 ? cutoff / Double.pi : sin(cutoff * x) / (Double.pi * x)
            let ratio = x / Double(halfTaps)
            let window = besselI0(beta * (1 - ratio * ratio).squareRoot()) / norm
            return Float(sinc * window * Double(up))
        }
    }

    private static func besselI0(_ x: Double) -> Double {
        var sum = 1.0
        var term = 1.0
        let quarter = x * x / 4
        for k in 1..<50 {
            term *= quarter / Double(k * k)
            sum += term
        }
        return sum
    }
}

private func floorDiv(_ a: Int, _ b: Int) -> Int {
    let q = a / b
    return (a % b != 0 && (a < 0) != (b < 0)) ? q - 1 : q
}

private func ceilDiv(_ a: Int, _ b: Int) -> Int {
    -floorDiv(-a, b)
}

/// When semantic_vad ends a turn, per eagerness. All times are trailing silence
/// on the stream's audio timeline (since the last speech-like Silero frame).
///
/// Once silence reaches `gateMs` the whole turn is scored by Smart Turn; P(complete)
/// above `completeThreshold` ends it. Otherwise it is re-scored every
/// `rescoreIntervalMs` of further silence (nil: once per pause), and ends anyway
/// at `maxSilenceMs`, the eagerness's maximum wait (OpenAI: low 8 s, medium 4 s,
/// high 2 s).
struct SemanticTurnPolicy: Equatable {
    var gateMs: Int
    var completeThreshold: Float
    var rescoreIntervalMs: Int?
    var maxSilenceMs: Int

    /// The tuning table. Retuning is a change to these rows only.
    static func forEagerness(_ eagerness: SemanticVADEagerness) -> SemanticTurnPolicy {
        switch eagerness {
        case .low: .init(gateMs: 200, completeThreshold: 0.5, rescoreIntervalMs: 500, maxSilenceMs: 8_000)
        case .medium, .auto: .init(gateMs: 200, completeThreshold: 0.5, rescoreIntervalMs: 500, maxSilenceMs: 4_000)
        case .high: .init(gateMs: 200, completeThreshold: 0.5, rescoreIntervalMs: 500, maxSilenceMs: 2_000)
        }
    }
}

/// Turn state over Silero frame probabilities (36 ms frames).
///
/// Speech starts at a frame scoring `threshold`. Frames scoring at least
/// `threshold - 0.15` keep the turn open. Server VAD ends the turn once the audio
/// since the last such frame reaches `silenceDurationMs`; semantic VAD ends it per
/// `SemanticTurnPolicy`. Frames whose inference failed (`nil`) hold the current
/// state.
struct RealtimeTurnDetector: Equatable {
    enum Event: Equatable {
        case speechStarted
        /// The turn ended at this frame.
        case speechStopped
        /// Semantic VAD scored the turn incomplete at this frame; the turn ends on
        /// its own after `remainingSilenceSamples` more silence.
        case turnPending(probability: Float, remainingSilenceSamples: Int)
        /// Speech resumed at this frame after a `turnPending` in the same turn.
        case turnResumed
    }

    private enum Decision {
        case wait
        case end
        case incomplete(probability: Float, remainingSilenceSamples: Int)
    }

    enum EndRule: Equatable {
        case silence(samples: Int)
        case semantic(SemanticTurnPolicy)
    }

    static let frameSamples = SileroVAD.chunkSize
    static let sampleRate = SileroVAD.sampleRate

    let threshold: Float
    let endRule: EndRule
    private(set) var active = false
    /// Sample index just past the latest speech-like frame.
    private var lastSpeechEnd = 0
    /// Semantic VAD: trailing silence (samples) at which the turn is scored next.
    private var nextScoreSilence = 0
    /// A `turnPending` went out and speech has not resumed since.
    private var pending = false

    init(threshold: Double, silenceDurationMs: Int) {
        self.threshold = Float(threshold)
        self.endRule = .silence(samples: Self.samples(ms: silenceDurationMs))
    }

    init(threshold: Double, semantic policy: SemanticTurnPolicy) {
        self.threshold = Float(threshold)
        self.endRule = .semantic(policy)
    }

    private var releaseThreshold: Float { max(0.01, threshold - 0.15) }

    private static func samples(ms: Int) -> Int {
        ms * sampleRate / 1_000
    }

    /// `frameEnd` is the sample index just past this frame on the stream's timeline.
    /// Semantic VAD calls `scoreTurn(trailingSilenceSamples)` when a decision is due:
    /// P(turn complete) for the turn through this frame, or nil when scoring failed
    /// (not complete).
    mutating func ingest(
        probability: Float?, frameEnd: Int, scoreTurn: (Int) -> Float? = { _ in nil }
    ) -> Event? {
        if !active {
            guard let probability, probability >= threshold else { return nil }
            active = true
            markSpeech(frameEnd)
            return .speechStarted
        }
        if let probability, probability < releaseThreshold {
            switch decide(silence: frameEnd - lastSpeechEnd, scoreTurn: scoreTurn) {
            case .wait:
                return nil
            case .end:
                active = false
                pending = false
                return .speechStopped
            case .incomplete(let completion, let remaining):
                pending = true
                return .turnPending(probability: completion, remainingSilenceSamples: remaining)
            }
        }
        guard probability != nil else { return nil }
        markSpeech(frameEnd)
        guard pending else { return nil }
        pending = false
        return .turnResumed
    }

    /// Speech (re)starts a pause: a later silence decides afresh.
    private mutating func markSpeech(_ frameEnd: Int) {
        lastSpeechEnd = frameEnd
        if case .semantic(let policy) = endRule { nextScoreSilence = Self.samples(ms: policy.gateMs) }
    }

    private mutating func decide(silence: Int, scoreTurn: (Int) -> Float?) -> Decision {
        switch endRule {
        case .silence(let samples):
            return silence >= samples ? .end : .wait
        case .semantic(let policy):
            let maxSilence = Self.samples(ms: policy.maxSilenceMs)
            if silence >= maxSilence { return .end }
            guard silence >= nextScoreSilence else { return .wait }
            nextScoreSilence = policy.rescoreIntervalMs.map { nextScoreSilence + Self.samples(ms: $0) } ?? .max
            // A failed score counts as incomplete but reports nothing.
            guard let completion = scoreTurn(silence) else { return .wait }
            if completion > policy.completeThreshold { return .end }
            return .incomplete(probability: completion, remainingSilenceSamples: maxSilence - silence)
        }
    }

    mutating func reset() {
        active = false
        lastSpeechEnd = 0
        nextScoreSilence = 0
        pending = false
    }
}
