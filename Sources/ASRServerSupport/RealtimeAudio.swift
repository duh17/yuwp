import Foundation
import NativeASR

// Audio helpers for the realtime transcription endpoint: a streaming 24 kHz to
// 16 kHz resampler and the server-VAD turn detector over Silero frame scores.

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

/// Server-VAD turn state over Silero frame probabilities (36 ms frames).
///
/// Speech starts at a frame scoring `threshold`. Frames scoring at least
/// `threshold - 0.15` keep the turn open; the turn ends once the audio since
/// the last such frame reaches `silenceDurationMs`. Frames whose inference
/// failed (`nil`) hold the current state.
struct RealtimeTurnDetector: Equatable {
    enum Event: Equatable {
        case speechStarted
        /// The turn ended at this frame.
        case speechStopped
    }

    static let frameSamples = SileroVAD.chunkSize
    static let sampleRate = SileroVAD.sampleRate

    let threshold: Float
    let silenceSamples: Int
    private(set) var active = false
    /// Sample index just past the latest speech-like frame.
    private var lastSpeechEnd = 0

    init(threshold: Double, silenceDurationMs: Int) {
        self.threshold = Float(threshold)
        self.silenceSamples = silenceDurationMs * Self.sampleRate / 1_000
    }

    private var releaseThreshold: Float { max(0.01, threshold - 0.15) }

    /// `frameEnd` is the sample index just past this frame on the stream's timeline.
    mutating func ingest(probability: Float?, frameEnd: Int) -> Event? {
        if !active {
            guard let probability, probability >= threshold else { return nil }
            active = true
            lastSpeechEnd = frameEnd
            return .speechStarted
        }
        if let probability, probability < releaseThreshold {
            guard frameEnd - lastSpeechEnd >= silenceSamples else { return nil }
            active = false
            return .speechStopped
        }
        if probability != nil { lastSpeechEnd = frameEnd }
        return nil
    }

    mutating func reset() {
        active = false
        lastSpeechEnd = 0
    }
}
