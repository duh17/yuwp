import Foundation

/// Anti-aliased mono resampler that is continuous across chunk boundaries: feeding a signal in any
/// chunking produces the same samples as feeding it whole, so streamed audio has no clicks or gaps
/// at the joins. Polyphase Kaiser-windowed sinc, with output `n` at input time `n * source / target`
/// and zeros before the start and after the end.
///
/// Call `process` for each chunk and `finish` once at the end to flush the tail. The total output
/// length is `ceil(totalInput * target / source)`.
public final class StreamingResampler {
    private let up: Int // target / gcd
    private let down: Int // source / gcd
    private let halfTaps: Int
    /// `up` phases of `2 * halfTaps` taps each, normalized to unit DC gain.
    private let kernel: [Float]

    /// Input samples from absolute index `bufferStart`.
    private var buffer: [Float] = []
    private var bufferStart = 0
    private var inputCount = 0
    private var nextOutput = 0

    /// Zero crossings of the sinc on each side of its centre. 16 with a Kaiser window of beta 8
    /// keeps aliasing and imaging below -70 dB outside the transition band.
    private static let zeroCrossings = 16
    private static let kaiserBeta = 8.0
    /// Passband edge as a fraction of the lower Nyquist.
    private static let cutoffFraction = 0.94

    public init(sourceRate: Int, targetRate: Int) throws {
        guard sourceRate > 0, targetRate > 0 else {
            throw AudioUtils.AudioUtilsErrors.resamplingFailed
        }
        var (a, b) = (sourceRate, targetRate)
        while b != 0 { (a, b) = (b, a % b) }
        up = targetRate / a
        down = sourceRate / a

        // Cutoff in cycles per input sample.
        let cutoff = 0.5 * min(1.0, Double(targetRate) / Double(sourceRate)) * Self.cutoffFraction
        halfTaps = max(1, Int((Double(Self.zeroCrossings) / (2 * cutoff)).rounded(.up)))

        let tapCount = 2 * halfTaps
        let besselBeta = Self.besselI0(Self.kaiserBeta)
        var table = [Float](repeating: 0, count: up * tapCount)
        var row = [Double](repeating: 0, count: tapCount)
        for phase in 0 ..< up {
            let fraction = Double(phase) / Double(up)
            var sum = 0.0
            for tap in 0 ..< tapCount {
                // Distance from the output time to input sample `center - halfTaps + 1 + tap`.
                let distance = Double(tap - halfTaps + 1) - fraction
                let x = 2 * cutoff * distance
                let sinc = abs(x) < 1e-12 ? 1.0 : sin(Double.pi * x) / (Double.pi * x)
                let t = distance / Double(halfTaps)
                let window = abs(t) >= 1 ? 0.0 : Self.besselI0(Self.kaiserBeta * (1 - t * t).squareRoot()) / besselBeta
                row[tap] = sinc * window
                sum += row[tap]
            }
            for tap in 0 ..< tapCount {
                table[phase * tapCount + tap] = Float(row[tap] / sum)
            }
        }
        kernel = table
    }

    /// Resamples one chunk. Returns every output sample whose input neighbourhood has arrived.
    public func process(_ samples: [Float]) -> [Float] {
        guard !samples.isEmpty else { return [] }
        buffer.append(contentsOf: samples)
        inputCount += samples.count
        return drain(limit: inputCount, maxOutput: .max)
    }

    /// Flushes the tail as if the input continued with zeros.
    public func finish() -> [Float] {
        drain(limit: .max, maxOutput: (inputCount * up + down - 1) / down)
    }

    /// Emits outputs whose newest input (`center + halfTaps`) is below `limit`. Indices past the
    /// buffered input read as zero, which only `finish` reaches.
    private func drain(limit: Int, maxOutput: Int) -> [Float] {
        let tapCount = 2 * halfTaps
        var output: [Float] = []
        output.reserveCapacity(max(0, (inputCount - bufferStart) * up / down + 1))
        kernel.withUnsafeBufferPointer { table in
            buffer.withUnsafeBufferPointer { input in
                while nextOutput < maxOutput {
                    let position = nextOutput * down
                    let center = position / up
                    if center + halfTaps >= limit { break }
                    let first = center - halfTaps + 1 - bufferStart
                    let row = (position % up) * tapCount
                    var accumulator: Float = 0
                    var tap = max(0, -first)
                    let end = min(tapCount, input.count - first)
                    while tap < end {
                        accumulator += input[first + tap] * table[row + tap]
                        tap += 1
                    }
                    output.append(accumulator)
                    nextOutput += 1
                }
            }
        }
        // Keep only what the next output still reads.
        let keepFrom = (nextOutput * down) / up - halfTaps + 1
        let drop = min(max(0, keepFrom - bufferStart), buffer.count)
        if drop > 0 {
            buffer.removeFirst(drop)
            bufferStart += drop
        }
        return output
    }

    private static func besselI0(_ x: Double) -> Double {
        var sum = 1.0
        var term = 1.0
        let quarter = x * x / 4
        var k = 1.0
        while term > 1e-12 * sum {
            term *= quarter / (k * k)
            sum += term
            k += 1
        }
        return sum
    }
}
