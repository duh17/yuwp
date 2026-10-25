import Foundation
import Testing
@testable import NativeTTS

/// Drama 3 speaks 44.1 kHz; the compatible PCM wire is 24 kHz and streamed chunk by chunk.
@Suite("Streaming resampler")
struct StreamingResamplerTests {
    private static func tone(_ frequency: Double, rate: Double, count: Int, amplitude: Double = 0.5) -> [Float] {
        (0 ..< count).map { Float(amplitude * sin(2 * Double.pi * frequency * Double($0) / rate)) }
    }

    private static func resampleWhole(_ input: [Float], from source: Int, to target: Int) throws -> [Float] {
        let resampler = try StreamingResampler(sourceRate: source, targetRate: target)
        return resampler.process(input) + resampler.finish()
    }

    @Test func anyChunkingMatchesTheWholeSignalSampleForSample() throws {
        var generator = SystemRandomNumberGenerator()
        let input = (0 ..< 20_000).map { _ in Float.random(in: -1 ... 1, using: &generator) }
        let whole = try Self.resampleWhole(input, from: 44_100, to: 24_000)
        #expect(whole.count == (input.count * 24_000 + 44_099) / 44_100)

        // Ragged chunks, including single samples and empty ones, as a streaming decoder emits them.
        let sizes = [1, 0, 7, 4410, 3, 1023, 2, 8192]
        let resampler = try StreamingResampler(sourceRate: 44_100, targetRate: 24_000)
        var streamed: [Float] = []
        var offset = 0
        var index = 0
        while offset < input.count {
            let size = min(sizes[index % sizes.count], input.count - offset)
            streamed += resampler.process(Array(input[offset ..< offset + size]))
            offset += size
            index += 1
        }
        streamed += resampler.finish()
        #expect(streamed == whole)
    }

    @Test func keepsAPassbandToneAndRejectsWhatWouldAlias() throws {
        let count = 44_100
        let kept = try Self.resampleWhole(Self.tone(1_000, rate: 44_100, count: count), from: 44_100, to: 24_000)
        let expected = Self.tone(1_000, rate: 24_000, count: kept.count)
        // Skip the filter's edges, where the signal starts and stops abruptly.
        let interior = 200 ..< kept.count - 200
        let maxError = interior.map { abs(kept[$0] - expected[$0]) }.max() ?? 1
        #expect(maxError < 1e-3)

        // 15 kHz is above the 12 kHz output Nyquist: it must not fold back to 9 kHz.
        let rejected = try Self.resampleWhole(Self.tone(15_000, rate: 44_100, count: count), from: 44_100, to: 24_000)
        let rms = (interior.map { Double(rejected[$0] * rejected[$0]) }.reduce(0, +) / Double(interior.count)).squareRoot()
        #expect(20 * log10(rms / (0.5 / 2.0.squareRoot())) < -60)
    }
}
