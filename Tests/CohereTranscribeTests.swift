@testable import ASRServerSupport
import Foundation
import MLX
import NativeASR
import Testing

@testable import CohereTranscribe

/// One official Cohere Transcribe 2 checkpoint the model-dependent tests run on.
/// The tests take every checkpoint on the Mac as an argument, so a missing Nano
/// snapshot drops only Nano's cases and a missing 2B only 2B's: each is the
/// repo's skip-unless-downloaded pattern, per checkpoint.
struct CohereCheckpoint: Sendable, CustomTestStringConvertible {
    let name: String
    /// The Hugging Face cache directory, `models--CohereLabs--<repo>`.
    let cacheName: String
    /// Overrides the snapshot directory.
    let modelVariable: String
    /// Points at `scripts/cohere_transcribe_reference.py` output for this checkpoint.
    let parityVariable: String
    /// The official `align_word_timestamps` times (`Tests/fixtures/cohere`).
    let wordTimestampFixture: String
    /// Test clips whose MLX bf16 decode is neither the published transcript nor
    /// the torch bf16 reference's, by sample id, with the words it has instead.
    let textDivergences: [String: String]
    /// Parity clips whose greedy ids equal the fp32 reference's; on the others
    /// bf16 flips one punctuation token, as the torch bf16 reference does too.
    let fp32TokenClips: Set<String>
    /// Encoder drift limits per parity clip (see `snapshotCheckpointMatchesTheReferenceArtifacts`).
    let encoderDriftLimits: [String: (max: Float, relativeRMS: Float)]
    /// The live transcript of `jfk.wav` before the stop pass against the batch
    /// pass: word edits it may need, and how far (s) a committed word may run
    /// past the next one's start (`liveBoundaryKeepsEveryWordOfJFK`).
    let liveJFK: (wordEdits: Int, overlap: Double)

    var testDescription: String { name }

    static let twoB = CohereCheckpoint(
        name: "2B", cacheName: "models--CohereLabs--cohere-transcribe-2.0", modelVariable: "COHERE_MODEL",
        parityVariable: "COHERE_PARITY", wordTimestampFixture: "word_timestamps.json",
        textDivergences: [:],
        fp32TokenClips: [
            "en_us-1671__row_000110.wav", "cmn_hans_cn-1759__row_000709.wav", "en_us-1852__row_000300.wav",
        ],
        // Measured (CPU fp32 reference, transformers 4d3c8dcf): max-abs 0.69 /
        // 0.19 / 0.53 and relative rms 0.127 / 0.046 / 0.117 (absolute rms
        // 0.015 / 0.005 / 0.013) for the three clips; each limit is twice its
        // clip's drift, capped at the earlier 1.0 / 0.2.
        encoderDriftLimits: [
            "en_us-1671__row_000110.wav": (1.0, 0.2),
            "cmn_hans_cn-1759__row_000709.wav": (0.38, 0.092),
            "en_us-1852__row_000300.wav": (1.0, 0.2),
        ],
        liveJFK: (0, 0)
    )

    static let nano = CohereCheckpoint(
        name: "Nano", cacheName: "models--CohereLabs--cohere-transcribe-2.0-nano",
        modelVariable: "COHERE_NANO_MODEL", parityVariable: "COHERE_NANO_PARITY",
        wordTimestampFixture: "word_timestamps_nano.json",
        textDivergences: [:],
        // zh: "被发现,他" for "被发现。他"; en_us-1852 ends "2002.", not "2002".
        fp32TokenClips: ["en_us-1671__row_000110.wav"],
        // Measured as for the 2B: max-abs 0.39 / 0.032 / 0.53, relative rms
        // 0.112 / 0.019 / 0.066; twice each, capped at 1.0 / 0.2.
        encoderDriftLimits: [
            "en_us-1671__row_000110.wav": (0.79, 0.2),
            "cmn_hans_cn-1759__row_000709.wav": (0.064, 0.038),
            "en_us-1852__row_000300.wav": (1.0, 0.132),
        ],
        // Measured: a 2 s window decodes "what you your country", one inserted
        // word, and the spurious "you" (5.60-5.67 s) overlaps "your" by 10 ms.
        liveJFK: (1, 0.01)
    )

    static let all = [twoB, nano]
    /// Checkpoints with their weights and test data on this Mac.
    static let available = all.filter { $0.weights != nil && $0.testData != nil }
    /// Checkpoints whose `tokenizer.json` is on this Mac.
    static let withTokenizer = all.filter { $0.root != nil }
    /// Checkpoints with their weights and reference artifacts.
    static let withParity = available.filter { $0.parity != nil }

    /// The snapshot, found by `tokenizer.json` alone: its test audio and
    /// published transcripts do not need the weights to be downloaded.
    var root: URL? {
        let manager = FileManager.default
        if let override = ProcessInfo.processInfo.environment[modelVariable] {
            let url = URL(fileURLWithPath: override)
            return manager.fileExists(atPath: url.appendingPathComponent("tokenizer.json").path) ? url : nil
        }
        let snapshots = NSHomeDirectory() + "/.cache/huggingface/hub/\(cacheName)/snapshots"
        return ((try? manager.contentsOfDirectory(atPath: snapshots)) ?? []).sorted()
            .map { URL(fileURLWithPath: snapshots).appendingPathComponent($0) }
            .first { manager.fileExists(atPath: $0.appendingPathComponent("tokenizer.json").path) }
    }

    /// The snapshot with its weights.
    var weights: URL? {
        guard let root, FileManager.default.fileExists(atPath: root.appendingPathComponent("model.safetensors").path)
        else { return nil }
        return root
    }

    /// The snapshot's test data (`tests/audio` and the published transcripts).
    var testData: URL? {
        guard let root else { return nil }
        let manager = FileManager.default
        return manager.fileExists(atPath: root.appendingPathComponent("tests/audio").path)
            && manager.fileExists(atPath: root.appendingPathComponent("tests/samples.json").path) ? root : nil
    }

    /// The reference implementation's artifacts (`<parityVariable>=/path/to/cohere-parity`).
    var parity: URL? {
        guard let path = ProcessInfo.processInfo.environment[parityVariable] else { return nil }
        let url = URL(fileURLWithPath: path)
        return FileManager.default.fileExists(atPath: url.appendingPathComponent("manifest.json").path) ? url : nil
    }

    func audio(_ name: String) -> URL? {
        guard let testData else { return nil }
        let url = testData.appendingPathComponent("tests/audio/\(name)")
        return FileManager.default.fileExists(atPath: url.path) ? url : nil
    }

    /// One entry of the checkpoint's `tests/samples.json` (its published transcripts).
    func publishedSample(_ id: String) -> [String: Any]? {
        guard let testData,
              let data = FileManager.default.contents(
                  atPath: testData.appendingPathComponent("tests/samples.json").path),
              let object = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let samples = object["samples"] as? [[String: Any]]
        else { return nil }
        return samples.first { ($0["sample_id"] as? String) == id }
    }

    /// The official word times of every test clip (`wordTimestampFixture`).
    var wordTimestampClips: [[String: Any]] {
        CohereTranscribeTests.json(CohereTranscribeTests.fixtureDirectory.appendingPathComponent(wordTimestampFixture))["clips"]
            as? [[String: Any]] ?? []
    }

    func loadTranscriber() throws -> CohereTranscriber {
        try CohereTranscriber.load(try ASRModelDescriptor.resolve(at: try #require(weights, "\(name) weights")))
    }
}

/// Model-dependent tests follow the repo's pattern: they skip unless the official
/// snapshot (and, for the encoder parity test, the reference artifacts) is on the
/// Mac, per checkpoint (`CohereCheckpoint`).
///
/// The reference is `COHERE_PARITY` (2B) or `COHERE_NANO_PARITY`, the offline
/// implementation's `*_nodither` artifacts: normalized log-mel, encoder last
/// hidden state, greedy token ids and text. This port cannot repeat torch's
/// dither RNG, so the portable no-dither artifacts are the ones it must match;
/// its weights are bf16, so the encoder hidden state is compared loosely (as the
/// reference's own bf16 drift is).
@Suite("Cohere Transcribe 2", .serialized)
struct CohereTranscribeTests {
    // MARK: - Checkpoints, reference data and fixtures

    /// The fp32 front-end constants and the tone's features, as the reference
    /// processor produced them (`Tests/fixtures/cohere`).
    static let fixtureDirectory = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()
        .appendingPathComponent("fixtures/cohere")

    /// The three clips the reference artifacts cover, and the directory of each.
    static let parityClips = [
        ("01-en_us-1671__row_000110", "en_us-1671__row_000110.wav", "en"),
        ("02-cmn_hans_cn-1759__row_000709", "cmn_hans_cn-1759__row_000709.wav", "zh"),
        ("03-en_us-1852__row_000300", "en_us-1852__row_000300.wav", "en"),
    ]

    /// The snapshot's test audio; the 2B and Nano snapshots ship the same clips.
    static func audio(_ name: String) -> URL? {
        CohereCheckpoint.all.lazy.compactMap { $0.audio(name) }.first
    }

    static func json(_ url: URL) -> [String: Any] {
        guard let data = FileManager.default.contents(atPath: url.path),
              let object = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
        else { return [:] }
        return object
    }

    /// Minimal NumPy `.npy` reader for float32 arrays (either order).
    static func npy(_ url: URL) -> (shape: [Int], values: [Float]) {
        guard let data = FileManager.default.contents(atPath: url.path) else { return ([], []) }
        guard data.count > 10, data[0] == 0x93,
              String(decoding: data[1 ... 5], as: UTF8.self) == "NUMPY"
        else { return ([], []) }
        let headerLength: Int
        let headerStart: Int
        if data[6] == 1 {
            headerLength = Int(data[8]) | Int(data[9]) << 8
            headerStart = 10
        } else {
            headerLength = Int(data[8]) | Int(data[9]) << 8 | Int(data[10]) << 16 | Int(data[11]) << 24
            headerStart = 12
        }
        let header = String(decoding: data[headerStart ..< (headerStart + headerLength)], as: UTF8.self)
        var shape: [Int] = []
        if let start = header.range(of: "'shape': (") {
            let rest = header[start.upperBound...]
            if let close = rest.firstIndex(of: ")") {
                shape = rest[..<close].split(separator: ",")
                    .compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
            }
        }
        let start = headerStart + headerLength
        let count = (data.count - start) / 4
        var values = [Float](repeating: 0, count: count)
        _ = values.withUnsafeMutableBytes { data.copyBytes(to: $0, from: start ..< (start + count * 4)) }
        if header.contains("'fortran_order': True"), shape.count == 2 {
            var reordered = [Float](repeating: 0, count: count)
            for column in 0 ..< shape[1] {
                for row in 0 ..< shape[0] {
                    reordered[row * shape[1] + column] = values[column * shape[0] + row]
                }
            }
            values = reordered
        }
        return (shape, values)
    }

    // MARK: - Front end (fixtures, no weights)

    /// The deterministic synthetic tone the reference fixture was produced from:
    /// one second of a 250 Hz sine at half scale, 16 kHz.
    static func tone(frequency: Double = 250, seconds: Int = 1) -> [Float] {
        let sampleRate = Double(CohereAudioFrontEnd.sampleRate)
        let twoPi = 2 * Double.pi
        return (0 ..< CohereAudioFrontEnd.sampleRate * seconds).map { index in
            Float(0.5 * sin(twoPi * frequency * Double(index) / sampleRate))
        }
    }

    /// The reference's fp32 mel bank and Hann window. Both sides are fp32, so a
    /// mismatch means the front end is wrong, not merely rounded.
    @Test func melBankAndWindowMatchTheReference() {
        let mel = Self.npy(Self.fixtureDirectory.appendingPathComponent("mel_filters.npy"))
        #expect(mel.shape == [CohereAudioFrontEnd.melBins, CohereAudioFrontEnd.nFFT / 2 + 1])
        let melDiff = Self.diff(CohereAudioFrontEnd.melBank.asArray(Float.self), mel.values)
        #expect(melDiff.max <= 1e-6, "mel bank max-abs-diff \(melDiff.max)")

        let referenceWindow = Self.npy(Self.fixtureDirectory.appendingPathComponent("hann_window_400.npy"))
        #expect(referenceWindow.shape == [CohereAudioFrontEnd.winLength])
        let pad = (CohereAudioFrontEnd.nFFT - CohereAudioFrontEnd.winLength) / 2
        let window = CohereAudioFrontEnd.window[
            pad ..< (pad + CohereAudioFrontEnd.winLength)
        ].asArray(Float.self)
        let windowDiff = Self.diff(window, referenceWindow.values)
        #expect(windowDiff.max <= 1e-6, "window max-abs-diff \(windowDiff.max)")
    }

    /// The front end on the tone, against the reference processor's normalized
    /// features for the same samples (`dither=0`).
    @Test func toneFeaturesMatchTheReference() {
        let samples = Self.tone()
        let reference = Self.npy(Self.fixtureDirectory.appendingPathComponent("features_tone.npy"))
        let frames = CohereAudioFrontEnd.sampleRate / CohereAudioFrontEnd.hopLength
        #expect(reference.shape == [frames + 1, CohereAudioFrontEnd.melBins])
        let (features, validFrames) = CohereAudioFrontEnd().features(samples)
        #expect(features.shape == reference.shape)
        #expect(validFrames == frames)
        let difference = Self.diff(features.asArray(Float.self), reference.values)
        #expect(difference.max <= 1e-4, "tone feature max-abs-diff \(difference.max)")
    }

    @Test func frontEndFramesNormalizationAndTone() {
        let frontEnd = CohereAudioFrontEnd()
        let samples = Self.tone(frequency: 440)
        let (features, validFrames) = frontEnd.features(samples)

        // One frame per hop, plus the centered STFT's last frame, which the
        // reference masks out of the utterance's real length.
        #expect(features.dim(0) == 101)
        #expect(features.dim(1) == CohereAudioFrontEnd.melBins)
        #expect(validFrames == 100)
        let bins = CohereAudioFrontEnd.melBins
        let values = features.asArray(Float.self)
        #expect(values.allSatisfy { $0.isFinite })

        // Masked frames are zero, and the valid frames are normalized per bin.
        #expect(values[(validFrames * bins)...].allSatisfy { $0 == 0 })
        for bin in 0 ..< bins {
            let column = (0 ..< validFrames).map { values[$0 * bins + bin] }
            let mean = column.reduce(0, +) / Float(column.count)
            let variance = column.map { ($0 - mean) * ($0 - mean) }.reduce(0, +) / Float(column.count - 1)
            #expect(abs(mean) < 1e-3, "bin \(bin) mean \(mean)")
            #expect(abs(variance.squareRoot() - 1) < 1e-3, "bin \(bin) std \(variance.squareRoot())")
        }

        // Per-bin normalization hides where the tone is, so look at the raw
        // log-mels: a 440 Hz tone lands in the mel filter around 440 Hz, ~19 of 128.
        let (raw, rawFrames) = frontEnd.logMel(samples)
        #expect(rawFrames == 100)
        let logMels = raw.asArray(Float.self)
        var energies: [(Int, Float)] = []
        for bin in 0 ..< bins {
            var total: Float = 0
            for frame in 0 ..< rawFrames { total += logMels[frame * bins + bin] }
            energies.append((bin, total / Float(rawFrames)))
        }
        let peak = energies.max { $0.1 < $1.1 }?.0 ?? -1
        #expect((16 ... 21).contains(peak), "peak mel bin \(peak)")
    }

    @Test func longAudioSplitsAtQuietPoints() {
        // 40 s: a steady tone with a silent half second straddling the 35 s boundary.
        let sampleRate = CohereAudioFrontEnd.sampleRate
        let silence = (34 * sampleRate + 8_000) ..< (34 * sampleRate + 16_000)
        var audio = (0 ..< 40 * sampleRate).map { index in
            Float(0.4 * sin(2 * Double.pi * 220 * Double(index) / Double(sampleRate)))
        }
        for index in silence { audio[index] = 0 }

        let ranges = CohereAudioFrontEnd.chunkRanges(audio)
        #expect(ranges.count == 2)
        #expect(ranges[0].lowerBound == 0)
        #expect(ranges[0].upperBound == ranges[1].lowerBound)
        #expect(ranges[1].upperBound == audio.count)
        #expect(silence.contains(ranges[0].upperBound))

        // Anything up to 35 s stays one chunk.
        #expect(CohereAudioFrontEnd.chunkRanges(Array(audio[..<(sampleRate * 10)])).count == 1)
    }

    // MARK: - Registration and prompt (no weights)

    @Test func descriptorResolvesTheFamilyAndItsCapabilities() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try #"{"model_type": "cohere_asr_v2"}"#.write(
            to: directory.appendingPathComponent("config.json"), atomically: true, encoding: .utf8
        )

        let descriptor = try ASRModelDescriptor.resolve(at: directory)
        #expect(descriptor.family == .cohereTranscribe2)
        #expect(descriptor.capabilities.streaming == .none)
        #expect(descriptor.capabilities.batch)
        #expect(!descriptor.capabilities.contextHints)
        #expect(!descriptor.capabilities.speakerLabels)
        #expect(!descriptor.capabilities.translation)
        #expect(descriptor.capabilities.segmentsLongAudio)
        // No alignment heads declared, so subtitles need the forced aligner.
        #expect(!descriptor.capabilities.nativeTimestamps)

        // Offline only: the live role rejects it with the existing role error.
        #expect(throws: ASRModelRoleError.notStreamingCapable(descriptor)) {
            _ = try loadLiveTranscriber(at: directory, liveCohereOptIn: false)
        }

        // The heads in the config alone are not enough: their CTC labels ship as
        // the alignment tokenizer.
        try #"{"model_type": "cohere_asr_v2", "alignment_head_config": {"word_timestamp_layer": 8}}"#.write(
            to: directory.appendingPathComponent("config.json"), atomically: true, encoding: .utf8
        )
        #expect(!(try ASRModelDescriptor.resolve(at: directory)).capabilities.nativeTimestamps)
        let alignment = directory.appendingPathComponent("alignment_tokenizer")
        try FileManager.default.createDirectory(at: alignment, withIntermediateDirectories: true)
        try "{}".write(to: alignment.appendingPathComponent("tokenizer.json"), atomically: true, encoding: .utf8)
        let timed = try ASRModelDescriptor.resolve(at: directory)
        #expect(timed.hasTimestampHead)
        #expect(timed.capabilities.nativeTimestamps)
    }

    /// A checkpoint that declares quantization is refused before any weight is read.
    @Test func quantizedConfigIsRejected() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try #"{"model_type": "cohere_asr_v2", "quantization": {"bits": 4}}"#.write(
            to: directory.appendingPathComponent("config.json"), atomically: true, encoding: .utf8
        )
        #expect(throws: CohereTranscribeError.quantizedConfig(directory)) {
            _ = try CohereTranscribeConfig.load(from: directory)
        }
    }

    /// The attention kernels keep the query and every simdgroup's partial output
    /// in threadgroup memory: a head too wide for it is refused at load, not at
    /// the first step.
    @Test func aHeadTooWideForTheAttentionThreadgroupIsUnsupported() {
        var config = CohereTranscribeConfig.Decoder()
        #expect(CohereDecoderKernels.supports(config, vocabulary: 16384))
        config.headDim = 256
        #expect(!CohereDecoderKernels.supports(config, vocabulary: 16384))
    }

    /// A shape the dense kernels run but the quantized ones do not loads dense
    /// instead of failing; an unknown bit width keeps the 8-bit default.
    @Test func aShapeOnlyTheDenseKernelsRunLoadsDense() {
        var config = CohereTranscribeConfig.Decoder()
        let eight = CohereDecoderQuantization(bits: 8)
        #expect(CohereDecoderQuantization.choice(environment: ["YUWP_COHERE_DECODER_BITS": "12"]) == eight)
        #expect(CohereDecoderQuantization.resolved(eight, for: config) == eight)
        config.hiddenSize = 768
        #expect(CohereDecoderKernels.supports(config, vocabulary: 16384))
        #expect(CohereDecoderQuantization.resolved(eight, for: config) == nil)
    }

    /// 4-bit products stay finite and accurate even when activations and norm
    /// weights are far above fp16 dot-product headroom (Finding 1 regression).
    @Test func fourBitKernelsStayFiniteOnLargeActivations() {
        let config = CohereTranscribeConfig.Decoder()
        let kernels = CohereDecoderKernels(config: config)
        let q4 = CohereDecoderQuantization(bits: 4)

        // 1) Normalized TG_CACHE argmax with norm_w = 156 and a large residual outlier.
        let rows = 64
        let cols = 1024
        var weights = [Float](repeating: 0, count: rows * cols)
        let winner = 17
        for row in 0 ..< rows {
            for col in 0 ..< cols {
                if row == winner {
                    weights[row * cols + col] = (col & 1) == 0 ? 0.25 : 1.0
                } else {
                    weights[row * cols + col] = (col & 1) == 0 ? -0.5 : 0.0
                }
            }
        }
        let denseHead = MLXArray(weights).reshaped(rows, cols).asType(.bfloat16)
        let q4Head = CohereDecoderMatrix(denseHead, quantization: q4)
        var xVals = [Float](repeating: 50.0, count: cols)
        xVals[1] = 5_000.0
        let x = MLXArray(xVals).asType(.bfloat16)
        let norm = CohereRMSNorm(weight: MLXArray([Float](repeating: 156.0, count: cols)).asType(.bfloat16), eps: 1e-5)
        let none = MLXArray.zeros([rows], dtype: .uint8)
        let picked = CohereDecoder.tokenID(kernels.argmaxToken(q4Head, x, norm: norm, suppressed: none).item(UInt32.self))
        #expect(picked == winner)
        // A suppressed row never wins, however large its logit.
        var mask = [UInt8](repeating: 0, count: rows)
        mask[winner] = 1
        let masked = kernels.argmaxToken(q4Head, x, norm: norm, suppressed: MLXArray(mask))
        #expect(CohereDecoder.tokenID(masked.item(UInt32.self)) != winner)

        // 2) Unnormalized TG_CACHE residualProduct with extreme activation magnitude.
        var bigX = [Float](repeating: 100.0, count: cols)
        bigX[1] = 10_000.0
        let bigXArray = MLXArray(bigX).asType(.bfloat16)
        let zeroRes = MLXArray.zeros([rows], dtype: .bfloat16)
        let tgOut = kernels.residualProduct(q4Head, bigXArray, residual: zeroRes).asType(.float32).asArray(Float.self)
        #expect(tgOut.allSatisfy { $0.isFinite })
        #expect(tgOut[winner] > 0)

        // 3) Uncached `down` (K = 3072) and multi-token `prefillQ4` stay in float32.
        let wideCols = 3072
        var wideWeights = [Float](repeating: 0, count: rows * wideCols)
        for row in 0 ..< rows {
            for col in 0 ..< wideCols {
                if row == winner {
                    wideWeights[row * wideCols + col] = (col & 1) == 0 ? 0.25 : 0.75
                } else {
                    wideWeights[row * wideCols + col] = (col & 1) == 0 ? -0.25 : 0.25
                }
            }
        }
        let q4Down = CohereDecoderMatrix(
            MLXArray(wideWeights).reshaped(rows, wideCols).asType(.bfloat16), quantization: q4)
        let wideX = MLXArray([Float](repeating: 5_000.0, count: wideCols)).asType(.bfloat16)
        let downOut = kernels.residualProduct(q4Down, wideX, residual: zeroRes).asType(.float32).asArray(Float.self)
        #expect(downOut.allSatisfy { $0.isFinite })
        #expect(downOut[winner] > downOut[0])

        let prefillIn = MLXArray([Float](repeating: 5_000.0, count: 3 * cols)).reshaped(1, 3, cols).asType(.bfloat16)
        let prefillOut = q4Head(prefillIn).asType(.float32).asArray(Float.self)
        #expect(prefillOut.allSatisfy { $0.isFinite })
    }

    /// Nano's shape comes from its config, not the 2B defaults: a 24-block
    /// encoder whose boundary head reads block 18, and a config naming a block
    /// the encoder lacks is refused instead of loading without word times.
    @Test func alignmentLayersComeFromTheConfig() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        func write(boundaryLayer: Int) throws {
            try """
            {"model_type": "cohere_asr_v2",
             "encoder_config": {"hidden_size": 768, "num_hidden_layers": 24, "intermediate_size": 2304},
             "decoder_config": {"num_hidden_layers": 4, "encoder_hidden_size": 768},
             "alignment_head_config": {"word_timestamp_layer": 8, "word_boundary_layer": \(boundaryLayer)}}
            """.write(to: directory.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        }
        try write(boundaryLayer: 18)
        let config = try CohereTranscribeConfig.load(from: directory)
        #expect(config.encoder.layers == 24)
        #expect(config.encoder.hiddenSize == 768)
        #expect(config.encoder.headDim == 96)
        #expect(config.decoder.layers == 4)
        #expect(config.alignmentHead?.wordTimestampLayer == 8)
        #expect(config.alignmentHead?.wordBoundaryLayer == 18)

        try write(boundaryLayer: 24)
        #expect(throws: CohereTranscribeError.alignmentLayerOutOfRange(layer: 24, encoderLayers: 24)) {
            _ = try CohereTranscribeConfig.load(from: directory)
        }
    }

    /// The boundary head runs exact GELU, the official default; a config naming
    /// another activation is refused instead of timing words with the wrong one.
    @Test func alignmentHeadActivationComesFromTheConfig() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        func write(activation: String?) throws {
            let field = activation.map { ", \"hidden_act\": \"\($0)\"" } ?? ""
            try """
            {"model_type": "cohere_asr_v2", "alignment_head_config": {"word_timestamp_layer": 8\(field)}}
            """.write(to: directory.appendingPathComponent("config.json"), atomically: true, encoding: .utf8)
        }
        try write(activation: nil)
        #expect(try CohereTranscribeConfig.load(from: directory).alignmentHead != nil)
        try write(activation: "gelu")
        #expect(try CohereTranscribeConfig.load(from: directory).alignmentHead != nil)
        try write(activation: "gelu_new")
        #expect(throws: CohereTranscribeError.unsupportedAlignmentActivation("gelu_new")) {
            _ = try CohereTranscribeConfig.load(from: directory)
        }
    }

    /// The prompt's ids come from the checkpoint's own tokenizer; this needs
    /// `tokenizer.json`, not the snapshot's weights.
    @Test(.enabled(if: !CohereCheckpoint.withTokenizer.isEmpty), arguments: CohereCheckpoint.withTokenizer)
    func promptTokenIDsMatchTheCheckpoint(_ checkpoint: CohereCheckpoint) throws {
        let tokenizer = try ASRTokenizerLoader.load(
            from: try #require(
                checkpoint.root, "the official snapshot's tokenizer.json is not downloaded"
            )
        )
        func id(_ token: String) -> Int? { tokenizer.convertTokenToId(token) }

        #expect(id("▁") == 13_764)
        #expect(id("<|startofcontext|>") == 7)
        #expect(id("<|startoftranscript|>") == 4)
        #expect(id("<|pnc|>") == 5)
        #expect(id("<|verbatim|>") == 221)
        #expect(id("<|unklang|>") == 21)
        for (language, expected) in [
            ("ar", 28), ("de", 76), ("el", 77), ("en", 62), ("es", 169), ("fr", 69), ("it", 97),
            ("ja", 98), ("ko", 110), ("nl", 60), ("pl", 148), ("pt", 149), ("vi", 194), ("zh", 50),
        ] {
            #expect(id("<|\(language)|>") == expected, "language token \(language)")
        }
    }

    // MARK: - Synthetic checkpoints and rejection paths

    /// A checkpoint directory of in-memory tensors (PyTorch layout).
    static func syntheticDirectory(_ tensors: [String: MLXArray]) throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try MLX.save(arrays: tensors, url: directory.appendingPathComponent("model.safetensors"))
        return directory
    }

    /// A one-layer encoder small enough to build from synthetic tensors: two
    /// stride-2 subsampling stages (mel 2 -> 1), hidden 8, 2 heads of width 4.
    static var tinyEncoderConfig: CohereTranscribeConfig.Encoder {
        var config = CohereTranscribeConfig.Encoder()
        config.hiddenSize = 8
        config.layers = 1
        config.heads = 2
        config.headDim = 4
        config.intermediateSize = 16
        config.convKernelSize = 3
        config.subsamplingFactor = 4
        config.subsamplingConvChannels = 4
        config.subsamplingConvKernelSize = 3
        config.subsamplingConvStride = 2
        config.melBins = 2
        return config
    }

    /// Every tensor `CohereEncoder` reads, in PyTorch layout, filled with zeros.
    static func tinyEncoderTensors(dtype: DType = .float32, omitting: String? = nil) -> [String: MLXArray] {
        var tensors: [String: MLXArray] = [:]
        func add(_ name: String, _ shape: [Int]) {
            guard name != omitting else { return }
            tensors[name] = MLXArray.zeros(shape, dtype: dtype)
        }
        // Subsampler: pointwise, depthwise, pointwise, then the linear into hidden 8.
        add("encoder.pre_encode.conv.0.weight", [4, 1, 3, 3])
        add("encoder.pre_encode.conv.0.bias", [4])
        add("encoder.pre_encode.conv.2.weight", [4, 1, 3, 3])
        add("encoder.pre_encode.conv.2.bias", [4])
        add("encoder.pre_encode.conv.3.weight", [4, 4, 1, 1])
        add("encoder.pre_encode.conv.3.bias", [4])
        add("encoder.pre_encode.out.weight", [8, 4])
        add("encoder.pre_encode.out.bias", [8])
        for feedForward in ["feed_forward1", "feed_forward2"] {
            let prefix = "encoder.layers.0.\(feedForward)"
            add("\(prefix).gate_proj.weight", [16, 8])
            add("\(prefix).gate_proj.bias", [16])
            add("\(prefix).up_proj.weight", [16, 8])
            add("\(prefix).up_proj.bias", [16])
            add("\(prefix).down_proj.weight", [8, 16])
            add("\(prefix).down_proj.bias", [8])
        }
        for projection in ["linear_q", "linear_k", "linear_v"] {
            add("encoder.layers.0.self_attn.\(projection).weight", [8, 8])
        }
        add("encoder.layers.0.self_attn.linear_out.weight", [8, 8])
        add("encoder.layers.0.self_attn.linear_out.bias", [8])
        add("encoder.layers.0.self_attn.q_norm.weight", [4])
        add("encoder.layers.0.self_attn.k_norm.weight", [4])
        add("encoder.layers.0.conv.pointwise_conv1.weight", [16, 8, 1])
        add("encoder.layers.0.conv.pointwise_conv1.bias", [16])
        add("encoder.layers.0.conv.depthwise_conv.weight", [8, 1, 3])
        add("encoder.layers.0.conv.depthwise_conv.bias", [8])
        add("encoder.layers.0.conv.pointwise_conv2.weight", [8, 8, 1])
        add("encoder.layers.0.conv.pointwise_conv2.bias", [8])
        for norm in ["weight", "bias", "running_mean", "running_var"] {
            add("encoder.layers.0.conv.batch_norm.\(norm)", [8])
        }
        for norm in ["norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2"] {
            add("encoder.layers.0.\(norm).weight", [8])
        }
        add("encoder.final_norm.weight", [8])
        return tensors
    }

    /// Every language name Cohere's processor documents resolves to its code;
    /// `Greek` used to fall through to `<|unklang|>`.
    @Test func everyCohereLanguageNameResolvesToItsCode() {
        let names = [
            ("Arabic", "ar"), ("German", "de"), ("Greek", "el"), ("English", "en"),
            ("Spanish", "es"), ("French", "fr"), ("Italian", "it"), ("Japanese", "ja"),
            ("Korean", "ko"), ("Dutch", "nl"), ("Polish", "pl"), ("Portuguese", "pt"),
            ("Vietnamese", "vi"), ("Chinese", "zh"),
        ]
        for (name, code) in names {
            #expect(normalizeLanguageCode(name) == code, "normalizeLanguageCode(\(name))")
            #expect(CohereTranscriber.promptLanguage(name) == code, "promptLanguage(\(name))")
        }
    }

    /// `save_pretrained()` writes `"quantization_config": null` (and the official
    /// snapshot writes both keys as null); that is not a quantized checkpoint.
    @Test func nullQuantizationKeysAreNotQuantized() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        for json in [
            #"{"model_type": "cohere_asr_v2", "quantization": null, "quantization_config": null}"#,
            #"{"model_type": "cohere_asr_v2", "quantization_config": null}"#,
            #"{"model_type": "cohere_asr_v2", "quantization": null}"#,
        ] {
            try json.write(
                to: directory.appendingPathComponent("config.json"), atomically: true, encoding: .utf8
            )
            let config = try CohereTranscribeConfig.load(from: directory)
            #expect(config.encoder.hiddenSize == 1280)
        }
    }

    /// Any read tensor must be a float MLX can run; a packed integer tensor is
    /// refused with the tensor's name.
    @Test func unsupportedWeightTypeIsRejected() throws {
        let directory = try Self.syntheticDirectory([
            "packed.weight": MLXArray.zeros([4, 4], dtype: .int32),
        ])
        defer { try? FileManager.default.removeItem(at: directory) }
        let weights = try CohereWeights(directory: directory, alignmentHeads: false)
        _ = weights.optional("packed.weight")
        #expect(throws: CohereTranscribeError.unsupportedWeightType(key: "packed.weight", type: "int32")) {
            try weights.validate()
        }
    }

    /// A tensor the graph never reads is an error, so a renamed checkpoint cannot
    /// silently lose a weight.
    @Test func unusedWeightsAreRejected() throws {
        let directory = try Self.syntheticDirectory([
            "used.weight": MLXArray.zeros([2, 2], dtype: .float32),
            "leftover.weight": MLXArray.zeros([2, 2], dtype: .float32),
        ])
        defer { try? FileManager.default.removeItem(at: directory) }
        let weights = try CohereWeights(directory: directory, alignmentHeads: false)
        _ = weights.optional("used.weight")
        #expect(throws: CohereTranscribeError.unusedWeights(["leftover.weight"])) {
            try weights.validate()
        }
    }

    /// A module the config says has a bias must find it.
    @Test func missingDeclaredBiasIsRejected() throws {
        let directory = try Self.syntheticDirectory(
            Self.tinyEncoderTensors(omitting: "encoder.layers.0.self_attn.linear_out.bias")
        )
        defer { try? FileManager.default.removeItem(at: directory) }
        let weights = try CohereWeights(directory: directory, alignmentHeads: false)
        #expect(throws: CohereTranscribeError.missingWeight("encoder.layers.0.self_attn.linear_out.bias")) {
            _ = try CohereEncoder(config: Self.tinyEncoderConfig, weights: weights)
        }
    }

    /// The encoder runs in the checkpoint's dtype: f16 weights used to be promoted
    /// to f32 by the front end's fixed bf16 cast, and f32 weights truncated to bf16.
    @Test func encoderUsesTheCheckpointWeightDType() throws {
        for dtype in [DType.float32, .float16, .bfloat16] {
            let directory = try Self.syntheticDirectory(Self.tinyEncoderTensors(dtype: dtype))
            defer { try? FileManager.default.removeItem(at: directory) }
            let weights = try CohereWeights(directory: directory, alignmentHeads: false)
            let encoder = try CohereEncoder(config: Self.tinyEncoderConfig, weights: weights)
            #expect(encoder.weightDType == dtype)

            let features = MLXArray.zeros([5, 2], dtype: .float32)
            let (hidden, _) = encoder(features.asType(encoder.weightDType), validFrames: 5)
            #expect(hidden.dtype == dtype, "encoder output for \(dtype) weights")
        }
    }

    // MARK: - Transcripts (official snapshot)

    /// Every test clip of the snapshot against the checkpoint's published
    /// transcript (fp32, dithered). Where the two differ, this port's bf16,
    /// no-dither decode must be the reference's bf16, no-dither decode (the
    /// word-timestamp fixture's `text`); `textDivergences` names the clips whose
    /// decode is neither, with what it says instead.
    @Test(.enabled(if: !CohereCheckpoint.available.isEmpty), arguments: CohereCheckpoint.available)
    func snapshotCheckpointMatchesThePublishedSamples(_ checkpoint: CohereCheckpoint) throws {
        let transcriber = try checkpoint.loadTranscriber()
        let clips = checkpoint.wordTimestampClips
        #expect(clips.count == 28)
        var published = 0
        var reference = 0
        for clip in clips {
            let id = try #require(clip["id"] as? String)
            let language = try #require(clip["language"] as? String)
            let sample = try #require(checkpoint.publishedSample(id), "tests/samples.json has no \(id)")
            let outputs = try #require(sample["outputs"] as? [String: Any])
            let verbatim = try #require(outputs["verbatim"] as? [String: Any])
            let promptIDs = (verbatim["decoder_prompt_ids"] as? [NSNumber])?.map(\.intValue)
            let transcript = verbatim["transcript"] as? String
            let audioName = try #require((clip["audio"] as? String)?.replacingOccurrences(of: "audio/", with: ""))
            let audio = try loadAudioFile(try #require(checkpoint.audio(audioName), "missing test audio \(audioName)"))

            #expect(transcriber.promptTokenIDs(language: language) == promptIDs, "\(id) prompt ids")
            let text = try transcriber.transcribe(audio: audio, request: BatchASRRequest(language: language)).text
            if text == transcript {
                published += 1
            } else if text == clip["text"] as? String {
                reference += 1
            } else {
                #expect(
                    checkpoint.textDivergences[id].map { text.contains($0) } == true,
                    "\(checkpoint.name) \(id): \(text)"
                )
            }
        }
        print("[cohere-parity] \(checkpoint.name) decoded text: \(published) published, \(reference) bf16 reference, "
            + "\(clips.count - published - reference) named divergences of \(clips.count) clips")

        // The tasks the family cannot serve raise the shared typed errors.
        let audio = try loadAudioFile(try #require(checkpoint.audio("en_us-1671__row_000110.wav")))
        for task in [BatchASRTask.speakerLabels, .translate(to: "fr")] {
            #expect(throws: BatchASRError.unsupportedTask(family: .cohereTranscribe2)) {
                _ = try transcriber.transcribe(audio: audio, request: BatchASRRequest(task: task))
            }
        }
        #expect(throws: BatchASRError.unsupportedTask(family: .cohereTranscribe2)) {
            _ = try transcriber.timedTranscription(
                audio: audio, request: BatchASRRequest(task: .speakerLabels), transcript: nil
            )
        }
    }

    /// Yuwp's native word times against the official `align_word_timestamps` on
    /// every clip of the snapshot's tests (`Tests/fixtures/cohere/word_timestamps*.json`,
    /// bf16 checkpoint with fp32 heads, dither off). Each clip aligns the
    /// reference's transcript, so the word lists must be identical; at least 99%
    /// of the 10 ms boundaries and of the CTC-only boundaries must be within 10 ms.
    @Test(.enabled(if: !CohereCheckpoint.available.isEmpty), arguments: CohereCheckpoint.available)
    func nativeWordTimesMatchTheOfficialAlignment(_ checkpoint: CohereCheckpoint) throws {
        let directory = try #require(checkpoint.weights)
        let descriptor = try ASRModelDescriptor.resolve(at: directory)
        #expect(descriptor.capabilities.nativeTimestamps)
        let transcriber = try CohereTranscriber.load(descriptor)
        let clips = checkpoint.wordTimestampClips
        #expect(clips.count == 28)

        var placed: [String: [Double]] = [:]
        var ctc: [String: [Double]] = [:]
        for clip in clips {
            let id = try #require(clip["id"] as? String)
            let language = try #require(clip["language"] as? String)
            let text = try #require(clip["text"] as? String)
            let audioName = try #require((clip["audio"] as? String)?.replacingOccurrences(of: "audio/", with: ""))
            let words = try #require(clip["words"] as? [[Any]])
            let ctcTimes = try #require(clip["ctc"] as? [[NSNumber]])
            let audio = try loadAudioFile(try #require(Self.audio(audioName), "missing test audio \(audioName)"))

            let (_, timings, _) = try transcriber.wordTimings(
                audio: audio, request: BatchASRRequest(language: language), transcript: text
            )
            let ours = timings.flatMap(\.words)
            let oursCTC = timings.flatMap(\.ctcWords)
            #expect(ours.map(\.text) == words.compactMap { $0.first as? String }, "\(id) words")
            #expect(timings.compactMap(\.error).isEmpty == (clip["alignment_error"] is NSNull), "\(id) error")
            for (word, reference) in zip(ours, words) {
                let start = (reference[1] as? NSNumber)?.doubleValue ?? .nan
                let end = (reference[2] as? NSNumber)?.doubleValue ?? .nan
                placed[language, default: []] += [abs(word.start - start), abs(word.end - end)]
                if max(abs(word.start - start), abs(word.end - end)) > 0.010 + 1e-9 {
                    print("[cohere-parity] \(checkpoint.name) \(id) '\(word.text)' ours \(word.start)-\(word.end) official \(start)-\(end)")
                }
            }
            for (word, reference) in zip(oursCTC, ctcTimes) {
                ctc[language, default: []] += [
                    abs(word.start - reference[0].doubleValue), abs(word.end - reference[1].doubleValue),
                ]
            }
        }

        for (name, deltas) in [("10 ms", placed), ("CTC", ctc)] {
            let all = deltas.values.flatMap { $0 }
            #expect(!all.isEmpty)
            let within = all.filter { $0 <= 0.010 + 1e-9 }.count
            #expect(
                Double(within) >= 0.99 * Double(all.count),
                "\(checkpoint.name) \(name): \(within) of \(all.count) within 10 ms"
            )
            print("[cohere-parity] \(checkpoint.name) \(name) all \(within) of \(all.count) within 10 ms")
            for (language, values) in deltas.sorted(by: { $0.key < $1.key }) {
                let sorted = values.sorted()
                let exact = values.filter { $0 < 1e-9 }.count
                let close = values.filter { $0 <= 0.010 + 1e-9 }.count
                let p99 = sorted[min(sorted.count - 1, Int((Double(sorted.count) * 0.99).rounded(.up)) - 1)]
                print(String(
                    format: "[cohere-parity] %@ %@ %@ boundaries %d exact %.1f%% within 10 ms %.1f%% p99 %.0f ms max %.0f ms",
                    checkpoint.name, name, language, values.count, 100 * Double(exact) / Double(values.count),
                    100 * Double(close) / Double(values.count), p99 * 1000,
                    (sorted.last ?? 0) * 1000
                ))
            }
        }
    }

    /// Native timing on a transcript the model decodes itself: the result's text
    /// is the plain transcription's, and the words cover it in order inside the audio.
    @Test(.enabled(if: !CohereCheckpoint.available.isEmpty), arguments: CohereCheckpoint.available)
    func nativeTimingDecodesWhenNoTranscriptIsGiven(_ checkpoint: CohereCheckpoint) throws {
        let transcriber = try checkpoint.loadTranscriber()
        let audio = try loadAudioFile(try #require(checkpoint.audio("en_us-1671__row_000110.wav")))
        let request = BatchASRRequest(language: "en")
        let timed = try transcriber.timedTranscription(audio: audio, request: request, transcript: nil)
        #expect(timed.result.text == (try transcriber.transcribe(audio: audio, request: request)).text)
        #expect(timed.items.map(\.text).joined(separator: " ") == timed.result.text)
        let duration = Double(audio.count) / 16_000
        #expect(zip(timed.items, timed.items.dropFirst()).allSatisfy { $0.endTime <= $1.startTime })
        #expect(timed.items.allSatisfy { 0 <= $0.startTime && $0.startTime < $0.endTime && $0.endTime <= duration })
    }

    /// The official snapshot against the reference implementation's no-dither
    /// artifacts (log-mel, encoder hidden state, token ids and text).
    @Test(.enabled(if: !CohereCheckpoint.withParity.isEmpty), arguments: CohereCheckpoint.withParity)
    func snapshotCheckpointMatchesTheReferenceArtifacts(_ checkpoint: CohereCheckpoint) throws {
        let transcriber = try checkpoint.loadTranscriber()
        let parity = try #require(checkpoint.parity, "set \(checkpoint.parityVariable) to the reference artifacts")

        for (clipDirectory, clip, language) in Self.parityClips {
            let root = parity.appendingPathComponent(clipDirectory)
            let tokens = Self.json(root.appendingPathComponent("token_ids_nodither.json"))
            let audio = try loadAudioFile(try #require(Self.audio(clip), "missing test audio \(clip)"))

            // Normalized log-mel: the front end is exact up to float32 rounding.
            let (features, validFrames) = CohereAudioFrontEnd().features(audio)
            let referenceFeatures = Self.npy(root.appendingPathComponent("features_nodither.npy"))
            #expect(features.shape == referenceFeatures.shape, "\(clip) feature shape")
            let featureDiff = Self.diff(features.asArray(Float.self), referenceFeatures.values)
            #expect(featureDiff.max < 1e-3, "\(clip) log-mel max-abs-diff \(featureDiff.max)")

            // Encoder hidden state: bf16 weights drift from the fp32 reference
            // (limits per checkpoint and clip, `encoderDriftLimits`).
            let (hidden, encodedFrames) = transcriber.encode(audio)
            let referenceHidden = Self.npy(root.appendingPathComponent("encoder_hidden_nodither.npy"))
            #expect(hidden.shape.dropFirst().elementsEqual(referenceHidden.shape), "\(clip) hidden shape")
            let hiddenDiff = Self.diff(hidden.asArray(Float.self), referenceHidden.values)
            let relative = hiddenDiff.rms / max(referenceHidden.values.valuesRMS, 1e-6)
            let limit = checkpoint.encoderDriftLimits[clip] ?? (max: 0, relativeRMS: 0)
            print("[cohere-parity] \(checkpoint.name) \(clip) hidden max-abs \(hiddenDiff.max) relative rms \(relative)")
            #expect(hiddenDiff.max < limit.max, "\(checkpoint.name) \(clip) hidden max-abs-diff \(hiddenDiff.max)")
            #expect(relative < limit.relativeRMS, "\(checkpoint.name) \(clip) hidden relative rms \(relative)")

            // Greedy ids after the prompt, and the text, are the reference's.
            let prompt = (tokens["prompt_ids"] as? [NSNumber])?.map(\.intValue) ?? []
            let referenceGenerated = (tokens["generated_ids"] as? [NSNumber])?.map(\.intValue) ?? []
            let generated = try transcriber.transcribeTokens(audio: audio, language: language, maxNewTokens: nil)
            #expect(transcriber.promptTokenIDs(language: language) == prompt, "\(clip) prompt ids")
            let referenceText = (try? String(
                contentsOf: root.appendingPathComponent("text_nodither.txt"), encoding: .utf8
            ))?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            let result = try transcriber.transcribe(audio: audio, request: BatchASRRequest(language: language))
            if checkpoint.fp32TokenClips.contains(clip) {
                #expect(generated + [3] == referenceGenerated, "\(checkpoint.name) \(clip) token ids")
                #expect(result.text == referenceText, "\(checkpoint.name) \(clip) text")
            } else {
                // One flipped token, never a different transcript.
                #expect(abs(generated.count + 1 - referenceGenerated.count) <= 1, "\(checkpoint.name) \(clip) length")
                #expect(
                    Self.editDistance(generated.map(String.init), referenceGenerated.dropLast().map(String.init)) <= 1,
                    "\(checkpoint.name) \(clip) token ids"
                )
            }
            #expect(encodedFrames > 0)
            #expect(validFrames == audio.count / CohereAudioFrontEnd.hopLength, "\(clip) valid frames")
        }
    }

    // MARK: - Live path (bounded window, batch stop pass)

    /// The live decode builds its prompt through the same normalization as the
    /// batch pass, so a language name or a regional code reaches its token
    /// instead of `<|unklang|>`.
    @Test(.enabled(if: !CohereCheckpoint.available.isEmpty), arguments: CohereCheckpoint.available)
    func liveDecodeNormalizesTheLanguageHint(_ checkpoint: CohereCheckpoint) throws {
        let transcriber = try checkpoint.loadTranscriber()
        let audio = try loadAudioFile(try #require(checkpoint.audio("en_us-1671__row_000110.wav")))
        for (name, code) in [("Chinese", "zh"), ("ja-JP", "ja"), ("EN", "en")] {
            #expect(
                transcriber.promptTokenIDs(language: name) == transcriber.promptTokenIDs(language: code),
                "\(name) prompt differs from \(code)"
            )
        }
        // The decode itself, not only the prompt helper: a name and its code are
        // the same run.
        let (hidden, frames) = transcriber.encode(audio)
        let named = transcriber.decodeTokens(
            hidden: hidden, encodedFrames: frames, language: "Chinese", maxNewTokens: 8
        ).tokens
        let coded = transcriber.decodeTokens(
            hidden: hidden, encodedFrames: frames, language: "zh", maxNewTokens: 8
        ).tokens
        #expect(named == coded, "the live decode ignored the language name")
    }

    /// Suppressing a script keeps it out of the greedy decode; suppressing nothing is
    /// the unchanged decode.
    @Test(.enabled(if: !CohereCheckpoint.available.isEmpty), arguments: CohereCheckpoint.available)
    func suppressedScriptsNeverReachTheTranscript(_ checkpoint: CohereCheckpoint) throws {
        let transcriber = try checkpoint.loadTranscriber()
        let request = BatchASRRequest()
        for (clip, scripts, script) in [
            ("ja_jp-1744__row_000641.wav", CohereSuppressedScripts.kana, CohereSuppressedScripts.isKana),
            ("ko_kr-1670__row_000138.wav", CohereSuppressedScripts.hangul, CohereSuppressedScripts.isHangul),
        ] {
            let audio = try loadAudioFile(try #require(checkpoint.audio(clip)))
            let plain = try transcriber.transcribe(audio: audio, request: request).text
            #expect(plain.contains(where: script), "\(checkpoint.name) \(clip): \(plain)")
            #expect(try transcriber.transcribe(audio: audio, request: request, suppressing: []).text == plain)
            let suppressed = try transcriber.transcribe(audio: audio, request: request, suppressing: scripts).text
            #expect(!suppressed.isEmpty)
            #expect(!suppressed.contains(where: script), "\(checkpoint.name) \(clip): \(suppressed)")
        }
    }

    @Test func suppressedScriptsFollowTheAllowedLanguages() {
        #expect(CohereSuppressedScripts(allowing: []) == [])
        #expect(CohereSuppressedScripts(allowing: ["en", "zh"]) == [.kana, .hangul])
        #expect(CohereSuppressedScripts(allowing: ["zh", "Japanese"]) == [.hangul])
        #expect(CohereSuppressedScripts(allowing: ["ko-KR"]) == [.kana])
        #expect(CohereSuppressedScripts(allowing: ["zh", "ja", "ko"]) == [])
        let both: CohereSuppressedScripts = [.kana, .hangul]
        #expect(both.suppresses("です"))
        #expect(both.suppresses("▁カ"))
        #expect(both.suppresses("한국"))
        #expect(!both.suppresses("中文"))
        #expect(!both.suppresses("▁hello"))
        #expect(!both.suppresses("<0xE3>"))
        #expect(!CohereSuppressedScripts.hangul.suppresses("です"))
    }

    /// Public 11 s speech clip; the README's live numbers use it too.
    static let jfk = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()
        .appendingPathComponent("fixtures/jfk.wav")

    /// The stop pass is the batch role's full-audio decode. A distinct batch
    /// model must be the one that runs it, and with none the live transcript
    /// stands (`--disable-batch-retranscribe`). After the stop pass the segments
    /// describe the final transcript, as every other family's session does.
    @Test(.enabled(if: !CohereCheckpoint.available.isEmpty), arguments: CohereCheckpoint.available)
    func liveStopPassRunsOnTheBatchRoleOnly(_ checkpoint: CohereCheckpoint) throws {
        let transcriber = try checkpoint.loadTranscriber()
        let audio = try loadAudioFile(Self.jfk)
        let batch = MockBatchTranscriber(name: "batch", text: "batch text")
        func session(_ batchTranscriber: (any BatchASRTranscriber)?) -> any LiveTranscriptionSession {
            transcriber.makeLiveSession(
                config: StreamConfig(chunkSec: CohereLiveConfig().stepSec), language: "en",
                vocabularyHints: [], systemContext: nil, batchTranscriber: batchTranscriber
            )
        }

        let withBatch = session(batch)
        #expect(withBatch.finishOnStop(pendingAudio: audio, speechHint: nil).text == "batch text")
        #expect(batch.passes == [audio.count])
        #expect(withBatch.committedSegmentText() == "batch text")
        #expect(withBatch.activeSegmentText().isEmpty)
        #expect(withBatch.finalText() == "batch text")

        // No live step ran, so only a batch pass could produce text: it is skipped.
        #expect(session(nil).finishOnStop(pendingAudio: audio, speechHint: nil).text.isEmpty)
        #expect(batch.passes.count == 1)
    }

    /// A separate final pass model that returns nothing leaves the live transcript,
    /// through the server's stop as a dictation runs it.
    @Test(.enabled(if: !CohereCheckpoint.available.isEmpty), arguments: CohereCheckpoint.available)
    func emptySeparateFinalPassLeavesTheLiveTranscript(_ checkpoint: CohereCheckpoint) throws {
        let manager = StreamingSessionManager(
            transcriber: try checkpoint.loadTranscriber(),
            batchTranscriber: MockBatchTranscriber(name: "final", text: " ")
        )
        let sid = manager.create(language: "en").sessionID
        let live = try #require(manager.feed(sid, pcmData: try Self.jfkPCM())?["text"] as? String)
        #expect(!live.isEmpty)
        let stopped = try #require(manager.stop(sid))
        #expect(stopped["text"] as? String == live)
        #expect(stopped["batch_model"] == nil)
    }

    /// A separate final pass model runs only on a take with speech, and its text
    /// loses R2T2's language header before it replaces the live transcript.
    @Test(.enabled(if: !CohereCheckpoint.available.isEmpty), arguments: CohereCheckpoint.available)
    func aSeparateFinalPassNeedsSpeechAndDropsItsMeta(_ checkpoint: CohereCheckpoint) throws {
        let final = MockBatchTranscriber(name: "final", text: "language English<asr_text>And so, my fellow Americans.")
        let manager = StreamingSessionManager(transcriber: try checkpoint.loadTranscriber(), batchTranscriber: final)

        let silent = manager.create(language: "en").sessionID
        _ = manager.feed(silent, pcmData: Data(count: 3 * ASRAudio.sampleRate * 2))
        #expect(try #require(manager.stop(silent))["text"] as? String == "")
        #expect(final.passes.isEmpty)

        let spoken = manager.create(language: "en").sessionID
        _ = manager.feed(spoken, pcmData: try Self.jfkPCM())
        #expect(try #require(manager.stop(spoken))["text"] as? String == "And so, my fellow Americans.")
        #expect(final.passes.count == 1)
    }

    /// `jfk.wav` as the s16le PCM a dictation feeds.
    static func jfkPCM() throws -> Data {
        try loadAudioFile(jfk).reduce(into: Data()) { data, sample in
            withUnsafeBytes(of: Int16(max(-1, min(1, sample)) * 32_767).littleEndian) { data.append(contentsOf: $0) }
        }
    }

    /// Unhinted Japanese is the case that says the session has to agree on
    /// characters: Japanese prose is mostly kana, no words are separated, and a
    /// word-mode session commits nothing for the whole clip.
    @Test(.enabled(if: !CohereCheckpoint.available.isEmpty), arguments: CohereCheckpoint.available)
    func unhintedJapaneseCommitsCharacters(_ checkpoint: CohereCheckpoint) throws {
        let transcriber = try checkpoint.loadTranscriber()
        let url = try #require(checkpoint.audio("ja_jp-1744__row_000641.wav"), "missing ja_jp test audio")
        let audio = Array(try loadAudioFile(url).prefix(16_000 * 6))
        let session = CohereStreamingSession(transcriber: transcriber, language: nil)
        let step = Int(CohereLiveConfig().stepSec * 16_000)
        var offset = 0
        while offset < audio.count {
            let end = min(offset + step, audio.count)
            _ = session.processChunk(
                Array(audio[offset ..< end]),
                speechHint: SpeechActivityHint(hasSpeech: true, speechDurationSec: CohereLiveConfig().stepSec)
            )
            offset = end
        }

        let committed = session.committedSegmentText()
        #expect(!committed.isEmpty, "unhinted Japanese committed nothing")
        #expect(session.finalText().contains(where: { $0.unicodeScalars.contains { (0x3040 ... 0x30FF).contains($0.value) } }),
                "the live transcript holds no kana: \"\(session.finalText())\"")
        #expect(session.activeSegmentText().isEmpty || session.finalText().hasPrefix(committed))
    }

    /// A pause after speech adds no text, so the boundary stops moving and the
    /// window reaches the cap. The window must still stay inside it: a 10 s
    /// window alone is 166 ms, over the 160 ms cadence, and past ~35 s it no
    /// longer fits one Cohere chunk. Once the window holds no speech the session
    /// skips the decode entirely, so a pause costs no GPU pass at all.
    @Test(.enabled(if: !CohereCheckpoint.available.isEmpty), arguments: CohereCheckpoint.available)
    func longPauseKeepsTheWindowInsideTheCap(_ checkpoint: CohereCheckpoint) throws {
        let config = CohereLiveConfig()
        let transcriber = try checkpoint.loadTranscriber()
        let session = CohereStreamingSession(transcriber: transcriber, config: config, language: "en")
        let step = Int(config.stepSec * 16_000)
        let cap = Int(config.windowSec * 16_000)
        var largestWindow = 0

        func feed(_ samples: [Float], speechHint: SpeechActivityHint?) {
            var offset = 0
            while offset < samples.count {
                let end = min(offset + step, samples.count)
                _ = session.processChunk(Array(samples[offset ..< end]), speechHint: speechHint)
                largestWindow = max(largestWindow, session.decodedWindowSamples)
                offset = end
            }
        }

        feed(try loadAudioFile(Self.jfk), speechHint: SpeechActivityHint(hasSpeech: true, speechDurationSec: 0.16))
        let committed = session.committedSegmentText()
        let text = session.finalText()
        let decodedBeforeThePause = session.decodeCount
        #expect(!committed.isEmpty, "a live pass over jfk.wav commits words")
        #expect(!session.activeSegmentText().isEmpty, "the last word is held back before the pause")

        // Five seconds of pause: twice the cap, with nothing new to commit. Only
        // the first steps still hold the clip's last speech in their window; once
        // it has aged out, a step is decoding nothing at all.
        feed([Float](repeating: 0, count: step * 31), speechHint: nil)
        let duringPause = session.decodeCount - decodedBeforeThePause
        // A held-back word from the last committing decode is real text: nothing
        // follows to confirm it, so the cap commits it before the re-based window
        // would cut its audio, and the pause adds nothing else.
        #expect(session.finalText() == text, "a pause changed the text")
        #expect(session.committedSegmentText() == text, "the held word was not committed")
        #expect(largestWindow <= cap, "a step decoded \(largestWindow) samples, cap is \(cap)")
        #expect(duringPause <= 8, "a five-second pause ran \(duringPause) decodes, not 31")
        // The silent window after it changes nothing at all.
        let afterPause = session.decodeCount
        feed([Float](repeating: 0, count: step * 6), speechHint: nil)
        #expect(session.decodeCount == afterPause, "a silent window ran a decode")
        #expect(session.finalText() == text, "a silent window changed the text")
    }

    /// The live transcript before the stop pass keeps every word the batch pass
    /// hears: a boundary placed past audio that is not committed yet drops the
    /// words there ("Americans,", "ask what you" with the unit-count estimate),
    /// and one placed before committed text re-commits it. Each committed word
    /// carries its time on the session clock, in order.
    @Test(.enabled(if: !CohereCheckpoint.available.isEmpty), arguments: CohereCheckpoint.available)
    func liveBoundaryKeepsEveryWordOfJFK(_ checkpoint: CohereCheckpoint) throws {
        let transcriber = try checkpoint.loadTranscriber()
        let audio = try loadAudioFile(Self.jfk)
        let config = CohereLiveConfig()
        let session = CohereStreamingSession(transcriber: transcriber, config: config, language: "en")
        let step = Int(config.stepSec * 16_000)
        var offset = 0
        while offset < audio.count {
            let end = min(offset + step, audio.count)
            _ = session.processChunk(
                Array(audio[offset ..< end]),
                speechHint: SpeechActivityHint(hasSpeech: true, speechDurationSec: config.stepSec)
            )
            offset = end
        }

        func words(_ text: String) -> [String] {
            CohereTextAgreement.normalized(CohereTextAgreement.units(text, characterMode: false))
                .filter { !$0.isEmpty }
        }
        let batch = try transcriber.transcribe(audio: audio, request: BatchASRRequest(language: "en")).text
        let edits = Self.editDistance(words(session.finalText()), words(batch))
        #expect(edits <= checkpoint.liveJFK.wordEdits, "\(edits) word edits, live: \(session.finalText())")

        let timed = session.committedWords
        #expect(words(timed.map(\.word).joined(separator: " ")) == words(session.committedSegmentText()))
        let duration = Double(audio.count) / 16_000
        #expect(timed.allSatisfy { $0.start <= $0.end && $0.end <= duration })
        #expect(zip(timed, timed.dropFirst()).allSatisfy { $0.start < $1.start }, "\(timed)")
        #expect(
            zip(timed, timed.dropFirst()).allSatisfy { $0.end <= $1.start + checkpoint.liveJFK.overlap + 1e-9 },
            "\(timed)"
        )
    }

    /// Word-level Levenshtein distance.
    static func editDistance(_ a: [String], _ b: [String]) -> Int {
        var previous = Array(0 ... b.count)
        for (i, left) in a.enumerated() {
            var current = [i + 1]
            for (j, right) in b.enumerated() {
                current.append(Swift.min(previous[j + 1] + 1, current[j] + 1, previous[j] + (left == right ? 0 : 1)))
            }
            previous = current
        }
        return previous[b.count]
    }

    private static func diff(_ ours: [Float], _ reference: [Float]) -> (max: Float, rms: Float) {
        let count = min(ours.count, reference.count)
        guard count > 0 else { return (0, 0) }
        var worst: Float = 0
        var total: Float = 0
        for index in 0 ..< count {
            let delta = ours[index] - reference[index]
            worst = Swift.max(worst, abs(delta))
            total += delta * delta
        }
        return (worst, (total / Float(count)).squareRoot())
    }

}

private extension Array where Element == Float {
    var valuesRMS: Float {
        guard !isEmpty else { return 0 }
        return (reduce(0) { $0 + $1 * $1 } / Float(count)).squareRoot()
    }
}

/// The live path's text rule, exercised without a checkpoint: the encoder and
/// decoder only decide what each step's hypothesis says.
@Suite("Cohere Transcribe 2 live agreement")
struct CohereLiveAgreementTests {
    @Test func commitsAnAgreedPrefixAndHoldsTheNewestWord() {
        var agreement = CohereTextAgreement(holdback: 1, characterMode: false)
        #expect(agreement.apply("And") == "")
        #expect(agreement.apply("And so") == "")
        #expect(agreement.apply("And so my") == "And")
        #expect(agreement.apply("And so my fellow") == "so")
        #expect(agreement.committedText == "And so")
        #expect(agreement.activeTail == "my fellow")
    }

    @Test func anchorsOnTheLastRunOfCommittedText() {
        // "one two" appears twice; the window repeats the committed phrase, so the
        // uncommitted region starts after its last occurrence, not its first.
        #expect(CohereTextAgreement.anchor(
            committed: ["one", "two"], hypothesis: ["one", "two", "three", "one", "two", "four"]) == 5)
        var agreement = CohereTextAgreement(holdback: 0, characterMode: false)
        #expect(agreement.apply("one two", forced: true) == "one two")
        #expect(agreement.apply("one two three one two four") == "")
        #expect(agreement.activeTail == "four")
    }

    /// A single committed word that recurs ("the") is no anchor: matching its last
    /// occurrence would drop every new word in front of it.
    @Test func aRecurringSingleWordIsNoAnchor() {
        #expect(CohereTextAgreement.anchor(
            committed: ["I", "saw", "the"], hypothesis: ["cat", "sat", "on", "the", "mat"]) == nil)
        var agreement = CohereTextAgreement(holdback: 0, characterMode: false)
        #expect(agreement.apply("I saw the", forced: true) == "I saw the")
        #expect(agreement.apply("cat sat on the mat") == "")
        #expect(agreement.activeTail == "")
        #expect(agreement.apply("saw the cat sat on the mat") == "")
        #expect(agreement.activeTail == "cat sat on the mat")
        // With one committed unit, that unit is the whole anchor.
        #expect(CohereTextAgreement.anchor(committed: ["the"], hypothesis: ["the", "cat"]) == 1)
    }

    @Test func anchorsOnCommittedTextInsteadOfCommittingItTwice() {
        var agreement = CohereTextAgreement(holdback: 1, characterMode: false)
        #expect(agreement.apply("And so, my fellow", forced: true) == "And so, my")
        #expect(agreement.committedText == "And so, my")
        // The window slid past the start of the sentence: only the new words commit.
        #expect(agreement.apply("so, my fellow Americans, ask") == "")
        #expect(agreement.apply("so, my fellow Americans, ask") == "fellow Americans,")
        #expect(agreement.committedText == "And so, my fellow Americans,")
    }

    @Test func agreementsSurvivePunctuationAndCaseRewrites() {
        var agreement = CohereTextAgreement(holdback: 1, characterMode: false)
        #expect(agreement.apply("Ask not.", forced: true) == "Ask")
        // The held word needs a successor before agreement can commit it.
        #expect(agreement.apply("ask not!") == "")
        #expect(agreement.apply("ask not! really") == "")
        #expect(agreement.apply("ask not! really") == "not!")
        #expect(agreement.committedText == "Ask not!")
    }

    @Test func chineseAgreesOnCharacters() {
        #expect(CohereTextAgreement.usesCharacters(language: "Chinese", sample: "甚至"))
        #expect(CohereTextAgreement.usesCharacters(language: "zh", sample: ""))
        #expect(!CohereTextAgreement.usesCharacters(language: "English", sample: "even so"))
        var agreement = CohereTextAgreement(holdback: 1, characterMode: true)
        #expect(agreement.apply("甚至") == "")
        #expect(agreement.apply("甚至出") == "甚")
        #expect(agreement.apply("甚至出现") == "至")
        #expect(agreement.committedText == "甚至")
        #expect(agreement.activeTail == "出现")
    }

    /// Japanese prose is mostly kana, so a Han-only character count decides word
    /// mode on it and an unhinted session then commits nothing at all.
    @Test func unhintedJapaneseAgreesOnKanaCharacters() {
        #expect(CohereTextAgreement.usesCharacters(language: nil, sample: "おはようございます"))
        #expect(CohereTextAgreement.usesCharacters(language: nil, sample: "今日は良い天気です。"))
        #expect(CohereTextAgreement.units("今日は良い天気です。", characterMode: true)
            == ["今", "日", "は", "良", "い", "天", "気", "で", "す。"])
        var agreement = CohereTextAgreement(holdback: 1, characterMode: true)
        #expect(agreement.apply("おはよう") == "")
        #expect(agreement.apply("おはようございます") == "おはよ")
        #expect(agreement.committedText == "おはよ")
    }

    /// A character unit carries its punctuation. A mark must never be a unit of
    /// its own: its normalized form is empty, and an empty needle matches any mark,
    /// which drops a clause or re-commits one across two sliding windows.
    @Test func chinesePunctuationSurvivesSlidingWindows() {
        #expect(CohereTextAgreement.units("你好，世界。", characterMode: true) == ["你", "好，", "世", "界。"])
        #expect(CohereTextAgreement.normalized(["好，", "界。"]) == ["好", "界"])

        var agreement = CohereTextAgreement(holdback: 1, characterMode: true)
        #expect(agreement.apply("你好，世界。", forced: true) == "你好，世")
        #expect(agreement.activeTail == "界。")
        // The next window still holds committed context and slides into a clause
        // that starts with its own comma.
        #expect(agreement.apply("好，世界。但是，我不想去") == "")
        #expect(agreement.apply("好，世界。但是，我不想去") == "界。但是，我不想")
        #expect(agreement.committedText == "你好，世界。但是，我不想")
        #expect(agreement.activeTail == "去")

        // The next decode drops the comma that ended the committed text.
        var comma = CohereTextAgreement(holdback: 0, characterMode: true)
        #expect(comma.apply("你好，", forced: true) == "你好，")
        #expect(comma.apply("你好世界") == "")
        #expect(comma.apply("你好世界") == "世界")
        #expect(comma.committedText == "你好，世界")
    }

    /// An explicit language decides the script up front and never consults the
    /// sample; an unhinted session lets the content decide, and a space is not
    /// evidence either way.
    @Test func anExplicitLanguageDecidesTheScript() {
        #expect(CohereTextAgreement.charactersForLanguage(nil) == nil)
        #expect(CohereTextAgreement.charactersForLanguage("ja-JP") == true)
        #expect(CohereTextAgreement.charactersForLanguage("Chinese") == true)
        #expect(CohereTextAgreement.charactersForLanguage("EN") == false)
        // Sparse CJK with separating spaces is still character text.
        #expect(CohereTextAgreement.usesCharacters(language: nil, sample: "今日は 良い天気です"))
        // A code-switched window is decided by its character share, not its spaces.
        #expect(!CohereTextAgreement.usesCharacters(language: nil, sample: "ChatGPT 的 API"))
        // A hinted session never asks the sample, however it looks.
        #expect(!CohereTextAgreement.usesCharacters(language: "en-US", sample: "おはよう"))
        #expect(CohereTextAgreement.usesCharacters(language: "zh-CN", sample: "hello"))
    }

    @Test func aRepeatedPhraseStopsTheDecoder() {
        let cycle = [1, 2, 3, 4]
        #expect(!CohereTranscriber.isRepeating([1, 2, 3, 4, 5, 6, 7, 8]))
        #expect(!CohereTranscriber.isRepeating(Array(repeating: cycle, count: 3).flatMap { $0 }))
        #expect(CohereTranscriber.isRepeating(Array(repeating: cycle, count: 4).flatMap { $0 }))
        // A phrase that holds the cycle once is not a loop.
        #expect(!CohereTranscriber.isRepeating([9, 9, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8, 8, 8, 8, 8]))
    }

    @Test func aDiscardedPreviewLeavesNoTail() {
        // A short window's unanchored decode is shown as a preview and never
        // committed; a silent window after it must not leave the guess on screen.
        var agreement = CohereTextAgreement(holdback: 1, characterMode: false)
        #expect(agreement.apply("Yeah.", commits: false) == "")
        #expect(agreement.activeTail == "Yeah.")
        #expect(!agreement.lastPreviewAnchored)
        agreement.discardActiveTail()
        #expect(agreement.activeTail == "")
        #expect(agreement.committedText == "")

        // A preview that still holds committed text is the continuation of real
        // speech, not a guess about room tone.
        var anchored = CohereTextAgreement(holdback: 1, characterMode: false)
        #expect(anchored.apply("one two three", forced: true) == "one two")
        #expect(anchored.apply("one two three four", commits: false) == "")
        #expect(anchored.lastPreviewAnchored)
        #expect(anchored.activeTail == "three four")
    }

    @Test func forcedCommitDrainsTheWindowAndKeepsTheHeldWord() {
        var agreement = CohereTextAgreement(holdback: 1, characterMode: false)
        #expect(agreement.apply("one two three", forced: true) == "one two")
        #expect(agreement.committedText == "one two")
        #expect(agreement.activeTail == "three")
        // A stop right now keeps it; a decode that confirms it commits it.
        #expect(agreement.apply("one two three four") == "")
        #expect(agreement.apply("one two three four") == "three")
        #expect(agreement.committedText == "one two three")
        #expect(agreement.activeTail == "four")
    }

    /// At the cap a decode that no longer anchors (its window starts inside a
    /// committed word) would commit its context again; the units timing places
    /// before the committed boundary are skipped instead.
    @Test func anUnanchoredForcedCommitSkipsTheContextTimingPlaces() {
        var agreement = CohereTextAgreement(holdback: 1, characterMode: false)
        #expect(agreement.apply("his solo music didn't do", forced: true) == "his solo music didn't")
        #expect(agreement.apply("sic didn't do overly well", forced: true, spokenBefore: 2) == "do overly")
        #expect(agreement.lastOverlap == 2)
        #expect(agreement.committedText == "his solo music didn't do overly")
    }

    /// Only units timing places before the committed boundary count as already
    /// spoken: a leading character the alignment tokenizer cannot label (磁 has
    /// no time) is new text, and the run stops there.
    @Test func anUntimedLeadingUnitIsNotSkippedAsSpoken() {
        let committedMiddle = 1.0
        #expect(CohereStreamingSession.spokenBefore(
            [nil, (start: 0.5, end: 0.7), (start: 1.2, end: 1.4)], committedMiddle: committedMiddle) == 0)
        #expect(CohereStreamingSession.spokenBefore(
            [(start: 0.5, end: 0.7), nil, (start: 0.8, end: 0.9)], committedMiddle: committedMiddle) == 1)
        #expect(CohereStreamingSession.spokenBefore(
            [(start: 0.5, end: 0.7), (start: 0.8, end: 0.9), (start: 1.2, end: 1.4)],
            committedMiddle: committedMiddle) == 2)
    }

    /// A held unit with a pause after it is released at the cap: nothing will
    /// follow to confirm it, and the re-based window would cut it.
    @Test func aReleasedForcedCommitKeepsNothingBack() {
        var agreement = CohereTextAgreement(holdback: 1, characterMode: false)
        #expect(agreement.apply("And so, my fellow Americans,", forced: true, releasingHeld: true)
            == "And so, my fellow Americans,")
        #expect(agreement.activeTail.isEmpty)
    }

    typealias Word = CohereWordTimer.Word

    static func starts(_ units: [String]) -> [Int] {
        CohereStreamingSession.positions(units.map(CohereStreamingSession.comparableCount))
    }

    /// The timer's split with each target ending where its own text does.
    static func split(_ targets: [(word: String, labels: [Int])], _ words: [Word], total: Int)
        -> CohereStreamingSession.TimedSplit? {
        let ends = starts(targets.map(\.word)).dropFirst()
        return CohereStreamingSession.TimedSplit(targets: targets, ends: Array(ends), words: words, total: total)
    }

    /// The boundary is where the last committed word ends, not a share of the
    /// window: here the speech fills its first half, so a unit-count estimate
    /// (5 of 6 units of a 2 s window) would put it past "ask", which is not
    /// committed, and the next window would lose it.
    @Test func theBoundaryIsTheEndOfTheLastCommittedWord() throws {
        let units = ["And", "so,", "my", "fellow", "Americans,", "—", "ask"]
        let targets: [(word: String, labels: [Int])] = units.map { ($0, $0 == "—" ? [] : [1]) }
        let timed = [
            Word(text: "And", start: 0.10, end: 0.20), Word(text: "so,", start: 0.20, end: 0.35),
            Word(text: "my", start: 0.40, end: 0.50), Word(text: "fellow", start: 0.50, end: 0.70),
            Word(text: "Americans,", start: 0.70, end: 0.95), Word(text: "ask", start: 1.00, end: 1.10),
        ]
        let unitStarts = Self.starts(units)
        let split = try #require(Self.split(targets, timed, total: unitStarts.last ?? 0))
        // "And so," committed earlier (and is timed); this step commits through "—".
        let placed = CohereStreamingSession.placeCommit(
            unitStarts: unitStarts, committed: 2 ..< 6, split: split, timedFrom: 5
        )
        #expect(placed.last?.start == 0.70 && placed.last?.end == 0.95)
        #expect(placed.words.map(\.text) == ["my", "fellow", "Americans,"])
        #expect(placed.timedThrough == 22)
    }

    /// Chinese and Japanese commit characters but are timed per decoder token. A
    /// token the commit splits puts the boundary at the committed share of its
    /// time and is reported once, whole, when the rest of it commits.
    @Test func aSplitTokenPlacesTheBoundaryInsideItAndIsReportedWhole() throws {
        let unitStarts = Self.starts(["わ", "け", "で", "す。"])
        let split = try #require(Self.split(
            [("わけ", [1, 2]), ("です", [3, 4]), ("。", [])],
            [Word(text: "わけ", start: 1.0, end: 1.5), Word(text: "です", start: 2.0, end: 2.5)],
            total: unitStarts.last ?? 0
        ))
        let first = CohereStreamingSession.placeCommit(
            unitStarts: unitStarts, committed: 0 ..< 3, split: split, timedFrom: 0
        )
        #expect(first.last?.start == 2.0 && first.last?.end == 2.25)
        #expect(first.words.map(\.text) == ["わけ"])
        #expect(first.timedThrough == 2)

        // The next window starts at the token: "で" is committed context there.
        let restStarts = Self.starts(["で", "す。"])
        let rest = CohereStreamingSession.placeCommit(
            unitStarts: restStarts, committed: 1 ..< 2,
            split: try #require(Self.split(
                [("です", [3, 4]), ("。", [])], [Word(text: "です", start: 2.0, end: 2.5)],
                total: restStarts.last ?? 0
            )),
            timedFrom: 0
        )
        #expect(rest.last?.start == 2.0 && rest.last?.end == 2.5)
        #expect(rest.words.map(\.text) == ["です"])
    }

    /// A character takes its share of its token's time; a unit of marks has none.
    @Test func unitsTakeTheirShareOfTheirWordsTime() throws {
        let unitStarts = Self.starts(["わ", "け", "で", "す。", "「"])
        let split = try #require(Self.split(
            [("わけ", [1, 2]), ("です", [3, 4]), ("。「", [])],
            [Word(text: "わけ", start: 1.0, end: 1.5), Word(text: "です", start: 2.0, end: 2.5)],
            total: unitStarts.last ?? 0
        ))
        let times = CohereStreamingSession.unitTimes(unitStarts: unitStarts, split: split)
        #expect(times.map { $0?.start } == [1.0, 1.25, 2.0, 2.25, nil])
        #expect(times.map { $0?.end } == [1.25, 1.5, 2.25, 2.5, nil])
    }

    /// A split that does not cover the same text, or a timing that missed a word
    /// with labels, cannot be placed on the units.
    @Test func mismatchedSplitsPlaceNothing() {
        #expect(Self.split([("one", [1])], [Word(text: "one", start: 0, end: 0.2)], total: 6) == nil)
        #expect(Self.split([("one", [1]), ("two", [2])], [], total: 6) == nil)
    }
}

/// The word timing algorithms on hand-built and recorded inputs, without a
/// checkpoint: torchaudio's forced alignment and `merge_tokens`, the frame
/// split, and the word boundary placement with its fallback to the CTC times.
@Suite("Cohere Transcribe 2 word timing")
struct CohereWordTimingTests {
    static func cases(_ kind: String) -> [[String: Any]]? {
        CohereTranscribeTests.json(
            CohereTranscribeTests.fixtureDirectory.appendingPathComponent("alignment_cases.json"))[kind]
            as? [[String: Any]]
    }

    static func logs(_ rows: [[Float]]) -> [Float] { rows.flatMap { $0.map { Float(log(Double($0))) } } }

    @Test func viterbiTakesTheMostLikelyPath() {
        // Classes a, b and the blank (last); the blank between a and b is likelier
        // in frame 3 than either label.
        let path = CohereCTC.forcedAlign(
            logProbs: Self.logs([[0.1, 0.1, 0.8], [0.8, 0.1, 0.1], [0.8, 0.1, 0.1], [0.1, 0.1, 0.8], [0.1, 0.8, 0.1]]),
            classes: 3, targets: [0, 1], blank: 2
        )
        #expect(path == [2, 0, 0, 2, 1])
        #expect(CohereCTC.mergeTokens(path ?? [], blank: 2) == [1 ..< 3, 4 ..< 5])

        // Equal scores everywhere: torchaudio keeps the label over a blank.
        let third = Float(log(1.0 / 3))
        #expect(CohereCTC.forcedAlign(
            logProbs: [Float](repeating: third, count: 9), classes: 3, targets: [0], blank: 2) == [0, 0, 0])
        // A repeated label needs a blank between its two frames.
        #expect(CohereCTC.forcedAlign(
            logProbs: [Float](repeating: third, count: 6), classes: 3, targets: [0, 0], blank: 2) == nil)
    }

    @Test func mergeTokensKeepsEachRunOfALabel() {
        #expect(CohereCTC.mergeTokens([2, 0, 0, 2, 1, 1, 0], blank: 2) == [1 ..< 3, 4 ..< 6, 6 ..< 7])
        #expect(CohereCTC.mergeTokens([2, 2], blank: 2).isEmpty)
    }

    /// torchaudio's answers on seeded random matrices with many ties, some with
    /// barely enough frames (`--alignment-cases`).
    @Test func forcedAlignmentMatchesTorchaudio() throws {
        let cases = try #require(Self.cases("ctc"))
        #expect(cases.count == 80)
        for (index, item) in cases.enumerated() {
            let logProbs = try #require(item["log_probs"] as? [NSNumber]).map(\.floatValue)
            let path = CohereCTC.forcedAlign(
                logProbs: logProbs, classes: try #require(item["classes"] as? Int),
                targets: try #require(item["targets"] as? [Int]), blank: try #require(item["blank"] as? Int)
            )
            #expect(path == item["path"] as? [Int], "case \(index)")
            let spans = CohereCTC.mergeTokens(path ?? [], blank: try #require(item["blank"] as? Int))
            #expect(spans.map { [$0.lowerBound, $0.upperBound] } == item["spans"] as? [[Int]], "case \(index) spans")
        }
    }

    /// The processor's `_place_word_boundaries` on seeded random score tracks,
    /// 11 of them infeasible.
    @Test func boundaryPlacementMatchesTheProcessor() throws {
        let cases = try #require(Self.cases("boundaries"))
        #expect(cases.count == 80)
        var infeasible = 0
        for (index, item) in cases.enumerated() {
            let anchors = try #require(item["anchors"] as? [[Int]]).map { (Double($0[0]), Double($0[1])) }
            let placed = CohereWordBoundaries.place(
                startScores: try #require(item["start_scores"] as? [NSNumber]).map(\.doubleValue),
                endScores: try #require(item["end_scores"] as? [NSNumber]).map(\.doubleValue),
                anchors: anchors, window: try #require(item["window"] as? Double),
                penalty: try #require(item["penalty"] as? Double), minDuration: try #require(item["min_duration"] as? Int)
            )
            let expected = item["placed"] as? [[Int]]
            if expected == nil { infeasible += 1 }
            #expect(placed?.map { [$0.start, $0.end] } == expected, "case \(index)")
        }
        #expect(infeasible == 11)
    }

    @Test func boundariesMoveToTheBoundaryHeadsPeaks() {
        // Two words whose CTC spans are encoder frames 1 and 3 (spectrogram 8-16
        // and 24-32); the boundary head is sure two frames earlier and later.
        var scores = [Float](repeating: -5, count: 80)
        for (frame, isEnd) in [(6, false), (19, true), (22, false), (35, true)] { scores[2 * frame + (isEnd ? 1 : 0)] = 0 }
        let timing = CohereWordTimer.timing(
            words: [("one", [5]), (",", []), ("two", [7])], classes: [5, 7, 9],
            logProbs: CohereWordTimingTests.logs([
                [0.1, 0.1, 0.8], [0.8, 0.1, 0.1], [0.1, 0.1, 0.8], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8],
            ]),
            boundaryScores: scores, validFrames: 40, parameters: .init()
        )
        #expect(timing.error == nil)
        let rounded = timing.offset(by: 0)
        #expect(rounded.ctcWords == [.init(text: "one", start: 0.08, end: 0.16), .init(text: "two", start: 0.24, end: 0.32)])
        #expect(rounded.words == [.init(text: "one", start: 0.06, end: 0.19), .init(text: "two", start: 0.22, end: 0.35)])
    }

    @Test func tooFewFramesSplitEachFrameAndAnInfeasiblePlacementKeepsTheCTCTimes() {
        // Three labels on two encoder frames: each frame is split in two, so a
        // label span is 4 spectrogram frames. Three words of at least 6 frames do
        // not fit in 16, so the words keep the CTC times and say why.
        let timing = CohereWordTimer.timing(
            words: [("one", [5]), ("two", [7]), ("three", [5])], classes: [5, 7, 9],
            logProbs: CohereWordTimingTests.logs([[0.7, 0.2, 0.1], [0.3, 0.6, 0.1]]),
            boundaryScores: [Float](repeating: -1, count: 32), validFrames: 16, parameters: .init()
        )
        let ctc: [CohereWordTimer.Word] = [
            .init(text: "one", start: 0, end: 0.08), .init(text: "two", start: 0.08, end: 0.12),
            .init(text: "three", start: 0.12, end: 0.16),
        ]
        #expect(timing.ctcWords == ctc)
        #expect(timing.words == ctc)
        #expect(timing.error?.hasPrefix("Infeasible word boundary placement") == true)

        // Four labels on one frame cannot be aligned even split in two.
        let refused = CohereWordTimer.timing(
            words: [("a", [5, 7, 5, 7])], classes: [5, 7, 9], logProbs: CohereWordTimingTests.logs([[0.4, 0.4, 0.2]]),
            boundaryScores: [Float](repeating: -1, count: 16), validFrames: 8, parameters: .init()
        )
        #expect(refused.words.isEmpty)
        #expect(refused.error?.contains("too few") == true)
    }

    @Test func chunkTimesShiftAndRoundToWholeFrames() {
        let timing = CohereWordTimer.Timing(
            words: [.init(text: "a", start: 0.07, end: 0.30000000000000004)], ctcWords: [], error: nil)
        #expect(timing.offset(by: 35.01).words == [.init(text: "a", start: 35.08, end: 35.31)])
    }

    /// 「磁」 is three byte pieces the alignment tokenizer has no labels for, so
    /// the processor drops it (「ほど気判定」). The output keeps it on the next
    /// timed word, decoded with it, and the closing mark on the last; the
    /// processor's times stay as they are.
    @Test func wordsWithoutLabelsKeepTheirTextOnATimedNeighbour() {
        let pieces: [[UInt8]] = [Array("ほど".utf8)] + Array("磁".utf8).map { [$0] }
            + [Array("気".utf8), Array("判定".utf8), Array("。".utf8)]
        let targets: [(word: String, labels: [Int])] = pieces.map {
            let text = String(decoding: $0, as: UTF8.self)
            return (text, text == "\u{FFFD}" || text == "。" ? [] : [1])
        }
        let timed: [CohereWordTimer.Word] = [
            .init(text: "ほど", start: 0.10, end: 0.40), .init(text: "気", start: 0.62, end: 0.80),
            .init(text: "判定", start: 0.80, end: 1.20),
        ]
        let words = CohereWordTimer.keepingText(timed, of: targets, chunkSeconds: 1.5) {
            String(decoding: pieces[$0].flatMap { $0 }, as: UTF8.self)
        }
        #expect(words.map(\.text) == ["ほど", "磁気", "判定。"])
        #expect(words.map(\.start) == timed.map(\.start) && words.map(\.end) == timed.map(\.end))

        // Spaced text keeps its spaces: a leading dash goes with the next word.
        let spaced = ["—", "ask", "not"]
        let kept = CohereWordTimer.keepingText(
            [.init(text: "ask", start: 1, end: 2), .init(text: "not", start: 2, end: 3)],
            of: spaced.map { ($0, $0 == "—" ? [] : [1]) }, chunkSeconds: 3
        ) { spaced[$0].joined(separator: " ") }
        #expect(kept.map(\.text) == ["— ask", "not"])
    }

    /// A chunk with too few frames for its labels times nothing; its text stays,
    /// as one word spanning the chunk.
    @Test func anUntimedChunkKeepsItsTextAsOneWord() {
        let spoken = ["one", "two,", "three"]
        let words = CohereWordTimer.keepingText(
            [], of: spoken.map { ($0, [1]) }, chunkSeconds: 0.24
        ) { spoken[$0].joined(separator: " ") }
        #expect(words == [.init(text: "one two, three", start: 0, end: 0.24)])
    }
}
