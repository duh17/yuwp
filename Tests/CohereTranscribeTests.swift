import ASRServerSupport
import Cmlx
import Foundation
import MLX
import NativeASR
import Testing

@testable import CohereTranscribe

/// Model-dependent tests follow the repo's pattern: they skip unless their own
/// checkpoint (and, for the parity test, the reference artifacts) is on the Mac.
/// The converted MLX directory and the official snapshot are covered by separate
/// tests, so a Mac that has both exercises both layouts.
///
/// The reference is `COHERE_PARITY`, the offline implementation's `*_nodither`
/// artifacts: normalized log-mel, encoder last hidden state, greedy token ids and
/// text. This port cannot repeat torch's dither RNG, so the portable no-dither
/// artifacts are the ones it must match; its weights are bf16, so the encoder
/// hidden state is compared loosely (as the reference's own bf16 drift is).
@Suite("Cohere Transcribe 2", .serialized)
struct CohereTranscribeTests {
    // MARK: - Checkpoints, reference data and fixtures

    /// The fp32 front-end constants and the tone's features, as the reference
    /// processor produced them (`Tests/fixtures/cohere`).
    static let fixtureDirectory = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()
        .appendingPathComponent("fixtures/cohere")

    /// The official snapshot, found by `tokenizer.json` alone: its test audio and
    /// published transcripts do not need the weights to be downloaded.
    static let snapshotRoot: URL? = {
        if let override = ProcessInfo.processInfo.environment["COHERE_MODEL"] {
            let url = URL(fileURLWithPath: override)
            return FileManager.default.fileExists(atPath: url.appendingPathComponent("tokenizer.json").path)
                ? url : nil
        }
        let root = NSHomeDirectory() + "/.cache/huggingface/hub/models--CohereLabs--cohere-transcribe-2.0/snapshots"
        let snapshots = (try? FileManager.default.contentsOfDirectory(atPath: root)) ?? []
        return snapshots.sorted()
            .map { URL(fileURLWithPath: root).appendingPathComponent($0) }
            .first { FileManager.default.fileExists(atPath: $0.appendingPathComponent("tokenizer.json").path) }
    }()

    /// The official snapshot's weights (`COHERE_MODEL`, else the Hugging Face cache).
    static let snapshotDirectory: URL? = {
        guard let root = snapshotRoot,
              FileManager.default.fileExists(atPath: root.appendingPathComponent("model.safetensors").path)
        else { return nil }
        return root
    }()

    /// The converted MLX directory (`COHERE_CONVERTED`, else the app's models path).
    static let convertedDirectory: URL? = {
        let directory = ProcessInfo.processInfo.environment["COHERE_CONVERTED"].map { URL(fileURLWithPath: $0) }
            ?? URL(fileURLWithPath: NSHomeDirectory()
                + "/Library/Application Support/Yuwp/models/cohere-transcribe-2.0-mlx-bf16")
        let marker = directory.appendingPathComponent("conversion.json")
        let weights = directory.appendingPathComponent("model.safetensors")
        guard FileManager.default.fileExists(atPath: marker.path),
              FileManager.default.fileExists(atPath: weights.path)
        else { return nil }
        return directory
    }()

    /// The snapshot's test data (`tests/audio` and the published transcripts),
    /// independent of whether its weights are downloaded.
    static let testDataRoot: URL? = {
        guard let root = snapshotRoot else { return nil }
        let audio = root.appendingPathComponent("tests/audio")
        let samples = root.appendingPathComponent("tests/samples.json")
        return FileManager.default.fileExists(atPath: audio.path)
            && FileManager.default.fileExists(atPath: samples.path) ? root : nil
    }()

    /// The prompt-tokenizer test needs only the checkpoint's tokenizer.
    static let tokenizerDirectory: URL? = snapshotRoot

    /// The reference implementation's artifacts (`COHERE_PARITY=/path/to/cohere-parity`).
    static let parityDirectory: URL? = {
        guard let path = ProcessInfo.processInfo.environment["COHERE_PARITY"] else { return nil }
        let url = URL(fileURLWithPath: path)
        return FileManager.default.fileExists(
            atPath: url.appendingPathComponent("manifest.json").path
        ) ? url : nil
    }()

    /// The three clips the reference artifacts cover, and the directory of each.
    static let parityClips = [
        ("01-en_us-1671__row_000110", "en_us-1671__row_000110.wav", "en"),
        ("02-cmn_hans_cn-1759__row_000709", "cmn_hans_cn-1759__row_000709.wav", "zh"),
        ("03-en_us-1852__row_000300", "en_us-1852__row_000300.wav", "en"),
    ]

    static func audio(_ name: String) -> URL? {
        guard let testDataRoot else { return nil }
        let url = testDataRoot.appendingPathComponent("tests/audio/\(name)")
        return FileManager.default.fileExists(atPath: url.path) ? url : nil
    }

    /// One entry of the checkpoint's `tests/samples.json` (its published transcripts).
    static func publishedSample(_ id: String) -> [String: Any]? {
        guard let testDataRoot,
              let data = FileManager.default.contents(
                  atPath: testDataRoot.appendingPathComponent("tests/samples.json").path),
              let object = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let samples = object["samples"] as? [[String: Any]]
        else { return nil }
        return samples.first { ($0["sample_id"] as? String) == id }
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
        // The experimental live opt-in is pinned off, so an exported
        // YUWP_EXPERIMENTAL_LIVE_COHERE cannot flip this case.
        #expect(descriptor.capabilities(liveCohereOptIn: false).streaming == .none)
        #expect(descriptor.capabilities.batch)
        #expect(!descriptor.capabilities.contextHints)
        #expect(!descriptor.capabilities.speakerLabels)
        #expect(!descriptor.capabilities.translation)
        #expect(!descriptor.capabilities.nativeTimestamps)

        // Offline only: the live role rejects it with the existing role error.
        #expect(throws: ASRModelRoleError.notStreamingCapable(descriptor)) {
            _ = try loadLiveTranscriber(at: directory, liveCohereOptIn: false)
        }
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

    /// A conversion marker naming any other layout is refused, never decoded as
    /// the PyTorch layout.
    @Test func unknownConversionFormatIsRejected() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let marker = directory.appendingPathComponent("conversion.json")
        try #"{"format": "mlx-fp16", "key_map": {}}"#.write(to: marker, atomically: true, encoding: .utf8)
        try MLX.save(
            arrays: ["unused": MLXArray([Float](repeating: 0, count: 4))],
            url: directory.appendingPathComponent("model.safetensors")
        )
        #expect(throws: CohereTranscribeError.unsupportedConversionFormat("mlx-fp16", marker)) {
            _ = try CohereWeights(directory: directory)
        }
    }

    /// The prompt's ids come from the checkpoint's own tokenizer; this needs
    /// `tokenizer.json`, not the snapshot's weights.
    @Test(.enabled(if: CohereTranscribeTests.tokenizerDirectory != nil))
    func promptTokenIDsMatchTheCheckpoint() throws {
        let tokenizer = try ASRTokenizerLoader.load(
            from: try #require(
                Self.tokenizerDirectory, "the official snapshot's tokenizer.json is not downloaded"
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

    /// A checkpoint directory of in-memory tensors (PyTorch layout, no conversion
    /// marker unless one is given).
    static func syntheticDirectory(_ tensors: [String: MLXArray], conversion: String? = nil) throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try MLX.save(arrays: tensors, url: directory.appendingPathComponent("model.safetensors"))
        if let conversion {
            try conversion.write(
                to: directory.appendingPathComponent("conversion.json"), atomically: true, encoding: .utf8
            )
        }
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

    /// The conversion marker is validated before the multi-GB weight file is read.
    @Test func unreadableConversionIsRejectedBeforeTheWeights() throws {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let marker = directory.appendingPathComponent("conversion.json")
        try #"{"key_map": {}}"#.write(to: marker, atomically: true, encoding: .utf8)
        try Data("not a safetensors file".utf8).write(
            to: directory.appendingPathComponent("model.safetensors")
        )
        #expect(throws: CohereTranscribeError.unreadableConversion(marker)) {
            _ = try CohereWeights(directory: directory)
        }
    }

    /// A `key_map` that is not a string-to-string table is a broken marker, not
    /// an empty map.
    @Test func malformedKeyMapIsRejected() throws {
        let directory = try Self.syntheticDirectory(
            ["unused": MLXArray.zeros([2], dtype: .float32)],
            conversion: #"{"format": "mlx-bf16", "key_map": ["a", "b"]}"#
        )
        defer { try? FileManager.default.removeItem(at: directory) }
        #expect(throws: CohereTranscribeError.unreadableConversion(
            directory.appendingPathComponent("conversion.json")
        )) {
            _ = try CohereWeights(directory: directory)
        }
    }

    /// Any read tensor must be a float MLX can run; a packed integer tensor is
    /// refused with the tensor's name.
    @Test func unsupportedWeightTypeIsRejected() throws {
        let directory = try Self.syntheticDirectory([
            "packed.weight": MLXArray.zeros([4, 4], dtype: .int32),
        ])
        defer { try? FileManager.default.removeItem(at: directory) }
        let weights = try CohereWeights(directory: directory)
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
        let weights = try CohereWeights(directory: directory)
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
        let weights = try CohereWeights(directory: directory)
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
            let weights = try CohereWeights(directory: directory)
            let encoder = try CohereEncoder(config: Self.tinyEncoderConfig, weights: weights)
            #expect(encoder.weightDType == dtype)

            let features = MLXArray.zeros([5, 2], dtype: .float32)
            let (hidden, _) = encoder(features.asType(encoder.weightDType), validFrames: 5)
            #expect(hidden.dtype == dtype, "encoder output for \(dtype) weights")
        }
    }

    // MARK: - Transcripts (both checkpoint layouts)

    /// The converted MLX directory against the checkpoint's published transcripts.
    @Test(.enabled(
        if: CohereTranscribeTests.convertedDirectory != nil && CohereTranscribeTests.testDataRoot != nil
    ))
    func convertedCheckpointMatchesThePublishedSamples() throws {
        try Self.assertPublishedSamples(try #require(Self.convertedDirectory))
    }

    /// The official PyTorch-layout snapshot against the same published transcripts.
    @Test(.enabled(
        if: CohereTranscribeTests.snapshotDirectory != nil && CohereTranscribeTests.testDataRoot != nil
    ))
    func snapshotCheckpointMatchesThePublishedSamples() throws {
        try Self.assertPublishedSamples(try #require(Self.snapshotDirectory))
    }

    /// The converted directory against the reference implementation's no-dither
    /// artifacts (log-mel, encoder hidden state, token ids and text).
    @Test(.enabled(
        if: CohereTranscribeTests.convertedDirectory != nil && CohereTranscribeTests.parityDirectory != nil
    ))
    func convertedCheckpointMatchesTheReferenceArtifacts() throws {
        try Self.assertReferenceArtifacts(try #require(Self.convertedDirectory))
    }

    /// The official snapshot against the same reference artifacts.
    @Test(.enabled(
        if: CohereTranscribeTests.snapshotDirectory != nil && CohereTranscribeTests.parityDirectory != nil
    ))
    func snapshotCheckpointMatchesTheReferenceArtifacts() throws {
        try Self.assertReferenceArtifacts(try #require(Self.snapshotDirectory))
    }

    /// Loading evaluates every tensor the encoder and decoder hold: the lazily
    /// transposed convolutions and folded BatchNorm pairs used to wait for the
    /// first transcript, while the unused featurizer tensors were evaluated.
    @Test func loadingEvaluatesEveryTensorTheModelHolds() throws {
        var directories: [URL] = []
        if let converted = Self.convertedDirectory { directories.append(converted) }
        if let snapshot = Self.snapshotDirectory { directories.append(snapshot) }
        try #require(!directories.isEmpty, "no Cohere checkpoint on this Mac")
        for directory in directories {
            let transcriber = try Self.loadTranscriber(directory)
            let tensors = transcriber.tensors
            #expect(tensors.count > 1_000)
            let lazy = tensors.filter { !Self.isEvaluated($0) }
            #expect(
                lazy.isEmpty,
                Comment(rawValue: "\(lazy.count) of \(tensors.count) tensors in \(directory.lastPathComponent) "
                    + "have no buffer yet")
            )
        }
    }

    /// MLX's own test helper: has the array's data been computed?
    static func isEvaluated(_ array: MLXArray) -> Bool {
        var available = false
        _mlx_array_is_available(&available, array.ctx)
        return available
    }

    private static func assertPublishedSamples(_ directory: URL) throws {
        let transcriber = try loadTranscriber(directory)
        // Clip 3 is not compared here: its published transcript comes from the
        // reference's dithered run, whose last words ("(RockTiv, 2002)") differ
        // from the no-dither text this port produces ("Eroctive 2002."). The
        // reference-artifact test asserts that one against the portable text.
        for (id, clip, language) in Self.parityClips.prefix(2) {
            let sample = try #require(
                Self.publishedSample(String(id.dropFirst(3))), "tests/samples.json has no \(id)"
            )
            let outputs = try #require(sample["outputs"] as? [String: Any])
            let verbatim = try #require(outputs["verbatim"] as? [String: Any])
            let promptIDs = (verbatim["decoder_prompt_ids"] as? [NSNumber])?.map(\.intValue)
            let transcript = verbatim["transcript"] as? String

            let audio = try loadAudioFile(try #require(Self.audio(clip), "missing test audio \(clip)"))
            #expect(transcriber.promptTokenIDs(language: language) == promptIDs, "\(id) prompt ids")
            let result = try transcriber.transcribe(audio: audio, request: BatchASRRequest(language: language))
            #expect(result.text == transcript, "\(id) transcript")
        }

        // The tasks the family cannot serve raise the shared typed errors.
        let audio = try loadAudioFile(try #require(Self.audio("en_us-1671__row_000110.wav")))
        for task in [BatchASRTask.speakerLabels, .translate(to: "fr")] {
            #expect(throws: BatchASRError.unsupportedTask(family: .cohereTranscribe2)) {
                _ = try transcriber.transcribe(audio: audio, request: BatchASRRequest(task: task))
            }
        }
        #expect(throws: BatchASRError.noNativeTimestamps(family: .cohereTranscribe2)) {
            _ = try transcriber.timedTranscription(
                audio: audio, request: BatchASRRequest(language: "en"), transcript: nil
            )
        }
    }

    private static func assertReferenceArtifacts(_ directory: URL) throws {
        let transcriber = try loadTranscriber(directory)
        let parity = try #require(Self.parityDirectory, "set COHERE_PARITY to the reference artifacts")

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

            // Encoder hidden state: bf16 weights drift from the fp32 reference, as
            // the reference's own bf16 probe does (max 0.33-0.67, rms 0.007-0.018).
            let (hidden, encodedFrames) = transcriber.encode(audio)
            let referenceHidden = Self.npy(root.appendingPathComponent("encoder_hidden_nodither.npy"))
            #expect(hidden.shape.dropFirst().elementsEqual(referenceHidden.shape), "\(clip) hidden shape")
            let hiddenDiff = Self.diff(hidden.asArray(Float.self), referenceHidden.values)
            let relative = hiddenDiff.rms / max(referenceHidden.values.valuesRMS, 1e-6)
            #expect(hiddenDiff.max < 1.0, "\(clip) hidden max-abs-diff \(hiddenDiff.max)")
            #expect(relative < 0.2, "\(clip) hidden relative rms \(relative)")

            // Greedy ids after the prompt, and the text, are the reference's.
            let prompt = (tokens["prompt_ids"] as? [NSNumber])?.map(\.intValue) ?? []
            let referenceGenerated = (tokens["generated_ids"] as? [NSNumber])?.map(\.intValue) ?? []
            let generated = try transcriber.transcribeTokens(audio: audio, language: language, maxNewTokens: nil)
            #expect(transcriber.promptTokenIDs(language: language) == prompt, "\(clip) prompt ids")
            #expect(generated + [3] == referenceGenerated, "\(clip) token ids")
            let referenceText = (try? String(
                contentsOf: root.appendingPathComponent("text_nodither.txt"), encoding: .utf8
            ))?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            let result = try transcriber.transcribe(audio: audio, request: BatchASRRequest(language: language))
            #expect(result.text == referenceText, "\(clip) text")
            #expect(encodedFrames > 0)
            #expect(validFrames == audio.count / CohereAudioFrontEnd.hopLength, "\(clip) valid frames")
        }
    }

    // MARK: - Live path (bounded window, batch stop pass)

    /// The live decode builds its prompt through the same normalization as the
    /// batch pass, so a language name or a regional code reaches its token
    /// instead of `<|unklang|>`.
    @Test(.enabled(
        if: CohereTranscribeTests.convertedDirectory != nil && CohereTranscribeTests.testDataRoot != nil
    ))
    func liveDecodeNormalizesTheLanguageHint() throws {
        let transcriber = try Self.loadTranscriber(try #require(Self.convertedDirectory))
        let audio = try loadAudioFile(try #require(Self.audio("en_us-1671__row_000110.wav")))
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

    /// Public 11 s speech clip; the README's live numbers use it too.
    static let jfk = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()
        .appendingPathComponent("fixtures/jfk.wav")

    /// The stop pass is the batch role's full-audio decode. A distinct batch
    /// model must be the one that runs it, and with none the live transcript
    /// stands (`--disable-batch-retranscribe`). After the stop pass the segments
    /// describe the final transcript, as every other family's session does.
    @Test(.enabled(if: CohereTranscribeTests.convertedDirectory != nil))
    func liveStopPassRunsOnTheBatchRoleOnly() throws {
        let transcriber = try Self.loadTranscriber(try #require(Self.convertedDirectory))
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

    /// Unhinted Japanese is the case that says the session has to agree on
    /// characters: Japanese prose is mostly kana, no words are separated, and a
    /// word-mode session commits nothing for the whole clip.
    @Test(.enabled(
        if: CohereTranscribeTests.convertedDirectory != nil && CohereTranscribeTests.testDataRoot != nil
    ))
    func unhintedJapaneseCommitsCharacters() throws {
        let transcriber = try Self.loadTranscriber(try #require(Self.convertedDirectory))
        let url = try #require(Self.audio("ja_jp-1744__row_000641.wav"), "missing ja_jp test audio")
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

    /// A token loop in the decoder is what could hold `inferenceLock` for ten
    /// times the step cadence, so one step's tokens are bounded by the window.
    @Test(.enabled(if: CohereTranscribeTests.convertedDirectory != nil))
    func aDegenerateWindowDecodesWithinTheWindowTokenBudget() throws {
        let config = CohereLiveConfig()
        let transcriber = try Self.loadTranscriber(try #require(Self.convertedDirectory))
        // One-time Metal compilation must not be mistaken for a slow step.
        try transcriber.warmup()
        let session = CohereStreamingSession(transcriber: transcriber, config: config, language: "en")
        let step = Int(config.stepSec * 16_000)

        // Deterministic loud noise: the speech gate passes it, the decoder can make
        // nothing of it, and it is the input a repetition loop shows up on.
        var seed: UInt64 = 0x9E37_79B9_7F4A_7C15
        func noise(_ count: Int) -> [Float] {
            (0 ..< count).map { _ in
                seed = seed &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
                let unit = Float((seed >> 33) & 0xFFFFFF) / Float(0xFFFFFF)
                return (unit - 0.5) * 0.4
            }
        }

        var slowest = 0.0
        for _ in 0 ..< 14 {
            let result = session.processChunk(
                noise(step),
                speechHint: SpeechActivityHint(hasSpeech: true, speechDurationSec: config.stepSec)
            )
            slowest = max(slowest, result.totalMs)
            #expect(session.lastDecodedTokenCount <= session.maxNewTokens)
        }
        #expect(session.maxNewTokens == max(32, Int(config.windowSec * 32)))
        #expect(session.decodedWindowSamples <= Int(config.windowSec * 16_000))
        #expect(slowest < 1_200, "a degenerate step took \(slowest) ms")
    }

    /// A pause after speech decodes every step and commits nothing, so the
    /// boundary stops moving. The window must still stay inside the cap: a 10 s
    /// window alone is 166 ms, over the 160 ms cadence, and past ~35 s it no
    /// longer fits one Cohere chunk. Once the window holds no speech the session
    /// skips the decode entirely, so a pause costs no GPU pass at all.
    @Test(.enabled(if: CohereTranscribeTests.convertedDirectory != nil))
    func longPauseKeepsTheWindowInsideTheCap() throws {
        let config = CohereLiveConfig()
        let transcriber = try Self.loadTranscriber(try #require(Self.convertedDirectory))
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
        let decodedBeforeThePause = session.decodeCount
        #expect(!committed.isEmpty, "a live pass over jfk.wav commits words")

        // Five seconds of pause: twice the cap, with nothing new to commit. Only
        // the first steps still hold the clip's last speech in their window; once
        // it has aged out, a step is decoding nothing at all.
        feed([Float](repeating: 0, count: step * 31), speechHint: nil)
        let duringPause = session.decodeCount - decodedBeforeThePause
        #expect(session.committedSegmentText() == committed, "a pause commits nothing")
        #expect(largestWindow <= cap, "a step decoded \(largestWindow) samples, cap is \(cap)")
        #expect(duringPause <= 8, "a five-second pause ran \(duringPause) decodes, not 31")
        // A held-back word from the last committing decode is real text: the pause
        // keeps it, and the silent window after it changes nothing at all.
        let tailAfterPause = session.activeSegmentText()
        let afterPause = session.decodeCount
        feed([Float](repeating: 0, count: step * 6), speechHint: nil)
        #expect(session.decodeCount == afterPause, "a silent window ran a decode")
        #expect(session.activeSegmentText() == tailAfterPause, "a silent window changed the held tail")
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

    private static func loadTranscriber(_ directory: URL) throws -> CohereTranscriber {
        try CohereTranscriber.load(try ASRModelDescriptor.resolve(at: directory))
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
        // "two" appears twice; the window repeats the committed phrase, so the
        // uncommitted region starts after its last occurrence, not its first.
        #expect(CohereTextAgreement.anchor(
            committed: ["one", "two"], hypothesis: ["two", "three", "two", "four"]) == 3)
        var agreement = CohereTextAgreement(holdback: 0, characterMode: false)
        #expect(agreement.apply("one two", forced: true) == "one two")
        #expect(agreement.apply("two three two four") == "")
        #expect(agreement.activeTail == "four")
    }

    @Test func anchorsOnCommittedTextInsteadOfCommittingItTwice() {
        var agreement = CohereTextAgreement(holdback: 1, characterMode: false)
        #expect(agreement.apply("And so, my fellow", forced: true) == "And so, my")
        #expect(agreement.committedText == "And so, my")
        // The window slid past the start of the sentence: only the new words commit.
        #expect(agreement.apply("Oh, my fellow Americans, ask") == "")
        #expect(agreement.apply("Oh, my fellow Americans, ask") == "fellow Americans,")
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
        #expect(agreement.apply("世界。但是，我不想去") == "")
        #expect(agreement.apply("世界。但是，我不想去") == "界。但是，我不想")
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
        #expect(anchored.apply("two three four", commits: false) == "")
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
}
