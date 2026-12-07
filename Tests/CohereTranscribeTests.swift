import ASRServerSupport
import Foundation
import MLX
import NativeASR
import Testing

@testable import CohereTranscribe

/// Model-dependent tests follow the repo's pattern: they skip unless the
/// checkpoint (and, for the parity test, the reference artifacts) is on the Mac.
///
/// The reference is `COHERE_PARITY`, the offline implementation's `*_nodither`
/// artifacts: normalized log-mel, encoder last hidden state, greedy token ids and
/// text. This port cannot repeat torch's dither RNG, so the portable no-dither
/// artifacts are the ones it must match; its weights are bf16, so the encoder
/// hidden state is compared loosely (as the reference's own bf16 drift is).
@Suite("Cohere Transcribe 2", .serialized)
struct CohereTranscribeTests {
    // MARK: - Checkpoints and reference data

    /// The official snapshot, which also carries the model's test audio and the
    /// published sample transcripts.
    static let snapshotDirectory: URL? = {
        let root = NSHomeDirectory() + "/.cache/huggingface/hub/models--CohereLabs--cohere-transcribe-2.0/snapshots"
        let snapshots = (try? FileManager.default.contentsOfDirectory(atPath: root)) ?? []
        return snapshots.sorted()
            .map { URL(fileURLWithPath: root).appendingPathComponent($0) }
            .first { FileManager.default.fileExists(atPath: $0.appendingPathComponent("model.safetensors").path) }
    }()

    /// The checkpoint the tests load: `COHERE_MODEL` when set, else the converted
    /// MLX directory when it is present, else the official snapshot.
    static let modelDirectory: URL? = {
        if let override = ProcessInfo.processInfo.environment["COHERE_MODEL"] {
            return URL(fileURLWithPath: override)
        }
        let converted = URL(fileURLWithPath: NSHomeDirectory()
            + "/Library/Application Support/Yuwp/models/cohere-transcribe-2.0-mlx-bf16")
        if FileManager.default.fileExists(atPath: converted.appendingPathComponent("conversion.json").path),
           FileManager.default.fileExists(atPath: converted.appendingPathComponent("model.safetensors").path) {
            return converted
        }
        return snapshotDirectory
    }()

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
        guard let snapshotDirectory else { return nil }
        let url = snapshotDirectory.appendingPathComponent("tests/audio/\(name)")
        return FileManager.default.fileExists(atPath: url.path) ? url : nil
    }

    /// One entry of the checkpoint's `tests/samples.json` (its published transcripts).
    static func publishedSample(_ id: String) -> [String: Any]? {
        guard let snapshotDirectory,
              let data = FileManager.default.contents(
                  atPath: snapshotDirectory.appendingPathComponent("tests/samples.json").path),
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

    // MARK: - Front end (no weights)

    @Test func frontEndFramesNormalizationAndTone() {
        let frontEnd = CohereAudioFrontEnd()
        let samples = (0 ..< CohereAudioFrontEnd.sampleRate).map { index in
            Float(0.5 * sin(2 * Double.pi * 440 * Double(index) / Double(CohereAudioFrontEnd.sampleRate)))
        }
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

    /// The checkpoint ships its own copy of the front end's constants; they agree
    /// with the ones this port computes up to bf16 rounding.
    @Test(.enabled(if: CohereTranscribeTests.snapshotDirectory != nil))
    func melBankAndWindowMatchTheCheckpoint() throws {
        let snapshot = try #require(Self.snapshotDirectory, "the official snapshot is not downloaded")
        let weights = try CohereWeights(directory: snapshot)
        let filterbank = try weights("preprocessor.featurizer.fb")[0].asType(.float32)
        let window = try weights("preprocessor.featurizer.window").asType(.float32)
        let mel = CohereAudioFrontEnd.melBank
        #expect(mel.shape == filterbank.shape)
        let melDiff = max(abs(mel - filterbank)).item(Float.self)
        #expect(melDiff < 1e-3, "mel bank max-abs-diff \(melDiff)")

        // The checkpoint stores the 400-sample window; the model's copy is the
        // same window zero-padded into the 512-sample frame.
        let padded = CohereAudioFrontEnd.window[56 ..< 456]
        let windowDiff = max(abs(padded - window)).item(Float.self)
        #expect(windowDiff < 1e-2, "window max-abs-diff \(windowDiff)")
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
        #expect(!descriptor.capabilities.nativeTimestamps)
        #expect(descriptor.capabilities.approximateMemoryBytes == 0)

        // Offline only: the live role rejects it with the existing role error.
        #expect(throws: ASRModelRoleError.notStreamingCapable(descriptor)) {
            _ = try loadLiveTranscriber(at: directory)
        }
    }

    /// The prompt's six ids come from the checkpoint's own tokenizer.
    @Test(.enabled(if: CohereTranscribeTests.snapshotDirectory != nil))
    func promptTokenIDsMatchTheCheckpoint() throws {
        let tokenizer = try CohereTranscriber.loadTokenizer(
            try #require(Self.snapshotDirectory, "the official snapshot is not downloaded")
        )
        func id(_ token: String) -> Int? { tokenizer.convertTokenToId(token) }

        #expect(id("▁") == 13_764)
        #expect(id("<|startofcontext|>") == 7)
        #expect(id("<|startoftranscript|>") == 4)
        #expect(id("<|pnc|>") == 5)
        #expect(id("<|verbatim|>") == 221)
        #expect(id("<|clean|>") == 222)
        #expect(id("<|unklang|>") == 21)
        for (language, expected) in [
            ("ar", 28), ("de", 76), ("el", 77), ("en", 62), ("es", 169), ("fr", 69), ("it", 97),
            ("ja", 98), ("ko", 110), ("nl", 60), ("pl", 148), ("pt", 149), ("vi", 194), ("zh", 50),
        ] {
            #expect(id("<|\(language)|>") == expected, "language token \(language)")
        }
    }

    // MARK: - Transcripts (weights required)

    /// The checkpoint's published sample transcripts (`tests/samples.json`).
    @Test(.enabled(
        if: CohereTranscribeTests.modelDirectory != nil && CohereTranscribeTests.snapshotDirectory != nil
    ))
    func transcriptsMatchThePublishedSamples() throws {
        let transcriber = try Self.loadTranscriber()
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

    /// Log-mel, encoder last hidden state, token ids and text against the
    /// reference implementation's no-dither artifacts.
    @Test(.enabled(
        if: CohereTranscribeTests.modelDirectory != nil && CohereTranscribeTests.parityDirectory != nil
    ))
    func matchesTheReferenceArtifacts() throws {
        let transcriber = try Self.loadTranscriber()
        let parity = try #require(Self.parityDirectory, "set COHERE_PARITY to the reference artifacts")

        for (directory, clip, language) in Self.parityClips {
            let root = parity.appendingPathComponent(directory)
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

    private static func loadTranscriber() throws -> CohereTranscriber {
        let directory = try #require(modelDirectory, "no Cohere Transcribe 2 checkpoint")
        return try CohereTranscriber.load(try ASRModelDescriptor.resolve(at: directory))
    }
}

private extension Array where Element == Float {
    var valuesRMS: Float {
        guard !isEmpty else { return 0 }
        return (reduce(0) { $0 + $1 * $1 } / Float(count)).squareRoot()
    }
}
