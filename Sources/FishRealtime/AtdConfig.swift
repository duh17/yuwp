import Foundation
import NativeTTS

/// Fish Audio Realtime1-Mini-ATD (`model_type: fish_atd`): the Thinker's causal audio encoder feeding
/// a dense Qwen3.5 hybrid backbone that scores one turn token per 320 ms chunk.
public struct AtdConfig: Sendable {
    public var backbone: Drama3Config.Backbone
    public var encoder: Realtime1EncoderConfig
    /// Turn vocabulary IDs in `AtdTurnToken.allCases` order.
    public var turnTokenIDs: [Int]
    public var playingTokenID: Int
    public var idleTokenID: Int
    public var turnSlotTokenID: Int
    public var audioStartTokenID: Int
    public var audioEndTokenID: Int
    public var audioPadTokenID: Int
    /// Mel frames of the encoder window that ends at each chunk.
    public var windowFrames: Int
    /// Encoder output rows of the window that belong to the newest chunk.
    public var chunkRows: Range<Int>
    public var prerollChunks: Int
    public var maxChunks: Int
    public var aggregator: AtdAggregatorParams
    public var confirmChunks: Int
    public var maxSilentChunks: Int
    public var confirmExtraChunks: Int
    public var softResetChunks: Int
    public var hardResetChunks: Int
    public var resetQuietChunks: Int

    public static let sampleRate = 16_000
    /// Mel frames per 320 ms chunk.
    public static let chunkFrames = 32
    /// New samples per chunk after the first.
    public static let chunkSamples = chunkFrames * Realtime1Mel.hop
    /// A frame's window reaches 240 samples past its hop: chunk k is final at `5120 * (k + 1) + 240` samples.
    public static let chunkOverhangSamples = Realtime1Mel.nFFT - Realtime1Mel.hop
    public static let tokensPerChunk = 8

    /// Samples at which 0-based chunk `chunk` has all of its 32 mel frames.
    public static func chunkAvailable(atSamples chunk: Int) -> Int {
        chunkSamples * (chunk + 1) + chunkOverhangSamples
    }

    public static func load(directory: URL) throws -> AtdConfig {
        guard let data = try? Data(contentsOf: directory.appendingPathComponent("config.json")) else {
            throw Realtime1Error.missingWeights("config.json not found in \(directory.path)")
        }
        return try parse(data)
    }

    static func parse(_ data: Data) throws -> AtdConfig {
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              root["model_type"] as? String == "fish_atd",
              let audio = root["audio_encoder_config"] as? [String: Any],
              audio["model_type"] as? String == "fish_atd_audio_encoder",
              let text = root["text_config"] as? [String: Any],
              let turn = root["turn_detection"] as? [String: Any]
        else { throw Realtime1Error.invalidConfig("expected a fish_atd turn detector") }
        let encoder = try Realtime1EncoderConfig.parse(audio)
        let backbone: Drama3Config.Backbone
        do {
            backbone = try Drama3Config.Backbone.parse(textConfig: text)
        } catch {
            throw Realtime1Error.invalidConfig(error.localizedDescription)
        }
        guard case .dense = backbone.mlp, encoder.layers.outputDim == backbone.hiddenSize else {
            throw Realtime1Error.invalidConfig("the ATD backbone is dense and as wide as the audio projection")
        }

        func int(_ key: String) throws -> Int {
            guard let value = turn[key] as? NSNumber else { throw Realtime1Error.invalidConfig("turn_detection.\(key) missing") }
            return value.intValue
        }
        let names = turn["turn_token_names"] as? [String] ?? []
        let ids = (turn["turn_token_ids"] as? [NSNumber] ?? []).map(\.intValue)
        guard names == AtdTurnToken.allCases.map(\.rawValue), ids.count == names.count else {
            throw Realtime1Error.invalidConfig("turn_detection turn tokens differ from the Realtime1 ATD vocabulary")
        }
        guard let states = turn["state_token_ids"] as? [String: NSNumber],
              let playing = states["playing"]?.intValue, let idle = states["idle"]?.intValue,
              let slice = turn["chunk_encoder_frames"] as? [NSNumber], slice.count == 2,
              turn["feedback"] as? String ?? "none" == "none",
              try int("tokens_per_chunk") == tokensPerChunk
        else { throw Realtime1Error.invalidConfig("unsupported turn_detection") }
        let rows = slice[0].intValue ..< slice[1].intValue
        guard try int("audio_slots_per_chunk") == rows.count, rows.count == tokensPerChunk - 4 else {
            throw Realtime1Error.invalidConfig("turn_detection must place 4 audio rows per chunk")
        }
        let windowFrames = try int("chunk_frames")
        guard windowFrames % Realtime1Config.blockFrames == 0,
              rows.upperBound == windowFrames / Realtime1Config.blockFrames * Realtime1Config.tokensPerBlock
        else { throw Realtime1Error.invalidConfig("the encoder window must be whole conv blocks ending at the chunk rows") }
        try validateMel(turn["mel_calibration"] as? [String: Any] ?? [:])

        let decode = turn["decode_defaults"] as? [String: Any] ?? [:]
        func decodeInt(_ key: String, _ fallback: Int) -> Int { (decode[key] as? NSNumber)?.intValue ?? fallback }
        var aggregator = AtdAggregatorParams()
        aggregator.theta = (decode["theta"] as? NSNumber)?.doubleValue ?? aggregator.theta
        aggregator.thetaEvent = (decode["theta_ev"] as? NSNumber)?.doubleValue ?? aggregator.thetaEvent
        aggregator.tolerance = decodeInt("tol", aggregator.tolerance)
        if let rearm = decode["voice_rearm"] as? [String] {
            let tokens = rearm.compactMap(AtdTurnToken.init(rawValue:))
            guard tokens.count == rearm.count, tokens.allSatisfy({ !$0.isBackground }) else {
                throw Realtime1Error.invalidConfig("decode_defaults.voice_rearm must name events")
            }
            aggregator.voiceRearm = Set(tokens)
        }
        let maxChunks = (turn["max_chunks"] as? NSNumber)?.intValue ?? 2_000
        let config = AtdConfig(
            backbone: backbone,
            encoder: encoder,
            turnTokenIDs: ids,
            playingTokenID: playing,
            idleTokenID: idle,
            turnSlotTokenID: try int("turn_slot_token_id"),
            audioStartTokenID: try int("audio_start_token_id"),
            audioEndTokenID: try int("audio_end_token_id"),
            audioPadTokenID: try int("audio_pad_token_id"),
            windowFrames: windowFrames,
            chunkRows: rows,
            prerollChunks: (turn["preroll_chunks"] as? NSNumber)?.intValue ?? 4,
            maxChunks: maxChunks,
            aggregator: aggregator,
            confirmChunks: decodeInt("k_confirm", 2),
            maxSilentChunks: decodeInt("max_silent_chunks", 6),
            confirmExtraChunks: decodeInt("confirm_extra_chunks", 1),
            softResetChunks: decodeInt("soft_reset_chunks", 906),
            hardResetChunks: min(decodeInt("hard_reset_chunks", 2_000), maxChunks),
            resetQuietChunks: decodeInt("reset_quiet_chunks", 6)
        )
        guard config.hardResetChunks > config.softResetChunks else {
            throw Realtime1Error.invalidConfig("hard_reset_chunks must exceed soft_reset_chunks")
        }
        return config
    }

    /// The ATD mel is the Thinker's (`Realtime1Mel`); refuse a checkpoint calibrated otherwise.
    static func validateMel(_ mel: [String: Any]) throws {
        func number(_ key: String) -> Double? { (mel[key] as? NSNumber)?.doubleValue }
        let expected: [(String, Double)] = [
            ("sample_rate", Double(sampleRate)), ("n_fft", Double(Realtime1Mel.nFFT)), ("win_length", Double(Realtime1Mel.nFFT)),
            ("hop_length", Double(Realtime1Mel.hop)), ("n_mels", Double(Realtime1Mel.melBins)), ("f_min", 0), ("f_max", 8_000),
            ("floor", Double(Realtime1Mel.floor)), ("norm_offset", Double(Realtime1Mel.normOffset)),
            ("norm_scale", Double(Realtime1Mel.normScale)),
        ]
        for (key, value) in expected where number(key).map({ abs($0 - value) > 1e-6 }) ?? true {
            throw Realtime1Error.invalidConfig("turn_detection.mel_calibration.\(key) differs from the Realtime1 mel")
        }
        guard mel["center"] as? Bool == false else {
            throw Realtime1Error.invalidConfig("turn_detection.mel_calibration must use center=false")
        }
    }
}
