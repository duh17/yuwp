import Foundation
import NativeASR
import NativeTTS

public enum Realtime1Error: Error, LocalizedError, Equatable {
    case missingWeights(String)
    case invalidConfig(String)
    case invalidInput(String)
    case conversionFailed(String)

    public var errorDescription: String? {
        switch self {
        case .missingWeights(let message): "Missing Realtime1 Thinker weights: \(message)"
        case .invalidConfig(let message): "Invalid Realtime1 Thinker config: \(message)"
        case .invalidInput(let message): "Invalid Realtime1 Thinker input: \(message)"
        case .conversionFailed(let message): "Realtime1 Thinker conversion failed: \(message)"
        }
    }
}

/// Fish Audio Realtime1-Mini Thinker (`model_type: fish_omni` without an audio decoder): a causal
/// Qwen3-Omni AuT audio encoder whose projected rows sit inline at `<|audio_pad|>` in the Drama 3
/// Qwen3.5-MoE backbone.
public struct Realtime1Config: Sendable {
    public var backbone: Drama3Config.Backbone
    public var encoder: Realtime1EncoderConfig
    public var eosTokenID: Int
    public var audioPadTokenID: Int
    /// Present in converted directories: affine quantization of backbone linear and embedding weights.
    public var quantizationBits: Int?
    public var quantizationGroupSize: Int

    public static let sampleRate = 16_000
    /// The reference pads user audio with zeros to a multiple of 640 samples before the mel.
    public static let padMultiple = 640
    /// Mel frames per encoder conv block (1 s); a full block yields `tokensPerBlock` audio tokens.
    public static let blockFrames = 100
    public static let tokensPerBlock = 13

    nonisolated(unsafe) static let expectedFrontend: [String: Any] = [
        "schema": 1, "sample_rate": 16_000, "n_fft": 400, "win_length": 400, "hop_length": 160,
        "n_mels": 128, "pad_multiple": 640, "mel_center": false,
    ]

    public static func load(directory: URL) throws -> Realtime1Config {
        guard let data = try? Data(contentsOf: directory.appendingPathComponent("config.json")) else {
            throw Realtime1Error.missingWeights("config.json not found in \(directory.path)")
        }
        return try parse(data)
    }

    static func parse(_ data: Data) throws -> Realtime1Config {
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              root["model_type"] as? String == "fish_omni"
        else { throw Realtime1Error.invalidConfig("model_type must be fish_omni") }
        guard root["audio_decoder_config"] == nil || root["audio_decoder_config"] is NSNull,
              let audio = root["audio_encoder_config"] as? [String: Any],
              audio["model_type"] as? String == "fish_qwen3_audio_encoder",
              let text = root["text_config"] as? [String: Any]
        else { throw Realtime1Error.invalidConfig("expected the Realtime1 Thinker, not a Fish TTS checkpoint") }
        guard let frontend = root["fish_audio_frontend"] as? [String: Any],
              NSDictionary(dictionary: frontend).isEqual(to: expectedFrontend)
        else { throw Realtime1Error.invalidConfig("unsupported fish_audio_frontend") }

        let encoder = try Realtime1EncoderConfig.parse(audio)

        let backbone: Drama3Config.Backbone
        do {
            backbone = try Drama3Config.Backbone.parse(textConfig: text)
        } catch {
            throw Realtime1Error.invalidConfig(error.localizedDescription)
        }
        guard case .mixtureOfExperts = backbone.mlp else {
            throw Realtime1Error.invalidConfig("the Thinker backbone is a mixture of experts")
        }
        guard encoder.layers.outputDim == backbone.hiddenSize else {
            throw Realtime1Error.invalidConfig("audio projection does not match the text embedding size")
        }
        guard let eos = (root["eos_token_id"] as? NSNumber)?.intValue,
              let pad = (root["audio_pad_token_id"] as? NSNumber)?.intValue
        else { throw Realtime1Error.invalidConfig("eos_token_id and audio_pad_token_id are required") }

        var bits: Int?
        var groupSize = 64
        if let quant = root["mlx_quantization"] as? [String: Any] {
            bits = (quant["bits"] as? NSNumber)?.intValue
            groupSize = (quant["group_size"] as? NSNumber)?.intValue ?? 64
        }
        return Realtime1Config(
            backbone: backbone,
            encoder: encoder,
            eosTokenID: eos,
            audioPadTokenID: pad,
            quantizationBits: bits,
            quantizationGroupSize: groupSize
        )
    }
}

/// The causal Fish audio encoder shared by the Thinker and the ATD: Qwen3-ASR AuT layer shapes and
/// weight names, RoPE positions and a past-only attention window.
public struct Realtime1EncoderConfig: Sendable {
    public var layers: AudioEncoderConfig
    /// Past-only attention window, in tokens (`attention_window_size[0]`).
    public var window: Int
    public var ropeBase: Float
    /// RoPE table length of the reference encoder; later positions do not exist.
    public var maxPositions: Int

    static func parse(_ audio: [String: Any]) throws -> Realtime1EncoderConfig {
        guard audio["pe_mode"] as? String == "rope",
              audio["attention_segment_mode"] as? String == "sample",
              audio["first_layer_attention_window_size"] == nil || audio["first_layer_attention_window_size"] is NSNull,
              audio["proj_hidden_dim"] == nil || audio["proj_hidden_dim"] is NSNull,
              audio["scale_embedding"] as? Bool != true,
              (audio["n_window"] as? NSNumber)?.intValue == Realtime1Config.blockFrames / 2,
              let window = audio["attention_window_size"] as? [NSNumber], window.count == 2,
              window[0].intValue > 0, window[1].intValue == 0
        else { throw Realtime1Error.invalidConfig("audio encoder must be the causal RoPE encoder with a past-only window") }
        var fields = audio
        // The ATD names the conv batch limit `conv_block_limit`; the causal encoder does not use it.
        if fields["conv_chunksize"] == nil { fields["conv_chunksize"] = fields["conv_block_limit"] ?? 500 }
        return Realtime1EncoderConfig(
            layers: try JSONDecoder().decode(AudioEncoderConfig.self, from: JSONSerialization.data(withJSONObject: fields)),
            window: window[0].intValue,
            ropeBase: (audio["rope_base"] as? NSNumber)?.floatValue ?? 10_000,
            maxPositions: (audio["max_source_positions"] as? NSNumber)?.intValue ?? 32_000
        )
    }
}

public enum Realtime1ModelLayout: Equatable, Sendable {
    case converted
    /// The bf16 `fishaudio/realtime1-mini-thinker` snapshot; it loads by mapping tensors in memory.
    case officialSource
    case unknown
}

public func inspectRealtime1ModelDirectory(_ url: URL) -> Realtime1ModelLayout {
    guard (try? Realtime1Config.load(directory: url)) != nil else { return .unknown }
    let fm = FileManager.default
    if fm.fileExists(atPath: url.appendingPathComponent(Realtime1Convert.weightIndexFileName).path) {
        return .converted
    }
    if fm.fileExists(atPath: url.appendingPathComponent("model.safetensors.index.json").path) {
        return .officialSource
    }
    return .unknown
}
