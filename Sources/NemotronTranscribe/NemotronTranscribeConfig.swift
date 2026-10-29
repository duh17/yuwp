// Nemotron 3.5 Transcribe — checkpoint configuration.
//
// Field defaults follow mlx-audio's nemotron_transcribe/config.py (MIT), which
// reads NVIDIA's consolidated NeMo SpeechLM config.json.

import Foundation

public enum NemotronTranscribeError: LocalizedError {
    case invalidConfig(String)
    case missingWeight(String)
    case tokenizer(String)

    public var errorDescription: String? {
        switch self {
        case .invalidConfig(let message): return "Nemotron Transcribe config: \(message)"
        case .missingWeight(let key): return "Nemotron Transcribe checkpoint is missing \(key)"
        case .tokenizer(let message): return "Nemotron Transcribe tokenizer: \(message)"
        }
    }
}

struct NemotronTranscribeConfig: Sendable {
    struct Mel: Sendable {
        var sampleRate = 16_000
        var features = 128
        var nFFT = 512
        var hopLength = 160
        var winLength = 400
        var preemphasis: Float = 0.97
    }

    /// NeMo feature-stacking Transformer encoder (ASR expert and Sortformer backbone).
    struct Encoder: Sendable {
        var featIn = 128
        var dModel: Int
        var heads: Int
        var layers: Int
        var subsampling = 8
        var ffExpansion: Double = 4
        var qkvBias = false
        var qkNorm = false
        var preBlockNorm = true
        var xscaling = false
        var ropeBase: Float = 10_000
        var rotaryFraction: Double = 1

        var headDim: Int { dModel / heads }
        var rotaryDims: Int { Int(Double(headDim) * rotaryFraction) }
    }

    /// Sortformer speaker cache (AOSC) settings used by the parallel expert encoder.
    struct Speaker: Sendable {
        var speakers = 8
        var fcDModel = 512
        var tfDModel = 192
        var fifoLen = 40
        var cacheLen = 188
        var cacheUpdatePeriod = 300
        var silenceFramesPerSpeaker = 1
        var predScoreThreshold: Float = 0.25
        var maxIndex = 99_999
        var scoresBoostLatest: Float = 0.05
        var strongBoostRate: Double = 0.75
        var weakBoostRate: Double = 1.5
        var minPosScoresRate: Double = 0.5
    }

    struct Fusion: Sendable {
        /// Encoder frames per chunk (`online_inference_length`) and context on each side.
        var chunkFrames = 500
        var leftContextFrames = 50
        var rightContextFrames = 50
        /// nil: continuous speaker probabilities; otherwise the activity threshold.
        var activityThreshold: Float?
        var kernelScale: Float = 1
    }

    struct Language: Sendable {
        var vocabSize: Int
        var hiddenSize: Int
        var blockTypes: [String]
        var mambaHeads: Int
        var mambaHeadDim: Int
        var ssmStateSize: Int
        var convKernel: Int
        var groups: Int
        var attentionHeads: Int
        var kvHeads: Int
        var headDim: Int
        var experts: Int
        var expertsPerToken: Int
        var routedScalingFactor: Float
        var normTopKProb: Bool
        var normEps: Float
        var timeStepLimit: (Float, Float)

        var mambaInner: Int { mambaHeads * mambaHeadDim }
        var convDim: Int { mambaInner + 2 * groups * ssmStateSize }
    }

    var mel: Mel
    var asrEncoder: Encoder
    var speakerEncoder: Encoder
    var speaker: Speaker
    var fusion: Fusion
    var language: Language
    var outputDim: Int
    var audioLocatorTag: String
    var eosTokenIDs: [Int]
    var padTokenID: Int
    var quantizationGroupSize: Int
    var quantizationBits: Int

    static func load(from directory: URL) throws -> NemotronTranscribeConfig {
        let url = directory.appendingPathComponent("config.json")
        guard let data = FileManager.default.contents(atPath: url.path),
              let root = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
        else { throw NemotronTranscribeError.invalidConfig("cannot read \(url.path)") }
        return try NemotronTranscribeConfig(root)
    }

    init(_ root: [String: Any]) throws {
        guard root["model_type"] as? String == "nemotron_transcribe" else {
            throw NemotronTranscribeError.invalidConfig("model_type must be nemotron_transcribe")
        }
        guard (root["prompt_format"] as? String ?? "nemotron3p5") == "nemotron3p5" else {
            throw NemotronTranscribeError.invalidConfig("unsupported prompt_format")
        }
        let llm = try Self.object(root, "llm_config")
        let pe = try Self.object(root, "pe_encoder_config")
        let perception = try Self.object(root, "perception")
        guard llm["model_type"] as? String == "nemotron_h" else {
            throw NemotronTranscribeError.invalidConfig("llm_config.model_type must be nemotron_h")
        }
        guard pe["asr_encoder_type"] as? String ?? "transformer" == "transformer",
              pe["asr_normalize_type"] as? String ?? "per_feature" == "per_feature"
        else { throw NemotronTranscribeError.invalidConfig("expected the per-feature Transformer ASR encoder") }
        guard llm["moe_latent_size"] == nil || llm["moe_latent_size"] is NSNull,
              Self.int(llm, "n_group", 1) == 1
        else { throw NemotronTranscribeError.invalidConfig("grouped or latent MoE routing is not supported") }

        let preprocessor = try Self.object(perception, "preprocessor")
        let rate = Self.int(preprocessor, "sample_rate", 16_000)
        mel = Mel(
            sampleRate: rate,
            features: Self.int(preprocessor, "features", 128),
            nFFT: Self.int(preprocessor, "n_fft", 512),
            hopLength: Int(Double(rate) * Self.double(preprocessor, "window_stride", 0.01)),
            winLength: Int(Double(rate) * Self.double(preprocessor, "window_size", 0.025)),
            preemphasis: Float(Self.double(preprocessor, "preemph", 0.97))
        )
        guard rate == 16_000 else { throw NemotronTranscribeError.invalidConfig("sample_rate must be 16000") }

        asrEncoder = try Self.encoder(try Self.object(pe, "asr_encoder_cfg"))
        let diarization = try Self.object(pe, "diarization_model_cfg")
        speakerEncoder = try Self.encoder(try Self.object(diarization, "encoder"))
        guard speakerEncoder.subsampling == asrEncoder.subsampling else {
            throw NemotronTranscribeError.invalidConfig("speech and speaker encoders must share a stride")
        }
        let modules = try Self.object(diarization, "sortformer_modules")
        speaker = Speaker(
            speakers: Self.int(modules, "num_spks", 8),
            fcDModel: Self.int(modules, "fc_d_model", 512),
            tfDModel: Self.int(modules, "tf_d_model", 192),
            fifoLen: Self.int(pe, "diar_fifo_len", 40),
            cacheLen: Self.int(pe, "diar_spkcache_len", 188),
            cacheUpdatePeriod: Self.int(pe, "diar_spkcache_update_period", 300),
            silenceFramesPerSpeaker: Self.int(modules, "spkcache_sil_frames_per_spk", 1),
            predScoreThreshold: Float(Self.double(modules, "pred_score_threshold", 0.25)),
            maxIndex: Self.int(modules, "max_index", 99_999),
            scoresBoostLatest: Float(Self.double(modules, "scores_boost_latest", 0.05)),
            strongBoostRate: Self.double(modules, "strong_boost_rate", 0.75),
            weakBoostRate: Self.double(modules, "weak_boost_rate", 1.5),
            minPosScoresRate: Self.double(modules, "min_pos_scores_rate", 0.5)
        )

        let mode = pe["speaker_feature_mode"] as? String
        let threshold: Float?
        switch mode {
        case "thresholded":
            threshold = Float(Self.double(pe, "speaker_activity_threshold", -1))
            guard let threshold, (0 ... 1).contains(threshold) else {
                throw NemotronTranscribeError.invalidConfig("speaker_activity_threshold must be in [0, 1]")
            }
        case "continuous":
            threshold = nil
        default:
            throw NemotronTranscribeError.invalidConfig("unsupported speaker_feature_mode \(mode ?? "nil")")
        }
        fusion = Fusion(
            chunkFrames: Self.int(pe, "online_inference_length", 500),
            leftContextFrames: max(0, Self.int(pe, "chunk_left_context", 50)),
            rightContextFrames: max(0, Self.int(pe, "chunk_right_context", 50)),
            activityThreshold: threshold,
            kernelScale: Float(Self.double(pe, "spk_kernel_scale", 1))
        )

        let blockTypes = llm["layers_block_type"] as? [String] ?? []
        guard !blockTypes.isEmpty, blockTypes.allSatisfy({ ["mamba", "attention", "moe"].contains($0) }) else {
            throw NemotronTranscribeError.invalidConfig("layers_block_type must contain mamba, attention and moe blocks")
        }
        let hidden = Self.int(llm, "hidden_size", 0)
        let heads = Self.int(llm, "num_attention_heads", 0)
        language = Language(
            vocabSize: Self.int(llm, "vocab_size", 0),
            hiddenSize: hidden,
            blockTypes: blockTypes,
            mambaHeads: Self.int(llm, "mamba_num_heads", 0),
            mambaHeadDim: Self.int(llm, "mamba_head_dim", 0),
            ssmStateSize: Self.int(llm, "ssm_state_size", 0),
            convKernel: Self.int(llm, "conv_kernel", 4),
            groups: Self.int(llm, "n_groups", 1),
            attentionHeads: heads,
            kvHeads: Self.int(llm, "num_key_value_heads", heads),
            headDim: Self.int(llm, "head_dim", heads > 0 ? hidden / heads : 0),
            experts: Self.int(llm, "n_routed_experts", 0),
            expertsPerToken: Self.int(llm, "num_experts_per_tok", 0),
            routedScalingFactor: Float(Self.double(llm, "routed_scaling_factor", 1)),
            normTopKProb: llm["norm_topk_prob"] as? Bool ?? true,
            normEps: Float(Self.double(llm, "layer_norm_epsilon", 1e-5)),
            timeStepLimit: Self.timeStepLimit(llm["time_step_limit"])
        )
        outputDim = Self.int(perception, "output_dim", hidden)
        guard outputDim == hidden else {
            throw NemotronTranscribeError.invalidConfig("perception output_dim must equal the language model width")
        }
        audioLocatorTag = root["audio_locator_tag"] as? String ?? "<|audio|>"
        if let ids = root["eos_token_id"] as? [Int] {
            eosTokenIDs = ids
        } else {
            eosTokenIDs = [Self.int(root, "eos_token_id", 11)]
        }
        padTokenID = Self.int(root, "pad_token_id", 0)
        let quantization = root["quantization"] as? [String: Any] ?? [:]
        quantizationGroupSize = Self.int(quantization, "group_size", 64)
        quantizationBits = Self.int(quantization, "bits", 4)
    }

    private static func encoder(_ source: [String: Any]) throws -> Encoder {
        for (key, expected) in [
            ("subsampling", "feature_stacking"), ("self_attention_model", "rope"), ("attn_mode", "full"),
        ] {
            if let value = source[key] as? String, value != expected {
                throw NemotronTranscribeError.invalidConfig("unsupported encoder \(key) \(value)")
            }
        }
        let encoder = Encoder(
            featIn: int(source, "feat_in", 128),
            dModel: int(source, "d_model", 512),
            heads: int(source, "n_heads", 8),
            layers: int(source, "n_layers", 31),
            subsampling: int(source, "subsampling_factor", 8),
            ffExpansion: double(source, "ff_expansion", 4),
            qkvBias: source["qkv_bias"] as? Bool ?? false,
            qkNorm: source["qk_norm"] as? Bool ?? false,
            preBlockNorm: source["pre_block_norm"] as? Bool ?? true,
            xscaling: source["xscaling"] as? Bool ?? false,
            ropeBase: Float(double(source, "rope_base", 10_000)),
            rotaryFraction: double(source, "rotary_fraction", 1)
        )
        guard encoder.rotaryDims >= 2, encoder.rotaryDims % 2 == 0 else {
            throw NemotronTranscribeError.invalidConfig("rotary_fraction must select an even head dimension")
        }
        return encoder
    }

    private static func object(_ dict: [String: Any], _ key: String) throws -> [String: Any] {
        guard let value = dict[key] as? [String: Any] else {
            throw NemotronTranscribeError.invalidConfig("missing \(key)")
        }
        return value
    }

    private static func int(_ dict: [String: Any], _ key: String, _ fallback: Int) -> Int {
        (dict[key] as? NSNumber)?.intValue ?? fallback
    }

    private static func double(_ dict: [String: Any], _ key: String, _ fallback: Double) -> Double {
        (dict[key] as? NSNumber)?.doubleValue ?? fallback
    }

    /// NeMo serializes non-finite floats as `{"__float__": "Infinity"}`.
    private static func timeStepLimit(_ raw: Any?) -> (Float, Float) {
        guard let pair = raw as? [Any], pair.count == 2 else { return (0, .infinity) }
        func value(_ item: Any) -> Float {
            if let number = item as? NSNumber { return number.floatValue }
            if let tagged = item as? [String: Any], let text = tagged["__float__"] as? String {
                return Float(text) ?? .infinity
            }
            return .infinity
        }
        return (value(pair[0]), value(pair[1]))
    }
}
