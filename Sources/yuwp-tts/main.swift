import AVFoundation
import Foundation
@preconcurrency import MLX
import MLXLMCommon
import NativeTTS
import YuwpHTTPServerSupport

struct TTSTestOptions {
    var modelPath: String?
    var text = "Hello from Yuwp TTS."
    var textSet = false
    var outputPath = "tts-output.wav"
    var voice: String?
    var referenceAudioPath: String?
    var referenceText: String?
    /// Every `--ref-audio` / `--ref-text` in order; Drama 3 casts reference i as `<|speaker:i|>`.
    var referenceAudioPaths: [String] = []
    var referenceTexts: [String] = []
    var language: String? = "English"
    var maxTokens: Int?
    var temperature: Float?
    var topP: Float?
    var topK: Int?
    var minP: Float?
    var repetitionPenalty: Float?
    var stream = false
    var streamingInterval: Double = 0.2
    var play = false
    var transport = "stdio"
    var host = "127.0.0.1"
    var port: UInt16 = 7937
    var instruction: String?
    var genSeconds: Double?
    var thinkerPath: String?
    /// Live voice captions: yuwp-asr's realtime transcription socket.
    var captionsEndpoint: String?
    /// `serve --realtime`: only the speech-to-speech socket, no TTS model.
    var realtime = false
    var atdPath: String?
    var turnDetector: String?
    var ttsEndpoint: String?
    var idleUnloadSeconds: Double?
    var bits: Int?
    var seed: UInt64?
    var nfe: Int?
    var cfg: Float?
    var sway: Float?
    var task: String?
    var autoChunk: Bool?
    var chunkPauseMs: Double?
}

func parseOptions(_ args: [String]) -> TTSTestOptions {
    var options = TTSTestOptions()
    var i = 0
    while i < args.count {
        let arg = args[i]
        func takeValue() -> String? {
            guard i + 1 < args.count else { return nil }
            i += 1
            return args[i]
        }
        switch arg {
        case "--model": options.modelPath = takeValue()
        case "--text":
            options.text = takeValue() ?? options.text
            options.textSet = true
        case "--out", "--output": options.outputPath = takeValue() ?? options.outputPath
        case "--voice": options.voice = takeValue()
        case "--ref-audio", "--audio":
            options.referenceAudioPath = takeValue()
            if let path = options.referenceAudioPath { options.referenceAudioPaths.append(path) }
        case "--ref-text":
            options.referenceText = takeValue()
            if let text = options.referenceText { options.referenceTexts.append(text) }
        case "--language": options.language = takeValue()
        case "--max-tokens": options.maxTokens = takeValue().flatMap(Int.init)
        case "--temperature": options.temperature = takeValue().flatMap(Float.init)
        case "--top-p": options.topP = takeValue().flatMap(Float.init)
        case "--top-k": options.topK = takeValue().flatMap(Int.init)
        case "--min-p": options.minP = takeValue().flatMap(Float.init)
        case "--repetition-penalty": options.repetitionPenalty = takeValue().flatMap(Float.init)
        case "--stream": options.stream = true
        case "--streaming-interval": options.streamingInterval = takeValue().flatMap(Double.init) ?? options.streamingInterval
        case "--play": options.play = true
        case "--instruction": options.instruction = takeValue()
        case "--gen-seconds": options.genSeconds = takeValue().flatMap(Double.init)
        case "--thinker", "--qwen": options.thinkerPath = takeValue()
        case "--bits": options.bits = takeValue().flatMap(Int.init)
        case "--seed": options.seed = takeValue().flatMap(UInt64.init)
        case "--nfe": options.nfe = takeValue().flatMap(Int.init)
        case "--cfg", "--cfg-strength": options.cfg = takeValue().flatMap(Float.init)
        case "--sway": options.sway = takeValue().flatMap(Float.init)
        case "--task": options.task = takeValue()
        case "--auto-chunk": options.autoChunk = true
        case "--no-auto-chunk": options.autoChunk = false
        case "--chunk-pause-ms": options.chunkPauseMs = takeValue().flatMap(Double.init)
        case "--help", "-h":
            print("""
            Usage: yuwp-tts --model <model-dir> [options]
                   yuwp-tts serve --transport http --model <model-dir> [--host 127.0.0.1] [--port 7937]
                   yuwp-tts serve --realtime --transport http --port 7939 [--thinker <dir>] [--atd <dir>]
                                  [--tts-endpoint http://127.0.0.1:7937] [--voice elena] [--turn-detector atd|vad]
                                  [--idle-unload-seconds 600] [--captions-endpoint ws://127.0.0.1:7936/v1/realtime?intent=transcription]
                   yuwp-tts convert-auk --src <AuK-Flash-or-AuK-dir> --thinker-src <Qwen2.5-Omni-3B or auk-flash-mlx> --out <mlx-dir>
                   yuwp-tts convert-drama3 --src <fishaudio/drama-3 dir> --out <mlx-dir> [--bits 8|4]
                   yuwp-tts convert-realtime1 --src <fishaudio/realtime1-mini-thinker dir> --out <mlx-dir> [--bits 8|4]
                   yuwp-tts converse --thinker <realtime1-mlx-dir> --model <drama3-mlx-dir> --input <wav> --out <wav> [--voice <id>] [--json]
                   yuwp-tts atd --model <fishaudio/realtime1-mini-atd dir> --input <wav> [--reply A-B] [--json]

            Options:
              --text <text>                Text to synthesize (Qwen3-TTS) or instruction (AuK)
              --instruction <text>         AuK instruction-driven TTS/edit prompt
              --out <path>                 Output WAV path (default: tts-output.wav)
              --voice <description>        VoiceDesign description or CustomVoice speaker/style
              --ref-audio <path>           Reference WAV/M4A for cloning or AuK source/reference audio
              --audio <path>               Alias for --ref-audio (AuK)
              --ref-text <text>            Transcript of reference audio
                                           Drama 3: repeat --ref-audio/--ref-text pairs; pair i voices <|speaker:i|>
              --language <language>        Language, default English
              --gen-seconds <float>        AuK target duration; required for instruct TTS without --ref-audio
              --nfe <n>                    AuK Base diffusion steps (default 32; ignored on Flash)
              --cfg <float>                AuK Base CFG strength (default 2.0; ignored on Flash)
              --sway <float>               AuK Base sway coef (default -1.0; ignored on Flash)
              --task tts|edit              AuK task. tts enables sentence-preserving auto-chunk
              --auto-chunk / --no-auto-chunk  Force or forbid TTS auto-chunk (edits reject --auto-chunk)
              --chunk-pause-ms <n>         Silence between TTS chunks, default 200
              --thinker <dir>              Qwen2.5-Omni tokenizer/config or converted auk-flash-mlx dir
              --bits 8|4                   Load/quantize AuK DiT+Thinker to 8 or 4 bits (default: fp32)
              --seed <n>                   AuK latent noise seed; Drama 3 sampling seed (serve reseeds every chunk)
              --max-tokens <n>             Maximum codec tokens to generate
              --temperature <float>        Sampling temperature; 0 uses greedy decoding
              --top-p <float>              Top-p sampling threshold
              --top-k <n>                  Top-k sampling; 0 disables
              --min-p <float>              Min-p sampling threshold
              --repetition-penalty <float> Repetition penalty
              --stream                     Stream decode/write chunks instead of waiting for full decode
                                           (Qwen3-TTS and Drama 3). Drama 3 emits the first ~4 frames
                                           (~0.19s audio) then chunks of --streaming-interval.
              --streaming-interval <sec>   Target streaming chunk interval, default 0.2
              --play                       Play the generated WAV, or play chunks live with --stream
            """)
            exit(0)
        default:
            break
        }
        i += 1
    }
    return options
}

final class StreamingAudioPlayer: @unchecked Sendable {
    private let engine = AVAudioEngine()
    private let player = AVAudioPlayerNode()
    private let format: AVAudioFormat
    private let lock = NSLock()
    private var scheduledChunks = 0
    private var completedChunks = 0

    init(sampleRate: Int) throws {
        guard let format = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: Double(sampleRate),
            channels: 1,
            interleaved: false
        ) else {
            throw NSError(domain: "tts-test", code: 1, userInfo: [NSLocalizedDescriptionKey: "Failed to create audio playback format"])
        }
        self.format = format
        engine.attach(player)
        engine.connect(player, to: engine.mainMixerNode, format: format)
        try engine.start()
        player.play()
    }

    func schedule(samples: [Float]) throws {
        guard !samples.isEmpty else { return }
        guard let buffer = AVAudioPCMBuffer(
            pcmFormat: format,
            frameCapacity: AVAudioFrameCount(samples.count)
        ) else {
            throw NSError(domain: "tts-test", code: 2, userInfo: [NSLocalizedDescriptionKey: "Failed to create audio playback buffer"])
        }
        buffer.frameLength = AVAudioFrameCount(samples.count)
        guard let channel = buffer.floatChannelData?[0] else {
            throw NSError(domain: "tts-test", code: 3, userInfo: [NSLocalizedDescriptionKey: "Failed to access audio playback buffer"])
        }
        samples.withUnsafeBufferPointer { source in
            if let baseAddress = source.baseAddress {
                channel.update(from: baseAddress, count: samples.count)
            }
        }

        lock.lock()
        scheduledChunks += 1
        lock.unlock()

        player.scheduleBuffer(buffer, completionCallbackType: .dataPlayedBack) { [weak self] _ in
            guard let self else { return }
            lock.lock()
            completedChunks += 1
            lock.unlock()
        }
    }

    private func isComplete() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return scheduledChunks > 0 && completedChunks >= scheduledChunks
    }

    func waitUntilComplete() async {
        while true {
            if isComplete() { break }
            try? await Task.sleep(nanoseconds: 50_000_000)
        }
    }

    func stop() {
        player.stop()
        engine.stop()
    }
}

struct TTSServeRequest: Decodable {
    var id: String?
    var text: String?
    var instruction: String?
    var out: String?
    var temperature: Float?
    var topP: Float?
    var topK: Int?
    var minP: Float?
    var repetitionPenalty: Float?
    var maxTokens: Int?
    var streamingInterval: Double?
    var emitChunks: Bool?
    var refAudio: String?
    var genSeconds: Double?
    var task: String?
    var mode: String?
    var autoChunk: Bool?
    var nfe: Int?
    var cfg: Float?
    var cfgStrength: Float?
    var sway: Float?
    var chunkPauseMs: Double?
    var interChunkPauseSeconds: Double?
    var chunkTargetCharacters: Int?
    var chunkHardCharacterLimit: Int?

    enum CodingKeys: String, CodingKey {
        case id, text, instruction, out, temperature, topP, topK, minP, repetitionPenalty, maxTokens, streamingInterval, emitChunks
        case refAudio = "ref_audio"
        case genSeconds = "gen_seconds"
        case task, mode, nfe, cfg, sway
        case autoChunk = "auto_chunk"
        case cfgStrength = "cfg_strength"
        case chunkPauseMs = "chunk_pause_ms"
        case interChunkPauseSeconds = "inter_chunk_pause_seconds"
        case chunkTargetCharacters = "chunk_target_characters"
        case chunkHardCharacterLimit = "chunk_hard_character_limit"
    }
}

struct OpenAISpeechRequest: Decodable, Sendable {
    var model: String?
    var input: String?
    var voice: String?
    var voiceId: String?
    var responseFormat: String?
    var speed: Double?
    var temperature: Float?
    var topP: Float?
    var topK: Int?
    var minP: Float?
    var repetitionPenalty: Float?
    var maxTokens: Int?
    var stream: Bool?
    /// OpenAI `stream_format` for `response_format: "pcm"`: only `audio` (raw chunks), never `sse`.
    var streamFormat: String?
    var streamingInterval: Double?
    var instructions: String?
    var optimizeInstructions: Bool?
    var lowLatency: Bool?
    var chunkTargetCharacters: Int?
    var chunkHardCharacterLimit: Int?
    var instruction: String?
    var genSeconds: Double?
    var refAudio: String?
    var task: String?
    var mode: String?
    var autoChunk: Bool?
    var nfe: Int?
    var cfg: Float?
    var cfgStrength: Float?
    var sway: Float?
    var chunkPauseMs: Double?
    var interChunkPauseSeconds: Double?
    /// Drama 3 cast: saved voice i speaks `<|speaker:i|>`. Overrides `voice`.
    var voices: [String]?

    enum CodingKeys: String, CodingKey {
        case model
        case input
        case voice
        case voices
        case voiceId = "voice_id"
        case responseFormat = "response_format"
        case speed
        case temperature
        case topP = "top_p"
        case topK = "top_k"
        case minP = "min_p"
        case repetitionPenalty = "repetition_penalty"
        case maxTokens = "max_tokens"
        case stream
        case streamFormat = "stream_format"
        case streamingInterval = "streaming_interval"
        case instructions
        case optimizeInstructions = "optimize_instructions"
        case lowLatency = "low_latency"
        case chunkTargetCharacters = "chunk_target_characters"
        case chunkHardCharacterLimit = "chunk_hard_character_limit"
        case instruction
        case genSeconds = "gen_seconds"
        case refAudio = "ref_audio"
        case task, mode, nfe, cfg, sway
        case autoChunk = "auto_chunk"
        case cfgStrength = "cfg_strength"
        case chunkPauseMs = "chunk_pause_ms"
        case interChunkPauseSeconds = "inter_chunk_pause_seconds"
    }

    var resolvedCFG: Float? { cfgStrength ?? cfg }

    var resolvedPauseSeconds: Double? {
        if let interChunkPauseSeconds { return interChunkPauseSeconds }
        if let chunkPauseMs { return chunkPauseMs / 1000 }
        return nil
    }
}

struct VoicePreviewRequest: Decodable, Sendable {
    var input: String?
    var temperature: Float?
    var topP: Float?
    var topK: Int?
    var minP: Float?
    var repetitionPenalty: Float?
    var maxTokens: Int?
    var streamingInterval: Double?

    enum CodingKeys: String, CodingKey {
        case input
        case temperature
        case topP = "top_p"
        case topK = "top_k"
        case minP = "min_p"
        case repetitionPenalty = "repetition_penalty"
        case maxTokens = "max_tokens"
        case streamingInterval = "streaming_interval"
    }
}

struct QwenVoiceDesignRequest: Decodable, Sendable {
    struct Input: Decodable, Sendable {
        var action: String?
        var targetModel: String?
        var voicePrompt: String
        var previewText: String?
        var preferredName: String?
        var language: String?

        enum CodingKeys: String, CodingKey {
            case action
            case targetModel = "target_model"
            case voicePrompt = "voice_prompt"
            case previewText = "preview_text"
            case preferredName = "preferred_name"
            case language
        }
    }

    struct Parameters: Decodable, Sendable {
        var sampleRate: Int?
        var responseFormat: String?
        var temperature: Float?
        var topP: Float?
        var topK: Int?
        var minP: Float?
        var repetitionPenalty: Float?
        var maxTokens: Int?
        var streamingInterval: Double?

        enum CodingKeys: String, CodingKey {
            case sampleRate = "sample_rate"
            case responseFormat = "response_format"
            case temperature
            case topP = "top_p"
            case topK = "top_k"
            case minP = "min_p"
            case repetitionPenalty = "repetition_penalty"
            case maxTokens = "max_tokens"
            case streamingInterval = "streaming_interval"
        }
    }

    var model: String
    var input: Input
    var parameters: Parameters?
}

func codableJSONResponse<T: Encodable>(status: Int, _ value: T) -> HTTPResponse {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys]
    guard let data = try? encoder.encode(value) else {
        return jsonResponse(status: 500, ["error": "failed to encode response"])
    }
    return HTTPResponse(status: status, contentType: "application/json", body: data)
}

func codableJSONObject<T: Encodable>(_ value: T) -> Any? {
    guard let data = try? JSONEncoder().encode(value) else { return nil }
    return try? JSONSerialization.jsonObject(with: data)
}

private let longFormChunkTargetCharacters = 220
private let longFormChunkHardCharacterLimit = 320

func combinedVoicePrompt(_ voice: String?, instructions: String?) -> String? {
    let trimmedVoice = voice?.trimmingCharacters(in: .whitespacesAndNewlines)
    let trimmedInstructions = instructions?.trimmingCharacters(in: .whitespacesAndNewlines)
    switch (trimmedVoice?.isEmpty == false ? trimmedVoice : nil, trimmedInstructions?.isEmpty == false ? trimmedInstructions : nil) {
    case let (voice?, instructions?):
        return "\(voice)\nDelivery instructions: \(instructions)"
    case let (voice?, nil):
        return voice
    case let (nil, instructions?):
        return instructions
    case (nil, nil):
        return nil
    }
}

func synthesisTextChunks(for text: String, request: OpenAISpeechRequest? = nil) -> [String] {
    let lowLatency = request?.lowLatency == true
    let target = request?.chunkTargetCharacters ?? (lowLatency ? 80 : longFormChunkTargetCharacters)
    let hardLimit = request?.chunkHardCharacterLimit ?? (lowLatency ? 140 : longFormChunkHardCharacterLimit)
    let chunks = lowLatency
        ? lowLatencyTextChunks(text, targetCharacters: target, hardCharacterLimit: hardLimit)
        : LongFormTTSChunker.chunk(text, targetCharacters: target, hardCharacterLimit: hardLimit)
    return chunks.isEmpty ? [text] : chunks
}

func lowLatencyTextChunks(_ text: String, targetCharacters: Int, hardCharacterLimit: Int) -> [String] {
    let normalized = text
        .replacingOccurrences(of: #"\s+"#, with: " ", options: .regularExpression)
        .trimmingCharacters(in: .whitespacesAndNewlines)
    guard !normalized.isEmpty else { return [] }

    var chunks: [String] = []
    var current = ""
    let softBreaks: Set<Character> = [",", ";", ":", "—", "，", "；", "：", "、"]
    let hardBreaks: Set<Character> = [".", "!", "?", "。", "！", "？", "\n"]

    func flush() {
        let trimmed = current.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmed.isEmpty { chunks.append(trimmed) }
        current = ""
    }

    for character in normalized {
        current.append(character)
        if hardBreaks.contains(character) || (softBreaks.contains(character) && current.count >= targetCharacters) || current.count >= hardCharacterLimit {
            flush()
        }
    }
    flush()
    return chunks
}

final class TTSHTTPState: @unchecked Sendable {
    let model: Qwen3TTSModel
    let modelName: String
    let loadSeconds: TimeInterval
    let refAudio: MLXArray?
    let refText: String?
    let language: String?
    let defaultVoice: String?
    let conditioning: Qwen3TTSModel.Qwen3TTSReferenceConditioning?
    let voiceLibrary: VoiceLibrary
    let defaultGenerationParameters: GenerateParameters
    let defaultStreamingInterval: Double
    private let synthesisGate = InferenceGate()
    private var voiceConditioningCache: [String: Qwen3TTSModel.Qwen3TTSReferenceConditioning] = [:]

    init(
        model: Qwen3TTSModel,
        modelName: String,
        loadSeconds: TimeInterval,
        refAudio: MLXArray?,
        refText: String?,
        language: String?,
        defaultVoice: String?,
        conditioning: Qwen3TTSModel.Qwen3TTSReferenceConditioning?,
        voiceLibrary: VoiceLibrary,
        defaultGenerationParameters: GenerateParameters,
        defaultStreamingInterval: Double
    ) {
        self.model = model
        self.modelName = modelName
        self.loadSeconds = loadSeconds
        self.refAudio = refAudio
        self.refText = refText
        self.language = language
        self.defaultVoice = defaultVoice
        self.conditioning = conditioning
        self.voiceLibrary = voiceLibrary
        self.defaultGenerationParameters = defaultGenerationParameters
        self.defaultStreamingInterval = defaultStreamingInterval
    }

    func infoResponse() -> HTTPResponse {
        jsonResponse(status: 200, [
            "status": "ready",
            "service": "yuwp-tts",
            "model": modelName,
            "sample_rate": model.sampleRate,
            "has_reference_conditioning": conditioning != nil,
            "load_seconds": loadSeconds,
            "memory": mlxMemoryInfo(),
        ])
    }

    func speechResponse(_ speechRequest: OpenAISpeechRequest) async -> HTTPResponse {
        await synthesisGate.enter()

        do {
            let voiceContext = try resolveVoiceContext(for: speechRequest)
            let generationParameters = generationParameters(for: speechRequest, voice: voiceContext.record)
            let textChunks = synthesisTextChunks(for: speechRequest.input ?? "", request: speechRequest)
            var samples: [Float] = []

            for textChunk in textChunks {
                let audio = if let conditioning = voiceContext.conditioning {
                    try await model.generate(
                        text: textChunk,
                        conditioning: conditioning,
                        instruct: speechRequest.instructions,
                        generationParameters: generationParameters
                    )
                } else {
                    try await model.generate(
                        text: textChunk,
                        voice: voicePrompt(for: voiceContext, instructions: speechRequest.instructions),
                        refAudio: voiceContext.refAudio,
                        refText: voiceContext.refText,
                        language: voiceContext.language,
                        generationParameters: generationParameters
                    )
                }
                MLX.eval(audio)
                samples.append(contentsOf: audio.asArray(Float.self))
            }

            let outputPath = "/tmp/yuwp-tts-http-\(UUID().uuidString).wav"
            try AudioUtils.writeWavFile(
                samples: samples,
                sampleRate: Double(model.sampleRate),
                fileURL: URL(fileURLWithPath: outputPath)
            )
            let data = try Data(contentsOf: URL(fileURLWithPath: outputPath))
            try? FileManager.default.removeItem(atPath: outputPath)
            await synthesisGate.leave()
            return binaryResponse(status: 200, body: data, contentType: "audio/wav")
        } catch {
            await synthesisGate.leave()
            return jsonResponse(status: 500, ["error": error.localizedDescription])
        }
    }

    func streamingSpeechResponse(_ speechRequest: OpenAISpeechRequest) -> HTTPResponse {
        streamingResponse(status: 200, contentType: "application/x-ndjson; charset=utf-8") { writer in
            let semaphore = DispatchSemaphore(value: 0)
            Task {
                await self.writeSpeechStream(speechRequest, to: writer)
                semaphore.signal()
            }
            semaphore.wait()
        }
    }

    private var voiceBackend: VoiceBackend { .qwen(modelType: model.ttsModelType) }

    func audioVoicesResponse(_ request: HTTPRequest) -> HTTPResponse {
        compatibleVoicesResponse(
            request: request,
            library: voiceLibrary,
            backend: voiceBackend,
            builtInSpeakers: model.speakerNames
        )
    }

    private struct PCMJob: @unchecked Sendable {
        var voiceContext: VoiceContext
        var generationParameters: GenerateParameters
        var textChunks: [String]
        var instructions: String?
        var streamingInterval: Double
    }

    /// `response_format: "pcm"`: the job is prepared inside the gate, so input and voice errors are
    /// JSON before the 200; then raw PCM16 streams as the model generates. The gate is held until
    /// the stream ends or the client leaves.
    func pcmSpeechResponse(_ speechRequest: OpenAISpeechRequest) async -> HTTPResponse {
        if let rejection = pcmInputRejection(speechRequest) { return rejection.response }
        await synthesisGate.enter()
        let job: PCMJob
        do {
            let voiceContext = try resolvePCMVoiceContext(for: speechRequest)
            job = PCMJob(
                voiceContext: voiceContext,
                generationParameters: generationParameters(for: speechRequest, voice: voiceContext.record),
                textChunks: synthesisTextChunks(for: speechRequest.input ?? "", request: speechRequest),
                instructions: speechRequest.instructions,
                streamingInterval: speechRequest.streamingInterval ?? defaultStreamingInterval
            )
        } catch {
            await synthesisGate.leave()
            return speechRejection(for: error).response
        }
        return streamingResponse(status: 200, contentType: "audio/pcm") { writer in
            let semaphore = DispatchSemaphore(value: 0)
            Task {
                await self.writePCM(job, to: writer)
                await self.synthesisGate.leave()
                semaphore.signal()
            }
            semaphore.wait()
        }
    }

    /// A saved voice must exist and suit this model. A `voice` not shaped like a library id stays a
    /// free-text voice prompt; on a CustomVoice model an id-shaped one may also be a built-in speaker.
    private func resolvePCMVoiceContext(for speechRequest: OpenAISpeechRequest) throws -> VoiceContext {
        guard let voiceID = speechRequest.voiceId ?? speechRequest.voice.flatMap({ VoiceLibrary.isValidID($0) ? $0 : nil }) else {
            return try resolveVoiceContext(for: speechRequest)
        }
        if let record = try voiceLibrary.get(voiceID) {
            guard voiceLibrary.isUsable(record, backend: voiceBackend) else {
                throw SpeechRejection(
                    status: 400,
                    message: "voice '\(voiceID)' cannot be spoken by this \(model.ttsModelType) model",
                    param: "voice"
                )
            }
            return try resolveVoiceContext(for: record)
        }
        guard speechRequest.voiceId == nil, model.speakerNames.contains(voiceID) else {
            throw SpeechRejection(status: 400, message: "unknown voice '\(voiceID)'", param: "voice")
        }
        return try resolveVoiceContext(for: speechRequest)
    }

    private func writePCM(_ job: PCMJob, to writer: HTTPStreamWriter) async {
        await streamPCM(writer: writer, sourceRate: model.sampleRate, label: "yuwp-tts") { emit in
            // Leaving the event loop drops the stream, which cancels its producer at the next token
            // step; wait for it before the gate is released.
            defer { model.waitUntilStreamIdle() }
            for textChunk in job.textChunks {
                if writer.isClosed { return }
                let stream = if let conditioning = job.voiceContext.conditioning {
                    model.generateStream(
                        text: textChunk,
                        conditioning: conditioning,
                        instruct: job.instructions,
                        generationParameters: job.generationParameters,
                        streamingInterval: job.streamingInterval
                    )
                } else {
                    model.generateStream(
                        text: textChunk,
                        voice: voicePrompt(for: job.voiceContext, instructions: job.instructions),
                        refAudio: job.voiceContext.refAudio,
                        refText: job.voiceContext.refText,
                        language: job.voiceContext.language,
                        generationParameters: job.generationParameters,
                        streamingInterval: job.streamingInterval
                    )
                }
                for try await event in stream {
                    if writer.isClosed { return }
                    guard case .audio(let audioChunk) = event else { continue }
                    MLX.eval(audioChunk)
                    if !emit(audioChunk.asArray(Float.self)) { return }
                }
            }
        }
    }

    private struct VoiceContext {
        var record: VoiceRecord?
        var voice: String?
        var refAudio: MLXArray?
        var refText: String?
        var language: String?
        var conditioning: Qwen3TTSModel.Qwen3TTSReferenceConditioning?
    }

    private func voicePrompt(for voiceContext: VoiceContext, instructions: String?) -> String? {
        if model.isCustomVoiceModel {
            // CustomVoice checkpoints expect this field to be an exact speaker/style id.
            return voiceContext.voice
        }
        return combinedVoicePrompt(voiceContext.voice, instructions: instructions)
    }

    private func generationParameters(for speechRequest: OpenAISpeechRequest, voice: VoiceRecord? = nil) -> GenerateParameters {
        var generationParameters = defaultGenerationParameters
        if let defaults = voice?.defaults {
            if let maxTokens = defaults.maxTokens { generationParameters.maxTokens = maxTokens }
            if let temperature = defaults.temperature { generationParameters.temperature = temperature }
            if let topP = defaults.topP { generationParameters.topP = topP }
            if let topK = defaults.topK { generationParameters.topK = topK }
            if let minP = defaults.minP { generationParameters.minP = minP }
            if let repetitionPenalty = defaults.repetitionPenalty { generationParameters.repetitionPenalty = repetitionPenalty }
        }
        if let maxTokens = speechRequest.maxTokens { generationParameters.maxTokens = maxTokens }
        if let temperature = speechRequest.temperature { generationParameters.temperature = temperature }
        if let topP = speechRequest.topP { generationParameters.topP = topP }
        if let topK = speechRequest.topK { generationParameters.topK = topK }
        if let minP = speechRequest.minP { generationParameters.minP = minP }
        if let repetitionPenalty = speechRequest.repetitionPenalty { generationParameters.repetitionPenalty = repetitionPenalty }
        return generationParameters
    }

    private func resolveVoiceContext(for speechRequest: OpenAISpeechRequest) throws -> VoiceContext {
        if let explicitVoiceID = speechRequest.voiceId {
            guard let record = try voiceLibrary.get(explicitVoiceID) else { throw VoiceLibraryError.notFound }
            return try resolveVoiceContext(for: record)
        }

        if let voice = speechRequest.voice,
           VoiceLibrary.isValidID(voice),
           let record = try voiceLibrary.get(voice) {
            return try resolveVoiceContext(for: record)
        }

        return VoiceContext(
            record: nil,
            voice: speechRequest.voice ?? defaultVoice,
            refAudio: refAudio,
            refText: refText,
            language: language,
            conditioning: conditioning
        )
    }

    private func resolveVoiceContext(for record: VoiceRecord) throws -> VoiceContext {
        // A CustomVoice speaker is the record's `voice`; a design prompt is not a speaker id.
        let resolvedVoice = model.isCustomVoiceModel
            ? record.voice ?? defaultVoice
            : record.prompt ?? record.voice ?? defaultVoice
        let resolvedLanguage = record.language ?? language
        guard let referenceURL = voiceLibrary.referenceAudioURL(for: record) else {
            return VoiceContext(
                record: record,
                voice: resolvedVoice,
                refAudio: nil,
                refText: nil,
                language: resolvedLanguage,
                conditioning: nil
            )
        }

        let audio: MLXArray
        do {
            (_, audio) = try loadAudioArray(from: referenceURL, sampleRate: model.sampleRate)
        } catch {
            throw SpeechRejection(
                status: 400,
                message: "voice '\(record.id)' reference audio could not be read: \(error.localizedDescription)",
                param: "voice"
            )
        }
        if let referenceText = record.referenceText {
            if let cached = voiceConditioningCache[record.id] {
                return VoiceContext(
                    record: record,
                    voice: resolvedVoice,
                    refAudio: audio,
                    refText: referenceText,
                    language: resolvedLanguage,
                    conditioning: cached
                )
            }
            let prepared = try model.prepareReferenceConditioning(
                refAudio: audio,
                refText: referenceText,
                language: resolvedLanguage
            )
            voiceConditioningCache[record.id] = prepared
            return VoiceContext(
                record: record,
                voice: resolvedVoice,
                refAudio: audio,
                refText: referenceText,
                language: resolvedLanguage,
                conditioning: prepared
            )
        }

        return VoiceContext(
            record: record,
            voice: resolvedVoice,
            refAudio: audio,
            refText: nil,
            language: resolvedLanguage,
            conditioning: nil
        )
    }

    private func writeSpeechStream(_ speechRequest: OpenAISpeechRequest, to writer: HTTPStreamWriter) async {
        let streamingInterval = speechRequest.streamingInterval ?? defaultStreamingInterval
        let synthStart = Date()

        writeJSONLine([
            "event": "metadata",
            "format": "pcm_s16le",
            "sample_rate": model.sampleRate,
            "channels": 1,
            "encoding": "base64",
        ], to: writer)

        await synthesisGate.enter()

        do {
            var firstAudioTime: TimeInterval?
            var chunkCount = 0
            var totalSamples = 0
            var tokenCount = 0
            var generationInfo: AudioGenerationInfo?
            let voiceContext = try resolveVoiceContext(for: speechRequest)
            let generationParameters = generationParameters(for: speechRequest, voice: voiceContext.record)
            let textChunks = synthesisTextChunks(for: speechRequest.input ?? "", request: speechRequest)

            // The client may hang up while queued or mid-stream. Leaving the event loop drops the
            // stream, which cancels its producer at the next token step.
            textLoop: for textChunk in textChunks {
                if writer.isClosed { break }
                let stream = if let conditioning = voiceContext.conditioning {
                    model.generateStream(
                        text: textChunk,
                        conditioning: conditioning,
                        instruct: speechRequest.instructions,
                        generationParameters: generationParameters,
                        streamingInterval: streamingInterval
                    )
                } else {
                    model.generateStream(
                        text: textChunk,
                        voice: voicePrompt(for: voiceContext, instructions: speechRequest.instructions),
                        refAudio: voiceContext.refAudio,
                        refText: voiceContext.refText,
                        language: voiceContext.language,
                        generationParameters: generationParameters,
                        streamingInterval: streamingInterval
                    )
                }

                for try await event in stream {
                    if writer.isClosed { break textLoop }
                    switch event {
                    case .token:
                        tokenCount += 1
                    case .info(let info):
                        generationInfo = info
                    case .audio(let audioChunk):
                        MLX.eval(audioChunk)
                        let samples = audioChunk.asArray(Float.self)
                        guard !samples.isEmpty else { continue }
                        if firstAudioTime == nil {
                            firstAudioTime = Date().timeIntervalSince(synthStart)
                        }
                        chunkCount += 1
                        totalSamples += samples.count
                        writeJSONLine([
                            "event": "audio",
                            "chunk": chunkCount,
                            "samples": samples.count,
                            "seconds": Double(samples.count) / Double(model.sampleRate),
                            "elapsed_seconds": Date().timeIntervalSince(synthStart),
                            "audio": pcm16Base64(samples: samples),
                        ], to: writer)
                    }
                }
            }
            // The next request must not share MLX with a cancelled producer still finishing its step.
            model.waitUntilStreamIdle()

            writeJSONLine([
                "event": "done",
                "first_audio_seconds": firstAudioTime ?? -1,
                "audio_duration_seconds": Double(totalSamples) / Double(model.sampleRate),
                "wall_seconds": Date().timeIntervalSince(synthStart),
                "chunks": chunkCount,
                "tokens": tokenCount,
                "tokens_per_second": generationInfo?.tokensPerSecond ?? 0,
                "peak_memory_gb": generationInfo?.peakMemoryUsage ?? 0,
            ], to: writer)
            await synthesisGate.leave()
        } catch {
            model.waitUntilStreamIdle()
            await synthesisGate.leave()
            writeJSONLine(["event": "error", "error": error.localizedDescription], to: writer)
        }
    }

    private func writeJSONLine(_ object: [String: Any], to writer: HTTPStreamWriter) {
        guard JSONSerialization.isValidJSONObject(object),
              var data = try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
        else { return }
        data.append(0x0A)
        writer.write(data)
    }

    func voicesResponse(request: HTTPRequest, pathComponents: [String]) -> HTTPResponse {
        voiceLibraryResponse(voiceLibrary, request: request, pathComponents: pathComponents) { voiceID in
            voiceConditioningCache.removeValue(forKey: voiceID)
        }
    }

    func qwenVoiceDesignResponse(body: Data) async -> HTTPResponse {
        do {
            let request = try JSONDecoder().decode(QwenVoiceDesignRequest.self, from: body)
            guard request.model == "qwen-voice-design" else {
                return jsonResponse(status: 400, ["error": "model must be qwen-voice-design"])
            }
            guard (request.input.action ?? "create") == "create" else {
                return jsonResponse(status: 400, ["error": "only action=create is supported"])
            }

            let responseFormat = request.parameters?.responseFormat?.lowercased() ?? "wav"
            guard responseFormat == "wav" else {
                return jsonResponse(status: 400, ["error": "unsupported response_format '\(responseFormat)'; only wav is currently supported"])
            }
            if let sampleRate = request.parameters?.sampleRate, sampleRate != model.sampleRate {
                return jsonResponse(status: 400, ["error": "unsupported sample_rate \(sampleRate); only \(model.sampleRate) is currently supported"])
            }

            let id = request.input.preferredName ?? "designed-voice-\(String(UUID().uuidString.prefix(8)).lowercased())"
            let previewText = request.input.previewText ?? "Hello. This is a short preview of this Yuwp voice."
            let defaults = VoiceGenerationDefaults(
                temperature: request.parameters?.temperature,
                topP: request.parameters?.topP,
                topK: request.parameters?.topK,
                minP: request.parameters?.minP,
                repetitionPenalty: request.parameters?.repetitionPenalty,
                maxTokens: request.parameters?.maxTokens,
                streamingInterval: request.parameters?.streamingInterval
            )
            let create = VoiceCreateRequest(
                id: id,
                name: id,
                kind: "design",
                prompt: request.input.voicePrompt,
                voice: nil,
                language: request.input.language,
                referenceText: nil,
                referenceAudioBase64: nil,
                referenceAudioExtension: nil,
                tags: ["qwen-voice-design", request.input.targetModel ?? "qwen3-tts-vd"],
                defaults: defaults
            )
            let record = try voiceLibrary.create(create)

            do {
                let speechRequest = OpenAISpeechRequest(
                    model: request.input.targetModel ?? request.model,
                    input: previewText,
                    voice: nil,
                    voiceId: record.id,
                    responseFormat: responseFormat,
                    speed: nil,
                    temperature: request.parameters?.temperature,
                    topP: request.parameters?.topP,
                    topK: request.parameters?.topK,
                    minP: request.parameters?.minP,
                    repetitionPenalty: request.parameters?.repetitionPenalty,
                    maxTokens: request.parameters?.maxTokens,
                    stream: false,
                    streamingInterval: request.parameters?.streamingInterval,
                    instructions: nil,
                    optimizeInstructions: nil,
                    lowLatency: nil,
                    chunkTargetCharacters: nil,
                    chunkHardCharacterLimit: nil,
                    instruction: nil,
                    genSeconds: nil,
                    refAudio: nil
                )
                let response = await speechResponse(speechRequest)
                guard response.status == 200 else {
                    try? voiceLibrary.delete(id: record.id)
                    return response
                }
                let previewURL = try voiceLibrary.previewURL(for: record.id)
                try response.body.write(to: previewURL, options: [.atomic])
                _ = try voiceLibrary.markPreview(id: record.id)
                _ = try voiceLibrary.promotePreviewToReference(id: record.id, referenceText: previewText, overwriteExisting: false)
                voiceConditioningCache.removeValue(forKey: record.id)
                return jsonResponse(status: 200, [
                    "output": [
                        "voice": record.id,
                        "preview_audio": [
                            "data": response.body.base64EncodedString(),
                            "format": responseFormat,
                            "sample_rate": model.sampleRate,
                        ],
                    ],
                    "usage": ["characters": previewText.count],
                ])
            } catch {
                try? voiceLibrary.delete(id: record.id)
                throw error
            }
        } catch VoiceLibraryError.conflict(let message) {
            return jsonResponse(status: 409, ["error": message])
        } catch {
            return jsonResponse(status: 400, ["error": error.localizedDescription])
        }
    }

    func previewResponse(voiceID: String, body: Data) async -> HTTPResponse {
        do {
            let request = if body.isEmpty {
                VoicePreviewRequest(
                    input: nil,
                    temperature: nil,
                    topP: nil,
                    topK: nil,
                    minP: nil,
                    repetitionPenalty: nil,
                    maxTokens: nil,
                    streamingInterval: nil
                )
            } else {
                try JSONDecoder().decode(VoicePreviewRequest.self, from: body)
            }
            let speechRequest = OpenAISpeechRequest(
                model: "yuwp-tts",
                input: request.input ?? "Hello. This is a short preview of this Yuwp voice.",
                voice: nil,
                voiceId: voiceID,
                responseFormat: "wav",
                speed: nil,
                temperature: request.temperature,
                topP: request.topP,
                topK: request.topK,
                minP: request.minP,
                repetitionPenalty: request.repetitionPenalty,
                maxTokens: request.maxTokens,
                stream: false,
                streamingInterval: request.streamingInterval,
                instructions: nil,
                optimizeInstructions: nil,
                lowLatency: nil,
                chunkTargetCharacters: nil,
                chunkHardCharacterLimit: nil,
                instruction: nil,
                genSeconds: nil,
                refAudio: nil
            )
            let response = await speechResponse(speechRequest)
            guard response.status == 200 else { return response }
            let previewURL = try voiceLibrary.previewURL(for: voiceID)
            try response.body.write(to: previewURL, options: [.atomic])
            _ = try voiceLibrary.markPreview(id: voiceID)
            _ = try voiceLibrary.promotePreviewToReference(
                id: voiceID,
                referenceText: speechRequest.input ?? "",
                overwriteExisting: false
            )
            voiceConditioningCache.removeValue(forKey: voiceID)
            return response
        } catch VoiceLibraryError.notFound {
            return jsonResponse(status: 404, ["error": "voice not found"])
        } catch VoiceLibraryError.invalidReferenceAudio {
            return jsonResponse(status: 400, ["error": "invalid preview reference audio"])
        } catch {
            return jsonResponse(status: 400, ["error": error.localizedDescription])
        }
    }
}

func emitJSON(_ object: [String: Any]) {
    guard JSONSerialization.isValidJSONObject(object),
          let data = try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
    else {
        return
    }
    FileHandle.standardOutput.write(data)
    FileHandle.standardOutput.write(Data([0x0A]))
}

func parseServeOptions(_ args: [String]) -> TTSTestOptions {
    var options = TTSTestOptions()
    var portGiven = false
    var i = 0
    while i < args.count {
        let arg = args[i]
        func takeValue() -> String? {
            guard i + 1 < args.count else { return nil }
            i += 1
            return args[i]
        }
        switch arg {
        case "--model": options.modelPath = takeValue()
        case "--voice": options.voice = takeValue()
        case "--ref-audio", "--audio": options.referenceAudioPath = takeValue()
        case "--ref-text": options.referenceText = takeValue()
        case "--language": options.language = takeValue()
        case "--temperature": options.temperature = takeValue().flatMap(Float.init)
        case "--top-p": options.topP = takeValue().flatMap(Float.init)
        case "--top-k": options.topK = takeValue().flatMap(Int.init)
        case "--min-p": options.minP = takeValue().flatMap(Float.init)
        case "--repetition-penalty": options.repetitionPenalty = takeValue().flatMap(Float.init)
        case "--max-tokens": options.maxTokens = takeValue().flatMap(Int.init)
        case "--streaming-interval": options.streamingInterval = takeValue().flatMap(Double.init) ?? options.streamingInterval
        case "--transport": options.transport = takeValue() ?? options.transport
        case "--host": options.host = takeValue() ?? options.host
        case "--port": options.port = takeValue().flatMap(UInt16.init) ?? options.port
        case "--instruction": options.instruction = takeValue()
        case "--gen-seconds": options.genSeconds = takeValue().flatMap(Double.init)
        case "--thinker", "--qwen": options.thinkerPath = takeValue()
        case "--captions-endpoint": options.captionsEndpoint = takeValue()
        case "--realtime": options.realtime = true
        case "--atd": options.atdPath = takeValue()
        case "--turn-detector": options.turnDetector = takeValue()
        case "--tts-endpoint": options.ttsEndpoint = takeValue()
        case "--idle-unload-seconds": options.idleUnloadSeconds = takeValue().flatMap(Double.init)
        case "--bits": options.bits = takeValue().flatMap(Int.init)
        case "--seed": options.seed = takeValue().flatMap(UInt64.init)
        case "--nfe": options.nfe = takeValue().flatMap(Int.init)
        case "--cfg", "--cfg-strength": options.cfg = takeValue().flatMap(Float.init)
        case "--sway": options.sway = takeValue().flatMap(Float.init)
        case "--task": options.task = takeValue()
        case "--auto-chunk": options.autoChunk = true
        case "--no-auto-chunk": options.autoChunk = false
        case "--chunk-pause-ms": options.chunkPauseMs = takeValue().flatMap(Double.init)
        default: break
        }
        if arg == "--port" { portGiven = true }
        i += 1
    }
    if options.realtime, !portGiven { options.port = RealtimeVoiceServer.defaultPort }
    return options
}

/// Fail fast when the port is already taken. Binding happens after the model load in the HTTP
/// server, so without this a second `yuwp-tts serve` pays a full model load (up to ~40 GB for
/// Drama 3) only to die on `bind()`. launchd restarts on a throttle, so that cost repeats.
func requirePortAvailable(host: String, port: UInt16) throws {
    let fd = socket(AF_INET, SOCK_STREAM, 0)
    guard fd >= 0 else { return }
    defer { close(fd) }
    var addr = sockaddr_in()
    addr.sin_family = sa_family_t(AF_INET)
    addr.sin_port = port.bigEndian
    // inet_addr() cannot fail distinguishably: a hostname or IPv6 literal maps to INADDR_NONE
    // and the check would silently pass, then bind() dies after the model load. Be strict.
    let parsed = withUnsafeMutablePointer(to: &addr.sin_addr) { inet_pton(AF_INET, host, $0) }
    guard parsed == 1 else {
        throw AudioGenerationError.invalidInput(
            "--host must be a numeric IPv4 address for the port check, got \(host)"
        )
    }
    let connected = withUnsafePointer(to: &addr) { pointer in
        pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) {
            connect(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
        }
    }
    if connected == 0 {
        throw AudioGenerationError.invalidInput(
            "\(host):\(port) is already in use — something is listening there (leaving it alone)"
        )
    }
}

func runServe(_ args: [String]) async throws {
    // Keep serve output visible while the process runs: the log is the only trace left when a
    // launchd-supervised server dies, and a fully buffered stdout hid that until exit.
    setvbuf(stdout, nil, _IOLBF, 0)
    let options = parseServeOptions(args)
    if options.transport == "http" {
        try requirePortAvailable(host: options.host, port: options.port)
    }
    if options.realtime {
        try runRealtimeServe(options: options)
        return
    }
    guard let modelPath = options.modelPath else {
        throw AudioGenerationError.invalidInput("serve requires --model <model-dir> (or --realtime)")
    }

    let backend = detectTTSBackend(at: URL(fileURLWithPath: modelPath).standardizedFileURL)
    if backend.isAuK {
        try await runAuKServe(options: options)
        return
    }
    if backend == .drama3 {
        try await runDrama3Serve(options: options)
        return
    }

    let loadStart = Date()
    let model = try await Qwen3TTSModel.fromModelDirectory(URL(fileURLWithPath: modelPath).standardizedFileURL)

    let refAudio: MLXArray?
    if let referenceAudioPath = options.referenceAudioPath {
        let (_, audio) = try loadAudioArray(
            from: URL(fileURLWithPath: referenceAudioPath),
            sampleRate: model.sampleRate
        )
        refAudio = audio
    } else {
        refAudio = nil
    }

    let conditioning = if let refAudio, let refText = options.referenceText {
        try model.prepareReferenceConditioning(
            refAudio: refAudio,
            refText: refText,
            language: options.language
        )
    } else {
        nil as Qwen3TTSModel.Qwen3TTSReferenceConditioning?
    }

    var baseGenerationParameters = model.defaultGenerationParameters
    if let maxTokens = options.maxTokens { baseGenerationParameters.maxTokens = maxTokens }
    if let temperature = options.temperature { baseGenerationParameters.temperature = temperature }
    if let topP = options.topP { baseGenerationParameters.topP = topP }
    if let topK = options.topK { baseGenerationParameters.topK = topK }
    if let minP = options.minP { baseGenerationParameters.minP = minP }
    if let repetitionPenalty = options.repetitionPenalty { baseGenerationParameters.repetitionPenalty = repetitionPenalty }

    let defaultGenerationParameters = baseGenerationParameters

    if options.transport == "http" {
        let voiceLibrary = try VoiceLibrary()
        let state = TTSHTTPState(
            model: model,
            modelName: URL(fileURLWithPath: modelPath).lastPathComponent,
            loadSeconds: Date().timeIntervalSince(loadStart),
            refAudio: refAudio,
            refText: options.referenceText,
            language: options.language,
            defaultVoice: options.voice,
            conditioning: conditioning,
            voiceLibrary: voiceLibrary,
            defaultGenerationParameters: defaultGenerationParameters,
            defaultStreamingInterval: options.streamingInterval
        )
        startHTTPServer(
            config: HTTPServerConfig(host: options.host, port: options.port),
            handler: { request in
                let path = request.path.split(separator: "?").first.map(String.init) ?? request.path

                if path == "/v1/info" {
                    guard request.method == "GET" else { return jsonResponse(status: 405, ["error": "method not allowed"]) }
                    return state.infoResponse()
                }

                let pathComponents = path.split(separator: "/").map(String.init)
                if path == "/v1/services/audio/tts/customization" {
                    guard request.method == "POST" else { return jsonResponse(status: 405, ["error": "method not allowed"]) }
                    let semaphore = DispatchSemaphore(value: 0)
                    final class VoiceDesignBox: @unchecked Sendable { var response: HTTPResponse? }
                    let box = VoiceDesignBox()
                    Task {
                        box.response = await state.qwenVoiceDesignResponse(body: request.body)
                        semaphore.signal()
                    }
                    semaphore.wait()
                    return box.response ?? jsonResponse(status: 500, ["error": "voice design failed"])
                }

                if pathComponents.count == 4,
                   pathComponents[0] == "v1",
                   pathComponents[1] == "voices",
                   pathComponents[3] == "preview" {
                    guard request.method == "POST" else { return jsonResponse(status: 405, ["error": "method not allowed"]) }
                    let semaphore = DispatchSemaphore(value: 0)
                    final class PreviewBox: @unchecked Sendable { var response: HTTPResponse? }
                    let box = PreviewBox()
                    Task {
                        box.response = await state.previewResponse(voiceID: pathComponents[2], body: request.body)
                        semaphore.signal()
                    }
                    semaphore.wait()
                    return box.response ?? jsonResponse(status: 500, ["error": "preview generation failed"])
                }
                if pathComponents.count >= 2,
                   pathComponents[0] == "v1",
                   pathComponents[1] == "voices" {
                    return state.voicesResponse(request: request, pathComponents: pathComponents)
                }
                if path == "/v1/audio/voices" { return state.audioVoicesResponse(request) }

                guard path == "/v1/audio/speech" || path == "/v1/audio/speech/stream" else {
                    return jsonResponse(status: 404, ["error": "unknown endpoint: \(request.method) \(path)"])
                }
                guard request.method == "POST" else { return jsonResponse(status: 405, ["error": "method not allowed"]) }

                let speechRequest: OpenAISpeechRequest
                do {
                    speechRequest = try JSONDecoder().decode(OpenAISpeechRequest.self, from: request.body)
                } catch {
                    return jsonResponse(status: 400, ["error": "invalid JSON request: \(error.localizedDescription)"])
                }

                let output: SpeechOutput
                switch resolveSpeechOutput(path: path, request: speechRequest) {
                case .failure(let rejection):
                    return rejection.response
                case .success(.ndjson):
                    return state.streamingSpeechResponse(speechRequest)
                case .success(let resolved):
                    output = resolved
                }

                let semaphore = DispatchSemaphore(value: 0)
                final class Box: @unchecked Sendable { var response: HTTPResponse? }
                let box = Box()
                Task {
                    box.response = output == .pcm
                        ? await state.pcmSpeechResponse(speechRequest)
                        : await state.speechResponse(speechRequest)
                    semaphore.signal()
                }
                semaphore.wait()
                return box.response ?? jsonResponse(status: 500, ["error": "speech synthesis failed"])
            }
        )
    }

    emitJSON([
        "event": "ready",
        "sampleRate": model.sampleRate,
        "loadSeconds": Date().timeIntervalSince(loadStart),
        "hasReferenceConditioning": conditioning != nil,
    ])

    let decoder = JSONDecoder()
    while let line = readLine() {
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty { continue }
        if trimmed == "shutdown" { break }
        let request: TTSServeRequest
        do {
            request = try decoder.decode(TTSServeRequest.self, from: Data(trimmed.utf8))
        } catch {
            emitJSON(["event": "error", "error": "Invalid request: \(error.localizedDescription)"])
            continue
        }

        let requestID = request.id ?? UUID().uuidString
        let outputPath = request.out ?? "/tmp/yuwp-tts-serve-\(requestID).wav"
        var generationParameters = baseGenerationParameters
        if let maxTokens = request.maxTokens { generationParameters.maxTokens = maxTokens }
        if let temperature = request.temperature { generationParameters.temperature = temperature }
        if let topP = request.topP { generationParameters.topP = topP }
        if let topK = request.topK { generationParameters.topK = topK }
        if let minP = request.minP { generationParameters.minP = minP }
        if let repetitionPenalty = request.repetitionPenalty { generationParameters.repetitionPenalty = repetitionPenalty }
        let streamingInterval = request.streamingInterval ?? options.streamingInterval
        let emitChunkEvents = request.emitChunks ?? true

        let synthStart = Date()
        do {
            let writer = try StreamingWAVWriter(
                url: URL(fileURLWithPath: outputPath),
                sampleRate: Double(model.sampleRate)
            )
            var firstAudioTime: TimeInterval?
            var chunkCount = 0
            var totalSamples = 0
            var tokenCount = 0
            var generationInfo: AudioGenerationInfo?

            for textChunk in synthesisTextChunks(for: request.text ?? "") {
                let stream = if let conditioning {
                    model.generateStream(
                        text: textChunk,
                        conditioning: conditioning,
                        generationParameters: generationParameters,
                        streamingInterval: streamingInterval
                    )
                } else {
                    model.generateStream(
                        text: textChunk,
                        voice: options.voice,
                        refAudio: refAudio,
                        refText: options.referenceText,
                        language: options.language,
                        generationParameters: generationParameters,
                        streamingInterval: streamingInterval
                    )
                }

                for try await event in stream {
                    switch event {
                    case .token:
                        tokenCount += 1
                    case .info(let info):
                        generationInfo = info
                    case .audio(let audioChunk):
                        MLX.eval(audioChunk)
                        let samples = audioChunk.asArray(Float.self)
                        guard !samples.isEmpty else { continue }
                        if firstAudioTime == nil {
                            firstAudioTime = Date().timeIntervalSince(synthStart)
                        }
                        chunkCount += 1
                        totalSamples += samples.count
                        try writer.writeChunk(samples)
                        if emitChunkEvents {
                            emitJSON([
                                "event": "chunk",
                                "id": requestID,
                                "chunk": chunkCount,
                                "samples": samples.count,
                                "seconds": Double(samples.count) / Double(model.sampleRate),
                                "elapsedSeconds": Date().timeIntervalSince(synthStart),
                            ])
                        }
                    }
                }
            }
            _ = writer.finalize()

            let totalTime = Date().timeIntervalSince(synthStart)
            let audioDuration = Double(totalSamples) / Double(model.sampleRate)
            emitJSON([
                "event": "done",
                "id": requestID,
                "out": outputPath,
                "firstAudioSeconds": firstAudioTime ?? -1,
                "audioDurationSeconds": audioDuration,
                "wallSeconds": totalTime,
                "chunks": chunkCount,
                "tokens": tokenCount,
                "tokensPerSecond": generationInfo?.tokensPerSecond ?? 0,
                "peakMemoryGB": generationInfo?.peakMemoryUsage ?? 0,
            ])
        } catch {
            emitJSON(["event": "error", "id": requestID, "error": error.localizedDescription])
        }
    }
}

let rawArgs = Array(CommandLine.arguments.dropFirst())
if rawArgs.first == "convert-auk" {
    do {
        try runAuKConvert(Array(rawArgs.dropFirst()))
        exit(0)
    } catch {
        fputs("Error: \(error.localizedDescription)\n", stderr)
        exit(1)
    }
}
if rawArgs.first == "convert-drama3" {
    do {
        try runDrama3Convert(Array(rawArgs.dropFirst()))
        exit(0)
    } catch {
        fputs("Error: \(error.localizedDescription)\n", stderr)
        exit(1)
    }
}
if rawArgs.first == "convert-realtime1" {
    do {
        try runRealtime1Convert(Array(rawArgs.dropFirst()))
        exit(0)
    } catch {
        fputs("Error: \(error.localizedDescription)\n", stderr)
        exit(1)
    }
}
if rawArgs.first == "converse" {
    do {
        try await runConverse(Array(rawArgs.dropFirst()))
        exit(0)
    } catch {
        fputs("Error: \(error.localizedDescription)\n", stderr)
        exit(1)
    }
}
if rawArgs.first == "atd" {
    do {
        try runAtd(Array(rawArgs.dropFirst()))
        exit(0)
    } catch {
        fputs("Error: \(error.localizedDescription)\n", stderr)
        exit(1)
    }
}
if rawArgs.first == "serve" {
    do {
        try await runServe(Array(rawArgs.dropFirst()))
        exit(0)
    } catch {
        fputs("Error: \(error.localizedDescription)\n", stderr)
        exit(1)
    }
}

let options = parseOptions(rawArgs)

guard let modelPath = options.modelPath else {
    fputs("Error: --model <model-dir> is required\n", stderr)
    exit(2)
}

do {
    let start = Date()
    let modelURL = URL(fileURLWithPath: modelPath).standardizedFileURL
    let backend = detectTTSBackend(at: modelURL)
    if backend.isAuK {
        try await runAuKGenerate(options: options)
        exit(0)
    }
    if backend == .drama3 {
        try await runDrama3Generate(options: options)
        exit(0)
    }
    let model = try await Qwen3TTSModel.fromModelDirectory(modelURL)
    let loadTime = Date().timeIntervalSince(start)

    let refAudio: MLXArray?
    if let referenceAudioPath = options.referenceAudioPath {
        let (_, audio) = try loadAudioArray(
            from: URL(fileURLWithPath: referenceAudioPath),
            sampleRate: model.sampleRate
        )
        refAudio = audio
    } else {
        refAudio = nil
    }

    var generationParameters = model.defaultGenerationParameters
    if let maxTokens = options.maxTokens { generationParameters.maxTokens = maxTokens }
    if let temperature = options.temperature { generationParameters.temperature = temperature }
    if let topP = options.topP { generationParameters.topP = topP }
    if let topK = options.topK { generationParameters.topK = topK }
    if let minP = options.minP { generationParameters.minP = minP }
    if let repetitionPenalty = options.repetitionPenalty { generationParameters.repetitionPenalty = repetitionPenalty }

    let synthStart = Date()
    if options.stream {
        let outputURL = URL(fileURLWithPath: options.outputPath)
        let writer = try StreamingWAVWriter(url: outputURL, sampleRate: Double(model.sampleRate))
        let player = options.play ? try StreamingAudioPlayer(sampleRate: model.sampleRate) : nil
        var firstAudioTime: TimeInterval?
        var chunkCount = 0
        var totalSamples = 0
        var tokenCount = 0
        var generationInfo: AudioGenerationInfo?

        for textChunk in synthesisTextChunks(for: options.text) {
            let stream = model.generateStream(
                text: textChunk,
                voice: options.voice,
                refAudio: refAudio,
                refText: options.referenceText,
                language: options.language,
                generationParameters: generationParameters,
                streamingInterval: options.streamingInterval
            )

            for try await event in stream {
                switch event {
                case .token:
                    tokenCount += 1
                case .info(let info):
                    generationInfo = info
                case .audio(let audioChunk):
                    MLX.eval(audioChunk)
                    let samples = audioChunk.asArray(Float.self)
                    guard !samples.isEmpty else { continue }
                    if firstAudioTime == nil {
                        firstAudioTime = Date().timeIntervalSince(synthStart)
                    }
                    chunkCount += 1
                    totalSamples += samples.count
                    try writer.writeChunk(samples)
                    try player?.schedule(samples: samples)
                    let chunkDuration = Double(samples.count) / Double(model.sampleRate)
                    fputs("stream chunk \(chunkCount): \(String(format: "%.2f", chunkDuration))s audio at +\(String(format: "%.2f", Date().timeIntervalSince(synthStart)))s\n", stderr)
                }
            }
        }
        _ = writer.finalize()
        if let player {
            await player.waitUntilComplete()
            player.stop()
        }

        let synthTime = Date().timeIntervalSince(synthStart)
        let duration = Double(totalSamples) / Double(model.sampleRate)
        let firstAudio = firstAudioTime.map { String(format: "%.2f", $0) } ?? "n/a"
        fputs("Loaded in \(String(format: "%.2f", loadTime))s; streamed \(String(format: "%.2f", duration))s audio in \(String(format: "%.2f", synthTime))s; first audio +\(firstAudio)s; chunks=\(chunkCount); tokens=\(tokenCount) -> \(options.outputPath)\n", stderr)
        if let generationInfo {
            fputs(generationInfo.summary + "\n", stderr)
        }
    } else {
        var samples: [Float] = []
        for textChunk in synthesisTextChunks(for: options.text) {
            let audio = try await model.generate(
                text: textChunk,
                voice: options.voice,
                refAudio: refAudio,
                refText: options.referenceText,
                language: options.language,
                generationParameters: generationParameters
            )
            MLX.eval(audio)
            samples.append(contentsOf: audio.asArray(Float.self))
        }
        let synthTime = Date().timeIntervalSince(synthStart)
        try AudioUtils.writeWavFile(
            samples: samples,
            sampleRate: Double(model.sampleRate),
            fileURL: URL(fileURLWithPath: options.outputPath)
        )
        let duration = Double(samples.count) / Double(model.sampleRate)
        fputs("Loaded in \(String(format: "%.2f", loadTime))s; synthesized \(String(format: "%.2f", duration))s audio in \(String(format: "%.2f", synthTime))s -> \(options.outputPath)\n", stderr)

        if options.play {
            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: "/usr/bin/afplay")
            proc.arguments = [options.outputPath]
            try proc.run()
            proc.waitUntilExit()
        }
    }
} catch {
    fputs("Error: \(error.localizedDescription)\n", stderr)
    exit(1)
}
