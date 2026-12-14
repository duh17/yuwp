import Darwin
import FishRealtime
import Foundation
@preconcurrency import MLX
import NativeTTS

func runRealtime1Convert(_ args: [String]) throws {
    var source: String?
    var output: String?
    var bits: Int?
    var i = 0
    while i < args.count {
        func takeValue() -> String? {
            guard i + 1 < args.count else { return nil }
            i += 1
            return args[i]
        }
        switch args[i] {
        case "--src", "--source": source = takeValue()
        case "--out", "--output", "--dst": output = takeValue()
        case "--bits": bits = takeValue().flatMap(Int.init)
        case "--help", "-h":
            print("""
            Usage: yuwp-tts convert-realtime1 --src <fishaudio/realtime1-mini-thinker dir> --out <mlx-dir> [--bits 8|4]

            Converts the Fish Audio Realtime1-Mini Thinker (bf16) to MLX safetensors. Without --bits the
            backbone stays bf16 (~70 GB); --bits 8 or 4 quantizes backbone linear and embedding weights and
            lm_head (MoE routers stay 8-bit). The audio encoder stays bf16; the MTP head is dropped.
            """)
            return
        default:
            break
        }
        i += 1
    }
    guard let source, let output else {
        throw Realtime1Error.invalidInput("convert-realtime1 requires --src and --out")
    }
    let start = Date()
    let result = try Realtime1Convert.convertDirectory(
        source: URL(fileURLWithPath: source).standardizedFileURL,
        output: URL(fileURLWithPath: output).standardizedFileURL,
        bits: bits
    )
    fputs(
        "Converted Realtime1 Thinker to \(result.outputDirectory.path) (tensors=\(result.tensorCount)) in \(String(format: "%.0f", Date().timeIntervalSince(start)))s\n",
        stderr
    )
}

struct ConverseOptions {
    var thinkerPath: String?
    var drama3Path: String?
    var inputPath: String?
    var outputPath = "converse-output.wav"
    var voice: String?
    var json = false
    var warmup = false
    var dumpPath: String?
    var sampling = Realtime1Sampling()
}

let converseUsage = """
Usage: yuwp-tts converse --thinker <realtime1-mlx-dir> --model <drama3-mlx-dir> --input <wav> --out <wav>
                         [--voice <saved voice>] [--json] [--warmup] [--seed <n>] [--temperature <t>] [--max-tokens <n>]
       yuwp-tts converse --thinker <dir> --input <wav> --dump <safetensors>

One spoken turn: the user WAV is fed in 1 s blocks at real-time pace (each block is encoded and
prefilled as it arrives), then the Fish Audio Realtime1 Thinker reasons inside <think>…</think> and
its spoken reply streams sentence by sentence into Drama 3. Without --voice, the first sentence's
Drama 3 voice is the reference for the rest of the reply.

  --warmup     Run the same turn once first and report it as the cold turn
  --json       Print the turn's text and timings as JSON on stdout
  --dump       Parity: feed the input unpaced and save mel, audio rows, prompt IDs and the first
               reply token's logits (no Drama 3); --thinker may be the official bf16 snapshot
"""

func parseConverseOptions(_ args: [String]) throws -> ConverseOptions {
    var options = ConverseOptions()
    var i = 0
    while i < args.count {
        func takeValue() throws -> String {
            guard i + 1 < args.count else { throw Realtime1Error.invalidInput("\(args[i]) needs a value") }
            i += 1
            return args[i]
        }
        switch args[i] {
        case "--thinker": options.thinkerPath = try takeValue()
        case "--model": options.drama3Path = try takeValue()
        case "--input": options.inputPath = try takeValue()
        case "--out", "--output": options.outputPath = try takeValue()
        case "--voice": options.voice = try takeValue()
        case "--json": options.json = true
        case "--warmup": options.warmup = true
        case "--dump": options.dumpPath = try takeValue()
        case "--seed": options.sampling.seed = UInt64(try takeValue())
        case "--temperature": options.sampling.temperature = Float(try takeValue()) ?? options.sampling.temperature
        case "--max-tokens": options.sampling.maxTokens = Int(try takeValue()) ?? options.sampling.maxTokens
        case "--help", "-h":
            print(converseUsage)
            exit(0)
        default:
            throw Realtime1Error.invalidInput("unknown converse option \(args[i])")
        }
        i += 1
    }
    return options
}

func runConverse(_ args: [String]) async throws {
    let options = try parseConverseOptions(args)
    guard let thinkerPath = options.thinkerPath, let inputPath = options.inputPath else {
        throw Realtime1Error.invalidInput("converse requires --thinker and --input")
    }
    configureDrama3Metal()
    MLX.Memory.cacheLimit = InferenceGate.cacheLimitBytes

    let loadStart = Date()
    let thinker = try await Realtime1Thinker.load(directory: URL(fileURLWithPath: thinkerPath).standardizedFileURL)
    let thinkerLoadSeconds = Date().timeIntervalSince(loadStart)
    let (_, audio) = try loadAudioArray(from: URL(fileURLWithPath: inputPath), sampleRate: Realtime1Config.sampleRate)
    let samples = audio.asArray(Float.self)

    if let dumpPath = options.dumpPath {
        try dumpRealtime1Parity(thinker: thinker, samples: samples, to: URL(fileURLWithPath: dumpPath))
        return
    }
    guard let drama3Path = options.drama3Path else {
        throw Realtime1Error.invalidInput("converse requires --model <drama3-mlx-dir>")
    }
    let drama3LoadStart = Date()
    let drama3 = try await Drama3Engine.load(directory: URL(fileURLWithPath: drama3Path).standardizedFileURL)
    let drama3LoadSeconds = Date().timeIntervalSince(drama3LoadStart)
    let voice = try options.voice.map { try savedVoiceReference($0, engine: drama3) }
    fputs(String(format: "Loaded Thinker in %.1fs, Drama 3 in %.1fs\n", thinkerLoadSeconds, drama3LoadSeconds), stderr)

    var cold: ConverseTurn?
    if options.warmup {
        cold = try runConverseTurn(thinker: thinker, drama3: drama3, samples: samples, voice: voice, sampling: options.sampling, outputURL: nil)
        fputs("warm-up turn: \(cold?.summary ?? "")\n", stderr)
    }
    let turn = try runConverseTurn(
        thinker: thinker, drama3: drama3, samples: samples, voice: voice, sampling: options.sampling,
        outputURL: URL(fileURLWithPath: options.outputPath)
    )
    if options.json {
        var report = turn.json
        report["input"] = inputPath
        report["output"] = options.outputPath
        report["thinker_load_seconds"] = thinkerLoadSeconds
        report["drama3_load_seconds"] = drama3LoadSeconds
        report["thinker_quantization_bits"] = thinker.config.quantizationBits ?? 16
        if let cold { report["cold"] = cold.json }
        let data = try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
        print(String(decoding: data, as: UTF8.self))
    } else {
        print("Thinking: \(turn.thinking)")
        print("Reply: \(turn.reply)")
        fputs("\(turn.summary) -> \(options.outputPath)\n", stderr)
    }
}

/// A saved Yuwp voice (reference clip + transcript) encoded for Drama 3, as `serve` uses it.
func savedVoiceReference(_ voiceID: String, engine: Drama3Engine) throws -> Drama3EncodedReference {
    let library = try VoiceLibrary()
    guard let record = try library.get(voiceID),
          let url = library.referenceAudioURL(for: record),
          let transcript = record.referenceText?.trimmingCharacters(in: .whitespacesAndNewlines),
          !transcript.isEmpty
    else { throw Realtime1Error.invalidInput("voice '\(voiceID)' has no reference clip and transcript") }
    let (_, audio) = try loadAudioArray(from: url, sampleRate: engine.sampleRate)
    let codes = engine.encodeReference(Drama3Reference(transcript: transcript, samples: audio.asArray(Float.self)))
    let tagged = transcript.hasPrefix("<|speaker:") ? transcript : "<|speaker:0|> \(transcript)"
    return Drama3EncodedReference(transcript: tagged, codes: codes)
}

struct ConverseTurn {
    var userAudioSeconds: Double
    var blocks: [Realtime1BlockTiming]
    var finalBlock: Realtime1BlockTiming
    var firstTokenSeconds: Double?
    var firstSpokenTokenSeconds: Double?
    var firstAudioSeconds: Double?
    var thinking: String
    var reply: String
    var spokenChunks: [String]
    var generation: Realtime1Generation
    var ttsSeconds: Double
    var audioSeconds: Double
    var mlxPeakBytes: Int
    var footprintBytes: UInt64
    var footprintPeakBytes: UInt64

    var tokensPerSecond: Double {
        Double(generation.tokens.count) / max(generation.decodeSeconds, 1e-9)
    }

    var json: [String: Any] {
        func ms(_ seconds: Double?) -> Any { seconds.map { ($0 * 1000).rounded() } ?? NSNull() }
        let blockTotals = blocks.map { $0.encodeSeconds + $0.prefillSeconds }
        return [
            "user_audio_seconds": userAudioSeconds,
            "blocks": blocks.map { ["audio_tokens": $0.audioTokens, "encode_ms": ms($0.encodeSeconds), "prefill_ms": ms($0.prefillSeconds)] },
            "block_total_ms_mean": ms(blockTotals.isEmpty ? nil : blockTotals.reduce(0, +) / Double(blockTotals.count)),
            "block_total_ms_max": ms(blockTotals.max()),
            "final_block": ["audio_tokens": finalBlock.audioTokens, "encode_ms": ms(finalBlock.encodeSeconds), "prefill_ms": ms(finalBlock.prefillSeconds)],
            "first_token_ms": ms(firstTokenSeconds),
            "first_spoken_token_ms": ms(firstSpokenTokenSeconds),
            "first_audio_ms": ms(firstAudioSeconds),
            "thinking": thinking,
            "reply": reply,
            "spoken_chunks": spokenChunks,
            "generated_tokens": generation.tokens.count,
            "finish_reason": generation.finishReason.rawValue,
            "decode_tokens_per_second": tokensPerSecond,
            "tts_seconds": ttsSeconds,
            "tts_audio_seconds": audioSeconds,
            "tts_rtf": audioSeconds > 0 ? ttsSeconds / audioSeconds : NSNull(),
            "mlx_peak_bytes": mlxPeakBytes,
            "footprint_bytes": footprintBytes,
            "footprint_peak_bytes": footprintPeakBytes,
        ]
    }

    var summary: String {
        func ms(_ seconds: Double?) -> String { seconds.map { String(format: "%.0f ms", $0 * 1000) } ?? "n/a" }
        let blockMax = blocks.map { $0.encodeSeconds + $0.prefillSeconds }.max()
        return "\(blocks.count) blocks (max \(ms(blockMax)) encode+prefill), final \(ms(finalBlock.encodeSeconds + finalBlock.prefillSeconds)); "
            + "first token \(ms(firstTokenSeconds)), first spoken token \(ms(firstSpokenTokenSeconds)), first audio \(ms(firstAudioSeconds)); "
            + String(format: "%d tokens at %.1f tok/s; Drama 3 %.2fs audio in %.2fs (RTF %.2f); MLX peak %.1f GB, footprint %.1f GB",
                     generation.tokens.count, tokensPerSecond, audioSeconds, ttsSeconds, audioSeconds > 0 ? ttsSeconds / audioSeconds : 0,
                     Double(mlxPeakBytes) / 1e9, Double(footprintBytes) / 1e9)
    }
}

/// Feeds `samples` in 1 s blocks at real-time pace, then decodes the reply and speaks each complete
/// sentence with Drama 3 streaming synthesis as soon as it is decoded. Times are from the end of
/// user audio. Thinker decode and Drama 3 run on this one thread: MLX is not thread-safe.
func runConverseTurn(
    thinker: Realtime1Thinker,
    drama3: Drama3Engine,
    samples: [Float],
    voice: Drama3EncodedReference?,
    sampling: Realtime1Sampling,
    outputURL: URL?
) throws -> ConverseTurn {
    MLX.Memory.peakMemory = 0
    let writer = try outputURL.map { try StreamingWAVWriter(url: $0, sampleRate: Double(drama3.sampleRate)) }
    let session = thinker.makeSession()
    try session.beginUserAudio()
    let rate = Realtime1Config.sampleRate
    let streamStart = Date()
    var blocks: [Realtime1BlockTiming] = []
    var endOfAudio = streamStart
    var offset = 0
    while offset < samples.count {
        let end = min(offset + rate, samples.count)
        let arrival = streamStart.addingTimeInterval(Double(end) / Double(rate))
        let wait = arrival.timeIntervalSinceNow
        if wait > 0 { Thread.sleep(forTimeInterval: wait) }
        if end == samples.count { endOfAudio = Date() }
        blocks += try session.feed(Array(samples[offset ..< end]))
        offset = end
    }
    let finalBlock = try session.finishUserAudio()

    var reply = Realtime1ReplyText()
    var tokens: [Int] = []
    var firstToken: Double?
    var firstSpoken: Double?
    var firstAudio: Double?
    var ttsSeconds = 0.0
    var audioSamples = 0
    var spokenChunks: [String] = []
    var reference = voice
    var writeError: Error?

    func speak(_ chunk: String) throws {
        let start = Date()
        var ttsSampling = Drama3Sampling()
        ttsSampling.maxFrames = Drama3Sampling.frameBudget(forScript: chunk)
        ttsSampling.seed = sampling.seed
        let result = try drama3.synthesize(
            text: chunk,
            encodedReferences: reference.map { [$0] } ?? [],
            sampling: ttsSampling,
            stream: Drama3StreamOptions(),
            onAudio: { audio in
                if firstAudio == nil { firstAudio = Date().timeIntervalSince(endOfAudio) }
                do { try writer?.writeChunk(audio) } catch { writeError = error }
            }
        )
        ttsSeconds += Date().timeIntervalSince(start)
        audioSamples += result.samples.count
        spokenChunks.append(chunk)
        if reference == nil {
            // Keep one voice across the reply: the first sentence becomes the reference.
            let codes = drama3.encodeReference(Drama3Reference(transcript: chunk, samples: result.samples))
            reference = Drama3EncodedReference(transcript: chunk, codes: codes)
        }
    }

    let decoder = try session.beginReply(sampling: sampling)
    while let token = decoder.next() {
        if firstToken == nil { firstToken = Date().timeIntervalSince(endOfAudio) }
        tokens.append(token)
        let chunks = reply.update(thinker.tokenizer.decode(tokens: tokens, skipSpecialTokens: false))
        if firstSpoken == nil, let spoken = reply.spoken, !spoken.isEmpty {
            firstSpoken = Date().timeIntervalSince(endOfAudio)
        }
        for chunk in chunks { try speak(chunk) }
    }
    let generation = decoder.generation
    for chunk in reply.finish() { try speak(chunk) }
    if let writeError { throw writeError }
    _ = writer?.finalize()
    let memory = processFootprint()
    return ConverseTurn(
        userAudioSeconds: Double(samples.count) / Double(rate),
        blocks: blocks,
        finalBlock: finalBlock,
        firstTokenSeconds: firstToken,
        firstSpokenTokenSeconds: firstSpoken,
        firstAudioSeconds: firstAudio,
        thinking: reply.thinking,
        reply: reply.spoken ?? "",
        spokenChunks: spokenChunks,
        generation: generation,
        ttsSeconds: ttsSeconds,
        audioSeconds: Double(audioSamples) / Double(drama3.sampleRate),
        mlxPeakBytes: MLX.Memory.peakMemory,
        footprintBytes: memory.current,
        footprintPeakBytes: memory.peak
    )
}

/// Parity dump for scripts/realtime1_parity.py.
func dumpRealtime1Parity(thinker: Realtime1Thinker, samples: [Float], to url: URL) throws {
    let session = thinker.makeSession()
    session.trace = Realtime1Trace()
    try session.beginUserAudio()
    _ = try session.feed(samples)
    _ = try session.finishUserAudio()
    let logits = try session.beginReply().firstTokenLogits()
    guard let trace = session.trace else { return }
    try MLX.save(arrays: [
        "mel": concatenated(trace.mel, axis: 0).asType(.float32),
        "audio_rows": concatenated(trace.audioRows, axis: 0).asType(.float32),
        "prompt_ids": MLXArray(session.promptIDs.map(Int32.init)),
        "logits": logits,
    ], url: url)
    fputs("Saved parity dump (\(session.promptIDs.count) prompt tokens) to \(url.path)\n", stderr)
}

/// Physical footprint now and its peak over the process's life (`/usr/bin/time -l`'s "peak memory footprint").
func processFootprint() -> (current: UInt64, peak: UInt64) {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
    let result = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        }
    }
    return result == KERN_SUCCESS ? (info.phys_footprint, UInt64(info.ledger_phys_footprint_peak)) : (0, 0)
}
