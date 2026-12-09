// cohere-bench — load-once speed and phase profile for Cohere Transcribe 2 (batch role).
//
//   cohere-bench eval --model <dir> --manifest <m.jsonl> --out <r.jsonl> [--mode direct|native|pipeline] [--limit N]
//       One clip at a time, model loaded once and warm, samples in memory -> finished text: the method of
//       cohere-metal's `eval`, and its manifest ({"id", "wav"} per line) and output ({"id", "hyp", "proc_s"} per
//       line, plus <out>.meta.json), so its bench/score.py scores both engines the same way.
//       direct:   CohereTranscriber.transcribe (no word timing).
//       native:   timedTranscription, the checkpoint's own word timing heads on.
//       pipeline: BatchTranscriptionPipeline.transcribe, the path `yuwp-asr transcribe` and the server's
//                 batch endpoint take (Silero VAD only for a model that does not segment long audio itself).
//   cohere-bench profile --model <dir> (--audio <file>... | --manifest <m.jsonl> [--every K]) --out <p.json>
//                [--repeats N] [--timing] [--lookahead N]
//       CohereTranscriber.profile per clip (phases with barriers, graph sizes, the product's queued decode),
//       plus the unbarriered transcribe (and timedTranscription with --timing) of the same clip.
//   cohere-bench tokens --model <dir> --manifest <m.jsonl> --out <t.jsonl> [--repeats N]
//       Greedy token ids per 35 s chunk for each clip ({"id", "wav", "language"?} per line; English by default),
//       the token-identity check of speed work, and the median of N warm `transcribe` calls per clip.
//   cohere-bench quant --model <dir> --out <q.json>
//       Load-time quantization of the decoder's per-step matrices (the shapes config.json gives) at 8 and 4 bits,
//       group 32 (the cost a load-time 4-bit decoder adds), and the matrix-vector time of one decoder step's
//       matrices, bf16 against quantized, queued 50 steps deep so the GPU is the limit.
//   cohere-bench matmul --model <dir> --out <m.json> [--frames N...]
//       The encoder's per-block matrix products (the shapes config.json gives) at N frames (default 75 and 375:
//       6 s and 30 s of audio), MLX's matmul in bf16 against fp16, every block queued so the GPU is the limit.
//   cohere-bench chain --model <any> --out <c.txt>
//       The encoder's products as dependent chains (latency, as the encoder runs them): MLX's matmul against
//       the encoder's tensor-op kernel per tile, at Nano's and 2B's widths and 25 to 375 frames.
//   cohere-bench idle --model <dir> --audio <file> --out <i.json> [--gap S] [--count N] [--heartbeat MS]
//       One transcription after each idle gap (the GPU lowers its clocks after a few idle seconds). With
//       --heartbeat, one second of silence is transcribed that often during the gap, as cohere-metal's idlebench.

import ASRServerSupport
import CohereTranscribe
import Darwin
import Foundation
import MLX
import NativeASR

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(2)
}

func option(_ name: String, _ args: [String]) -> String? {
    guard let index = args.firstIndex(of: name), index + 1 < args.count else { return nil }
    return args[index + 1]
}

func values(_ name: String, _ args: [String]) -> [String] {
    guard let index = args.firstIndex(of: name) else { return [] }
    return Array(args[(index + 1)...].prefix { !$0.hasPrefix("--") })
}

func loadAverage() -> Double {
    var loads = [Double](repeating: 0, count: 3)
    return getloadavg(&loads, 3) > 0 ? loads[0] : -1
}

/// Physical footprint now and its peak over the process's life, the figures
/// `/usr/bin/time -l` reports as "peak memory footprint".
func footprint() -> (current: UInt64, peak: UInt64) {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
    let result = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        }
    }
    return result == KERN_SUCCESS ? (info.phys_footprint, UInt64(info.ledger_phys_footprint_peak)) : (0, 0)
}

func chipName() -> String {
    var size = 0
    sysctlbyname("machdep.cpu.brand_string", nil, &size, nil, 0)
    var buffer = [CChar](repeating: 0, count: max(size, 1))
    sysctlbyname("machdep.cpu.brand_string", &buffer, &size, nil, 0)
    return String(cString: buffer)
}

func seconds(since start: UInt64) -> Double {
    Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
}

struct Clip {
    let id: String
    let path: String
}

func manifest(_ path: String) throws -> [Clip] {
    try String(contentsOfFile: path, encoding: .utf8).split(separator: "\n").compactMap { line in
        guard let row = try JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any],
              let id = row["id"] as? String, let wav = row["wav"] as? String
        else { return nil }
        return Clip(id: id, path: wav)
    }
}

func writeJSON(_ object: Any, to path: String) throws {
    try JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .sortedKeys])
        .write(to: URL(fileURLWithPath: path))
}

/// The product's batch service shape: one transcriber, no lock contention.
final class DirectService: BatchTranscriptionServing, @unchecked Sendable {
    let transcriber: any BatchASRTranscriber
    init(_ transcriber: any BatchASRTranscriber) { self.transcriber = transcriber }
    var segmentsLongAudio: Bool { transcriber.descriptor.capabilities.segmentsLongAudio }

    func transcribeChunk(audio: [Float], language: String?, temperature: Float, task: BatchASRTask) throws
        -> TranscriptionResult
    {
        try transcriber.transcribe(
            audio: audio, request: BatchASRRequest(language: language, temperature: temperature, task: task))
    }

    func subtitleItems(
        audio: [Float], transcript: String?, language: String?, temperature: Float, aligner: ForcedAligner
    ) throws -> (transcript: String, language: String, items: [ForcedAlignItem]) {
        fail("cohere-bench never aligns with the forced aligner")
    }

    func nativeTimedItems(audio: [Float], transcript: String?, language: String?, temperature: Float) throws
        -> TimedTranscription
    {
        try transcriber.timedTranscription(
            audio: audio, request: BatchASRRequest(language: language, temperature: temperature),
            transcript: transcript)
    }
}

let language = "en"
let args = Array(CommandLine.arguments.dropFirst())
guard let command = args.first, let outPath = option("--out", args),
      let modelPath = option("--model", args) ?? (command == "vad" ? "" : nil)
else {
    fail("usage: see the header of Sources/cohere-bench/main.swift")
}

/// One decoder step's matrices, `(out, in)`, from the checkpoint's config.
func decoderStepShapes(_ modelPath: String) throws -> [(Int, Int)] {
    let data = try Data(contentsOf: URL(fileURLWithPath: modelPath).appendingPathComponent("config.json"))
    guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
          let d = root["decoder_config"] as? [String: Any],
          let layers = d["num_hidden_layers"] as? Int, let hidden = d["hidden_size"] as? Int,
          let heads = d["num_attention_heads"] as? Int, let kv = d["num_key_value_heads"] as? Int,
          let headDim = d["head_dim"] as? Int, let ffn = d["intermediate_size"] as? Int,
          let vocab = d["vocab_size"] as? Int
    else { fail("config.json has no decoder_config") }
    let layer = [
        (heads * headDim, hidden), (kv * headDim, hidden), (kv * headDim, hidden), (hidden, heads * headDim),
        (hidden, hidden), (hidden, hidden), (ffn, hidden), (ffn, hidden), (hidden, ffn),
    ]
    return Array(repeating: layer, count: layers).flatMap { $0 } + [(vocab, hidden)]
}

if args.first == "vad" {
    // The pipeline's VAD pre-chunking alone, per clip: time and the chunks it yields.
    guard let manifestPath = option("--manifest", args) else { fail("vad needs --manifest") }
    let vad = try SileroVAD()
    let clips = try manifest(manifestPath)
    if let first = clips.first {
        _ = try BatchTranscriptionPipeline.chunkAudio(try loadAudioFile(URL(fileURLWithPath: first.path)), vad: vad)
    }
    let loadBefore = loadAverage()
    FileManager.default.createFile(atPath: outPath, contents: nil)
    let out = try FileHandle(forWritingTo: URL(fileURLWithPath: outPath))
    for clip in clips {
        let audio = try loadAudioFile(URL(fileURLWithPath: clip.path))
        let start = DispatchTime.now().uptimeNanoseconds
        let chunks = try BatchTranscriptionPipeline.chunkAudio(audio, vad: vad)
        let elapsed = seconds(since: start)
        let row: [String: Any] = [
            "id": clip.id, "dur": Double(audio.count) / 16000, "vad_s": elapsed, "chunks": chunks.count,
            "chunk_s": chunks.map(\.duration), "chunked_s": chunks.reduce(0) { $0 + $1.duration },
        ]
        out.write(try JSONSerialization.data(withJSONObject: row))
        out.write(Data("\n".utf8))
    }
    try out.close()
    try writeJSON(
        ["loadavg_1m_start": loadBefore, "loadavg_1m_end": loadAverage(), "clips": clips.count],
        to: outPath + ".meta.json")
    exit(0)
}

if args.first == "chain" {
    // Dependent chains (each product reads the previous one's output), the way the encoder runs them:
    // 24 x [up (F x D), down (D x F)] and 96 x square (D x D), bf16, MLX's matmul against the encoder's
    // tensor-op kernel per tile, at Nano's and 2B's widths. Microseconds per product.
    let tiles = [(8, 32, 2), (8, 64, 2), (16, 32, 2), (16, 64, 2), (16, 32, 4), (16, 128, 4), (32, 32, 4), (32, 64, 4)]
    var lines: [String] = []
    for (d, f) in [(768, 2304), (1280, 3840)] {
        let up = (sin(MLXArray(Int32(0) ..< Int32(f * d)).asType(.float32) * 0.3) * 0.03).asType(.bfloat16).reshaped(f, d)
        let down = (sin(MLXArray(Int32(0) ..< Int32(f * d)).asType(.float32) * 0.7) * 0.03).asType(.bfloat16).reshaped(d, f)
        let square = (sin(MLXArray(Int32(0) ..< Int32(d * d)).asType(.float32) * 0.5) * 0.04).asType(.bfloat16).reshaped(d, d)
        eval(up, down, square)
        for m in [25, 75, 150, 375] {
            let x = sin(MLXArray(Int32(0) ..< Int32(m * d)).asType(.float32) * 1.7).asType(.bfloat16).reshaped(m, d)
            eval(x)
            func time(_ chain: () -> MLXArray) -> Double {
                var best = Double.infinity
                for _ in 0 ..< 5 {
                    let start = DispatchTime.now().uptimeNanoseconds
                    eval(chain())
                    best = min(best, seconds(since: start) * 1e6)
                }
                return best
            }
            func pairs(_ product: (MLXArray, MLXArray) -> MLXArray) -> Double {
                time { var y = x; for _ in 0 ..< 24 { y = product(product(y, up), down) }; return y } / 48
            }
            func squares(_ product: (MLXArray, MLXArray) -> MLXArray) -> Double {
                time { var y = x; for _ in 0 ..< 96 { y = product(y, square) }; return y } / 96
            }
            var line = String(
                format: "d=%d m=%d mlx pair %.1f sq %.1f |", d, m, pairs { matmul($0, $1.T) },
                squares { matmul($0, $1.T) })
            for tile in tiles {
                let product = { CohereEncoderKernels.product($0, $1, tile: tile) }
                line += String(format: " %d/%d/%d %.1f %.1f", tile.0, tile.1, tile.2, pairs(product), squares(product))
            }
            print(line)
            lines.append(line)
        }
    }
    try lines.joined(separator: "\n").write(toFile: outPath, atomically: true, encoding: .utf8)
    exit(0)
}

if args.first == "matmul" {
    let data = try Data(contentsOf: URL(fileURLWithPath: modelPath).appendingPathComponent("config.json"))
    guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
          let e = root["encoder_config"] as? [String: Any],
          let layers = e["num_hidden_layers"] as? Int, let hidden = e["hidden_size"] as? Int,
          let ffn = e["intermediate_size"] as? Int
    else { fail("config.json has no encoder_config") }
    // (out, in) per block: two feed-forwards (gate+up stacked, down), q/k/v/o, the two pointwise convs.
    let block = [
        (2 * ffn, hidden), (hidden, ffn), (2 * ffn, hidden), (hidden, ffn),
        (hidden, hidden), (hidden, hidden), (hidden, hidden), (hidden, hidden), (2 * hidden, hidden), (hidden, hidden),
    ]
    let frames = values("--frames", args).compactMap(Int.init)
    var rows: [[String: Any]] = []
    for count in frames.isEmpty ? [75, 375] : frames {
        var row: [String: Any] = ["frames": count, "layers": layers]
        let flops = Double(layers) * block.reduce(0) { $0 + 2 * Double(count * $1.0 * $1.1) }
        for dtype in [DType.bfloat16, .float16] {
            let weights = block.enumerated().map { index, shape in
                ((MLXArray(Int32(0) ..< Int32(shape.0 * shape.1)) + Int32(index)) % 251 - 125).asType(dtype)
                    .reshaped(shape.0, shape.1) * 0.01
            }
            let inputs = block.map {
                sin(MLXArray(Int32(0) ..< Int32(count * $0.1)).asType(.float32) * 1.7).asType(dtype)
                    .reshaped(1, count, $0.1)
            }
            eval(weights + inputs)
            var best = Double.infinity
            for _ in 0 ..< 7 {
                let start = DispatchTime.now().uptimeNanoseconds
                var outputs: [MLXArray] = []
                for _ in 0 ..< layers { outputs += block.indices.map { matmul(inputs[$0], weights[$0].T) } }
                eval(outputs)
                best = min(best, seconds(since: start) * 1000)
            }
            let name = dtype == .bfloat16 ? "bf16" : "fp16"
            row["\(name)_ms"] = best
            row["\(name)_tflops"] = flops / best / 1e9
        }
        rows.append(row)
        print(row)
    }
    try writeJSON(["model": modelPath, "rows": rows, "loadavg_1m": loadAverage()], to: outPath)
    exit(0)
}

if args.first == "quant" {
    let shapes = try decoderStepShapes(modelPath)
    let weights = shapes.enumerated().map { index, shape in
        ((MLXArray(Int32(0) ..< Int32(shape.0 * shape.1)) + Int32(index)) % 251 - 125).asType(.bfloat16)
            .reshaped(shape.0, shape.1) * 0.01
    }
    eval(weights)
    let inputs = shapes.map { MLXArray.ones([1, $0.1], dtype: .bfloat16) }
    eval(inputs)
    let steps = 50
    func stepMs(_ product: (Int) -> MLXArray) -> Double {
        var best = Double.infinity
        for _ in 0 ..< 5 {
            let start = DispatchTime.now().uptimeNanoseconds
            var outputs: [MLXArray] = []
            for _ in 0 ..< steps { outputs += shapes.indices.map(product) }
            eval(outputs)
            best = min(best, seconds(since: start) * 1000 / Double(steps))
        }
        return best
    }
    let denseMs = stepMs { matmul(inputs[$0], weights[$0].T) }
    var result: [String: Any] = [
        "model": modelPath, "matrices": shapes.count, "bf16_bytes": weights.reduce(0) { $0 + $1.nbytes },
        "bf16_step_ms": denseMs, "steps_queued": steps,
    ]
    for bits in [8, 4] {
        let warm = quantized(weights[0][..<64], groupSize: 32, bits: bits)
        eval(warm.wq, warm.scales)
        let start = DispatchTime.now().uptimeNanoseconds
        let packed = weights.map { quantized($0, groupSize: 32, bits: bits) }
        eval(packed.flatMap { [$0.wq, $0.scales] + ($0.biases.map { [$0] } ?? []) })
        let quantizeMs = seconds(since: start) * 1000
        let bytes = packed.reduce(0) { $0 + $1.wq.nbytes + $1.scales.nbytes + ($1.biases?.nbytes ?? 0) }
        let ms = stepMs {
            quantizedMatmul(
                inputs[$0], packed[$0].wq, scales: packed[$0].scales, biases: packed[$0].biases,
                transpose: true, groupSize: 32, bits: bits)
        }
        result["q\(bits)_quantize_ms"] = quantizeMs
        result["q\(bits)_bytes"] = bytes
        result["q\(bits)_step_ms"] = ms
    }
    try writeJSON(result, to: outPath)
    print(result)
    exit(0)
}

do {
    let loadStart = DispatchTime.now().uptimeNanoseconds
    let transcriber = try loadBatchTranscriber(at: URL(fileURLWithPath: modelPath))
    try transcriber.warmup()
    let loadS = seconds(since: loadStart)
    let request = BatchASRRequest(language: language)

    switch command {
    case "eval":
        guard let manifestPath = option("--manifest", args) else { fail("eval needs --manifest") }
        let mode = option("--mode", args) ?? "direct"
        var clips = try manifest(manifestPath)
        if let limit = option("--limit", args).flatMap(Int.init) { clips = Array(clips.prefix(limit)) }
        // As `yuwp-asr transcribe`: Silero only for a model that does not segment long audio itself.
        let vad = mode == "pipeline" && !transcriber.descriptor.capabilities.segmentsLongAudio
            ? try SileroVAD() : nil
        let service = DirectService(transcriber)
        func run(_ audio: [Float]) throws -> TranscriptionResult {
            switch mode {
            case "direct": return try transcriber.transcribe(audio: audio, request: request)
            case "native":
                return try transcriber.timedTranscription(audio: audio, request: request, transcript: nil).result
            case "pipeline":
                return try BatchTranscriptionPipeline.transcribe(
                    using: service, audio: audio, language: language, temperature: 0, vad: vad)
            default: fail("--mode must be direct, native or pipeline")
            }
        }
        // Warm-up on the first clip, as cohere-metal's eval does.
        if let first = clips.first { _ = try run(try loadAudioFile(URL(fileURLWithPath: first.path))) }
        let loadBefore = loadAverage()
        FileManager.default.createFile(atPath: outPath, contents: nil)
        let out = try FileHandle(forWritingTo: URL(fileURLWithPath: outPath))
        var audioS = 0.0
        var procS = 0.0
        for (index, clip) in clips.enumerated() {
            let audio = try loadAudioFile(URL(fileURLWithPath: clip.path))
            let start = DispatchTime.now().uptimeNanoseconds
            let result = try run(audio)
            let elapsed = seconds(since: start)
            let duration = Double(audio.count) / 16000
            audioS += duration
            procS += elapsed
            let row: [String: Any] = [
                "id": clip.id, "hyp": result.text, "proc_s": elapsed, "dur": duration,
                "processing_time_s": result.processingTime,
            ]
            out.write(try JSONSerialization.data(withJSONObject: row))
            out.write(Data("\n".utf8))
            if (index + 1) % 250 == 0 || index + 1 == clips.count {
                print("\(index + 1)/\(clips.count) load=\(String(format: "%.2f", loadAverage()))")
            }
        }
        try out.close()
        let memory = footprint()
        let meta: [String: Any] = [
            "engine": "yuwp-mlx", "model": modelPath, "mode": mode, "language": language,
            "load_s": loadS, "clips": clips.count, "audio_s": audioS, "proc_s": procS,
            "loadavg_1m_start": loadBefore, "loadavg_1m_end": loadAverage(),
            "peak_footprint_bytes": memory.peak, "mlx_peak_memory_bytes": MLX.Memory.peakMemory,
            "chip": chipName(), "macos": ProcessInfo.processInfo.operatingSystemVersionString,
            "timing": "wall clock around one call on 16 kHz samples in memory (features + GPU + detokenize)",
        ]
        try writeJSON(meta, to: outPath + ".meta.json")
        print(String(format: "%.0f s of audio in %.1f s: %.1fx real time", audioS, procS, audioS / max(procS, 1e-9)))

    case "tokens":
        guard let cohere = transcriber as? CohereTranscriber else { fail("tokens needs a Cohere Transcribe 2 model") }
        guard let manifestPath = option("--manifest", args) else { fail("tokens needs --manifest") }
        let repeats = option("--repeats", args).flatMap(Int.init) ?? 3
        let rows = try String(contentsOfFile: manifestPath, encoding: .utf8).split(separator: "\n").compactMap {
            try JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any]
        }
        let loadBefore = loadAverage()
        FileManager.default.createFile(atPath: outPath, contents: nil)
        let out = try FileHandle(forWritingTo: URL(fileURLWithPath: outPath))
        for row in rows {
            guard let id = row["id"] as? String, let wav = row["wav"] as? String else { continue }
            let clipLanguage = row["language"] as? String ?? language
            let audio = try loadAudioFile(URL(fileURLWithPath: wav))
            let tokens = try cohere.greedyTokenIDs(audio: audio, language: clipLanguage)  // also warms this shape
            let clipRequest = BatchASRRequest(language: clipLanguage)
            var times: [Double] = []
            for _ in 0 ..< repeats {
                let start = DispatchTime.now().uptimeNanoseconds
                _ = try cohere.transcribe(audio: audio, request: clipRequest)
                times.append(seconds(since: start) * 1000)
            }
            let record: [String: Any] = [
                "id": id, "language": clipLanguage, "dur": Double(audio.count) / 16000, "tokens": tokens,
                "ms": times,
            ]
            out.write(try JSONSerialization.data(withJSONObject: record))
            out.write(Data("\n".utf8))
        }
        try out.close()
        let meta: [String: Any] = [
            "model": modelPath, "repeats": repeats, "load_s": loadS, "loadavg_1m_start": loadBefore,
            "loadavg_1m_end": loadAverage(), "peak_footprint_bytes": footprint().peak,
            "mlx_peak_memory_bytes": MLX.Memory.peakMemory, "chip": chipName(),
        ]
        try writeJSON(meta, to: outPath + ".meta.json")
        print("tokens for \(rows.count) clips -> \(outPath)")

    case "profile":
        guard let cohere = transcriber as? CohereTranscriber else { fail("profile needs a Cohere Transcribe 2 model") }
        let timing = args.contains("--timing")
        let repeats = option("--repeats", args).flatMap(Int.init) ?? 1
        let lookahead = option("--lookahead", args).flatMap(Int.init) ?? CohereTranscriber.decodeLookahead
        var clips = values("--audio", args).map { Clip(id: URL(fileURLWithPath: $0).lastPathComponent, path: $0) }
        if let manifestPath = option("--manifest", args) {
            let every = option("--every", args).flatMap(Int.init) ?? 1
            clips += try manifest(manifestPath).enumerated().filter { $0.offset % every == 0 }.map(\.element)
        }
        let loadBefore = loadAverage()
        var rows: [[String: Any]] = []
        let encoder = JSONEncoder()
        for clip in clips {
            let audio = try loadAudioFile(URL(fileURLWithPath: clip.path))
            _ = cohere.profile(audio: audio, language: language, timing: timing, lookahead: lookahead)  // warm this shape
            for index in 0 ..< repeats {
                let profile = cohere.profile(audio: audio, language: language, timing: timing, lookahead: lookahead)
                var row = try JSONSerialization.jsonObject(with: encoder.encode(profile)) as? [String: Any] ?? [:]
                row["totalMs"] = profile.totalMs
                var start = DispatchTime.now().uptimeNanoseconds
                _ = try cohere.transcribe(audio: audio, request: request)
                row["transcribeMs"] = seconds(since: start) * 1000
                if timing {
                    start = DispatchTime.now().uptimeNanoseconds
                    _ = try cohere.timedTranscription(audio: audio, request: request, transcript: nil)
                    row["timedTranscriptionMs"] = seconds(since: start) * 1000
                }
                row["id"] = clip.id
                row["repeat"] = index
                rows.append(row)
            }
        }
        let meta: [String: Any] = [
            "model": modelPath, "timing": timing, "repeats": repeats, "load_s": loadS,
            "loadavg_1m_start": loadBefore, "loadavg_1m_end": loadAverage(),
            "peak_footprint_bytes": footprint().peak, "chip": chipName(),
        ]
        try writeJSON(["meta": meta, "clips": rows], to: outPath)
        print("profiled \(clips.count) clips x \(repeats) -> \(outPath)")

    case "idle":
        guard let path = values("--audio", args).first else { fail("idle needs --audio") }
        let audio = try loadAudioFile(URL(fileURLWithPath: path))
        let gap = option("--gap", args).flatMap(Double.init) ?? 5
        let count = option("--count", args).flatMap(Int.init) ?? 6
        let heartbeat = (option("--heartbeat", args).flatMap(Double.init) ?? 0) / 1000
        let silence = [Float](repeating: 0, count: 16000)
        _ = try transcriber.transcribe(audio: audio, request: request)
        var start = DispatchTime.now().uptimeNanoseconds
        _ = try transcriber.transcribe(audio: audio, request: request)
        let warmMs = seconds(since: start) * 1000
        let loadBefore = loadAverage()
        var afterIdleMs: [Double] = []
        for _ in 0 ..< count {
            if heartbeat > 0 {
                let until = Date().addingTimeInterval(gap)
                while Date() < until {
                    _ = try transcriber.transcribe(audio: silence, request: request)
                    Thread.sleep(forTimeInterval: heartbeat)
                }
            } else {
                Thread.sleep(forTimeInterval: gap)
            }
            start = DispatchTime.now().uptimeNanoseconds
            _ = try transcriber.transcribe(audio: audio, request: request)
            afterIdleMs.append(seconds(since: start) * 1000)
        }
        let result: [String: Any] = [
            "model": modelPath, "audio": path, "gap_s": gap, "heartbeat_ms": heartbeat * 1000,
            "warm_ms": warmMs, "after_idle_ms": afterIdleMs,
            "loadavg_1m_start": loadBefore, "loadavg_1m_end": loadAverage(),
        ]
        try writeJSON(result, to: outPath)
        print("warm \(String(format: "%.1f", warmMs)) ms; after \(gap) s idle: \(afterIdleMs.map { String(format: "%.1f", $0) })")

    default:
        fail("unknown command \(command)")
    }
} catch {
    fail("error: \(error)")
}
