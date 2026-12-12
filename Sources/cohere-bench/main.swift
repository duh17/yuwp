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
//   cohere-bench vad --manifest <m.jsonl> --out <v.jsonl>
//       The pipeline's Silero VAD pre-chunking alone per clip: its time and the chunks it yields.
//   cohere-bench vad-probs --manifest <m.jsonl> --out <p.jsonl>
//       The pipeline's Silero VAD speech probability per 36 ms frame for each clip, for the
//       replay harness's per-step speech evidence.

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
let takesNoModel = args.first == "vad" || args.first == "vad-probs"
guard let command = args.first, let outPath = option("--out", args),
      let modelPath = option("--model", args) ?? (takesNoModel ? "" : nil)
else {
    fail("usage: see the header of Sources/cohere-bench/main.swift")
}

if args.first == "vad-probs" {
    // The pipeline's Silero VAD per 36 ms frame, in order, for one live step window at a time.
    guard let manifestPath = option("--manifest", args) else { fail("vad-probs needs --manifest") }
    let vad = try SileroVAD()
    let clips = try manifest(manifestPath)
    let loadBefore = loadAverage()
    FileManager.default.createFile(atPath: outPath, contents: nil)
    let out = try FileHandle(forWritingTo: URL(fileURLWithPath: outPath))
    for clip in clips {
        let audio = try loadAudioFile(URL(fileURLWithPath: clip.path))
        let (activity, _) = vad.processStream(audio, state: SileroVAD.StreamState(), padFinalFrame: true)
        var probabilities: [Double] = []
        for (index, probability) in activity.frameProbabilities.enumerated() {
            guard let probability else { fail("vad-probs: Silero failed on \(clip.id) frame \(index)") }
            probabilities.append(Double(probability))
        }
        let row: [String: Any] = [
            "id": clip.id, "dur": Double(audio.count) / 16000,
            "frame_samples": SileroVAD.chunkSize, "sample_rate": SileroVAD.sampleRate,
            "probs": probabilities,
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

    default:
        fail("unknown command \(command)")
    }
} catch {
    fail("error: \(error)")
}
