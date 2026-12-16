// vad-bench — Yuwp's Silero VAD over a clip manifest ({"id", "wav"} per line).
//
//   vad-bench vad-probs --manifest <m.jsonl> --out <p.jsonl>
//       The pipeline's Silero VAD speech probability per 36 ms frame for each clip, for the
//       dictation replay harness's personal labels and per-step speech evidence.
//   vad-bench vad --manifest <m.jsonl> --out <v.jsonl>
//       The batch pipeline's Silero VAD pre-chunking alone per clip: its time and the chunks it yields.
//
// Each run also writes <out>.meta.json with the 1-minute load average before and after.

import Darwin
import Foundation
import NativeASR

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(2)
}

func option(_ name: String, _ args: [String]) -> String? {
    guard let index = args.firstIndex(of: name), index + 1 < args.count else { return nil }
    return args[index + 1]
}

func loadAverage() -> Double {
    var loads = [Double](repeating: 0, count: 3)
    return getloadavg(&loads, 3) > 0 ? loads[0] : -1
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

/// One JSON row per clip into `outPath`, then `<outPath>.meta.json`.
func writeRows(_ clips: [Clip], to outPath: String, row: (Clip, [Float]) throws -> [String: Any]) throws {
    let loadBefore = loadAverage()
    FileManager.default.createFile(atPath: outPath, contents: nil)
    let out = try FileHandle(forWritingTo: URL(fileURLWithPath: outPath))
    for clip in clips {
        let audio = try loadAudioFile(URL(fileURLWithPath: clip.path))
        out.write(try JSONSerialization.data(withJSONObject: try row(clip, audio)))
        out.write(Data("\n".utf8))
    }
    try out.close()
    let meta: [String: Any] = ["loadavg_1m_start": loadBefore, "loadavg_1m_end": loadAverage(), "clips": clips.count]
    try JSONSerialization.data(withJSONObject: meta, options: [.prettyPrinted, .sortedKeys])
        .write(to: URL(fileURLWithPath: outPath + ".meta.json"))
}

let args = Array(CommandLine.arguments.dropFirst())
guard let command = args.first, ["vad", "vad-probs"].contains(command),
      let manifestPath = option("--manifest", args), let outPath = option("--out", args)
else {
    fail("usage: vad-bench vad-probs|vad --manifest <m.jsonl> --out <out.jsonl>")
}

do {
    let vad = try SileroVAD()
    let clips = try manifest(manifestPath)
    if command == "vad-probs" {
        // Silero per 36 ms frame, in order, as one stream over the whole clip.
        try writeRows(clips, to: outPath) { clip, audio in
            let (activity, _) = vad.processStream(audio, state: SileroVAD.StreamState(), padFinalFrame: true)
            var probabilities: [Double] = []
            for (index, probability) in activity.frameProbabilities.enumerated() {
                guard let probability else { fail("vad-probs: Silero failed on \(clip.id) frame \(index)") }
                probabilities.append(Double(probability))
            }
            return [
                "id": clip.id, "dur": Double(audio.count) / 16000,
                "frame_samples": SileroVAD.chunkSize, "sample_rate": SileroVAD.sampleRate,
                "probs": probabilities,
            ]
        }
    } else {
        // Warm the model on the first clip so the first row's time is not the compile.
        if let first = clips.first {
            _ = try BatchTranscriptionPipeline.chunkAudio(try loadAudioFile(URL(fileURLWithPath: first.path)), vad: vad)
        }
        try writeRows(clips, to: outPath) { clip, audio in
            let start = DispatchTime.now().uptimeNanoseconds
            let chunks = try BatchTranscriptionPipeline.chunkAudio(audio, vad: vad)
            let elapsed = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
            return [
                "id": clip.id, "dur": Double(audio.count) / 16000, "vad_s": elapsed, "chunks": chunks.count,
                "chunk_s": chunks.map(\.duration), "chunked_s": chunks.reduce(0) { $0 + $1.duration },
            ]
        }
    }
} catch {
    fail("vad-bench \(command): \(error.localizedDescription)")
}
