import FishRealtime
import Foundation
@preconcurrency import MLX
import NativeTTS

let atdUsage = """
Usage: yuwp-tts atd --model <fishaudio/realtime1-mini-atd dir> --input <wav>
                    [--reply A-B]... [--preroll N] [--soft-reset-chunks N] [--hard-reset-chunks N]
                    [--tail-silence S] [--realtime] [--repeat N] [--out <jsonl>] [--verify-fixture <jsonl>] [--json]

Runs Fish Audio Realtime1-Mini-ATD over a 16 kHz WAV in 320 ms chunks, like the model's
quickstart.py, and prints each chunk whose raw or decoded token is a turn event.

  --reply A-B          The assistant is speaking during [A, B) seconds (repeatable); a chunk is
                       playing when a span covers at least 160 ms of it
  --preroll N          Silent preroll chunks (default: the checkpoint's, 4)
  --soft-reset-chunks  Override the soft (quiet) context reset threshold
  --hard-reset-chunks  Override the hard context reset threshold
  --tail-silence S     Append S seconds of silence
  --realtime           Feed chunks at real-time pace (one per 320 ms) instead of back to back
  --repeat N           Run the input N times, each on a new stream (latency samples)
  --out <jsonl>        Write per-chunk rows in the reference fixture schema (last run)
  --verify-fixture     Compare the last run with a reference JSONL (quickstart.py --verify-fixture)
  --json               Print a JSON summary (latency, memory, verification) on stdout
"""

struct AtdOptions {
    var modelPath: String?
    var inputPath: String?
    var replies: [(Double, Double)] = []
    var preroll: Int?
    var softReset: Int?
    var hardReset: Int?
    var tailSilence = 0.0
    var realtime = false
    var repeats = 1
    var outPath: String?
    var fixturePath: String?
    var json = false
}

func parseAtdOptions(_ args: [String]) throws -> AtdOptions {
    var options = AtdOptions()
    var i = 0
    while i < args.count {
        func value() throws -> String {
            guard i + 1 < args.count else { throw Realtime1Error.invalidInput("\(args[i]) needs a value") }
            i += 1
            return args[i]
        }
        func integer() throws -> Int {
            let text = try value()
            guard let number = Int(text) else { throw Realtime1Error.invalidInput("\(args[i - 1]) needs an integer, got \(text)") }
            return number
        }
        switch args[i] {
        case "--model": options.modelPath = try value()
        case "--input", "--wav": options.inputPath = try value()
        case "--reply":
            let spec = try value()
            let parts = spec.split(separator: "-").map { Double($0) }
            guard parts.count == 2, let a = parts[0], let b = parts[1], a >= 0, b > a else {
                throw Realtime1Error.invalidInput("invalid --reply span \(spec); expected A-B seconds with 0 <= A < B")
            }
            options.replies.append((a, b))
        case "--preroll", "--preroll-chunks": options.preroll = try integer()
        case "--soft-reset-chunks": options.softReset = try integer()
        case "--hard-reset-chunks": options.hardReset = try integer()
        case "--tail-silence": options.tailSilence = Double(try value()) ?? 0
        case "--realtime": options.realtime = true
        case "--repeat": options.repeats = max(1, try integer())
        case "--out": options.outPath = try value()
        case "--verify-fixture": options.fixturePath = try value()
        case "--json": options.json = true
        case "--help", "-h":
            print(atdUsage)
            exit(0)
        default:
            throw Realtime1Error.invalidInput("unknown atd option \(args[i])")
        }
        i += 1
    }
    return options
}

func runAtd(_ args: [String]) throws {
    let options = try parseAtdOptions(args)
    guard let modelPath = options.modelPath, let inputPath = options.inputPath else {
        throw Realtime1Error.invalidInput("atd requires --model and --input")
    }
    configureDrama3Metal()
    MLX.Memory.cacheLimit = InferenceGate.cacheLimitBytes

    let loadStart = Date()
    let detector = try AtdTurnDetector.load(directory: URL(fileURLWithPath: modelPath).standardizedFileURL)
    let loadSeconds = Date().timeIntervalSince(loadStart)
    let warmup = try detector.warmup()
    fputs(String(format: "Loaded ATD in %.1fs; warm-up chunks %@ ms\n", loadSeconds, warmup.map { String(format: "%.0f", $0 * 1000) }.joined(separator: ", ")), stderr)

    let (_, audio) = try loadAudioArray(from: URL(fileURLWithPath: inputPath), sampleRate: AtdConfig.sampleRate)
    let pcm = audio.asArray(Float.self) + [Float](repeating: 0, count: Int((options.tailSilence * Double(AtdConfig.sampleRate)).rounded()))
    let chunkCount = max(0, (pcm.count - AtdConfig.chunkOverhangSamples) / AtdConfig.chunkSamples)
    let chunkSeconds = Double(AtdConfig.chunkSamples) / Double(AtdConfig.sampleRate)
    func playing(_ chunk: Int) -> Bool {
        let lo = Double(chunk) * chunkSeconds
        let hi = lo + chunkSeconds
        return options.replies.contains { min(hi, $0.1) - max(lo, $0.0) >= 0.16 }
    }

    MLX.Memory.peakMemory = 0
    var runs: [[AtdChunkResult]] = []
    for run in 0 ..< options.repeats {
        let stream = try detector.makeStream(
            prerollChunks: options.preroll, softResetChunks: options.softReset, hardResetChunks: options.hardReset
        )
        var results: [AtdChunkResult] = []
        var fed = 0
        let start = Date()
        for chunk in 0 ..< chunkCount {
            if options.realtime {
                let wait = start.addingTimeInterval(Double(chunk + 1) * chunkSeconds).timeIntervalSinceNow
                if wait > 0 { Thread.sleep(forTimeInterval: wait) }
            }
            let need = AtdConfig.chunkAvailable(atSamples: chunk)
            let result = try stream.step(Array(pcm[fed ..< need]), playing: playing(chunk))
            fed = need
            results.append(result)
            if run == options.repeats - 1, !options.json { printAtdEvent(result) }
        }
        runs.append(results)
    }
    let results = runs.last ?? []
    let rows = results.map(atdRow)
    if let outPath = options.outPath {
        let lines = try rows.map { String(decoding: try JSONSerialization.data(withJSONObject: $0, options: [.sortedKeys]), as: UTF8.self) }
        try (lines.joined(separator: "\n") + "\n").write(toFile: outPath, atomically: true, encoding: .utf8)
    }

    var summary: [String: Any] = [
        "input": inputPath,
        "chunks": chunkCount,
        "runs": options.repeats,
        "preroll_chunks": options.preroll ?? detector.config.prerollChunks,
        "load_seconds": loadSeconds,
        "warmup_chunk_ms": warmup.map { $0 * 1000 },
        "latency": atdLatency(runs),
        "mlx_active_bytes": MLX.Memory.activeMemory,
        "mlx_peak_bytes": MLX.Memory.peakMemory,
        "footprint_bytes": processFootprint().current,
        "footprint_peak_bytes": processFootprint().peak,
    ]
    var verified = true
    if let fixturePath = options.fixturePath {
        let report = try verifyAtdFixture(rows: rows, fixture: URL(fileURLWithPath: fixturePath))
        verified = report["ok"] as? Bool ?? false
        summary["verification"] = report
        if !options.json {
            let data = try JSONSerialization.data(withJSONObject: report, options: [.sortedKeys])
            print("Fixture verification (\(verified ? "PASS" : "FAIL")): \(String(decoding: data, as: UTF8.self))")
        }
    }
    if options.json {
        let data = try JSONSerialization.data(withJSONObject: summary, options: [.prettyPrinted, .sortedKeys])
        print(String(decoding: data, as: UTF8.self))
    } else if let latency = summary["latency"] as? [String: Any] {
        let data = try JSONSerialization.data(withJSONObject: latency, options: [.sortedKeys])
        print("Processed \(chunkCount) chunks × \(options.repeats); step latency \(String(decoding: data, as: UTF8.self))")
        print(String(format: "MLX peak %.2f GB, footprint %.2f GB", Double(MLX.Memory.peakMemory) / 1e9, Double(processFootprint().current) / 1e9))
    }
    if !verified { throw Realtime1Error.invalidInput("fixture verification failed") }
}

private func printAtdEvent(_ result: AtdChunkResult) {
    let d = result.decision
    guard !d.decoded.isBackground || !d.raw.isBackground || d.reset != nil else { return }
    var notes = [d.aggregatorRule?.rawValue, d.stateMachineRule?.rawValue].compactMap { $0 }
    if let reset = d.reset { notes.append("reset:\(reset.reason.rawValue)") }
    let state = result.playing ? "<|asst_playing|>" : "<|asst_idle|>"
    let line = String(
        format: "chunk %4d  ctx=%4d  t=%6.2fs  %-17@  raw=%-26@ decoded=%@",
        result.chunk, result.contextChunk, result.endSeconds, state, d.raw.rawValue, d.decoded.rawValue
    )
    print(line + (notes.isEmpty ? "" : "  (\(notes.joined(separator: ", ")))"))
}

/// One chunk in the reference fixture schema.
private func atdRow(_ result: AtdChunkResult) -> [String: Any] {
    let names = AtdTurnToken.allCases.map(\.rawValue)
    let d = result.decision
    return [
        "chunk": result.chunk,
        "engine_chunk": result.engineChunk,
        "ctx_chunk": result.contextChunk,
        "t_end_s": (result.endSeconds * 100).rounded() / 100,
        "state": result.playing ? "<|asst_playing|>" : "<|asst_idle|>",
        "raw": d.raw.rawValue,
        "aggregated": d.aggregated.rawValue,
        "decoded": d.decoded.rawValue,
        "aggregator_rule": d.aggregatorRule?.rawValue ?? NSNull(),
        "state_machine_rule": d.stateMachineRule?.rawValue ?? NSNull(),
        "reset_reason": d.reset?.reason.rawValue ?? NSNull(),
        "probs": Dictionary(uniqueKeysWithValues: zip(names, result.probabilities)),
        "logits": Dictionary(uniqueKeysWithValues: zip(names, result.logits.map { (Double($0) * 1e5).rounded() / 1e5 })),
        "step_ms": result.timings.totalSeconds * 1000,
        "timings_ms": [
            "preroll": result.timings.prerollSeconds * 1000,
            "mel": result.timings.melSeconds * 1000,
            "encoder": result.timings.encoderSeconds * 1000,
            "backbone": result.timings.backboneSeconds * 1000,
            "decode": result.timings.decodeSeconds * 1000,
        ],
    ]
}

/// Step latency over every run: the first step (which runs the preroll) apart from the rest.
private func atdLatency(_ runs: [[AtdChunkResult]]) -> [String: Any] {
    func stats(_ values: [Double]) -> [String: Double] {
        let sorted = values.sorted()
        guard !sorted.isEmpty else { return [:] }
        func percentile(_ p: Double) -> Double { sorted[min(sorted.count - 1, Int((p * Double(sorted.count - 1)).rounded()))] }
        return ["median_ms": percentile(0.5) * 1000, "p95_ms": percentile(0.95) * 1000, "max_ms": sorted[sorted.count - 1] * 1000, "count": Double(sorted.count)]
    }
    let steady = runs.flatMap { $0.dropFirst() }
    return [
        "first_step": stats(runs.compactMap(\.first).map(\.timings.totalSeconds)),
        "first_step_preroll": stats(runs.compactMap(\.first).map(\.timings.prerollSeconds)),
        "step": stats(steady.map(\.timings.totalSeconds)),
        "mel": stats(steady.map(\.timings.melSeconds)),
        "encoder": stats(steady.map(\.timings.encoderSeconds)),
        "backbone": stats(steady.map(\.timings.backboneSeconds)),
        "decode": stats(steady.map(\.timings.decodeSeconds)),
    ]
}

/// quickstart.py `verify_against_fixture`: every contract column exact, probabilities within 0.05 and
/// logits within 0.2; decoded mismatches list both sides' probabilities.
private func verifyAtdFixture(rows: [[String: Any]], fixture: URL) throws -> [String: Any] {
    let reference = try String(contentsOf: fixture, encoding: .utf8).split(separator: "\n").compactMap {
        try JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any]
    }
    guard reference.count == rows.count else {
        return ["ok": false, "error": "chunk count mismatch: got \(rows.count), expected \(reference.count)"]
    }
    let exact = ["chunk", "engine_chunk", "ctx_chunk", "state", "raw", "aggregated", "decoded", "aggregator_rule", "state_machine_rule", "reset_reason"]
    var matches = Dictionary(uniqueKeysWithValues: exact.map { ($0, 0) })
    var mismatches: [[String: Any]] = []
    var maxProb = 0.0
    var maxLogit = 0.0
    var maxProbChunk = 0
    for (index, (got, ref)) in zip(rows, reference).enumerated() {
        for column in exact {
            if let g = got[column] as? NSObject, let r = ref[column] as? NSObject, g.isEqual(r) {
                matches[column, default: 0] += 1
            } else {
                var entry: [String: Any] = ["row": index, "field": column, "got": got[column] ?? NSNull(), "ref": ref[column] ?? NSNull()]
                if column == "decoded" || column == "raw" {
                    entry["got_probs"] = got["probs"]
                    entry["ref_probs"] = ref["probs"]
                }
                mismatches.append(entry)
            }
        }
        if let g = got["t_end_s"] as? Double, let r = ref["t_end_s"] as? Double, abs(g - r) <= 1e-6 {
            matches["t_end_s", default: 0] += 1
        } else {
            mismatches.append(["row": index, "field": "t_end_s", "got": got["t_end_s"] ?? NSNull(), "ref": ref["t_end_s"] ?? NSNull()])
        }
        for (vector, isProb) in [("probs", true), ("logits", false)] {
            guard let g = got[vector] as? [String: Double], let r = ref[vector] as? [String: Double], Set(g.keys) == Set(r.keys) else {
                mismatches.append(["row": index, "field": vector, "error": "missing_or_key_mismatch"])
                continue
            }
            for (name, value) in r {
                let diff = abs((g[name] ?? .nan) - value)
                if isProb {
                    if diff > maxProb { maxProb = diff; maxProbChunk = index }
                } else {
                    maxLogit = max(maxLogit, diff)
                }
            }
        }
    }
    let ok = matches.values.allSatisfy { $0 == rows.count } && mismatches.isEmpty && maxProb <= 0.05 && maxLogit <= 0.2
    return [
        "ok": ok,
        "chunks": rows.count,
        "column_matches": matches.mapValues { "\($0)/\(rows.count)" },
        "max_prob_abs_diff": maxProb,
        "max_prob_abs_diff_chunk": maxProbChunk,
        "max_logit_abs_diff": maxLogit,
        "mismatches": Array(mismatches.prefix(10)),
    ]
}
