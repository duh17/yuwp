// Smart Turn parity/latency harness. Compiled standalone together with the
// production scorer (no SwiftPM target):
//
//   swiftc -O -parse-as-library scripts/smart_turn_harness.swift \
//       Sources/NativeASR/SmartTurn.swift -o /tmp/smart-turn-harness
//
// Driven by scripts/smart_turn_parity.py and scripts/smart_turn_bench.py.
//
//   score    --model M --units U --clips BLOB --index JSON --dtype i16|f32 --out LOGITS.f32 [--e2e]
//   features --model M --clips BLOB --index JSON --dtype i16|f32 --ids 0,1,2 --out FEATS.f32
//   bench    --model M --units U --clips BLOB --index JSON --dtype i16|f32 --iters N [--e2e]
//            [--duration-seconds S]   (loop until S seconds elapsed; for contention runs)
//            [--interval-ms MS]       (sleep between calls, e.g. a paced end-of-turn poll)
//
// Units: cpu | gpu | ane | all. `--e2e` drives the in-graph front-end variants
// (input "audio", 1×128000) with Swift-side truncate/left-pad only.

import CoreML
import Foundation

// SmartTurn.swift resolves its bundled model through SwiftPM's `Bundle.module`;
// the harness always passes an explicit model URL.
extension Bundle {
    static var module: Bundle { .main }
}

struct Clips {
    let data: Data
    let dtype: String
    let ranges: [(offset: Int, length: Int)]

    init(blob: String, index: String, dtype: String) throws {
        data = try Data(contentsOf: URL(fileURLWithPath: blob), options: .alwaysMapped)
        self.dtype = dtype
        let json = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: index)))
        guard let rows = json as? [[Int]] else { throw HarnessError.usage("index must be [[offset, length]]") }
        ranges = rows.map { ($0[0], $0[1]) }
    }

    func samples(_ i: Int) -> [Float] {
        let (offset, length) = ranges[i]
        return data.withUnsafeBytes { raw in
            if dtype == "i16" {
                let p = raw.baseAddress!.assumingMemoryBound(to: Int16.self) + offset
                return (0 ..< length).map { Float(p[$0]) / 32768 }
            }
            let p = raw.baseAddress!.assumingMemoryBound(to: Float.self) + offset
            return Array(UnsafeBufferPointer(start: p, count: length))
        }
    }
}

enum HarnessError: Error {
    case usage(String)
}

func computeUnits(_ name: String) throws -> MLComputeUnits {
    switch name {
    case "cpu": return .cpuOnly
    case "gpu": return .cpuAndGPU
    case "ane": return .cpuAndNeuralEngine
    case "all": return .all
    default: throw HarnessError.usage("unknown units \(name)")
    }
}

/// In-graph front-end variant: Swift only truncates/left-pads to 8 s.
final class EndToEndScorer {
    let model: MLModel
    let audio: MLMultiArray
    let provider: MLFeatureProvider

    init(url: URL, units: MLComputeUnits) throws {
        let config = MLModelConfiguration()
        config.computeUnits = units
        model = try MLModel(contentsOf: url, configuration: config)
        audio = try MLMultiArray(shape: [1, NSNumber(value: SmartTurn.windowSampleCount)], dataType: .float32)
        provider = try MLDictionaryFeatureProvider(dictionary: ["audio": MLFeatureValue(multiArray: audio)])
    }

    func logit(_ samples: [Float]) throws -> Float {
        let n = SmartTurn.windowSampleCount
        let kept = min(samples.count, n)
        let p = audio.dataPointer.assumingMemoryBound(to: Float.self)
        p.update(repeating: 0, count: n - kept)
        samples.withUnsafeBufferPointer { src in
            if kept > 0 { (p + n - kept).update(from: src.baseAddress! + src.count - kept, count: kept) }
        }
        let out = try model.prediction(from: provider)
        guard let value = out.featureValue(for: "logit")?.multiArrayValue else { throw HarnessError.usage("no logit") }
        return value[0].floatValue
    }
}

func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) / 1e6 }

func percentile(_ values: [Double], _ q: Double) -> Double {
    let sorted = values.sorted()
    let rank = q * Double(sorted.count - 1)
    let lo = Int(rank.rounded(.down)), hi = Int(rank.rounded(.up))
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (rank - Double(lo))
}

func writeFloats(_ values: [Float], to path: String) throws {
    try values.withUnsafeBufferPointer { Data(buffer: $0) }.write(to: URL(fileURLWithPath: path))
}

@main
struct Harness {
    static func main() throws {
        var args = Array(CommandLine.arguments.dropFirst())
        guard !args.isEmpty else { throw HarnessError.usage("mode required") }
        let mode = args.removeFirst()
        var options: [String: String] = [:]
        var flags: Set<String> = []
        var i = 0
        while i < args.count {
            let key = String(args[i].dropFirst(2))
            if i + 1 < args.count, !args[i + 1].hasPrefix("--") {
                options[key] = args[i + 1]
                i += 2
            } else {
                flags.insert(key)
                i += 1
            }
        }
        func option(_ key: String) throws -> String {
            guard let value = options[key] else { throw HarnessError.usage("--\(key) required") }
            return value
        }

        let modelURL = URL(fileURLWithPath: try option("model"))
        let units = try computeUnits(options["units"] ?? "ane")
        let clips = try Clips(blob: try option("clips"), index: try option("index"), dtype: options["dtype"] ?? "i16")
        let e2e = flags.contains("e2e")

        let loadStart = now()
        let scorer: SmartTurn? = e2e ? nil : try SmartTurn(modelURL: modelURL, computeUnits: units)
        let e2eScorer: EndToEndScorer? = e2e ? try EndToEndScorer(url: modelURL, units: units) : nil
        let loadMs = now() - loadStart
        func logit(_ samples: [Float]) throws -> Float {
            if let scorer { return try scorer.completionLogit(samples) }
            return try e2eScorer!.logit(samples)
        }

        switch mode {
        case "score":
            var logits: [Float] = []
            logits.reserveCapacity(clips.ranges.count)
            for index in clips.ranges.indices {
                logits.append(try logit(clips.samples(index)))
            }
            try writeFloats(logits, to: try option("out"))
            print("scored \(logits.count) clips")

        case "features":
            guard let scorer else { throw HarnessError.usage("features needs the feature model") }
            let ids = try option("ids").split(separator: ",").map { Int($0)! }
            var out: [Float] = []
            for id in ids { out += scorer.logMelFeatures(clips.samples(id)) }
            try writeFloats(out, to: try option("out"))
            print("wrote features for \(ids.count) clips")

        case "bench":
            let iterations = Int(options["iters"] ?? "300")!
            let duration = options["duration-seconds"].map { Double($0)! * 1000 }
            let intervalMs = options["interval-ms"].map { Double($0)! } ?? 0
            let inputs = (0 ..< min(64, clips.ranges.count)).map { clips.samples($0) }

            let firstStart = now()
            _ = try logit(inputs[0])
            let firstMs = now() - firstStart
            for k in 0 ..< 20 { _ = try logit(inputs[k % inputs.count]) }

            var total: [Double] = []
            var frontend: [Double] = []
            let benchStart = now()
            var k = 0
            while duration.map({ now() - benchStart < $0 }) ?? (k < iterations) {
                let samples = inputs[k % inputs.count]
                if let scorer {
                    let t0 = now()
                    _ = scorer.logMelFeatures(samples)
                    frontend.append(now() - t0)
                }
                let t1 = now()
                _ = try logit(samples)
                total.append(now() - t1)
                k += 1
                if intervalMs > 0 { usleep(useconds_t(intervalMs * 1000)) }
            }
            var result: [String: Any] = [
                "units": options["units"] ?? "ane",
                "model": modelURL.lastPathComponent,
                "e2e": e2e,
                "load_ms": loadMs,
                "first_call_ms": firstMs,
                "calls": total.count,
                "p50_ms": percentile(total, 0.5),
                "p95_ms": percentile(total, 0.95),
                "mean_ms": total.reduce(0, +) / Double(total.count),
            ]
            if !frontend.isEmpty {
                result["frontend_p50_ms"] = percentile(frontend, 0.5)
                result["frontend_p95_ms"] = percentile(frontend, 0.95)
            }
            let json = try JSONSerialization.data(withJSONObject: result, options: [.sortedKeys])
            print(String(decoding: json, as: UTF8.self))

        default:
            throw HarnessError.usage("unknown mode \(mode)")
        }
    }
}
