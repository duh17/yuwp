// apple-speech-bench: replay 16 kHz mono WAV clips through Apple's on-device SpeechAnalyzer
// the way Oppi's Apple dictation path runs it, for the dictation harness
// (`benchmarks/lib/dictation_engines.py` `AppleSpeechEngine`).
//
// Mirrors oppi `clients/apple/Oppi/Core/Services/AppleOnDeviceVoiceProvider.swift` and
// `clients/apple/OppiCore/Models/ClientMessage.swift` (`DictationContextualStrings`) at
// oppi 14bd6df9c9a0d7447259443cc30e3a1036636c0a:
// - `speech`: SpeechTranscriber, preset transcriptionOptions [], reportingOptions
//   [.volatileResults], attributeOptions []; `dictation`: DictationTranscriber
//   `.progressiveLongDictation` (`makeTranscriber`).
// - Locale from `supportedLocale(equivalentTo:)`; assets through AssetInventory when the
//   locale is not installed; audio format from `bestAvailableAudioFormat` (`warmModel`).
// - SpeechAnalyzer options priority .userInitiated, modelRetention .processLifetime.
// - A nonempty dictionary goes in with `setContext` (contextualStrings [.general: capped
//   phrases]) after the analyzer is made and before `prepareToAnalyze` / `start`
//   (`AppleOnDeviceVoiceSession.start`); a throw is logged and the take goes on.
// - Audio through `AnalyzerInputConverter` (Oppi's iOS 27 `SpeechConverterFeed`).
// - Stop: flush the converter, finish input, `finalizeAndFinishThroughEndOfInput`, drain
//   results. The final text is the finalized results appended in order (Oppi's
//   `finalizedTranscript += text`).
//
// Usage: apple-speech-bench --transcriber speech|dictation --manifest <jsonl> --out <dir>
//            [--variant NAME [--dictionary <file>]]... [--chunk-ms 100] [--no-realtime]
// The manifest holds `{"id", "audio"}` rows. Each variant writes `<out>/<name>.jsonl`, one
// summary row per clip. Audio is fed in chunks paced to the wall clock (a live take), so
// stop-to-final is the analyzer's work after the last sample, as in the app.

@preconcurrency import AVFoundation
import CoreMedia
import Foundation
import Speech

// MARK: - Oppi's settings (copied)

enum DictationContextualStrings {
    static let maxPhraseCount = 100
    static let maxPhraseUTF8Bytes = 256
    static let maxTotalUTF8Bytes = 8192

    static func prepared(_ phrases: [String]) -> [String] {
        var result: [String] = []
        var totalBytes = 0
        result.reserveCapacity(min(maxPhraseCount, phrases.count))
        for raw in phrases {
            guard !containsControl(raw) else { continue }
            let phrase = trimBlanks(raw)
            guard !phrase.isEmpty else { continue }
            let bytes = phrase.utf8.count
            guard bytes <= maxPhraseUTF8Bytes else { continue }
            guard totalBytes + bytes <= maxTotalUTF8Bytes else { break }
            result.append(phrase)
            totalBytes += bytes
            if result.count == maxPhraseCount { break }
        }
        return result
    }

    private static let blankScalars: Set<UInt32> = [
        0x09, 0x0A, 0x0B, 0x0C, 0x0D,
        0x20, 0x85, 0xA0, 0x1680,
        0x2000, 0x2001, 0x2002, 0x2003, 0x2004, 0x2005, 0x2006, 0x2007, 0x2008, 0x2009, 0x200A,
        0x2028, 0x2029, 0x202F, 0x205F, 0x3000,
        0x200B, 0xFEFF,
    ]

    private static func containsControl(_ phrase: String) -> Bool {
        phrase.unicodeScalars.contains { scalar in
            scalar.value <= 0x1F || (0x7F...0x9F).contains(scalar.value)
        }
    }

    private static func trimBlanks(_ raw: String) -> String {
        let scalars = raw.unicodeScalars
        guard let first = scalars.firstIndex(where: { !blankScalars.contains($0.value) }) else { return "" }
        guard let last = scalars.lastIndex(where: { !blankScalars.contains($0.value) }) else { return "" }
        return String(scalars[first...last])
    }
}

enum OnDeviceDictationAnalysisContext {
    static func make(phrases: [String]) -> AnalysisContext {
        let context = AnalysisContext()
        let capped = DictationContextualStrings.prepared(phrases)
        if !capped.isEmpty {
            context.contextualStrings = [.general: capped]
        }
        return context
    }
}

enum AppleOnDeviceSpeechSettings {
    static let speechPreset = SpeechTranscriber.Preset(
        transcriptionOptions: [],
        reportingOptions: [.volatileResults],
        attributeOptions: []
    )
    static let dictationPreset = DictationTranscriber.Preset.progressiveLongDictation
    static let analyzerOptions = SpeechAnalyzer.Options(
        priority: .userInitiated,
        modelRetention: .processLifetime
    )
}

enum Kind: String { case speech, dictation }

enum TranscriberModule {
    case speech(SpeechTranscriber)
    case dictation(DictationTranscriber)

    init(kind: Kind, locale: Locale) {
        switch kind {
        case .speech:
            self = .speech(SpeechTranscriber(locale: locale, preset: AppleOnDeviceSpeechSettings.speechPreset))
        case .dictation:
            self = .dictation(DictationTranscriber(locale: locale, preset: AppleOnDeviceSpeechSettings.dictationPreset))
        }
    }

    var speechModule: any SpeechModule {
        switch self {
        case .speech(let transcriber): transcriber
        case .dictation(let transcriber): transcriber
        }
    }
}

// MARK: - CLI

struct Variant {
    let name: String
    var dictionary: String?
}

struct Options {
    var kind = Kind.speech
    var manifest = ""
    var out = ""
    var variants: [Variant] = []
    var chunkMs = 100
    var realtime = true
    var locale = "en-US"
}

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data("apple-speech-bench: \(message)\n".utf8))
    exit(2)
}

func log(_ message: String) {
    FileHandle.standardError.write(Data("[apple-speech] \(message)\n".utf8))
}

func parseOptions() -> Options {
    var options = Options()
    var args = CommandLine.arguments.dropFirst().makeIterator()
    func value(_ flag: String) -> String {
        guard let next = args.next() else { fail("\(flag) needs a value") }
        return next
    }
    while let arg = args.next() {
        switch arg {
        case "--transcriber":
            guard let kind = Kind(rawValue: value(arg)) else { fail("--transcriber is speech or dictation") }
            options.kind = kind
        case "--manifest": options.manifest = value(arg)
        case "--out": options.out = value(arg)
        case "--variant": options.variants.append(Variant(name: value(arg)))
        case "--dictionary":
            guard !options.variants.isEmpty else { fail("--dictionary follows a --variant") }
            options.variants[options.variants.count - 1].dictionary = value(arg)
        case "--chunk-ms":
            guard let ms = Int(value(arg)), ms > 0 else { fail("--chunk-ms is a positive integer") }
            options.chunkMs = ms
        case "--no-realtime": options.realtime = false
        case "--locale": options.locale = value(arg)
        default: fail("unknown argument \(arg)")
        }
    }
    if options.manifest.isEmpty || options.out.isEmpty { fail("--manifest and --out are required") }
    if options.variants.isEmpty { options.variants = [Variant(name: "base")] }
    return options
}

/// The harness's dictionary rule (`dictation_terms.load_dictionary`): `#` starts a comment,
/// lines are trimmed, repeats dropped.
func loadDictionary(_ path: String) -> [String] {
    guard let text = try? String(contentsOfFile: path, encoding: .utf8) else { fail("cannot read \(path)") }
    var phrases: [String] = []
    for line in text.split(separator: "\n", omittingEmptySubsequences: false) {
        let phrase = String(line.split(separator: "#", maxSplits: 1, omittingEmptySubsequences: false).first ?? "")
            .trimmingCharacters(in: .whitespaces)
        if !phrase.isEmpty, !phrases.contains(phrase) { phrases.append(phrase) }
    }
    return phrases
}

func readPCM16(_ path: String) -> [Int16] {
    guard let data = FileManager.default.contents(atPath: path), data.count > 44 else { fail("cannot read \(path)") }
    return data.dropFirst(44).withUnsafeBytes { raw in Array(raw.bindMemory(to: Int16.self)) }
}

// MARK: - one take

final class Collector: @unchecked Sendable {
    private let lock = NSLock()
    private var finalized = ""
    private var volatile = ""
    private var steps: [[String: Any]] = []

    func add(text: String, isFinal: Bool, rangeEnd: CMTime) {
        lock.withLock {
            if isFinal {
                finalized += text
                volatile = ""
            } else {
                volatile = text
            }
            let end = rangeEnd.isNumeric ? Int((rangeEnd.seconds * 16000).rounded()) : 0
            steps.append([
                "step": steps.count, "audio_end_sample": end, "committed_text": finalized,
                "active_text": volatile, "is_final": isFinal,
            ])
        }
    }

    var liveText: String { lock.withLock { (finalized + volatile) } }
    var finalText: String { lock.withLock { finalized } }
    var stepRows: [[String: Any]] { lock.withLock { steps } }
}

struct Take {
    let finalText: String
    let liveText: String
    let stopMs: Double
    let lateMs: Double
    let setContext: String
    let contextPhrases: Int?
    let steps: [[String: Any]]
}

func runTake(
    kind: Kind, locale: Locale, format: AVAudioFormat, samples: [Int16], phrases: [String],
    chunkMs: Int, realtime: Bool
) async throws -> Take {
    let transcriber = TranscriberModule(kind: kind, locale: locale)
    let analyzer = SpeechAnalyzer(modules: [transcriber.speechModule], options: AppleOnDeviceSpeechSettings.analyzerOptions)
    var setContext = "none"
    var contextPhrases: Int?
    if !phrases.isEmpty {
        do {
            try await analyzer.setContext(OnDeviceDictationAnalysisContext.make(phrases: phrases))
            setContext = "ok"
            contextPhrases = await analyzer.context.contextualStrings[.general]?.count ?? 0
        } catch {
            setContext = "error: \(error)"
        }
    }

    let (inputs, continuation) = AsyncStream<AnalyzerInput>.makeStream()
    try await analyzer.prepareToAnalyze(in: format)
    try await analyzer.start(inputSequence: inputs)

    let collector = Collector()
    let results = Task {
        switch transcriber {
        case .speech(let module):
            for try await result in module.results {
                collector.add(text: String(result.text.characters), isFinal: result.isFinal, rangeEnd: result.range.end)
            }
        case .dictation(let module):
            for try await result in module.results {
                collector.add(text: String(result.text.characters), isFinal: result.isFinal, rangeEnd: result.range.end)
            }
        }
    }

    guard let sourceFormat = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 16000, channels: 1, interleaved: true) else {
        fail("no 16 kHz Int16 format")
    }
    let converter = AnalyzerInputConverter(analyzerFormat: format)
    let chunk = max(1, 16000 * chunkMs / 1000)
    let clock = ContinuousClock()
    let started = clock.now
    var late = Duration.zero
    var offset = 0
    while offset < samples.count {
        let count = min(chunk, samples.count - offset)
        let due = started + .microseconds(Int64(offset + count) * 1_000_000 / 16000)
        if realtime {
            if clock.now < due { try await Task.sleep(until: due, clock: clock) } else { late = max(late, clock.now - due) }
        }
        guard let buffer = AVAudioPCMBuffer(pcmFormat: sourceFormat, frameCapacity: AVAudioFrameCount(count)),
              let channel = buffer.int16ChannelData else { fail("cannot allocate a PCM buffer") }
        buffer.frameLength = AVAudioFrameCount(count)
        samples.withUnsafeBufferPointer { source in
            channel[0].update(from: source.baseAddress! + offset, count: count)
        }
        for input in try converter.convert(buffer, at: AVAudioTime(sampleTime: AVAudioFramePosition(offset), atRate: 16000)) {
            continuation.yield(input)
        }
        offset += count
    }

    // Stop: the audio has ended (the last chunk's wall time); Oppi flushes the capture,
    // finishes the input and finalizes, then drains the results.
    let stopBegin = clock.now
    for input in try converter.flush() { continuation.yield(input) }
    continuation.finish()
    try await analyzer.finalizeAndFinishThroughEndOfInput()
    try await results.value
    let stop = clock.now - stopBegin

    func ms(_ duration: Duration) -> Double {
        Double(duration.components.seconds) * 1000 + Double(duration.components.attoseconds) / 1e15
    }
    return Take(
        finalText: collector.finalText, liveText: collector.liveText, stopMs: ms(stop), lateMs: ms(late),
        setContext: setContext, contextPhrases: contextPhrases, steps: collector.stepRows
    )
}

// MARK: - main

func ensureAssets(kind: Kind, locale: Locale) async throws -> AVAudioFormat {
    let localeID = locale.identifier(.bcp47)
    let probe = TranscriberModule(kind: kind, locale: locale)
    let installed: [Locale]
    switch kind {
    case .speech: installed = await SpeechTranscriber.installedLocales
    case .dictation: installed = await DictationTranscriber.installedLocales
    }
    if installed.contains(where: { $0.identifier(.bcp47) == localeID }) {
        log("\(kind.rawValue) model already installed for \(localeID)")
    } else if let request = try await AssetInventory.assetInstallationRequest(supporting: [probe.speechModule]) {
        log("downloading the \(kind.rawValue) model for \(localeID) (AssetInventory)")
        try await request.downloadAndInstall()
        log("download complete")
    }
    guard let format = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [probe.speechModule]) else {
        fail("no analyzer audio format for \(kind.rawValue)")
    }
    return format
}

func resolveLocale(kind: Kind, requested: Locale) async -> Locale {
    let supported: Locale?
    switch kind {
    case .speech:
        guard SpeechTranscriber.isAvailable else { fail("SpeechTranscriber is not available on this Mac") }
        supported = await SpeechTranscriber.supportedLocale(equivalentTo: requested)
    case .dictation:
        supported = await DictationTranscriber.supportedLocale(equivalentTo: requested)
    }
    guard let supported else { fail("\(kind.rawValue) does not support \(requested.identifier(.bcp47))") }
    return supported
}

func jsonLine(_ object: [String: Any]) -> Data {
    guard let data = try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]) else {
        fail("cannot encode a row")
    }
    return data + Data("\n".utf8)
}

let options = parseOptions()
let locale = await resolveLocale(kind: options.kind, requested: Locale(identifier: options.locale))
let format: AVAudioFormat
do { format = try await ensureAssets(kind: options.kind, locale: locale) } catch { fail("asset install failed: \(error)") }
log("\(options.kind.rawValue) \(locale.identifier(.bcp47)) format \(format)")

guard let manifestText = try? String(contentsOfFile: options.manifest, encoding: .utf8) else { fail("cannot read \(options.manifest)") }
let clips: [(id: String, audio: String)] = manifestText.split(separator: "\n").compactMap { line in
    guard let object = try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any],
          let id = object["id"] as? String, let audio = object["audio"] as? String else { return nil }
    return (id, audio)
}
try FileManager.default.createDirectory(atPath: options.out, withIntermediateDirectories: true)

for variant in options.variants {
    let phrases = variant.dictionary.map(loadDictionary) ?? []
    let path = "\(options.out)/\(variant.name).jsonl"
    FileManager.default.createFile(atPath: path, contents: nil)
    guard let handle = FileHandle(forWritingAtPath: path) else { fail("cannot write \(path)") }
    for (index, clip) in clips.enumerated() {
        let samples = readPCM16(clip.audio)
        var row: [String: Any] = [
            "id": clip.id, "variant": variant.name, "transcriber": options.kind.rawValue,
            "locale": locale.identifier(.bcp47), "audio_s": Double(samples.count) / 16000,
            "phrases": phrases.count,
        ]
        do {
            let take = try await runTake(
                kind: options.kind, locale: locale, format: format, samples: samples, phrases: phrases,
                chunkMs: options.chunkMs, realtime: options.realtime
            )
            row["final_text"] = take.finalText
            row["live_text"] = take.liveText
            row["stop_ms"] = take.stopMs
            row["late_ms"] = take.lateMs
            row["set_context"] = take.setContext
            row["context_phrases"] = take.contextPhrases ?? NSNull()
            row["steps"] = take.steps
        } catch {
            row["error"] = "\(error)"
        }
        handle.write(jsonLine(row))
        log("\(variant.name) \(index + 1)/\(clips.count) \(clip.id) set_context=\(row["set_context"] ?? "-")"
            + " stop_ms=\(row["stop_ms"] ?? "-")" + (row["error"].map { " ERROR \($0)" } ?? ""))
    }
    try handle.close()
}
