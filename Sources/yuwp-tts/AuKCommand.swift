import Foundation
import NativeTTS
import YuwpHTTPServerSupport

func runAuKConvert(_ args: [String]) throws {
    var source: String?
    var thinker: String?
    var output: String?
    var bits: Int?
    var i = 0
    while i < args.count {
        let arg = args[i]
        func takeValue() -> String? {
            guard i + 1 < args.count else { return nil }
            i += 1
            return args[i]
        }
        switch arg {
        case "--src", "--source": source = takeValue()
        case "--thinker-src", "--thinker", "--qwen": thinker = takeValue()
        case "--out", "--output", "--dst": output = takeValue()
        case "--bits": bits = takeValue().flatMap(Int.init)
        case "--help", "-h":
            print("""
            Usage: yuwp-tts convert-auk --src <AuK-Flash-or-AuK-dir> --thinker-src <Qwen2.5-Omni-3B or auk-flash-mlx> --out <mlx-dir> [--bits 8]

            Converts official PyTorch AuK-Flash or AuK Base weights to MLX safetensors.
            Detects the variant from the source directory (auk_flash.safetensors vs auk_base.safetensors).
            --thinker-src may be Qwen2.5-Omni-3B or an already-converted mlx directory (reuses thinker).
            Runtime inference is pure Swift/MLX and does not call Python.
            """)
            return
        default:
            break
        }
        i += 1
    }
    guard let source, let thinker, let output else {
        throw AuKError.invalidInput("convert-auk requires --src, --thinker-src, and --out")
    }
    if let bits, bits != 4 && bits != 8 {
        throw AuKError.invalidInput("--bits must be 4 or 8")
    }
    let result = try AuKConvert.convertDirectory(
        source: URL(fileURLWithPath: source).standardizedFileURL,
        thinkerSource: URL(fileURLWithPath: thinker).standardizedFileURL,
        output: URL(fileURLWithPath: output).standardizedFileURL,
        bits: bits
    )
    let variant: String
    switch inspectAuKModelDirectory(result.outputDirectory) {
    case .converted(let detected), .pytorchSource(let detected):
        variant = detected.rawValue
    case .unknown:
        variant = "unknown"
    }
    fputs(
        "Converted AuK (\(variant)) to \(result.outputDirectory.path) (vae=\(result.vaeTensors) dit=\(result.ditTensors) thinker=\(result.thinkerTensors))\n",
        stderr
    )
}

func runAuKGenerate(options: TTSTestOptions) async throws {
    guard let modelPath = options.modelPath else {
        throw AuKError.invalidInput("--model <auk-mlx-dir> is required")
    }
    let plan = try aukPlan(from: options)
    let thinkerURL = options.thinkerPath.map { URL(fileURLWithPath: $0).standardizedFileURL }
    let engine = try await AuKEngine.load(
        modelDirectory: URL(fileURLWithPath: modelPath).standardizedFileURL,
        thinkerDirectory: thinkerURL,
        bits: options.bits
    )
    let refURL = options.referenceAudioPath.map { URL(fileURLWithPath: $0).standardizedFileURL }
    var chunkSamples: [[Float]] = []
    for (index, chunk) in plan.chunks.enumerated() {
        let (samples, _) = try engine.generate(
            instruction: chunk.instruction,
            referenceAudioURL: refURL,
            genSeconds: chunk.genSeconds,
            seed: options.seed,
            nfe: options.nfe,
            cfgStrength: options.cfg,
            sway: options.sway
        )
        chunkSamples.append(samples)
        if options.stream {
            fputs(
                "AuK \(engine.variant.rawValue) chunk \(index + 1)/\(plan.chunks.count): \(String(format: "%.2f", Double(samples.count) / Double(engine.sampleRate)))s\n",
                stderr
            )
        }
    }
    let samples = aukConcatenateTTSChunks(
        chunkSamples,
        sampleRate: engine.sampleRate,
        pauseSeconds: plan.pauseSeconds
    )
    try AudioUtils.writeWavFile(
        samples: samples,
        sampleRate: Double(engine.sampleRate),
        fileURL: URL(fileURLWithPath: options.outputPath)
    )
    let duration = Double(samples.count) / Double(engine.sampleRate)
    fputs(
        "\(engine.modelName) synthesized \(String(format: "%.2f", duration))s audio (\(plan.chunks.count) chunk(s)) -> \(options.outputPath)\n",
        stderr
    )
    if options.play {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/afplay")
        proc.arguments = [options.outputPath]
        try proc.run()
        proc.waitUntilExit()
    }
}

func runAuKServe(options: TTSTestOptions) async throws {
    guard let modelPath = options.modelPath else {
        throw AuKError.invalidInput("serve requires --model <auk-mlx-dir>")
    }
    let loadStart = Date()
    let thinkerURL = options.thinkerPath.map { URL(fileURLWithPath: $0).standardizedFileURL }
    let engine = try await AuKEngine.load(
        modelDirectory: URL(fileURLWithPath: modelPath).standardizedFileURL,
        thinkerDirectory: thinkerURL,
        bits: options.bits
    )
    let loadSeconds = Date().timeIntervalSince(loadStart)
    let modelName = URL(fileURLWithPath: modelPath).lastPathComponent
    let gate = InferenceGate()
    let sampling = engine.defaultSampling

    if options.transport == "http" {
        let voiceLibrary = try VoiceLibrary()
        startHTTPServer(
            config: HTTPServerConfig(host: options.host, port: options.port),
            handler: { request in
                let path = request.path.split(separator: "?").first.map(String.init) ?? request.path
                if path == "/v1/info" {
                    guard request.method == "GET" else { return jsonResponse(status: 405, ["error": "method not allowed"]) }
                    var info: [String: Any] = [
                        "status": "ready",
                        "service": "yuwp-tts",
                        "model": modelName,
                        "backend": engine.backend,
                        "variant": engine.variant.rawValue,
                        "sample_rate": engine.sampleRate,
                        "load_seconds": loadSeconds,
                        "nfe": sampling.nfe,
                        "cfg": sampling.cfgStrength,
                        "memory": mlxMemoryInfo(),
                    ]
                    if engine.variant == .base {
                        info["sway"] = sampling.sway as Any
                    }
                    return jsonResponse(status: 200, info)
                }
                if path == "/v1/audio/voices" {
                    return compatibleVoicesResponse(request: request, library: voiceLibrary, backend: .auk)
                }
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
                case .success(.pcm):
                    return aukPCMSpeechResponse(
                        engine: engine,
                        request: speechRequest,
                        options: options,
                        library: voiceLibrary,
                        gate: gate
                    )
                case .success(let resolved):
                    output = resolved
                }
                switch aukPlanResult(from: speechRequest, options: options) {
                case .rejected(let rejection):
                    return jsonResponse(status: 400, rejection.jsonObject)
                case .plan:
                    break
                }
                if output == .ndjson {
                    return streamingResponse(status: 200, contentType: "application/x-ndjson; charset=utf-8") { writer in
                        let semaphore = DispatchSemaphore(value: 0)
                        Task {
                            await writeAuKSpeechStream(
                                engine: engine,
                                request: speechRequest,
                                options: options,
                                gate: gate,
                                writer: writer
                            )
                            semaphore.signal()
                        }
                        semaphore.wait()
                    }
                }
                let semaphore = DispatchSemaphore(value: 0)
                final class Box: @unchecked Sendable { var response: HTTPResponse? }
                let box = Box()
                Task {
                    box.response = await aukSpeechResponse(
                        engine: engine,
                        request: speechRequest,
                        options: options,
                        gate: gate
                    )
                    semaphore.signal()
                }
                semaphore.wait()
                return box.response ?? jsonResponse(status: 500, ["error": "speech synthesis failed"])
            }
        )
    }

    emitJSON([
        "event": "ready",
        "sampleRate": engine.sampleRate,
        "loadSeconds": loadSeconds,
        "backend": engine.backend,
        "variant": engine.variant.rawValue,
        "nfe": sampling.nfe,
        "cfg": sampling.cfgStrength,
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
        switch aukPlanResult(from: request, options: options) {
        case .rejected(let rejection):
            emitJSON([
                "event": "error",
                "id": requestID,
                "error": rejection.message,
                "code": rejection.code,
                "options": rejection.options,
            ])
            continue
        case .plan(let plan):
            let refPath = request.refAudio ?? options.referenceAudioPath
            await gate.enter()
            do {
                var chunkSamples: [[Float]] = []
                var chunkCount = 0
                let synthStart = Date()
                var firstAudio: TimeInterval?
                for chunk in plan.chunks {
                    let (samples, sampleRate) = try engine.generate(
                        instruction: chunk.instruction,
                        referenceAudioURL: refPath.map { URL(fileURLWithPath: $0) },
                        genSeconds: chunk.genSeconds,
                        seed: options.seed,
                        nfe: request.nfe ?? options.nfe,
                        cfgStrength: request.cfgStrength ?? request.cfg ?? options.cfg,
                        sway: request.sway ?? options.sway
                    )
                    if firstAudio == nil {
                        firstAudio = Date().timeIntervalSince(synthStart)
                    }
                    chunkCount += 1
                    chunkSamples.append(samples)
                    if request.emitChunks == true {
                        emitJSON([
                            "event": "chunk",
                            "id": requestID,
                            "chunk": chunkCount,
                            "samples": samples.count,
                            "seconds": Double(samples.count) / Double(sampleRate),
                            "elapsedSeconds": Date().timeIntervalSince(synthStart),
                        ])
                    }
                }
                let samples = aukConcatenateTTSChunks(
                    chunkSamples,
                    sampleRate: engine.sampleRate,
                    pauseSeconds: plan.pauseSeconds
                )
                try AudioUtils.writeWavFile(
                    samples: samples,
                    sampleRate: Double(engine.sampleRate),
                    fileURL: URL(fileURLWithPath: outputPath)
                )
                await gate.leave()
                emitJSON([
                    "event": "done",
                    "id": requestID,
                    "out": outputPath,
                    "firstAudioSeconds": firstAudio ?? -1,
                    "audioDurationSeconds": Double(samples.count) / Double(engine.sampleRate),
                    "wallSeconds": Date().timeIntervalSince(synthStart),
                    "chunks": chunkCount,
                ])
            } catch {
                await gate.leave()
                emitJSON(["event": "error", "id": requestID, "error": error.localizedDescription])
            }
        }
    }
}

private func aukPlan(from options: TTSTestOptions) throws -> AuKSpeechPlan {
    switch aukPlanResult(from: options) {
    case .plan(let plan):
        return plan
    case .rejected(let rejection):
        throw AuKError.invalidInput(rejection.message)
    }
}

private func aukPlanResult(from options: TTSTestOptions) -> AuKSpeechPlanResult {
    AuKSpeechPlanner.plan(
        AuKSpeechPlanRequest(
            task: options.task,
            input: options.textSet || options.instruction == nil ? options.text : nil,
            instruction: options.instruction,
            hasSourceAudio: options.referenceAudioPath != nil,
            autoChunk: options.autoChunk,
            interChunkPauseSeconds: options.chunkPauseMs.map { $0 / 1000 },
            genSeconds: options.genSeconds
        )
    )
}

private func aukPlanResult(from request: OpenAISpeechRequest, options: TTSTestOptions) -> AuKSpeechPlanResult {
    AuKSpeechPlanner.plan(
        AuKSpeechPlanRequest(
            task: request.task,
            mode: request.mode,
            input: request.input,
            instruction: request.instruction,
            instructions: request.instructions,
            hasSourceAudio: (request.refAudio ?? options.referenceAudioPath) != nil,
            autoChunk: request.autoChunk,
            chunkTargetCharacters: request.chunkTargetCharacters,
            chunkHardCharacterLimit: request.chunkHardCharacterLimit,
            interChunkPauseSeconds: request.resolvedPauseSeconds ?? options.chunkPauseMs.map { $0 / 1000 },
            genSeconds: request.genSeconds ?? options.genSeconds
        )
    )
}

private func aukPlanResult(from request: TTSServeRequest, options: TTSTestOptions) -> AuKSpeechPlanResult {
    AuKSpeechPlanner.plan(
        AuKSpeechPlanRequest(
            task: request.task ?? options.task,
            mode: request.mode,
            input: request.text,
            instruction: request.instruction,
            hasSourceAudio: (request.refAudio ?? options.referenceAudioPath) != nil,
            autoChunk: request.autoChunk ?? options.autoChunk,
            chunkTargetCharacters: request.chunkTargetCharacters,
            chunkHardCharacterLimit: request.chunkHardCharacterLimit,
            interChunkPauseSeconds: request.interChunkPauseSeconds
                ?? request.chunkPauseMs.map { $0 / 1000 }
                ?? options.chunkPauseMs.map { $0 / 1000 },
            genSeconds: request.genSeconds ?? options.genSeconds
        )
    )
}

private func aukHTTPError(_ error: Error) -> HTTPResponse {
    let status: Int
    if let aukError = error as? AuKError {
        switch aukError {
        case .invalidInput:
            status = 400
        default:
            status = 500
        }
    } else {
        status = 500
    }
    return jsonResponse(status: status, ["error": error.localizedDescription])
}

private func aukSpeechResponse(
    engine: AuKEngine,
    request: OpenAISpeechRequest,
    options: TTSTestOptions,
    gate: InferenceGate
) async -> HTTPResponse {
    let plan: AuKSpeechPlan
    switch aukPlanResult(from: request, options: options) {
    case .rejected(let rejection):
        return jsonResponse(status: 400, rejection.jsonObject)
    case .plan(let prepared):
        plan = prepared
    }
    let refPath = request.refAudio ?? options.referenceAudioPath
    await gate.enter()
    do {
        var chunkSamples: [[Float]] = []
        for chunk in plan.chunks {
            let (samples, _) = try engine.generate(
                instruction: chunk.instruction,
                referenceAudioURL: refPath.map { URL(fileURLWithPath: $0) },
                genSeconds: chunk.genSeconds,
                seed: nil,
                nfe: request.nfe ?? options.nfe,
                cfgStrength: request.resolvedCFG ?? options.cfg,
                sway: request.sway ?? options.sway
            )
            chunkSamples.append(samples)
        }
        let samples = aukConcatenateTTSChunks(
            chunkSamples,
            sampleRate: engine.sampleRate,
            pauseSeconds: plan.pauseSeconds
        )
        let outputPath = "/tmp/yuwp-tts-http-\(UUID().uuidString).wav"
        try AudioUtils.writeWavFile(
            samples: samples,
            sampleRate: Double(engine.sampleRate),
            fileURL: URL(fileURLWithPath: outputPath)
        )
        let data = try Data(contentsOf: URL(fileURLWithPath: outputPath))
        try? FileManager.default.removeItem(atPath: outputPath)
        await gate.leave()
        return binaryResponse(status: 200, body: data, contentType: "audio/wav")
    } catch {
        await gate.leave()
        return aukHTTPError(error)
    }
}

private func writeAuKSpeechStream(
    engine: AuKEngine,
    request: OpenAISpeechRequest,
    options: TTSTestOptions,
    gate: InferenceGate,
    writer: HTTPStreamWriter
) async {
    func emit(_ object: [String: Any]) {
        guard JSONSerialization.isValidJSONObject(object),
              let data = try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
        else { return }
        var payload = data
        payload.append(0x0A)
        writer.write(payload)
    }

    let plan: AuKSpeechPlan
    switch aukPlanResult(from: request, options: options) {
    case .rejected(let rejection):
        emit(rejection.jsonObject.merging(["event": "error"]) { _, new in new })
        return
    case .plan(let prepared):
        plan = prepared
    }
    let refPath = request.refAudio ?? options.referenceAudioPath
    await gate.enter()
    do {
        try AuKStreamSession.run(
            sampleRate: engine.sampleRate,
            backend: engine.backend,
            variant: engine.variant.rawValue,
            plan: plan,
            generate: { chunk in
                // The client hung up: stop before spending another chunk on it.
                if writer.isClosed { throw CancellationError() }
                let (samples, _) = try engine.generate(
                    instruction: chunk.instruction,
                    referenceAudioURL: refPath.map { URL(fileURLWithPath: $0) },
                    genSeconds: chunk.genSeconds,
                    seed: nil,
                    nfe: request.nfe ?? options.nfe,
                    cfgStrength: request.resolvedCFG ?? options.cfg,
                    sway: request.sway ?? options.sway
                )
                return samples
            },
            emit: { event in
                switch event {
                case .audio(let audio):
                    emit(aukSpeechStreamJSON(event, audioBase64: pcm16Base64(samples: audio.pcm)))
                default:
                    emit(aukSpeechStreamJSON(event))
                }
            }
        )
        await gate.leave()
    } catch {
        await gate.leave()
        emit(["event": "error", "error": error.localizedDescription])
    }
}

/// Maps the compatible wire's `voice` onto AuK. A saved voice with reference audio clones it; one
/// with only a prompt, or a `voice` that is not shaped like a saved id, becomes the style
/// instruction. The wire carries no duration but AuK renders a fixed span without reference
/// audio, so then `gen_seconds` is estimated from the text unless the client or server set one.
func aukPCMRequest(
    _ request: OpenAISpeechRequest,
    options: TTSTestOptions,
    library: VoiceLibrary
) throws -> OpenAISpeechRequest {
    var mapped = request
    if let voiceID = request.voiceId ?? request.voice.flatMap({ VoiceLibrary.isValidID($0) ? $0 : nil }) {
        guard let record = try library.get(voiceID) else {
            throw SpeechRejection(status: 400, message: "unknown voice '\(voiceID)'", param: "voice")
        }
        guard library.isUsable(record, backend: .auk) else {
            throw SpeechRejection(
                status: 400,
                message: "voice '\(voiceID)' has no reference audio or prompt AuK can speak with",
                param: "voice"
            )
        }
        if library.referenceAudioExists(for: record), let url = library.referenceAudioURL(for: record) {
            mapped.refAudio = url.path
        } else {
            mapped.instructions = combinedVoicePrompt(record.prompt, instructions: request.instructions)
        }
    } else if let voice = nonEmpty(request.voice) {
        mapped.instructions = combinedVoicePrompt(voice, instructions: request.instructions)
    }
    if let path = mapped.refAudio ?? options.referenceAudioPath, !FileManager.default.fileExists(atPath: path) {
        throw SpeechRejection(
            status: 400,
            message: "reference audio not found: \(path)",
            param: mapped.refAudio == nil ? nil : "ref_audio"
        )
    }
    if mapped.genSeconds == nil, options.genSeconds == nil, (mapped.refAudio ?? options.referenceAudioPath) == nil {
        mapped.genSeconds = estimatedSpeechSeconds(for: request.input ?? "")
    }
    return mapped
}

/// Roughly how long `text` takes to say: about 15 Latin or 4.5 CJK characters per second, plus a
/// beat at each sentence or clause break, with 10% slack.
func estimatedSpeechSeconds(for text: String) -> Double {
    var seconds = 0.0
    for scalar in text.unicodeScalars {
        switch scalar.value {
        case 0x3040 ... 0x30FF, 0x3400 ... 0x9FFF, 0xAC00 ... 0xD7AF, 0xF900 ... 0xFAFF:
            seconds += 1 / 4.5
        case 0x2E, 0x21, 0x3F, 0x3002, 0xFF01, 0xFF1F:
            seconds += 0.45
        case 0x2C, 0x3B, 0x3A, 0xFF0C, 0xFF1B, 0xFF1A, 0x3001:
            seconds += 0.25
        case 0x20:
            seconds += 1 / 15
        default:
            if !CharacterSet.whitespacesAndNewlines.contains(scalar) { seconds += 1 / 15 }
        }
    }
    return max(1.0, seconds * 1.1)
}

/// `response_format: "pcm"`: voice and plan errors are JSON before the 200; each AuK chunk then
/// streams as raw PCM16 once it is rendered.
private func aukPCMSpeechResponse(
    engine: AuKEngine,
    request: OpenAISpeechRequest,
    options: TTSTestOptions,
    library: VoiceLibrary,
    gate: InferenceGate
) -> HTTPResponse {
    if let rejection = pcmInputRejection(request) { return rejection.response }
    let mapped: OpenAISpeechRequest
    let plan: AuKSpeechPlan
    do {
        mapped = try aukPCMRequest(request, options: options, library: library)
    } catch {
        return speechRejection(for: error).response
    }
    switch aukPlanResult(from: mapped, options: options) {
    case .rejected(let rejection):
        return SpeechRejection(status: 400, message: rejection.message).response
    case .plan(let prepared):
        plan = prepared
    }
    let refURL = (mapped.refAudio ?? options.referenceAudioPath).map { URL(fileURLWithPath: $0) }
    return streamingResponse(status: 200, contentType: "audio/pcm") { writer in
        let semaphore = DispatchSemaphore(value: 0)
        Task {
            await gate.enter()
            await streamPCM(writer: writer, sourceRate: engine.sampleRate, label: "auk") { emit in
                try AuKStreamSession.run(
                    sampleRate: engine.sampleRate,
                    backend: engine.backend,
                    variant: engine.variant.rawValue,
                    plan: plan,
                    generate: { chunk in
                        // The client hung up: stop before spending another chunk on it.
                        if writer.isClosed { throw CancellationError() }
                        return try engine.generate(
                            instruction: chunk.instruction,
                            referenceAudioURL: refURL,
                            genSeconds: chunk.genSeconds,
                            seed: nil,
                            nfe: mapped.nfe ?? options.nfe,
                            cfgStrength: mapped.resolvedCFG ?? options.cfg,
                            sway: mapped.sway ?? options.sway
                        ).samples
                    },
                    emit: { event in
                        if case .audio(let audio) = event { _ = emit(audio.pcm) }
                    }
                )
            }
            await gate.leave()
            semaphore.signal()
        }
        semaphore.wait()
    }
}

/// Base64 little-endian PCM16 for the NDJSON `audio` event shared by every `serve` backend.
func pcm16Base64(samples: [Float]) -> String {
    pcm16LittleEndian(samples).base64EncodedString()
}
