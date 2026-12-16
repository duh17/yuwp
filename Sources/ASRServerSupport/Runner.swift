import ASRIPC
import Foundation
import NativeASR
import YuwpModelCatalog
import YuwpVocabulary

/// The `--keep-loaded` models (a path, a catalog id or a repo id) beyond the
/// roles, resolved but not loaded: the server loads them once it is up. One that
/// cannot be found or read is logged and skipped, so dictation never waits on it.
func resolveKeptModels(
    _ specs: [String],
    roles: [ASRModelDescriptor],
    resolve: (String) -> URL? = { spec in
        YuwpModelSupport.resolveModelSpec(ASRModelCatalog.entry(named: spec)?.repoId ?? spec)
    },
    describe: (URL) throws -> ASRModelDescriptor = { try ASRModelDescriptor.resolve(at: $0) },
    log: (String) -> Void
) -> [InstalledASRModel] {
    var keys = Set(roles.map { InstalledASRModel.key(for: $0.directory) })
    var kept: [InstalledASRModel] = []
    for spec in specs {
        guard let url = resolve(spec) else {
            log("Keep-loaded model not found: \(spec); skipping it")
            continue
        }
        guard keys.insert(InstalledASRModel.key(for: url)).inserted else { continue }
        do {
            kept.append(InstalledASRModel(descriptor: try describe(url)))
        } catch {
            log("Keep-loaded model \(spec) cannot be read: \(error.localizedDescription); skipping it")
        }
    }
    return kept
}

/// The batch role `--batch-model` names: the live model when it is the same
/// checkpoint, else that model loaded on its own. One that cannot be read or
/// loaded, or needs more than the model memory budget, is logged and the live
/// model takes the role, so a bad final pass model never stops dictation.
func loadBatchRole(
    path: String,
    live: any LiveASRModel,
    liveDirectory: URL,
    budgetBytes: Int64,
    describe: (URL) throws -> ASRModelDescriptor = { try ASRModelDescriptor.resolve(at: $0) },
    load: (ASRModelDescriptor) throws -> any BatchASRTranscriber = { try loadBatchTranscriber(at: $0.directory) },
    log: (String) -> Void
) -> any BatchASRTranscriber {
    let url = URL(fileURLWithPath: path).standardizedFileURL
    guard InstalledASRModel.key(for: url) != InstalledASRModel.key(for: liveDirectory) else { return live }
    do {
        let model = InstalledASRModel(descriptor: try describe(url))
        if let refusal = ASRModelPool.refusal(for: model, budgetBytes: budgetBytes) { throw refusal }
        return try load(model.descriptor)
    } catch {
        log("Batch model \(path) cannot be used: \(error.localizedDescription); the live model takes the batch role")
        return live
    }
}

public func runASRServer(arguments: [String]) -> Int32 {
    do {
        let config = try parseASRServerCLI(arguments: arguments)

        guard let modelURL = YuwpModelSupport.resolveConfiguredModelURL(explicitSpec: config.modelSpec) else {
            fputs("Error: could not resolve a model directory. Pass --model or set Yuwp's transcription model first.\n", stderr)
            return 1
        }

        let transcriber = try loadLiveTranscriber(at: modelURL)

        let budgetBytes = config.modelMemoryBudgetBytes ?? ASRModelPool.defaultBudgetBytes()
        let batchTranscriber: (any BatchASRTranscriber)?
        if config.batchRetranscribeEnabled, let batchModelPath = config.batchModelPath {
            batchTranscriber = loadBatchRole(
                path: batchModelPath, live: transcriber, liveDirectory: modelURL, budgetBytes: budgetBytes,
                log: { log($0) }
            )
        } else {
            batchTranscriber = nil
        }
        let roles = ASRModelRoles(live: transcriber.descriptor, batch: batchTranscriber?.descriptor)
        let models = ASRModelPool(
            budgetBytes: budgetBytes,
            keptLoaded: [transcriber] + (batchTranscriber.map { [$0] } ?? []),
            keepLoaded: resolveKeptModels(
                config.keepLoaded, roles: [roles.live, roles.batch], log: { log($0) }
            ),
            discover: { ASRModelPool.installedCatalogModels() },
            log: { log($0) }
        )
        log(String(format: "Model memory budget: %.1f GB", Double(models.budgetBytes) / 1e9))

        let aligner: ForcedAligner?
        if let alignerSpec = config.alignerModelPath {
            let alignerURL = URL(fileURLWithPath: alignerSpec).standardizedFileURL
            guard FileManager.default.fileExists(atPath: alignerURL.path) else {
                fputs("Aligner model not found: \(alignerSpec)\n", stderr)
                return 1
            }
            log("Loading aligner model from \(alignerURL.path)...")
            aligner = try ForcedAligner.load(from: alignerURL)
            if let aligner {
                log("Aligner loaded (classify_num=\(aligner.model.config.classifyNum))")
            }
        } else {
            aligner = nil
        }

        let vad: SileroVAD?
        if config.vadEnabled {
            do {
                vad = try SileroVAD()
                log("Silero VAD loaded")
            } catch {
                log("Silero VAD unavailable: \(error.localizedDescription)")
                vad = nil
            }
        } else {
            log("Silero VAD disabled for live streaming")
            vad = nil
        }

        // semantic_vad on /v1/realtime (HTTP only) needs live VAD too. One shared
        // instance, warmed so the one-time Neural Engine compile lands here.
        let smartTurn: SmartTurn?
        if config.transport == .http, vad != nil {
            do {
                let started = Date()
                let loaded = try SmartTurn()
                _ = try loaded.completionProbability([])
                smartTurn = loaded
                log(String(format: "Smart Turn loaded (%.0f ms)", Date().timeIntervalSince(started) * 1_000))
            } catch {
                log("Smart Turn unavailable: \(error.localizedDescription)")
                smartTurn = nil
            }
        } else {
            smartTurn = nil
        }

        let batchVAD: SileroVAD?
        if config.transport == .stdio || config.batchChunking == .energy {
            batchVAD = nil
        } else {
            do {
                batchVAD = try SileroVAD()
                log("Batch Silero VAD loaded")
            } catch {
                log("Batch Silero VAD unavailable: \(error.localizedDescription)")
                batchVAD = nil
            }
        }

        if config.warmup {
            try transcriber.warmup()
            if let batchTranscriber, batchTranscriber !== transcriber {
                try batchTranscriber.warmup()
            }
        }

        let recordingConfiguration = ASRStreamRecordingConfiguration.fromEnvironment(
            transcriptionModel: modelURL.lastPathComponent
        )
        if recordingConfiguration.enabled {
            log("ASR stream recording enabled: \(recordingConfiguration.directory.path)")
        }

        let manager = StreamingSessionManager(
            transcriber: transcriber,
            batchTranscriber: batchTranscriber,
            models: models,
            batchRetranscribeEnabled: config.batchRetranscribeEnabled,
            vad: vad,
            batchVAD: batchVAD,
            batchChunking: config.batchChunking,
            recordingConfiguration: recordingConfiguration,
            defaultHints: (roles.live.capabilities.contextHints || roles.batch.capabilities.contextHints)
                ? VocabularyHintSource(log: { log($0) })
                : nil
        )
        // Kept models load behind the server: it answers `info` (the app's ready
        // check) at once and dictates between loads.
        DispatchQueue.global(qos: .utility).async { manager.loadKeptModels() }
        switch config.transport {
        case .http:
            startServer(
                host: config.host,
                port: config.port,
                mgr: manager,
                aligner: aligner,
                vad: vad,
                smartTurn: smartTurn,
                batchVAD: batchVAD,
                batchChunking: config.batchChunking,
                roles: roles,
                activeModelID: YuwpModelSupport.publicModelID(for: config.modelSpec ?? YuwpModelSupport.defaultYuwpModelSpec() ?? modelURL.path),
                batchRetranscribeEnabled: config.batchRetranscribeEnabled,
                parentPID: config.parentPID
            )
        case .stdio:
            startStdioServer(
                mgr: manager,
                streamingModelName: modelURL.lastPathComponent,
                activeModelID: YuwpModelSupport.publicModelID(for: config.modelSpec ?? YuwpModelSupport.defaultYuwpModelSpec() ?? modelURL.path),
                batchRetranscribeEnabled: config.batchRetranscribeEnabled
            )
        }
        return 0
    } catch let error as ASRServerCLIError {
        fputs("\(error.localizedDescription)\n", stderr)
        return 1
    } catch {
        fputs("Error: \(error.localizedDescription)\n", stderr)
        return 1
    }
}
