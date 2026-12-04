import ASRIPC
import Foundation
import NativeASR
import YuwpVocabulary

public func runASRServer(arguments: [String]) -> Int32 {
    do {
        let config = try parseASRServerCLI(arguments: arguments)

        guard let modelURL = YuwpModelSupport.resolveConfiguredModelURL(explicitSpec: config.modelSpec) else {
            fputs("Error: could not resolve a model directory. Pass --model or set Yuwp's transcription model first.\n", stderr)
            return 1
        }

        let transcriber = try loadLiveTranscriber(at: modelURL)

        let batchTranscriber: (any BatchASRTranscriber)?
        if config.batchRetranscribeEnabled, let batchModelPath = config.batchModelPath {
            let batchURL = URL(fileURLWithPath: batchModelPath).standardizedFileURL
            guard FileManager.default.fileExists(atPath: batchURL.path) else {
                fputs("Batch model not found: \(batchModelPath)\n", stderr)
                return 1
            }
            batchTranscriber = batchURL == modelURL.standardizedFileURL
                ? transcriber
                : try loadBatchTranscriber(at: batchURL)
        } else {
            batchTranscriber = nil
        }
        let roles = ASRModelRoles(live: transcriber.descriptor, batch: batchTranscriber?.descriptor)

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
            batchRetranscribeEnabled: config.batchRetranscribeEnabled,
            vad: vad,
            batchVAD: batchVAD,
            batchChunking: config.batchChunking,
            recordingConfiguration: recordingConfiguration,
            defaultHints: roles.live.capabilities.contextHints ? VocabularyHintSource(log: { log($0) }) : nil
        )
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
