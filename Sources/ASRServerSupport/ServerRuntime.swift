#if canImport(Darwin)
import Darwin
#else
import Glibc
#endif
import ASRIPC
import CohereASR
import DictationCore
import Foundation
import MLX
import NativeASR
import YuwpModelCatalog
import YuwpRealtimeSupport
import YuwpVocabulary

// MARK: - Shutdown State

final class ShutdownCoordinator: @unchecked Sendable {
    private let lock = NSLock()
    private var serverSocket: Int32 = -1
    private var shuttingDown = false
    private var parentWatchTimer: DispatchSourceTimer?
    private var signalSources: [DispatchSourceSignal] = []

    func setServerSocket(_ fd: Int32) {
        lock.lock()
        serverSocket = fd
        lock.unlock()
    }

    func isShutdownRequested() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return shuttingDown
    }

    func installSignalHandlers() {
        let signals = [SIGINT, SIGTERM]
        for signalNumber in signals {
            signal(signalNumber, SIG_IGN)
            let source = DispatchSource.makeSignalSource(
                signal: signalNumber,
                queue: DispatchQueue.global(qos: .userInitiated)
            )
            source.setEventHandler { [weak self] in
                _ = self?.requestShutdown(reason: "Received signal \(signalNumber) — shutting down")
            }
            source.resume()
            signalSources.append(source)
        }
    }

    func startParentWatch(expectedParentPID: Int32?) {
        guard let expectedParentPID else { return }
        let timer = DispatchSource.makeTimerSource(queue: DispatchQueue.global(qos: .background))
        timer.schedule(deadline: .now() + .seconds(1), repeating: .seconds(1))
        timer.setEventHandler { [weak self] in
            let currentParentPID = getppid()
            guard currentParentPID == expectedParentPID else {
                _ = self?.requestShutdown(
                    reason: "Parent process \(expectedParentPID) disappeared (current ppid: \(currentParentPID)) — shutting down"
                )
                return
            }
        }

        lock.lock()
        parentWatchTimer?.cancel()
        parentWatchTimer = timer
        lock.unlock()

        timer.resume()
    }

    @discardableResult
    func requestShutdown(reason: String? = nil) -> Bool {
        lock.lock()
        guard !shuttingDown else {
            lock.unlock()
            return false
        }
        shuttingDown = true
        let timer = parentWatchTimer
        parentWatchTimer = nil
        let fd = serverSocket
        serverSocket = -1
        lock.unlock()

        if let reason { log(reason) }
        timer?.cancel()
        if fd >= 0 {
            Darwin.shutdown(fd, SHUT_RDWR)
            close(fd)
        }
        return true
    }

    func cleanup() {
        lock.lock()
        let timer = parentWatchTimer
        parentWatchTimer = nil
        let fd = serverSocket
        serverSocket = -1
        let sources = signalSources
        signalSources = []
        lock.unlock()

        timer?.cancel()
        for source in sources {
            source.cancel()
        }
        if fd >= 0 {
            close(fd)
        }
    }
}

// MARK: - Session Manager

/// Serializes Silero model calls; each stream owns its own LSTM state.
let vadLock = NSLock()

private func analyzeSpeechActivity(_ audio: [Float], vad: SileroVAD?) -> SpeechActivityHint? {
    var state = SileroVAD.StreamState()
    return analyzeSpeechActivity(audio, vad: vad, state: &state).map(SpeechActivityHint.init)
}

private func analyzeSpeechActivity(
    _ audio: [Float],
    vad: SileroVAD?,
    state: inout SileroVAD.StreamState,
    padFinalFrame: Bool = false
) -> SileroVAD.StreamActivity? {
    guard let vad else { return nil }
    guard !audio.isEmpty else { return .empty }

    vadLock.lock()
    defer { vadLock.unlock() }
    let (activity, next) = vad.processStream(audio, state: state, padFinalFrame: padFinalFrame)
    state = next
    return activity
}

private extension SpeechActivityHint {
    init(_ activity: SileroVAD.StreamActivity) {
        self.init(hasSpeech: activity.hasSpeech, speechDurationSec: activity.speechDurationSec)
    }
}

private final class ManagedStreamingSession: @unchecked Sendable {
    let session: any LiveTranscriptionSession
    let gate = SessionOperationGate()
    var pendingAudio = StreamingAudioAccumulator()
    var preview = FirstPartialPreview()
    /// Timed committed words already sent (`words`).
    var reportedWordCount = 0
    var lastActivity: Date
    var recordingData: Data?
    var vadStream = SileroVAD.StreamState()
    /// Present only when the client asked for endpointing and live VAD is loaded.
    var endpoint: SpeechEndpointTracker?
    let recordingStartedAt: Date
    let language: String?
    let contextualStrings: [String]
    /// False for realtime items: their deltas are append-only, and a preview
    /// replaced by the canonical decode would break the prefix.
    let previewsFirstPartial: Bool
    /// The session's batch role while the stop-time pass is on.
    var batchRole: SessionBatchRole?
    /// The model the session asked for its stop pass; nil keeps the configured one.
    var stopModel: InstalledASRModel?
    /// Keeps the stop pass's Cohere engine weights GPU-resident during a take on
    /// another live model; nil when the stop pass has no separate Cohere model.
    var refreshStopResidency: (@Sendable () -> Void)?
    /// The loaded model a realtime item runs live on instead of the live role, held
    /// for the session's lifetime.
    var liveLease: ASRModelLease?
    /// Pause passes queued for the wire, whose single-slot limit is one
    /// `pause_pass` per update: `pendingPausePass` goes out on the next update, a
    /// second pass from the same feed waits in `deferredPausePass` for the update
    /// after only while its revised text is still in the session text, and any
    /// later pass in the same feed replaces or drops that waiting slot.
    var pendingPausePass: DictationRevision?
    var deferredPausePass: DictationRevision?

    init(
        session: any LiveTranscriptionSession,
        startedAt: Date,
        language: String?,
        contextualStrings: [String],
        previewsFirstPartial: Bool,
        endpoint: SpeechEndpointTracker?,
        recordsAudio: Bool
    ) {
        self.session = session
        self.endpoint = endpoint
        self.lastActivity = startedAt
        self.recordingData = recordsAudio ? Data() : nil
        self.recordingStartedAt = startedAt
        self.language = language
        self.contextualStrings = contextualStrings
        self.previewsFirstPartial = previewsFirstPartial
    }
}

/// A session's batch role. Mid-session corrections run on the live model; the
/// stop pass runs on the session's own model when it named one, else on the
/// configured batch model. Records the model whose stop pass returned. Touched
/// only under the inference lock.
final class SessionBatchRole: StopPassBatchRole, @unchecked Sendable {
    private let live: any BatchASRTranscriber
    private let configured: any BatchASRTranscriber
    private var stopPass: (any BatchASRTranscriber)?
    private var inStopPass = false
    private(set) var stopPassModel: ASRModelDescriptor?

    init(live: any BatchASRTranscriber, configured: any BatchASRTranscriber) {
        self.live = live
        self.configured = configured
    }

    var descriptor: ASRModelDescriptor { configured.descriptor }

    private var stopModel: any BatchASRTranscriber { stopPass ?? configured }

    private var current: any BatchASRTranscriber {
        inStopPass ? stopModel : live
    }

    var runsSeparateStopModel: Bool {
        inStopPass
            && InstalledASRModel.key(for: stopModel.descriptor.directory)
                != InstalledASRModel.key(for: live.descriptor.directory)
    }

    func beginStopPass(on model: (any BatchASRTranscriber)?) {
        stopPass = model
        inStopPass = true
    }

    func endStopPass() {
        stopPass = nil
        inStopPass = false
    }

    func transcribe(audio: [Float], request: BatchASRRequest) throws -> TranscriptionResult {
        let role = current
        let result = try role.transcribe(audio: audio, request: request)
        if inStopPass { stopPassModel = role.descriptor }
        return result
    }

    func timedTranscription(audio: [Float], request: BatchASRRequest, transcript: String?) throws -> TimedTranscription {
        try current.timedTranscription(audio: audio, request: request, transcript: transcript)
    }

    func warmup() throws {
        try configured.warmup()
    }
}

final class StreamingSessionManager: @unchecked Sendable {
    private let transcriber: any LiveASRModel
    private let batchTranscriber: (any BatchASRTranscriber)?
    private let batchRetranscribeEnabled: Bool
    private var sessions: [String: ManagedStreamingSession] = [:]
    private let stateLock = NSLock()
    private let inferenceLock: NSLock
    private let streamConfig: StreamConfig
    private let chunkSamples: Int
    private let bootstrapChunkSamples: Int
    private let vad: SileroVAD?
    private let batchVAD: SileroVAD?
    private let batchChunking: BatchChunkingMode
    private let sessionTimeout: TimeInterval = 300
    private let recordingConfiguration: ASRStreamRecordingConfiguration
    private var processedChunksSinceCacheTrim = 0
    private let cacheTrimChunkInterval = 8
    /// Yuwp's dictionary, merged after the caller's own hints at session create.
    let defaultHints: VocabularyHintSource?
    /// Every model this server can run, and which of them are in memory.
    let models: ASRModelPool
    /// The configured batch role, under the inference lock.
    private let configuredBatchService: LockedBatchTranscriptionService

    /// `models` defaults to a pool that keeps the live and batch roles loaded and
    /// knows no other model.
    init(
        transcriber: any LiveASRModel,
        batchTranscriber: (any BatchASRTranscriber)? = nil,
        models: ASRModelPool? = nil,
        batchRetranscribeEnabled: Bool = true,
        vad: SileroVAD? = nil,
        batchVAD: SileroVAD? = nil,
        batchChunking: BatchChunkingMode = .automatic,
        chunkSec: Double? = nil,
        recordingConfiguration: ASRStreamRecordingConfiguration? = nil,
        defaultHints: VocabularyHintSource? = nil
    ) {
        self.transcriber = transcriber
        self.defaultHints = defaultHints
        self.batchTranscriber = batchTranscriber
        self.models = models ?? ASRModelPool(keptLoaded: [transcriber] + (batchTranscriber.map { [$0] } ?? []))
        let inferenceLock = NSLock()
        self.inferenceLock = inferenceLock
        configuredBatchService = LockedBatchTranscriptionService(
            transcriber: batchTranscriber ?? transcriber, lock: inferenceLock
        )
        self.batchRetranscribeEnabled = batchRetranscribeEnabled
        self.vad = vad
        // Batch VAD is intentionally explicit. The live VAD instance is only
        // for streaming activity hints; stdio and energy-only batch paths do
        // not load or implicitly reuse it.
        self.batchVAD = batchVAD
        self.batchChunking = batchChunking
        var streamConfig = StreamConfig.forModel(
            transcriber.descriptor,
            batchRetranscribe: batchRetranscribeEnabled
        )
        if let chunkSec {
            streamConfig.chunkSec = chunkSec
        }
        self.streamConfig = streamConfig
        self.chunkSamples = Int(streamConfig.chunkSec * Double(ASRAudio.sampleRate))
        self.bootstrapChunkSamples = Int(min(streamConfig.chunkSec, 1.5) * Double(ASRAudio.sampleRate))
        self.recordingConfiguration = recordingConfiguration
            ?? .disabled(transcriptionModel: transcriber.modelDirectory.lastPathComponent)
        DispatchQueue.global().async { [weak self] in
            while true {
                Thread.sleep(forTimeInterval: 30)
                self?.cleanupExpired()
            }
        }
    }

    func create(
        language: String? = nil, contextualStrings: [String] = [], endpointingMs: Int? = nil, model: String? = nil
    ) -> SessionCreateResult {
        makeSession(
            language: language,
            contextualStrings: contextualStrings,
            systemContext: nil,
            endpointingMs: endpointingMs,
            previewsFirstPartial: true,
            model: model,
            realtimeItem: false
        )
    }

    /// Realtime item session: `systemContext` is the R2T2 system message verbatim,
    /// and no first-partial preview runs. Without one, the dictionary is the vocabulary.
    /// `liveLanguages` (non-nil) runs the item live on `model`, the languages the
    /// item may be in (`liveRefusal` approved it); nil when that model cannot serve it.
    func createRealtimeItem(
        language: String?, systemContext: String?, model: String?, liveLanguages: [String]?
    ) -> String? {
        if let liveLanguages {
            return makeCohereLiveItem(model: model, language: effectiveLanguageHint(language), languages: liveLanguages)
        }
        return makeSession(
            language: language,
            contextualStrings: systemContext == nil ? defaultHints?.phrases() ?? [] : [],
            systemContext: systemContext,
            endpointingMs: nil,
            previewsFirstPartial: false,
            model: model,
            realtimeItem: true
        ).sessionID
    }

    /// Why a realtime session cannot run its items live on `name`; nil when it can:
    /// Cohere Transcribe 2 kept in memory (the batch role or `--keep-loaded`) and
    /// loaded, so no session loads a copy and none is evicted between items.
    func liveRefusal(model name: String?) -> String? {
        guard let name, let model = models.model(named: name) else {
            return "transcription.yuwp_live needs transcription.model to name an installed model, such as cohere-transcribe-2."
        }
        guard model.descriptor.family == .cohereTranscribe2 else {
            return "\(model.id) cannot run live per session; only Cohere Transcribe 2 can."
        }
        guard models.isKeptLoaded(model), models.isLoaded(model) else {
            return "\(model.id) is not kept loaded on this server; load it as --batch-model or --keep-loaded."
        }
        return nil
    }

    /// A session live on the kept Cohere model `name`. It has no stop pass: its
    /// final text is the live text, so no full-audio decode competes for the GPU
    /// when the turn ends. Nil when `liveRefusal` refuses `name`; never loads a model.
    private func makeCohereLiveItem(model name: String?, language: String?, languages: [String]) -> String? {
        guard liveRefusal(model: name) == nil, let name, let model = models.model(named: name) else { return nil }
        let lease: ASRModelLease
        do {
            inferenceLock.lock()
            defer { inferenceLock.unlock() }
            guard let leased = try? models.lease(model) else { return nil }
            lease = leased
        }
        guard let cohere = lease.transcriber as? any CohereLiveItemModel else { return nil }
        let session = cohere.makeLiveItemSession(language: language, languages: languages)
        let sid = String(UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(12).lowercased())
        let managedSession = ManagedStreamingSession(
            session: session,
            startedAt: Date(),
            language: language,
            contextualStrings: [],
            previewsFirstPartial: false,
            endpoint: nil,
            recordsAudio: recordingConfiguration.enabled
        )
        managedSession.liveLease = lease
        stateLock.lock()
        sessions[sid] = managedSession
        stateLock.unlock()
        log("Session created: \(sid) live_model=\(model.id) languages=\(languages.joined(separator: ","))")
        return sid
    }

    /// Session `model` values already reported as ignored, at most
    /// `maxIgnoredSessionModels`; values past the cap are not logged.
    private var ignoredSessionModels = Set<String>()
    private let maxIgnoredSessionModels = 1_024

    /// The stop-pass model a session's `model` selects: an installed catalog id that
    /// can transcribe files and fits the budget. Anything else, such as the repo id
    /// Oppi sends by default, keeps the configured model and is logged once.
    private func resolveStopModel(named requested: String?) -> InstalledASRModel? {
        guard batchRetranscribeEnabled,
              let name = requested?.trimmingCharacters(in: .whitespacesAndNewlines), !name.isEmpty
        else { return nil }
        let reason: String
        if ASRModelCatalog.entry(named: name)?.id != name.lowercased() {
            reason = "not a Yuwp model id"
        } else if let model = models.model(named: name) {
            if !model.descriptor.capabilities.batch {
                reason = "it cannot transcribe files"
            } else if let refusal = models.refusal(for: model) {
                reason = refusal.localizedDescription
            } else if model.key == InstalledASRModel.key(for: batchModel.descriptor.directory) {
                return nil
            } else {
                return model
            }
        } else {
            reason = "it is not installed"
        }
        stateLock.lock()
        let first = ignoredSessionModels.count < maxIgnoredSessionModels
            && ignoredSessionModels.insert(name.lowercased()).inserted
        stateLock.unlock()
        if first {
            log("Session model '\(name)' ignored (\(reason)); the stop pass keeps the configured model")
        }
        return nil
    }

    private func makeSession(
        language: String?,
        contextualStrings: [String],
        systemContext: String?,
        endpointingMs: Int?,
        previewsFirstPartial: Bool,
        model: String?,
        realtimeItem: Bool
    ) -> SessionCreateResult {
        let sid = String(UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(12).lowercased())
        let language = effectiveLanguageHint(language)
        // The stop-time final pass runs on the batch role when that pass is on,
        // and on nothing when `--disable-batch-retranscribe` turned it off. The
        // batch role is the live model unless `--batch-model` names another, and
        // a session's own `model` replaces it for the stop pass alone. On a model
        // other than the live one, that pass runs on every take and its text wins.
        let stopModel = resolveStopModel(named: model)
        let batchRole = batchRetranscribeEnabled
            ? SessionBatchRole(live: transcriber, configured: batchModel)
            : nil
        let session: any LiveTranscriptionSession
        if realtimeItem, let cohere = transcriber as? any CohereLiveItemModel {
            session = cohere.makeRealtimeItemSession(
                language: language,
                vocabularyHints: contextualStrings,
                batchTranscriber: batchRole
            )
        } else {
            session = transcriber.makeLiveSession(
                config: streamConfig,
                language: language,
                vocabularyHints: contextualStrings,
                systemContext: systemContext,
                batchTranscriber: batchRole
            )
        }
        let startedAt = Date()
        let managedSession = ManagedStreamingSession(
            session: session,
            startedAt: startedAt,
            language: language,
            contextualStrings: contextualStrings,
            previewsFirstPartial: previewsFirstPartial,
            endpoint: vad == nil ? nil : endpointingMs.map(SpeechEndpointTracker.init),
            recordsAudio: recordingConfiguration.enabled
        )
        managedSession.batchRole = batchRole
        managedSession.stopModel = stopModel
        managedSession.refreshStopResidency = batchRetranscribeEnabled
            ? stopPassResidencyRefresh(stopModel: stopModel)
            : nil
        stateLock.lock()
        sessions[sid] = managedSession
        stateLock.unlock()
        var details = ""
        if let endpointingMs = managedSession.endpoint?.endpointingMs {
            details += " endpointing_ms=\(endpointingMs)"
        }
        if systemContext == nil, !contextualStrings.isEmpty {
            details += " hints=\(contextualStrings.count)"
        }
        if let stopModel {
            details += " stop_pass_model=\(stopModel.id)"
        }
        // Hints reach the final text through the stop pass when one runs, and
        // otherwise only through a live model that takes them as prompt context. A
        // realtime prompt reaches only models with prompt context. Name the model that
        // drops either rather than report it applied.
        let liveModel = transcriber.descriptor
        let stopPassModel = batchRole == nil ? nil : stopModel?.descriptor ?? batchModel.descriptor
        let hintsDroppedBy = stopPassModel.map { stopPassModel in
            [liveModel, stopPassModel].first { !$0.capabilities.contextHints }
        } ?? (liveModel.capabilities.promptContext ? nil : liveModel)
        let promptDroppedBy = [liveModel, stopPassModel].compactMap { $0 }
            .first { !$0.capabilities.promptContext }
        let hintsApplied = !contextualStrings.isEmpty && hintsDroppedBy == nil
        let contextDroppedBy = (contextualStrings.isEmpty ? nil : hintsDroppedBy)
            ?? (systemContext == nil ? nil : promptDroppedBy)
        if let contextDroppedBy {
            details += " context_dropped_by=\(InstalledASRModel(descriptor: contextDroppedBy).id)"
        }
        log("Session created: \(sid)\(details)")
        return SessionCreateResult(sessionID: sid, contextApplied: hintsApplied)
    }

    /// A refresher for the stop pass's Cohere engine when it is not the live model.
    /// The live Cohere session refreshes its own engine every step, so only a
    /// separate stop model needs it from the feed path.
    private func stopPassResidencyRefresh(stopModel: InstalledASRModel?) -> (@Sendable () -> Void)? {
        let target = stopModel.flatMap { models.loadedTranscriber(for: $0) } ?? (stopModel == nil ? batchModel : nil)
        guard let target,
              let cohere = target as? any CohereResidencyRefreshing,
              InstalledASRModel.key(for: target.descriptor.directory)
                  != InstalledASRModel.key(for: transcriber.descriptor.directory)
        else { return nil }
        return { [weak cohere] in cohere?.refreshResidency() }
    }

    func feed(_ sid: String, pcmData: Data) -> ASRStreamWire.Update? {
        feedDecoding(sid, pcmData: pcmData)?.response
    }

    /// Realtime items: `decodedChunks == 0` means the audio is still short of a
    /// chunk and `text` repeats the previous decode, so it is no new evidence.
    func feedRealtimeItem(_ sid: String, pcmData: Data) -> RealtimeFeedResult? {
        feedDecoding(sid, pcmData: pcmData).map {
            RealtimeFeedResult(text: $0.response.text, decodedChunks: $0.decodedChunks)
        }
    }

    private func feedDecoding(_ sid: String, pcmData: Data) -> (response: ASRStreamWire.Update, decodedChunks: Int)? {
        guard let managedSession = sessionState(for: sid) else { return nil }

        return managedSession.gate.withActiveOperation {
            managedSession.lastActivity = Date()
            managedSession.recordingData?.append(pcmData)
            managedSession.refreshStopResidency?()

            let samples = pcmData.withUnsafeBytes { buffer -> [Float] in
                let int16s = buffer.bindMemory(to: Int16.self)
                return int16s.map { Float($0) / 32768.0 }
            }
            managedSession.pendingAudio.append(contentsOf: samples)

            let session = managedSession.session
            var batchCorrected = false
            var speechFinal = false
            var decodedChunks = 0
            inferenceLock.lock()
            defer { inferenceLock.unlock() }

            while true {
                let currentChunkSamples = session.activeSegmentText().isEmpty
                    ? bootstrapChunkSamples
                    : chunkSamples
                guard let chunk = managedSession.pendingAudio.takePrefix(currentChunkSamples) else { break }

                let activity = analyzeSpeechActivity(
                    chunk, vad: vad, state: &managedSession.vadStream
                )
                if let activity, managedSession.endpoint?.ingest(activity.frameProbabilities) == true {
                    speechFinal = true
                }
                let speechHint = activity.map(SpeechActivityHint.init)
                let result = session.processChunk(chunk, speechHint: speechHint)
                decodedChunks += 1
                managedSession.preview.canonicalChunkProcessed(text: result.text)
                if result.batchCorrected { batchCorrected = true }
                if let pausePass = result.pausePass {
                    recordPausePass(managedSession, pausePass, text: session.finalText())
                }
                processedChunksSinceCacheTrim += 1
                if processedChunksSinceCacheTrim >= cacheTrimChunkInterval {
                    Self.trimMLXCache()
                    processedChunksSinceCacheTrim = 0
                }
#if YUWP_INTERNAL_DIAGNOSTICS
                log(
                    "PERF sid=\(sid) chunk=\(session.processedChunkCount) "
                        + "samples=\(chunk.count) "
                        + "speech_hint=\(speechHint.map { $0.hasSpeech ? 1 : 0 } ?? -1) "
                        + "speech_sec=\(speechHint?.speechDurationSec ?? -1) "
                        + "encode_ms=\(Int(result.encodeMs.rounded())) "
                        + "prefill_ms=\(Int(result.prefillMs.rounded())) "
                        + "decode_ms=\(Int(result.decodeMs.rounded())) "
                        + "total_ms=\(Int(result.totalMs.rounded())) "
                        + "reuse_pct=\(Int(result.reusePct.rounded())) "
                        + "text_len=\(result.text.count) "
                        + "batch_corrected=\(result.batchCorrected ? 1 : 0)"
                )
#endif
            }

            attemptPreview(managedSession, sid: sid)
            // Additive: the words committed since the previous response, timed by
            // the live model's own heads (Cohere Transcribe 2 only).
            let words = session.committedWords
            var wordUpdate: [ASRStreamWire.Word]?
            if words.count > managedSession.reportedWordCount {
                wordUpdate = words[managedSession.reportedWordCount...].map {
                    ASRStreamWire.Word(word: $0.word, start: $0.start, end: $0.end)
                }
                managedSession.reportedWordCount = words.count
            }
            var speechActive: Bool?
            var speechFinalValue: Bool?
            var trailingSilenceMs: Int?
            if let endpoint = managedSession.endpoint {
                speechActive = endpoint.speechActive
                speechFinalValue = speechFinal
                trailingSilenceMs = endpoint.trailingSilenceMs
            }
            let pausePass = takePendingPausePass(managedSession, text: session.finalText())
            let response = transcriptPayload(
                session: session,
                kind: batchCorrected ? .segmentCommit : .partial,
                isFinal: false,
                batchCorrected: batchCorrected,
                preview: managedSession.preview,
                words: wordUpdate,
                speechActive: speechActive,
                speechFinal: speechFinalValue,
                trailingSilenceMs: trailingSilenceMs,
                pausePass: pausePass
            )
            return (response, decodedChunks)
        }
    }

    /// Called only while the session gate and inferenceLock are held. The
    /// temporary decoder shares weights, never audio position or canonical KV.
    var chunkSec: Double { streamConfig.chunkSec }
    var decodeMode: StreamDecodeMode { streamConfig.decodeMode }

    private func attemptPreview(_ managedSession: ManagedStreamingSession, sid: String) {
        guard !streamConfig.isStablePrefix,
              let qwen = transcriber as? Qwen3ASRTranscriber,
              managedSession.previewsFirstPartial,
              let vad,
              managedSession.preview.reserveInspection(
                  pendingSamples: managedSession.pendingAudio.count,
                  canonicalChunkSamples: bootstrapChunkSamples
              ),
              let audio = managedSession.pendingAudio.peekPrefix(FirstPartialPreview.sampleCount),
              let speechHint = analyzeSpeechActivity(audio, vad: vad),
              managedSession.preview.reserveDecode(speechHint: speechHint)
        else { return }

        let previewSession = StreamingSession(
            transcriber: qwen,
            batchTranscriber: batchTranscriber,
            config: StreamConfig(
                maxNewTokens: FirstPartialPreview.maxNewTokens,
                batchRetranscribe: batchRetranscribeEnabled
            ),
            language: managedSession.language,
            vocabularyHints: managedSession.contextualStrings
        )
        let result = previewSession.processChunk(audio, speechHint: speechHint)
        managedSession.preview.accept(text: result.text)
#if YUWP_INTERNAL_DIAGNOSTICS
        log(
            "PERF sid=\(sid) preview=1 samples=\(audio.count) "
                + "speech_hint=1 speech_sec=\(speechHint.speechDurationSec) "
                + "encode_ms=\(Int(result.encodeMs.rounded())) "
                + "prefill_ms=\(Int(result.prefillMs.rounded())) "
                + "decode_ms=\(Int(result.decodeMs.rounded())) "
                + "total_ms=\(Int(result.totalMs.rounded())) "
                + "text_len=\(result.text.count)"
        )
#endif
    }

    func stop(_ sid: String) -> ASRStreamWire.Update? {
        guard let managedSession = sessionState(for: sid) else { return nil }

        let stopped = managedSession.gate.close { () -> (response: ASRStreamWire.Update, text: String, recording: Data?) in
            removeSession(sid, matching: managedSession)
            let pending = managedSession.pendingAudio.drain()
            let session = managedSession.session

            inferenceLock.lock()
            defer { inferenceLock.unlock() }
            let speechHint = pending.isEmpty
                ? nil
                : analyzeSpeechActivity(
                    pending, vad: vad, state: &managedSession.vadStream, padFinalFrame: true
                ).map(SpeechActivityHint.init)
            let lease = stopPassLease(managedSession, sid: sid)
            managedSession.batchRole?.beginStopPass(on: lease?.transcriber)
            let finished = withExtendedLifetime(lease) {
                session.finishOnStop(pendingAudio: pending, speechHint: speechHint)
            }
            managedSession.batchRole?.endStopPass()
            let text = finished.text
            // The model whose final pass produced the text; none when the live text stood.
            var batchModel: String?
            if finished.stopPassAdopted, let ran = managedSession.batchRole?.stopPassModel {
                batchModel = InstalledASRModel(descriptor: ran).id
            }
            let pausePass = takePendingPausePass(managedSession, text: session.finalText())
            let response = transcriptPayload(
                session: session,
                kind: .final,
                isFinal: true,
                batchCorrected: false,
                batchModel: batchModel,
                pausePass: pausePass
            )
#if YUWP_INTERNAL_DIAGNOSTICS
            log(
                "PERF sid=\(sid) stop_skip_provisional=\(finished.skippedProvisionalDecode ? 1 : 0) "
                    + "stop_fallback_decode=\(finished.usedFallbackDecode ? 1 : 0) "
                    + "pending_samples=\(finished.pendingSampleCount) "
                    + "session_samples=\(finished.sessionSampleCount)"
            )
#endif
            return (response, text, managedSession.recordingData)
        }
        guard let stopped else { return nil }

        if isSessionRegistryEmpty {
            inferenceLock.lock()
            Self.trimMLXCache()
            inferenceLock.unlock()
        }

        persistRecordingIfNeeded(
            sid: sid,
            pcmData: stopped.recording,
            transcript: stopped.text,
            language: managedSession.language,
            startedAt: managedSession.recordingStartedAt
        )

        log("Session stopped (\(sid)): \(stopped.text.count) chars")
        return stopped.response
    }

    /// The session's own stop-pass model, loaded now if it is not in memory; nil
    /// keeps the configured one. Called under the inference lock.
    private func stopPassLease(_ managedSession: ManagedStreamingSession, sid: String) -> ASRModelLease? {
        guard let model = managedSession.stopModel else { return nil }
        do {
            return try models.lease(model)
        } catch {
            log("Session \(sid): \(model.id) failed to load (\(error.localizedDescription)); the stop pass keeps the configured model")
            return nil
        }
    }

    /// Drops a session without running the stop-time decode. False if it is already gone.
    @discardableResult
    func discard(_ sid: String) -> Bool {
        guard let managedSession = sessionState(for: sid) else { return false }
        let discarded: Bool? = managedSession.gate.close {
            removeSession(sid, matching: managedSession)
            managedSession.pendingAudio = StreamingAudioAccumulator()
            managedSession.recordingData = nil
            return true
        }
        guard discarded == true else { return false }
        if isSessionRegistryEmpty {
            inferenceLock.lock()
            Self.trimMLXCache()
            inferenceLock.unlock()
        }
        log("Session discarded (\(sid))")
        return true
    }

    private func sessionState(for sid: String) -> ManagedStreamingSession? {
        stateLock.lock()
        defer { stateLock.unlock() }
        return sessions[sid]
    }

    private func removeSession(_ sid: String, matching expected: ManagedStreamingSession) {
        stateLock.lock()
        if sessions[sid] === expected {
            sessions.removeValue(forKey: sid)
        }
        stateLock.unlock()
    }

    private var isSessionRegistryEmpty: Bool {
        stateLock.lock()
        defer { stateLock.unlock() }
        return sessions.isEmpty
    }

    /// Converts one engine pause pass's Character offsets to UTF-16 once, through
    /// `DictationRevision`, and queues it for the next update.
    private func recordPausePass(
        _ managedSession: ManagedStreamingSession,
        _ pausePass: LivePausePass,
        text: String
    ) {
        let revision = DictationRevision(
            liveText: pausePass.liveText,
            revisedText: pausePass.revisedText,
            characterStart: pausePass.characterStart,
            characterSettledPrefix: pausePass.characterSettledPrefix,
            in: text,
            durationMs: pausePass.durationMs
        )
        if managedSession.pendingPausePass == nil {
            managedSession.pendingPausePass = revision
        } else if text.contains(revision.revisedText) {
            managedSession.deferredPausePass = revision
        }
    }

    /// Takes the pause pass for the next update. The wire has one `pause_pass` slot:
    /// a deferred second pass moves up only while its revised text is still in `text`.
    private func takePendingPausePass(
        _ managedSession: ManagedStreamingSession,
        text: String
    ) -> DictationRevision? {
        let pass = managedSession.pendingPausePass
        managedSession.pendingPausePass = managedSession.deferredPausePass
        managedSession.deferredPausePass = nil
        if let pending = managedSession.pendingPausePass, !text.contains(pending.revisedText) {
            managedSession.pendingPausePass = nil
        }
        guard let pass, text.contains(pass.revisedText) else { return nil }
        return pass
    }

    private func transcriptPayload(
        session: any LiveTranscriptionSession,
        kind: ASRStreamWire.UpdateKind,
        isFinal: Bool,
        batchCorrected: Bool,
        preview: FirstPartialPreview? = nil,
        words: [ASRStreamWire.Word]? = nil,
        speechActive: Bool? = nil,
        speechFinal: Bool? = nil,
        trailingSilenceMs: Int? = nil,
        batchModel: String? = nil,
        pausePass: DictationRevision? = nil
    ) -> ASRStreamWire.Update {
        let canonicalText = session.finalText()
        let canonicalActiveText = isFinal ? "" : session.activeSegmentText()
        let visibleText = preview?.visibleText(canonicalText: canonicalText, isFinal: isFinal) ?? canonicalText
        let visibleActive = isFinal
            ? ""
            : (preview?.visibleText(canonicalText: canonicalActiveText, isFinal: false) ?? canonicalActiveText)
        let showsPreview = !isFinal && canonicalText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            && !visibleText.isEmpty
        var corrected: Bool?
        if showsPreview { corrected = false } else if batchCorrected { corrected = true }
        return ASRStreamWire.Update(
            text: visibleText,
            committedText: session.committedSegmentText(),
            activeText: visibleActive,
            updateKind: showsPreview ? .partial : kind,
            isFinal: isFinal,
            batchCorrected: corrected,
            words: words,
            speechActive: speechActive,
            speechFinal: speechFinal,
            trailingSilenceMs: trailingSilenceMs,
            batchModel: batchModel,
            pausePass: pausePass.map { ASRStreamWire.PausePass($0) }
        )
    }

    func transcribeAudio(
        audio: [Float],
        language: String? = nil,
        temperature: Float = 0.0
    ) throws -> TranscriptionResult {
        try BatchTranscriptionPipeline.transcribe(
            using: self,
            audio: audio,
            language: language,
            temperature: temperature,
            vad: batchVAD,
            chunking: batchChunking,
            log: log
        )
    }

    /// The batch role: the separate batch model, or the live model when none is loaded.
    var batchModel: any BatchASRTranscriber { batchTranscriber ?? transcriber }

    public var hasR2T2BatchDelimiter: Bool { configuredBatchService.hasR2T2BatchDelimiter }
    public var segmentsLongAudio: Bool { configuredBatchService.segmentsLongAudio }

    func transcribeChunk(
        audio: [Float],
        language: String?,
        temperature: Float,
        task: BatchASRTask
    ) throws -> TranscriptionResult {
        try configuredBatchService.transcribeChunk(
            audio: audio, language: language, temperature: temperature, task: task
        )
    }

    func subtitleItems(
        audio: [Float],
        transcript: String?,
        language: String?,
        temperature: Float = 0.0,
        aligner: ForcedAligner
    ) throws -> (transcript: String, language: String, items: [ForcedAlignItem]) {
        try configuredBatchService.subtitleItems(
            audio: audio, transcript: transcript, language: language, temperature: temperature, aligner: aligner
        )
    }

    func nativeTimedItems(
        audio: [Float],
        transcript: String?,
        language: String?,
        temperature: Float
    ) throws -> TimedTranscription {
        try configuredBatchService.nativeTimedItems(
            audio: audio, transcript: transcript, language: language, temperature: temperature
        )
    }

    /// A batch service bound to `model`, loaded (and the pool trimmed to its
    /// budget) under the inference lock before the request's first chunk. The
    /// model stays in memory until the request releases the service.
    func batchService(for model: InstalledASRModel) throws -> any BatchTranscriptionServing {
        inferenceLock.lock()
        defer { inferenceLock.unlock() }
        return LockedBatchTranscriptionService(lease: try models.lease(model), lock: inferenceLock)
    }

    /// Loads the `--keep-loaded` models, one at a time under the inference lock.
    /// The server runs this after it is up, so dictation never waits on them.
    func loadKeptModels() {
        models.loadKeptModels { load in
            inferenceLock.lock()
            defer { inferenceLock.unlock() }
            load()
        }
    }

    private func persistRecordingIfNeeded(
        sid: String,
        pcmData: Data?,
        transcript: String,
        language: String?,
        startedAt: Date?
    ) {
        guard recordingConfiguration.enabled,
              let pcmData,
              !pcmData.isEmpty
        else { return }

        let config = recordingConfiguration
        let date = startedAt ?? Date()
        DispatchQueue.global(qos: .utility).async {
            let context = ASRStreamRecordingContext(
                sessionID: sid,
                transcriptionModel: config.transcriptionModel,
                languageHint: language
            )
            do {
                let artifact = try ASRStreamRecordingArtifactWriter.writeRecording(
                    pcmData: pcmData,
                    directory: config.directory,
                    context: context,
                    date: date
                )
                try ASRStreamRecordingArtifactWriter.writeTranscript(
                    transcript,
                    for: artifact,
                    context: context
                )
                log(
                    "ASR recording saved: sid=\(sid) path=\(artifact.audioURL.path) "
                        + "(\(String(format: "%.1f", artifact.durationSeconds))s)"
                )
            } catch {
                log("ASR recording save failed: sid=\(sid) error=\(error.localizedDescription)")
            }
        }
    }

    private func cleanupExpired() {
        let now = Date()
        stateLock.lock()
        let snapshot = Array(sessions)
        stateLock.unlock()

        var expiredCount = 0
        for (sid, managedSession) in snapshot {
            let expired = managedSession.gate.closeIf(
                { now.timeIntervalSince(managedSession.lastActivity) > sessionTimeout },
                {
                    removeSession(sid, matching: managedSession)
                    managedSession.pendingAudio = StreamingAudioAccumulator()
                    managedSession.recordingData = nil
                    return true
                }
            ) ?? false
            if expired { expiredCount += 1 }
        }

        if expiredCount > 0 {
            log("Expired \(expiredCount) session(s)")
        }
        if expiredCount > 0, isSessionRegistryEmpty {
            inferenceLock.lock()
            Self.trimMLXCache()
            inferenceLock.unlock()
        }
    }

    private static func trimMLXCache() {
        MLX.Memory.clearCache()
    }
}

extension StreamingSessionManager: ASRServing {}
extension StreamingSessionManager: RealtimeASRServing {}

// MARK: - HTTP Parsing / Response IO

func readRequest(fd: Int32) -> HTTPRequest? {
    var timeout = timeval(tv_sec: 30, tv_usec: 0)
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, socklen_t(MemoryLayout<timeval>.size))

    var headerBuf = Data()
    var readBuf = [UInt8](repeating: 0, count: 8192)
    var headerEnd = -1

    while headerEnd < 0 {
        let count = recv(fd, &readBuf, readBuf.count, 0)
        if count == 0 { return nil }
        if count < 0 {
            if errno == EINTR { continue }
            return nil
        }
        headerBuf.append(contentsOf: readBuf[..<count])
        if let range = headerBuf.range(of: Data([0x0D, 0x0A, 0x0D, 0x0A])) {
            headerEnd = range.upperBound
        }
        if headerBuf.count > 65536 { return nil }
    }

    guard let headerString = String(data: headerBuf[..<headerEnd], encoding: .utf8) else { return nil }
    let lines = headerString.split(separator: "\r\n", omittingEmptySubsequences: false)
    guard let requestLine = lines.first else { return nil }
    let parts = requestLine.split(separator: " ", maxSplits: 2)
    guard parts.count >= 2 else { return nil }

    var headers: [String: String] = [:]
    for line in lines.dropFirst() {
        guard let colon = line.firstIndex(of: ":") else { continue }
        let key = line[..<colon].trimmingCharacters(in: .whitespaces).lowercased()
        let value = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
        headers[key] = value
    }

    let contentLength = Int(headers["content-length"] ?? "0") ?? 0
    guard contentLength >= 0 else { return nil }
    if contentLength > ASRServerLimits.maxBodySize {
        log("Rejected: body too large (\(contentLength) bytes)")
        writeResponse(
            fd: fd,
            response: jsonResponse(
                status: 413,
                ["error": "request body too large: \(contentLength) bytes (max \(ASRServerLimits.maxBodySize))"]
            )
        )
        return nil
    }

    var body = Data(headerBuf[headerEnd...])
    while body.count < contentLength {
        let remaining = contentLength - body.count
        let count = recv(fd, &readBuf, min(readBuf.count, remaining), 0)
        if count == 0 { break }
        if count < 0 {
            if errno == EINTR { continue }
            break
        }
        body.append(contentsOf: readBuf[..<count])
    }

    return HTTPRequest(
        method: String(parts[0]),
        path: String(parts[1]),
        headers: headers,
        body: body
    )
}

func sendAllBytes(fd: Int32, _ data: Data) {
    data.withUnsafeBytes { buffer in
        guard let base = buffer.baseAddress else { return }
        var offset = 0
        while offset < buffer.count {
            let count = Darwin.send(fd, base + offset, buffer.count - offset, 0)
            if count <= 0 { return }
            offset += count
        }
    }
}

func writeResponse(fd: Int32, response: HTTPResponse) {
    let statusText: String = switch response.status {
    case 200: "OK"
    case 400: "Bad Request"
    case 404: "Not Found"
    case 405: "Method Not Allowed"
    case 413: "Payload Too Large"
    case 415: "Unsupported Media Type"
    case 422: "Unprocessable Content"
    case 426: "Upgrade Required"
    case 500: "Internal Server Error"
    case 501: "Not Implemented"
    case 503: "Service Unavailable"
    default: "Error"
    }
    var header = "HTTP/1.1 \(response.status) \(statusText)\r\nContent-Type: \(response.contentType)\r\nContent-Length: \(response.body.count)\r\nConnection: close\r\n"
    for (name, value) in response.headers { header += "\(name): \(value)\r\n" }
    header += "\r\n"
    var responseData = Data(header.utf8)
    responseData.append(response.body)
    sendAllBytes(fd: fd, responseData)
}

// MARK: - Server

private enum StdioFrameReadResult {
    case frame(ASRIPCFrame)
    case eof
    case invalidHeader
    case truncated
}

private func readExactBytes(fd: Int32, count: Int) -> Data? {
    guard count >= 0 else { return nil }
    if count == 0 { return Data() }

    var buffer = [UInt8](repeating: 0, count: count)
    var offset = 0

    while offset < count {
        let readCount = buffer.withUnsafeMutableBytes { rawBuffer -> Int in
            guard let base = rawBuffer.baseAddress else { return -1 }
            return Darwin.read(fd, base.advanced(by: offset), count - offset)
        }

        if readCount == 0 { return nil }
        if readCount < 0 {
            if errno == EINTR { continue }
            return nil
        }

        offset += readCount
    }

    return Data(buffer)
}

private func writeAllBytes(fd: Int32, data: Data) -> Bool {
    var offset = 0
    return data.withUnsafeBytes { rawBuffer in
        guard let base = rawBuffer.baseAddress else { return true }

        while offset < data.count {
            let written = Darwin.write(fd, base.advanced(by: offset), data.count - offset)
            if written < 0 {
                if errno == EINTR { continue }
                return false
            }
            if written == 0 { return false }
            offset += written
        }
        return true
    }
}

private func readStdioFrame() -> StdioFrameReadResult {
    guard let header = readExactBytes(fd: STDIN_FILENO, count: ASRIPCFrameCodec.headerSize) else {
        return .eof
    }
    guard let lengths = ASRIPCFrameCodec.decodeHeader(header) else {
        return .invalidHeader
    }

    guard let metadata = readExactBytes(fd: STDIN_FILENO, count: lengths.metadataLength),
          let binary = readExactBytes(fd: STDIN_FILENO, count: lengths.binaryLength)
    else {
        return .truncated
    }

    return .frame(ASRIPCFrame(metadata: metadata, binary: binary))
}

func makeIPCResponse(id: UInt64, update: ASRStreamWire.Update) -> ASRIPCResponse {
    ASRIPCResponse(
        id: id,
        ok: true,
        text: update.text,
        committedText: update.committedText,
        activeText: update.activeText,
        updateKind: update.updateKind.rawValue,
        batchCorrected: update.batchCorrected,
        isFinal: update.isFinal,
        words: update.words?.map {
            ASRIPCWord(word: $0.word, start: $0.start, end: $0.end)
        },
        batchModel: update.batchModel
    )
}

private func writeIPCResponse(_ response: ASRIPCResponse) -> Bool {
    guard let frame = try? ASRIPCCodec.encode(response) else { return false }
    return writeAllBytes(fd: STDOUT_FILENO, data: frame)
}

func startStdioServer(
    mgr: StreamingSessionManager,
    streamingModelName: String,
    activeModelID: String?,
    batchRetranscribeEnabled: Bool
) {
    log("Listening on stdio")

    while true {
        let request: ASRIPCRequest
        switch readStdioFrame() {
        case .eof:
            log("Stdio input closed")
            return
        case .invalidHeader:
            let response = ASRIPCResponse(id: 0, ok: false, error: "invalid frame header")
            if !writeIPCResponse(response) { return }
            continue
        case .truncated:
            let response = ASRIPCResponse(id: 0, ok: false, error: "truncated stdio frame")
            _ = writeIPCResponse(response)
            return
        case .frame(let frame):
            do {
                request = try ASRIPCCodec.decodeRequest(metadata: frame.metadata)
            } catch {
                let response = ASRIPCResponse(id: 0, ok: false, error: "invalid request: \(error.localizedDescription)")
                if !writeIPCResponse(response) { return }
                continue
            }

            let response = handleIPCRequest(
                request,
                binary: frame.binary,
                mgr: mgr,
                streamingModelName: streamingModelName,
                activeModelID: activeModelID,
                batchRetranscribeEnabled: batchRetranscribeEnabled
            )
            if !writeIPCResponse(response) {
                log("Failed to write stdio response")
                return
            }
        }
    }
}

/// One stdio request's response; `binary` is the frame's PCM payload (`feed`).
func handleIPCRequest(
    _ request: ASRIPCRequest,
    binary: Data,
    mgr: StreamingSessionManager,
    streamingModelName: String,
    activeModelID: String?,
    batchRetranscribeEnabled: Bool
) -> ASRIPCResponse {
    switch request.command {
    case .info:
        return ASRIPCResponse(
            id: request.id,
            ok: true,
            status: "ready",
            model: activeModelID ?? streamingModelName,
            sampleRate: ASRAudio.sampleRate,
            chunkSec: mgr.chunkSec,
            finalAccuracyPassEnabled: batchRetranscribeEnabled
        )
    case .create:
        return ASRIPCResponse(
            id: request.id,
            ok: true,
            sessionID: mgr.create(
                language: request.language,
                contextualStrings: mgr.defaultHints?.merged(with: request.contextualStrings)
                    ?? request.contextualStrings,
                model: request.model
            ).sessionID
        )
    case .feed:
        guard let sid = request.sessionID else {
            return ASRIPCResponse(id: request.id, ok: false, error: "missing session_id")
        }
        guard let update = mgr.feed(sid, pcmData: binary) else {
            return ASRIPCResponse(id: request.id, ok: false, error: "session not found")
        }
        return makeIPCResponse(id: request.id, update: update)
    case .stop:
        guard let sid = request.sessionID else {
            return ASRIPCResponse(id: request.id, ok: false, error: "missing session_id")
        }
        guard let update = mgr.stop(sid) else {
            return ASRIPCResponse(id: request.id, ok: false, error: "session not found")
        }
        return makeIPCResponse(id: request.id, update: update)
    case .discard:
        guard let sid = request.sessionID else {
            return ASRIPCResponse(id: request.id, ok: false, error: "missing session_id")
        }
        return mgr.discard(sid)
            ? ASRIPCResponse(id: request.id, ok: true, sessionID: sid)
            : ASRIPCResponse(id: request.id, ok: false, error: "session not found")
    }
}

func startServer(
    host: String,
    port: UInt16,
    mgr: StreamingSessionManager,
    aligner: ForcedAligner?,
    vad: SileroVAD?,
    smartTurn: SmartTurn?,
    batchVAD: SileroVAD?,
    batchChunking: BatchChunkingMode,
    roles: ASRModelRoles,
    activeModelID: String?,
    batchRetranscribeEnabled: Bool,
    parentPID: Int32?
) {
    let shutdown = ShutdownCoordinator()
    let serverFd = socket(AF_INET, SOCK_STREAM, 0)
    guard serverFd >= 0 else { fputs("socket() failed\n", stderr); exit(1) }

    var opt: Int32 = 1
    setsockopt(serverFd, SOL_SOCKET, SO_REUSEADDR, &opt, socklen_t(MemoryLayout<Int32>.size))
    signal(SIGPIPE, SIG_IGN)

    var addr = sockaddr_in()
    addr.sin_family = sa_family_t(AF_INET)
    addr.sin_port = port.bigEndian
    addr.sin_addr.s_addr = inet_addr(host)

    let bindResult = withUnsafePointer(to: &addr) { pointer in
        pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) {
            bind(serverFd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
        }
    }
    guard bindResult == 0 else { fputs("bind() failed on \(host):\(port) — errno \(errno)\n", stderr); exit(1) }
    guard listen(serverFd, 32) == 0 else { fputs("listen() failed\n", stderr); exit(1) }

    shutdown.setServerSocket(serverFd)
    shutdown.installSignalHandlers()
    shutdown.startParentWatch(expectedParentPID: parentPID)

    let routeContext = ASRRouteContext(
        manager: mgr,
        aligner: aligner,
        vad: vad,
        batchVAD: batchVAD,
        batchChunking: batchChunking,
        roles: roles,
        activeModelID: activeModelID,
        batchRetranscribeEnabled: batchRetranscribeEnabled,
        chunkSec: mgr.chunkSec,
        decodeMode: mgr.decodeMode.rawValue,
        loadAudio: loadAudioFile,
        log: log,
        defaultHints: mgr.defaultHints
    )

    log("Listening on http://\(host):\(port)")

    let realtime = RealtimeEndpoint.transcriptionServer(backend: mgr, vad: vad, smartTurn: smartTurn)
    let inFlight = DispatchGroup()
    while !shutdown.isShutdownRequested() {
        var clientAddr = sockaddr_in()
        var addrLen = socklen_t(MemoryLayout<sockaddr_in>.size)
        let clientFd = withUnsafeMutablePointer(to: &clientAddr) { pointer in
            pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) { accept(serverFd, $0, &addrLen) }
        }
        if clientFd < 0 {
            if errno == EINTR { continue }
            break
        }

        inFlight.enter()
        DispatchQueue.global(qos: .userInitiated).async {
            guard let request = readRequest(fd: clientFd) else {
                close(clientFd)
                inFlight.leave()
                return
            }
            let response: HTTPResponse
            switch RealtimeEndpoint.classifyTranscription(request) {
            case .notRealtime:
                response = routeRequest(request, context: routeContext)
            case .reject(let rejection):
                response = rejection.response
            case .upgrade(let accept, let subprotocol):
                guard realtime.reserveConnection() else {
                    response = realtime.capacityRejection.response
                    break
                }
                // A realtime socket lives for minutes; give it its own thread
                // rather than parking a GCD worker. `serve` closes the fd.
                let initialBytes = request.body
                let thread = Thread {
                    realtime.serve(
                        fd: clientFd, accept: accept, subprotocol: subprotocol, initialBytes: initialBytes
                    )
                    inFlight.leave()
                }
                thread.stackSize = 1 << 20
                thread.start()
                return
            }
            writeResponse(fd: clientFd, response: response)
            close(clientFd)
            inFlight.leave()
        }
    }

    log("Shutting down...")
    realtime.closeAll()
    if inFlight.wait(timeout: .now() + 5) == .timedOut {
        log("Timed out waiting for in-flight requests")
    }

    shutdown.cleanup()
    log("Server stopped")
}

// MARK: - Logging

let diagnosticLoggingEnabled: Bool = {
    let raw = ProcessInfo.processInfo.environment["YUWP_DIAGNOSTIC_LOGGING"]?
        .trimmingCharacters(in: .whitespacesAndNewlines)
        .lowercased()
    return raw == "1" || raw == "true" || raw == "yes" || raw == "on"
}()

func log(_ message: String) {
    guard diagnosticLoggingEnabled else { return }
    fputs("[yuwp-asr] \(message)\n", stderr)
}

/// MLX allocator counters for `/v1/info`, read without the inference lock as
/// yuwp-tts does. `active_bytes` is live arrays (mostly weights); `cache_bytes`
/// is freed buffers kept for reuse.
func mlxMemoryInfo() -> [String: Any] {
    [
        "active_bytes": MLX.Memory.activeMemory,
        "cache_bytes": MLX.Memory.cacheMemory,
        "peak_bytes": MLX.Memory.peakMemory,
        "cache_limit_bytes": MLX.Memory.cacheLimit,
    ]
}
