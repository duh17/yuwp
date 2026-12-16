import Foundation
import MLX
import NativeASR
import YuwpModelCatalog

/// A checkpoint the server can name: a catalog model on this Mac or a configured one.
public struct InstalledASRModel: Sendable, Equatable {
    /// The catalog id, else the directory name (`org--name` for a Hugging Face snapshot).
    public let id: String
    public let descriptor: ASRModelDescriptor

    public init(id: String, descriptor: ASRModelDescriptor) {
        self.id = id
        self.descriptor = descriptor
    }

    public init(descriptor: ASRModelDescriptor) {
        self.init(
            id: ASRModelCatalog.entry(forDirectoryPath: descriptor.directory.path)?.id ?? descriptor.name,
            descriptor: descriptor
        )
    }

    /// One checkpoint directory, however a path reaches it (symlinks, `..`).
    static func key(for directory: URL) -> String {
        directory.standardizedFileURL.resolvingSymlinksInPath().path
    }

    var key: String { Self.key(for: descriptor.directory) }

    /// A request names a model by its id, its repo id or its installed directory name.
    func answers(to name: String) -> Bool {
        let name = name.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let repoId = ASRModelCatalog.entry(named: id)?.repoId.lowercased()
        return [id.lowercased(), repoId, descriptor.name.lowercased(), descriptor.directory.lastPathComponent.lowercased()]
            .contains(name)
    }
}

public enum ASRModelPoolError: LocalizedError, Equatable {
    case exceedsBudget(id: String, weightBytes: Int64, budgetBytes: Int64)

    public var errorDescription: String? {
        switch self {
        case .exceedsBudget(let id, let weightBytes, let budgetBytes):
            return String(
                format: "Model '%@' needs %.1f GB of weights, more than the %.1f GB model memory budget "
                    + "(--model-memory-budget). Keep it loaded with --keep-loaded to use it anyway.",
                id, Double(weightBytes) / 1e9, Double(budgetBytes) / 1e9
            )
        }
    }
}

/// A model one request or stop pass is using. The pool neither evicts nor reloads
/// it until every lease on it is released.
final class ASRModelLease: @unchecked Sendable {
    let transcriber: any BatchASRTranscriber
    private let release: @Sendable () -> Void

    fileprivate init(transcriber: any BatchASRTranscriber, release: @escaping @Sendable () -> Void) {
        self.transcriber = transcriber
        self.release = release
    }

    deinit { release() }
}

/// The ASR models this server holds in memory. Kept models (the live and batch
/// roles and each `--keep-loaded`) are never evicted; the roles arrive loaded and
/// the others load once the server is up (`loadKeptModels`). Any other model a
/// request or session names loads on first use. Before a load, idle on-demand
/// models are evicted least recently used until the new weights fit the budget;
/// a model a lease holds is never evicted, so the budget can be exceeded only
/// while requests use different models at once. The pool's lock covers its table
/// alone: loads, evictions and `clearCache` run under the caller's inference lock.
public final class ASRModelPool: @unchecked Sendable {
    /// 60% of physical memory leaves room for the process and other apps.
    public static func defaultBudgetBytes(
        physicalMemory: UInt64 = ProcessInfo.processInfo.physicalMemory
    ) -> Int64 {
        Int64(Double(physicalMemory) * 0.6)
    }

    /// Catalog models installed on this Mac: Yuwp's managed folder, then the Hugging Face cache.
    public static func installedCatalogModels() -> [InstalledASRModel] {
        ASRModelCatalog.available.compactMap { entry in
            guard let directory = YuwpModelSupport.resolveModelSpec(entry.repoId),
                  let descriptor = try? ASRModelDescriptor.resolve(at: directory)
            else { return nil }
            return InstalledASRModel(id: entry.id, descriptor: descriptor)
        }
    }

    private struct Entry {
        let model: InstalledASRModel
        let transcriber: any BatchASRTranscriber
        var lastUse: UInt64
        var leases: Int
    }

    public let budgetBytes: Int64
    private let lock = NSLock()
    private var entries: [String: Entry] = [:]
    private var useClock: UInt64 = 0
    private let keptLoaded: [InstalledASRModel]
    private let keptKeys: Set<String>
    private let discover: @Sendable () -> [InstalledASRModel]
    private let load: @Sendable (ASRModelDescriptor) throws -> any BatchASRTranscriber
    private let log: @Sendable (String) -> Void

    /// - Parameters:
    ///   - keptLoaded: loaded transcribers that stay for the process lifetime (the roles).
    ///   - keepLoaded: models that stay once `loadKeptModels` loads them.
    ///     `/v1/info` reports both lists in this order.
    ///   - discover: installed models a request may name beyond the kept ones.
    public init(
        budgetBytes: Int64 = ASRModelPool.defaultBudgetBytes(),
        keptLoaded: [any BatchASRTranscriber] = [],
        keepLoaded: [InstalledASRModel] = [],
        discover: @escaping @Sendable () -> [InstalledASRModel] = { [] },
        load: @escaping @Sendable (ASRModelDescriptor) throws -> any BatchASRTranscriber = {
            try loadBatchTranscriber(at: $0.directory)
        },
        log: @escaping @Sendable (String) -> Void = { _ in }
    ) {
        self.budgetBytes = budgetBytes
        self.discover = discover
        self.load = load
        self.log = log
        var kept: [InstalledASRModel] = []
        var entries: [String: Entry] = [:]
        for transcriber in keptLoaded {
            let model = InstalledASRModel(descriptor: transcriber.descriptor)
            guard entries[model.key] == nil else { continue }
            entries[model.key] = Entry(model: model, transcriber: transcriber, lastUse: 0, leases: 0)
            kept.append(model)
        }
        for model in keepLoaded where !kept.contains(where: { $0.key == model.key }) {
            kept.append(model)
        }
        self.entries = entries
        self.keptLoaded = kept
        keptKeys = Set(kept.map(\.key))
        let keptBytes = kept.reduce(0) { $0 + $1.descriptor.weightBytes }
        if keptBytes > budgetBytes {
            log(String(
                format: "Models kept loaded use %.1f GB, over the %.1f GB model memory budget; keeping them anyway",
                Double(keptBytes) / 1e9, Double(budgetBytes) / 1e9
            ))
        }
    }

    /// Kept models first, then every other installed one; one entry per
    /// directory and per id.
    public func installedModels() -> [InstalledASRModel] {
        var models = keptLoaded
        var keys = Set(models.map(\.key))
        var ids = Set(models.map { $0.id.lowercased() })
        for model in discover() where keys.insert(model.key).inserted && ids.insert(model.id.lowercased()).inserted {
            models.append(model)
        }
        return models
    }

    public func model(named name: String) -> InstalledASRModel? {
        installedModels().first { $0.answers(to: name) }
    }

    /// In memory, whether idle or in use.
    public func isLoaded(_ model: InstalledASRModel) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return entries[model.key] != nil
    }

    /// The model's loaded transcriber, without leasing it or changing its use order.
    func loadedTranscriber(for model: InstalledASRModel) -> (any BatchASRTranscriber)? {
        lock.lock()
        defer { lock.unlock() }
        return entries[model.key]?.transcriber
    }

    public func isKeptLoaded(_ model: InstalledASRModel) -> Bool {
        keptKeys.contains(model.key)
    }

    public var keptLoadedIDs: [String] { keptLoaded.map(\.id) }

    /// Why a client may not select this model: weights larger than the whole budget.
    public func refusal(for model: InstalledASRModel) -> ASRModelPoolError? {
        isKeptLoaded(model) ? nil : Self.refusal(for: model, budgetBytes: budgetBytes)
    }

    /// Weights larger than the whole budget.
    static func refusal(for model: InstalledASRModel, budgetBytes: Int64) -> ASRModelPoolError? {
        guard model.descriptor.weightBytes > budgetBytes else { return nil }
        return .exceedsBudget(id: model.id, weightBytes: model.descriptor.weightBytes, budgetBytes: budgetBytes)
    }

    /// The model's transcriber, loaded first when it is not in memory, held until
    /// the lease is released. The caller must hold the server's inference lock:
    /// loads, evictions and `clearCache` are MLX work.
    func lease(_ model: InstalledASRModel) throws -> ASRModelLease {
        if let transcriber = takeLease(on: model.key) {
            return makeLease(model, transcriber)
        }
        if let refusal = refusal(for: model) { throw refusal }

        // Make room first, so the weights in memory never pass the budget while
        // the new model loads.
        lock.lock()
        var loadedBytes = entries.values.reduce(0) { $0 + $1.model.descriptor.weightBytes }
        var evicted: [InstalledASRModel] = []
        while loadedBytes + model.descriptor.weightBytes > budgetBytes,
              let victim = entries.values
                  .filter({ $0.leases == 0 && !keptKeys.contains($0.model.key) })
                  .min(by: { $0.lastUse < $1.lastUse }) {
            entries.removeValue(forKey: victim.model.key)
            loadedBytes -= victim.model.descriptor.weightBytes
            evicted.append(victim.model)
        }
        lock.unlock()

        for victim in evicted {
            log(String(
                format: "Model evicted: %@ (%.1f GB) to stay within the %.1f GB budget",
                victim.id, Double(victim.descriptor.weightBytes) / 1e9, Double(budgetBytes) / 1e9
            ))
        }
        if !evicted.isEmpty {
            MLX.Memory.clearCache()
        }
        if loadedBytes + model.descriptor.weightBytes > budgetBytes {
            log(String(
                format: "Loading %@ puts loaded weights at %.1f GB, over the %.1f GB budget: the other models are kept or in use",
                model.id, Double(loadedBytes + model.descriptor.weightBytes) / 1e9, Double(budgetBytes) / 1e9
            ))
        }

        let started = Date()
        let transcriber = try load(model.descriptor)
        log(String(
            format: "Model loaded: %@ (%.1f GB, %.0f ms)",
            model.id, Double(model.descriptor.weightBytes) / 1e9, Date().timeIntervalSince(started) * 1_000
        ))
        lock.lock()
        useClock += 1
        entries[model.key] = Entry(model: model, transcriber: transcriber, lastUse: useClock, leases: 1)
        lock.unlock()
        return makeLease(model, transcriber)
    }

    /// Loads each kept model that is not in memory yet; one that fails is logged
    /// and skipped. `loadUnderLock` runs each load under the inference lock.
    func loadKeptModels(loadUnderLock: (() -> Void) -> Void) {
        for model in keptLoaded where !isLoaded(model) {
            loadUnderLock {
                do {
                    _ = try lease(model)
                } catch {
                    log("Keep-loaded model \(model.id) failed to load: \(error.localizedDescription); skipping it")
                }
            }
        }
    }

    private func takeLease(on key: String) -> (any BatchASRTranscriber)? {
        lock.lock()
        defer { lock.unlock() }
        guard var entry = entries[key] else { return nil }
        useClock += 1
        entry.lastUse = useClock
        entry.leases += 1
        entries[key] = entry
        return entry.transcriber
    }

    private func makeLease(_ model: InstalledASRModel, _ transcriber: any BatchASRTranscriber) -> ASRModelLease {
        ASRModelLease(transcriber: transcriber) { [weak self] in
            guard let self else { return }
            lock.lock()
            entries[model.key]?.leases -= 1
            lock.unlock()
        }
    }
}

/// A batch service bound to one transcriber and serialized by `lock`: the server's
/// inference lock for a model a request names, or its own for `yuwp-asr transcribe`.
final class LockedBatchTranscriptionService: BatchTranscriptionServing, @unchecked Sendable {
    private let transcriber: any BatchASRTranscriber
    private let lock: NSLock
    /// Keeps a pool model in memory for as long as the request holds this service.
    private let lease: ASRModelLease?

    init(transcriber: any BatchASRTranscriber, lock: NSLock = NSLock()) {
        self.transcriber = transcriber
        self.lock = lock
        lease = nil
    }

    init(lease: ASRModelLease, lock: NSLock) {
        transcriber = lease.transcriber
        self.lock = lock
        self.lease = lease
    }

    var hasR2T2BatchDelimiter: Bool { transcriber.descriptor.family == .confucius4R2T2 }
    var segmentsLongAudio: Bool { transcriber.descriptor.capabilities.segmentsLongAudio }

    func transcribeChunk(audio: [Float], language: String?, temperature: Float, task: BatchASRTask) throws -> TranscriptionResult {
        lock.lock()
        defer { lock.unlock() }
        return try transcriber.transcribe(
            audio: audio,
            request: BatchASRRequest(language: language, temperature: temperature, task: task)
        )
    }

    func subtitleItems(
        audio: [Float],
        transcript: String?,
        language: String?,
        temperature: Float,
        aligner: ForcedAligner
    ) throws -> (transcript: String, language: String, items: [ForcedAlignItem]) {
        let trimmedTranscript = transcript?.trimmingCharacters(in: .whitespacesAndNewlines)

        lock.lock()
        defer { lock.unlock() }

        let resolvedTranscript: String
        let resolvedLanguage: String
        if let trimmedTranscript, !trimmedTranscript.isEmpty {
            resolvedTranscript = trimmedTranscript
            resolvedLanguage = language ?? "English"
        } else {
            let result = try transcriber.transcribe(
                audio: audio, request: BatchASRRequest(language: language, temperature: temperature)
            )
            resolvedTranscript = result.text.trimmingCharacters(in: .whitespacesAndNewlines)
            resolvedLanguage = language ?? result.language ?? "English"
        }

        guard !resolvedTranscript.isEmpty else {
            return (resolvedTranscript, resolvedLanguage, [])
        }

        let items = aligner.align(audio: audio, text: resolvedTranscript, language: resolvedLanguage)
        return (resolvedTranscript, resolvedLanguage, items)
    }

    func nativeTimedItems(
        audio: [Float], transcript: String?, language: String?, temperature: Float
    ) throws -> TimedTranscription {
        lock.lock()
        defer { lock.unlock() }
        return try transcriber.timedTranscription(
            audio: audio, request: BatchASRRequest(language: language, temperature: temperature), transcript: transcript
        )
    }
}
