import Foundation
@preconcurrency import MLX
import MLXRandom
import NativeTTS

/// One encoded 1 s conv block of user audio.
struct Realtime1EncodedBlock {
    let rows: MLXArray
    var rowCount: Int { rows.dim(0) }
}

/// A conversation with the Thinker, one backbone cache for all of it.
///
/// The cache is kept as the chat template renders the conversation, one block per message with a
/// checkpoint after each. When the rendering of earlier messages changes (a new user query drops
/// the reasoning of the turns before it; a second tool result joins the first one's user message)
/// the cache rewinds to the last block that still matches and prefills the rest. A reply's own
/// decoded tokens are never kept: the next message rewinds past them and prefills the turn as the
/// template writes it, so a reply cut short by the user stays consistent. Rewinds never go back
/// past the last user query except to the system block, so older blocks keep no checkpoint.
///
/// User speech is fed live: each completed 1 s conv block is encoded once (causal, never revised)
/// and prefilled right away, so the end of the user's speech leaves only the last partial block.
/// A spoken message joins the conversation when it ends, so a message added while it is open goes
/// before it: the cache is then rebuilt behind the open message (`rebuildStep`) while the user still
/// talks, and the reply prefills only its own prompt.
/// Not thread-safe: run every call on one thread, under the server's inference lock.
public final class Realtime1Session {
    /// The reference service's context budget; older exchanges are dropped to stay under it.
    public static let contextTokens = 16_384

    let thinker: Realtime1Thinker
    let cache: Drama3BackboneCache
    private let empty: Drama3BackboneCheckpoint
    public private(set) var system: String?
    /// The conversation without the open spoken message, which joins it when it ends.
    public private(set) var messages: [Realtime1Message] = []
    /// What the cache holds, block by block: the system block (when present) then one per message.
    private var prefilled: [PrefilledBlock] = []
    /// The cache holds tokens past the last prefilled block: an open user message or a reply.
    private var dirty = false
    private var openAudio: OpenAudio?
    /// A message went before the open spoken message: what of the cache behind it is still to
    /// prefill again. Nil when the cache is current.
    private var rebuild: Rebuild?
    /// From `checkpointUserAudio` to `restore` or `releaseCheckpoint`: the typed messages and tool
    /// results added since, which `restore` keeps, and the old messages trimmed since, which it drops.
    private var sinceCheckpoint: (added: [Realtime1Message], trimmed: Int)?
    /// Prompt token IDs in the cache, `<|audio_pad|>` at each audio row; a reply's tokens are not included.
    public private(set) var promptIDs: [Int] = []
    /// Prompt tokens run through the backbone so far, rewinds included; decoded tokens are not counted.
    public private(set) var prefilledTokens = 0
    public var trace: Realtime1Trace?

    fileprivate struct PrefilledBlock {
        /// What the block renders to; a spoken message is its audio's identity.
        let key: String
        /// Nil once the block is older than the last user query.
        var checkpoint: Drama3BackboneCheckpoint?
        /// Cache offset after the block.
        let end: Int
        let tokens: Int
    }

    fileprivate struct OpenAudio {
        var mel = Realtime1MelStream()
        let encoder: Realtime1EncoderCache
        var pendingFrames: MLXArray?
        var blocks: [Realtime1EncodedBlock] = []
    }

    private enum Rebuild {
        /// The messages and the open message's header.
        case messages
        /// The open message's encoded blocks from this index on.
        case blocks(from: Int)
    }

    init(thinker: Realtime1Thinker) {
        self.thinker = thinker
        cache = Drama3BackboneCache(config: thinker.config.backbone)
        empty = cache.checkpoint()
    }

    /// The system block from instructions and tool definitions (each tool's JSON). Takes effect at
    /// the next prefill; changing it rebuilds the whole cache.
    public func setSystem(instructions: String?, tools: [String]) throws {
        guard instructions?.contains("<|") != true, !tools.contains(where: { $0.contains("<|") }) else {
            throw Realtime1Error.invalidInput("instructions and tools must not contain <| tokens")
        }
        system = Realtime1Prompt.system(instructions: instructions, tools: tools)
    }

    /// A typed user message (a new user query). While a spoken message is open it goes before that
    /// message, and the cache needs a rebuild (`needsRebuild`).
    public func addUserText(_ text: String) throws {
        guard !text.contains("<|") else { throw Realtime1Error.invalidInput("message text must not contain <| tokens") }
        add(.user(text))
    }

    /// A function result for the last reply's tool call. While a spoken message is open it goes
    /// before that message, and the cache needs a rebuild (`needsRebuild`).
    public func addToolOutput(_ output: String) throws {
        guard !output.contains("<|") else { throw Realtime1Error.invalidInput("tool output must not contain <| tokens") }
        add(.tool(output))
    }

    private func add(_ message: Realtime1Message) {
        messages.append(message)
        sinceCheckpoint?.added.append(message)
        if openAudio != nil { rebuild = .messages }
    }

    /// The assistant turn of the last reply, as far as it got.
    public func addAssistant(_ turn: Realtime1AssistantTurn) throws {
        try requireNoOpenAudio()
        messages.append(.assistant(turn))
    }

    /// Prefills every message added since the last prefill, so later work starts from a warm cache.
    public func prefillMessages() throws {
        try requireNoOpenAudio()
        trimHistory()
        sync()
    }

    // MARK: Spoken user messages

    public var isUserAudioOpen: Bool { openAudio != nil }

    /// Seconds of user audio fed into the open spoken message.
    public var userAudioSeconds: Double {
        Double(openAudio?.mel.sampleCount ?? 0) / Double(Realtime1Config.sampleRate)
    }

    /// Opens a spoken user message: brings the cache up to date, rendered as the new query will
    /// leave it (earlier replies without their reasoning), and prefills its header.
    public func beginUserAudio() throws {
        try requireNoOpenAudio()
        sinceCheckpoint = nil
        trimHistory()
        sync(queryFollows: true)
        prefill(text: "<|im_start|>user\n")
        dirty = true
        openAudio = OpenAudio(encoder: thinker.model.audioEncoder.newCache())
    }

    /// A message went before the open spoken message and the cache behind it is not rebuilt yet.
    public var needsRebuild: Bool { rebuild != nil }

    /// One piece of the rebuild after a message went before the open spoken message: first a rewind
    /// to the last message still in the cache, those messages and the spoken message's header, then
    /// one encoded block per call. Each piece is one GPU job, so other work can run between them.
    /// `feed`, `finishUserAudio` and `checkpointUserAudio` finish whatever is left first.
    public func rebuildStep() {
        guard let step = rebuild, let audio = openAudio else {
            rebuild = nil
            return
        }
        let next: Int
        switch step {
        case .messages:
            // The open message's tokens are past the last block, so the sync rewinds.
            dirty = true
            sync(queryFollows: true)
            prefill(text: "<|im_start|>user\n")
            dirty = true
            next = 0
        case .blocks(let from):
            prefill(rows: audio.blocks[from].rows, suffix: "")
            next = from + 1
        }
        rebuild = next < audio.blocks.count ? .blocks(from: next) : nil
    }

    private func finishRebuild() {
        while rebuild != nil { rebuildStep() }
    }

    /// Appends live 16 kHz mono samples; encodes and prefills every conv block they complete.
    public func feed(_ samples: [Float]) throws -> [Realtime1BlockTiming] {
        finishRebuild()
        guard var audio = openAudio else { throw Realtime1Error.invalidInput("no spoken user message is open") }
        let encoderTokens = Realtime1Config.tokensPerBlock * ((audio.mel.sampleCount + samples.count) / Realtime1Config.sampleRate + 1)
        guard encoderTokens <= thinker.config.encoder.maxPositions else {
            throw Realtime1Error.invalidInput("user audio exceeds the encoder's \(thinker.config.encoder.maxPositions) positions")
        }
        if let frames = audio.mel.append(samples) {
            audio.pendingFrames = audio.pendingFrames.map { concatenated([$0, frames], axis: 0) } ?? frames
        }
        var timings: [Realtime1BlockTiming] = []
        while let frames = audio.pendingFrames, frames.dim(0) >= Realtime1Config.blockFrames {
            audio.pendingFrames = frames.dim(0) > Realtime1Config.blockFrames ? frames[Realtime1Config.blockFrames...] : nil
            timings.append(encodeAndPrefill(frames[..<Realtime1Config.blockFrames], audio: &audio, suffix: ""))
        }
        openAudio = audio
        return timings
    }

    /// Ends the spoken message: pads the audio like the reference, prefills the last partial block
    /// and the message end, and keeps it in the conversation.
    public func finishUserAudio() throws -> Realtime1BlockTiming {
        finishRebuild()
        guard let open = openAudio else { throw Realtime1Error.invalidInput("no spoken user message is open") }
        let padding = (Realtime1Config.padMultiple - open.mel.sampleCount % Realtime1Config.padMultiple) % Realtime1Config.padMultiple
        if padding > 0 { _ = try feed([Float](repeating: 0, count: padding)) }
        guard var audio = openAudio else { throw Realtime1Error.invalidInput("no spoken user message is open") }
        openAudio = nil
        let start = Date()
        let timing: Realtime1BlockTiming
        if let frames = audio.pendingFrames {
            audio.pendingFrames = nil
            timing = encodeAndPrefill(frames, audio: &audio, suffix: "<|im_end|>\n")
        } else {
            prefill(text: "<|im_end|>\n")
            timing = Realtime1BlockTiming(audioTokens: 0, encodeSeconds: 0, prefillSeconds: Date().timeIntervalSince(start))
        }
        let message = Realtime1UserAudio(blocks: audio.blocks, seconds: Double(audio.mel.sampleCount) / Double(Realtime1Config.sampleRate))
        appendBlock(key: Self.audioKey(message))
        dirty = false
        messages.append(.userAudio(message))
        return timing
    }

    /// Drops the open spoken message; messages added while it was open stay.
    public func discardUserAudio() {
        openAudio = nil
        rebuild = nil
    }

    // MARK: Drafts

    /// The conversation with a spoken message open, to come back to after a speculative reply.
    public struct Checkpoint {
        fileprivate let cache: Drama3BackboneCheckpoint
        fileprivate let promptIDs: [Int]
        fileprivate let prefilled: [PrefilledBlock]
        fileprivate let messages: [Realtime1Message]
        fileprivate let openAudio: OpenAudio
        fileprivate let encoderKeys: [MLXArray?]
        fileprivate let encoderValues: [MLXArray?]
        fileprivate let encoderPosition: Int
    }

    /// Marks the open spoken message so a reply drafted from it (`finishUserAudio`, `beginReply`,
    /// `addAssistant`) can be undone with `restore`.
    public func checkpointUserAudio() throws -> Checkpoint {
        finishRebuild()
        guard let audio = openAudio else { throw Realtime1Error.invalidInput("no spoken user message is open") }
        sinceCheckpoint = ([], 0)
        return Checkpoint(
            cache: cache.checkpoint(), promptIDs: promptIDs, prefilled: prefilled, messages: messages, openAudio: audio,
            encoderKeys: audio.encoder.keys, encoderValues: audio.encoder.values, encoderPosition: audio.encoder.position
        )
    }

    /// Undoes everything since `checkpoint`: the spoken message is open again where it was. Typed
    /// messages and tool results added since stay, before it, and old exchanges trimmed since stay
    /// trimmed. The cache holds what it held then, or, when messages were added or the draft
    /// rebuilt it after a trim, needs a rebuild (`needsRebuild`).
    public func restore(_ checkpoint: Checkpoint) {
        var audio = checkpoint.openAudio
        audio.encoder.keys = checkpoint.encoderKeys
        audio.encoder.values = checkpoint.encoderValues
        audio.encoder.position = checkpoint.encoderPosition
        openAudio = audio
        messages = checkpoint.messages
        var added = false
        if let since = sinceCheckpoint {
            // Trims drop leading messages; here only those before the open spoken message exist.
            messages.removeFirst(min(since.trimmed, messages.count))
            messages += since.added
            added = !since.added.isEmpty
        }
        sinceCheckpoint = nil
        let unchanged = checkpoint.cache.offset <= cache.offset
            && prefilled.count >= checkpoint.prefilled.count
            && zip(prefilled, checkpoint.prefilled).allSatisfy { $0.key == $1.key }
        if unchanged {
            cache.restore(checkpoint.cache)
            promptIDs = checkpoint.promptIDs
            prefilled = checkpoint.prefilled
        } else {
            // The draft trimmed old exchanges and rebuilt the cache: rebuild it from the start.
            cache.restore(empty)
            promptIDs = []
            prefilled = []
        }
        dirty = true
        rebuild = unchanged && !added ? nil : .messages
    }

    /// The reply drafted since `checkpointUserAudio` stays: no `restore` will follow.
    public func releaseCheckpoint() {
        sinceCheckpoint = nil
    }

    // MARK: Replies

    /// Starts the assistant's reply to the conversation so far.
    public func beginReply(sampling: Realtime1Sampling = Realtime1Sampling()) throws -> Realtime1Decoder {
        try requireNoOpenAudio()
        trimHistory()
        sync()
        let hidden = prefill(text: Realtime1Prompt.generationPrompt)
        dirty = true
        return Realtime1Decoder(session: self, firstHidden: hidden, sampling: sampling)
    }

    // MARK: Cache

    private func requireNoOpenAudio() throws {
        guard openAudio == nil else { throw Realtime1Error.invalidInput("a spoken user message is still open") }
    }

    private static func audioKey(_ audio: Realtime1UserAudio) -> String {
        "\u{0}audio:\(audio.id.uuidString)"
    }

    /// Rewinds to the last prefilled block that still matches the rendering, then prefills the rest.
    /// `queryFollows` renders the messages as a new user query after them will.
    private func sync(queryFollows: Bool = false) {
        let lastQuery = queryFollows ? messages.count : Realtime1Prompt.lastQueryIndex(messages)
        var wanted: [(key: String, message: Int?)] = []
        if let system { wanted.append((system, nil)) }
        for index in messages.indices {
            if let text = Realtime1Prompt.text(of: messages, at: index, lastQuery: lastQuery) {
                wanted.append((text, index))
            } else if case .userAudio(let audio) = messages[index] {
                wanted.append((Self.audioKey(audio), index))
            }
        }
        var common = 0
        while common < prefilled.count, common < wanted.count, prefilled[common].key == wanted[common].key { common += 1 }
        if common < prefilled.count || dirty {
            // The last matching block that still has its checkpoint.
            while common > 0, prefilled[common - 1].checkpoint == nil { common -= 1 }
            let checkpoint = (common > 0 ? prefilled[common - 1].checkpoint : nil) ?? empty
            cache.restore(checkpoint)
            promptIDs.removeLast(max(0, promptIDs.count - checkpoint.offset))
            prefilled.removeLast(prefilled.count - common)
            dirty = false
        }
        for (key, index) in wanted[common...] {
            if let index, case .userAudio(let audio) = messages[index] {
                prefill(text: "<|im_start|>user\n")
                for (blockIndex, block) in audio.blocks.enumerated() {
                    prefill(rows: block.rows, suffix: blockIndex == audio.blocks.count - 1 ? "<|im_end|>\n" : "")
                }
                if audio.blocks.isEmpty { prefill(text: "<|im_end|>\n") }
            } else {
                prefill(text: key)
            }
            appendBlock(key: key)
        }
        // Each checkpoint holds every linear layer's recurrent state; free the ones no rewind reaches.
        let systemBlocks = system == nil ? 0 : 1
        let lastQueryBlock = min(systemBlocks + Realtime1Prompt.lastQueryIndex(messages), prefilled.count)
        if lastQueryBlock > systemBlocks {
            for index in systemBlocks ..< lastQueryBlock { prefilled[index].checkpoint = nil }
        }
    }

    private func appendBlock(key: String) {
        let start = prefilled.last?.end ?? 0
        prefilled.append(PrefilledBlock(key: key, checkpoint: cache.checkpoint(), end: cache.offset, tokens: cache.offset - start))
    }

    /// When the prompt nears the context budget, drops the oldest exchanges until it is about half
    /// the budget.
    private func trimHistory() {
        let reserve = Realtime1Sampling().maxTokens
        guard cache.offset > Self.contextTokens - reserve else { return }
        let tokens = prefilled.dropFirst(system == nil ? 0 : 1).map(\.tokens)
        let drop = Self.trimCount(messages, tokens: tokens, target: Self.contextTokens / 2)
        if drop > 0 {
            messages.removeFirst(drop)
            sinceCheckpoint?.trimmed += drop
        }
    }

    /// How many leading messages to drop so the prefilled `tokens` (one count per message, from the
    /// first) fit `target`: whole exchanges from a user query on, never the last user query or
    /// anything after it.
    static func trimCount(_ messages: [Realtime1Message], tokens: [Int], target: Int) -> Int {
        let lastQuery = Realtime1Prompt.lastQueryIndex(messages)
        var remaining = tokens.reduce(0, +)
        var drop = 0
        for index in messages.indices where index <= lastQuery {
            if messages[index].isUserQuery {
                drop = index
                if remaining <= target { break }
            }
            if index < tokens.count { remaining -= tokens[index] }
        }
        return drop
    }

    @discardableResult
    private func prefill(text: String) -> MLXArray {
        let ids = thinker.encode(text)
        promptIDs += ids
        return forward(embed(ids))
    }

    @discardableResult
    private func prefill(rows: MLXArray, suffix: String) -> MLXArray {
        let tail = [thinker.audioEndID] + thinker.encode(suffix)
        promptIDs += [thinker.audioStartID] + Array(repeating: thinker.config.audioPadTokenID, count: rows.dim(0)) + tail
        let head = embed([thinker.audioStartID])
        return forward(concatenated([head, rows.asType(head.dtype), embed(tail)], axis: 0))
    }

    /// Runs `embeddings` [L, hidden] through the backbone; the last position's hidden state, evaluated.
    private func forward(_ embeddings: MLXArray) -> MLXArray {
        prefilledTokens += embeddings.dim(0)
        let hidden = thinker.model.backbone(embeddings: embeddings[.newAxis], cache: cache)
        let last = hidden[0, (hidden.dim(1) - 1)...]
        eval(last)
        return last
    }

    private func embed(_ ids: [Int]) -> MLXArray {
        thinker.model.backbone.embedTokens(MLXArray(ids.map(Int32.init)))
    }

    /// Encodes one conv block of the open message and prefills `<|audio_start|>` rows `<|audio_end|>` `suffix`.
    private func encodeAndPrefill(_ frames: MLXArray, audio: inout OpenAudio, suffix: String) -> Realtime1BlockTiming {
        let start = Date()
        let rows = thinker.model.audioEncoder(block: frames, cache: audio.encoder)
        eval(rows)
        let encoded = Date()
        trace?.mel.append(frames)
        trace?.audioRows.append(rows)
        audio.blocks.append(Realtime1EncodedBlock(rows: rows))
        prefill(rows: rows, suffix: suffix)
        return Realtime1BlockTiming(
            audioTokens: rows.dim(0),
            encodeSeconds: encoded.timeIntervalSince(start),
            prefillSeconds: Date().timeIntervalSince(encoded)
        )
    }

    fileprivate func step(_ hidden: MLXArray, sampling: Realtime1Sampling) -> (token: MLXArray, hidden: MLXArray) {
        let model = thinker.model
        let token = Realtime1Thinker.sample(model.lmHead(hidden), sampling)
        let next = model.backbone(embeddings: model.backbone.embedTokens(token)[.newAxis], cache: cache)
        return (token, next[0])
    }
}

/// Decodes one reply token by token, one step queued ahead on the GPU.
public final class Realtime1Decoder {
    let session: Realtime1Session
    let sampling: Realtime1Sampling
    private let firstHidden: MLXArray
    private var pending: (token: MLXArray, hidden: MLXArray)?
    private var started = false
    public private(set) var tokens: [Int] = []
    /// Set once the reply has ended.
    public private(set) var finishReason: Realtime1FinishReason?
    /// Wall time spent in `next`.
    public private(set) var decodeSeconds = 0.0

    init(session: Realtime1Session, firstHidden: MLXArray, sampling: Realtime1Sampling) {
        self.session = session
        self.firstHidden = firstHidden
        self.sampling = sampling
    }

    /// Logits [vocabulary] for the first reply token, float32.
    public func firstTokenLogits() -> MLXArray {
        session.thinker.model.lmHead(firstHidden)[0].asType(.float32)
    }

    /// The next reply token, or nil once the reply ended (`finishReason`).
    public func next() -> Int? {
        guard finishReason == nil else { return nil }
        let start = Date()
        defer { decodeSeconds += Date().timeIntervalSince(start) }
        if !started {
            started = true
            if let seed = sampling.seed { MLXRandom.seed(seed) }
            let first = session.step(firstHidden, sampling: sampling)
            asyncEval(first.token, first.hidden)
            pending = first
        }
        guard let current = pending, tokens.count < sampling.maxTokens else {
            finishReason = .length
            return nil
        }
        if tokens.count + 1 < sampling.maxTokens {
            let next = session.step(current.hidden, sampling: sampling)
            asyncEval(next.token, next.hidden)
            pending = next
        } else {
            pending = nil
        }
        let token = current.token.item(Int.self)
        if token == session.thinker.config.eosTokenID {
            finishReason = .endOfTurn
            return nil
        }
        tokens.append(token)
        return token
    }

    /// Stops the reply where it is.
    public func cancel() {
        if finishReason == nil { finishReason = .cancelled }
    }

    public var generation: Realtime1Generation {
        Realtime1Generation(tokens: tokens, finishReason: finishReason ?? .cancelled, decodeSeconds: decodeSeconds)
    }
}
