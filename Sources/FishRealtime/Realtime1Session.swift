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
/// template writes it, so a reply cut short by the user stays consistent.
///
/// User speech is fed live: each completed 1 s conv block is encoded once (causal, never revised)
/// and prefilled right away, so the end of the user's speech leaves only the last partial block.
/// Not thread-safe: run every call on one thread, under the server's inference lock.
public final class Realtime1Session {
    /// The reference service's context budget; older exchanges are dropped to stay under it.
    public static let contextTokens = 16_384

    let thinker: Realtime1Thinker
    let cache: Drama3BackboneCache
    private let empty: Drama3BackboneCheckpoint
    public private(set) var system: String?
    public private(set) var messages: [Realtime1Message] = []
    /// What the cache holds, block by block: the system block (when present) then one per message.
    private var prefilled: [PrefilledBlock] = []
    /// The cache holds tokens past the last prefilled block: an open user message or a reply.
    private var dirty = false
    private var openAudio: OpenAudio?
    /// Prompt token IDs in the cache, `<|audio_pad|>` at each audio row; a reply's tokens are not included.
    public private(set) var promptIDs: [Int] = []
    public var trace: Realtime1Trace?

    private struct PrefilledBlock {
        /// What the block renders to; a spoken message is its audio's identity.
        let key: String
        let checkpoint: Drama3BackboneCheckpoint
        let tokens: Int
    }

    private struct OpenAudio {
        var mel = Realtime1MelStream()
        let encoder: Realtime1EncoderCache
        var pendingFrames: MLXArray?
        var blocks: [Realtime1EncodedBlock] = []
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

    /// A typed user message (a new user query).
    public func addUserText(_ text: String) throws {
        try requireNoOpenAudio()
        guard !text.contains("<|") else { throw Realtime1Error.invalidInput("message text must not contain <| tokens") }
        messages.append(.user(text))
    }

    /// A function result for the last reply's tool call.
    public func addToolOutput(_ output: String) throws {
        try requireNoOpenAudio()
        guard !output.contains("<|") else { throw Realtime1Error.invalidInput("tool output must not contain <| tokens") }
        messages.append(.tool(output))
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

    /// Opens a spoken user message: brings the cache up to date and prefills its header.
    public func beginUserAudio() throws {
        try requireNoOpenAudio()
        trimHistory()
        sync()
        prefill(text: "<|im_start|>user\n")
        dirty = true
        openAudio = OpenAudio(encoder: thinker.model.audioEncoder.newCache())
    }

    /// Appends live 16 kHz mono samples; encodes and prefills every conv block they complete.
    public func feed(_ samples: [Float]) throws -> [Realtime1BlockTiming] {
        guard var audio = openAudio else { throw Realtime1Error.invalidInput("no spoken user message is open") }
        let encoderTokens = Realtime1Config.tokensPerBlock * ((audio.mel.sampleCount + samples.count) / Realtime1Config.sampleRate + 1)
        guard encoderTokens <= thinker.config.encoderMaxPositions else {
            throw Realtime1Error.invalidInput("user audio exceeds the encoder's \(thinker.config.encoderMaxPositions) positions")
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
        messages.append(.userAudio(message))
        let messageStart = prefilled.last?.checkpoint.offset ?? 0
        prefilled.append(PrefilledBlock(key: Self.audioKey(message), checkpoint: cache.checkpoint(), tokens: cache.offset - messageStart))
        dirty = false
        return timing
    }

    /// Drops the open spoken message.
    public func discardUserAudio() {
        openAudio = nil
    }

    // MARK: Replies

    /// Starts the assistant's reply to the conversation so far.
    public func beginReply(sampling: Realtime1Sampling = Realtime1Sampling()) throws -> Realtime1Decoder {
        try requireNoOpenAudio()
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
    private func sync() {
        let lastQuery = Realtime1Prompt.lastQueryIndex(messages)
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
            let checkpoint = common == 0 ? empty : prefilled[common - 1].checkpoint
            cache.restore(checkpoint)
            promptIDs.removeLast(max(0, promptIDs.count - checkpoint.offset))
            prefilled.removeLast(prefilled.count - common)
            dirty = false
        }
        for (key, index) in wanted[common...] {
            let before = cache.offset
            if let index, case .userAudio(let audio) = messages[index] {
                prefill(text: "<|im_start|>user\n")
                for (blockIndex, block) in audio.blocks.enumerated() {
                    prefill(rows: block.rows, suffix: blockIndex == audio.blocks.count - 1 ? "<|im_end|>\n" : "")
                }
                if audio.blocks.isEmpty { prefill(text: "<|im_end|>\n") }
            } else {
                prefill(text: key)
            }
            prefilled.append(PrefilledBlock(key: key, checkpoint: cache.checkpoint(), tokens: cache.offset - before))
        }
    }

    /// Before a new user query: when the prompt nears the context budget, drops the oldest
    /// exchanges (whole, from a user query on) until it is about half the budget.
    private func trimHistory() {
        let reserve = Realtime1Sampling().maxTokens
        guard cache.offset > Self.contextTokens - reserve, prefilled.count > (system == nil ? 0 : 1) else { return }
        let messageBlocks = prefilled.dropFirst(system == nil ? 0 : 1)
        var remaining = messageBlocks.reduce(0) { $0 + $1.tokens }
        var drop = 0
        for (index, block) in zip(messages.indices, messageBlocks) {
            if remaining <= Self.contextTokens / 2, messages[index].isUserQuery { break }
            remaining -= block.tokens
            drop = index + 1
        }
        guard drop > 0, drop < messages.count else { return }
        messages.removeFirst(drop)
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
