import Foundation

// Port of the Realtime1-Mini-ATD reference `decode_chain.py` (Apache-2.0): the Two-Chunk Aggregator,
// the Turn State Machine and the session reset policy, in pure Swift.

/// The ATD turn vocabulary in the model's probability column order.
public enum AtdTurnToken: String, CaseIterable, Sendable, Codable {
    case userSilent = "<|background_user_silent|>"
    case userSpeaking = "<|background_user_speak|>"
    case thirdParty = "<|background_third_party|>"
    case turnTaken = "<|user_turn_taken|>"
    case backchannel = "<|user_backchannel|>"
    case turnEndEager = "<|user_turn_end_eager|>"
    case turnResumed = "<|user_turn_resumed|>"
    case turnEnd = "<|user_turn_end|>"

    /// Events in the reference's `EVENT_TOKENS` order.
    public static let events: [AtdTurnToken] = [.turnTaken, .backchannel, .turnEndEager, .turnResumed, .turnEnd]

    public var isBackground: Bool {
        self == .userSilent || self == .userSpeaking || self == .thirdParty
    }

    /// The user is audibly speaking (`VOICE_TOKENS`).
    public var isVoice: Bool {
        self == .userSpeaking || self == .turnTaken || self == .turnResumed || self == .backchannel
    }

    /// The background state an event stands in for when the aggregator holds it back (`CLASS_BACKGROUND`).
    var eventBackground: AtdTurnToken? {
        switch self {
        case .turnEnd, .turnEndEager: .userSilent
        case .turnTaken, .turnResumed, .backchannel: .userSpeaking
        case .userSilent, .userSpeaking, .thirdParty: nil
        }
    }

    /// Column of this token in the 8-way probabilities.
    var column: Int {
        Self.allCases.firstIndex(of: self) ?? 0
    }
}

public struct AtdAggregatorParams: Sendable, Equatable {
    /// Two-chunk probability sum at which an event fires.
    public var theta = 0.6
    /// Probability that extends an open event's cooldown window.
    public var thetaEvent = 0.2
    /// Cooldown window in chunks after an event's last strong chunk.
    public var tolerance = 2
    /// Events that may fire again once the user spoke after them.
    public var voiceRearm: Set<AtdTurnToken> = [.turnEndEager]

    public init() {}
}

/// Two-Chunk Aggregator: fires an event when its probability summed over this and the previous
/// chunk reaches `theta`, then holds it back while its cooldown window is open.
public struct AtdTwoChunkAggregator: Sendable {
    public enum Rule: String, Sendable {
        case fired = "aggregator_fired"
        case suppressed = "aggregator_suppressed"
    }

    public let params: AtdAggregatorParams
    private var chunk = 0
    private var previous: [Double]?
    private var anchor: [AtdTurnToken: Int] = [:]
    private var reference: [AtdTurnToken: Int] = [:]
    private var voiceSince: Set<AtdTurnToken> = []

    public init(params: AtdAggregatorParams = AtdAggregatorParams()) {
        self.params = params
    }

    public mutating func reset() {
        self = AtdTwoChunkAggregator(params: params)
    }

    private func isOpen(_ event: AtdTurnToken, at k: Int) -> Bool {
        guard anchor[event] != nil, let ref = reference[event] else { return false }
        return k - ref <= params.tolerance && !(params.voiceRearm.contains(event) && voiceSince.contains(event))
    }

    /// The aggregated token for the raw argmax token and its 8-way probabilities (column order of
    /// `AtdTurnToken.allCases`), and the rule that changed it, if any.
    public mutating func step(_ token: AtdTurnToken, probabilities: [Double]) -> (AtdTurnToken, Rule?) {
        precondition(probabilities.count == AtdTurnToken.allCases.count, "8-way probabilities")
        let k = chunk
        var out = token.eventBackground ?? token
        var best: (score: Double, probability: Double, event: AtdTurnToken)?
        for event in AtdTurnToken.events {
            let p = probabilities[event.column]
            let score = p + (previous?[event.column] ?? 0)
            let open = isOpen(event, at: k)
            if score >= params.theta, !open {
                // Python's max() over (score, p, name) tuples.
                if let current = best,
                   (current.score, current.probability, current.event.rawValue) >= (score, p, event.rawValue) {
                    continue
                }
                best = (score, p, event)
            } else if open, p >= params.thetaEvent {
                reference[event] = k
            }
        }
        if let chosen = best?.event {
            out = chosen
            anchor[chosen] = k
            reference[chosen] = k
            voiceSince.remove(chosen)
        }
        if out.isVoice {
            for event in AtdTurnToken.events {
                if let a = anchor[event], k > a { voiceSince.insert(event) }
            }
        }
        previous = probabilities
        chunk += 1
        if out == token { return (out, nil) }
        return (out, out.eventBackground != nil ? .fired : .suppressed)
    }
}

/// Turn State Machine: enforces the turn grammar with an eager-end confirmation window and a
/// silence timeout.
public struct AtdTurnStateMachine: Sendable {
    public enum Rule: String, Sendable {
        case orphanEagerDropped = "orphan_eager_dropped"
        case orphanTurnEndDropped = "orphan_turn_end_dropped"
        case resumedOnNoTurnAsSpeak = "resumed_on_no_turn_as_speak"
        case resumedWritten = "resumed_written"
        case eagerConfirmTurnEnd = "eager_confirm_turn_end"
        case duplicateEagerMasked = "duplicate_eager_masked"
        case inTurnEventMasked = "in_turn_event_masked"
        case silenceTimeoutTurnEnd = "silence_timeout_turn_end"
    }

    public let confirmChunks: Int
    public let maxSilentChunks: Int
    public let confirmExtraChunks: Int
    /// The user holds the floor.
    public private(set) var inTurn = false
    /// An eager end of turn waits for confirmation.
    public private(set) var pending = false
    private var silentChunks = 0
    private var chunksSinceEager = 0
    private var voiceSinceCommit = false

    public init(confirmChunks: Int = 2, maxSilentChunks: Int = 6, confirmExtraChunks: Int = 1) {
        self.confirmChunks = confirmChunks
        self.maxSilentChunks = maxSilentChunks
        self.confirmExtraChunks = confirmExtraChunks
    }

    public mutating func reset() {
        self = AtdTurnStateMachine(confirmChunks: confirmChunks, maxSilentChunks: maxSilentChunks, confirmExtraChunks: confirmExtraChunks)
    }

    private mutating func commit() {
        inTurn = false
        pending = false
        silentChunks = 0
        chunksSinceEager = 0
        voiceSinceCommit = false
    }

    private mutating func arm() {
        pending = true
        chunksSinceEager = 0
    }

    /// The decoded token for one aggregated token, and the rule that changed it, if any.
    public mutating func step(_ token: AtdTurnToken) -> (AtdTurnToken, Rule?) {
        let voice = token.isVoice
        if voice { voiceSinceCommit = true }

        if !inTurn {
            switch token {
            case .turnTaken:
                inTurn = true
                silentChunks = 0
            case .turnEndEager where !voiceSinceCommit:
                return (.userSilent, .orphanEagerDropped)
            case .turnEnd where !voiceSinceCommit:
                return (.userSilent, .orphanTurnEndDropped)
            case .turnResumed:
                inTurn = true
                silentChunks = 0
                return (.userSpeaking, .resumedOnNoTurnAsSpeak)
            case .turnEndEager:
                inTurn = true
                arm()
            case .turnEnd:
                inTurn = true
                commit()
            default:
                break
            }
            return (token, nil)
        }

        if pending {
            if voice {
                silentChunks = 0
                pending = false
                return (.turnResumed, token == .turnResumed ? nil : .resumedWritten)
            }
            if token == .turnEnd {
                commit()
                return (token, nil)
            }
            chunksSinceEager += 1
            silentChunks += 1
            if chunksSinceEager >= confirmChunks + confirmExtraChunks {
                commit()
                return (.turnEnd, .eagerConfirmTurnEnd)
            }
            if token == .turnEndEager { return (.userSilent, .duplicateEagerMasked) }
            return (token, nil)
        }

        switch token {
        case .turnEndEager:
            arm()
        case .turnTaken, .backchannel, .turnResumed:
            silentChunks = 0
            return (.userSpeaking, .inTurnEventMasked)
        case .turnEnd:
            commit()
        default:
            if voice {
                silentChunks = 0
            } else {
                silentChunks += 1
                if maxSilentChunks > 0, silentChunks >= maxSilentChunks {
                    commit()
                    return (.turnEnd, .silenceTimeoutTurnEnd)
                }
            }
        }
        return (token, nil)
    }
}

/// A due reset of the model context; the next context starts with `prefix`.
public struct AtdSessionReset: Sendable, Equatable {
    public enum Reason: String, Sendable {
        /// The context reached `hardLimit` chunks.
        case hard
        /// Past `softLimit` chunks at a quiet moment outside a turn.
        case quiet
    }

    public var reason: Reason
    public var prefix: AtdTurnToken
    public var contextChunks: Int
}

/// Soft quiet-boundary reset and hard context-limit reset.
public struct AtdSessionResetPolicy: Sendable {
    public let hardLimit: Int
    public let softLimit: Int
    public let quietChunks: Int
    public let initialState: AtdTurnToken
    public var contextChunks = 0
    private var lastBackground: AtdTurnToken

    public init(hardLimit: Int = 2_000, softLimit: Int = 906, quietChunks: Int = 6, initialState: AtdTurnToken = .userSilent) {
        precondition(hardLimit > softLimit, "the hard limit must exceed the soft limit")
        precondition(initialState.isBackground, "the initial state is a background token")
        self.hardLimit = hardLimit
        self.softLimit = softLimit
        self.quietChunks = quietChunks
        self.initialState = initialState
        lastBackground = initialState
    }

    public mutating func reset(initialState: AtdTurnToken? = nil) {
        contextChunks = 0
        lastBackground = initialState ?? self.initialState
    }

    /// Counts one more context chunk and returns the reset now due, if any (which also restarts the count).
    public mutating func check(raw: AtdTurnToken, noTurn: Bool, chunksWithoutOnset: Int) -> AtdSessionReset? {
        if raw.isBackground { lastBackground = raw }
        contextChunks += 1
        let reason: AtdSessionReset.Reason
        if contextChunks >= hardLimit {
            reason = .hard
        } else if contextChunks > softLimit, noTurn, chunksWithoutOnset >= quietChunks {
            reason = .quiet
        } else {
            return nil
        }
        let due = AtdSessionReset(reason: reason, prefix: lastBackground, contextChunks: contextChunks)
        contextChunks = 0
        return due
    }
}

/// The deployed decode chain: aggregator, state machine and reset policy, stepped once per chunk.
public struct AtdDecodeChain: Sendable {
    public struct Decision: Sendable, Equatable {
        public var raw: AtdTurnToken
        public var aggregated: AtdTurnToken
        public var decoded: AtdTurnToken
        public var aggregatorRule: AtdTwoChunkAggregator.Rule?
        public var stateMachineRule: AtdTurnStateMachine.Rule?
        /// The model context must be reset now, before the next chunk.
        public var reset: AtdSessionReset?
    }

    public private(set) var aggregator: AtdTwoChunkAggregator
    public private(set) var stateMachine: AtdTurnStateMachine
    public var resetPolicy: AtdSessionResetPolicy
    private var chunksWithoutOnset = 0

    public init(
        aggregator: AtdTwoChunkAggregator = AtdTwoChunkAggregator(),
        stateMachine: AtdTurnStateMachine = AtdTurnStateMachine(),
        resetPolicy: AtdSessionResetPolicy = AtdSessionResetPolicy()
    ) {
        self.aggregator = aggregator
        self.stateMachine = stateMachine
        self.resetPolicy = resetPolicy
    }

    /// Steps the chain on one chunk's raw token and 8-way probabilities (rounded to 5 decimals,
    /// as the reference engine rounds them before decoding).
    public mutating func step(raw: AtdTurnToken, probabilities: [Double]) -> Decision {
        let (aggregated, aggregatorRule) = aggregator.step(raw, probabilities: probabilities)
        let (decoded, stateMachineRule) = stateMachine.step(aggregated)
        chunksWithoutOnset = decoded.isVoice || decoded == .turnEnd ? 0 : chunksWithoutOnset + 1
        let reset = resetPolicy.check(raw: raw, noTurn: !stateMachine.inTurn, chunksWithoutOnset: chunksWithoutOnset)
        return Decision(
            raw: raw, aggregated: aggregated, decoded: decoded,
            aggregatorRule: aggregatorRule, stateMachineRule: stateMachineRule, reset: reset
        )
    }

    /// After a context reset with `prefix`: restarts the policy count, and outside a turn the
    /// aggregator and state machine too.
    public mutating func contextDidReset(prefix: AtdTurnToken) {
        resetPolicy.reset(initialState: prefix)
        if !stateMachine.inTurn {
            aggregator.reset()
            stateMachine.reset()
        }
    }
}
