import NativeASR

/// Server-side endpointing for one live stream: turns Silero frame
/// probabilities into speech state and one `speech_final` per utterance.
///
/// It sees exactly the frames the ASR chunk loop scored, so silence measured
/// here is silence in audio the transcript already covers.
struct SpeechEndpointTracker: Sendable, Equatable {
    /// Silero's usual hysteresis: speech starts at 0.5 and ends below 0.35,
    /// so a frame wobbling around 0.5 does not flip the state.
    static let startThreshold: Float = 0.5
    static let endThreshold: Float = 0.35
    static let frameSamples = SileroVAD.chunkSize
    static let maxEndpointingMs = 5_000

    let endpointingMs: Int
    private(set) var speechActive = false
    private var frameCount = 0
    /// Frame index just past the latest speech frame; nil before any speech.
    private var speechEndFrame: Int?
    /// Speech seen since the last `speech_final`.
    private var utteranceOpen = false

    init(endpointingMs: Int) {
        self.endpointingMs = endpointingMs
    }

    /// Silence since speech last ended, in ms; 0 while speaking, nil before any speech.
    var trailingSilenceMs: Int? {
        guard let speechEndFrame else { return nil }
        if speechActive { return 0 }
        return (frameCount - speechEndFrame) * Self.frameSamples * 1_000 / SileroVAD.sampleRate
    }

    /// Ingests one chunk's frames in order. Returns true when this chunk ends
    /// the open utterance: speech has stopped and trailing silence reached
    /// `endpointingMs`. Fires once per utterance.
    mutating func ingest(_ probabilities: [Float?]) -> Bool {
        for probability in probabilities {
            frameCount += 1
            // A failed frame holds the current state; it is neither speech nor silence evidence.
            guard let probability else {
                if speechActive { speechEndFrame = frameCount }
                continue
            }
            if speechActive {
                if probability < Self.endThreshold {
                    speechActive = false
                } else {
                    speechEndFrame = frameCount
                }
            } else if probability >= Self.startThreshold {
                speechActive = true
                utteranceOpen = true
                speechEndFrame = frameCount
            }
        }
        guard utteranceOpen, !speechActive, let silence = trailingSilenceMs, silence >= endpointingMs else {
            return false
        }
        utteranceOpen = false
        return true
    }
}
