import Foundation
import Testing
@testable import yuwp_tts

/// The compatible wire shares `/v1/audio/speech` with the legacy WAV and NDJSON shapes.
@Suite("Compatible speech wire")
struct SpeechWireTests {
    private static func request(_ json: String) throws -> OpenAISpeechRequest {
        try JSONDecoder().decode(OpenAISpeechRequest.self, from: Data(json.utf8))
    }

    private static func output(_ path: String, _ json: String) throws -> Result<SpeechOutput, SpeechRejection> {
        resolveSpeechOutput(path: path, request: try request(json))
    }

    @Test func resolvesTheResponseShapeByPathFormatAndStream() throws {
        let speech = "/v1/audio/speech"
        #expect(try Self.output(speech, #"{"input":"hi"}"#) == .success(.wav))
        #expect(try Self.output(speech, #"{"input":"hi","response_format":"WAV"}"#) == .success(.wav))
        #expect(try Self.output(speech, #"{"input":"hi","stream":true}"#) == .success(.ndjson))
        #expect(try Self.output(speech, #"{"input":"hi","response_format":"pcm","stream_format":"audio"}"#) == .success(.pcm))
        // pcm is explicit, so it wins over the legacy NDJSON flag.
        #expect(try Self.output(speech, #"{"input":"hi","response_format":"pcm","stream":true}"#) == .success(.pcm))
        // The NDJSON path stays NDJSON whatever the body asks for.
        #expect(try Self.output("/v1/audio/speech/stream", #"{"input":"hi","response_format":"pcm"}"#) == .success(.ndjson))
    }

    @Test func rejectsShapesItCannotStream() throws {
        let speech = "/v1/audio/speech"
        guard case .failure(let sse) = try Self.output(speech, #"{"input":"hi","response_format":"pcm","stream_format":"sse"}"#) else {
            Issue.record("sse must be rejected")
            return
        }
        #expect(sse.status == 400)
        #expect(sse.param == "stream_format")
        guard case .failure(let mp3) = try Self.output(speech, #"{"input":"hi","response_format":"mp3"}"#) else {
            Issue.record("mp3 must be rejected")
            return
        }
        #expect(mp3.status == 400)
        #expect(mp3.param == "response_format")
    }

    private static func voice(prompt: String? = nil, voice: String? = nil, referenceText: String? = nil) -> VoiceRecord {
        VoiceRecord(
            id: "v",
            name: "V",
            kind: "design",
            prompt: prompt,
            voice: voice,
            language: nil,
            referenceText: referenceText,
            referenceAudioFilename: nil,
            previewFilename: nil,
            tags: [],
            defaults: VoiceGenerationDefaults(),
            createdAt: "",
            updatedAt: ""
        )
    }

    @Test func listsOnlyVoicesTheLoadedBackendCanSpeak() {
        let clone = Self.voice(referenceText: "hello there")
        let promptOnly = Self.voice(prompt: "A calm low voice")
        let speakerOnly = Self.voice(voice: "ryan")
        let audioWithoutTranscript = Self.voice(referenceText: "  ")

        // Qwen Base and Drama 3 clone: reference audio and its transcript.
        for backend in [VoiceBackend.qwen(modelType: "base"), .drama3] {
            #expect(voiceIsUsable(clone, referenceAudioExists: true, backend: backend))
            #expect(!voiceIsUsable(clone, referenceAudioExists: false, backend: backend))
            #expect(!voiceIsUsable(promptOnly, referenceAudioExists: false, backend: backend))
            #expect(!voiceIsUsable(audioWithoutTranscript, referenceAudioExists: true, backend: backend))
        }
        // VoiceDesign also speaks a prompt, CustomVoice a speaker name.
        for modelType in ["voice_design", "custom_voice"] {
            let backend = VoiceBackend.qwen(modelType: modelType)
            #expect(voiceIsUsable(clone, referenceAudioExists: true, backend: backend))
            #expect(voiceIsUsable(promptOnly, referenceAudioExists: false, backend: backend))
            #expect(voiceIsUsable(speakerOnly, referenceAudioExists: false, backend: backend))
            #expect(!voiceIsUsable(Self.voice(), referenceAudioExists: false, backend: backend))
        }
        // AuK clones from audio alone or follows a prompt; a bare speaker name means nothing to it.
        #expect(voiceIsUsable(audioWithoutTranscript, referenceAudioExists: true, backend: .auk))
        #expect(voiceIsUsable(promptOnly, referenceAudioExists: false, backend: .auk))
        #expect(!voiceIsUsable(speakerOnly, referenceAudioExists: false, backend: .auk))
    }
}
