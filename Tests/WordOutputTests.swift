import DictationCore
import Foundation
import Testing
@testable import ASRServerSupport
@testable import NativeASR

@Suite("Word output")
struct WordOutputTests {
    private static let english = [
        ForcedAlignItem(text: "Hello,", startTime: 0.10, endTime: 0.40),
        ForcedAlignItem(text: "big", startTime: 0.45, endTime: 0.70),
        ForcedAlignItem(text: "world.", startTime: 0.72, endTime: 0.95),
    ]

    // MARK: Existing formats

    /// Pinned from the formats as they were before word output existed.
    @Test func existingFormatsAreUnchanged() throws {
        let server = WordServer(items: Self.english, text: "Hello, big world.")

        #expect(server.text(["response_format": "srt"]) == "1\n00:00:00,100 --> 00:00:00,950\nHello, big world.")
        #expect(server.text(["response_format": "vtt"]) == "WEBVTT\n\n00:00:00.100 --> 00:00:00.950\nHello, big world.")
        #expect(server.text(["response_format": "text"]) == "Hello, big world.")
        let json = try server.json([:])
        #expect(json.keys.sorted() == ["duration", "language", "model", "segments", "text"])
        #expect(json["text"] as? String == "Hello, big world.")
        #expect(json["language"] as? String == "en")
        #expect(json["duration"] as? Double == 1)
        let segments = try #require(json["segments"] as? [[String: Any]])
        #expect(segments.count == 1)
        #expect(segments.first?.keys.sorted() == ["end", "start", "text"])
        #expect(segments.first?["start"] as? Double == 0.1)
        #expect(segments.first?["end"] as? Double == 0.95)
        #expect(segments.first?["text"] as? String == "Hello, big world.")

        // Segment granularity alone is the VTT there always was.
        let segmentVTT = server.batch([("response_format", "vtt"), ("timestamp_granularities[]", "segment")])
        #expect(String(decoding: segmentVTT.body, as: UTF8.self) == server.text(["response_format": "vtt"]))
    }

    // MARK: verbose_json

    @Test func verboseJSONWordsAreTheTimedItemsAndSegmentsTheCues() throws {
        // A zero-length item has no span of its own and rides with the nearer word, as in subtitles.
        let items = [
            ForcedAlignItem(text: "Hello,", startTime: 0.10, endTime: 0.40),
            ForcedAlignItem(text: "big", startTime: 0.45, endTime: 0.70),
            ForcedAlignItem(text: "um", startTime: 0.70, endTime: 0.70),
            ForcedAlignItem(text: "world.", startTime: 0.72, endTime: 0.95),
        ]
        let server = WordServer(items: items, text: "Hello, big um world.")
        let response = server.batch([
            ("response_format", "verbose_json"),
            ("timestamp_granularities[]", "word"),
            ("timestamp_granularities[]", "segment"),
        ])
        #expect(response.status == 200)
        #expect(header(response, "X-Yuwp-Model") == "nemotron")
        let json = try #require(try JSONSerialization.jsonObject(with: response.body) as? [String: Any])
        #expect(json.keys.sorted() == ["duration", "language", "model", "segments", "task", "text", "words"])
        #expect(json["task"] as? String == "transcribe")
        #expect(json["model"] as? String == "nemotron")
        #expect(json["text"] as? String == "Hello, big um world.")

        let words = try #require(json["words"] as? [[String: Any]])
        #expect(words.map { $0["word"] as? String } == ["Hello,", "big um", "world."])
        #expect(words.map { $0["start"] as? Double } == [0.10, 0.45, 0.72])
        #expect(words.map { $0["end"] as? Double } == [0.40, 0.70, 0.95])

        let segments = try #require(json["segments"] as? [[String: Any]])
        #expect(segments.count == 1)
        #expect(segments.first?["id"] as? Int == 0)
        #expect(segments.first?["start"] as? Double == 0.10)
        #expect(segments.first?["end"] as? Double == 0.95)
        #expect(segments.first?["text"] as? String == "Hello, big um world.")
    }

    @Test func verboseJSONPopulatesOnlyTheGranularitiesAsked() throws {
        let server = WordServer(items: Self.english, text: "Hello, big world.")

        let wordsOnly = try body(server.batch([("response_format", "verbose_json"), ("timestamp_granularities", "word")]))
        #expect(wordsOnly["words"] != nil && wordsOnly["segments"] == nil)

        let byDefault = try server.json(["response_format": "verbose_json"])
        #expect(byDefault["segments"] != nil && byDefault["words"] == nil)
    }

    /// Japanese tokens stay whole in verbose_json: each is reported as it was timed.
    @Test func verboseJSONKeepsJapaneseTokensAsTimed() throws {
        let server = WordServer(items: Self.japanese, text: "今日はました。")
        let json = try body(server.batch([
            ("response_format", "verbose_json"), ("language", "ja"), ("timestamp_granularities[]", "word"),
        ]))
        let words = try #require(json["words"] as? [[String: Any]])
        #expect(words.map { $0["word"] as? String } == ["今日", "は", "ました。"])
        #expect(words.map { $0["start"] as? Double } == [0.10, 0.30, 0.40])
        #expect(words.allSatisfy { $0["interpolated"] == nil })
    }

    // MARK: Karaoke WebVTT

    @Test func karaokeVTTTagsEachWordAfterTheFirstInsideItsCue() throws {
        let server = WordServer(items: Self.english, text: "Hello, big world.")
        let response = server.batch([("response_format", "vtt"), ("timestamp_granularities[]", "word")])
        let vtt = String(decoding: response.body, as: UTF8.self)

        #expect(response.contentType == "text/vtt; charset=utf-8")
        #expect(header(response, "X-Yuwp-Model") == "nemotron")
        #expect(vtt == "WEBVTT\n\n00:00:00.100 --> 00:00:00.950\nHello, <00:00:00.450>big <00:00:00.720>world.")
        // Without its tags, each cue reads as the plain VTT cue.
        let plain = server.text(["response_format": "vtt"])
        #expect(vtt.replacingOccurrences(of: #"<[0-9:.]+>"#, with: "", options: .regularExpression) == plain)
    }

    @Test func japaneseKaraokeInterpolatesEachCharacterEvenly() throws {
        let pieces = splitPerCharacter(ForcedAlignItem(text: "ました。", startTime: 0.40, endTime: 0.70))
        #expect(pieces.map(\.text) == ["ま", "し", "た。"])
        let starts = pieces.map(\.startTime), ends = pieces.map(\.endTime)
        for (actual, expected) in zip(starts + ends, [0.40, 0.50, 0.60, 0.50, 0.60, 0.70]) {
            #expect(abs(actual - expected) < 1e-12)
        }
        #expect(splitPerCharacter(ForcedAlignItem(text: "は", startTime: 0.3, endTime: 0.4)).count == 1)
        #expect(splitPerCharacter(ForcedAlignItem(text: "GPUで", startTime: 0.3, endTime: 0.4)).count == 1)

        let server = WordServer(items: Self.japanese, text: "今日はました。")
        let vtt = String(decoding: server.batch([
            ("response_format", "vtt"), ("language", "ja"), ("timestamp_granularities[]", "word"),
        ]).body, as: UTF8.self)
        #expect(vtt == """
            WEBVTT

            NOTE
            Times inside multi-character tokens are interpolated evenly per character.

            00:00:00.100 --> 00:00:00.700
            今<00:00:00.200>日<00:00:00.300>は<00:00:00.400>ま<00:00:00.500>し<00:00:00.600>た。
            """)
    }

    /// Characters of a token too short to split by whole milliseconds share a
    /// highlight rather than repeat or reverse a timestamp.
    @Test func karaokeTimestampsStayIncreasingAndInsideTheirCue() throws {
        let items = [
            ForcedAlignItem(text: "ました", startTime: 0.100, endTime: 0.102),
            ForcedAlignItem(text: "か", startTime: 0.102, endTime: 0.200),
            ForcedAlignItem(text: "今日は", startTime: 0.900, endTime: 0.903),
        ]
        let vtt = formatKaraokeVTT(items, language: "Japanese")
        let cues = vtt.components(separatedBy: "\n\n").filter { $0.contains(" --> ") }
        #expect(cues.count == 2)
        var text = ""
        for cue in cues {
            let lines = cue.components(separatedBy: "\n")
            let bounds = lines[0].components(separatedBy: " --> ").map(vttMilliseconds)
            let tags = lines[1].matches(of: /<([0-9:.]+)>/).map { vttMilliseconds(String($0.1)) }
            #expect(!tags.isEmpty)
            #expect(zip([bounds[0]] + tags, tags).allSatisfy { $0 < $1 })
            #expect(tags.allSatisfy { $0 < bounds[1] })
            text += lines[1].replacingOccurrences(of: #"<[0-9:.]+>"#, with: "", options: .regularExpression)
        }
        #expect(text == "ましたか今日は")
    }

    // MARK: Validation

    @Test(arguments: [
        ([("response_format", "verbose_json"), ("timestamp_granularities[]", "sentence")], "timestamp_granularities"),
        ([("response_format", "json"), ("timestamp_granularities[]", "word")], "timestamp_granularities"),
        ([("response_format", "srt"), ("timestamp_granularities", "word")], "timestamp_granularities"),
        ([("response_format", "verbose_json"), ("speaker_labels", "true")], "speaker_labels"),
    ])
    func invalidWordRequestsNameTheParameter(fields: [(String, String)], param: String) throws {
        let response = WordServer(items: Self.english, text: "Hello, big world.").batch(fields)
        let error = try #require(try body(response)["error"] as? [String: Any])
        #expect(response.status == 400)
        #expect(error["param"] as? String == param)
    }

    @Test func withoutTimingWordOutputFailsLikeSubtitles() throws {
        let server = WordServer(items: Self.english, text: "Hello, big world.", nativeTimestamps: false)
        let srt = server.batch(["response_format": "srt"])
        for fields in [
            [("response_format", "verbose_json")],
            [("response_format", "vtt"), ("timestamp_granularities[]", "word")],
        ] {
            let response = server.batch(fields)
            #expect(response.status == 501)
            #expect(response.body == srt.body)
        }
    }

    private static let japanese = [
        ForcedAlignItem(text: "今日", startTime: 0.10, endTime: 0.30),
        ForcedAlignItem(text: "は", startTime: 0.30, endTime: 0.40),
        ForcedAlignItem(text: "ました。", startTime: 0.40, endTime: 0.70),
    ]
}

private func body(_ response: HTTPResponse) throws -> [String: Any] {
    try #require(try JSONSerialization.jsonObject(with: response.body) as? [String: Any])
}

private func header(_ response: HTTPResponse, _ name: String) -> String? {
    response.headers.first { $0.name == name }?.value
}

/// `hh:mm:ss.ttt` in milliseconds.
private func vttMilliseconds(_ time: String) -> Int {
    let parts = time.split(whereSeparator: { $0 == ":" || $0 == "." }).compactMap { Int($0) }
    return ((parts[0] * 60 + parts[1]) * 60 + parts[2]) * 1000 + parts[3]
}

// MARK: - Helpers

/// A batch role with native timestamps whose one clip is timed as `items`.
private final class TimedItemsManager: ASRServing, @unchecked Sendable {
    let items: [ForcedAlignItem]
    let text: String
    let language: String?

    init(items: [ForcedAlignItem], text: String, language: String?) {
        self.items = items
        self.text = text
        self.language = language
    }

    let models = ASRModelPool()
    func batchService(for model: InstalledASRModel) throws -> any BatchTranscriptionServing { self }
    func create(language: String?, contextualStrings: [String], endpointingMs: Int?, model: String?) -> SessionCreateResult {
        SessionCreateResult(sessionID: "sid", contextApplied: false)
    }
    func feed(_ sid: String, pcmData: Data) -> ASRStreamWire.Update? { nil }
    func stop(_ sid: String) -> ASRStreamWire.Update? { nil }
    func discard(_ sid: String) -> Bool { false }
    func transcribeAudio(audio: [Float], language: String?, temperature: Float) throws -> TranscriptionResult {
        TranscriptionResult(text: text, language: self.language, audioDuration: 1, processingTime: 0)
    }
    func transcribeChunk(audio: [Float], language: String?, temperature: Float, task: BatchASRTask) throws -> TranscriptionResult {
        TranscriptionResult(text: text, language: self.language ?? "English", audioDuration: 1, processingTime: 0)
    }
    func subtitleItems(
        audio: [Float], transcript: String?, language: String?, temperature: Float, aligner: ForcedAligner
    ) throws -> (transcript: String, language: String, items: [ForcedAlignItem]) {
        (text, language ?? "English", items)
    }
    func nativeTimedItems(
        audio: [Float], transcript: String?, language: String?, temperature: Float
    ) throws -> TimedTranscription {
        TimedTranscription(
            result: TranscriptionResult(text: text, language: self.language, audioDuration: 1, processingTime: 0),
            items: items
        )
    }
}

private struct WordServer {
    let context: ASRRouteContext

    init(items: [ForcedAlignItem], text: String, language: String? = nil, nativeTimestamps: Bool = true) {
        context = ASRRouteContext(
            manager: TimedItemsManager(items: items, text: text, language: language),
            aligner: nil,
            vad: nil,
            roles: testRoles(live: "qwen", batch: "nemotron", batchFamily: .nemotronTranscribe,
                             batchTimestampHead: nativeTimestamps),
            batchRetranscribeEnabled: true,
            loadAudio: { _ in Array(repeating: 0, count: 16_000) }
        )
    }

    /// Fields in order; a name may repeat, as `timestamp_granularities[]` does.
    func batch(_ fields: [(String, String)]) -> HTTPResponse {
        let boundary = "Boundary-\(UUID().uuidString)"
        var body = ""
        for (name, value) in fields {
            body += "--\(boundary)\r\nContent-Disposition: form-data; name=\"\(name)\"\r\n\r\n\(value)\r\n"
        }
        body += "--\(boundary)\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\n"
        body += "Content-Type: audio/wav\r\n\r\n\u{0}\r\n--\(boundary)--\r\n"
        return routeRequest(HTTPRequest(
            method: "POST", path: "/v1/audio/transcriptions",
            headers: ["content-type": "multipart/form-data; boundary=\(boundary)"], body: Data(body.utf8)
        ), context: context)
    }

    func batch(_ fields: [String: String]) -> HTTPResponse {
        batch(fields.sorted { $0.key < $1.key }.map { ($0.key, $0.value) })
    }

    func text(_ fields: [String: String]) -> String {
        String(decoding: batch(fields).body, as: UTF8.self)
    }

    func json(_ fields: [String: String]) throws -> [String: Any] {
        try #require(try JSONSerialization.jsonObject(with: batch(fields).body) as? [String: Any])
    }
}
