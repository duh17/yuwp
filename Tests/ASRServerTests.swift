import Foundation
import Testing
@testable import Yuwp
@testable import NativeASR

/// Integration tests for the native ASR server.
/// Uses public-domain test fixtures — no personal voice recordings.
///
/// Requires a server running on localhost:7936 (or port set via ASR_TEST_PORT env).
/// Start it with:
///   .build/arm64-apple-macosx/release/yuwp-asr serve --transport http --model <model-dir> --port 7936
///
/// Run with: ASR_TEST=1 swift test --filter "ASR Server"
@Suite("ASR Server", .tags(.integration),
       .enabled(if: ProcessInfo.processInfo.environment["ASR_TEST"] != nil,
               "Set ASR_TEST=1 with `yuwp-asr serve --transport http` running on :7936"))
struct ASRServerTests {
    let host: String
    let port: String
    let chunkBytes = 64_000  // 2s of 16kHz s16le mono (32000 samples × 2 bytes)

    var baseURL: String { "http://\(host):\(port)/v1/audio/transcriptions/stream" }
    var batchURL: String { "http://\(host):\(port)/v1/audio/transcriptions" }
    var infoURL: String { "http://\(host):\(port)/v1/info" }

    init() {
        self.host = ProcessInfo.processInfo.environment["ASR_TEST_HOST"] ?? "127.0.0.1"
        self.port = ProcessInfo.processInfo.environment["ASR_TEST_PORT"] ?? "7936"
    }

    // MARK: - Helpers

    private func fixtureURL(_ name: String) -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .appendingPathComponent("fixtures")
            .appendingPathComponent(name)
    }

    /// Load a WAV fixture and strip the 44-byte header to get raw s16le PCM.
    private func loadFixturePCM(_ name: String) throws -> Data {
        let wav = try Data(contentsOf: fixtureURL(name))
        return Data(wav.dropFirst(44))
    }

    private func loadFixtureData(_ name: String) throws -> Data {
        try Data(contentsOf: fixtureURL(name))
    }

    private func http(
        _ method: String,
        _ url: String,
        body: Data? = nil,
        headers: [String: String] = [:]
    ) async throws -> (Data, Int) {
        var req = URLRequest(url: URL(string: url)!)
        req.httpMethod = method
        req.timeoutInterval = 30
        req.httpBody = body
        for (key, value) in headers {
            req.setValue(value, forHTTPHeaderField: key)
        }
        let (data, response) = try await URLSession.shared.data(for: req)
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        return (data, status)
    }

    private func multipartBody(fileName: String, fileData: Data, responseFormat: String? = nil) -> (Data, String) {
        let boundary = "Boundary-\(UUID().uuidString)"
        var body = Data()

        func append(_ string: String) {
            body.append(Data(string.utf8))
        }

        append("--\(boundary)\r\n")
        append("Content-Disposition: form-data; name=\"file\"; filename=\"\(fileName)\"\r\n")
        append("Content-Type: audio/wav\r\n\r\n")
        body.append(fileData)
        append("\r\n")

        if let responseFormat {
            append("--\(boundary)\r\n")
            append("Content-Disposition: form-data; name=\"response_format\"\r\n\r\n")
            append("\(responseFormat)\r\n")
        }

        append("--\(boundary)--\r\n")
        return (body, "multipart/form-data; boundary=\(boundary)")
    }

    private func json(_ data: Data) -> [String: Any]? {
        try? JSONSerialization.jsonObject(with: data) as? [String: Any]
    }

    /// Create a session and stream a fixture through it, returning partials + final text.
    private func streamFixture(_ name: String) async throws -> StreamResult {
        let pcm = try loadFixturePCM(name)

        // Create session
        let (createData, createStatus) = try await http("POST", baseURL)
        #expect(createStatus == 200)
        let sid = json(createData)?["session_id"] as! String

        // Feed in 2s chunks
        var partials: [String] = []
        var offset = 0
        while offset < pcm.count {
            let end = min(offset + chunkBytes, pcm.count)
            let chunk = Data(pcm[offset..<end])
            offset = end

            let (feedData, feedStatus) = try await http("POST", "\(baseURL)/\(sid)", body: chunk)
            #expect(feedStatus == 200)
            if let text = json(feedData)?["text"] as? String {
                partials.append(text)
            }
        }

        // Stop session
        let (stopData, stopStatus) = try await http("DELETE", "\(baseURL)/\(sid)")
        #expect(stopStatus == 200)
        let finalText = json(stopData)?["text"] as? String ?? ""

        return StreamResult(partials: partials, final: finalText)
    }

    struct StreamResult {
        let partials: [String]
        let final: String
    }

    // MARK: - Server Info

    @Test func serverReportsReady() async throws {
        let (data, status) = try await http("GET", infoURL)
        #expect(status == 200)
        let info = json(data)
        #expect(info?["status"] as? String == "ready")
        #expect(info?["sample_rate"] as? Int == 16000)
    }

    // MARK: - Session Lifecycle

    @Test func createFeedStopWorks() async throws {
        // Create
        let (createData, createStatus) = try await http("POST", baseURL)
        #expect(createStatus == 200)
        let sid = json(createData)?["session_id"] as? String
        #expect(sid != nil)
        #expect(!sid!.isEmpty)

        // Feed 0.1s of silence
        let silence = Data(repeating: 0, count: 3200)
        let (_, feedStatus) = try await http("POST", "\(baseURL)/\(sid!)", body: silence)
        #expect(feedStatus == 200)

        // Stop
        let (stopData, stopStatus) = try await http("DELETE", "\(baseURL)/\(sid!)")
        #expect(stopStatus == 200)
        #expect(json(stopData)?["text"] is String)

        // Feed after stop → 404
        let (_, ghostStatus) = try await http("POST", "\(baseURL)/\(sid!)", body: silence)
        #expect(ghostStatus == 404)
    }

    @Test func feedRacingWithStopNeverTouchesFinalizedSession() async throws {
        let (createData, createStatus) = try await http("POST", baseURL)
        #expect(createStatus == 200)
        let sid = try #require(json(createData)?["session_id"] as? String)
        let speech = try loadFixturePCM("jfk.wav")
        let firstChunk = Data(speech.prefix(chunkBytes))

        async let feed = http("POST", "\(baseURL)/\(sid)", body: firstChunk)
        async let stop = http("DELETE", "\(baseURL)/\(sid)")
        let ((_, feedStatus), (stopData, stopStatus)) = try await (feed, stop)

        #expect(feedStatus == 200 || feedStatus == 404)
        #expect(stopStatus == 200)
        #expect(json(stopData)?["is_final"] as? Bool == true)

        let (_, lateFeedStatus) = try await http("POST", "\(baseURL)/\(sid)", body: firstChunk)
        let (_, secondStopStatus) = try await http("DELETE", "\(baseURL)/\(sid)")
        #expect(lateFeedStatus == 404)
        #expect(secondStopStatus == 404)
    }

    // MARK: - Transcription Quality

    @Test func jfkProducesProgressivePartials() async throws {
        let result = try await streamFixture("jfk.wav")

        // 11s of speech should produce multiple non-empty partials
        let nonEmpty = result.partials.filter { !$0.isEmpty }
        #expect(nonEmpty.count >= 2,
                Comment(rawValue: "Expected 2+ non-empty partials for 11s, got \(nonEmpty.count)"))

        // Text should accumulate (later partials ≥ earlier ones)
        if nonEmpty.count >= 2 {
            #expect(nonEmpty.last!.count >= nonEmpty.first!.count,
                    Comment(rawValue: "Expected growing partials"))
        }

        // Final text should contain known JFK inaugural address content
        let lower = result.final.lowercased()
        #expect(lower.contains("country") || lower.contains("fellow") || lower.contains("ask"),
                Comment(rawValue: "Expected JFK content, got: \(result.final)"))
    }

    @Test func silenceProducesMinimalText() async throws {
        let result = try await streamFixture("silence.wav")
        #expect(result.final.isEmpty,
                Comment(rawValue: "Silence produced text: '\(result.final)'"))
    }

    @Test func batchEndpointAcceptsMultipartUpload() async throws {
        let wav = try loadFixtureData("jfk.wav")
        let (body, contentType) = multipartBody(fileName: "jfk.wav", fileData: wav)
        let (data, status) = try await http("POST", batchURL, body: body, headers: ["Content-Type": contentType])
        #expect(status == 200)
        let text = json(data)?["text"] as? String ?? ""
        let lower = text.lowercased()
        #expect(lower.contains("country") || lower.contains("fellow") || lower.contains("ask"),
                Comment(rawValue: "Expected JFK content, got: \(text)"))
    }

    @Test func batchEndpointSupportsTextResponseFormat() async throws {
        let wav = try loadFixtureData("jfk.wav")
        let (body, contentType) = multipartBody(fileName: "jfk.wav", fileData: wav, responseFormat: "text")
        let (data, status) = try await http("POST", batchURL, body: body, headers: ["Content-Type": contentType])
        #expect(status == 200)
        let text = String(data: data, encoding: .utf8) ?? ""
        let lower = text.lowercased()
        #expect(lower.contains("country") || lower.contains("fellow") || lower.contains("ask"),
                Comment(rawValue: "Expected plain-text JFK content, got: \(text)"))
    }

    @Test func chineseFixtureProducesText() async throws {
        let result = try await streamFixture("asr_zh.wav")
        #expect(!result.final.isEmpty,
                Comment(rawValue: "Expected non-empty Chinese transcript"))
        let hasHan = result.final.unicodeScalars.contains { scalar in
            (0x4E00...0x9FFF).contains(scalar.value)
        }
        #expect(hasHan,
                Comment(rawValue: "Expected Han characters in transcript, got: \(result.final)"))
    }

    // MARK: - Concurrent Sessions

    @Test func concurrentSessionsAreIsolated() async throws {
        let jfk = try loadFixturePCM("jfk.wav")
        let silence = try loadFixturePCM("silence.wav")

        // Create two sessions
        let (createA, _) = try await http("POST", baseURL)
        let (createB, _) = try await http("POST", baseURL)
        let sidA = json(createA)?["session_id"] as! String
        let sidB = json(createB)?["session_id"] as! String

        // Interleave feeds — one chunk of each per round
        var offsetA = 0, offsetB = 0
        while offsetA < jfk.count || offsetB < silence.count {
            if offsetA < jfk.count {
                let end = min(offsetA + chunkBytes, jfk.count)
                let (_, s) = try await http("POST", "\(baseURL)/\(sidA)", body: Data(jfk[offsetA..<end]))
                #expect(s == 200)
                offsetA = end
            }
            if offsetB < silence.count {
                let end = min(offsetB + chunkBytes, silence.count)
                let (_, s) = try await http("POST", "\(baseURL)/\(sidB)", body: Data(silence[offsetB..<end]))
                #expect(s == 200)
                offsetB = end
            }
        }

        // Stop both
        let (stopA, _) = try await http("DELETE", "\(baseURL)/\(sidA)")
        let (stopB, _) = try await http("DELETE", "\(baseURL)/\(sidB)")
        let textA = json(stopA)?["text"] as? String ?? ""
        let textB = json(stopB)?["text"] as? String ?? ""

        // JFK should have real content, silence should be empty/minimal
        #expect(textA.count > textB.count,
                Comment(rawValue: "JFK (\(textA.count) chars) should have more text than silence (\(textB.count) chars)"))
        #expect(textA.lowercased().contains("country") || textA.lowercased().contains("fellow"),
                Comment(rawValue: "JFK session should contain expected keywords, got: \(textA)"))
    }

    // MARK: - Error Handling

    @Test func returnsProperErrorCodes() async throws {
        // Unknown session → 404
        let (_, notFound) = try await http("POST", "\(baseURL)/nonexistent", body: Data())
        #expect(notFound == 404)

        // Wrong method on /v1/info → 405
        let (_, methodInfo) = try await http("POST", infoURL)
        #expect(methodInfo == 405)

        // Wrong method on batch endpoint → 405
        let (_, methodBatch) = try await http("GET", batchURL)
        #expect(methodBatch == 405)

        // Wrong method on session → 405
        let (createData, _) = try await http("POST", baseURL)
        let sid = json(createData)?["session_id"] as! String
        let (_, methodSession) = try await http("PUT", "\(baseURL)/\(sid)")
        #expect(methodSession == 405)
        _ = try await http("DELETE", "\(baseURL)/\(sid)")  // cleanup
    }

    @Test func deleteNonexistentSession() async throws {
        let (_, status) = try await http("DELETE", "\(baseURL)/doesnotexist")
        #expect(status == 404)
    }

    // MARK: - Segment Commit
    //
    // The streaming session uses pause-triggered batch retranscribe to "commit"
    // a segment: after enough consecutive silent chunks, the active segment is
    // batch-retranscribed and frozen into a committed prefix that will never be
    // rewritten by later partials. These tests verify the contract:
    //
    //   1. Speech + ≥4s silence triggers a commit (response carries `update_kind=segment_commit`)
    //   2. Once committed, the prefix appears in every subsequent partial unchanged
    //   3. After a commit, new speech is appended (committedText + " " + activeText)
    //   4. Stop only finalizes the active segment — committed prefix is preserved verbatim

    /// 8s of zeroed s16le PCM. We use 4 chunks (not 2) so the test is robust
    /// against misalignment with the speech audio: even if the first silent
    /// chunk is "mixed" (last bit of speech + first bit of silence and
    /// classified as speech by RMS), we still get 3 fully silent chunks
    /// — well past the pauseChunks=2 commit threshold.
    private var silenceBufferBytes: Data { Data(repeating: 0, count: chunkBytes * 4) }

    /// Stream a sequence of audio buffers as 2s chunks. Returns every feed
    /// response plus the final response from stop.
    private func streamComposite(_ buffers: [Data]) async throws -> CompositeResult {
        var pcm = Data()
        for b in buffers { pcm.append(b) }

        let (createData, createStatus) = try await http("POST", baseURL)
        #expect(createStatus == 200)
        let sid = json(createData)?["session_id"] as! String

        var feeds: [FeedResponse] = []
        var offset = 0
        while offset < pcm.count {
            let end = min(offset + chunkBytes, pcm.count)
            let chunk = Data(pcm[offset..<end])
            offset = end
            let (feedData, feedStatus) = try await http("POST", "\(baseURL)/\(sid)", body: chunk)
            #expect(feedStatus == 200)
            let payload = json(feedData) ?? [:]
            let text = payload["text"] as? String ?? ""
            let bc = payload["batch_corrected"] as? Bool ?? false
            let kind = payload["update_kind"] as? String ?? (bc ? "segment_commit" : "partial")
            let committedText = payload["committed_text"] as? String ?? ""
            let activeText = payload["active_text"] as? String ?? ""
            feeds.append(FeedResponse(text: text, updateKind: kind, batchCorrected: bc, committedText: committedText, activeText: activeText))
        }

        let (stopData, stopStatus) = try await http("DELETE", "\(baseURL)/\(sid)")
        #expect(stopStatus == 200)
        let finalPayload = json(stopData) ?? [:]
        let finalText = finalPayload["text"] as? String ?? ""
        let finalKind = finalPayload["update_kind"] as? String ?? "final"
        let finalCommittedText = finalPayload["committed_text"] as? String ?? finalText
        let finalActiveText = finalPayload["active_text"] as? String ?? ""
        return CompositeResult(
            feeds: feeds,
            final: FeedResponse(
                text: finalText,
                updateKind: finalKind,
                batchCorrected: false,
                committedText: finalCommittedText,
                activeText: finalActiveText
            )
        )
    }

    struct FeedResponse {
        let text: String
        let updateKind: String
        let batchCorrected: Bool
        let committedText: String
        let activeText: String
    }

    struct CompositeResult {
        let feeds: [FeedResponse]
        let final: FeedResponse

        var firstCommitFeedIndex: Int? {
            feeds.firstIndex(where: { $0.updateKind == "segment_commit" })
        }
    }

    /// Long silence after speech triggers a segment commit, signaled by
    /// `update_kind: segment_commit` in the feed response.
    @Test func pauseAfterSpeechTriggersSegmentCommit() async throws {
        let jfk = try loadFixturePCM("jfk.wav")
        let result = try await streamComposite([jfk, silenceBufferBytes])

        let commitIdx = result.firstCommitFeedIndex
        #expect(commitIdx != nil,
                Comment(rawValue: "Expected at least one feed with update_kind=segment_commit after silence, got: \(result.feeds.map { $0.updateKind })"))

        // Committed text should contain JFK content
        if let idx = commitIdx {
            let committedText = result.feeds[idx].text
            #expect(result.feeds[idx].updateKind == "segment_commit")
            #expect(result.feeds[idx].committedText == committedText)
            #expect(result.feeds[idx].activeText.isEmpty)
            let lower = committedText.lowercased()
            #expect(lower.contains("country") || lower.contains("fellow") || lower.contains("ask"),
                    Comment(rawValue: "Committed segment should contain JFK content, got: \(committedText)"))
        }
    }

    // MARK: - Endpointing

    /// Live Voice feeds ~200 ms chunks with `endpointing_ms`. Each utterance
    /// gets exactly one `speech_final` after its speech, never while speaking,
    /// and that response's text already covers the utterance. JFK pauses for
    /// over a second mid-sentence, so each fixture pass may end several times.
    @Test func endpointingMarksEachUtteranceEndOnce() async throws {
        let (infoData, _) = try await http("GET", infoURL)
        try #require(json(infoData)?["vad"] as? Bool == true, "server must run with live VAD")

        let speech = try loadFixturePCM("jfk.wav")
        let pause = Data(repeating: 0, count: 32_000 * 2) // 2 s
        var pcm = speech
        pcm.append(pause)
        pcm.append(speech)
        pcm.append(pause)

        let body = try JSONSerialization.data(withJSONObject: ["stream_config": ["endpointing_ms": 700]])
        let (createData, createStatus) = try await http(
            "POST", baseURL, body: body, headers: ["content-type": "application/json"]
        )
        #expect(createStatus == 200)
        let created = try #require(json(createData))
        #expect(created["endpointing_applied"] as? Bool == true)
        let sid = try #require(created["session_id"] as? String)

        let feedBytes = 6_400 // 200 ms
        let firstPauseEnd = speech.count + pause.count
        var finals: [(offset: Int, text: String, active: Bool)] = []
        var sawSpeechActive = false
        var speechSinceFinal = false
        var offset = 0
        while offset < pcm.count {
            let end = min(offset + feedBytes, pcm.count)
            let (data, status) = try await http("POST", "\(baseURL)/\(sid)", body: Data(pcm[offset..<end]))
            offset = end
            #expect(status == 200)
            let payload = try #require(json(data))
            let active = try #require(payload["speech_active"] as? Bool)
            sawSpeechActive = sawSpeechActive || active
            speechSinceFinal = speechSinceFinal || active
            if try #require(payload["speech_final"] as? Bool) {
                #expect(speechSinceFinal, "speech_final repeated without new speech")
                speechSinceFinal = false
                finals.append((end, payload["text"] as? String ?? "", active))
                #expect((payload["trailing_silence_ms"] as? Int ?? 0) >= 700)
            }
        }
        _ = try await http("DELETE", "\(baseURL)/\(sid)")

        #expect(sawSpeechActive)
        #expect(finals.allSatisfy { !$0.active })
        // The 2 s pause after the first pass ends it, with its full text already present.
        let firstPassEnd = finals.first { $0.offset > speech.count && $0.offset <= firstPauseEnd }
        #expect(
            firstPassEnd?.text.lowercased().hasSuffix("what you can do for your country.") == true,
            Comment(rawValue: "speech_final offsets: \(finals.map(\.offset)); first pass end: \(String(describing: firstPassEnd))")
        )
        #expect(finals.last.map { $0.offset > firstPauseEnd + speech.count } == true)
    }

    @Test func streamsWithoutEndpointingOmitSpeechState() async throws {
        let (createData, _) = try await http("POST", baseURL)
        let created = try #require(json(createData))
        #expect(created["endpointing_applied"] as? Bool == false)
        let sid = try #require(created["session_id"] as? String)
        let (data, _) = try await http("POST", "\(baseURL)/\(sid)", body: Data(repeating: 0, count: 6_400))
        let payload = try #require(json(data))
        #expect(payload["speech_active"] == nil)
        #expect(payload["speech_final"] == nil)
        _ = try await http("DELETE", "\(baseURL)/\(sid)")
    }

    /// Once committed, the prefix appears in every subsequent partial unchanged.
    @Test func committedPrefixIsImmutable() async throws {
        let jfk = try loadFixturePCM("jfk.wav")
        // jfk → 4s silence → jfk again → 4s silence
        let result = try await streamComposite([jfk, silenceBufferBytes, jfk, silenceBufferBytes])

        guard let firstCommit = result.firstCommitFeedIndex else {
            Issue.record("Expected at least one segment commit")
            return
        }
        let committedPrefix = result.feeds[firstCommit].text
        #expect(!committedPrefix.isEmpty,
                Comment(rawValue: "First committed segment should not be empty"))

        // Every feed AFTER the first commit must start with the committed prefix.
        // This is the immutability contract.
        for i in (firstCommit + 1)..<result.feeds.count {
            let later = result.feeds[i].text
            #expect(later.hasPrefix(committedPrefix),
                    Comment(rawValue: "Feed[\(i)] should start with committed prefix.\n  prefix: \(committedPrefix)\n  later:  \(later)"))
        }
        // Final text must also preserve the committed prefix
        #expect(result.final.text.hasPrefix(committedPrefix),
                Comment(rawValue: "Final text should start with committed prefix.\n  prefix: \(committedPrefix)\n  final:  \(result.final.text)"))
        #expect(result.final.updateKind == "final")
    }

    /// After a commit, new speech is appended to the committed text rather than
    /// replacing it. The final text should contain JFK content twice (once
    /// committed, once from the second active segment).
    @Test func newSpeechAppendsAfterCommit() async throws {
        let jfk = try loadFixturePCM("jfk.wav")
        let result = try await streamComposite([jfk, silenceBufferBytes, jfk])

        // Final text should be longer than a single JFK transcript — it
        // contains the committed first JFK + the second JFK (committed at stop)
        let singleResult = try await streamFixture("jfk.wav")
        let singleLen = singleResult.final.count

        #expect(result.final.text.count > singleLen,
                Comment(rawValue: "Final text after two JFK segments should be longer than one. single=\(singleLen) double=\(result.final.text.count)"))

        // Should contain JFK content (basic sanity)
        let lower = result.final.text.lowercased()
        #expect(lower.contains("country") || lower.contains("fellow"),
                Comment(rawValue: "Expected JFK content in composite result, got: \(result.final.text)"))
    }

    /// If the user stops with a very short trailing silence (no new speech
    /// after the last commit), the final text should equal the committed
    /// prefix — no hallucinated content from batching silence.
    @Test func stopAfterCommitDoesntRewriteCommittedText() async throws {
        let jfk = try loadFixturePCM("jfk.wav")
        // jfk → 8s silence (commits) → 2s more silence → stop
        let extraSilence = Data(repeating: 0, count: chunkBytes)  // 2s
        let result = try await streamComposite([jfk, silenceBufferBytes, extraSilence])

        guard let commitIdx = result.firstCommitFeedIndex else {
            Issue.record("Expected segment commit during silence")
            return
        }
        let committedText = result.feeds[commitIdx].text

        // Final text should equal the committed text — the trailing silence
        // adds nothing and must not corrupt the committed prefix
        #expect(result.final.text == committedText,
                Comment(rawValue: "Final text should equal committed text after pure-silence trailing segment.\n  committed: \(committedText)\n  final:     \(result.final.text)"))
        #expect(result.final.activeText.isEmpty)
    }

    /// Multiple commits chain correctly. Three JFK segments separated by
    /// silences should produce at least two `segment_commit` feeds
    /// during streaming (one per inter-segment pause), and the final text
    /// should be ~3× a single JFK transcript length.
    @Test func multipleCommitsChainCorrectly() async throws {
        let jfk = try loadFixturePCM("jfk.wav")
        let single = try await streamFixture("jfk.wav")
        let singleLen = single.final.count

        // jfk → silence → jfk → silence → jfk → stop
        let result = try await streamComposite([
            jfk, silenceBufferBytes,
            jfk, silenceBufferBytes,
            jfk,
        ])

        // Count the number of commit events during streaming. We expect 2
        // (after the first and second silences). The third jfk is committed
        // implicitly on stop via finalize().
        let commitCount = result.feeds.filter { $0.updateKind == "segment_commit" }.count
        #expect(commitCount >= 2,
                Comment(rawValue: "Expected at least 2 streaming commits for three segments with two silences, got \(commitCount). feeds: \(result.feeds.map { $0.updateKind })"))

        // Final text should be substantially longer than a single JFK —
        // close to 3× (with some tolerance for segment boundary whitespace)
        #expect(result.final.text.count >= Int(Double(singleLen) * 2.5),
                Comment(rawValue: "Final text should be ~3× single JFK length. single=\(singleLen) triple=\(result.final.text.count)"))

        // Every commit event during streaming must produce a text that the
        // final still starts with — i.e., no commit was ever rewritten
        for (idx, feed) in result.feeds.enumerated() where feed.updateKind == "segment_commit" {
            #expect(result.final.text.hasPrefix(feed.text),
                    Comment(rawValue: "Commit[\(idx)] prefix not preserved in final.\n  commit: \(feed.text)\n  final:  \(result.final.text)"))
        }
    }

    /// After a commit, streaming is fully functional in the new segment —
    /// not just passively waiting for another pause. Feed jfk, let it commit,
    /// then feed jfk again and verify the SECOND jfk's content also appears
    /// in the final text. Guards against regressions where `resetActiveSegment`
    /// breaks the encoder/KV cache in a way that degrades subsequent segments.
    @Test func secondSegmentIsFullyTranscribedAfterCommit() async throws {
        let jfk = try loadFixturePCM("jfk.wav")
        let single = try await streamFixture("jfk.wav")
        let singleLen = single.final.count

        // jfk → silence (commits first jfk) → jfk → stop (commits second jfk)
        let result = try await streamComposite([jfk, silenceBufferBytes, jfk])

        // Final text should contain roughly double the single-jfk content.
        // If the second segment was broken (e.g., encoder cache regression),
        // final would be approximately singleLen.
        #expect(result.final.text.count >= Int(Double(singleLen) * 1.8),
                Comment(rawValue: "Second segment should contribute ~equal content to first. single=\(singleLen) final=\(result.final.text.count)\n  final: \(result.final.text)"))

        // Final should contain JFK keyword content
        let lower = result.final.text.lowercased()
        let keywordCount = ["country", "fellow", "ask"].reduce(0) { acc, kw in
            // Count occurrences of each keyword
            acc + lower.components(separatedBy: kw).count - 1
        }
        #expect(keywordCount >= 2,
                Comment(rawValue: "Expected at least 2 JFK keyword occurrences across two segments, got \(keywordCount). final: \(result.final.text)"))
    }

    /// If the active segment has audio but not enough to batch (<1s), the
    /// committed prefix must still be preserved exactly. Covers the branch
    /// where `finalize()` skips batch due to the audioBuffer length guard.
    @Test func shortActiveSegmentPreservesCommittedPrefix() async throws {
        let jfk = try loadFixturePCM("jfk.wav")
        // jfk → silence (commits) → 0.5s of jfk start (< 1s, can't batch) → stop
        // 0.5s = 16000 bytes of s16le PCM
        let shortAudio = Data(jfk.prefix(16000))
        let result = try await streamComposite([jfk, silenceBufferBytes, shortAudio])

        guard let commitIdx = result.firstCommitFeedIndex else {
            Issue.record("Expected segment commit during silence")
            return
        }
        let committedText = result.feeds[commitIdx].text

        // Final must start with the committed prefix verbatim. The short
        // active segment may or may not add a few characters via streaming
        // fallback — what matters is the committed text is not corrupted.
        #expect(result.final.text.hasPrefix(committedText),
                Comment(rawValue: "Committed prefix must be preserved when active segment is too short to batch.\n  committed: \(committedText)\n  final:     \(result.final.text)"))
    }
}

// MARK: - StreamingSession unit tests (no server)

@Suite("StreamingSession helpers")
struct StreamingSessionUnitTests {
    @Test func pauseAndFinalCorrectionUseTheSameVocabularyHintsAsLivePrefill() {
        let hints = ["Yuwp", "file name.swift"]
        let context = StreamingSession.sessionASRContext(language: "English", vocabularyHints: hints)
        let empty = StreamingSession.sessionASRContext(language: nil, vocabularyHints: [])

        #expect(context.language == "English")
        #expect(context.vocabularyHints == hints)
        #expect(
            Qwen3ASRTokenizer.vocabularySystemMessage(from: context.vocabularyHints)
                == "Vocabulary: Yuwp, file name.swift"
        )
        #expect(empty.vocabularyHints.isEmpty)
        #expect(Qwen3ASRTokenizer.vocabularySystemMessage(from: empty.vocabularyHints) == nil)
    }

    @Test func reflectPaddingIndicesMatchNumPySemantics() {
        #expect(reflectPadIndices(length: 4, padding: 2) == [2, 1, 0, 1, 2, 3, 2, 1])
        #expect(reflectPadIndices(length: 4, padding: 8) == [
            2, 1, 0, 1, 2, 3, 2, 1,
            0, 1, 2, 3,
            2, 1, 0, 1, 2, 3, 2, 1,
        ])
        #expect(reflectPadIndices(length: 1, padding: 4) == Array(repeating: 0, count: 9))
        #expect(reflectPadIndices(length: 5, padding: 0) == [0, 1, 2, 3, 4])
    }

    @Test func structuralReuseDropsAudioTokensOnlyAfterActualEviction() {
        #expect(StreamingSession.estimateReuseLength(
            hasPreviousPrefill: false,
            encoderCacheOriginChanged: false,
            previousCachedEncoderTokenCount: 40,
            prefillLength: 80,
            headerLength: Qwen3ASRTokenizer.emptySystemAudioPadStartIndex
        ) == 0)
        #expect(StreamingSession.estimateReuseLength(
            hasPreviousPrefill: true,
            encoderCacheOriginChanged: false,
            previousCachedEncoderTokenCount: 40,
            prefillLength: 80,
            headerLength: Qwen3ASRTokenizer.emptySystemAudioPadStartIndex
        ) == 49)
        #expect(StreamingSession.estimateReuseLength(
            hasPreviousPrefill: true,
            encoderCacheOriginChanged: true,
            previousCachedEncoderTokenCount: 40,
            prefillLength: 80,
            headerLength: Qwen3ASRTokenizer.emptySystemAudioPadStartIndex
        ) == 9)
        #expect(StreamingSession.estimateReuseLength(
            hasPreviousPrefill: true,
            encoderCacheOriginChanged: false,
            previousCachedEncoderTokenCount: 40,
            prefillLength: 20,
            headerLength: Qwen3ASRTokenizer.emptySystemAudioPadStartIndex
        ) == 20)
    }

    @Test func structuralReuseFollowsActualPromptHeaderLength() {
        #expect(StreamingSession.estimateReuseLength(
            hasPreviousPrefill: true,
            encoderCacheOriginChanged: true,
            previousCachedEncoderTokenCount: 40,
            prefillLength: 80,
            headerLength: 15
        ) == 15)
        #expect(StreamingSession.estimateReuseLength(
            hasPreviousPrefill: true,
            encoderCacheOriginChanged: false,
            previousCachedEncoderTokenCount: 40,
            prefillLength: 80,
            headerLength: 15
        ) == 55)
        #expect(StreamingSession.estimateReuseLength(
            hasPreviousPrefill: true,
            encoderCacheOriginChanged: false,
            previousCachedEncoderTokenCount: 40,
            prefillLength: 20,
            headerLength: 15
        ) == 20)
    }

    @Test func encoderWindowEvictionStartsOnlyAboveCapacity() {
        #expect(StreamingSession.encoderWindowEvictionCount(cachedWindowCount: 3, maximum: 4) == 0)
        #expect(StreamingSession.encoderWindowEvictionCount(cachedWindowCount: 4, maximum: 4) == 0)
        #expect(StreamingSession.encoderWindowEvictionCount(cachedWindowCount: 5, maximum: 4) == 1)
        #expect(StreamingSession.encoderWindowEvictionCount(cachedWindowCount: 7, maximum: 4) == 3)
    }

    /// `appendSegment` is a static helper that joins committed and active text
    /// with a single space, handling empties without producing double-spaces.
    @Test func appendSegmentJoinsCleanly() {
        // Empty committed → returns trimmed segment
        #expect(StreamingSession.appendSegment("", "hello") == "hello")
        #expect(StreamingSession.appendSegment("", "  hello  ") == "hello")

        // Empty segment → returns committed unchanged
        #expect(StreamingSession.appendSegment("hello", "") == "hello")
        #expect(StreamingSession.appendSegment("hello", "   ") == "hello")

        // Both non-empty → single space join
        #expect(StreamingSession.appendSegment("hello", "world") == "hello world")
        #expect(StreamingSession.appendSegment("first segment.", "second one.") == "first segment. second one.")

        // Trims segment whitespace before joining
        #expect(StreamingSession.appendSegment("a", "  b  ") == "a b")

        // Both empty
        #expect(StreamingSession.appendSegment("", "") == "")
    }

    @Test func liveBatchRefreshPolicyRequiresSpeechAndNoGrowth() {
        let policy = LiveBatchRefreshPolicy.default
        let enoughAudio = ASRAudio.sampleRate * 4

        #expect(!policy.shouldAttempt(
            batchRetranscribeEnabled: true,
            textChanged: true,
            hasSpeech: true,
            speechActive: true,
            consecutiveNoGrowthChunks: 1,
            activeAudioSampleCount: enoughAudio,
            chunksSinceLastAttempt: 10
        ))
        #expect(!policy.shouldAttempt(
            batchRetranscribeEnabled: true,
            textChanged: false,
            hasSpeech: true,
            speechActive: false,
            consecutiveNoGrowthChunks: 1,
            activeAudioSampleCount: enoughAudio,
            chunksSinceLastAttempt: 10
        ))
    }

    @Test func liveBatchRefreshPolicyBoundsAudioAndRetryFrequency() {
        let policy = LiveBatchRefreshPolicy.default

        #expect(policy.shouldAttempt(
            batchRetranscribeEnabled: true,
            textChanged: false,
            hasSpeech: true,
            speechActive: true,
            consecutiveNoGrowthChunks: 1,
            activeAudioSampleCount: ASRAudio.sampleRate * 2,
            chunksSinceLastAttempt: 2
        ))
        #expect(!policy.shouldAttempt(
            batchRetranscribeEnabled: true,
            textChanged: false,
            hasSpeech: true,
            speechActive: true,
            consecutiveNoGrowthChunks: 1,
            activeAudioSampleCount: ASRAudio.sampleRate * 12 + 1,
            chunksSinceLastAttempt: 2
        ))
        #expect(!policy.shouldAttempt(
            batchRetranscribeEnabled: true,
            textChanged: false,
            hasSpeech: true,
            speechActive: true,
            consecutiveNoGrowthChunks: 1,
            activeAudioSampleCount: ASRAudio.sampleRate * 4,
            chunksSinceLastAttempt: 1
        ))
    }

    @Test func stopBatchStrategyDefaultsToTrailingSegmentOnly() {
        let strategy = StreamingSession.stopBatchStrategy(
            config: StreamConfig(),
            sessionAudioSampleCount: ASRAudio.sampleRate * 6,
            activeAudioSampleCount: ASRAudio.sampleRate * 2,
            activeSpeechEvidence: SpeechEvidence(vadSpeechDurationSec: SpeechEvidence.minimumVADSpeechDurationSec)
        )

        #expect(strategy == .activeSegmentOnly)
    }

    @Test func stopBatchStrategySkipsSilentTrailingSegmentAfterCommit() {
        let strategy = StreamingSession.stopBatchStrategy(
            config: StreamConfig(),
            sessionAudioSampleCount: ASRAudio.sampleRate * 8,
            activeAudioSampleCount: ASRAudio.sampleRate * 2
        )

        #expect(strategy == .none)
    }

    @Test func stopBatchStrategySkipsFirstSegmentWithoutSpeechEvidence() {
        let strategy = StreamingSession.stopBatchStrategy(
            config: StreamConfig(),
            sessionAudioSampleCount: ASRAudio.sampleRate * 2,
            activeAudioSampleCount: ASRAudio.sampleRate * 2
        )

        #expect(strategy == .none)
    }

    @Test func stopBatchStrategySkipsSilentFirstSegmentWithSpeechHints() {
        let strategy = StreamingSession.stopBatchStrategy(
            config: StreamConfig(),
            sessionAudioSampleCount: ASRAudio.sampleRate * 2,
            activeAudioSampleCount: 0,
            activeSpeechEvidence: SpeechEvidence(hasSpeechActivityHints: true)
        )

        #expect(strategy == .none)
    }

    @Test func stopBatchStrategyAllowsVADDetectedFirstSegment() {
        let strategy = StreamingSession.stopBatchStrategy(
            config: StreamConfig(),
            sessionAudioSampleCount: ASRAudio.sampleRate * 2,
            activeAudioSampleCount: ASRAudio.sampleRate * 2,
            activeSpeechEvidence: SpeechEvidence(
                hasSpeechActivityHints: true,
                vadSpeechDurationSec: SpeechEvidence.minimumVADSpeechDurationSec
            )
        )

        #expect(strategy == .activeSegmentOnly)
    }

    @Test func stopBatchStrategyAllowsEnergyDetectedFirstSegment() {
        let strategy = StreamingSession.stopBatchStrategy(
            config: StreamConfig(),
            sessionAudioSampleCount: ASRAudio.sampleRate * 2,
            activeAudioSampleCount: ASRAudio.sampleRate * 2,
            activeSpeechEvidence: SpeechEvidence(
                energySpeechDurationSec: SpeechEvidence.minimumEnergySpeechDurationSec,
                peakAmplitude: SpeechEvidence.minimumPeakAmplitude
            )
        )

        #expect(strategy == .activeSegmentOnly)
    }

    @Test func stopBatchStrategyAllowsFirstSegmentBatchRecoveryWhenVADMissesSoftSpeech() {
        let strategy = StreamingSession.stopBatchStrategy(
            config: StreamConfig(),
            sessionAudioSampleCount: ASRAudio.sampleRate * 2,
            activeAudioSampleCount: ASRAudio.sampleRate * 2,
            activeSpeechEvidence: SpeechEvidence(
                hasSpeechActivityHints: true,
                energySpeechDurationSec: SpeechEvidence.minimumEnergySpeechDurationSec,
                peakAmplitude: SpeechEvidence.minimumPeakAmplitude
            )
        )

        #expect(strategy == .activeSegmentOnly)
    }

    @Test func stopBatchStrategyKeepsEnergyOnlyRecoveryFirstSegmentOnly() {
        let strategy = StreamingSession.stopBatchStrategy(
            config: StreamConfig(),
            sessionAudioSampleCount: ASRAudio.sampleRate * 5,
            activeAudioSampleCount: ASRAudio.sampleRate * 2,
            activeSpeechEvidence: SpeechEvidence(
                hasSpeechActivityHints: true,
                energySpeechDurationSec: SpeechEvidence.minimumEnergySpeechDurationSec,
                peakAmplitude: SpeechEvidence.minimumPeakAmplitude
            )
        )

        #expect(strategy == .none)
    }

    @Test func stopBatchStrategySkipsLowEnergyNoise() {
        let strategy = StreamingSession.stopBatchStrategy(
            config: StreamConfig(),
            sessionAudioSampleCount: ASRAudio.sampleRate * 2,
            activeAudioSampleCount: ASRAudio.sampleRate * 2,
            activeSpeechEvidence: SpeechEvidence(
                energySpeechDurationSec: SpeechEvidence.minimumEnergySpeechDurationSec,
                peakAmplitude: SpeechEvidence.minimumPeakAmplitude * 0.5
            )
        )

        #expect(strategy == .none)
    }

    @Test func stopBatchStrategyUsesSessionContextForShortTrailingSpeech() {
        let strategy = StreamingSession.stopBatchStrategy(
            config: StreamConfig(),
            sessionAudioSampleCount: ASRAudio.sampleRate * 5,
            activeAudioSampleCount: ASRAudio.sampleRate / 2,
            activeSpeechEvidence: SpeechEvidence(vadSpeechDurationSec: SpeechEvidence.minimumVADSpeechDurationSec)
        )

        #expect(strategy == .activeSegmentOnly)
    }

    @Test func stopBatchStrategyCanOptIntoFullSessionRetranscribe() {
        let strategy = StreamingSession.stopBatchStrategy(
            config: StreamConfig(finalizationPass: .fullSessionRetranscribe),
            sessionAudioSampleCount: ASRAudio.sampleRate * 5,
            activeAudioSampleCount: ASRAudio.sampleRate / 2
        )

        #expect(strategy == .fullSession)
    }

    @Test func speechEvidenceAccumulatesVADAndEnergySeparately() {
        var vadEvidence = SpeechEvidence()
        vadEvidence.ingest(
            stats: AudioEnergyStats(rms: 0, peakAmplitude: 0, durationSec: 0.2),
            speechHint: SpeechActivityHint(hasSpeech: true, speechDurationSec: SpeechEvidence.minimumVADSpeechDurationSec)
        )

        var energyEvidence = SpeechEvidence()
        energyEvidence.ingest(
            stats: AudioEnergyStats(
                rms: SpeechEvidence.energySpeechRMS,
                peakAmplitude: SpeechEvidence.minimumPeakAmplitude,
                durationSec: SpeechEvidence.minimumEnergySpeechDurationSec,
                speechLikeDurationSec: SpeechEvidence.minimumEnergySpeechDurationSec
            ),
            speechHint: nil
        )

        #expect(vadEvidence.hasEnoughSpeech)
        #expect(energyEvidence.hasEnoughSpeech)
    }

    @Test func speechEvidenceOnlyCreditsSpeechLikeWindowsForEnergy() {
        let chunkSamples = Int(1.75 * Double(ASRAudio.sampleRate))
        let burstSamples = SpeechEvidence.energyWindowSamples * 2
        var audio = Array(repeating: Float.zero, count: chunkSamples)
        for index in 0..<burstSamples {
            audio[index] = SpeechEvidence.minimumPeakAmplitude * 2
        }

        let stats = StreamingSession.computeAudioStats(audio)
        #expect(stats.durationSec > SpeechEvidence.minimumEnergySpeechDurationSec)
        #expect(stats.speechLikeDurationSec < SpeechEvidence.minimumEnergySpeechDurationSec)

        var evidence = SpeechEvidence()
        evidence.ingest(stats: stats, speechHint: nil)

        #expect(evidence.energySpeechDurationSec == stats.speechLikeDurationSec)
        #expect(!evidence.hasEnoughSpeech)
    }

    @Test func speechEvidenceRejectsSilenceAndLowNoise() {
        var silence = SpeechEvidence()
        silence.ingest(
            stats: AudioEnergyStats(rms: 0, peakAmplitude: 0, durationSec: 2),
            speechHint: SpeechActivityHint(hasSpeech: false, speechDurationSec: 0)
        )

        var lowNoise = SpeechEvidence()
        lowNoise.ingest(
            stats: AudioEnergyStats(
                rms: SpeechEvidence.energySpeechRMS * 0.5,
                peakAmplitude: SpeechEvidence.minimumPeakAmplitude * 0.5,
                durationSec: 2,
                speechLikeDurationSec: 0
            ),
            speechHint: nil
        )

        #expect(!silence.hasEnoughSpeech)
        #expect(!lowNoise.hasEnoughSpeech)
    }

    @Test func speechEvidenceTrustsNegativeVADOverEnergy() {
        var evidence = SpeechEvidence()
        evidence.ingest(
            stats: AudioEnergyStats(
                rms: SpeechEvidence.energySpeechRMS * 2,
                peakAmplitude: SpeechEvidence.minimumPeakAmplitude * 2,
                durationSec: SpeechEvidence.minimumEnergySpeechDurationSec,
                speechLikeDurationSec: SpeechEvidence.minimumEnergySpeechDurationSec
            ),
            speechHint: SpeechActivityHint(hasSpeech: false, speechDurationSec: 0)
        )

        #expect(!evidence.hasEnoughSpeech)
    }

    @Test func activeTextFallbackRequiresSpeechEvidenceWhenBatchingEnabled() {
        #expect(!StreamingSession.shouldAppendActiveTextFallback(
            config: StreamConfig(),
            activeText: "Okay.",
            activeSpeechEvidence: SpeechEvidence()
        ))
        #expect(StreamingSession.shouldAppendActiveTextFallback(
            config: StreamConfig(),
            activeText: "Real words",
            activeSpeechEvidence: SpeechEvidence(vadSpeechDurationSec: SpeechEvidence.minimumVADSpeechDurationSec)
        ))
    }

    @Test func deriveActiveTextReturnsTailForExactCommittedPrefix() {
        let active = StreamingSession.deriveActiveText(
            fromSessionText: "hello committed tail words",
            committedText: "hello committed"
        )

        #expect(active == "tail words")
    }

    @Test func deriveActiveTextReturnsNilWhenSessionContextRewritesCommittedPrefix() {
        let active = StreamingSession.deriveActiveText(
            fromSessionText: "We shouldn't say spawning have additional cost. Actually, I'm interested in. In some cases, should we just spawn a fork agent?",
            committedText: "We shouldn't say spawning have additional cost. Actually, I'm interested in. In some cases, should we just spawn a fourth agent?"
        )

        #expect(active == nil)
    }

    @Test func deriveActiveTextRefusesToDuplicateCommittedPrefix() {
        let duplicated = "This is actually great. It works. This is actually great. It works. New tail"
        let active = StreamingSession.deriveActiveText(
            fromSessionText: duplicated,
            committedText: "This is actually great. It works."
        )

        #expect(active == nil)
    }
}

extension Tag {
    @Tag static var integration: Self
}
