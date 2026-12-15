import Foundation

// Speech for the realtime voice server comes from a Yuwp TTS server over HTTP: each sentence is one
// streaming `POST /v1/audio/speech` (`response_format: pcm`, `stream_format: audio`), 24 kHz PCM16
// mono as it is generated. Cancelling a stream closes its connection, and the TTS server stops
// generating at its next step.

/// Starts speech streams on a TTS server.
protocol RealtimeSpeechSynthesizing: AnyObject, Sendable {
    func speak(_ text: String, voice: String?) -> any RealtimeSpeechStream
    /// Whether the TTS server can speak `voice`.
    func voiceExists(_ voice: String) -> Bool
}

/// One sentence's audio as it arrives.
protocol RealtimeSpeechStream: AnyObject {
    /// Waits up to `timeout` for audio: whole PCM16 samples, or the end.
    func next(timeout: TimeInterval) -> RealtimeSpeechChunk
    func cancel()
}

enum RealtimeSpeechChunk {
    case audio(Data)
    case finished
    case failed(String)
    /// Nothing new within the timeout.
    case pending
}

final class HTTPSpeechSynthesizer: NSObject, RealtimeSpeechSynthesizing, URLSessionDataDelegate, @unchecked Sendable {
    let endpoint: URL
    private let lock = NSLock()
    private var streams: [Int: HTTPSpeechStream] = [:]
    private var session: URLSession!

    init(endpoint: URL) {
        self.endpoint = endpoint
        super.init()
        let configuration = URLSessionConfiguration.ephemeral
        // The next sentence's request waits on the server while the current one streams.
        configuration.httpMaximumConnectionsPerHost = 4
        configuration.timeoutIntervalForRequest = 120
        configuration.requestCachePolicy = .reloadIgnoringLocalCacheData
        session = URLSession(configuration: configuration, delegate: self, delegateQueue: nil)
    }

    func speak(_ text: String, voice: String?) -> any RealtimeSpeechStream {
        var request = URLRequest(url: endpoint.appendingPathComponent("v1/audio/speech"))
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        var body: [String: Any] = ["input": text, "response_format": "pcm", "stream_format": "audio"]
        if let voice { body["voice"] = voice }
        request.httpBody = try? JSONSerialization.data(withJSONObject: body)
        let task = session.dataTask(with: request)
        let stream = HTTPSpeechStream(task: task)
        lock.lock()
        streams[task.taskIdentifier] = stream
        lock.unlock()
        task.resume()
        return stream
    }

    func voiceExists(_ voice: String) -> Bool {
        let semaphore = DispatchSemaphore(value: 0)
        final class Box: @unchecked Sendable { var ids: Set<String> = [] }
        let box = Box()
        var request = URLRequest(url: endpoint.appendingPathComponent("v1/audio/voices"))
        request.timeoutInterval = 5
        URLSession.shared.dataTask(with: request) { data, _, _ in
            let voices = (data.flatMap { try? JSONSerialization.jsonObject(with: $0) } as? [String: Any])?["voices"] as? [[String: Any]]
            box.ids = Set(voices?.compactMap { $0["id"] as? String } ?? [])
            semaphore.signal()
        }.resume()
        semaphore.wait()
        return box.ids.contains(voice)
    }

    private func stream(_ task: URLSessionTask) -> HTTPSpeechStream? {
        lock.lock()
        defer { lock.unlock() }
        return streams[task.taskIdentifier]
    }

    func urlSession(
        _ session: URLSession, dataTask: URLSessionDataTask, didReceive response: URLResponse,
        completionHandler: @escaping (URLSession.ResponseDisposition) -> Void
    ) {
        stream(dataTask)?.status = (response as? HTTPURLResponse)?.statusCode ?? 0
        completionHandler(.allow)
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        stream(dataTask)?.receive(data)
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        lock.lock()
        let stream = streams.removeValue(forKey: task.taskIdentifier)
        lock.unlock()
        stream?.complete(error)
    }
}

final class HTTPSpeechStream: RealtimeSpeechStream, @unchecked Sendable {
    private let task: URLSessionDataTask
    private let condition = NSCondition()
    /// Set before the first `receive`.
    var status = 0
    private var buffer = Data()
    private var done = false
    private var failure: String?

    init(task: URLSessionDataTask) {
        self.task = task
    }

    func receive(_ data: Data) {
        condition.lock()
        buffer.append(data)
        condition.signal()
        condition.unlock()
    }

    func complete(_ error: Error?) {
        condition.lock()
        done = true
        if status != 200 {
            let message = (try? JSONSerialization.jsonObject(with: buffer) as? [String: Any])
                .flatMap { ($0["error"] as? [String: Any])?["message"] as? String ?? $0["error"] as? String }
            failure = error?.localizedDescription ?? "TTS server answered \(status): \(message ?? String(decoding: buffer.prefix(200), as: UTF8.self))"
            buffer.removeAll()
        } else if let error {
            failure = error.localizedDescription
        }
        condition.signal()
        condition.unlock()
    }

    func next(timeout: TimeInterval) -> RealtimeSpeechChunk {
        condition.lock()
        defer { condition.unlock() }
        let deadline = Date().addingTimeInterval(timeout)
        while buffer.count < 2 || status != 200, !done {
            guard condition.wait(until: deadline) else { return .pending }
        }
        if let failure { return .failed(failure) }
        guard buffer.count >= 2 else { return .finished }
        var audio = Data()
        swap(&audio, &buffer)
        // Keep half a sample for the next read.
        if audio.count % 2 == 1, let last = audio.popLast() { buffer.append(last) }
        return .audio(audio)
    }

    func cancel() {
        task.cancel()
    }
}
