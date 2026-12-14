import Foundation
import NativeASR
import YuwpRealtimeSupport

// yuwp-asr's `/v1/realtime`: transcription sessions only, one
// `RealtimeTranscriptionSession` per upgraded socket.

extension RealtimeEndpoint {
    /// Open sockets beyond this get a 503 before the upgrade; each one holds a
    /// thread, and all of them share one serialized model.
    static let maxTranscriptionConnections = 8

    static func classifyTranscription(_ request: HTTPRequest) -> Classification {
        classify(method: request.method, rawPath: request.path, headers: request.headers) { query in
            guard let intent = query["intent"], intent != "transcription" else { return nil }
            return "Unsupported intent '\(intent)'. This server only serves transcription sessions (?intent=transcription)."
        }
    }

    static func transcriptionServer(
        backend: any RealtimeASRServing, vad: SileroVAD?, smartTurn: SmartTurn?
    ) -> RealtimeSocketServer {
        RealtimeSocketServer(maxConnections: maxTranscriptionConnections, label: "realtime", log: { log($0) }) { connection in
            RealtimeTranscriptionSession(
                backend: backend,
                scorer: vad.map { SileroRealtimeScorer(vad: $0, lock: vadLock) },
                turnScorer: smartTurn,
                send: { [connection] text in connection.sendText(text) }
            )
        }
    }
}

extension RealtimeEndpoint.Rejection {
    var response: HTTPResponse {
        HTTPResponse(
            status: status, contentType: "application/json", body: RealtimeEndpoint.errorBody(message),
            headers: headers.map { ($0.name, $0.value) }
        )
    }
}
