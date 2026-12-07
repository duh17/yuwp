import CohereTranscribe
import Foundation
import NativeASR
import NemotronTranscribe

/// The two model slots of one `yuwp-asr` process.
public struct ASRModelRoles: Sendable, Equatable {
    /// Streaming dictation and realtime items.
    public let live: ASRModelDescriptor
    /// File transcription, subtitles and the stop-time final pass. Same as
    /// `live` when no separate batch model is loaded.
    public let batch: ASRModelDescriptor

    public init(live: ASRModelDescriptor, batch: ASRModelDescriptor? = nil) {
        self.live = live
        self.batch = batch ?? live
    }

    public var hasSeparateBatchModel: Bool { batch.directory != live.directory }
}

public enum ASRModelRoleError: LocalizedError, Equatable {
    case notStreamingCapable(ASRModelDescriptor)
    case notBatchCapable(ASRModelDescriptor)

    public var errorDescription: String? {
        switch self {
        case .notStreamingCapable(let model):
            return "\(model.name) (\(model.family.rawValue)) cannot stream, so it cannot be the live model; pass it as --batch-model"
        case .notBatchCapable(let model):
            return "\(model.name) (\(model.family.rawValue)) cannot serve batch transcription"
        }
    }
}

/// Load the live role. Qwen3-ASR and R2T2 run the incremental streaming session;
/// Cohere Transcribe 2 runs the re-decode session, and only when its experimental
/// opt-in is set (`YUWP_EXPERIMENTAL_LIVE_COHERE=1`).
public func loadLiveTranscriber(
    at directory: URL,
    liveCohereOptIn: Bool = ASRExperimentalLiveModels.cohereTranscribe2
) throws -> any LiveASRModel {
    let descriptor = try ASRModelDescriptor.resolve(at: directory)
    guard descriptor.capabilities(liveCohereOptIn: liveCohereOptIn).streaming != .none else {
        throw ASRModelRoleError.notStreamingCapable(descriptor)
    }
    switch descriptor.family {
    case .cohereTranscribe2:
        return try CohereTranscriber.load(descriptor)
    case .qwen3ASR, .confucius4R2T2:
        return try Qwen3ASRTranscriber.load(descriptor)
    case .nemotronTranscribe:
        throw ASRModelRoleError.notStreamingCapable(descriptor)
    }
}

/// Load the batch role for any batch-capable family.
public func loadBatchTranscriber(at directory: URL) throws -> any BatchASRTranscriber {
    let descriptor = try ASRModelDescriptor.resolve(at: directory)
    guard descriptor.capabilities.batch else {
        throw ASRModelRoleError.notBatchCapable(descriptor)
    }
    switch descriptor.family {
    case .qwen3ASR, .confucius4R2T2:
        return try Qwen3ASRTranscriber.load(descriptor)
    case .nemotronTranscribe:
        return try NemotronTranscriber.load(descriptor)
    case .cohereTranscribe2:
        return try CohereTranscriber.load(descriptor)
    }
}
