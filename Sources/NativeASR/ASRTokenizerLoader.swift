// One tokenizer load for the batch families.
//
// `AutoTokenizer.from` is async, while both families load on a synchronous
// `BatchASRTranscriber.load` path, so the caller blocks on a detached task.

import Foundation
import Tokenizers

public enum ASRTokenizerLoader {
    /// The detached load ended without recording a result (never in practice).
    struct DidNotFinish: Error {}

    /// Load `directory`'s tokenizer, blocking until it is ready. Errors from
    /// `AutoTokenizer.from` propagate unchanged; no family remaps them.
    public static func load(from directory: URL) throws -> any Tokenizer {
        final class Box: @unchecked Sendable { var result: Result<any Tokenizer, Error>? }
        let box = Box()
        let done = DispatchSemaphore(value: 0)
        Task.detached {
            do { box.result = .success(try await AutoTokenizer.from(modelFolder: directory)) }
            catch { box.result = .failure(error) }
            done.signal()
        }
        done.wait()
        guard let result = box.result else { throw DidNotFinish() }
        return try result.get()
    }
}
