// One tokenizer load for the batch families.
//
// `AutoTokenizer.from` is async, while both families load on a synchronous
// `BatchASRTranscriber.load` path, so the caller blocks on a detached task. The
// families share the load and map its failures onto their own typed errors.

import Foundation
import Tokenizers

public enum ASRTokenizerLoader {
    /// Load `directory`'s tokenizer, blocking until it is ready. A failure is
    /// reported through `failure`, which supplies the family's own error.
    public static func load(
        from directory: URL, failure: (String) -> Error
    ) throws -> any Tokenizer {
        final class Box: @unchecked Sendable { var result: Result<any Tokenizer, Error>? }
        let box = Box()
        let done = DispatchSemaphore(value: 0)
        Task.detached {
            do { box.result = .success(try await AutoTokenizer.from(modelFolder: directory)) }
            catch { box.result = .failure(error) }
            done.signal()
        }
        done.wait()
        guard let result = box.result else { throw failure("load did not finish") }
        return try result.get()
    }
}
