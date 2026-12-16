import Foundation

/// Runs CohereKit's async API from `yuwp-asr`'s synchronous model surface, which callers
/// serialize through the server's inference lock: the lock stays held while the engine
/// works on its own serial executor, so Cohere's GPU work never overlaps MLX's.
///
/// The caller must not be on Swift's cooperative pool: the server calls in from its GCD
/// connection, stdio and realtime queues.
func blockingAwait<T: Sendable>(_ operation: @escaping @Sendable () async throws -> T) throws -> T {
    let box = BlockingResult<T>()
    let done = DispatchSemaphore(value: 0)
    Task.detached(priority: .userInitiated) {
        do {
            box.result = .success(try await operation())
        } catch {
            box.result = .failure(error)
        }
        done.signal()
    }
    done.wait()
    guard let result = box.result else { throw CancellationError() }
    return try result.get()
}

/// Written once by the task, read after the semaphore: the semaphore orders the two.
private final class BlockingResult<T: Sendable>: @unchecked Sendable {
    var result: Result<T, Error>?
}
