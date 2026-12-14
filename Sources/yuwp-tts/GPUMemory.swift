import Foundation
@preconcurrency import MLX

/// Serializes a server's GPU work, one request at a time, and owns how much freed GPU memory MLX
/// may keep while serving.
///
/// MLX keeps freed buffers for reuse. By default that cache may grow to 1.5× the GPU's recommended
/// working set (hundreds of GB on large Macs), and requests of different lengths rarely reuse each
/// other's buffer sizes, so the footprint grew by gigabytes per request while the live arrays stayed
/// at the model weights. The gate caps the cache during a request and empties it once no request is
/// running or waiting.
actor InferenceGate {
    /// Holds a decode step's reusable buffers. On Drama 3 (35B-A3B) 2 GB decoded as fast as an
    /// unbounded cache; 512 MB cost about 10% on a 15 s utterance.
    static let cacheLimitBytes = 2 << 30

    private var isOccupied = false
    private var waiters: [CheckedContinuation<Void, Never>] = []

    /// Create after any MLX environment tuning (`configureDrama3Metal`): setting the cache limit
    /// starts the Metal device, which reads that tuning once.
    init() {
        MLX.Memory.cacheLimit = Self.cacheLimitBytes
    }

    func enter() async {
        if !isOccupied {
            isOccupied = true
            return
        }
        await withCheckedContinuation { continuation in
            waiters.append(continuation)
        }
    }

    /// Runs `body` inside the gate from a thread that may block (not the cooperative pool).
    nonisolated func runBlocking<T>(_ body: () throws -> T) rethrows -> T {
        let entered = DispatchSemaphore(value: 0)
        Task { await self.enter(); entered.signal() }
        entered.wait()
        defer { Task { await self.leave() } }
        return try body()
    }

    func leave() {
        if waiters.isEmpty {
            isOccupied = false
            MLX.Memory.clearCache()
        } else {
            let continuation = waiters.removeFirst()
            continuation.resume()
        }
    }
}

/// MLX allocator counters for `/v1/info`. `active_bytes` is live arrays (weights and anything held
/// between requests); `cache_bytes` is freed buffers kept for reuse. Both count toward the process
/// footprint (vmmap's "IOAccelerator (graphics)").
func mlxMemoryInfo() -> [String: Any] {
    [
        "active_bytes": MLX.Memory.activeMemory,
        "cache_bytes": MLX.Memory.cacheMemory,
        "peak_bytes": MLX.Memory.peakMemory,
        "cache_limit_bytes": MLX.Memory.cacheLimit,
    ]
}
