// Nemotron 3.5 Transcribe — Mamba-2 selective state update.
//
// Ported from mlx-lm's ssm.py as vendored by mlx-audio (MIT, Copyright © 2025
// Apple Inc.). mlx-swift-lm's SSM.swift lacks the sequential prefill kernel
// and the float32 recurrent state this checkpoint needs, so the three paths
// live here: a sequential Metal scan for the first prefill window, the chunked
// SSD form for later windows, and a single-token Metal update for decoding.

import Foundation
import MLX
import MLXNN

enum NemotronSSM {
    private static let updateKernel = MLXFast.metalKernel(
        name: "nemotron_ssm_kernel",
        inputNames: ["X", "A_log", "B", "C", "D", "dt", "state_in"],
        outputNames: ["out", "state_out"],
        source: """
            auto n = thread_position_in_grid.z;
            auto h_idx = n % H;
            auto g_idx = n / G;
            constexpr int n_per_t = Ds / 32;

            auto x = X + n * Dh;
            out += n * Dh;
            auto i_state = state_in + n * Dh * Ds;
            auto o_state = state_out + n * Dh * Ds;

            auto C_ = C + g_idx * Ds;
            auto B_ = B + g_idx * Ds;

            auto ds_idx = thread_position_in_threadgroup.x;
            auto d_idx = thread_position_in_grid.y;

            auto dt_ = static_cast<float>(dt[n]);
            auto A = -fast::exp(static_cast<float>(A_log[h_idx]));
            auto dA = fast::exp(A * dt_);

            float acc = 0.0;
            auto x_ = static_cast<float>(x[d_idx]);

            for (int i = 0; i < n_per_t; ++i) {
                auto s_idx = n_per_t * ds_idx + i;
                auto idx = d_idx * Ds + s_idx;
                auto dB_by_x = x_ * dt_ * static_cast<float>(B_[s_idx]);
                auto state = dA * i_state[idx] + dB_by_x;
                o_state[idx] = static_cast<U>(state);
                acc += state * C_[s_idx];
            }
            acc = simd_sum(acc);
            if (thread_index_in_simdgroup == 0) {
                out[d_idx] = static_cast<T>(acc + x_ * D[h_idx]);
            }
        """
    )

    private static let initialKernel = MLXFast.metalKernel(
        name: "nemotron_ssm_initial_kernel",
        inputNames: ["X", "decay", "B", "C", "D", "dt", "sequence_length"],
        outputNames: ["out", "state_out"],
        source: """
            auto length = static_cast<int>(sequence_length[0]);
            auto n = thread_position_in_grid.z;
            auto batch = n / H;
            auto head = n % H;
            auto group = head / HpG;
            auto d = thread_position_in_grid.y;
            auto lane = thread_position_in_threadgroup.x;
            constexpr int n_per_t = Ds / 32;

            auto output_state = state_out + n * Dh * Ds;
            float local_state[n_per_t];
            for (int i = 0; i < n_per_t; ++i) {
                local_state[i] = 0.0f;
            }

            for (int t = 0; t < length; ++t) {
                auto token_head = (batch * length + t) * H + head;
                auto token_group = (batch * length + t) * Ng + group;
                auto x_ = static_cast<float>(X[token_head * Dh + d]);
                auto dt_ = static_cast<float>(dt[token_head]);
                auto dA = static_cast<float>(decay[token_head]);
                auto input_scale = x_ * dt_;
                auto B_ = B + token_group * Ds;
                auto C_ = C + token_group * Ds;
                float acc = 0.0f;

                for (int i = 0; i < n_per_t; ++i) {
                    auto s = n_per_t * lane + i;
                    auto next = dA * local_state[i]
                        + input_scale * static_cast<float>(B_[s]);
                    local_state[i] = next;
                    acc += next * C_[s];
                }
                acc = simd_sum(acc);
                if (thread_index_in_simdgroup == 0) {
                    out[token_head * Dh + d] = static_cast<T>(
                        acc + x_ * D[head]);
                }
            }

            for (int i = 0; i < n_per_t; ++i) {
                auto s = n_per_t * lane + i;
                output_state[d * Ds + s] = static_cast<U>(local_state[i]);
            }
        """
    )

    private static let computeDt: @Sendable ([MLXArray]) -> [MLXArray] = compile { inputs in
        // inputs: dt, dt_bias, lower, upper
        let dt = softplus(inputs[0].asType(.float32) + inputs[1])
        return [clip(dt, min: inputs[2], max: inputs[3])]
    }

    private static let computeDtDecay: @Sendable ([MLXArray]) -> [MLXArray] = compile { inputs in
        // inputs: dt, dt_bias, A_log, lower, upper
        var dt = softplus(inputs[0].asType(.float32) + inputs[1])
        dt = clip(dt, min: inputs[3], max: inputs[4])
        return [dt, exp(-exp(inputs[2]) * dt)]
    }

    private static func limits(_ limit: (Float, Float)) -> (MLXArray, MLXArray) {
        (MLXArray(limit.0), MLXArray(limit.1))
    }

    /// x: (b, l, heads, head_dim); B, C: (b, l, groups, state); dt: (b, l, heads).
    /// Returns y (x's dtype) and the float32 state (b, heads, head_dim, state).
    static func update(
        x: MLXArray, aLog: MLXArray, b: MLXArray, c: MLXArray, d: MLXArray,
        dt: MLXArray, dtBias: MLXArray, state: MLXArray?, timeStepLimit: (Float, Float)
    ) -> (MLXArray, MLXArray) {
        guard let state else {
            precondition(b.dim(-1) % 32 == 0, "SSM state size must be a multiple of 32")
            return initial(x: x, aLog: aLog, b: b, c: c, d: d, dt: dt, dtBias: dtBias, timeStepLimit: timeStepLimit)
        }
        if x.dim(1) > 1 {
            return attention(x: x, aLog: aLog, b: b, c: c, d: d, dt: dt, dtBias: dtBias, state: state, timeStepLimit: timeStepLimit)
        }
        return step(x: x, aLog: aLog, b: b, c: c, d: d, dt: dt, dtBias: dtBias, state: state, timeStepLimit: timeStepLimit)
    }

    private static func step(
        x: MLXArray, aLog: MLXArray, b: MLXArray, c: MLXArray, d: MLXArray,
        dt: MLXArray, dtBias: MLXArray, state: MLXArray, timeStepLimit: (Float, Float)
    ) -> (MLXArray, MLXArray) {
        let (n, h, dh) = (x.dim(0), x.dim(2), x.dim(3))
        let (groups, ds) = (b.dim(-2), b.dim(-1))
        let (lower, upper) = limits(timeStepLimit)
        let dt = computeDt([dt, dtBias, lower, upper])[0]
        let outputs = updateKernel(
            [x, aLog, b, c, d, dt, state],
            template: [("T", x.dtype), ("U", state.dtype), ("Dh", dh), ("Ds", ds), ("H", h), ("G", h / groups)],
            grid: (32, dh, h * n),
            threadGroup: (32, 8, 1),
            outputShapes: [[n, 1, h, dh], state.shape],
            outputDTypes: [x.dtype, state.dtype]
        )
        return (outputs[0], outputs[1])
    }

    private static func initial(
        x: MLXArray, aLog: MLXArray, b: MLXArray, c: MLXArray, d: MLXArray,
        dt: MLXArray, dtBias: MLXArray, timeStepLimit: (Float, Float)
    ) -> (MLXArray, MLXArray) {
        let (n, l, h, dh) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
        let (groups, ds) = (b.dim(-2), b.dim(-1))
        let (lower, upper) = limits(timeStepLimit)
        let computed = computeDtDecay([dt, dtBias, aLog, lower, upper])
        let outputs = initialKernel(
            [x, computed[1], b, c, d, computed[0], MLXArray([UInt32(l)])],
            template: [
                ("T", x.dtype), ("U", DType.float32), ("Dh", dh), ("Ds", ds), ("H", h), ("Ng", groups),
                ("HpG", h / groups),
            ],
            grid: (32, dh, h * n),
            threadGroup: (32, 8, 1),
            outputShapes: [x.shape, [n, h, dh, ds]],
            outputDTypes: [x.dtype, .float32]
        )
        return (outputs[0], outputs[1])
    }

    private static func segsum(_ x: MLXArray) -> MLXArray {
        let l = x.dim(-1)
        var x = repeated(x[.ellipsis, .newAxis], count: l, axis: -1)
        x = tril(x, k: -1)
        return cumsum(x, axis: -2)
    }

    /// Chunked SSD form for multi-token windows after the first.
    private static func attention(
        x: MLXArray, aLog: MLXArray, b: MLXArray, c: MLXArray, d: MLXArray,
        dt: MLXArray, dtBias: MLXArray, state: MLXArray, timeStepLimit: (Float, Float), step: Int = 256
    ) -> (MLXArray, MLXArray) {
        let (batch, l, h, dh) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
        let (g, ds) = (b.dim(2), b.dim(3))
        let (lower, upper) = limits(timeStepLimit)
        let dt = computeDt([dt, dtBias, lower, upper])[0]
        let repeats = h / g
        let a = -exp(aLog).asType(dt.dtype)
        let dtA = dt * a.reshaped(1, 1, -1)
        let dtx = dt.reshaped(batch, l, h, 1) * x

        var state = state
        var ys: [MLXArray] = []
        for start in stride(from: 0, to: l, by: step) {
            let end = min(start + step, l)
            let dtxChunk = dtx[0..., start ..< end]
            let dtAChunk = dtA[0..., start ..< end]
            let s = end - start
            let bChunk = b[0..., start ..< end].transposed(0, 2, 3, 1)
            let cChunk = c[0..., start ..< end]

            let cb = repeated(matmul(cChunk.swappedAxes(1, 2), bChunk), count: repeats, axis: 1)
            var decay = exp(segsum(dtAChunk.swappedAxes(1, 2)))
            let surrogate = tril(cb * decay, k: 0)
            var y = matmul(surrogate, dtxChunk.swappedAxes(1, 2)).swappedAxes(1, 2)

            decay = decay[0..., 0..., (-1)..., 0...].transposed(0, 3, 1, 2)
            let bRepeated = repeated(bChunk, count: repeats, axis: 1).swappedAxes(2, 3)
            let dtxDecay = (dtxChunk * decay).swappedAxes(1, 2).swappedAxes(2, 3)
            var nextState = matmul(dtxDecay, bRepeated)

            let expDtACumsum = exp(cumsum(dtAChunk, axis: -2))
            nextState = nextState + expDtACumsum[0..., -1, 0..., .newAxis, .newAxis] * state
            let cPrev = cChunk.reshaped(batch, s, g, 1, ds, 1)
            let yPrev = matmul(state.reshaped(batch, 1, g, repeats, dh, ds), cPrev)
                .squeezed(axis: -1).flattened(start: 2, end: 3)
            y = y + expDtACumsum[.ellipsis, .newAxis] * yPrev

            ys.append(y.asType(x.dtype))
            state = nextState
        }
        let y = concatenated(ys, axis: 1) + x * d.reshaped(1, 1, h, 1)
        return (y, state)
    }
}
