// Cohere Transcribe 2 — the encoder's matrix products as Metal tensor-op kernels.
//
// MLX's GEMM falls back to split-K for the encoder's square and down
// projections at short lengths (an output width at most the reduction width),
// which runs at a fraction of the GPU's rate. These products run on Metal 4's
// tensor ops (MetalPerformancePrimitives `matmul2d`): one pass over the whole
// reduction per output tile, float32 accumulation, and the bias and residual
// sums applied while the tile is in registers, each rounded to the activations'
// dtype as the reference's separate operations round it. Where MLX does not
// split the reduction, the result is bit-identical to MLX's product.
//
// The kernel is adapted from cohere-metal's sequence GEMM
// (https://github.com/BradleyFarquharson/cohere-metal):
//
//   MIT License
//
//   Copyright (c) 2026 Bradley Farquharson
//
//   Permission is hereby granted, free of charge, to any person obtaining a copy
//   of this software and associated documentation files (the "Software"), to deal
//   in the Software without restriction, including without limitation the rights
//   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
//   copies of the Software, and to permit persons to whom the Software is
//   furnished to do so, subject to the following conditions:
//
//   The above copyright notice and this permission notice shall be included in all
//   copies or substantial portions of the Software.
//
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
//   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
//   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
//   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
//   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
//   SOFTWARE.

import MLX

public enum CohereEncoderKernels {
    private static let kernel = MLXFast.metalKernel(
        name: "cohere_enc_gemm", inputNames: ["x", "w", "bias", "res"], outputNames: ["y"],
        source: """
            const int M = x_shape[0];
            const int m0 = threadgroup_position_in_grid.y * TM, n0 = threadgroup_position_in_grid.x * TN;
            auto tX = tensor<device T, dextents<int32_t, 2>, tensor_inline>((device T *)x, dextents<int32_t, 2>(K, M));
            auto tW = tensor<device T, dextents<int32_t, 2>, tensor_inline>((device T *)w, dextents<int32_t, 2>(K, N));
            constexpr auto desc = matmul2d_descriptor(TM, TN, static_cast<int>(dynamic_extent), false, true, false);
            matmul2d<desc, execution_simdgroups<NSG>> op;
            auto mX = tX.slice(0, m0);
            auto mW = tW.slice(0, n0);
            auto acc = op.template get_destination_cooperative_tensor<decltype(mX), decltype(mW), float>();
            op.run(mX, mW, acc);
            for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
                if (!acc.is_valid_element(i)) continue;
                auto idx = acc.get_multidimensional_index(i);
                const int n = n0 + idx[0], m = m0 + idx[1];
                if (n >= N || m >= M) continue;
                T value = static_cast<T>(acc[i]);
                if (BIAS) value = static_cast<T>(static_cast<float>(value) + static_cast<float>(bias[n]));
                if (RES) {
                    value = static_cast<T>(static_cast<float>(value) + static_cast<float>(res[size_t(m) * N + n]));
                }
                y[size_t(m) * N + n] = value;
            }
            """,
        header: """
            #include <metal_tensor>
            #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
            using namespace mpp::tensor_ops;
            """)

    /// `((x · weightᵀ) + bias) + residual`, each sum rounded to `x`'s dtype, the
    /// bias and residual when given; `x` is `(..., K)`, `weight` `(N, K)`,
    /// `residual` the output's shape.
    static func product(
        _ x: MLXArray, _ weight: MLXArray, bias: MLXArray? = nil, residual: MLXArray? = nil
    ) -> MLXArray {
        run(x, weight, bias: bias, residual: residual, tile: tile(rows: x.size / weight.dim(1)))
    }

    /// `x · weightᵀ` with a given tile, for tuning it (`cohere-bench chain`).
    public static func product(_ x: MLXArray, _ weight: MLXArray, tile: (Int, Int, Int)) -> MLXArray {
        run(x, weight, bias: nil, residual: nil, tile: tile)
    }

    private static func run(
        _ x: MLXArray, _ weight: MLXArray, bias: MLXArray?, residual: MLXArray?, tile: (Int, Int, Int)
    ) -> MLXArray {
        let (k, n) = (weight.dim(1), weight.dim(0))
        let rows = x.size / k
        let (tm, tn, simdgroups) = tile
        let output = kernel(
            [x.reshaped(rows, k), weight, bias ?? weight, residual ?? weight],
            template: [
                ("T", x.dtype), ("TM", tm), ("TN", tn), ("NSG", simdgroups), ("K", k), ("N", n),
                ("BIAS", bias != nil), ("RES", residual != nil),
            ],
            grid: ((n + tn - 1) / tn * 32 * simdgroups, (rows + tm - 1) / tm, 1),
            threadGroup: (32 * simdgroups, 1, 1),
            outputShapes: [[rows, n]], outputDTypes: [x.dtype]
        )[0]
        return output.reshaped(Array(x.shape.dropLast()) + [n])
    }

    /// Rows, columns and simdgroups of one threadgroup's output tile. The
    /// encoder's products are a dependent chain, so what counts is one product's
    /// latency: on the M3 Ultra, in chains of both checkpoints' shapes
    /// (`cohere-bench chain`), small tiles (more threadgroups, each with less
    /// work) matched or beat MLX's split-K products at every length, while
    /// wider tiles were up to 40% slower at 75 frames.
    private static func tile(rows: Int) -> (Int, Int, Int) {
        rows <= 100 ? (8, 32, 2) : (16, 32, 2)
    }
}
