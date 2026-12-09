// Cohere Transcribe 2 — the decoder's one-token step in custom Metal kernels.
//
// A decoder step is a chain of small dependent GPU dispatches, and each link
// costs several microseconds however little it computes. MLX's ops need about
// 65 links for Nano's step; these kernels need 8 per layer plus one:
//
//   norm + q/k/v product → q/k norm, RoPE, cache write and attention →
//   output product + residual → norm + cross query product → cross attention →
//   output product + residual → norm + gate/up product + SwiGLU →
//   down product + residual
//
// and, after the last layer, the final norm, the LM head and the argmax in one
// kernel, whose token the next step's first kernel reads to fetch its own
// embedding. The host never sees a step's tensors, only its token.
//
// The arithmetic follows the reference's dtypes (RMSNorm's normalized value
// rounded before its weight scales it, products accumulated in float32 and
// rounded once, the residual sum inside the product's rounding as `addmm`), but
// sums in a different order than MLX's kernels, so it is not bit-identical.
//
// The attention routine and the fused-norm product are adapted from
// cohere-metal (https://github.com/BradleyFarquharson/cohere-metal):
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

import Foundation
import MLX

/// The kernels of one decoder's step, with its norm epsilon and RoPE base
/// compiled in.
struct CohereDecoderKernels {
    private let config: CohereTranscribeConfig.Decoder
    /// The matrix-vector products over dense and over quantized weights.
    private let dense: Products
    private let quantized: Products
    private let selfAttention: MLXFast.MLXFastKernel
    private let crossAttention: MLXFast.MLXFastKernel

    /// Output rows per simdgroup of the products, and simdgroups per threadgroup
    /// (M3 Ultra: one row per simdgroup beat 2 and 4 by 4-8% per step; the
    /// threadgroup size made no difference).
    private static let rowsPerSimdgroup = 1
    private static let simdgroups = 2
    /// Simdgroups per attention head (32 beat 8 by 6% per step, 16 by 2%).
    private static let attentionSimdgroups = 32

    /// The shapes the kernels assume: a product's input width a multiple of the
    /// 256 values a simdgroup reads at once, and a head size whose halves (the
    /// RoPE pairs) fall on separate lanes.
    /// The packed token holds a 16-bit id, and the LM head's threadgroups cover
    /// whole blocks of rows. An attention threadgroup has a thread per output
    /// dimension, at least the three simdgroups self-attention's setup uses, at
    /// most one simdgroup per lane of the merge, and fits Metal's threadgroup memory.
    static func supports(_ config: CohereTranscribeConfig.Decoder, vocabulary: Int) -> Bool {
        config.hiddenSize % 256 == 0 && config.intermediateSize % 256 == 0 && config.headDim % 64 == 0
            && (config.heads * config.headDim) % 256 == 0 && config.heads % config.keyValueHeads == 0
            && vocabulary <= 65536 && vocabulary % (rowsPerSimdgroup * argmaxSimdgroups) == 0
            && (3 ... 32).contains(attentionSimdgroups) && config.headDim <= attentionSimdgroups * 32
            && attentionThreadgroupBytes(headDim: config.headDim) <= maxThreadgroupBytes
    }

    /// Threadgroup memory of an attention kernel: the query (`D` floats) and the
    /// simdgroups' partial outputs, maxima and sums (`NSG * (D + 2)`).
    static func attentionThreadgroupBytes(headDim: Int) -> Int {
        (headDim + attentionSimdgroups * (headDim + 2)) * MemoryLayout<Float>.size
    }

    /// Metal's threadgroup memory limit on Apple GPUs.
    private static let maxThreadgroupBytes = 32 * 1024

    /// Quantized products read 32 columns per lane, 1,024 per simdgroup pass.
    static func supportsQuantized(_ config: CohereTranscribeConfig.Decoder) -> Bool {
        config.hiddenSize % 1024 == 0 && config.intermediateSize % 1024 == 0
            && (config.heads * config.headDim) % 1024 == 0
    }

    /// One kernel per product shape, over one weight format.
    private struct Products {
        let normStore: MLXFast.MLXFastKernel
        let embedNormStore: MLXFast.MLXFastKernel
        let residual: MLXFast.MLXFastKernel
        let normSwiGLU: MLXFast.MLXFastKernel
        let normArgmax: MLXFast.MLXFastKernel

        init(quantized: Bool, header: String) {
            let suffix = quantized ? "_q" : ""
            let weights = quantized ? ["w", "scales", "biases"] : ["w"]
            func matvec(
                _ name: String, inputs: [String], outputs: [String], atomic: Bool = false,
                _ input: MatvecInput, _ epilogue: MatvecEpilogue
            ) -> MLXFast.MLXFastKernel {
                MLXFast.metalKernel(
                    name: name + suffix, inputNames: weights + inputs, outputNames: outputs,
                    source: CohereDecoderKernels.matvecSource(input: input, epilogue: epilogue, quantized: quantized),
                    header: header, atomicOutputs: atomic
                )
            }
            normStore = matvec("cohere_dec_norm_matvec", inputs: ["x", "norm_w"], outputs: ["y"], .normalized, .store)
            embedNormStore = matvec(
                "cohere_dec_embed_norm_matvec", inputs: ["table", "token", "norm_w"], outputs: ["y", "x_out"],
                .embedding, .store
            )
            residual = matvec("cohere_dec_matvec_residual", inputs: ["x", "res"], outputs: ["y"], .plain, .residual)
            normSwiGLU = matvec(
                "cohere_dec_norm_matvec_swiglu", inputs: ["x", "norm_w"], outputs: ["y"], .normalized, .swiGLU)
            normArgmax = matvec(
                "cohere_dec_norm_matvec_argmax", inputs: ["x", "norm_w"], outputs: ["y"], atomic: true,
                .normalized, .argmax
            )
        }
    }

    init(config: CohereTranscribeConfig.Decoder) {
        self.config = config
        let eps = String(format: "%.9e", config.rmsNormEps)
        let log2Base = String(format: "%.9e", Foundation.log2(Double(config.ropeTheta)))
        let header = Self.header(eps: eps)
        dense = Products(quantized: false, header: header)
        quantized = Products(quantized: true, header: header)
        selfAttention = MLXFast.metalKernel(
            name: "cohere_dec_self_attention",
            inputNames: ["qkv", "q_w", "k_w", "cache_k", "cache_v", "positions"], outputNames: ["out"],
            source: Self.selfAttentionSource(log2Base: log2Base), header: header + Self.attendSource
        )
        crossAttention = MLXFast.metalKernel(
            name: "cohere_dec_cross_attention",
            inputNames: ["q", "q_w", "keys", "values", "positions"], outputNames: ["out"],
            source: Self.crossAttentionSource, header: header + Self.attendSource
        )
    }

    // MARK: - Calls

    private func products(_ matrix: CohereDecoderMatrix) -> Products {
        matrix.bits == nil ? dense : quantized
    }

    /// `weight · rmsNorm(x)`, or with `embedding`, of the token's embedding row,
    /// which it also returns as the residual stream.
    func normProduct(
        _ weight: CohereDecoderMatrix, _ input: CohereDecoderStepInput, norm: CohereRMSNorm
    ) -> (MLXArray, MLXArray) {
        switch input {
        case .hidden(let x):
            return (product(products(weight).normStore, weight, [x, norm.weight], rows: weight.rows)[0], x)
        case .embedding(let table, let token):
            let outputs = product(
                products(weight).embedNormStore, weight, [table, token, norm.weight], rows: weight.rows,
                extraOutput: [weight.cols]
            )
            return (outputs[0], outputs[1])
        }
    }

    /// `residual + weight · x`, rounded once.
    func residualProduct(_ weight: CohereDecoderMatrix, _ x: MLXArray, residual res: MLXArray) -> MLXArray {
        product(products(weight).residual, weight, [x, res], rows: weight.rows)[0]
    }

    /// `silu(gate) * up` of the stacked `[gate; up]` product of `rmsNorm(x)`.
    func normSwiGLUProduct(_ gateUp: CohereDecoderMatrix, _ x: MLXArray, norm: CohereRMSNorm) -> MLXArray {
        product(products(gateUp).normSwiGLU, gateUp, [x, norm.weight], rows: gateUp.rows / 2)[0]
    }

    /// The greedy token of `head · rmsNorm(x)` as `CohereDecoder.packedToken`
    /// packs it: the argmax of the logits rounded to the activations' dtype,
    /// the lowest id on a tie.
    func argmaxToken(_ head: CohereDecoderMatrix, _ x: MLXArray, norm: CohereRMSNorm) -> MLXArray {
        products(head).normArgmax(
            head.arrays + [x, norm.weight], template: template(head, rows: head.rows),
            grid: (head.rows / Self.rowsPerSimdgroup * 32, 1, 1), threadGroup: (Self.argmaxSimdgroups * 32, 1, 1),
            outputShapes: [[1]], outputDTypes: [.uint32], initValue: 0
        )[0]
    }

    /// The LM head reduces its threadgroups' best tokens with one atomic each,
    /// so it runs larger threadgroups than the other products.
    private static let argmaxSimdgroups = 8

    private func template(_ matrix: CohereDecoderMatrix, rows: Int) -> [(String, any KernelTemplateArg)] {
        var template: [(String, any KernelTemplateArg)] = [
            ("T", matrix.dtype), ("K", matrix.cols), ("N", rows), ("R", Self.rowsPerSimdgroup),
        ]
        if let bits = matrix.bits { template += [("BITS", bits), ("G", matrix.groupSize)] }
        return template
    }

    private func product(
        _ kernel: MLXFast.MLXFastKernel, _ matrix: CohereDecoderMatrix, _ inputs: [MLXArray], rows: Int,
        extraOutput: [Int]? = nil
    ) -> [MLXArray] {
        let threads = rows / Self.rowsPerSimdgroup * 32
        return kernel(
            matrix.arrays + inputs, template: template(matrix, rows: rows),
            grid: (threads, 1, 1), threadGroup: (min(threads, Self.simdgroups * 32), 1, 1),
            outputShapes: [[rows]] + (extraOutput.map { [$0] } ?? []),
            outputDTypes: [matrix.dtype] + (extraOutput == nil ? [] : [matrix.dtype])
        )
    }

    /// Self-attention of one new token: q/k RMSNorm and RoPE at `offset`
    /// (`positions[0]`), the new key and value written into the caches at
    /// `offset` (in place: the caches are the decoder's own buffers), attention
    /// over positions `0 ... offset`. `qkv` is the stacked projection; returns
    /// `(heads * headDim)`.
    func selfAttention(
        qkv: MLXArray, qNorm: CohereRMSNorm, kNorm: CohereRMSNorm, cache: CohereDecoderCache.Layer,
        positions: MLXArray
    ) -> MLXArray {
        selfAttention(
            [qkv, qNorm.weight, kNorm.weight, cache.keys, cache.values, positions],
            template: [
                ("T", qkv.dtype), ("HQ", config.heads), ("HKV", config.keyValueHeads), ("D", config.headDim),
                ("L", cache.keys.dim(2)), ("NSG", Self.attentionSimdgroups),
            ],
            grid: (config.heads * Self.attentionSimdgroups * 32, 1, 1),
            threadGroup: (Self.attentionSimdgroups * 32, 1, 1),
            outputShapes: [[config.heads * config.headDim]], outputDTypes: [qkv.dtype]
        )[0]
    }

    /// Cross-attention of one query `(heads * headDim)` over the utterance's
    /// keys and values `(1, heads, capacity, headDim)` (contiguous; the first
    /// `positions[1]` frames are real), with the query's RMSNorm.
    func crossAttention(
        query: MLXArray, qNorm: CohereRMSNorm, keys: MLXArray, values: MLXArray, positions: MLXArray
    ) -> MLXArray {
        crossAttention(
            [query, qNorm.weight, keys, values, positions],
            template: [
                ("T", query.dtype), ("H", config.heads), ("D", config.headDim), ("NSG", Self.attentionSimdgroups),
            ],
            grid: (config.heads * Self.attentionSimdgroups * 32, 1, 1),
            threadGroup: (Self.attentionSimdgroups * 32, 1, 1),
            outputShapes: [[config.heads * config.headDim]], outputDTypes: [query.dtype]
        )[0]
    }

    // MARK: - Sources

    private static func header(eps: String) -> String {
        """
        constant float COHERE_EPS = \(eps)f;

        // `x` rounded to the activations' dtype and back, as the reference's
        // intermediate tensors are.
        template <typename T>
        inline float cohere_round(float x) { return static_cast<float>(static_cast<T>(x)); }

        // Eight consecutive values from `p` as float.
        template <typename T>
        inline void cohere_load8(const device T* p, thread float* out) {
          const device vec<T, 4>* v = (const device vec<T, 4>*)p;
          float4 a = float4(v[0]);
          float4 b = float4(v[1]);
          out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
          out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
        }

        template <typename T>
        inline float cohere_dot8(const device T* p, thread const float* x) {
          const device vec<T, 4>* v = (const device vec<T, 4>*)p;
          return dot(float4(v[0]), float4(x[0], x[1], x[2], x[3])) + dot(float4(v[1]), float4(x[4], x[5], x[6], x[7]));
        }

        // Row `row`, columns `col ..< col + 32`, of an MLX affine-quantized
        // matrix (`BITS`-bit values packed low bits first into uint32 words,
        // `w = scale * q + bias` per group of `G` columns) dotted with `x`;
        // `xsum` is the sum of those 32 `x` values.
        template <typename T, int BITS, int G, int K>
        inline float cohere_qdot32(const device uint32_t* wq, const device T* scales, const device T* biases,
                                   int row, int col, thread const float* x, float xsum) {
          const device uint4* p = (const device uint4*)(wq + size_t(row) * (K * BITS / 32) + col * BITS / 32);
          float d = 0;
          for (int v = 0; v < BITS / 4; ++v) {
            const uint4 u = p[v];
            for (int j = 0; j < 4; ++j) {
              if (BITS == 8) {
                // Four values, one per byte.
                thread const float* xs = x + (v * 4 + j) * 4;
                d += dot(float4(as_type<uchar4>(u[j])), float4(xs[0], xs[1], xs[2], xs[3]));
              } else {
                // Eight values: byte b holds value 2b in its low nibble, 2b + 1 in its high one.
                thread const float* xs = x + (v * 4 + j) * 8;
                d += dot(float4(as_type<uchar4>(u[j] & 0x0F0F0F0Fu)), float4(xs[0], xs[2], xs[4], xs[6]))
                    + dot(float4(as_type<uchar4>((u[j] >> 4) & 0x0F0F0F0Fu)), float4(xs[1], xs[3], xs[5], xs[7]));
              }
            }
          }
          const size_t g = size_t(row) * (K / G) + col / G;
          return float(scales[g]) * d + float(biases[g]) * xsum;
        }

        """
    }

    private enum MatvecInput { case plain, normalized, embedding }
    private enum MatvecEpilogue { case store, residual, swiGLU, argmax }

    /// `y = W · x` for one token, W `(rows, K)` row-major. Each simdgroup owns
    /// `R` output rows; each lane reads `CH` consecutive columns of a row per
    /// `32 * CH`, so a row is coalesced reads: 8 columns (16 bytes) of a dense
    /// matrix, 32 (one quantization group, 16 or 32 bytes) of a quantized one.
    /// With an RMSNorm in front, each simdgroup normalizes `x` itself (one
    /// `K`-wide sum of squares) and keeps the normalized values in registers.
    private static func matvecSource(input: MatvecInput, epilogue: MatvecEpilogue, quantized: Bool) -> String {
        let normalized = input != .plain
        var source = """
            constexpr int CH = \(quantized ? 32 : 8);
            constexpr int STRIDE = 32 * CH;
            constexpr int ITERS = K / STRIDE;
            const uint lane = thread_index_in_simdgroup;
            const uint simdgroup = threadgroup_position_in_grid.x * simdgroups_per_threadgroup
                + simdgroup_index_in_threadgroup;
            const int row0 = int(simdgroup) * R;

            """
        if normalized {
            source += input == .embedding
                ? """
                const uint id = 0xFFFFu - (token[0] & 0xFFFFu);
                const device T* src = table + size_t(id) * K;

                """
                : "const device T* src = x;\n"
            source += """
                float xs[ITERS][CH];
                float ss = 0;
                for (int it = 0; it < ITERS; ++it) {
                  for (int c = 0; c < CH; c += 8) cohere_load8(src + it * STRIDE + lane * CH + c, xs[it] + c);
                  for (int i = 0; i < CH; ++i) ss += xs[it][i] * xs[it][i];
                }

                """
            if input == .embedding {
                source += """
                    if (simdgroup == 0) {
                      for (int it = 0; it < ITERS; ++it)
                        for (int i = 0; i < CH; ++i) x_out[it * STRIDE + lane * CH + i] = static_cast<T>(xs[it][i]);
                    }

                    """
            }
            source += """
                const float inv = metal::precise::rsqrt(simd_sum(ss) / float(K) + COHERE_EPS);
                for (int it = 0; it < ITERS; ++it) {
                  float nw[CH];
                  for (int c = 0; c < CH; c += 8) cohere_load8(norm_w + it * STRIDE + lane * CH + c, nw + c);
                  for (int i = 0; i < CH; ++i) xs[it][i] = cohere_round<T>(nw[i] * cohere_round<T>(xs[it][i] * inv));
                }

                """
        }
        let paired = epilogue == .swiGLU
        func dot(_ row: String) -> String {
            quantized
                ? "cohere_qdot32<T, BITS, G, K>(w, scales, biases, \(row), col, xv, xsum)"
                : "cohere_dot8(w + size_t(\(row)) * K + col, xv)"
        }
        let load = normalized
            ? "thread const float* xv = xs[it];"
            : "float xv[CH]; for (int c = 0; c < CH; c += 8) cohere_load8(x + it * STRIDE + lane * CH + c, xv + c);"
        source += """
            float acc[R];
            \(paired ? "float acc2[R];" : "")
            for (int r = 0; r < R; ++r) { acc[r] = 0; \(paired ? "acc2[r] = 0;" : "") }
            for (int it = 0; it < ITERS; ++it) {
              \(load)
              const int col = it * STRIDE + lane * CH;
              \(quantized ? "float xsum = 0; for (int i = 0; i < CH; ++i) xsum += xv[i];" : "")
              for (int r = 0; r < R; ++r) {
                acc[r] += \(dot("row0 + r"));
                \(paired ? "acc2[r] += \(dot("N + row0 + r"));" : "")
              }
            }
            for (int r = 0; r < R; ++r) { acc[r] = simd_sum(acc[r]); \(paired ? "acc2[r] = simd_sum(acc2[r]);" : "") }

            """
        switch epilogue {
        case .store:
            source += """
                if (lane == 0) for (int r = 0; r < R; ++r) y[row0 + r] = static_cast<T>(acc[r]);
                """
        case .residual:
            source += """
                if (lane == 0) for (int r = 0; r < R; ++r) y[row0 + r] = static_cast<T>(float(res[row0 + r]) + acc[r]);
                """
        case .swiGLU:
            // silu(gate) * up with the reference's roundings: gate and up as
            // stored, the sigmoid, the product with the gate, the product with up.
            source += """
                if (lane == 0) for (int r = 0; r < R; ++r) {
                  const float g = cohere_round<T>(acc[r]);
                  const float u = cohere_round<T>(acc2[r]);
                  const float s = cohere_round<T>(1.0f / (1.0f + metal::exp(-g)));
                  y[row0 + r] = static_cast<T>(cohere_round<T>(g * s) * u);
                }
                """
        case .argmax:
            // A logit, rounded as the reference's logits are, packed above its
            // inverted row so `max` picks the larger logit and, on a tie, the
            // lower id: the bits of the logit as bfloat16 (exact for bf16
            // weights), in an order made unsigned.
            source += """
                uint best = 0;
                for (int r = 0; r < R; ++r) {
                  const uint rounded = as_type<ushort>(static_cast<bfloat>(cohere_round<T>(acc[r])));
                  const uint ordered = (rounded & 0x8000u) ? (~rounded & 0xFFFFu) : (rounded | 0x8000u);
                  best = max(best, (ordered << 16) | (0xFFFFu - uint(row0 + r)));
                }
                threadgroup uint group_best[32];
                if (lane == 0) group_best[simdgroup_index_in_threadgroup] = best;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (simdgroup_index_in_threadgroup == 0) {
                  uint value = lane < simdgroups_per_threadgroup ? group_best[lane] : 0;
                  value = simd_max(value);
                  if (lane == 0) atomic_fetch_max_explicit(&y[0], value, memory_order_relaxed);
                }
                """
        }
        return source
    }

    /// Attention of the query in threadgroup memory (`D` floats, already scaled
    /// by `1/sqrt(D) * log2(e)`) over `count` keys and values `(count, D)`:
    /// each simdgroup takes every `NSG`-th block of 4 keys with its own online
    /// softmax, each lane `D / 32` consecutive dimensions (one coalesced read per
    /// row); the simdgroups' partial results merge in threadgroup memory. Thread
    /// `t < D` returns output dimension `t`.
    private static let attendSource = """
        template <typename T, int D, int NSG>
        inline float cohere_attend(threadgroup const float* q, const device T* keys, const device T* values,
                                   int count, uint tid, uint lane, uint sg, threadgroup float* red) {
          constexpr int PER = D / 32;
          float qv[PER];
          for (int i = 0; i < PER; ++i) qv[i] = q[lane * PER + i];
          float m = -1e30f, l = 0;
          float o[PER];
          for (int i = 0; i < PER; ++i) o[i] = 0;
          for (int j0 = int(sg) * 4; j0 < count; j0 += NSG * 4) {
            float s[4];
            float v[4][PER];
            for (int u = 0; u < 4; ++u) {
              const int j = min(j0 + u, count - 1);
              const device T* kr = keys + size_t(j) * D + lane * PER;
              const device T* vr = values + size_t(j) * D + lane * PER;
              float dotv = 0;
              for (int i = 0; i < PER; ++i) { dotv += float(kr[i]) * qv[i]; v[u][i] = float(vr[i]); }
              s[u] = dotv;
            }
            for (int u = 0; u < 4; ++u) s[u] = j0 + u < count ? simd_sum(s[u]) : -1e30f;
            const float mn = max(m, max(max(s[0], s[1]), max(s[2], s[3])));
            const float corr = exp2(m - mn);
            l *= corr;
            for (int i = 0; i < PER; ++i) o[i] *= corr;
            for (int u = 0; u < 4; ++u) {
              const float p = exp2(s[u] - mn);
              l += p;
              for (int i = 0; i < PER; ++i) o[i] += p * v[u][i];
            }
            m = mn;
          }
          threadgroup float* rm = red + NSG * D;
          threadgroup float* rl = rm + NSG;
          for (int i = 0; i < PER; ++i) red[sg * D + lane * PER + i] = o[i];
          if (lane == 0) { rm[sg] = m; rl[sg] = l; }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (sg == 0) {
            const float my_m = lane < NSG ? rm[lane] : -1e30f;
            const float my_l = lane < NSG ? rl[lane] : 0.0f;
            const float mx = simd_max(my_m);
            const float wgt = lane < NSG ? exp2(my_m - mx) : 0.0f;
            const float total = simd_sum(wgt * my_l);
            if (lane < NSG) rm[lane] = wgt / total;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          if (tid >= uint(D)) return 0;
          float out = 0;
          for (int g = 0; g < NSG; ++g) out += rm[g] * red[g * D + tid];
          return out;
        }

        // One head's RMSNorm on one simdgroup: lane holds dimensions
        // `lane * PER ...`; the normalized value is rounded before the weight
        // scales it, and the product rounded again, as MLX's RMSNorm does.
        template <typename T, int D>
        inline void cohere_head_norm(const device T* src, const device T* w, uint lane, thread float* x) {
          constexpr int PER = D / 32;
          float ss = 0;
          for (int i = 0; i < PER; ++i) { x[i] = float(src[lane * PER + i]); ss += x[i] * x[i]; }
          const float inv = metal::precise::rsqrt(simd_sum(ss) / float(D) + COHERE_EPS);
          for (int i = 0; i < PER; ++i) x[i] = cohere_round<T>(float(w[lane * PER + i]) * cohere_round<T>(x[i] * inv));
        }

        constant float COHERE_LOG2E = 1.4426950408889634f;

        """

    private static func selfAttentionSource(log2Base: String) -> String {
        """
        constexpr int PER = D / 32;
        constexpr int GROUP = HQ / HKV;
        constexpr int HALF = D / 2;
        const uint h = threadgroup_position_in_grid.x;
        const uint kvh = h / GROUP;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint tid = thread_index_in_threadgroup;
        const int pos = positions[0];
        threadgroup float q_tg[D];
        threadgroup float red[NSG * (D + 2)];
        // The caches are this decoder's own buffers: the new key and value go
        // straight into them. Both query heads of a key head write the same values.
        device T* ck = const_cast<device T*>(cache_k) + size_t(kvh) * L * D;
        device T* cv = const_cast<device T*>(cache_v) + size_t(kvh) * L * D;
        if (sg < 2) {
          float x[PER];
          cohere_head_norm<T, D>(qkv + (sg == 0 ? h : HQ + kvh) * D, sg == 0 ? q_w : k_w, lane, x);
          // RoPE (rotate-half): dimension j pairs with j + D/2, on lane ^ (16).
          const bool upper = lane >= 16;
          for (int i = 0; i < PER; ++i) {
            const int j = int(lane % 16) * PER + i;
            const float inv_freq = metal::exp2(-(float(j) * (\(log2Base)f / float(HALF))));
            const float theta = float(pos) * inv_freq;
            const float c = metal::fast::cos(theta);
            const float s = metal::fast::sin(theta);
            const float other = simd_shuffle_xor(x[i], 16);
            x[i] = upper ? metal::fma(x[i], c, other * s) : metal::fma(x[i], c, -(other * s));
          }
          if (sg == 0) {
            const float scale = metal::rsqrt(float(D)) * COHERE_LOG2E;
            for (int i = 0; i < PER; ++i) q_tg[lane * PER + i] = cohere_round<T>(x[i]) * scale;
          } else {
            for (int i = 0; i < PER; ++i) ck[size_t(pos) * D + lane * PER + i] = static_cast<T>(x[i]);
          }
        } else if (sg == 2) {
          for (int i = 0; i < PER; ++i)
            cv[size_t(pos) * D + lane * PER + i] = qkv[(HQ + HKV + kvh) * D + lane * PER + i];
        }
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
        const float o = cohere_attend<T, D, NSG>(q_tg, ck, cv, pos + 1, tid, lane, sg, red);
        if (tid < uint(D)) out[h * D + tid] = static_cast<T>(o);
        """
    }

    private static let crossAttentionSource = """
        constexpr int PER = D / 32;
        const uint h = threadgroup_position_in_grid.x;
        const uint lane = thread_index_in_simdgroup;
        const uint sg = simdgroup_index_in_threadgroup;
        const uint tid = thread_index_in_threadgroup;
        const int capacity = keys_shape[2];
        const int frames = positions[1];
        threadgroup float q_tg[D];
        threadgroup float red[NSG * (D + 2)];
        if (sg == 0) {
          float x[PER];
          cohere_head_norm<T, D>(q + h * D, q_w, lane, x);
          const float scale = metal::rsqrt(float(D)) * COHERE_LOG2E;
          for (int i = 0; i < PER; ++i) q_tg[lane * PER + i] = x[i] * scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const size_t base = size_t(h) * capacity * D;
        const float o = cohere_attend<T, D, NSG>(q_tg, keys + base, values + base, frames, tid, lane, sg, red);
        if (tid < uint(D)) out[h * D + tid] = static_cast<T>(o);
        """
}

/// A decoder matrix `(rows, cols)` as the step's products read it: the
/// checkpoint's dense weights, or their MLX affine quantization made at load.
struct CohereDecoderMatrix {
    let rows: Int
    let cols: Int
    /// The activations' dtype: the dense weights' own.
    let dtype: DType
    /// Bits per weight when quantized.
    let bits: Int?
    let groupSize: Int
    /// The kernel's weight inputs: `[w]`, or `[w, scales, biases]`.
    let arrays: [MLXArray]

    init(_ weight: MLXArray, quantization: CohereDecoderQuantization?) {
        rows = weight.dim(0)
        cols = weight.dim(1)
        dtype = weight.dtype
        guard let quantization else {
            bits = nil
            groupSize = 0
            arrays = [weight]
            return
        }
        bits = quantization.bits
        groupSize = quantization.groupSize
        let packed = MLX.quantized(weight, groupSize: quantization.groupSize, bits: quantization.bits)
        arrays = [packed.wq, packed.scales] + (packed.biases.map { [$0] } ?? [])
    }

    /// What `load` evaluates. A quantized matrix does not hold the dense one.
    var tensors: [MLXArray] { arrays }

    /// `x · weightᵀ` in MLX ops, for the prompt.
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard let bits else { return matmul(x, arrays[0].T) }
        return quantizedMatmul(
            x, arrays[0], scales: arrays[1], biases: arrays[2], transpose: true, groupSize: groupSize, bits: bits)
    }

    /// `residual + x · weightᵀ`; dense, the sum inside the product (`addmm`,
    /// one rounding).
    func callAsFunction(_ x: MLXArray, residual: MLXArray) -> MLXArray {
        guard bits != nil else { return addMM(residual, x, arrays[0].T) }
        return residual + self(x)
    }
}

/// Load-time quantization of the decoder's matrices (MLX affine, groups of 32
/// columns), from the checkpoint's bf16 weights; nothing quantized is stored.
struct CohereDecoderQuantization: Equatable {
    let bits: Int
    let groupSize: Int

    /// 8-bit by default: as accurate as bf16 on English and on Chinese and
    /// Japanese long-form, and a faster decoder. `YUWP_COHERE_DECODER_BITS=4`
    /// is faster still, but sent 2B into a repetition loop on one Japanese
    /// recording; `16` keeps the checkpoint's bf16 weights. Any other value
    /// warns and keeps the default.
    static func choice(environment: [String: String] = ProcessInfo.processInfo.environment)
        -> CohereDecoderQuantization?
    {
        let value = environment["YUWP_COHERE_DECODER_BITS"]
        switch value {
        case "16": return nil
        case "4": return CohereDecoderQuantization(bits: 4, groupSize: 32)
        case nil, "8": return CohereDecoderQuantization(bits: 8, groupSize: 32)
        case let value?:
            fputs("[Cohere] YUWP_COHERE_DECODER_BITS=\(value) is not 4, 8 or 16; using 8\n", stderr)
            return CohereDecoderQuantization(bits: 8, groupSize: 32)
        }
    }

    /// `requested`, or dense weights when the quantized kernels cannot run
    /// this decoder's shape (the dense ones can: `CohereDecoderKernels.supports`).
    static func resolved(
        _ requested: CohereDecoderQuantization?, for config: CohereTranscribeConfig.Decoder
    ) -> CohereDecoderQuantization? {
        guard let requested, !CohereDecoderKernels.supportsQuantized(config) else { return requested }
        fputs("[Cohere] Decoder: no \(requested.bits)-bit kernels for this checkpoint's shape; using dense weights\n", stderr)
        return nil
    }
}

/// The first input of a layer's step: the previous layer's output, or for the
/// first layer the embedding table and the packed token to look up.
enum CohereDecoderStepInput {
    case hidden(MLXArray)
    case embedding(table: MLXArray, token: MLXArray)
}
