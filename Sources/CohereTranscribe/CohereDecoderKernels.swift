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
// Numerics: products accumulate in float32 and round once to the activations'
// dtype `T`, with the residual sum inside the product's rounding as `addmm`;
// per-head QK RMSNorm and SwiGLU keep the reference's intermediate `T`
// roundings. The dense (bf16) path also keeps the reference's two-pass rounded
// input RMSNorm (`round_T(norm_w * round_T(x * inv))`) and true-scale LM head
// logits. The 8-bit path multiplies `x * norm_w` in float32 without
// intermediate `T` rounding and skips the uniform positive RMS factor on the
// LM head argmax (leaving logit order unchanged). The 4-bit path applies
// `inv` and `norm_w` in float32 without intermediate `T` rounding before
// per-group-guarded `half4` caching. All kernels sum in a different order than
// MLX's ops, so outputs are not bit-identical to MLX's reference graph.
//
// Matrix-vector products support all three load-time decoder formats:
//   - 8-bit (default): per-row symmetric int8 (`cohere_quantize_q8`) with a
//     single float32 scale hoisted out of the K loop and single-pass streaming
//     RMSNorm.
//   - 4-bit (`YUWP_COHERE_DECODER_BITS=4`): group-32 affine uint4 repacked
//     into split-half nibbles (`b` and `b+16`) with interleaved `half2`
//     (scale, bias) (`cohere_quantize_q4`), RMS-scaled and per-group-guarded
//     `half4` threadgroup activation caching for K <= 1024, and float32
//     accumulation on wider unnormalized projections (`down`) and prefill.
//   - bf16/dense (`YUWP_COHERE_DECODER_BITS=16`): vectorized `vec<T, 4>`
//     matvec.
//
// The repacked quantized matvec kernels, threadgroup activation caching,
// multi-token prefill products, fused cross-KV norm/transpose, attention
// routine and fused-norm product are adapted from cohere-metal
// (https://github.com/BradleyFarquharson/cohere-metal, commits 4b6b50d and
// 03ee5b8c0597c8bd414875944ddacbac96985d58):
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
    private let dense: Products
    private let q8: Products
    private let q4: Products
    private let selfAttention: MLXFast.MLXFastKernel
    private let crossAttention: MLXFast.MLXFastKernel
    private let crossKVNormTranspose: MLXFast.MLXFastKernel
    private let cacheWrite: MLXFast.MLXFastKernel
    /// Constant `[layer]` scalars passed at runtime so one attention and one
    /// cache-write pipeline serves every decoder layer.
    private let layerIndices: [MLXArray]

    /// Simdgroups per attention head (32 beats 16 and 8 on M3 Ultra and M4 Pro).
    private static let attentionSimdgroups = 32

    /// Launch geometry for one decoder matvec dispatch (always one output row
    /// per simdgroup: M3 Ultra and M4 Pro both prefer 1 row/simdgroup to keep
    /// register pressure low and GPU occupancy full).
    private struct MatvecConfig {
        /// Simdgroups per threadgroup.
        let simdgroups: Int
        /// Cache `x` in threadgroup memory once per threadgroup (q4 K <= 1024 only).
        let tgCache: Bool
    }

    private static func matvecConfig(bits: Int?, cols: Int, isHead: Bool) -> MatvecConfig {
        if bits == 4 {
            // Cache `x` in ~2.2 KiB of bank-conflict-free threadgroup memory for
            // K <= 1024 (8 simdgroups share one RMSNorm + half4 conversion +
            // group xsum); skip for wider K (`down`, K=3072) to keep occupancy high.
            if cols <= 1024 {
                return MatvecConfig(simdgroups: 8, tgCache: true)
            }
            return MatvecConfig(simdgroups: 2, tgCache: false)
        }
        // 8-bit and dense stream 16 bytes/lane in low registers with 0 barriers;
        // the LM head uses 8 simdgroups per TG to reduce atomic contention.
        return MatvecConfig(simdgroups: isHead ? 8 : 2, tgCache: false)
    }

    /// The shapes the kernels assume: a product's input width a multiple of the
    /// 256 values a simdgroup reads at once, and a head size whose halves (the
    /// RoPE pairs) fall on separate lanes.
    /// The packed token holds a 16-bit id. The fused cross-KV kernel launches
    /// one simdgroup per head (at most 32 heads, 1,024 threads per threadgroup).
    /// An attention threadgroup has a thread per output dimension, at least the
    /// three simdgroups self-attention's setup uses, at most one simdgroup per
    /// lane of the merge, and fits Metal's threadgroup memory.
    static func supports(_ config: CohereTranscribeConfig.Decoder, vocabulary: Int) -> Bool {
        config.hiddenSize % 256 == 0 && config.intermediateSize % 256 == 0 && config.headDim % 64 == 0
            && (config.heads * config.headDim) % 256 == 0 && config.heads % config.keyValueHeads == 0
            && config.heads <= 32
            && vocabulary <= 65536 && vocabulary > 0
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

    private enum WeightFormat {
        case dense, q8, q4

        var suffix: String {
            switch self {
            case .dense: return "_f"
            case .q8: return "_q8"
            case .q4: return "_q4"
            }
        }

        var weightInputs: [String] {
            switch self {
            case .dense: return ["w"]
            case .q8: return ["w", "scales"]
            case .q4: return ["w", "sm"]
            }
        }
    }

    /// One kernel per product shape, over one weight format.
    private struct Products {
        let normStore: MLXFast.MLXFastKernel
        let embedNormStore: MLXFast.MLXFastKernel
        let residual: MLXFast.MLXFastKernel
        let normSwiGLU: MLXFast.MLXFastKernel
        let normArgmax: MLXFast.MLXFastKernel

        init(format: WeightFormat, header: String) {
            let weights = format.weightInputs
            func matvec(
                _ name: String, inputs: [String], outputs: [String], atomic: Bool = false,
                _ input: MatvecInput, _ epilogue: MatvecEpilogue
            ) -> MLXFast.MLXFastKernel {
                MLXFast.metalKernel(
                    name: name + format.suffix, inputNames: weights + inputs, outputNames: outputs,
                    source: CohereDecoderKernels.matvecSource(
                        input: input, epilogue: epilogue, format: format),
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
                "cohere_dec_norm_matvec_argmax", inputs: ["x", "norm_w", "suppressed"], outputs: ["y"], atomic: true,
                .normalized, .argmax
            )
        }
    }

    init(config: CohereTranscribeConfig.Decoder) {
        self.config = config
        let eps = String(format: "%.9e", config.rmsNormEps)
        let log2Base = String(format: "%.9e", Foundation.log2(Double(config.ropeTheta)))
        let header = Self.header(eps: eps)
        dense = Products(format: .dense, header: header)
        q8 = Products(format: .q8, header: header)
        q4 = Products(format: .q4, header: header)
        layerIndices = (0 ..< config.layers).map { MLXArray([Int32($0)]) }
        selfAttention = MLXFast.metalKernel(
            name: "cohere_dec_self_attention",
            inputNames: ["qkv", "q_w", "k_w", "cache_k", "cache_v", "positions", "layer_idx"],
            outputNames: ["out"],
            source: Self.selfAttentionSource(log2Base: log2Base), header: header + Self.attendSource
        )
        crossAttention = MLXFast.metalKernel(
            name: "cohere_dec_cross_attention",
            inputNames: ["q", "q_w", "keys", "values", "positions", "layer_idx"],
            outputNames: ["out"],
            source: Self.crossAttentionSource, header: header + Self.attendSource
        )
        crossKVNormTranspose = MLXFast.metalKernel(
            name: "cohere_dec_cross_kv_norm_transpose",
            inputNames: ["stacked", "kn_w"], outputNames: ["keys", "values"],
            source: Self.crossKVNormTransposeSource, header: header
        )
        cacheWrite = MLXFast.metalKernel(
            name: "cohere_dec_cache_write",
            inputNames: ["key", "value", "cache_k", "cache_v", "dep", "layer_idx"], outputNames: ["done"],
            source: Self.cacheWriteSource
        )
    }

    /// Static device buffers evaluated once at model load.
    var tensors: [MLXArray] { layerIndices }

    // MARK: - Calls

    private func products(_ matrix: CohereDecoderMatrix) -> Products {
        switch matrix.bits {
        case 4: return q4
        case 8: return q8
        default: return dense
        }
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
    func residualProduct(
        _ weight: CohereDecoderMatrix, _ x: MLXArray, residual res: MLXArray
    ) -> MLXArray {
        product(products(weight).residual, weight, [x, res], rows: weight.rows)[0]
    }

    /// `silu(gate) * up` of the stacked `[gate; up]` product of `rmsNorm(x)`.
    func normSwiGLUProduct(_ gateUp: CohereDecoderMatrix, _ x: MLXArray, norm: CohereRMSNorm) -> MLXArray {
        product(products(gateUp).normSwiGLU, gateUp, [x, norm.weight], rows: gateUp.rows / 2)[0]
    }

    /// The greedy token of `head · rmsNorm(x)` as `CohereDecoder.packedToken`
    /// packs it: the argmax of the logits rounded to bfloat16, the lowest id on
    /// a tie. A row whose `suppressed` byte (one per vocabulary row) is set never
    /// competes.
    func argmaxToken(
        _ head: CohereDecoderMatrix, _ x: MLXArray, norm: CohereRMSNorm, suppressed: MLXArray
    ) -> MLXArray {
        let cfg = Self.matvecConfig(bits: head.bits, cols: head.cols, isHead: true)
        let groups = (head.rows + cfg.simdgroups - 1) / cfg.simdgroups
        let tpg = cfg.simdgroups * 32
        return products(head).normArgmax(
            head.arrays + [x, norm.weight, suppressed], template: template(head, rows: head.rows, cfg: cfg),
            grid: (groups * tpg, 1, 1), threadGroup: (tpg, 1, 1),
            outputShapes: [[1]], outputDTypes: [.uint32], initValue: 0
        )[0]
    }

    private func template(
        _ matrix: CohereDecoderMatrix, rows: Int, cfg: MatvecConfig
    ) -> [(String, any KernelTemplateArg)] {
        var args: [(String, any KernelTemplateArg)] = [
            ("T", matrix.dtype), ("K", matrix.cols), ("N", rows), ("NSG", cfg.simdgroups),
        ]
        if matrix.bits == 4 {
            args.append(("TG_CACHE", cfg.tgCache))
        }
        return args
    }

    private func product(
        _ kernel: MLXFast.MLXFastKernel, _ matrix: CohereDecoderMatrix, _ inputs: [MLXArray], rows: Int,
        extraOutput: [Int]? = nil
    ) -> [MLXArray] {
        let cfg = Self.matvecConfig(bits: matrix.bits, cols: matrix.cols, isHead: false)
        let groups = (rows + cfg.simdgroups - 1) / cfg.simdgroups
        let tpg = cfg.simdgroups * 32
        return kernel(
            matrix.arrays + inputs, template: template(matrix, rows: rows, cfg: cfg),
            grid: (groups * tpg, 1, 1), threadGroup: (tpg, 1, 1),
            outputShapes: [[rows]] + (extraOutput.map { [$0] } ?? []),
            outputDTypes: [matrix.dtype] + (extraOutput == nil ? [] : [matrix.dtype])
        )
    }

    /// Fuses per-head RMSNorm of cross-attention keys, transpose and zero-padding
    /// across all decoder layers in one dispatch, returning separate contiguous
    /// `(layers, heads, capacity, headDim)` arrays for keys and values.
    func buildCrossKV(
        stacked: MLXArray, kNormWeights: MLXArray, validFrames: Int, capacity: Int
    ) -> (keys: MLXArray, values: MLXArray) {
        let layers = config.layers
        let heads = config.heads
        let headDim = config.headDim
        let outputs = crossKVNormTranspose(
            [stacked.reshaped(validFrames, layers * 2 * heads * headDim), kNormWeights],
            template: [
                ("T", stacked.dtype), ("L", layers), ("H", heads), ("D", headDim),
            ],
            grid: (capacity * heads * 32, layers, 1),
            threadGroup: (heads * 32, 1, 1),
            outputShapes: [[layers, heads, capacity, headDim], [layers, heads, capacity, headDim]],
            outputDTypes: [stacked.dtype, stacked.dtype]
        )
        return (outputs[0], outputs[1])
    }

    /// Writes `key` and `value` (`[1, keyValueHeads, length, headDim]`) at
    /// offset 0 into layer `layer` of the contiguous preallocated self-attention
    /// KV cache in place, avoiding a full-buffer scatter copy during prompt
    /// prefill. Chains `dep` (`uint32[1]` zero) so the caller can tie all layer
    /// writes to the final prefill output without splitting command buffers.
    func writeCache(
        key: MLXArray, value: MLXArray, cache: CohereDecoderCache, layer: Int, after dep: MLXArray
    ) -> MLXArray {
        let length = key.dim(2)
        let count = config.keyValueHeads * length * config.headDim
        return cacheWrite(
            [key, value, cache.keys, cache.values, dep, layerIndices[layer]],
            template: [
                ("T", key.dtype), ("HKV", config.keyValueHeads), ("D", config.headDim),
                ("L", cache.keys.dim(2)),
            ],
            grid: (count, 1, 1),
            threadGroup: (min(count, 256), 1, 1),
            outputShapes: [[1]],
            outputDTypes: [.uint32]
        )[0]
    }

    /// Self-attention of one new token: q/k RMSNorm and RoPE at `offset`
    /// (`positions[0]`), the new key and value written into the caches at
    /// `offset` (in place: the caches are the decoder's own buffers), attention
    /// over positions `0 ... offset`. `qkv` is the stacked projection; returns
    /// `(heads * headDim)`.
    func selfAttention(
        qkv: MLXArray, qNorm: CohereRMSNorm, kNorm: CohereRMSNorm, cacheKeys: MLXArray, cacheValues: MLXArray,
        layer: Int, positions: MLXArray
    ) -> MLXArray {
        let nsg = Self.attentionSimdgroups
        return selfAttention(
            [qkv, qNorm.weight, kNorm.weight, cacheKeys, cacheValues, positions, layerIndices[layer]],
            template: [
                ("T", qkv.dtype), ("HQ", config.heads), ("HKV", config.keyValueHeads), ("D", config.headDim),
                ("L", cacheKeys.dim(2)), ("NSG", nsg),
            ],
            grid: (config.heads * nsg * 32, 1, 1),
            threadGroup: (nsg * 32, 1, 1),
            outputShapes: [[config.heads * config.headDim]], outputDTypes: [qkv.dtype]
        )[0]
    }

    /// Cross-attention of one query `(heads * headDim)` over the utterance's
    /// keys and values `(layers, heads, capacity, headDim)` (contiguous; the first
    /// `positions[1]` frames are real), with the query's RMSNorm.
    func crossAttention(
        query: MLXArray, qNorm: CohereRMSNorm, keys: MLXArray, values: MLXArray, layer: Int, positions: MLXArray
    ) -> MLXArray {
        let nsg = Self.attentionSimdgroups
        return crossAttention(
            [query, qNorm.weight, keys, values, positions, layerIndices[layer]],
            template: [
                ("T", query.dtype), ("H", config.heads), ("D", config.headDim), ("NSG", nsg),
            ],
            grid: (config.heads * nsg * 32, 1, 1),
            threadGroup: (nsg * 32, 1, 1),
            outputShapes: [[config.heads * config.headDim]], outputDTypes: [query.dtype]
        )[0]
    }

    // MARK: - Load-time Quantization & Prefill Kernels

    /// Quantize dense `[N, K]` into split-half 4-bit groups of 32:
    /// `wq: uint32[N, K/8]` (low nibbles = elems 0..15, high nibbles = elems 16..31)
    /// and `sm: float16[N, K/32, 2]` (`half2(scale, bias)` per group).
    static let quantizeQ4Kernel = MLXFast.metalKernel(
        name: "cohere_quantize_q4", inputNames: ["w"], outputNames: ["wq", "sm"],
        source: """
            constexpr int G = K / 32;
            const int g = int(thread_position_in_grid.x);
            const int row = int(thread_position_in_grid.y);
            if (g >= G || row >= N) return;
            const device vec<T, 4>* w4 = (const device vec<T, 4>*)(w + size_t(row) * K + g * 32);
            float4 v[8];
            v[0] = float4(w4[0]);
            float4 vlo = v[0], vhi = v[0];
            _Pragma("unroll")
            for (int i = 1; i < 8; ++i) {
              v[i] = float4(w4[i]);
              vlo = min(vlo, v[i]);
              vhi = max(vhi, v[i]);
            }
            const float lo = min(min(vlo.x, vlo.y), min(vlo.z, vlo.w));
            const float hi = max(max(vhi.x, vhi.y), max(vhi.z, vhi.w));
            const half2 m = half2(half((hi - lo) / 15.0f), half(lo));
            const float scale = float(m.x), offset = float(m.y);
            const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
            uint pw[4];
            _Pragma("unroll")
            for (int i = 0; i < 4; ++i) {
              const uint4 a = uint4(clamp(rint((v[i] - offset) * inv), 0.0f, 15.0f));
              const uint4 b = uint4(clamp(rint((v[i + 4] - offset) * inv), 0.0f, 15.0f));
              const uint4 p4 = a | (b << 4);
              pw[i] = p4.x | (p4.y << 8) | (p4.z << 16) | (p4.w << 24);
            }
            ((device uint4*)wq)[size_t(row) * G + g] = uint4(pw[0], pw[1], pw[2], pw[3]);
            ((device half2*)sm)[size_t(row) * G + g] = m;
            """
    )

    /// Quantize dense `[N, K]` into per-row symmetric int8:
    /// `wq: uint32[N, K/4]` (4 signed `int8_t` per `uint32`) and `scales: float32[N]`.
    static let quantizeQ8Kernel = MLXFast.metalKernel(
        name: "cohere_quantize_q8", inputNames: ["w"], outputNames: ["wq", "scales"],
        source: """
            const int row = int(threadgroup_position_in_grid.x);
            const uint tid = thread_index_in_threadgroup;
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            threadgroup float part[8];
            const device vec<T, 4>* w4 = (const device vec<T, 4>*)(w + size_t(row) * K);
            constexpr int K4 = K / 4;
            float mx = 0.0f;
            for (int i = int(tid); i < K4; i += 256) {
              float4 v = metal::abs(float4(w4[i]));
              mx = max(mx, max(max(v.x, v.y), max(v.z, v.w)));
            }
            mx = simd_max(mx);
            if (lane == 0) part[sg] = mx;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float M = 0.0f;
            _Pragma("unroll")
            for (int g = 0; g < 8; ++g) M = max(M, part[g]);
            const float inv = M > 0.0f ? 127.0f / M : 0.0f;
            device uint32_t* qrow = wq + size_t(row) * K4;
            for (int i = int(tid); i < K4; i += 256) {
              float4 v = float4(w4[i]) * inv;
              char4 q = char4(clamp(rint(v), -127.0f, 127.0f));
              qrow[i] = as_type<uint32_t>(q);
            }
            if (tid == 0) scales[row] = M / 127.0f;
            """
    )

    /// Multi-row 4-bit product (`[M, K] · [N, K]ᵀ [+ res]`) for prompt prefill:
    /// reads each weight group once for up to 8 tokens across 2 rows per
    /// simdgroup, accumulating in float32 so unnormalized inputs cannot
    /// overflow fp16.
    static let prefillQ4Kernel = MLXFast.metalKernel(
        name: "cohere_prefill_q4", inputNames: ["w", "sm", "x", "res"], outputNames: ["y"],
        source: """
            constexpr int G = K / 32;
            constexpr int NV = 8;
            const int M = x_shape[0];
            const int m0 = int(threadgroup_position_in_grid.y) * NV;
            const int mCount = min(NV, M - m0);
            const int row0 = (int(threadgroup_position_in_grid.x) * 2 + int(simdgroup_index_in_threadgroup)) * 2;
            if (row0 >= N || mCount <= 0) return;
            const bool has1 = (row0 + 1) < N;
            const uint lane = thread_index_in_simdgroup;
            const device uint4* W = (const device uint4*)w;
            const device half2* SM = (const device half2*)sm;
            float acc0[NV], acc1[NV];
            _Pragma("unroll")
            for (int v = 0; v < NV; ++v) { acc0[v] = 0.0f; acc1[v] = 0.0f; }
            for (int g = int(lane); g < G; g += 32) {
              const uint4 wg0 = W[size_t(row0) * G + g];
              const float2 m0v = float2(SM[size_t(row0) * G + g]);
              const uint4 wg1 = has1 ? W[size_t(row0 + 1) * G + g] : uint4(0);
              const float2 m1v = has1 ? float2(SM[size_t(row0 + 1) * G + g]) : float2(0.0f);
              for (int v = 0; v < mCount; ++v) {
                const device vec<T, 4>* xp = (const device vec<T, 4>*)(x + size_t(m0 + v) * K + g * 32);
                float4 xf[8];
                float4 xs = 0.0f;
                _Pragma("unroll")
                for (int i = 0; i < 8; ++i) {
                  float4 fv = float4(xp[i]);
                  xs += fv;
                  xf[i] = i >= 4 ? fv * 0.0625f : fv;
                }
                const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                acc0[v] += m0v.x * cohere_q4_dot_float4(wg0, xf) + m0v.y * xsum;
                if (has1) acc1[v] += m1v.x * cohere_q4_dot_float4(wg1, xf) + m1v.y * xsum;
              }
            }
            for (int v = 0; v < mCount; ++v) {
              const float a0 = simd_sum(acc0[v]);
              const float a1 = has1 ? simd_sum(acc1[v]) : 0.0f;
              if (lane == 0) {
                const size_t o = size_t(m0 + v) * N + row0;
                y[o] = HAS_RES ? static_cast<T>(float(res[o]) + a0) : static_cast<T>(a0);
                if (has1) y[o + 1] = HAS_RES ? static_cast<T>(float(res[o + 1]) + a1) : static_cast<T>(a1);
              }
            }
            """,
        header: q4Helpers
    )

    /// Multi-row per-row int8 product (`[M, K] · [N, K]ᵀ [+ res]`) for prompt prefill.
    static let prefillQ8Kernel = MLXFast.metalKernel(
        name: "cohere_prefill_q8", inputNames: ["w", "scales", "x", "res"], outputNames: ["y"],
        source: """
            constexpr int NV = 8;
            constexpr int K16 = K / 16;
            const int M = x_shape[0];
            const int m0 = int(threadgroup_position_in_grid.y) * NV;
            const int mCount = min(NV, M - m0);
            const int row0 = (int(threadgroup_position_in_grid.x) * 2 + int(simdgroup_index_in_threadgroup)) * 2;
            if (row0 >= N || mCount <= 0) return;
            const bool has1 = (row0 + 1) < N;
            const uint lane = thread_index_in_simdgroup;
            const device uint4* W0 = (const device uint4*)w + size_t(row0) * K16;
            const device uint4* W1 = W0 + K16;
            float acc0[NV], acc1[NV];
            _Pragma("unroll")
            for (int v = 0; v < NV; ++v) { acc0[v] = 0.0f; acc1[v] = 0.0f; }
            for (int k16 = int(lane); k16 < K16; k16 += 32) {
              const uint4 q0 = W0[k16];
              const uint4 q1 = has1 ? W1[k16] : uint4(0);
              for (int v = 0; v < mCount; ++v) {
                const device vec<T, 4>* xp = (const device vec<T, 4>*)(x + size_t(m0 + v) * K + k16 * 16);
                const float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
                acc0[v] += dot(float4(as_type<char4>(q0.x)), x0) + dot(float4(as_type<char4>(q0.y)), x1)
                         + dot(float4(as_type<char4>(q0.z)), x2) + dot(float4(as_type<char4>(q0.w)), x3);
                if (has1) {
                  acc1[v] += dot(float4(as_type<char4>(q1.x)), x0) + dot(float4(as_type<char4>(q1.y)), x1)
                           + dot(float4(as_type<char4>(q1.z)), x2) + dot(float4(as_type<char4>(q1.w)), x3);
                }
              }
            }
            const float sc0 = scales[row0];
            const float sc1 = has1 ? scales[row0 + 1] : 0.0f;
            for (int v = 0; v < mCount; ++v) {
              const float a0 = simd_sum(acc0[v]) * sc0;
              const float a1 = has1 ? simd_sum(acc1[v]) * sc1 : 0.0f;
              if (lane == 0) {
                const size_t o = size_t(m0 + v) * N + row0;
                y[o] = HAS_RES ? static_cast<T>(float(res[o]) + a0) : static_cast<T>(a0);
                if (has1) y[o + 1] = HAS_RES ? static_cast<T>(float(res[o + 1]) + a1) : static_cast<T>(a1);
              }
            }
            """
    )

    // MARK: - Sources

    private static let q4Helpers = """
        // Split-half 4-bit dot product in half4 FMA: callers bound |xh[0..3]| <= 512
        // and |xh[4..7]| <= 32 (x/16, matching unshifted high nibbles 16*h), so
        // |s0|, |s1| <= 4 * 15 * 512 = 30720 < 65504 and fp16 cannot overflow.
        inline float cohere_q4_dot_half4(uint4 w, thread const half4* xh) {
          const uchar4 l0 = as_type<uchar4>(w.x & 0x0F0F0F0Fu), l1 = as_type<uchar4>(w.y & 0x0F0F0F0Fu),
                       l2 = as_type<uchar4>(w.z & 0x0F0F0F0Fu), l3 = as_type<uchar4>(w.w & 0x0F0F0F0Fu);
          const uchar4 h0 = as_type<uchar4>(w.x & 0xF0F0F0F0u), h1 = as_type<uchar4>(w.y & 0xF0F0F0F0u),
                       h2 = as_type<uchar4>(w.z & 0xF0F0F0F0u), h3 = as_type<uchar4>(w.w & 0xF0F0F0F0u);
          half4 s0 = half4(l0) * xh[0];
          half4 s1 = half4(h0) * xh[4];
          s0 = metal::fma(half4(l1), xh[1], s0);
          s1 = metal::fma(half4(h1), xh[5], s1);
          s0 = metal::fma(half4(l2), xh[2], s0);
          s1 = metal::fma(half4(h2), xh[6], s1);
          s0 = metal::fma(half4(l3), xh[3], s0);
          s1 = metal::fma(half4(h3), xh[7], s1);
          const float4 f = float4(s0) + float4(s1);
          return (f.x + f.y) + (f.z + f.w);
        }

        // Split-half 4-bit dot product in float32 for uncached / prefill paths.
        inline float cohere_q4_dot_float4(uint4 w, thread const float4* xf) {
          const uchar4 l0 = as_type<uchar4>(w.x & 0x0F0F0F0Fu), l1 = as_type<uchar4>(w.y & 0x0F0F0F0Fu),
                       l2 = as_type<uchar4>(w.z & 0x0F0F0F0Fu), l3 = as_type<uchar4>(w.w & 0x0F0F0F0Fu);
          const uchar4 h0 = as_type<uchar4>(w.x & 0xF0F0F0F0u), h1 = as_type<uchar4>(w.y & 0xF0F0F0F0u),
                       h2 = as_type<uchar4>(w.z & 0xF0F0F0F0u), h3 = as_type<uchar4>(w.w & 0xF0F0F0F0u);
          float4 s0 = float4(l0) * xf[0];
          float4 s1 = float4(h0) * xf[4];
          s0 = metal::fma(float4(l1), xf[1], s0);
          s1 = metal::fma(float4(h1), xf[5], s1);
          s0 = metal::fma(float4(l2), xf[2], s0);
          s1 = metal::fma(float4(h2), xf[6], s1);
          s0 = metal::fma(float4(l3), xf[3], s0);
          s1 = metal::fma(float4(h3), xf[7], s1);
          const float4 f = s0 + s1;
          return (f.x + f.y) + (f.z + f.w);
        }

        """

    private static func header(eps: String) -> String {
        """
        constant float COHERE_EPS = \(eps)f;

        // `x` rounded to the activations' dtype and back, as the reference's
        // intermediate tensors are.
        template <typename T>
        inline float cohere_round(float x) { return static_cast<float>(static_cast<T>(x)); }

        \(q4Helpers)
        """
    }

    private enum MatvecInput { case plain, normalized, embedding }
    private enum MatvecEpilogue { case store, residual, swiGLU, argmax }

    private static func matvecSource(
        input: MatvecInput, epilogue: MatvecEpilogue, format: WeightFormat
    ) -> String {
        let normalized = input != .plain
        let paired = epilogue == .swiGLU
        let skipInv = epilogue == .argmax && format == .q8

        var source = """
            constexpr int TPG = NSG * 32;
            const uint lane = thread_index_in_simdgroup;
            const uint sg = simdgroup_index_in_threadgroup;
            const uint tid = thread_index_in_threadgroup;
            const uint tg = threadgroup_position_in_grid.x;
            const int row = int(tg * NSG + sg);

            """

        if input == .embedding {
            source += """
                const uint id = 0xFFFFu - (token[0] & 0xFFFFu);
                const device T* src = table + size_t(id) * K;

                """
        } else {
            source += "const device T* src = x;\n"
        }

        switch format {
        case .q4:
            source += q4Body(input: input, normalized: normalized, paired: paired)
        case .q8:
            source += q8Body(input: input, normalized: normalized, paired: paired, skipInv: skipInv)
        case .dense:
            source += denseBody(input: input, normalized: normalized, paired: paired)
        }

        switch epilogue {
        case .store:
            source += """
                if (lane == 0 && row < N) y[row] = static_cast<T>(acc);
                """
        case .residual:
            source += """
                if (lane == 0 && row < N) y[row] = static_cast<T>(float(res[row]) + acc);
                """
        case .swiGLU:
            // silu(gate) * up with the reference's roundings: gate and up as
            // stored, the sigmoid, the product with the gate, the product with up.
            source += """
                if (lane == 0 && row < N) {
                  const float g = cohere_round<T>(acc);
                  const float u = cohere_round<T>(acc2);
                  const float s = cohere_round<T>(1.0f / (1.0f + metal::exp(-g)));
                  y[row] = static_cast<T>(cohere_round<T>(g * s) * u);
                }
                """
        case .argmax:
            // A logit, rounded as the reference's logits are (without the
            // uniform positive RMS scale on 8-bit), packed above its inverted
            // row so `max` picks the larger logit and, on a tie, the lower id:
            // the bits of the logit as bfloat16 (exact for bf16 weights), in
            // an order made unsigned.
            source += """
                uint best = 0u;
                if (lane == 0 && row < N && suppressed[row] == 0) {
                  const uint rounded = as_type<ushort>(static_cast<bfloat>(cohere_round<T>(acc)));
                  const uint ordered = (rounded & 0x8000u) ? (~rounded & 0xFFFFu) : (rounded | 0x8000u);
                  best = (ordered << 16) | (0xFFFFu - uint(row));
                }
                threadgroup uint group_best[NSG];
                if (lane == 0) group_best[sg] = best;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0) {
                  uint value = lane < NSG ? group_best[lane] : 0u;
                  value = simd_max(value);
                  if (lane == 0) atomic_fetch_max_explicit(&y[0], value, memory_order_relaxed);
                }
                """
        }
        return source
    }

    private static func q4Body(input: MatvecInput, normalized: Bool, paired: Bool) -> String {
        let embedWriteTG = input == .embedding
            ? "if (tg == 0) ((device vec<T, 4>*)x_out)[idx4] = vec<T, 4>(v);"
            : ""
        let embedWriteDirect = input == .embedding
            ? "if (tg == 0 && sg == 0) ((device vec<T, 4>*)(x_out + g * 32))[i] = vec<T, 4>(v);"
            : ""
        let tgLoad: String
        if normalized {
            // Compute RMS `inv` before converting to half4 so large norm
            // weights (up to ~156) see RMS-normalized inputs; also guard each
            // 32-element group's max magnitude at 512 so half4 FMA can never
            // overflow fp16 even on extreme outliers.
            tgLoad = """
                const device vec<T, 4>* src4 = (const device vec<T, 4>*)src;
                const device vec<T, 4>* nw4 = (const device vec<T, 4>*)norm_w;
                float4 raw[LOAD_ITERS];
                float ss_loc = 0.0f;
                _Pragma("unroll")
                for (int it = 0; it < LOAD_ITERS; ++it) {
                  const int idx4 = it * TPG + int(tid);
                  if (idx4 < K4) {
                    float4 v = float4(src4[idx4]);
                    \(embedWriteTG)
                    ss_loc += dot(v, v);
                    raw[it] = v;
                  }
                }
                ss_loc = simd_sum(ss_loc);
                if (lane == 0) tg_part[sg] = ss_loc;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float tot = lane < NSG ? tg_part[lane] : 0.0f;
                tot = simd_sum(tot);
                const float invPre = metal::precise::rsqrt(tot / float(K) + COHERE_EPS);
                _Pragma("unroll")
                for (int it = 0; it < LOAD_ITERS; ++it) {
                  const int idx4 = it * TPG + int(tid);
                  if (idx4 < K4) {
                    float4 v = (raw[it] * invPre) * float4(nw4[idx4]);
                    float xsum4 = (v.x + v.y) + (v.z + v.w);
                    xsum4 += simd_shuffle_xor(xsum4, 4);
                    xsum4 += simd_shuffle_xor(xsum4, 2);
                    xsum4 += simd_shuffle_xor(xsum4, 1);
                    float gmax = max(max(metal::abs(v.x), metal::abs(v.y)), max(metal::abs(v.z), metal::abs(v.w)));
                    gmax = max(gmax, simd_shuffle_xor(gmax, 4));
                    gmax = max(gmax, simd_shuffle_xor(gmax, 2));
                    gmax = max(gmax, simd_shuffle_xor(gmax, 1));
                    const float gscale = gmax > 512.0f ? (gmax * (1.0f / 512.0f)) : 1.0f;
                    const float invScale = gmax > 512.0f ? (512.0f / gmax) : 1.0f;
                    if ((lane & 7) == 0) {
                      const int g = idx4 >> 3;
                      xsum_tg[g] = xsum4;
                      gscale_tg[g] = gscale;
                    }
                    xs4[(lane & 7) * (G + 1) + (idx4 >> 3)] = half4(v * (lane & 4 ? 0.0625f * invScale : invScale));
                  }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                """
        } else {
            tgLoad = """
                const device vec<T, 4>* src4 = (const device vec<T, 4>*)src;
                _Pragma("unroll")
                for (int it = 0; it < LOAD_ITERS; ++it) {
                  const int idx4 = it * TPG + int(tid);
                  if (idx4 < K4) {
                    float4 v = float4(src4[idx4]);
                    float xsum4 = (v.x + v.y) + (v.z + v.w);
                    xsum4 += simd_shuffle_xor(xsum4, 4);
                    xsum4 += simd_shuffle_xor(xsum4, 2);
                    xsum4 += simd_shuffle_xor(xsum4, 1);
                    float gmax = max(max(metal::abs(v.x), metal::abs(v.y)), max(metal::abs(v.z), metal::abs(v.w)));
                    gmax = max(gmax, simd_shuffle_xor(gmax, 4));
                    gmax = max(gmax, simd_shuffle_xor(gmax, 2));
                    gmax = max(gmax, simd_shuffle_xor(gmax, 1));
                    const float gscale = gmax > 512.0f ? (gmax * (1.0f / 512.0f)) : 1.0f;
                    const float invScale = gmax > 512.0f ? (512.0f / gmax) : 1.0f;
                    if ((lane & 7) == 0) {
                      const int g = idx4 >> 3;
                      xsum_tg[g] = xsum4;
                      gscale_tg[g] = gscale;
                    }
                    xs4[(lane & 7) * (G + 1) + (idx4 >> 3)] = half4(v * (lane & 4 ? 0.0625f * invScale : invScale));
                  }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                """
        }
        return """
            constexpr int G = K / 32;
            constexpr int ITERS = G / 32;
            constexpr int K4 = K / 4;
            constexpr int LOAD_ITERS = (K4 + TPG - 1) / TPG;
            threadgroup half4 xs4[TG_CACHE ? 8 * (G + 1) : 1];
            threadgroup float xsum_tg[TG_CACHE ? G : 1];
            threadgroup float gscale_tg[TG_CACHE ? G : 1];
            threadgroup float tg_part[TG_CACHE ? NSG : 1];
            if (TG_CACHE) {
              \(tgLoad)
            }
            const device uint4* W = (const device uint4*)w;
            const device half2* SM = (const device half2*)sm;
            float acc = 0.0f;
            \(paired ? "float acc2 = 0.0f;" : "")
            float ss = 0.0f;
            if (row < N) {
              _Pragma("unroll")
              for (int it = 0; it < ITERS; ++it) {
                const int g = it * 32 + int(lane);
                const size_t idx = size_t(row) * G + g;
                const uint4 wg = W[idx];
                const float2 m = float2(SM[idx]);
                \(paired ? """
                const size_t idx2 = size_t(N + row) * G + g;
                const uint4 wu = W[idx2];
                const float2 m2 = float2(SM[idx2]);
                """ : "")
                if (TG_CACHE) {
                  half4 xh[8];
                  _Pragma("unroll")
                  for (int i = 0; i < 8; ++i) xh[i] = xs4[i * (G + 1) + g];
                  const float xsum = xsum_tg[g];
                  const float gs = gscale_tg[g];
                  acc += (m.x * gs) * cohere_q4_dot_half4(wg, xh) + m.y * xsum;
                  \(paired ? "acc2 += (m2.x * gs) * cohere_q4_dot_half4(wu, xh) + m2.y * xsum;" : "")
                } else {
                  const device vec<T, 4>* xp = (const device vec<T, 4>*)(src + g * 32);
                  \(normalized ? "const device vec<T, 4>* nwp = (const device vec<T, 4>*)(norm_w + g * 32);" : "")
                  float4 xf[8];
                  float4 xs = 0.0f;
                  _Pragma("unroll")
                  for (int i = 0; i < 8; ++i) {
                    float4 v = float4(xp[i]);
                    \(embedWriteDirect)
                    \(normalized ? "ss += dot(v, v); v *= float4(nwp[i]);" : "")
                    xs += v;
                    xf[i] = i >= 4 ? v * 0.0625f : v;
                  }
                  const float xsum = (xs.x + xs.y) + (xs.z + xs.w);
                  acc += m.x * cohere_q4_dot_float4(wg, xf) + m.y * xsum;
                  \(paired ? "acc2 += m2.x * cohere_q4_dot_float4(wu, xf) + m2.y * xsum;" : "")
                }
              }
            }
            const float inv = (!TG_CACHE && \(normalized ? "true" : "false"))
                ? metal::precise::rsqrt(simd_sum(ss) / float(K) + COHERE_EPS)
                : 1.0f;
            acc = simd_sum(acc) * inv;
            \(paired ? "acc2 = simd_sum(acc2) * inv;" : "")

            """
    }

    private static func q8Body(input: MatvecInput, normalized: Bool, paired: Bool, skipInv: Bool) -> String {
        let needSS = normalized && !skipInv
        let embedWriteDirect = input == .embedding
            ? "if (tg == 0 && sg == 0) { device vec<T, 4>* xo = (device vec<T, 4>*)(x_out + k16 * 16); xo[0] = vec<T, 4>(x0); xo[1] = vec<T, 4>(x1); xo[2] = vec<T, 4>(x2); xo[3] = vec<T, 4>(x3); }"
            : ""
        return """
            constexpr int K16 = K / 16;
            constexpr int ITERS = K16 / 32;
            const device uint4* W = (const device uint4*)w;
            float acc = 0.0f;
            \(paired ? "float acc2 = 0.0f;" : "")
            float ss = 0.0f;
            if (row < N) {
              _Pragma("unroll")
              for (int it = 0; it < ITERS; ++it) {
                const int k16 = it * 32 + int(lane);
                const device vec<T, 4>* xp = (const device vec<T, 4>*)(src + k16 * 16);
                float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
                \(embedWriteDirect)
                \(needSS ? "ss += dot(x0, x0) + dot(x1, x1) + dot(x2, x2) + dot(x3, x3);" : "")
                \(normalized ? """
                const device vec<T, 4>* nwp = (const device vec<T, 4>*)(norm_w + k16 * 16);
                x0 *= float4(nwp[0]); x1 *= float4(nwp[1]); x2 *= float4(nwp[2]); x3 *= float4(nwp[3]);
                """ : "")
                const uint4 q = W[size_t(row) * K16 + k16];
                acc += dot(float4(as_type<char4>(q.x)), x0) + dot(float4(as_type<char4>(q.y)), x1)
                     + dot(float4(as_type<char4>(q.z)), x2) + dot(float4(as_type<char4>(q.w)), x3);
                \(paired ? """
                const uint4 q2 = W[size_t(N + row) * K16 + k16];
                acc2 += dot(float4(as_type<char4>(q2.x)), x0) + dot(float4(as_type<char4>(q2.y)), x1)
                      + dot(float4(as_type<char4>(q2.z)), x2) + dot(float4(as_type<char4>(q2.w)), x3);
                """ : "")
              }
            }
            const float inv = \(needSS ? "metal::precise::rsqrt(simd_sum(ss) / float(K) + COHERE_EPS)" : "1.0f");
            acc = simd_sum(acc) * inv * (row < N ? scales[row] : 0.0f);
            \(paired ? "acc2 = simd_sum(acc2) * inv * (row < N ? scales[N + row] : 0.0f);" : "")

            """
    }

    private static func denseBody(input: MatvecInput, normalized: Bool, paired: Bool) -> String {
        let embedWrite = input == .embedding
            ? """
            if (tg == 0 && sg == 0) {
              for (int it = 0; it < ITERS; ++it) {
                const int k8 = it * 32 + int(lane);
                device vec<T, 4>* xo = (device vec<T, 4>*)(x_out + k8 * 8);
                xo[0] = vec<T, 4>(xs[it][0]);
                xo[1] = vec<T, 4>(xs[it][1]);
              }
            }
            """
            : ""
        if normalized {
            // Rounded two-pass RMSNorm matching the reference's intermediate `T`
            // roundings (`round_T(norm_w * round_T(x * inv))`).
            return """
                constexpr int K4 = K / 4;
                constexpr int K8 = K / 8;
                constexpr int ITERS = K8 / 32;
                const device vec<T, 4>* W4 = (const device vec<T, 4>*)w;
                float4 xs[ITERS][2];
                float ss = 0.0f;
                for (int it = 0; it < ITERS; ++it) {
                  const int k8 = it * 32 + int(lane);
                  const device vec<T, 4>* xp = (const device vec<T, 4>*)(src + k8 * 8);
                  xs[it][0] = float4(xp[0]);
                  xs[it][1] = float4(xp[1]);
                  ss += dot(xs[it][0], xs[it][0]) + dot(xs[it][1], xs[it][1]);
                }
                \(embedWrite)
                const float inv = metal::precise::rsqrt(simd_sum(ss) / float(K) + COHERE_EPS);
                for (int it = 0; it < ITERS; ++it) {
                  const int k8 = it * 32 + int(lane);
                  const device vec<T, 4>* nwp = (const device vec<T, 4>*)(norm_w + k8 * 8);
                  const float4 nw0 = float4(nwp[0]), nw1 = float4(nwp[1]);
                  xs[it][0] = float4(vec<T, 4>(nw0 * float4(vec<T, 4>(xs[it][0] * inv))));
                  xs[it][1] = float4(vec<T, 4>(nw1 * float4(vec<T, 4>(xs[it][1] * inv))));
                }
                float acc = 0.0f;
                \(paired ? "float acc2 = 0.0f;" : "")
                if (row < N) {
                  for (int it = 0; it < ITERS; ++it) {
                    const int k8 = it * 32 + int(lane);
                    const size_t base = size_t(row) * K4 + k8 * 2;
                    acc += dot(float4(W4[base]), xs[it][0]) + dot(float4(W4[base + 1]), xs[it][1]);
                    \(paired ? """
                    const size_t base2 = size_t(N + row) * K4 + k8 * 2;
                    acc2 += dot(float4(W4[base2]), xs[it][0]) + dot(float4(W4[base2 + 1]), xs[it][1]);
                    """ : "")
                  }
                }
                acc = simd_sum(acc);
                \(paired ? "acc2 = simd_sum(acc2);" : "")

                """
        }
        return """
            constexpr int K4 = K / 4;
            constexpr int K8 = K / 8;
            constexpr int ITERS = K8 / 32;
            const device vec<T, 4>* W4 = (const device vec<T, 4>*)w;
            float acc = 0.0f;
            \(paired ? "float acc2 = 0.0f;" : "")
            if (row < N) {
              for (int it = 0; it < ITERS; ++it) {
                const int k8 = it * 32 + int(lane);
                const device vec<T, 4>* xp = (const device vec<T, 4>*)(src + k8 * 8);
                const float4 x0 = float4(xp[0]), x1 = float4(xp[1]);
                const size_t base = size_t(row) * K4 + k8 * 2;
                acc += dot(float4(W4[base]), x0) + dot(float4(W4[base + 1]), x1);
                \(paired ? """
                const size_t base2 = size_t(N + row) * K4 + k8 * 2;
                acc2 += dot(float4(W4[base2]), x0) + dot(float4(W4[base2 + 1]), x1);
                """ : "")
              }
            }
            acc = simd_sum(acc);
            \(paired ? "acc2 = simd_sum(acc2);" : "")

            """
    }

    private static let crossKVNormTransposeSource = """
        constexpr int PER = D / 32;
        const int t = int(threadgroup_position_in_grid.x);
        const int l = int(threadgroup_position_in_grid.y);
        const int cap = int(threadgroups_per_grid.x);
        const int h = int(simdgroup_index_in_threadgroup);
        const uint lane = thread_index_in_simdgroup;
        const int validFrames = stacked_shape[0];
        const size_t dstFrame = (((size_t(l) * H + h) * size_t(cap)) + t) * D;
        if (t >= validFrames) {
          for (int i = 0; i < PER; ++i) {
            keys[dstFrame + lane * PER + i] = static_cast<T>(0);
            values[dstFrame + lane * PER + i] = static_cast<T>(0);
          }
          return;
        }
        const size_t srcBase = (size_t(t) * L + l) * (2 * H * D);
        const device T* kIn = stacked + srcBase + h * D;
        const device T* vIn = stacked + srcBase + (H + h) * D;
        const device T* w = kn_w + l * D;
        float x[PER];
        float ss = 0.0f;
        _Pragma("unroll")
        for (int i = 0; i < PER; ++i) {
          x[i] = float(kIn[lane * PER + i]);
          ss += x[i] * x[i];
        }
        const float inv = metal::precise::rsqrt(simd_sum(ss) / float(D) + COHERE_EPS);
        _Pragma("unroll")
        for (int i = 0; i < PER; ++i) {
          const float normed = cohere_round<T>(float(w[lane * PER + i]) * cohere_round<T>(x[i] * inv));
          keys[dstFrame + lane * PER + i] = static_cast<T>(normed);
          values[dstFrame + lane * PER + i] = vIn[lane * PER + i];
        }
        """

    private static let cacheWriteSource = """
        const int idx = int(thread_position_in_grid.x);
        const int len = key_shape[2];
        const int total = HKV * len * D;
        if (idx >= total) return;
        const int d = idx % D;
        const int rem = idx / D;
        const int t = rem % len;
        const int kvh = rem / len;
        const int layer = layer_idx[0];
        const size_t dst = ((size_t(layer) * HKV + kvh) * L + t) * D + d;
        const_cast<device T*>(cache_k)[dst] = key[idx];
        const_cast<device T*>(cache_v)[dst] = value[idx];
        if (idx == 0) done[0] = dep[0];
        """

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
          _Pragma("unroll")
          for (int i = 0; i < PER; ++i) { x[i] = float(src[lane * PER + i]); ss += x[i] * x[i]; }
          const float inv = metal::precise::rsqrt(simd_sum(ss) / float(D) + COHERE_EPS);
          _Pragma("unroll")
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
        const int layer = layer_idx[0];
        threadgroup float q_tg[D];
        threadgroup float red[NSG * (D + 2)];
        // The caches are this decoder's own buffers: the new key and value go
        // straight into them. Both query heads of a key head write the same values.
        const size_t base = (size_t(layer) * HKV + kvh) * size_t(L) * D;
        device T* ck = const_cast<device T*>(cache_k) + base;
        device T* cv = const_cast<device T*>(cache_v) + base;
        if (sg < 2) {
          float x[PER];
          cohere_head_norm<T, D>(qkv + (sg == 0 ? h : HQ + kvh) * D, sg == 0 ? q_w : k_w, lane, x);
          // RoPE (rotate-half): dimension j pairs with j + D/2, on lane ^ 16.
          const bool upper = lane >= 16;
          _Pragma("unroll")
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
            _Pragma("unroll")
            for (int i = 0; i < PER; ++i) q_tg[lane * PER + i] = cohere_round<T>(x[i]) * scale;
          } else {
            _Pragma("unroll")
            for (int i = 0; i < PER; ++i) ck[size_t(pos) * D + lane * PER + i] = static_cast<T>(x[i]);
          }
        } else if (sg == 2) {
          _Pragma("unroll")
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
        const int layer = layer_idx[0];
        threadgroup float q_tg[D];
        threadgroup float red[NSG * (D + 2)];
        if (sg == 0) {
          float x[PER];
          cohere_head_norm<T, D>(q + h * D, q_w, lane, x);
          const float scale = metal::rsqrt(float(D)) * COHERE_LOG2E;
          _Pragma("unroll")
          for (int i = 0; i < PER; ++i) q_tg[lane * PER + i] = x[i] * scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const size_t base = (size_t(layer) * H + h) * size_t(capacity) * D;
        const float o = cohere_attend<T, D, NSG>(q_tg, keys + base, values + base, frames, tid, lane, sg, red);
        if (tid < uint(D)) out[h * D + tid] = static_cast<T>(o);
        """
}

/// A decoder matrix `(rows, cols)` as the step's products read it: the
/// checkpoint's dense weights, or their load-time repacked 8-bit / 4-bit form.
struct CohereDecoderMatrix {
    let rows: Int
    let cols: Int
    /// The activations' dtype: the dense weights' own.
    let dtype: DType
    /// Bits per weight when quantized (`4` or `8`), or `nil` for dense.
    let bits: Int?
    /// The kernel's weight inputs: `[w]` (dense), `[wq, scales]` (8-bit), or `[wq, sm]` (4-bit).
    let arrays: [MLXArray]

    init(_ weight: MLXArray, quantization: CohereDecoderQuantization?) {
        rows = weight.dim(0)
        cols = weight.dim(1)
        dtype = weight.dtype
        guard let quantization else {
            bits = nil
            arrays = [weight]
            return
        }
        bits = quantization.bits
        if quantization.bits == 4 {
            let groups = cols / 32
            arrays = CohereDecoderKernels.quantizeQ4Kernel(
                [weight],
                template: [("T", dtype), ("K", cols), ("N", rows)],
                grid: (groups, rows, 1),
                threadGroup: (min(groups, 32), min(rows, 8), 1),
                outputShapes: [[rows, cols / 8], [rows, groups, 2]],
                outputDTypes: [.uint32, .float16]
            )
        } else {
            arrays = CohereDecoderKernels.quantizeQ8Kernel(
                [weight],
                template: [("T", dtype), ("K", cols)],
                grid: (rows * 256, 1, 1),
                threadGroup: (256, 1, 1),
                outputShapes: [[rows, cols / 4], [rows]],
                outputDTypes: [.uint32, .float32]
            )
        }
    }

    /// What `load` evaluates. A quantized matrix does not hold the dense one.
    var tensors: [MLXArray] { arrays }

    /// `x · weightᵀ`, for the prompt prefill.
    func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard let bits else { return matmul(x, arrays[0].T) }
        return prefillProduct(x, residual: nil, bits: bits)
    }

    /// `residual + x · weightᵀ`, for the prompt prefill.
    func callAsFunction(_ x: MLXArray, residual: MLXArray) -> MLXArray {
        guard let bits else { return addMM(residual, x, arrays[0].T) }
        return prefillProduct(x, residual: residual, bits: bits)
    }

    private func prefillProduct(_ x: MLXArray, residual: MLXArray?, bits: Int) -> MLXArray {
        let m = x.size / cols
        let flatX = x.reshaped(m, cols)
        let flatRes = residual?.reshaped(m, rows) ?? flatX
        let kernel = bits == 4 ? CohereDecoderKernels.prefillQ4Kernel : CohereDecoderKernels.prefillQ8Kernel
        let rowGroups = (rows + 3) / 4
        let mGroups = (m + 7) / 8
        let out = kernel(
            arrays + [flatX, flatRes],
            template: [("T", dtype), ("K", cols), ("N", rows), ("HAS_RES", residual != nil)],
            grid: (rowGroups * 64, mGroups, 1),
            threadGroup: (64, 1, 1),
            outputShapes: [[m, rows]],
            outputDTypes: [dtype]
        )[0]
        return out.reshaped(Array(x.shape.dropLast()) + [rows])
    }
}

/// Load-time quantization of the decoder's matrices from the checkpoint's bf16
/// weights; nothing quantized is stored on disk.
struct CohereDecoderQuantization: Equatable {
    /// Quantized bit width: `8` (per-row symmetric int8) or `4` (group-32 split-half affine).
    let bits: Int

    /// 8-bit by default: per-row symmetric int8. `YUWP_COHERE_DECODER_BITS=4`
    /// selects group-32 split-half 4-bit weights; `16` keeps the checkpoint's
    /// dense bf16 weights. Any other value warns and keeps the default.
    static func choice(environment: [String: String] = ProcessInfo.processInfo.environment)
        -> CohereDecoderQuantization?
    {
        let value = environment["YUWP_COHERE_DECODER_BITS"]
        switch value {
        case "16": return nil
        case "4": return CohereDecoderQuantization(bits: 4)
        case nil, "8": return CohereDecoderQuantization(bits: 8)
        case let value?:
            fputs("[Cohere] YUWP_COHERE_DECODER_BITS=\(value) is not 4, 8 or 16; using 8\n", stderr)
            return CohereDecoderQuantization(bits: 8)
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
