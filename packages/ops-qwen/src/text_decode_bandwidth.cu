#include "sglang/decoder_cuda.cuh"
#include "sglang/ops/text_types.h"
#include "sglang/text/decode_proj.h"
#include "sglang/text/fp8_projection.cuh"
#include "sglang/text/text_cuda_primitives.cuh"
#include "sglang/text_ops.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <tuple>
#include <utility>
namespace sglang {
namespace {
using namespace text_kernel;
using Bf16 = __nv_bfloat16;
using u8 = std::uint8_t;
using sz = std::size_t;
constexpr int K = decoder::sm100_hidden_width;
constexpr int gate_tile = 4;
constexpr int gate_warps = 4;
constexpr int draft4_threads = 128;
constexpr int draft4_rows = 4;
constexpr int draft4_block_rows = draft4_rows * (draft4_threads / warp_width);
constexpr int wide_gate_rows = decoder::sm100_verify_packet_rows;
constexpr int max_gate_rows = decoder::sm100_verify_max_rows;
constexpr int head_warps = 4;
constexpr int head_lanes = std::tuple_size_v<decoder::DecodeHeadProjections>;
constexpr int local_gdn_ch = text_gdn_value_heads / 2;
static_assert(decoder::sm100_vocabulary_rows % draft4_block_rows == 0 &&
              K * 127 * 127 <= 2147483647 &&
              decoder::sm100_vocabulary_rows % (2 * block_warps) == 0);
__device__ float bf16x2_dot(unsigned l, unsigned r, float s) {
    s = fmaf(__uint_as_float(l << 16), __uint_as_float(r << 16), s);
    return fmaf(__uint_as_float(l & 0xffff0000U), __uint_as_float(r & 0xffff0000U), s);
}
struct Bf16Dot {
    float first = 0.0F;
    float second = 0.0F;
    __device__ void accumulate(uint4 l, uint4 r) {
        first = bf16x2_dot(l.z, r.z, bf16x2_dot(l.x, r.x, first));
        second = bf16x2_dot(l.w, r.w, bf16x2_dot(l.y, r.y, second));
    }
    __device__ float sum() const {
        return first + second;
    }
};
struct GdnGateWeights {
    const Bf16* b;
    const Bf16* a;
};
template <int Count> struct DraftHeadArguments {
    decoder::DraftInt8Projection rows[Count];
};
template <int Cap> struct VerifyGdnGateArguments {
    decoder::VerifyGdnGateRow rows[Cap];
    int count;
};
template <int Count> struct HeadBatchArguments {
    TextBf16Projection projections[Count];
};
__device__ void acc_bf16_pair(Bf16Dot& d, uint2 w, uint2 x) {
    asm("{ .reg .b64 sums, l, r;\nmov.b64 sums, {%0,%1};\n"
        "mov.b64 l, {%2,%3};\nmov.b64 r, {%4,%5};\nfma.rn.f32x2 sums, l, r, sums;\n"
        "mov.b64 l, {%6,%7};\nmov.b64 r, {%8,%9};\nfma.rn.f32x2 sums, l, r, sums;\n"
        "mov.b64 {%0,%1}, sums; }"
        : "+f"(d.first), "+f"(d.second)
        : "r"(w.x << 16), "r"(w.y << 16), "r"(x.x << 16), "r"(x.y << 16), "r"(w.x & 0xffff0000U),
          "r"(w.y & 0xffff0000U), "r"(x.x & 0xffff0000U), "r"(x.y & 0xffff0000U));
}
__device__ void acc_packed_gate(Bf16Dot& d, uint4 w, uint4 x) {
    acc_bf16_pair(d, make_uint2(w.x, w.y), make_uint2(x.x, x.y));
    acc_bf16_pair(d, make_uint2(w.z, w.w), make_uint2(x.z, x.w));
}
template <int Ch, bool FullTile>
__global__ void bf16_gdn_prefill_gates(GdnGateWeights w, const Bf16* input, int rows, Bf16* ob,
                                       Bf16* oa) {
    const auto lane = threadIdx.x % warp_width;
    const auto ch = (blockIdx.x * gate_warps) + (threadIdx.x / warp_width);
    const auto woff = static_cast<sz>(ch) * K;
    const auto r0 = static_cast<int>(blockIdx.y * gate_tile);
    Bf16Dot db[gate_tile];
    Bf16Dot da[gate_tile];
    const int n = FullTile ? gate_tile : min(gate_tile, rows - r0);
#pragma unroll 4
    for (auto c = lane * 8; c < K; c += warp_width * 8) {
        const uint4 wb = load_128(w.b + woff + c);
        const uint4 wa = load_128(w.a + woff + c);
#pragma unroll
        for (int i = 0; i < gate_tile; ++i) {
            if (!FullTile && i >= n)
                break;
            const uint4 x = load_128(input + (static_cast<std::ptrdiff_t>(r0 + i) * K) + c);
            acc_packed_gate(db[i], wb, x);
            acc_packed_gate(da[i], wa, x);
        }
    }
#pragma unroll
    for (int i = 0; i < gate_tile; ++i) {
        if (!FullTile && i >= n)
            break;
        const float rb = warp_sum(db[i].sum());
        const float ra = warp_sum(da[i].sum());
        if (lane == 0) {
            const auto off = ((r0 + i) * Ch) + ch;
            ob[off] = __float2bfloat16_rn(rb);
            oa[off] = __float2bfloat16_rn(ra);
        }
    }
}
__device__ void quantize_draft_head_row(const Bf16* src, u8* vals, float* max_out, int lane) {
    auto* dst = reinterpret_cast<std::int8_t*>(vals);
    float mx = 0;
    bool inv = false;
    for (int c = lane; c < K; c += warp_width) {
        const float v = __bfloat162float(src[c]);
        inv = inv || !isfinite(v);
        mx = fmaxf(mx, fabsf(v));
    }
    inv = __any_sync(warp_mask, static_cast<int>(inv)) != 0;
    mx = __shfl_sync(warp_mask, warp_max(mx), 0);
    const bool safe = mx >= 0x1p-120F && mx <= 0x1p120F;
    const float inv_mx = safe ? 127.0F / mx : 0;
    for (int c = lane; c < K; c += warp_width) {
        int q = 0;
        if (!inv && mx != 0) {
            const float v = __bfloat162float(src[c]);
            q = __float2int_rn(safe ? v * inv_mx : 127.0F * (v / mx));
        }
        dst[c] = static_cast<std::int8_t>(q);
    }
    if (lane == 0)
        *max_out = inv ? CUDART_NAN_F : mx;
}
__global__ void quantize_draft_head_rows(const Bf16* in, int rows, u8* vals, float* maxima) {
    const auto r =
        static_cast<int>((blockIdx.x * (blockDim.x / warp_width)) + (threadIdx.x / warp_width));
    if (r < rows) {
        const auto off = static_cast<sz>(r) * K;
        quantize_draft_head_row(in + off, vals + off, maxima + r,
                                static_cast<int>(threadIdx.x % warp_width));
    }
}
template <int Count>
__global__ void quantize_draft_head_batch(const __grid_constant__ DraftHeadArguments<Count> args) {
    const auto& r = args.rows[threadIdx.x / warp_width];
    quantize_draft_head_row(r.input, r.values, r.maximum,
                            static_cast<int>(threadIdx.x % warp_width));
}
__device__ int dot_signed_bytes(uint4 w, uint4 x, int s) {
    s = __dp4a(static_cast<int>(w.x), static_cast<int>(x.x), s);
    s = __dp4a(static_cast<int>(w.y), static_cast<int>(x.y), s);
    s = __dp4a(static_cast<int>(w.z), static_cast<int>(x.z), s);
    return __dp4a(static_cast<int>(w.w), static_cast<int>(x.w), s);
}
__device__ Bf16 draft_head_logit(int sum, float wm, float xm) {
    return __double2bfloat16(static_cast<double>(sum) * wm * xm / (127 * 127));
}
template <int Count>
__global__ void
draft_head_int8_batch_kernel(const u8* weights, const float* wmax,
                             const __grid_constant__ DraftHeadArguments<Count> args) {
    const auto lane = threadIdx.x % warp_width;
    const auto row = 2 * ((blockIdx.x * block_warps) + (threadIdx.x / warp_width));
    const auto* w = weights + (static_cast<sz>(row) * K);
    int s0[Count]{};
    int s1[Count]{};
    for (auto c = lane * 16; c < K; c += warp_width * 16) {
        const auto l = fp8_projection::load_fp8_weight(w + c);
        const auto r = fp8_projection::load_fp8_weight(w + K + c);
#pragma unroll
        for (int i = 0; i < Count; ++i) {
            const auto x = load_128(args.rows[i].values + c);
            s0[i] = dot_signed_bytes(l, x, s0[i]);
            s1[i] = dot_signed_bytes(r, x, s1[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < Count; ++i) {
        const auto a = static_cast<int>(__reduce_add_sync(warp_mask, s0[i]));
        const auto b = static_cast<int>(__reduce_add_sync(warp_mask, s1[i]));
        if (lane == 0) {
            const auto& p = args.rows[i];
            const float mx = *p.maximum;
            p.output[row] = draft_head_logit(a, wmax[row], mx);
            p.output[row + 1] = draft_head_logit(b, wmax[row + 1], mx);
        }
    }
}
__global__ __launch_bounds__(draft4_threads) void draft_head_int8_four_lane_kernel(
    const u8* weights, const float* maxima, const __grid_constant__ DraftHeadArguments<4> proj) {
    const auto lane = threadIdx.x % warp_width;
    const auto tok =
        draft4_rows * ((blockIdx.x * (draft4_threads / warp_width)) + (threadIdx.x / warp_width));
    const auto* w = weights + (static_cast<sz>(tok) * K);
    int acc[4][draft4_rows]{};
    for (auto c = lane * 16; c < K; c += warp_width * 16) {
        uint4 in[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
            in[i] = *reinterpret_cast<const uint4*>(proj.rows[i].values + c);
#pragma unroll
        for (int r = 0; r < draft4_rows; ++r) {
            const auto item = fp8_projection::load_fp8_weight(w + (static_cast<sz>(r) * K) + c);
#pragma unroll
            for (int i = 0; i < 4; ++i)
                acc[i][r] = dot_signed_bytes(item, in[i], acc[i][r]);
        }
    }
#pragma unroll
    for (int r = 0; r < draft4_rows; ++r) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const auto sum = static_cast<int>(__reduce_add_sync(warp_mask, acc[i][r]));
            if (lane == 0)
                proj.rows[i].output[tok + r] =
                    draft_head_logit(sum, maxima[tok + r], *proj.rows[i].maximum);
        }
    }
}
template <int Count>
cudaError_t launch_draft_head_batch(const u8* weights, const float* wmax,
                                    const decoder::DraftInt8Projection* rows, cudaStream_t stream,
                                    int vocab) {
    DraftHeadArguments<Count> batch{};
    std::copy_n(rows, Count, batch.rows);
    quantize_draft_head_batch<Count><<<1, Count * warp_width, 0, stream>>>(batch);
    if (const auto s = cudaGetLastError(); s != cudaSuccess)
        return s;
    if constexpr (Count == 4)
        draft_head_int8_four_lane_kernel<<<vocab / draft4_block_rows, draft4_threads, 0, stream>>>(
            weights, wmax, batch);
    else
        draft_head_int8_batch_kernel<Count>
            <<<vocab / (2 * block_warps), block_threads, 0, stream>>>(weights, wmax, batch);
    return cudaGetLastError();
}
template <int Ch>
__global__ void bf16_gdn_gates_kernel(GdnGateWeights w, const Bf16* in, Bf16* ob, Bf16* oa) {
    const bool gb = blockIdx.x < Ch;
    const auto row = blockIdx.x % Ch;
    const auto* wp = (gb ? w.b : w.a) + (static_cast<sz>(row) * K);
    Bf16Dot dot;
#pragma unroll 4
    for (auto c = threadIdx.x * 8; c < K; c += warp_width * 8)
        dot.accumulate(load_128(wp + c), load_128(in + c));
    const auto res = warp_sum(dot.sum());
    if (threadIdx.x == 0)
        (gb ? ob : oa)[row] = __float2bfloat16_rn(res);
}
template <int Cap, int Ch>
__global__ void bf16_gdn_verify_gates(GdnGateWeights w,
                                      const __grid_constant__ VerifyGdnGateArguments<Cap> args) {
    constexpr int packs = K / 8;
    __shared__ uint4 rw[packs];
    const bool gb = blockIdx.x < Ch;
    const auto ch = blockIdx.x % Ch;
    const auto* wp = (gb ? w.b : w.a) + (static_cast<sz>(ch) * K);
    for (sz p = threadIdx.x; p < packs; p += blockDim.x)
        rw[p] = load_128(wp + (p * 8));
    __syncthreads();
    const auto lane = threadIdx.x % warp_width;
    const auto ri = (blockIdx.y * (blockDim.x / warp_width)) + (threadIdx.x / warp_width);
    if constexpr (Cap > wide_gate_rows)
        if (ri >= static_cast<unsigned>(args.count))
            return;
    const auto row = args.rows[ri];
    Bf16Dot dot;
#pragma unroll 4
    for (auto p = lane; p < packs; p += warp_width)
        acc_packed_gate(dot, rw[p], load_128(row.input + (p * 8)));
    const float res = warp_sum(dot.sum());
    if (lane == 0)
        (gb ? row.output_b : row.output_a)[ch] = __float2bfloat16_rn(res);
}
template <int Count, int Warps>
__global__ void bf16_lm_head_kernel(const Bf16* weight, int rows,
                                    const __grid_constant__ HeadBatchArguments<Count> args) {
    const auto lane = threadIdx.x % warp_width;
    const auto row = static_cast<int>(2 * ((blockIdx.x * Warps) + (threadIdx.x / warp_width)));
    if (row >= rows)
        return;
    const auto* w = weight + (static_cast<sz>(row) * K);
    Bf16Dot dots[2][Count];
#pragma unroll 2
    for (auto c = lane * 8; c < K; c += warp_width * 8) {
        const auto w0 = fp8_projection::load_fp8_weight(w + c);
        const auto w1 = fp8_projection::load_fp8_weight(w + K + c);
#pragma unroll
        for (int i = 0; i < Count; ++i) {
            const auto x = load_128(args.projections[i].input + c);
            dots[0][i].accumulate(w0, x);
            dots[1][i].accumulate(w1, x);
        }
    }
#pragma unroll
    for (int off = 0; off < 2; ++off) {
#pragma unroll
        for (int i = 0; i < Count; ++i) {
            const auto v = warp_sum(dots[off][i].sum());
            if (lane == 0)
                args.projections[i].output[row + off] = __float2bfloat16_rn(v);
        }
    }
}
__global__ void quantize_fp8_warp(const Bf16* input, TextFp8Activation output) {
    static_assert(text_fp8_group_size == warp_width * 4);
    const auto lane = threadIdx.x;
    const auto idx = (static_cast<sz>(blockIdx.x) * warp_width) + lane;
    const auto b = reinterpret_cast<const uint2*>(input)[idx];
    const float v0 = __uint_as_float(b.x << 16);
    const float v1 = __uint_as_float(b.x & 0xffff0000U);
    const float v2 = __uint_as_float(b.y << 16);
    const float v3 = __uint_as_float(b.y & 0xffff0000U);
    const float mx = warp_max(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    float recip = 0.0F;
    if (lane == 0) {
        const float sc = __fdiv_rn(fmaxf(mx, quant_epsilon), fp8_max);
        output.scales[blockIdx.x] = sc;
        recip = __fdiv_rn(1.0F, sc);
    }
    recip = __shfl_sync(warp_mask, recip, 0);
    const auto lo =
        __nv_cvt_float2_to_fp8x2(make_float2(v0 * recip, v1 * recip), __NV_SATFINITE, __NV_E4M3);
    const auto hi =
        __nv_cvt_float2_to_fp8x2(make_float2(v2 * recip, v3 * recip), __NV_SATFINITE, __NV_E4M3);
    reinterpret_cast<std::uint32_t*>(output.values)[idx] =
        lo | (static_cast<std::uint32_t>(hi) << 16);
}
template <int Ch>
cudaError_t decode_bf16_gdn_gates_impl(const Bf16* wb, const Bf16* wa, const Bf16* in, int rows,
                                       int width, Bf16* ob, Bf16* oa, cudaStream_t st) {
    if (!wb || !wa || !in || !ob || !oa || rows <= 0 || width <= 0)
        return cudaErrorInvalidValue;
    if (rows != Ch || width != K || !aligned(wb, 16) || !aligned(wa, 16) || !aligned(in, 16)) {
        const auto s = text_bf16_gemv(wb, in, rows, width, ob, st);
        return s == cudaSuccess ? text_bf16_gemv(wa, in, rows, width, oa, st) : s;
    }
    bf16_gdn_gates_kernel<Ch><<<2 * Ch, warp_width, 0, st>>>({wb, wa}, in, ob, oa);
    return cudaGetLastError();
}
template <int Ch>
std::optional<cudaError_t> try_prefill_bf16_gdn_gates_impl(const Bf16* wb, const Bf16* wa,
                                                           const Bf16* in, int rows, Bf16* ob,
                                                           Bf16* oa, cudaStream_t st) {
    if (rows < 16 || rows > 65535 || !wb || !wa || !in || !ob || !oa || !aligned(wb, 16) ||
        !aligned(wa, 16) || !aligned(in, 16))
        return std::nullopt;
    static_assert(Ch % gate_warps == 0);
    const dim3 g(Ch / gate_warps, divide_up(rows, gate_tile));
    if (rows % gate_tile == 0)
        bf16_gdn_prefill_gates<Ch, true>
            <<<g, gate_warps * warp_width, 0, st>>>({wb, wa}, in, rows, ob, oa);
    else
        bf16_gdn_prefill_gates<Ch, false>
            <<<g, gate_warps * warp_width, 0, st>>>({wb, wa}, in, rows, ob, oa);
    return cudaGetLastError();
}
template <int Ch>
std::optional<cudaError_t> try_verify_bf16_gdn_gates_impl(const Bf16* wb, const Bf16* wa,
                                                          const decoder::VerifyGdnGateRow* rows,
                                                          int count, cudaStream_t st) {
    if (count < 2 || count > max_gate_rows || !rows || !wb || !wa || !aligned(wb, 16) ||
        !aligned(wa, 16))
        return std::nullopt;
    for (int i = 0; i < count; ++i)
        if (!rows[i].input || !rows[i].output_b || !rows[i].output_a || !aligned(rows[i].input, 16))
            return std::nullopt;
    const auto run = [&]<int Cap> {
        VerifyGdnGateArguments<Cap> args{};
        args.count = count;
        std::copy_n(rows, count, args.rows);
        const int pkt = count <= wide_gate_rows ? count : wide_gate_rows;
        bf16_gdn_verify_gates<Cap, Ch>
            <<<dim3(2 * Ch, divide_up(count, pkt)), pkt * warp_width, 0, st>>>({wb, wa}, args);
        return cudaGetLastError();
    };
    if (count > wide_gate_rows)
        return run.template operator()<max_gate_rows>();
    return count > text_fp8_max_batch ? run.template operator()<wide_gate_rows>()
                                      : run.template operator()<text_fp8_max_batch>();
}
}
std::optional<cudaError_t> decoder::try_prefill_bf16_gdn_gates(const Bf16* wb, const Bf16* wa,
                                                               const Bf16* in, int rows, Bf16* ob,
                                                               Bf16* oa, cudaStream_t st) {
    return try_prefill_bf16_gdn_gates_impl<text_gdn_value_heads>(wb, wa, in, rows, ob, oa, st);
}
std::optional<cudaError_t> decoder::try_prefill_bf16_gdn_gates_local(const Bf16* wb, const Bf16* wa,
                                                                     const Bf16* in, int rows,
                                                                     Bf16* ob, Bf16* oa,
                                                                     cudaStream_t st) {
    return try_prefill_bf16_gdn_gates_impl<local_gdn_ch>(wb, wa, in, rows, ob, oa, st);
}
cudaError_t decoder::decode_bf16_gdn_gates(const Bf16* wb, const Bf16* wa, const Bf16* in, int rows,
                                           int width, Bf16* ob, Bf16* oa, cudaStream_t st) {
    return decode_bf16_gdn_gates_impl<text_gdn_value_heads>(wb, wa, in, rows, width, ob, oa, st);
}
cudaError_t decoder::decode_bf16_gdn_gates_local(const Bf16* wb, const Bf16* wa, const Bf16* in,
                                                 int rows, int width, Bf16* ob, Bf16* oa,
                                                 cudaStream_t st) {
    return decode_bf16_gdn_gates_impl<local_gdn_ch>(wb, wa, in, rows, width, ob, oa, st);
}
std::optional<cudaError_t> decoder::try_verify_bf16_gdn_gates(const Bf16* wb, const Bf16* wa,
                                                              const VerifyGdnGateRow* rows,
                                                              int count, cudaStream_t st) {
    return try_verify_bf16_gdn_gates_impl<text_gdn_value_heads>(wb, wa, rows, count, st);
}
std::optional<cudaError_t> decoder::try_verify_bf16_gdn_gates_local(const Bf16* wb, const Bf16* wa,
                                                                    const VerifyGdnGateRow* rows,
                                                                    int count, cudaStream_t st) {
    return try_verify_bf16_gdn_gates_impl<local_gdn_ch>(wb, wa, rows, count, st);
}
cudaError_t decoder::decode_bf16_lm_head(const Bf16* weight, const Bf16* input, int rows, int width,
                                         Bf16* output, cudaStream_t stream) {
    if ((weight == nullptr) || (input == nullptr) || (output == nullptr) || rows <= 0 ||
        rows % 2 != 0 || width != K || !aligned(weight, 16) || !aligned(input, 16))
        return text_bf16_gemv(weight, input, rows, width, output, stream);
    bf16_lm_head_kernel<1, block_warps>
        <<<divide_up(rows, 2 * block_warps), block_threads, 0, stream>>>(
            weight, rows, HeadBatchArguments<1>{{{input, output}}});
    return cudaGetLastError();
}
cudaError_t decoder::quantize_draft_head_int8(const Bf16* input, int rows, u8* values,
                                              float* maxima, cudaStream_t stream) {
    if ((input == nullptr) || rows <= 0 || (values == nullptr) || (maxima == nullptr))
        return cudaErrorInvalidValue;
    const int warps = rows == 1 ? 1 : block_warps;
    quantize_draft_head_rows<<<divide_up(rows, warps), warp_width * warps, 0, stream>>>(
        input, rows, values, maxima);
    return cudaGetLastError();
}
cudaError_t decoder::decode_draft_head_int8(const u8* weight, const float* wmax, const Bf16* input,
                                            u8* vals, float* max_in, Bf16* out, cudaStream_t st,
                                            int vocab) {
    if ((weight == nullptr) || (wmax == nullptr) || (input == nullptr) || (out == nullptr) ||
        (vals == nullptr) || (max_in == nullptr) || vocab <= 0 || vocab % (2 * block_warps) != 0 ||
        !aligned(weight, 16) || !aligned(vals, 16))
        return cudaErrorInvalidValue;
    const DraftInt8Projection row{input, vals, max_in, out};
    return launch_draft_head_batch<1>(weight, wmax, &row, st, vocab);
}
cudaError_t decoder::decode_draft_head_int8_batch(const u8* weight, const float* wmax,
                                                  const DraftInt8Projection* rows, int count,
                                                  cudaStream_t st, int vocab) {
    if ((weight == nullptr) || (wmax == nullptr) || (rows == nullptr) || count < 1 ||
        count > draft_wave_rows || !aligned(weight, 16) || vocab <= 0 ||
        vocab % (2 * block_warps) != 0 || (count == 4 && vocab % draft4_block_rows != 0))
        return cudaErrorInvalidValue;
    for (int i = 0; i < count; ++i)
        if ((rows[i].input == nullptr) || (rows[i].values == nullptr) ||
            (rows[i].maximum == nullptr) || (rows[i].output == nullptr) ||
            !aligned(rows[i].values, 16))
            return cudaErrorInvalidValue;
    if (count == 4)
        return launch_draft_head_batch<4>(weight, wmax, rows, st, vocab);
    if (count == 3)
        return launch_draft_head_batch<3>(weight, wmax, rows, st, vocab);
    return count == 2 ? launch_draft_head_batch<2>(weight, wmax, rows, st, vocab)
                      : launch_draft_head_batch<1>(weight, wmax, rows, st, vocab);
}
cudaError_t decoder::decode_bf16_lm_head_batch(const Bf16* weight, int rows, int width,
                                               const DecodeHeadProjections& projections,
                                               cudaStream_t st) {
    bool fast =
        (weight != nullptr) && rows > 0 && rows % 2 == 0 && width == K && aligned(weight, 16);
    for (int i = 0; fast && i < head_lanes; ++i)
        fast = (projections[i].input != nullptr) && (projections[i].output != nullptr) &&
               aligned(projections[i].input, 16);
    if (!fast)
        return text_bf16_gemm(weight, rows, width, projections.data(), head_lanes, st);
    HeadBatchArguments<head_lanes> args{};
    std::copy_n(projections.data(), head_lanes, args.projections);
    bf16_lm_head_kernel<head_lanes, head_warps>
        <<<divide_up(rows, 2 * head_warps), warp_width * head_warps, 0, st>>>(weight, rows, args);
    return cudaGetLastError();
}
cudaError_t decoder::decode_quantize_fp8(const Bf16* input, int width, TextFp8Activation output,
                                         cudaStream_t st) {
    if ((input == nullptr) || (output.values == nullptr) || (output.scales == nullptr) ||
        width <= 0 || width % text_fp8_group_size != 0 || !aligned(input, alignof(uint2)) ||
        !aligned(output.values, alignof(std::uint32_t)))
        return text_quantize_fp8(input, width, output, st);
    quantize_fp8_warp<<<text_fp8_group_count(width), warp_width, 0, st>>>(input, output);
    return cudaGetLastError();
}
}
