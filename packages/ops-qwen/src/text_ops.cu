#include "sglang/decoder_cuda.cuh"
#include "sglang/ops/cuda_status.h"
#include "sglang/ops/text_types.h"
#include "sglang/text/mtp/draft_stream.h"
#include "sglang/text/quantization/quantize_warp.cuh"
#include "sglang/text/text_cuda_primitives.cuh"
#include "sglang/text_ops.h"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <utility>
namespace sglang {
namespace {
using namespace text_kernel;
using bf16 = __nv_bfloat16;
using sz = std::size_t;
using pd = std::ptrdiff_t;
using Cand = TextLogitCandidate;
constexpr int NF = -2, SW = decoder::sm100_hidden_width, SI = 2 * SW, SR = 4;
constexpr int W = warp_width, BW = block_warps, BT = block_threads, G = text_fp8_group_size;
static_assert(SW % BW == 0);
struct DecodePos {
    int *pos, *rot;
};
struct MatShape {
    int ow, iw;
};
struct GemvIn {
    const bf16 *w, *in;
};
struct SeedThr {
    int row, lane;
};
template <int N> struct Bf16Projs {
    TextBf16Projection entries[N];
};
struct QFp8Batch {
    TextFp8QuantizeRow rows[decoder::sm100_draft_batch_lanes];
};
struct EmbToks {
    int ids[text_embedding_max_rows];
};
struct EmbShape {
    int vocab, width;
};
__global__ void set_decode_position_kernel(int* pos, int v, int* rot, int rv) {
    *pos = v;
    if (rot != nullptr)
        *rot = rv;
}
__global__ void advance_decode_position_kernel(DecodePos p) {
    ++*p.pos;
    ++*p.rot;
}
__device__ float bf16x2_dot(unsigned l, unsigned r, float s) {
    s = fmaf(__uint_as_float(l << 16), __uint_as_float(r << 16), s);
    return fmaf(__uint_as_float(l & 0xffff0000U), __uint_as_float(r & 0xffff0000U), s);
}
__device__ void bf16x8_dot(uint4 l, uint4 r, float& s0, float& s1) {
    s0 = bf16x2_dot(l.z, r.z, bf16x2_dot(l.x, r.x, s0));
    s1 = bf16x2_dot(l.w, r.w, bf16x2_dot(l.y, r.y, s1));
}
__global__ void bf16_gemv_kernel(GemvIn in, MatShape sh, bf16* out) {
    const auto* x = in.in + (static_cast<sz>(blockIdx.y) * sh.iw);
    out += static_cast<sz>(blockIdx.y) * sh.ow;
    const sz lane = threadIdx.x % W;
    const int row = static_cast<int>((blockIdx.x * BW) + (threadIdx.x / W));
    if (row >= sh.ow)
        return;
    const auto* rw = in.w + (static_cast<sz>(row) * sh.iw);
    float s0 = 0.0F;
    float s1 = 0.0F;
    for (sz c = static_cast<sz>(lane) * 8; c < static_cast<sz>(sh.iw); c += static_cast<sz>(W) * 8)
        bf16x8_dot(load_128(rw + c), load_128(x + c), s0, s1);
    const float sum = warp_sum(s0 + s1);
    if (lane == 0)
        out[row] = __float2bfloat16_rn(sum);
}
template <int R> __device__ void seed_dot(GemvIn in, bf16* out, SeedThr t) {
    const auto* rw = in.w + static_cast<pd>(t.row * SI);
    float s0[R]{};
    float s1[R]{};
    for (int c = t.lane * 8; c < SI; c += W * 8) {
        const uint4 lhs = load_128(rw + c);
#pragma unroll
        for (int i = 0; i < R; ++i)
            bf16x8_dot(lhs, load_128(in.in + static_cast<pd>(i * SI) + c), s0[i], s1[i]);
    }
#pragma unroll
    for (int i = 0; i < R; ++i) {
        const float sum = warp_sum(s0[i] + s1[i]);
        if (t.lane == 0)
            out[(i * SW) + t.row] = __float2bfloat16_rn(sum);
    }
}
__global__ void bf16_seed_grouped_gemv_kernel(GemvIn in, int grps, bf16* out) {
    const int grp = static_cast<int>(blockIdx.y);
    const bool full = grp < grps;
    const int first = full ? grp * SR : (grps * SR) + (grp - grps);
    const SeedThr t{
        static_cast<int>((blockIdx.x * BW) + (threadIdx.x / W)),
        static_cast<int>(threadIdx.x % W),
    };
    in.in += static_cast<pd>(first * SI);
    out += static_cast<pd>(first * SW);
    if (full)
        seed_dot<SR>(in, out, t);
    else
        seed_dot<1>(in, out, t);
}
template <int N>
__global__ void bf16_batch_packed_kernel(const bf16* w, MatShape sh, Bf16Projs<N> b) {
    const sz lane = threadIdx.x % W;
    const int row = static_cast<int>((blockIdx.x * BW) + (threadIdx.x / W));
    if (row >= sh.ow)
        return;
    const auto* rw = w + (static_cast<sz>(row) * sh.iw);
    float s0[N]{};
    float s1[N]{};
    for (sz c = static_cast<sz>(lane) * 8; c < static_cast<sz>(sh.iw);
         c += static_cast<sz>(W) * 8) {
        const uint4 lhs = load_128(rw + c);
#pragma unroll
        for (int i = 0; i < N; ++i)
            bf16x8_dot(lhs, load_128(b.entries[i].input + c), s0[i], s1[i]);
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const float sum = warp_sum(s0[i] + s1[i]);
        if (lane == 0)
            b.entries[i].output[row] = __float2bfloat16_rn(sum);
    }
}
template <int N>
cudaError_t launch_bf16_b(const bf16* w, MatShape sh, const TextBf16Projection* ps,
                          cudaStream_t st) {
    Bf16Projs<N> b{};
    std::copy_n(ps, N, b.entries);
    bf16_batch_packed_kernel<N><<<divide_up(sh.ow, BW), BT, 0, st>>>(w, sh, b);
    return cudaGetLastError();
}
template <bool Swi>
__device__ __forceinline__ void q_fp8_grp(const bf16* in, int w, TextFp8Activation out,
                                          const bf16* up) {
    __shared__ float wmax[G / W], recip;
    const auto lane = threadIdx.x % W;
    const auto warp = threadIdx.x / W;
    const auto col = (static_cast<sz>(blockIdx.x) * G) + threadIdx.x;
    const bool ok = col < static_cast<sz>(w);
    const float v = ok ? __bfloat162float(Swi ? swiglu({in[col], up[col]}) : in[col]) : 0.0F;
    const float mx = warp_max(fabsf(v));
    if (lane == 0)
        wmax[warp] = mx;
    __syncthreads();
    if (threadIdx.x == 0) {
        float amax = quant_epsilon;
        for (const float wm : wmax)
            amax = fmaxf(amax, wm);
        const float sc = __fdiv_rn(amax, fp8_max);
        out.scales[blockIdx.x] = sc;
        recip = __fdiv_rn(1.0F, sc);
    }
    __syncthreads();
    if (ok)
        out.values[col] = __nv_cvt_float_to_fp8(v * recip, __NV_SATFINITE, __NV_E4M3);
}
template <bool Swi = false>
__global__ void quantize_fp8_kernel(const bf16* in, int w, TextFp8Activation out, const bf16* up) {
    const auto off = static_cast<sz>(blockIdx.y) * w;
    in += off;
    if constexpr (Swi)
        up += off;
    out.values += off;
    out.scales += static_cast<sz>(blockIdx.y) * gridDim.x;
    q_fp8_grp<Swi>(in, w, out, up);
}
__global__ void quantize_fp8_batch_kernel(QFp8Batch b, int w) {
    const auto r = b.rows[blockIdx.y];
    q_fp8_grp<false>(r.input, w, r.output, nullptr);
}
template <bool Swi>
__global__ void prefill_quantize_warp(const bf16* in, const bf16* up, int w,
                                      TextFp8Activation out) {
    const auto off = static_cast<sz>(blockIdx.y) * w;
    in += off;
    if constexpr (Swi)
        up += off;
    out.values += off;
    out.scales += off / G;
    quantize_warp<Swi>({in, up}, w, out);
}
__global__ void swiglu_kernel(const bf16* g, const bf16* u, int w, bf16* out) {
    if (const auto c = (static_cast<sz>(blockIdx.x) * blockDim.x) + threadIdx.x;
        c < static_cast<sz>(w))
        out[c] = swiglu({g[c], u[c]});
}
template <bool Fin> __device__ Cand best_cand(Cand a, Cand b) {
    if constexpr (Fin)
        if (a.token_id == NF || b.token_id == NF)
            return {-CUDART_INF_F, NF};
    return (b.token_id >= 0 && (a.token_id < 0 || b.score > a.score ||
                                (b.score == a.score && b.token_id < a.token_id)))
               ? b
               : a;
}
template <bool Fin> __device__ Cand warp_best(Cand b) {
    for (int o = W / 2; o > 0; o /= 2)
        b = best_cand<Fin>(b, {
                                  __shfl_down_sync(warp_mask, b.score, o),
                                  __shfl_down_sync(warp_mask, b.token_id, o),
                              });
    return b;
}
template <bool Fin> __device__ void store_best(Cand b, Cand* out) {
    __shared__ Cand wc[BW];
    const auto lane = threadIdx.x % W;
    const auto warp = threadIdx.x / W;
    b = warp_best<Fin>(b);
    if (lane == 0)
        wc[warp] = b;
    __syncthreads();
    if (warp == 0) {
        b = warp_best<Fin>(lane < BW ? wc[lane] : Cand{-CUDART_INF_F, -1});
        if (lane == 0)
            *out = b;
    }
}
template <typename S, bool Fin> __device__ void tile_best(const S* logits, int vocab, Cand* scr) {
    const unsigned st = blockIdx.x * text_argmax_tile;
    Cand best{-CUDART_INF_F, -1};
    for (unsigned i = threadIdx.x; i < text_argmax_tile; i += BT) {
        const unsigned tok = st + i;
        if (tok >= static_cast<unsigned>(vocab))
            continue;
        const auto sc = float(logits[tok]);
        if constexpr (Fin)
            if (!isfinite(sc)) {
                best = {-CUDART_INF_F, NF};
                break;
            }
        if (!isnan(sc))
            best = best_cand<Fin>(best, {sc, static_cast<int>(tok)});
    }
    store_best<Fin>(best, scr + blockIdx.x);
}
template <bool Fin> __device__ void fin_best(const Cand* scr, int n, Cand* out) {
    Cand best{-CUDART_INF_F, -1};
    for (int i = static_cast<int>(threadIdx.x); i < n; i += BT)
        best = best_cand<Fin>(best, scr[i]);
    store_best<Fin>(best, out);
}
template <typename S, bool Fin>
__global__ void argmax_tiles_kernel(const S* logits, int vocab, Cand* scr) {
    tile_best<S, Fin>(logits, vocab, scr);
}
template <bool Fin> __global__ void argmax_finish_kernel(const Cand* scr, int n, Cand* out) {
    fin_best<Fin>(scr, n, out);
}
template <bool Fin>
__global__ void draft_argmax_tiles(const __grid_constant__ decoder::DraftArgmaxRows rows, int w) {
    const auto& r = rows.rows[blockIdx.y];
    tile_best<bf16, Fin>(r.logits, w, r.scratch);
}
template <bool Fin>
__global__ void draft_argmax_finish(const __grid_constant__ decoder::DraftArgmaxRows rows, int t) {
    const auto& r = rows.rows[blockIdx.x];
    fin_best<Fin>(r.scratch, t, r.winner);
}
template <bool Fin = false, typename S>
cudaError_t launch_argmax(const S* logits, int vocab, Cand* scr, Cand* out, cudaStream_t st) {
    if (!logits || !scr || !out || scr == out || vocab <= 0)
        return cudaErrorInvalidValue;
    const int n = text_argmax_scratch_count(vocab);
    argmax_tiles_kernel<S, Fin><<<n, BT, 0, st>>>(logits, vocab, scr);
    if (const auto s = cudaGetLastError(); s != cudaSuccess)
        return s;
    argmax_finish_kernel<Fin><<<1, BT, 0, st>>>(scr, n, out);
    return cudaGetLastError();
}
__device__ void copy_cols(const bf16* src, bf16* dst, int w) {
    if (const auto c = (static_cast<sz>(blockIdx.x) * blockDim.x) + threadIdx.x;
        c < static_cast<sz>(w))
        dst[c] = src[c];
}
__global__ void embedding_kernel(const bf16* row, int w, bf16* out) {
    copy_cols(row, out, w);
}
__global__ void embedding_rows_kernel(const bf16* wts, int w, const __grid_constant__ EmbToks t,
                                      bf16* out) {
    copy_cols(wts + (static_cast<sz>(t.ids[blockIdx.y]) * w),
              out + (static_cast<sz>(blockIdx.y) * w), w);
}
__global__ void decode_embedding_kernel(const bf16* wts, EmbShape sh, const Cand* prev, bf16* out) {
    const int tok = prev->token_id;
    copy_cols(wts + (static_cast<sz>(tok >= 0 && tok < sh.vocab ? tok : 0) * sh.width), out,
              sh.width);
}
}
cudaError_t decoder::set_decode_position(int* pos, int v, cudaStream_t st, int* rot, int rv) {
    set_decode_position_kernel<<<1, 1, 0, st>>>(pos, v, rot, rv);
    return cudaGetLastError();
}
cudaError_t decoder::advance_decode_position(int* pos, int* rot, cudaStream_t st) {
    advance_decode_position_kernel<<<1, 1, 0, st>>>({pos, rot});
    return cudaGetLastError();
}
cudaError_t text_bf16_gemv(const bf16* w, const bf16* in, int ow, int iw, bf16* out,
                           cudaStream_t st) {
    if ((w == nullptr) || (in == nullptr) || (out == nullptr) || ow <= 0 || iw <= 0 ||
        iw % 8 != 0 || !aligned(w, 16) || !aligned(in, 16))
        return cudaErrorInvalidValue;
    bf16_gemv_kernel<<<divide_up(ow, BW), BT, 0, st>>>({w, in}, {ow, iw}, out);
    return cudaGetLastError();
}
cudaError_t text_bf16_gemv_rows(const bf16* w, const bf16* in, int ow, int iw, int rows, bf16* out,
                                cudaStream_t st) {
    if ((w == nullptr) || (in == nullptr) || (out == nullptr) || ow <= 0 || iw <= 0 || rows <= 0 ||
        rows > 65535 || iw % 8 != 0 || !aligned(w, 16) || !aligned(in, 16))
        return cudaErrorInvalidValue;
    if (ow == SW && iw == SI && rows >= 32 && rows <= 128) {
        const int grps = rows / SR;
        bf16_seed_grouped_gemv_kernel<<<dim3(SW / BW, grps + (rows % SR)), BT, 0, st>>>({w, in},
                                                                                        grps, out);
        return cudaGetLastError();
    }
    bf16_gemv_kernel<<<dim3(divide_up(ow, BW), rows), BT, 0, st>>>({w, in}, {ow, iw}, out);
    return cudaGetLastError();
}
cudaError_t text_bf16_gemm(const bf16* w, int ow, int iw, const TextBf16Projection* ps, int cnt,
                           cudaStream_t st) {
    const bool exact =
        (cnt == decoder::sm100_wide_draft_lanes || cnt == decoder::sm100_draft_rows) && ow == SW &&
        iw == SI;
    if ((w == nullptr) || (ps == nullptr) || ow <= 0 || iw <= 0 || cnt < 1 ||
        (cnt > text_fp8_max_batch && !exact))
        return cudaErrorInvalidValue;
    bool packed = iw % 8 == 0 && aligned(w, 16);
    for (int i = 0; i < cnt; ++i) {
        if ((ps[i].input == nullptr) || (ps[i].output == nullptr))
            return cudaErrorInvalidValue;
        packed = packed && aligned(ps[i].input, 16);
    }
    if (packed) {
        auto run = [&]<int N> { return launch_bf16_b<N>(w, {ow, iw}, ps, st); };
        switch (cnt) {
        case decoder::sm100_draft_rows:
            return run.template operator()<decoder::sm100_draft_rows>();
        case decoder::sm100_wide_draft_lanes:
            return run.template operator()<decoder::sm100_wide_draft_lanes>();
        case 5:
            return run.template operator()<5>();
        case 4:
            return run.template operator()<4>();
        case 3:
            return run.template operator()<3>();
        case 2:
            return run.template operator()<2>();
        default:
            break;
        }
    }
    for (int i = 0; i < cnt; ++i)
        if (const auto s = text_bf16_gemv(w, ps[i].input, ow, iw, ps[i].output, st);
            s != cudaSuccess)
            return s;
    return cudaSuccess;
}
cudaError_t text_quantize_fp8(const bf16* in, int w, TextFp8Activation out, cudaStream_t st) {
    if ((in == nullptr) || (out.values == nullptr) || (out.scales == nullptr) || w <= 0)
        return cudaErrorInvalidValue;
    quantize_fp8_kernel<<<text_fp8_group_count(w), G, 0, st>>>(in, w, out, nullptr);
    return cudaGetLastError();
}
cudaError_t text_quantize_fp8(const TextFp8QuantizeRow* rows, int cnt, int w, cudaStream_t st) {
    if ((rows == nullptr) || cnt < 1 || cnt > decoder::sm100_draft_batch_lanes || w < 1)
        return cudaErrorInvalidValue;
    QFp8Batch b{};
    for (int r = 0; r < cnt; ++r) {
        if ((rows[r].input == nullptr) || (rows[r].output.values == nullptr) ||
            (rows[r].output.scales == nullptr))
            return cudaErrorInvalidValue;
        b.rows[r] = rows[r];
    }
    quantize_fp8_batch_kernel<<<dim3(text_fp8_group_count(w), cnt), G, 0, st>>>(b, w);
    return cudaGetLastError();
}
cudaError_t text_quantize_fp8_rows(const bf16* in, int w, int rows, TextFp8Activation out,
                                   cudaStream_t st) {
    if ((in == nullptr) || (out.values == nullptr) || (out.scales == nullptr) || w <= 0 ||
        rows <= 0 || rows > 65535)
        return cudaErrorInvalidValue;
    if (w % G == 0 && aligned(in, alignof(__nv_bfloat162)) &&
        aligned(out.values, alignof(__nv_fp8x4_storage_t))) {
        prefill_quantize_warp<false>
            <<<dim3(divide_up(w / G, BW), rows), BT, 0, st>>>(in, nullptr, w, out);
        return cudaGetLastError();
    }
    quantize_fp8_kernel<<<dim3(text_fp8_group_count(w), rows), G, 0, st>>>(in, w, out, nullptr);
    return cudaGetLastError();
}
cudaError_t decoder::tensor_core_prefill_swiglu_quantize(const bf16* g, const bf16* u, int w,
                                                         int rows, TextFp8Activation act,
                                                         cudaStream_t st) {
    const auto grps = static_cast<std::int64_t>(rows) * (w / G);
    if ((rows >= 256 || grps >= 4096) && w % G == 0 && aligned(g, alignof(__nv_bfloat162)) &&
        aligned(u, alignof(__nv_bfloat162)) && aligned(act.values, alignof(__nv_fp8x4_storage_t))) {
        prefill_quantize_warp<true><<<dim3(divide_up(w / G, BW), rows), BT, 0, st>>>(g, u, w, act);
        return cudaGetLastError();
    }
    quantize_fp8_kernel<true><<<dim3(text_fp8_group_count(w), rows), G, 0, st>>>(g, w, act, u);
    return cudaGetLastError();
}
cudaError_t text_swiglu(const bf16* g, const bf16* u, int w, bf16* out, cudaStream_t st) {
    if ((g == nullptr) || (u == nullptr) || (out == nullptr) || w <= 0)
        return cudaErrorInvalidValue;
    swiglu_kernel<<<divide_up(w, BT), BT, 0, st>>>(g, u, w, out);
    return cudaGetLastError();
}
cudaError_t text_argmax(const bf16* l, int v, Cand* s, Cand* o, cudaStream_t st) {
    return launch_argmax(l, v, s, o, st);
}
cudaError_t text_argmax(const float* l, int v, Cand* s, Cand* o, cudaStream_t st) {
    return launch_argmax(l, v, s, o, st);
}
cudaError_t text_argmax_finite(const bf16* l, int v, Cand* s, Cand* o, cudaStream_t st) {
    return launch_argmax<true>(l, v, s, o, st);
}
cudaError_t decoder::draft_argmax_wave(DraftArgmaxRows rows, int cnt, int w, bool fin,
                                       cudaStream_t st) {
    if (cnt < 2 || cnt > draft_wave_rows || w <= 0)
        return cudaErrorInvalidValue;
    for (int i = 0; i < cnt; ++i)
        if ((rows.rows[i].logits == nullptr) || (rows.rows[i].scratch == nullptr) ||
            (rows.rows[i].winner == nullptr) || rows.rows[i].scratch == rows.rows[i].winner)
            return cudaErrorInvalidValue;
    const int tiles = text_argmax_scratch_count(w);
    auto run = [&]<bool F> {
        draft_argmax_tiles<F><<<dim3(tiles, cnt), BT, 0, st>>>(rows, w);
        if (const auto s = cudaGetLastError(); s != cudaSuccess)
            return s;
        draft_argmax_finish<F><<<cnt, BT, 0, st>>>(rows, tiles);
        return cudaGetLastError();
    };
    return fin ? run.template operator()<true>() : run.template operator()<false>();
}
cudaError_t text_embedding(const bf16* wts, int vocab, int w, int tok, bf16* out, cudaStream_t st) {
    if ((wts == nullptr) || (out == nullptr) || w <= 0 || tok < 0 || tok >= vocab)
        return cudaErrorInvalidValue;
    embedding_kernel<<<divide_up(w, BT), BT, 0, st>>>(wts + (static_cast<sz>(tok) * w), w, out);
    return cudaGetLastError();
}
cudaError_t text_embedding_rows(const bf16* wts, int vocab, int w, const int* toks, int cnt,
                                bf16* out, cudaStream_t st) {
    if ((wts == nullptr) || (toks == nullptr) || (out == nullptr) || vocab <= 0 || w <= 0 ||
        cnt <= 0 || cnt > text_embedding_max_rows)
        return cudaErrorInvalidValue;
    EmbToks b{};
    std::copy_n(toks, cnt, b.ids);
    if (std::any_of(b.ids, b.ids + cnt, [vocab](int t) { return t < 0 || t >= vocab; }))
        return cudaErrorInvalidValue;
    embedding_rows_kernel<<<dim3(divide_up(w, BT), cnt), BT, 0, st>>>(wts, w, b, out);
    return cudaGetLastError();
}
cudaError_t decoder::decode_embedding(const bf16* wts, int vocab, int w, const Cand* prev,
                                      bf16* out, cudaStream_t st) {
    if ((wts == nullptr) || (prev == nullptr) || (out == nullptr) || vocab <= 0 || w <= 0)
        return cudaErrorInvalidValue;
    decode_embedding_kernel<<<divide_up(w, BT), BT, 0, st>>>(wts, {vocab, w}, prev, out);
    return cudaGetLastError();
}
}
