#include "sglang/decoder_cuda.cuh"
#include "sglang/text/bf16_head_projection.h"
#include "sglang/text/decode_proj.h"
#include "sglang/text/fp8_projection.cuh"
#include "sglang/text/mtp/draft_stream.h"
#include "sglang/text/target_fp8.h"
#include "sglang/text/text_cuda_primitives.cuh"
#include "sglang/text_ops.h"
#include <algorithm>
#include <cuda_fp8.h>
namespace sglang {
namespace {
using namespace text_kernel;
using namespace fp8_projection;
using u8 = std::uint8_t;
using u16 = std::uint16_t;
using bf16 = __nv_bfloat16;
using sz = std::size_t;
using pd = std::ptrdiff_t;
constexpr int G = text_fp8_group_size, W = warp_width, PW = fp8_packed_warps,
              GPW = fp8_groups_per_warp, PB = fp8_pack_bytes, LPG = W / GPW, head_max = 32,
              head_wlim = 1 << 28, head_wq = 64, head_pw = 16 / sizeof(bf16);
template <typename T, int N> struct Arr {
    T e[N];
};
struct Fp8MatrixShape {
    int out_width, in_width, groups;
};
struct RowShape {
    int out_width, in_width, groups, rows, tiles;
};
struct Fp8PrefillMatrix {
    const u8* weight;
    const bf16* scales;
    bf16* output;
};
struct TileCoords {
    int first, row, lane;
};
__device__ float fp8x4_dot(unsigned lhs, unsigned rhs, float sum) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const auto sh = static_cast<unsigned>(p * 16);
        const auto l = __nv_cvt_fp8x2_to_halfraw2(static_cast<u16>(lhs >> sh), __NV_E4M3);
        const auto r = __nv_cvt_fp8x2_to_halfraw2(static_cast<u16>(rhs >> sh), __NV_E4M3);
        asm("fma.rn.f32.f16 %0, %1, %2, %0;" : "+f"(sum) : "h"(l.x), "h"(r.x));
        asm("fma.rn.f32.f16 %0, %1, %2, %0;" : "+f"(sum) : "h"(l.y), "h"(r.y));
    }
    return sum;
}
__device__ __forceinline__ float fp8_pack_dot(uint4 l, uint4 r) {
    return fp8x4_dot(l.y, r.y, fp8x4_dot(l.x, r.x, 0.0F)) +
           fp8x4_dot(l.w, r.w, fp8x4_dot(l.z, r.z, 0.0F));
}
bool supports_wide_fp8(const u8* w, TextFp8ActivationView in, int iw) {
    return iw % (GPW * G) == 0 && aligned(w, PB) && aligned(in.values, PB);
}
}
namespace fp8_projection {
__device__ __inline_hint__ uint4 load_fp8_weight(const void* addr) {
    uint4 b;
    asm("ld.global.cs.v4.b32 {%0, %1, %2, %3}, [%4];"
        : "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
        : "l"(__cvta_generic_to_global(addr))
        : "memory");
    return b;
}
}
namespace {
template <int N>
__global__ void fp8_batch_packed_kernel(const u8* w, const bf16* ws, Fp8MatrixShape sh,
                                        Arr<TextFp8Projection, N> proj) {
    const auto [ow, iw, groups] = sh;
    const int lane = static_cast<int>(threadIdx.x % W);
    const int row = static_cast<int>((blockIdx.x * PW) + (threadIdx.x / W));
    if (row >= ow)
        return;
    const auto* rw = w + (static_cast<sz>(row) * iw);
    const auto* rs = ws + (static_cast<sz>(row / G) * groups);
    float sums[N]{};
    for (int g = 0; g < groups; g += GPW) {
        const auto col = (static_cast<sz>(g) * G) + (static_cast<sz>(lane) * PB);
        const uint4 lhs = load_fp8_weight(rw + col);
        const int si = g + (lane / LPG);
        const float wsc = __bfloat162float(rs[si]);
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const auto in = proj.e[i].input;
            sums[i] =
                fmaf(fp8_pack_dot(lhs, load_128(in.values + col)) * in.scales[si], wsc, sums[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < N; ++i)
        if (const float s = warp_sum(sums[i]); lane == 0)
            proj.e[i].output[row] = __float2bfloat16_rn(s);
}
template <int N>
CuErr launch_fp8_batch(const u8* w, const bf16* ws, int ow, int iw, const TextFp8Projection* proj,
                       CuSt st) {
    Arr<TextFp8Projection, N> b{};
    std::copy_n(proj, N, b.e);
    fp8_batch_packed_kernel<N>
        <<<divide_up(ow, PW), PW * W, 0, st>>>(w, ws, {ow, iw, text_fp8_group_count(iw)}, b);
    return cudaGetLastError();
}
template <int... Ks>
bool dispatch_fp8_batch(int n, const u8* w, const bf16* ws, int ow, int iw,
                        const TextFp8Projection* proj, CuSt st, CuErr& err) {
    auto step = [&]<int K> {
        if (n != K)
            return false;
        err = launch_fp8_batch<K>(w, ws, ow, iw, proj, st);
        return true;
    };
    return (step.template operator()<Ks>() || ...);
}
template <int R, int C>
__device__ __forceinline__ void store_tile_sums(float (&sums)[R][C], TileCoords tc, RowShape sh,
                                                bf16* out) {
#pragma unroll
    for (int i = 0; i < R; ++i) {
        if (tc.first + i >= sh.rows)
            continue;
        auto* dst = out + (static_cast<sz>(tc.first + i) * sh.out_width) + tc.row;
#pragma unroll
        for (int c = 0; c < C; ++c)
            if (const float s = warp_sum(sums[i][c]); tc.lane == 0)
                dst[c] = __float2bfloat16_rn(s);
    }
}
template <int R, int C = 1>
__global__ void fp8_prefill_tile_kernel(const u8* w, const bf16* ws, TextFp8ActivationView in,
                                        RowShape sh, bf16* out) {
    const auto [ow, iw, groups, rows, tiles] = sh;
    static_assert(G % C == 0);
    const int lane = static_cast<int>(threadIdx.x % W);
    const int blk = C == 1 ? blockIdx.x / tiles : blockIdx.y;
    const int row = ((blk * PW) + (threadIdx.x / W)) * C;
    const int first = (C == 1 ? blockIdx.x % tiles : blockIdx.x) * R;
    if (row >= ow)
        return;
    const auto* rw = w + (static_cast<sz>(row) * iw);
    const auto* rs = ws + (static_cast<sz>(row / G) * groups);
    const auto* vals = in.values + (static_cast<sz>(first) * iw);
    const auto* sc = in.scales + (static_cast<sz>(first) * groups);
    float sums[R][C]{};
    for (int g = 0; g < groups; g += GPW) {
        const auto col = (static_cast<sz>(g) * G) + (static_cast<sz>(lane) * PB);
        uint4 lhs[C];
#pragma unroll
        for (int c = 0; c < C; ++c)
            lhs[c] = load_fp8_weight(rw + col + (static_cast<sz>(c) * iw));
        const int si = g + (lane / LPG);
        const float wsc = __bfloat162float(rs[si]);
#pragma unroll
        for (int i = 0; i < R; ++i) {
            if (first + i >= rows)
                continue;
            const auto rhs = load_128(vals + (static_cast<sz>(i) * iw) + col);
            const float is = sc[(static_cast<sz>(i) * groups) + si];
#pragma unroll
            for (int c = 0; c < C; ++c)
                sums[i][c] = fmaf(fp8_pack_dot(lhs[c], rhs) * is, wsc, sums[i][c]);
        }
    }
    store_tile_sums(sums, {first, row, lane}, sh, out);
}
template <unsigned int uint4::* Word, int R, int C>
__device__ __forceinline__ void acc_word(const uint4 (&w)[C], const uint4 (&in)[R],
                                         float (&dots)[R][C]) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const auto sh = static_cast<unsigned>(16 * p);
        __half2_raw dw[C];
        __half2_raw di[R];
#pragma unroll
        for (int c = 0; c < C; ++c)
            dw[c] = __nv_cvt_fp8x2_to_halfraw2(static_cast<u16>((w[c].*Word) >> sh), __NV_E4M3);
#pragma unroll
        for (int i = 0; i < R; ++i)
            di[i] = __nv_cvt_fp8x2_to_halfraw2(static_cast<u16>((in[i].*Word) >> sh), __NV_E4M3);
#pragma unroll
        for (int i = 0; i < R; ++i) {
#pragma unroll
            for (int c = 0; c < C; ++c) {
                asm("fma.rn.f32.f16 %0, %1, %2, %0;"
                    : "+f"(dots[i][c])
                    : "h"(dw[c].x), "h"(di[i].x));
                asm("fma.rn.f32.f16 %0, %1, %2, %0;"
                    : "+f"(dots[i][c])
                    : "h"(dw[c].y), "h"(di[i].y));
            }
        }
    }
}
template <int R, int C>
__device__ __forceinline__ void fp8_prefill_reuse_tile(const u8* w, const bf16* ws,
                                                       TextFp8ActivationView in, RowShape sh,
                                                       bf16* out) {
    const auto [ow, iw, groups, rows, tiles] = sh;
    static_assert(G % C == 0);
    const int lane = static_cast<int>(threadIdx.x % W);
    const int row = ((blockIdx.y * PW) + (threadIdx.x / W)) * C;
    const int first = blockIdx.x * R;
    if (row >= ow)
        return;
    const auto* rw = w + (static_cast<sz>(row) * iw);
    const auto* rs = ws + (static_cast<sz>(row / G) * groups);
    float sums[R][C]{};
    int irows[R];
#pragma unroll
    for (int i = 0; i < R; ++i)
        irows[i] = min(first + i, rows - 1);
    for (int g = 0; g < groups; g += GPW) {
        const auto col = (static_cast<sz>(g) * G) + (static_cast<sz>(lane) * PB);
        uint4 lhs[C];
        uint4 rhs[R];
#pragma unroll
        for (int c = 0; c < C; ++c)
            lhs[c] = load_fp8_weight(rw + col + (static_cast<sz>(c) * iw));
#pragma unroll
        for (int i = 0; i < R; ++i)
            rhs[i] = load_128(in.values + (static_cast<sz>(irows[i]) * iw) + col);
        float lo[R][C]{};
        float hi[R][C]{};
        acc_word<&uint4::x>(lhs, rhs, lo);
        acc_word<&uint4::y>(lhs, rhs, lo);
        acc_word<&uint4::z>(lhs, rhs, hi);
        acc_word<&uint4::w>(lhs, rhs, hi);
        const int si = g + (lane / LPG);
        const float wsc = __bfloat162float(rs[si]);
#pragma unroll
        for (int i = 0; i < R; ++i) {
            const float is = in.scales[(static_cast<sz>(irows[i]) * groups) + si];
#pragma unroll
            for (int c = 0; c < C; ++c)
                sums[i][c] = fmaf((lo[i][c] + hi[i][c]) * is, wsc, sums[i][c]);
        }
    }
    store_tile_sums(sums, {first, row, lane}, sh, out);
}
template <int R, int C>
__global__ void fp8_prefill_reuse_kernel(const u8* w, const bf16* ws, TextFp8ActivationView in,
                                         RowShape sh, bf16* out) {
    fp8_prefill_reuse_tile<R, C>(w, ws, in, sh, out);
}
template <int R, int C>
__global__ void fp8_prefill_reuse_pair_kernel(Fp8PrefillMatrix a, Fp8PrefillMatrix b,
                                              TextFp8ActivationView in, RowShape sh) {
    const auto m = blockIdx.z == 0 ? a : b;
    fp8_prefill_reuse_tile<R, C>(m.weight, m.scales, in, sh, m.output);
}
template <int N>
CuErr launch_fp8_rows(const u8* w, const bf16* ws, TextFp8ActivationView in, int ow, int iw,
                      int rows, bf16* out, CuSt st) {
    const RowShape sh{ow, iw, text_fp8_group_count(iw), rows, divide_up(rows, N)};
    constexpr int thr = PW * W;
    if constexpr (N == 8) {
        constexpr int tr = 4;
        constexpr int ch = 4;
        constexpr int rch = 8;
        if ((iw == decoder::sm100_hidden_width || iw == decoder::sm100_intermediate_width ||
             iw == text_gqa_q_width || iw == text_gqa_q_width / 2 ||
             iw == decoder::sm100_intermediate_width / 2) &&
            ow % ch == 0 && ow <= 65535) {
            if (rows >= 64 && rows <= 128 && ow % rch == 0)
                fp8_prefill_reuse_kernel<tr, rch>
                    <<<dim3(divide_up(rows, tr), divide_up(ow, PW * rch)), thr, 0, st>>>(w, ws, in,
                                                                                         sh, out);
            else
                fp8_prefill_tile_kernel<tr, ch>
                    <<<dim3(divide_up(rows, tr), divide_up(ow, PW * ch)), thr, 0, st>>>(w, ws, in,
                                                                                        sh, out);
            return cudaGetLastError();
        }
    }
    const auto blks = static_cast<std::uint64_t>(divide_up(ow, PW)) * sh.tiles;
    if (blks > 2147483647U)
        return cudaErrorInvalidConfiguration;
    fp8_prefill_tile_kernel<N><<<static_cast<unsigned>(blks), thr, 0, st>>>(w, ws, in, sh, out);
    return cudaGetLastError();
}
__global__ void pack_target_input(Arr<const u8*, text_target_fp8_max_rows> ops, u8* packed,
                                  int width) {
    if (const int el = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x); el < width / 16)
        reinterpret_cast<uint4*>(packed)[(static_cast<int>(blockIdx.y) * (width / 16)) + el] =
            reinterpret_cast<const uint4*>(ops.e[blockIdx.y])[el];
}
bool supported_projections(const TextFp8DecodeTarget& tgt, const TextFp8Projection* ins,
                           const TextFp8Projection* projs, int n) {
    if ((tgt.weight == nullptr) || (tgt.weight_scales == nullptr) || tgt.out_width < G ||
        tgt.out_width % G != 0 || !decode_proj::aligned16(tgt.weight))
        return false;
    for (int r = 0; r < n; ++r)
        if ((projs[r].output == nullptr) || projs[r].input.values != ins[r].input.values ||
            projs[r].input.scales != ins[r].input.scales)
            return false;
    return true;
}
template <bool Scatter, int Cap, typename Ptr>
__global__ void copy_bf16_rows(Arr<Ptr, Cap> ptrs, bf16* packed, int w) {
    const int blk = static_cast<int>(blockDim.x) * head_pw;
    const int base = static_cast<int>(blockIdx.x) * blk;
    auto* pk = packed + (static_cast<sz>(blockIdx.y) * w) + base;
    auto* row = ptrs.e[blockIdx.y] + base;
    for (int l = static_cast<int>(threadIdx.x); l < blk; l += static_cast<int>(blockDim.x))
        if (base + l < w) {
            if constexpr (Scatter)
                row[l] = pk[l];
            else
                pk[l] = row[l];
        }
}
int head_blocks(int w) {
    return divide_up(w, 128 * head_pw);
}
template <int Cap>
CuErr pack_head_rows(const Bf16HeadRow* rows, int n, bf16* packed, int iw, bf16** outs, CuSt st) {
    if (!rows)
        return cudaErrorInvalidValue;
    Arr<const bf16*, Cap> in{};
    for (int r = 0; r < n; ++r) {
        if (!rows[r].input || !rows[r].output)
            return cudaErrorInvalidValue;
        in.e[r] = rows[r].input;
        outs[r] = rows[r].output;
    }
    copy_bf16_rows<false><<<dim3(head_blocks(iw), n), 128, 0, st>>>(in, packed, iw);
    return cudaGetLastError();
}
OptErr check_head_args(const bf16* w, int ow, int iw, const bf16* packed, const bf16* logits) {
    if (iw <= 0 || ow <= 0 || iw > head_wlim || ow > head_wlim || (w == nullptr) ||
        (packed == nullptr) || (logits == nullptr))
        return cudaErrorInvalidValue;
    if (!decode_proj::aligned16(w) || !decode_proj::aligned16(packed) ||
        !decode_proj::aligned16(logits) || iw % head_wq != 0)
        return std::nullopt;
    return cudaSuccess;
}
}
CuErr text_fp8_gemv(const u8* w, const bf16* ws, TextFp8ActivationView in, int ow, int iw,
                    bf16* out, CuSt st) {
    if ((w == nullptr) || (ws == nullptr) || (in.values == nullptr) || (in.scales == nullptr) ||
        (out == nullptr) || ow <= 0 || iw <= 0 || !supports_wide_fp8(w, in, iw))
        return cudaErrorInvalidValue;
    const TextFp8Projection single{in, out};
    return launch_fp8_batch<1>(w, ws, ow, iw, &single, st);
}
CuErr text_fp8_gemm(const u8* w, const bf16* ws, int ow, int iw, const TextFp8Projection* projs,
                    int n, CuSt st) {
    const bool exact = (n == decoder::sm100_wide_draft_lanes || n == decoder::sm100_draft_rows) &&
                       ow == text_gqa_kv_width && iw == decoder::sm100_hidden_width;
    if ((w == nullptr) || (ws == nullptr) || (projs == nullptr) || ow <= 0 || iw <= 0 || n < 1 ||
        (n > text_fp8_max_batch && !exact))
        return cudaErrorInvalidValue;
    bool wide = true;
    for (int i = 0; i < n; ++i) {
        const auto& e = projs[i];
        if ((e.input.values == nullptr) || (e.input.scales == nullptr) || (e.output == nullptr))
            return cudaErrorInvalidValue;
        wide = wide && supports_wide_fp8(w, e.input, iw);
    }
    if (CuErr err = cudaSuccess;
        wide &&
        dispatch_fp8_batch<2, 3, 4, 5, decoder::sm100_wide_draft_lanes, decoder::sm100_draft_rows>(
            n, w, ws, ow, iw, projs, st, err))
        return err;
    for (int i = 0; i < n; ++i)
        if (const auto s = text_fp8_gemv(w, ws, projs[i].input, ow, iw, projs[i].output, st);
            s != cudaSuccess)
            return s;
    return cudaSuccess;
}
CuErr text_fp8_gemv_rows(const u8* w, const bf16* ws, TextFp8ActivationView in, int ow, int iw,
                         int rows, bf16* out, CuSt st) {
    if ((w == nullptr) || (ws == nullptr) || (in.values == nullptr) || (in.scales == nullptr) ||
        (out == nullptr) || ow <= 0 || iw <= 0 || rows <= 0 || rows > 65535)
        return cudaErrorInvalidValue;
    if (rows > 1 && supports_wide_fp8(w, in, iw)) {
        if (rows <= 8 || (rows <= 16 && (ow <= 1024 || iw >= 16384)))
            return launch_fp8_rows<2>(w, ws, in, ow, iw, rows, out, st);
        if (rows < 64 || ow <= 1024)
            return launch_fp8_rows<4>(w, ws, in, ow, iw, rows, out, st);
        return launch_fp8_rows<8>(w, ws, in, ow, iw, rows, out, st);
    }
    const int groups = text_fp8_group_count(iw);
    for (int r = 0; r < rows; ++r) {
        const TextFp8ActivationView src{
            in.values + (static_cast<sz>(r) * iw),
            in.scales + (static_cast<sz>(r) * groups),
        };
        if (const auto s = text_fp8_gemv(w, ws, src, ow, iw, out + (static_cast<sz>(r) * ow), st);
            s != cudaSuccess)
            return s;
    }
    return cudaSuccess;
}
CuErr decoder::mtp_seed_project_kv(const Fp8Weight& key, const Fp8Weight& val,
                                   TextFp8ActivationView in, int rows, bf16* keys, bf16* vals,
                                   CuSt st) {
    constexpr int tr = 4;
    constexpr int ch = 8;
    constexpr int iw = sm100_hidden_width;
    static_assert(text_gqa_kv_width % (PW * ch) == 0 && iw % G == 0);
    if (rows < 2 || rows > text_attention_max_tokens || (in.values == nullptr) ||
        (in.scales == nullptr) || (key.values == nullptr) || (val.values == nullptr) ||
        (key.scales == nullptr) || (val.scales == nullptr) || (keys == nullptr) ||
        (vals == nullptr) || key.rows != text_gqa_kv_width || val.rows != text_gqa_kv_width ||
        key.columns != iw || val.columns != iw || !supports_wide_fp8(key.values, in, iw) ||
        !supports_wide_fp8(val.values, in, iw))
        return cudaErrorInvalidValue;
    const RowShape sh{text_gqa_kv_width, iw, text_fp8_group_count(iw), rows, 0};
    fp8_prefill_reuse_pair_kernel<tr, ch>
        <<<dim3(divide_up(rows, tr), sh.out_width / (PW * ch), 2), PW * W, 0, st>>>(
            {key.values, key.scales, keys}, {val.values, val.scales, vals}, in, sh);
    return cudaGetLastError();
}
OptErr try_target_fp8_tc(const TextFp8DecodeTarget* tgts, int nt, int iw,
                         const TextFp8Projection* rows, int n, bf16* scratch, CuSt st) {
    if ((rows == nullptr) || (tgts == nullptr) || nt < 1 || nt > text_decode_max_targets ||
        iw < G || iw % G != 0 || n < 1 ||
        (n > text_target_fp8_max_rows && !target_fp8_wide_rows(n)))
        return std::nullopt;
    for (int i = 0; i < nt; ++i)
        if (!supported_projections(tgts[i], rows, rows + (static_cast<pd>(i) * n), n))
            return std::nullopt;
    if (n == 1)
        return try_text_fp8_decode_sm100(tgts, nt, rows[0].input, iw, 1, st);
    if ((scratch == nullptr) || !decode_proj::aligned16(scratch))
        return std::nullopt;
    Arr<const u8*, text_target_fp8_max_rows> ops{};
    auto* packed = reinterpret_cast<u8*>(scratch);
    bool already = true;
    for (int r = 0; r < n; ++r) {
        if ((rows[r].input.values == nullptr) || !decode_proj::aligned16(rows[r].input.values) ||
            (rows[r].input.scales == nullptr))
            return std::nullopt;
        if (r < text_target_fp8_max_rows)
            ops.e[r] = rows[r].input.values;
        already &= rows[r].input.values == packed + (static_cast<pd>(r) * iw);
    }
    if (!already && n > text_target_fp8_max_rows)
        return std::nullopt;
    if (!already) {
        pack_target_input<<<dim3(divide_up(iw / 16, 128), n), 128, 0, st>>>(ops, packed, iw);
        if (const auto s = cudaGetLastError(); s != cudaSuccess)
            return s;
    }
    return try_text_fp8_decode_sm100_rows(tgts, nt, packed, iw, rows, n, st);
}
OptErr project_bf16_head(const bf16* w, int ow, int iw, const Bf16HeadRow* rows, int n,
                         bf16* packed, bf16* logits, CuSt st) {
    if (n <= 0 || n > head_max)
        return std::nullopt;
    if (const auto s = check_head_args(w, ow, iw, packed, logits); !s || *s != cudaSuccess)
        return s;
    Arr<bf16*, head_max> outs{};
    if (const auto s = pack_head_rows<head_max>(rows, n, packed, iw, outs.e, st); s != cudaSuccess)
        return s;
    if (auto p = try_text_bf16_decode_sm100(w, packed, ow, iw, n, logits, st);
        !p || *p != cudaSuccess)
        return p;
    copy_bf16_rows<true><<<dim3(head_blocks(ow), n), 128, 0, st>>>(outs, logits, ow);
    return cudaGetLastError();
}
OptErr project_bf16_head_wide(const bf16* w, int ow, int iw, const Bf16HeadRow* rows, int n,
                              bf16* packed, CuSt st) {
    if (n < 2 || n > bf16_head_wide_rows)
        return std::nullopt;
    if (rows == nullptr)
        return cudaErrorInvalidValue;
    if (const auto s = check_head_args(w, ow, iw, packed, packed); !s || *s != cudaSuccess)
        return s;
    bf16* outs[bf16_head_wide_rows];
    bool already = true;
    for (int i = 0; i < n; ++i) {
        if (rows[i].input == nullptr || rows[i].output == nullptr)
            return cudaErrorInvalidValue;
        already &= rows[i].input == packed + (static_cast<pd>(i) * iw);
        outs[i] = rows[i].output;
    }
    if (!already) {
        if (const auto s = pack_head_rows<bf16_head_wide_rows>(rows, n, packed, iw, outs, st);
            s != cudaSuccess)
            return s;
    }
    return decode_proj::scatter_bf16_head(w, packed, ow, iw, n, outs, st);
}
}
namespace sglang::decoder::draft_stream {
namespace {
constexpr int width = sm100_hidden_width, fc_width = 2 * width;
struct DotPairOperands {
    uint2 weight, input;
};
__device__ __forceinline__ void dot_pair(float2& acc, DotPairOperands ops) {
    const auto [w0, w1] = ops.weight;
    const auto [x0, x1] = ops.input;
    asm("{ .reg .b64 sum, w, x;\nmov.b64 sum, {%0,%1};\nmov.b64 w, {%2,%3};\nmov.b64 x, {%4,%5};\n"
        "fma.rn.f32x2 sum, w, x, sum;\nmov.b64 w, {%6,%7};\nmov.b64 x, {%8,%9};\n"
        "fma.rn.f32x2 sum, w, x, sum;\nmov.b64 {%0,%1}, sum; }"
        : "+f"(acc.x), "+f"(acc.y)
        : "r"(w0 << 16), "r"(w1 << 16), "r"(x0 << 16), "r"(x1 << 16), "r"(w0 & 0xffff0000U),
          "r"(w1 & 0xffff0000U), "r"(x0 & 0xffff0000U), "r"(x1 & 0xffff0000U));
}
template <int N>
__global__ __launch_bounds__(block_threads) void stream_fc(
    const Bf16* weights, const __grid_constant__ Arr<TextBf16Projection, N> rows) {
    constexpr int pack = sizeof(uint4) / sizeof(Bf16);
    const int lane = static_cast<int>(threadIdx.x % W);
    const int row = static_cast<int>(((blockIdx.x * block_warps) + (threadIdx.x / W)) * N);
    const auto* w = weights + (static_cast<sz>(row) * fc_width);
    float2 acc[N][N]{};
#pragma unroll 4
    for (int col = lane * pack; col < fc_width; col += W * pack) {
        uint4 vals[N];
#pragma unroll
        for (int i = 0; i < N; ++i)
            vals[i] = load_128(rows.e[i].input + col);
#pragma unroll
        for (int c = 0; c < N; ++c) {
            const auto* src = w + (static_cast<pd>(c) * fc_width) + col;
            const auto pk = N == 1 ? load_fp8_weight(src) : load_128(src);
#pragma unroll
            for (int i = 0; i < N; ++i) {
                dot_pair(acc[i][c], {{pk.x, pk.y}, {vals[i].x, vals[i].y}});
                dot_pair(acc[i][c], {{pk.z, pk.w}, {vals[i].z, vals[i].w}});
            }
        }
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
#pragma unroll
        for (int c = 0; c < N; ++c) {
            const float s = warp_sum(acc[i][c].x + acc[i][c].y);
            if (lane == 0)
                rows.e[i].output[row + c] = __float2bfloat16_rn(s);
        }
    }
}
template <int N> CuErr launch_fc(const Bf16* w, const TextBf16Projection* rows, CuSt st) {
    static_assert(width % (block_warps * N) == 0);
    Arr<TextBf16Projection, N> pk{};
    std::copy_n(rows, N, pk.e);
    stream_fc<N><<<width / (block_warps * N), block_threads, 0, st>>>(w, pk);
    return cudaGetLastError();
}
template <int N>
__global__ void stream_kv(const u8* key, const Bf16* ks, const u8* val, const Bf16* vs,
                          const __grid_constant__ Arr<TextFp8Projection, 2 * N> rows) {
    static_assert(width % G == 0);
    constexpr int groups = width / G;
    const int tgt = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x % W);
    const int row = static_cast<int>((blockIdx.x * PW) + (threadIdx.x / W));
    const auto* w = (tgt == 0 ? key : val) + (static_cast<sz>(row) * width);
    const auto* sc = (tgt == 0 ? ks : vs) + (static_cast<pd>(row / G) * groups);
    float sums[N]{};
#pragma unroll 2
    for (int g = 0; g < groups; g += GPW) {
        const int col = (g * G) + (lane * PB);
        const int si = g + (lane / LPG);
        const float wsc = __bfloat162float(sc[si]);
        const uint4 lhs = load_fp8_weight(w + col);
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const auto in = rows.e[i].input;
            sums[i] =
                fmaf(fp8_pack_dot(lhs, load_128(in.values + col)) * in.scales[si], wsc, sums[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const float s = warp_sum(sums[i]);
        if (lane == 0)
            rows.e[(tgt * N) + i].output[row] = __float2bfloat16_rn(s);
    }
}
template <int N>
CuErr launch_kv(const u8* k, const Bf16* ks, const u8* v, const Bf16* vs,
                const TextFp8Projection* rows, CuSt st) {
    static_assert(text_gqa_kv_width % PW == 0);
    Arr<TextFp8Projection, 2 * N> pk{};
    std::copy_n(rows, 2 * N, pk.e);
    stream_kv<N><<<dim3(text_gqa_kv_width / PW, 2), PW * W, 0, st>>>(k, ks, v, vs, pk);
    return cudaGetLastError();
}
}
CuErr prepare() {
    for (const void* k : {
             reinterpret_cast<const void*>(stream_fc<1>),
             reinterpret_cast<const void*>(stream_fc<2>),
             reinterpret_cast<const void*>(stream_kv<1>),
             reinterpret_cast<const void*>(stream_kv<2>),
         }) {
        cudaFuncAttributes a{};
        if (const auto s = cudaFuncGetAttributes(&a, k); s != cudaSuccess)
            return s;
        if (a.binaryVersion != 100 || a.localSizeBytes != 0)
            return cudaErrorNotSupported;
    }
    return cudaSuccess;
}
CuErr project_fc(const Bf16* w, const TextBf16Projection* rows, int n, CuSt st) {
    if (n == 1)
        return launch_fc<1>(w, rows, st);
    return n == 2 ? launch_fc<2>(w, rows, st) : cudaErrorInvalidValue;
}
CuErr project_kv(const u8* k, const Bf16* ks, const u8* v, const Bf16* vs,
                 const TextFp8Projection* rows, int n, CuSt st) {
    if (n == 1)
        return launch_kv<1>(k, ks, v, vs, rows, st);
    return n == 2 ? launch_kv<2>(k, ks, v, vs, rows, st) : cudaErrorInvalidValue;
}
}
