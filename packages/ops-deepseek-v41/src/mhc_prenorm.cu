#include "sglang/ops_deepseek_v41/detail/kernels.h"
#include <algorithm>
#include <atomic>
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math_constants.h>
namespace sglang::ops_deepseek_v41 {
namespace {
using namespace sglang::deepseek_v41;
using bf16 = __nv_bfloat16;
using bf162 = __nv_bfloat162;
using EngramHashLayout = SglangOpsDeepSeekEngramHashLayoutV1;
using EngramPackedRow = SglangOpsDeepSeekEngramPackedRowV1;
using EngramOffsets = SglangOpsDeepSeekEngramOffsetsV1;
using EngramRoutes = SglangOpsDeepSeekEngramRoutesV1;
using EngramPeerTables = SglangOpsDeepSeekEngramPeerTablesV1;
using AbiMatrix = SglangOpsDeepSeekMatrixV1;
struct MhcPrenormBatch {
    const void* residual;
    const float* previous;
    float* current;
    void* input;
    int rows;
};
constexpr int engram_heads = 8;
namespace cg = cooperative_groups;
template <class T, class U> __host__ __device__ constexpr T as(U x) noexcept {
    return static_cast<T>(x);
}
constexpr int kWarp = 32, kThr = 256, kSink = 20, kResW = hc_streams * hidden_width, kSlices = 16,
              kSlice = hidden_width / kSlices, kWarps = 10, kSteps = 8, kToks = 8,
              kChunks = kSlice / 8, kThreads = kWarps * kWarp, kParts = hc_coefficients + 2,
              kPackElems = kSlices * kSteps * kWarps * 3 * kWarp, kWpb = kThr / kWarp,
              kArRowPacks = hidden_width / 8, kArMaxRows = 144;
constexpr unsigned kFull = 0xffffffffU;
constexpr uint32_t kLocBit = 1U << 31, kArSentinel = 0x80000000U, kArRowBytes = hidden_width * 2U,
                   kArNumBufs = 3U;
constexpr float kMixEps = 1e-6F;
static_assert(sizeof(EngramPackedRow) == engram_row_width + engram_scale_width &&
              hidden_width == 5120);
__device__ uint32_t tf32(float v) {
    return (__float_as_uint(v) + 0x1000U) & 0xffffe000U;
}
__device__ uint32_t packed_pair(const bf16* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}
__device__ __forceinline__ float2 shifted_unpack(uint32_t p) {
    float2 r;
    asm("cvt.f32.bf16 %0, %1;" : "=f"(r.x) : "h"(as<uint16_t>(p)));
    asm("cvt.f32.bf16 %0, %1;" : "=f"(r.y) : "h"(as<uint16_t>(p >> 16U)));
    return r;
}
__device__ uint32_t packed_weight(const float* v, bool low) {
    const float a = __uint_as_float(tf32(v[0]));
    const float b = __uint_as_float(tf32(v[1]));
    const auto ha = __float2bfloat16_rn(a);
    const auto hb = __float2bfloat16_rn(b);
    const auto pa = low ? __float2bfloat16_rn(a - __bfloat162float(ha)) : ha;
    const auto pb = low ? __float2bfloat16_rn(b - __bfloat162float(hb)) : hb;
    return as<uint32_t>(__bfloat16_as_ushort(pa)) | (as<uint32_t>(__bfloat16_as_ushort(pb)) << 16U);
}
__device__ void shifted_mma(const uint32_t (&a)[4], const uint32_t (&b)[2], float (&acc)[4]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
struct ShiftedW {
    const float *scale, *base;
    const void* norm;
    const uint4* packed;
};
__global__ void pack_mhc_proj_k(const float* w, uint4* out) {
    const int idx = as<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    if (idx >= kPackElems)
        return;
    int rem = idx;
    const int lane = rem % kWarp;
    rem /= kWarp;
    const int blk = rem % 3;
    rem /= 3;
    const int warp = rem % kWarps;
    rem /= kWarps;
    const int st = rem % kSteps;
    const int slice = rem / kSteps;
    const int grp = lane / 4;
    const int pair = lane % 4;
    const int start = slice * kSlice;
    const int pos = (warp * 32) + ((st % 2) * 4) + (pair * 8);
    const int s = st / 2;
    const int k = (s * hidden_width) + start + pos;
    const int r0 = (blk * 16) + grp;
    const int r1 = r0 + 8;
    const auto* w0 = w + as<ptrdiff_t>((r0 % hc_coefficients) * kResW) + k;
    const auto* w1 = w + as<ptrdiff_t>((r1 % hc_coefficients) * kResW) + k;
    out[idx] = make_uint4(
        packed_weight(w0, r0 >= hc_coefficients), packed_weight(w1, r1 >= hc_coefficients),
        packed_weight(w0 + 2, r0 >= hc_coefficients), packed_weight(w1 + 2, r1 >= hc_coefficients));
}
struct ShiftedPos {
    int row, slice, thread;
};
__device__ __forceinline__ void load_shifted_post(MhcPrenormBatch b, const bf16* branch, bf16* post,
                                                  ShiftedPos pos, bf16* tile) {
    const int coff = pos.thread * 8;
    if (pos.row >= b.rows) {
#pragma unroll
        for (int d = 0; d < hc_streams; ++d)
            *reinterpret_cast<uint4*>(tile + as<ptrdiff_t>(d * kSlice) + coff) =
                make_uint4(0U, 0U, 0U, 0U);
        return;
    }
    const int col = (pos.slice * kSlice) + coff;
    const auto* res = as<const bf16*>(b.residual) + (as<ptrdiff_t>(pos.row) * kResW) + col;
    const auto* out = branch + (as<ptrdiff_t>(pos.row) * hidden_width) + col;
    const auto* mix = b.previous + (as<ptrdiff_t>(pos.row) * hc_coefficients);
    auto* next = post + (as<ptrdiff_t>(pos.row) * kResW) + col;
    float2 vals[hc_streams][4];
#pragma unroll
    for (int s = 0; s < hc_streams; ++s) {
        const uint4 rv = *reinterpret_cast<const uint4*>(res + as<ptrdiff_t>(s * hidden_width));
        const uint32_t rw[4]{rv.x, rv.y, rv.z, rv.w};
#pragma unroll
        for (int p = 0; p < 4; ++p)
            vals[s][p] = shifted_unpack(rw[p]);
    }
    const uint4 bv4 = *reinterpret_cast<const uint4*>(out);
    const uint32_t bw[4]{bv4.x, bv4.y, bv4.z, bv4.w};
    float2 bv[4];
#pragma unroll
    for (int p = 0; p < 4; ++p)
        bv[p] = shifted_unpack(bw[p]);
#pragma unroll
    for (int d = 0; d < hc_streams; ++d) {
        const float mw = mix[hc_streams + d];
        float mc[hc_streams];
#pragma unroll
        for (int s = 0; s < hc_streams; ++s)
            mc[s] = mix[((2 + s) * hc_streams) + d];
        uint32_t ow[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            float x = mw * bv[p].x;
            float y = mw * bv[p].y;
#pragma unroll
            for (int s = 0; s < hc_streams; ++s)
                x = __fmaf_rn(mc[s], vals[s][p].x, x), y = __fmaf_rn(mc[s], vals[s][p].y, y);
            const auto r = __floats2bfloat162_rn(x, y);
            ow[p] = *reinterpret_cast<const uint32_t*>(&r);
        }
        const uint4 ov = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        *reinterpret_cast<uint4*>(next + as<ptrdiff_t>(d * hidden_width)) = ov;
        *reinterpret_cast<uint4*>(tile + as<ptrdiff_t>(d * kSlice) + coff) = ov;
    }
}
struct CollapseCtx {
    const float* pre;
    bf16* out_in;
    int chunk;
};
__device__ __forceinline__ void shifted_collapse(const bf16* tile_tok, CollapseCtx c,
                                                 float (&dst)[2]) {
    float rsq[2]{};
    float csq[2]{};
    const auto coff = as<ptrdiff_t>(c.chunk) * 8;
    uint4 r4[hc_streams];
#pragma unroll
    for (int s = 0; s < hc_streams; ++s)
        r4[s] = *reinterpret_cast<const uint4*>(tile_tok + (as<ptrdiff_t>(s) * kSlice) + coff);
    uint32_t ow[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        float v0 = 0.F;
        float v1 = 0.F;
#pragma unroll
        for (int s = 0; s < hc_streams; ++s) {
            const uint32_t rw[4]{r4[s].x, r4[s].y, r4[s].z, r4[s].w};
            const auto fx = shifted_unpack(rw[p]);
            rsq[0] = __fmaf_rn(fx.x, fx.x, rsq[0]), rsq[1] = __fmaf_rn(fx.y, fx.y, rsq[1]);
            v0 = __fmaf_rn(c.pre[s], fx.x, v0), v1 = __fmaf_rn(c.pre[s], fx.y, v1);
        }
        const auto b2 = __floats2bfloat162_rn(v0, v1);
        ow[p] = *reinterpret_cast<const uint32_t*>(&b2);
        const auto fr = shifted_unpack(ow[p]);
        csq[0] = __fmaf_rn(fr.x, fr.x, csq[0]), csq[1] = __fmaf_rn(fr.y, fr.y, csq[1]);
    }
    *reinterpret_cast<uint4*>(c.out_in + coff) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    dst[0] = rsq[0] + rsq[1], dst[1] = csq[0] + csq[1];
}
template <int NTile>
__device__ __forceinline__ void
shifted_mma_tiles(const bf16 (&tile)[NTile * kToks][hc_streams * kSlice], const uint4* pk,
                  int slice, float (&sums)[kWarps][hc_coefficients][NTile * kToks]) {
    const int t = as<int>(threadIdx.x);
    const int warp = t / kWarp;
    const int lane = t % kWarp;
    const int grp = lane / 4;
    const int pair = lane % 4;
    float acc[NTile][3][4]{};
#pragma unroll
    for (int st = 0; st < kSteps; ++st) {
        const int pos = (warp * 32) + ((st % 2) * 4) + (pair * 8);
        const int s = st / 2;
        uint32_t bv[NTile][2];
#pragma unroll
        for (int nt = 0; nt < NTile; ++nt) {
            const auto* v = tile[(nt * kToks) + grp] + (as<ptrdiff_t>(s) * kSlice) + pos;
            bv[nt][0] = packed_pair(v), bv[nt][1] = packed_pair(v + 2);
        }
        const auto pk_off =
            (as<ptrdiff_t>((((slice * kSteps) + st) * kWarps) + warp) * 3 * kWarp) + lane;
        const uint4* pk_st = pk + pk_off;
#pragma unroll
        for (int blk = 0; blk < 3; ++blk) {
            const uint4 av = pk_st[as<ptrdiff_t>(blk) * kWarp];
            const uint32_t a[]{av.x, av.y, av.z, av.w};
#pragma unroll
            for (int nt = 0; nt < NTile; ++nt)
                shifted_mma(a, bv[nt], acc[nt][blk]);
        }
    }
#pragma unroll
    for (int nt = 0; nt < NTile; ++nt) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int tok = (nt * kToks) + (pair * 2) + j;
            sums[warp][grp][tok] = acc[nt][0][j] + acc[nt][1][j + 2],
            sums[warp][grp + 8][tok] = acc[nt][0][j + 2] + acc[nt][2][j],
            sums[warp][grp + 16][tok] = acc[nt][1][j] + acc[nt][2][j + 2];
        }
    }
}
template <int NTile>
__device__ __forceinline__ void
shifted_reduce_parts(const float (&sums)[kWarps][hc_coefficients][NTile * kToks],
                     const float (&sq)[NTile * kToks][kChunks][2], float* parts, int first,
                     const MhcPrenormBatch& b) {
    constexpr int kG = NTile * kToks;
    for (int pt = as<int>(threadIdx.x); pt < kG * kParts; pt += kThreads) {
        const int r = pt / kParts;
        const int idx = pt % kParts;
        if (first + r >= b.rows)
            continue;
        float val = 0.F;
        if (idx < hc_coefficients) {
#pragma unroll
            for (const auto& sum : sums)
                val += sum[idx][r];
        } else {
#pragma unroll
            for (int c = 0; c < kChunks; ++c)
                val += sq[r][c][idx - hc_coefficients];
        }
        parts[pt] = val;
    }
}
template <bool Fused, int NTile>
__device__ __forceinline__ void shifted_proj(MhcPrenormBatch b, const uint4* pk, float* parts,
                                             bf16* col_in, int first, int slice, const bf16* branch,
                                             bf16* post) {
    constexpr int kG = NTile * kToks;
    __shared__ alignas(16) bf16 tile[kG][hc_streams * kSlice];
    __shared__ float sums[kWarps][hc_coefficients][kG], sq[kG][kChunks][2];
    const int t = as<int>(threadIdx.x);
    const int start = slice * kSlice;
    const int tk = t / kChunks;
    const int ck = t % kChunks;
    if constexpr (Fused) {
#pragma unroll
        for (int nt = 0; nt < NTile; ++nt) {
            const int g = (nt * kToks) + tk;
            load_shifted_post(b, branch, post, {first + g, slice, ck}, tile[g]);
        }
    } else {
        const auto* res = as<const bf16*>(b.residual);
        for (int i = t; i < kG * hc_streams * kChunks; i += kThreads) {
            const int tok = i / (hc_streams * kChunks);
            const int wd = (i % (hc_streams * kChunks)) * 8;
            const auto* src = res + (as<ptrdiff_t>(min(first + tok, b.rows - 1)) * kResW) +
                              (as<ptrdiff_t>(wd / kSlice) * hidden_width) + start + (wd % kSlice);
            *reinterpret_cast<uint4*>(tile[tok] + wd) = *reinterpret_cast<const uint4*>(src);
        }
    }
    __syncthreads();
    shifted_mma_tiles<NTile>(tile, pk, slice, sums);
#pragma unroll
    for (int nt = 0; nt < NTile; ++nt) {
        const int g = (nt * kToks) + tk;
        const int row = first + g;
        if (row < b.rows)
            shifted_collapse(tile[g],
                             CollapseCtx(b.previous + (as<ptrdiff_t>(row) * hc_coefficients),
                                         col_in + (as<ptrdiff_t>(g) * kSlice), ck),
                             sq[g][ck]);
    }
    __syncthreads();
    shifted_reduce_parts<NTile>(sums, sq, parts, first, b);
}
__device__ float2 shifted_exp(float x) {
    const float sat = __saturatef(__fmaf_rn(x, __uint_as_float(0x3bbb989dU), 0.5F));
    const float enc = __fmaf_rd(sat, 252.F, __uint_as_float(0x4b400001U));
    const float corr = enc - __uint_as_float(0x4b40007fU);
    const float sec = __fmaf_rn(x, __uint_as_float(0x32a57060U),
                                __fmaf_rn(x, __uint_as_float(0x3fb8aa3bU), -corr));
    float frac{};
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(frac) : "f"(sec));
    return {frac, __uint_as_float(__float_as_uint(enc) << 23U)};
}
__device__ float shifted_rcp(float v) {
    float a{};
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(a) : "f"(v));
    return __fmaf_rn(a, -__fmaf_rn(v, a, -1.F), a);
}
__device__ __forceinline__ void shifted_mix(const float* c, float* mix, int lane) {
    constexpr unsigned act = 0xffffU;
    const int row = as<int>(as<unsigned>(lane) & ~3U);
    const int col = as<int>(as<unsigned>(lane) & 3U);
    const auto rv = [=](float v, int k) { return __shfl_sync(act, v, row + k); };
    const auto cv = [=](float v, int r) { return __shfl_sync(act, v, (r * hc_streams) + col); };
    const auto rsum = [&](float x) { return ((rv(x, 0) + rv(x, 1)) + rv(x, 2)) + rv(x, 3); };
    const auto csum = [&](float x) { return (cv(x, 0) + cv(x, 1)) + (cv(x, 2) + cv(x, 3)); };
    const float v = c[8 + lane];
    const float mx = fmaxf(fmaxf(rv(v, 0), rv(v, 1)), fmaxf(rv(v, 2), rv(v, 3)));
    const auto e = shifted_exp(v - mx);
    float n = __fmaf_rn(e.x * e.y, shifted_rcp(rsum(e.x * e.y)), kMixEps);
    n *= shifted_rcp(csum(n) + kMixEps);
    for (int i = 1; i < kSink; ++i)
        n *= shifted_rcp(rsum(n) + kMixEps), n *= shifted_rcp(csum(n) + kMixEps);
    mix[8 + lane] = n;
}
template <int NTile>
__device__ __forceinline__ void shifted_finish(MhcPrenormBatch b, ShiftedW w, int first, int slice,
                                               const bf16* collapsed, float* partials) {
    constexpr int kG = NTile * kToks;
    __shared__ float coeffs[hc_coefficients], inv0, invs[kG];
    const int lane = as<int>(threadIdx.x);
    cg::cluster_group::sync();
    if (slice < kG && first + slice < b.rows && lane < kWarp) {
        float tot = 0.F;
        if (lane < kParts) {
#pragma unroll
            for (int peer = 0; peer < kSlices; ++peer)
                tot += cg::cluster_group::map_shared_rank(partials, peer)[(slice * kParts) + lane];
        }
        const float sq = __shfl_sync(kFull, tot, hc_coefficients);
        if (lane < hc_coefficients)
            coeffs[lane] = __fmaf_rn(tot * rsqrtf((sq / kResW) + rms_epsilon),
                                     w.scale[min(lane / hc_streams, 2)], w.base[lane]);
        if (lane == hc_coefficients + 1)
            inv0 = rsqrtf((tot / hidden_width) + rms_epsilon);
    }
    cg::cluster_group::sync();
    if (lane < kG)
        invs[lane] = *cg::cluster_group::map_shared_rank(&inv0, lane);
    cg::cluster_group::sync();
    if (slice < kG && first + slice < b.rows && lane < 16) {
        auto* mix = b.current + (as<ptrdiff_t>(first + slice) * hc_coefficients);
        if (lane < 8) {
            const auto e = shifted_exp(-coeffs[lane]);
            const float sig = shifted_rcp(fminf(__fmaf_rn(e.x, e.y, 1.F), 0x1p126F));
            mix[lane] = lane < 4 ? sig + kMixEps : sig * 2.F;
        }
        shifted_mix(coeffs, mix, lane);
    }
    const int soff = slice * kSlice;
    const auto* norm = as<const bf16*>(w.norm) + soff;
    for (int wd = lane - kWarp; lane >= kWarp && wd < kG * kChunks; wd += kThreads - kWarp) {
        const int tok = wd / kChunks;
        if (first + tok >= b.rows)
            continue;
        const int col = (wd % kChunks) * 8;
        const uint4 sv =
            *reinterpret_cast<const uint4*>(collapsed + as<ptrdiff_t>(tok * kSlice) + col);
        const uint4 nv = *reinterpret_cast<const uint4*>(norm + col);
        const uint32_t sw[4]{sv.x, sv.y, sv.z, sv.w};
        const uint32_t nw[4]{nv.x, nv.y, nv.z, nv.w};
        const float inv = invs[tok];
        uint32_t ow[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const auto v = shifted_unpack(sw[i]);
            const auto n2 = shifted_unpack(nw[i]);
            const auto p = __floats2bfloat162_rn((v.x * inv) * n2.x, (v.y * inv) * n2.y);
            ow[i] = *reinterpret_cast<const uint32_t*>(&p);
        }
        *reinterpret_cast<uint4*>(as<bf16*>(b.input) + (as<ptrdiff_t>(first + tok) * hidden_width) +
                                  soff + col) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    }
}
struct alignas(16) ArLamportState {
    uint4 layout;
    uint2 dirty_bytes;
    uint32_t arrivals;
};
static_assert(sizeof(ArLamportState) == 32);
__device__ __forceinline__ uint32_t ar_sanitize_pair(uint32_t w) {
    const uint32_t nz = w & 0x7FFF7FFFU;
    const uint32_t keep = (nz + 0x7FFF7FFFU) & 0x80008000U;
    return nz | (w & keep);
}
__device__ __forceinline__ uint4 ar_sanitize_u4(uint4 v) {
    return {
        ar_sanitize_pair(v.x),
        ar_sanitize_pair(v.y),
        ar_sanitize_pair(v.z),
        ar_sanitize_pair(v.w),
    };
}
__device__ __forceinline__ uint32_t ar_add_pair4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    const float lo =
        (((__uint_as_float(a << 16) + __uint_as_float(b << 16)) + __uint_as_float(c << 16)) +
         __uint_as_float(d << 16));
    const float hi = (((__uint_as_float(a & 0xFFFF0000U) + __uint_as_float(b & 0xFFFF0000U)) +
                       __uint_as_float(c & 0xFFFF0000U)) +
                      __uint_as_float(d & 0xFFFF0000U));
    uint32_t out = 0;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
    return out;
}
__device__ __forceinline__ uint4 ar_add_u4_4(uint4 p0, uint4 p1, uint4 p2, uint4 p3) {
    return {
        ar_add_pair4(p0.x, p1.x, p2.x, p3.x),
        ar_add_pair4(p0.y, p1.y, p2.y, p3.y),
        ar_add_pair4(p0.z, p1.z, p2.z, p3.z),
        ar_add_pair4(p0.w, p1.w, p2.w, p3.w),
    };
}
__device__ __forceinline__ uint4 ar_ld_vol(const uint4* a) {
    uint4 p{};
    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(p.x), "=r"(p.y), "=r"(p.z), "=r"(p.w)
                 : "l"(a)
                 : "memory");
    return p;
}
__device__ __forceinline__ bool ar_ready(uint4 p) {
    return p.x != kArSentinel && p.y != kArSentinel && p.z != kArSentinel && p.w != kArSentinel;
}
__device__ __forceinline__ void ar_poll3(const uint4* a1, const uint4* a2, const uint4* a3,
                                         uint4& p1, uint4& p2, uint4& p3) {
    p1 = ar_ld_vol(a1), p2 = ar_ld_vol(a2), p3 = ar_ld_vol(a3);
    while (!ar_ready(p1))
        p1 = ar_ld_vol(a1);
    while (!ar_ready(p2))
        p2 = ar_ld_vol(a2);
    while (!ar_ready(p3))
        p3 = ar_ld_vol(a3);
}
__device__ __forceinline__ void ar_clear_stage(uint4* base, uint4 lay, uint2 dirty, unsigned st) {
    if (st >= lay.w)
        return;
    const size_t cap = lay.z / sizeof(uint4);
    auto* d = base + (as<size_t>(lay.y) * cap) + (st * (cap / 2));
    const unsigned n = (st == 0 ? dirty.x : dirty.y) / sizeof(uint4);
    const unsigned tid = (((blockIdx.y * gridDim.x) + blockIdx.x) * blockDim.x) + threadIdx.x;
    const unsigned stride = gridDim.x * gridDim.y * blockDim.x;
    if ((reinterpret_cast<uintptr_t>(d) & 31U) == 0U && (n & 1U) == 0U) {
        const unsigned n2 = n >> 1;
        const uint32_t s = kArSentinel;
        for (unsigned i = tid; i < n2; i += stride)
            asm volatile(
                "st.global.v8.u32 [%0], {%1, %1, %1, %1, %1, %1, %1, %1};" ::"l"(d + (i << 1)),
                "r"(s)
                : "memory");
    } else {
        constexpr uint4 s{kArSentinel, kArSentinel, kArSentinel, kArSentinel};
        for (unsigned i = tid; i < n; i += stride)
            d[i] = s;
    }
}
struct ArSrcPeers {
    const uint4 *s1, *s2, *s3;
};
template <int R>
__device__ __forceinline__ void load_shifted_post_ar(MhcPrenormBatch b, const uint4* branch4,
                                                     bf16* post, ShiftedPos pos, bf16* tile,
                                                     ArSrcPeers src, uint4 v_loc, bool use_cached) {
    const int coff = pos.thread * 8;
    if (pos.row >= b.rows) {
#pragma unroll
        for (int d = 0; d < hc_streams; ++d)
            *reinterpret_cast<uint4*>(tile + as<ptrdiff_t>(d * kSlice) + coff) =
                make_uint4(0U, 0U, 0U, 0U);
        return;
    }
    const int col = (pos.slice * kSlice) + coff;
    const auto* res = as<const bf16*>(b.residual) + (as<ptrdiff_t>(pos.row) * kResW) + col;
    const auto* mix = b.previous + (as<ptrdiff_t>(pos.row) * hc_coefficients);
    auto* next = post + (as<ptrdiff_t>(pos.row) * kResW) + col;
    float2 vals[hc_streams][4];
#pragma unroll
    for (int s = 0; s < hc_streams; ++s) {
        const uint4 rv = *reinterpret_cast<const uint4*>(res + as<ptrdiff_t>(s * hidden_width));
        const uint32_t rw[4]{rv.x, rv.y, rv.z, rv.w};
#pragma unroll
        for (int p = 0; p < 4; ++p)
            vals[s][p] = shifted_unpack(rw[p]);
    }
    const size_t idx = (as<size_t>(pos.row) * kArRowPacks) + (as<size_t>(pos.slice) * kChunks) +
                       as<size_t>(pos.thread);
    constexpr int p1 = (R + 1) % 4;
    constexpr int p2 = (R + 2) % 4;
    constexpr int p3 = (R + 3) % 4;
    uint4 pk[4];
    pk[R] = use_cached ? v_loc : ar_sanitize_u4(branch4[idx]);
    ar_poll3(src.s1 + idx, src.s2 + idx, src.s3 + idx, pk[p1], pk[p2], pk[p3]);
    const uint4 bv4 = ar_add_u4_4(pk[0], pk[1], pk[2], pk[3]);
    const uint32_t bw[4]{bv4.x, bv4.y, bv4.z, bv4.w};
    float2 bv[4];
#pragma unroll
    for (int p = 0; p < 4; ++p)
        bv[p] = shifted_unpack(bw[p]);
#pragma unroll
    for (int d = 0; d < hc_streams; ++d) {
        const float mw = mix[hc_streams + d];
        float mc[hc_streams];
#pragma unroll
        for (int s = 0; s < hc_streams; ++s)
            mc[s] = mix[((2 + s) * hc_streams) + d];
        uint32_t ow[4];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            float x = mw * bv[p].x;
            float y = mw * bv[p].y;
#pragma unroll
            for (int s = 0; s < hc_streams; ++s)
                x = __fmaf_rn(mc[s], vals[s][p].x, x), y = __fmaf_rn(mc[s], vals[s][p].y, y);
            const auto r = __floats2bfloat162_rn(x, y);
            ow[p] = *reinterpret_cast<const uint32_t*>(&r);
        }
        const uint4 ov = make_uint4(ow[0], ow[1], ow[2], ow[3]);
        *reinterpret_cast<uint4*>(next + as<ptrdiff_t>(d * hidden_width)) = ov;
        *reinterpret_cast<uint4*>(tile + as<ptrdiff_t>(d * kSlice) + coff) = ov;
    }
}
#ifdef __NVCC__
    #define SGLANG_RETAINED_CLUSTER cluster_dims(kSlices, 1, 1)
#else
    #define SGLANG_RETAINED_CLUSTER
#endif
template <bool Fused, int NTile>
__global__ void
    __attribute__((SGLANG_RETAINED_CLUSTER)) retained_shifted(MhcPrenormBatch b, ShiftedW w,
                                                              const bf16* branch, bf16* post) {
    constexpr int kG = NTile * kToks;
    __shared__ alignas(16) bf16 collapsed[kG * kSlice];
    __shared__ float partials[kG * kParts];
    const int slice = as<int>(cg::cluster_group::block_rank());
    const int first = as<int>(blockIdx.y) * kG;
    shifted_proj<Fused, NTile>(b, w.packed, partials, collapsed, first, slice, branch, post);
    shifted_finish<NTile>(b, w, first, slice, collapsed, partials);
}
struct ArScatterSpec {
    size_t cur_off, tot;
    int rows, num_y, slice, tk, ck;
    bool single;
};
template <int R, int NTile>
__device__ __forceinline__ void ar_scatter_tiles(const uint4* branch4,
                                                 const SglangOpsDeepSeekArPeersV1& ar,
                                                 ArScatterSpec sp, uint4 (&cached)[NTile]) {
    constexpr int kG = NTile * kToks;
    constexpr int p1 = (R + 1) % 4;
    constexpr int p2 = (R + 2) % 4;
    constexpr int p3 = (R + 3) % 4;
    constexpr unsigned s1 = R < p1 ? R : R - 1;
    constexpr unsigned s2 = R < p2 ? R : R - 1;
    constexpr unsigned s3 = R < p3 ? R : R - 1;
    auto* const d1 =
        reinterpret_cast<uint4*>(ar.uc_ptrs[p1]) + sp.cur_off + (as<size_t>(s1) * sp.tot);
    auto* const d2 =
        reinterpret_cast<uint4*>(ar.uc_ptrs[p2]) + sp.cur_off + (as<size_t>(s2) * sp.tot);
    auto* const d3 =
        reinterpret_cast<uint4*>(ar.uc_ptrs[p3]) + sp.cur_off + (as<size_t>(s3) * sp.tot);
    for (int ty = as<int>(blockIdx.y); ty < sp.num_y; ty += as<int>(gridDim.y)) {
        const int first = ty * kG;
#pragma unroll
        for (int nt = 0; nt < NTile; ++nt) {
            const int row = first + (nt * kToks) + sp.tk;
            if (row < sp.rows) {
                const size_t idx =
                    (as<size_t>(row) * kArRowPacks) + (as<size_t>(sp.slice) * kChunks) + sp.ck;
                const uint4 v = ar_sanitize_u4(branch4[idx]);
                if (sp.single)
                    cached[nt] = v;
                d1[idx] = v, d2[idx] = v, d3[idx] = v;
            }
        }
    }
}
__device__ __forceinline__ void ar_rotate_state(ArLamportState* state, uint4 lay, int rows) {
    __syncthreads();
    if (threadIdx.x != 0)
        return;
    const unsigned total_ctas = gridDim.x * gridDim.y;
    unsigned prev = 0;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(prev)
                 : "l"(&state->arrivals)
                 : "memory");
    if (prev + 1U == total_ctas) {
        state->layout = {(lay.x + 1U) % kArNumBufs, lay.x, lay.z, 1U};
        state->dirty_bytes = {as<uint32_t>(rows) * 3U * kArRowBytes, 0U};
        state->arrivals = 0U;
    }
}
template <int R, int NTile>
__global__ __launch_bounds__(kThreads, 2) void __attribute__((SGLANG_RETAINED_CLUSTER))
ar_retained_shifted(MhcPrenormBatch b, ShiftedW w, const bf16* branch, bf16* post,
                    SglangOpsDeepSeekArPeersV1 ar) {
    constexpr int kG = NTile * kToks;
    constexpr int p1 = (R + 1) % 4;
    constexpr int p2 = (R + 2) % 4;
    constexpr int p3 = (R + 3) % 4;
    constexpr unsigned rs1 = p1 < R ? p1 : p1 - 1;
    constexpr unsigned rs2 = p2 < R ? p2 : p2 - 1;
    constexpr unsigned rs3 = p3 < R ? p3 : p3 - 1;
    __shared__ alignas(16) bf16 tile[kG][hc_streams * kSlice];
    __shared__ alignas(16) bf16 collapsed[kG * kSlice];
    __shared__ float sums[kWarps][hc_coefficients][kG];
    __shared__ float sq[kG][kChunks][2];
    __shared__ float partials[kG * kParts];
    auto* const state = static_cast<ArLamportState*>(ar.flags[R]);
    const uint4 lay = state->layout;
    const uint2 dirty = state->dirty_bytes;
    const size_t cur_off = as<size_t>(lay.x) * (lay.z / sizeof(uint4));
    const size_t tot = as<size_t>(b.rows) * kArRowPacks;
    const int slice = as<int>(cg::cluster_group::block_rank());
    const int t = as<int>(threadIdx.x);
    const int tk = t / kChunks;
    const int ck = t % kChunks;
    const int num_y = (b.rows + kG - 1) / kG;
    const bool single = num_y <= as<int>(gridDim.y);
    const auto* branch4 = reinterpret_cast<const uint4*>(branch);
    uint4 cached[NTile]{};
    ar_scatter_tiles<R, NTile>(branch4, ar, {cur_off, tot, b.rows, num_y, slice, tk, ck, single},
                               cached);
    ar_clear_stage(reinterpret_cast<uint4*>(ar.uc_ptrs[R]), lay, dirty, 0U);
    ar_clear_stage(reinterpret_cast<uint4*>(ar.uc_ptrs[R]), lay, dirty, 1U);
    auto* const loc_cur = reinterpret_cast<uint4*>(ar.uc_ptrs[R]) + cur_off;
    const ArSrcPeers src{
        loc_cur + (as<size_t>(rs1) * tot),
        loc_cur + (as<size_t>(rs2) * tot),
        loc_cur + (as<size_t>(rs3) * tot),
    };
    for (int ty = as<int>(blockIdx.y); ty < num_y; ty += as<int>(gridDim.y)) {
        const int first = ty * kG;
#pragma unroll
        for (int nt = 0; nt < NTile; ++nt) {
            const int g = (nt * kToks) + tk;
            load_shifted_post_ar<R>(b, branch4, post, {first + g, slice, ck}, tile[g], src,
                                    cached[nt], single);
        }
        __syncthreads();
        shifted_mma_tiles<NTile>(tile, w.packed, slice, sums);
#pragma unroll
        for (int nt = 0; nt < NTile; ++nt) {
            const int g = (nt * kToks) + tk;
            if (first + g < b.rows)
                shifted_collapse(
                    tile[g],
                    CollapseCtx(b.previous + (as<ptrdiff_t>(first + g) * hc_coefficients),
                                collapsed + (as<ptrdiff_t>(g) * kSlice), ck),
                    sq[g][ck]);
        }
        __syncthreads();
        shifted_reduce_parts<NTile>(sums, sq, partials, first, b);
        shifted_finish<NTile>(b, w, first, slice, collapsed, partials);
        if (ty + as<int>(gridDim.y) < num_y)
            cg::cluster_group::sync();
    }
    ar_rotate_state(state, lay, b.rows);
}
#undef SGLANG_RETAINED_CLUSTER
bool ok_rows(int r) {
    return r > 0;
}
std::atomic<int>& ar_max_clusters_slot(int dev, int idx) noexcept {
    static std::atomic<int> table[64][2]{};
    return table[dev][idx];
}
template <int NTile>
cudaError_t launch_ar_rank(int rank, dim3 grid, MhcPrenormBatch b, ShiftedW sw, const bf16* br,
                           bf16* post, SglangOpsDeepSeekArPeersV1 ar, cudaStream_t s) {
    switch (rank) {
    case 0:
        ar_retained_shifted<0, NTile><<<grid, kThreads, 0, s>>>(b, sw, br, post, ar);
        break;
    case 1:
        ar_retained_shifted<1, NTile><<<grid, kThreads, 0, s>>>(b, sw, br, post, ar);
        break;
    case 2:
        ar_retained_shifted<2, NTile><<<grid, kThreads, 0, s>>>(b, sw, br, post, ar);
        break;
    case 3:
        ar_retained_shifted<3, NTile><<<grid, kThreads, 0, s>>>(b, sw, br, post, ar);
        break;
    default:
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
template <int NTile> cudaError_t prep_ar_ntile(int32_t dev) {
    for (const auto* k : {
             reinterpret_cast<const void*>(ar_retained_shifted<0, NTile>),
             reinterpret_cast<const void*>(ar_retained_shifted<1, NTile>),
             reinterpret_cast<const void*>(ar_retained_shifted<2, NTile>),
             reinterpret_cast<const void*>(ar_retained_shifted<3, NTile>),
         })
        if (const auto e =
                cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
            e != cudaSuccess)
            return e;
    if (dev >= 0 && dev < 64) {
        cudaLaunchConfig_t cfg{};
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeClusterDimension;
        attr.val.clusterDim = {kSlices, 1, 1};
        cfg.gridDim = dim3(kSlices, 1, 1);
        cfg.blockDim = dim3(kThreads, 1, 1);
        cfg.attrs = &attr;
        cfg.numAttrs = 1;
        int ncl = 0;
        if (cudaOccupancyMaxActiveClusters(&ncl, ar_retained_shifted<0, NTile>, &cfg) ==
                cudaSuccess &&
            ncl > 0)
            ar_max_clusters_slot(dev, NTile - 1).store(ncl, std::memory_order_relaxed);
    }
    return cudaSuccess;
}
__global__ void pack_requests(const int32_t* hist, const uint32_t* tmap, unsigned rows,
                              __grid_constant__ const EngramHashLayout lay, int rank,
                              EngramRoutes routes) {
    const unsigned row = (blockIdx.x * kWpb) + (threadIdx.x / kWarp);
    const unsigned lane = threadIdx.x % kWarp;
    if (row >= rows)
        return;
    const unsigned long long prod =
        lane < engram_lookbacks
            ? tmap[hist[(row * engram_lookbacks) + lane]] * lay.multipliers[lane]
            : 0;
    const auto h2 = __shfl_sync(kFull, prod, 0) ^ __shfl_sync(kFull, prod, 1);
    const auto h3 = h2 ^ __shfl_sync(kFull, prod, 2);
    const auto h4 = h3 ^ __shfl_sync(kFull, prod, 3);
    int owner = rank;
    uint32_t lrow = 0;
    if (lane < engram_columns) {
        uint64_t hash = h4;
        if (lane < engram_heads)
            hash = h2;
        else if (lane < 2 * engram_heads)
            hash = h3;
        const auto col = lay.columns[lane];
        const uint64_t rem = hash - (__umul64hi(hash, col.reciprocal) * col.prime);
        const auto id = as<uint32_t>(rem >= col.prime ? rem - col.prime : rem) + col.offset;
        owner = as<int>(id >= lay.shard_end[0]) + as<int>(id >= lay.shard_end[1]) +
                as<int>(id >= lay.shard_end[2]);
        lrow = id - (owner == 0 ? 0 : lay.shard_end[owner - 1]);
    }
    const unsigned remote = __ballot_sync(kFull, as<int>(owner != rank));
    if (lane >= engram_columns)
        return;
    const unsigned out = (row * engram_columns) + lane;
    if (owner == rank) {
        routes.rows[out] = kLocBit | lrow;
        return;
    }
    const unsigned same = __match_any_sync(remote, owner);
    const int ldr = __ffs(as<int>(same)) - 1;
    unsigned first = as<unsigned>(ldr) == lane ? atomicAdd(&routes.counts[owner], __popc(same)) : 0;
    first = __shfl_sync(same, first, ldr);
    const auto route = (as<unsigned>(owner) * rows * engram_columns) + first +
                       as<unsigned>(__popc(same & ((1U << lane) - 1U)));
    routes.requests[route] = lrow, routes.rows[out] = route;
}
__global__ void pack_responses(const uint32_t* reqs, AbiMatrix shard, EngramPackedRow* res,
                               unsigned cnt) {
    const unsigned idx = (blockIdx.x * kWpb) + (threadIdx.x / kWarp);
    const unsigned lane = threadIdx.x % kWarp;
    if (idx >= cnt)
        return;
    const auto row = reqs[idx];
    res[idx].values[lane] = as<const uint64_t*>(shard.data)[(as<size_t>(row) * kWarp) + lane];
    if (lane == 0)
        res[idx].scales = reinterpret_cast<const uint64_t*>(shard.scales)[row];
}
__global__ void unpack(const uint32_t* routes, unsigned stride, EngramOffsets offs, AbiMatrix shard,
                       const EngramPackedRow* res, uint4* out, unsigned cnt) {
    const unsigned idx = (blockIdx.x * kWpb) + (threadIdx.x / kWarp);
    const unsigned lane = threadIdx.x % kWarp;
    if (idx >= cnt)
        return;
    const auto route = routes[idx];
    unsigned long long scales = 0;
    uint64_t vals = 0;
    if ((route & kLocBit) != 0) {
        const auto row = route & ~kLocBit;
        vals = as<const uint64_t*>(shard.data)[(as<size_t>(row) * kWarp) + lane];
        if (lane == 0)
            scales = reinterpret_cast<const uint64_t*>(shard.scales)[row];
    } else {
        const unsigned own = route / stride;
        const auto& r = res[offs.start[own] + route - (own * stride)];
        vals = r.values[lane];
        if (lane == 0)
            scales = r.scales;
    }
    scales = __shfl_sync(kFull, scales, 0);
    const unsigned b = as<unsigned>(scales >> ((lane / 4) * 8)) & 255U;
    unsigned sbits = b << 23;
    if (b == 0)
        sbits = 0x00400000U;
    else if (b == 255)
        sbits = 0x7fc00000U;
    const float sc = __uint_as_float(sbits);
    unsigned conv[4];
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const auto p = __half22float2(
            __nv_cvt_fp8x2_to_halfraw2(as<__nv_fp8x2_storage_t>(vals >> (16U * i)), __NV_E4M3));
        const auto bf = __float22bfloat162_rn({p.x * sc, p.y * sc});
        conv[i] = as<unsigned>(__bfloat16_as_ushort(__low2bfloat16(bf))) |
                  (as<unsigned>(__bfloat16_as_ushort(__high2bfloat16(bf))) << 16);
    }
    out[(idx * kWarp) + lane] = make_uint4(conv[0], conv[1], conv[2], conv[3]);
}
__global__ void gather_p2p(const int32_t* hist, const uint32_t* tmap, unsigned rows,
                           __grid_constant__ const EngramHashLayout lay, EngramPeerTables peers,
                           uint4* out) {
    const unsigned idx = (blockIdx.x * kWpb) + (threadIdx.x / kWarp);
    const unsigned lane = threadIdx.x % kWarp;
    if (idx >= rows * engram_columns)
        return;
    const unsigned row = idx / engram_columns;
    const unsigned col_i = idx % engram_columns;
    const unsigned long long prod =
        lane < engram_lookbacks
            ? tmap[hist[(row * engram_lookbacks) + lane]] * lay.multipliers[lane]
            : 0;
    const auto h2 = __shfl_sync(kFull, prod, 0) ^ __shfl_sync(kFull, prod, 1);
    const auto h3 = h2 ^ __shfl_sync(kFull, prod, 2);
    const auto h4 = h3 ^ __shfl_sync(kFull, prod, 3);
    uint64_t hash = h4;
    if (col_i < engram_heads)
        hash = h2;
    else if (col_i < 2 * engram_heads)
        hash = h3;
    const auto col = lay.columns[col_i];
    const uint64_t rem = hash - (__umul64hi(hash, col.reciprocal) * col.prime);
    const auto id = as<uint32_t>(rem >= col.prime ? rem - col.prime : rem) + col.offset;
    const int owner = as<int>(id >= lay.shard_end[0]) + as<int>(id >= lay.shard_end[1]) +
                      as<int>(id >= lay.shard_end[2]);
    const uint32_t lrow = id - (owner == 0 ? 0 : lay.shard_end[owner - 1]);
    const uint64_t vals = peers.values[owner][(as<size_t>(lrow) * kWarp) + lane];
    unsigned long long scales = lane == 0 ? peers.scales[owner][lrow] : 0;
    scales = __shfl_sync(kFull, scales, 0);
    const unsigned b = as<unsigned>(scales >> ((lane / 4) * 8)) & 255U;
    unsigned sbits = b << 23;
    if (b == 0)
        sbits = 0x00400000U;
    else if (b == 255)
        sbits = 0x7fc00000U;
    const float sc = __uint_as_float(sbits);
    unsigned conv[4];
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const auto p = __half22float2(
            __nv_cvt_fp8x2_to_halfraw2(as<__nv_fp8x2_storage_t>(vals >> (16U * i)), __NV_E4M3));
        const auto bf = __float22bfloat162_rn({p.x * sc, p.y * sc});
        conv[i] = as<unsigned>(__bfloat16_as_ushort(__low2bfloat16(bf))) |
                  (as<unsigned>(__bfloat16_as_ushort(__high2bfloat16(bf))) << 16);
    }
    out[(idx * kWarp) + lane] = make_uint4(conv[0], conv[1], conv[2], conv[3]);
}
}
size_t mhc_packed_proj_bytes() noexcept {
    return as<size_t>(kPackElems) * sizeof(uint4);
}
cudaError_t mhc_prepare_shifted(int32_t dev) {
    static std::atomic<uint64_t> ready{0};
    const bool configure = dev < 0 || dev >= 64 ||
                           (ready.fetch_or(uint64_t{1} << as<unsigned>(dev)) &
                            (uint64_t{1} << as<unsigned>(dev))) == 0;
    if (!configure)
        return cudaSuccess;
    if (const auto e = cudaFuncSetAttribute(retained_shifted<false, 1>,
                                            cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        e != cudaSuccess)
        return e;
    if (const auto e = cudaFuncSetAttribute(retained_shifted<true, 1>,
                                            cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        e != cudaSuccess)
        return e;
    if (const auto e = cudaFuncSetAttribute(retained_shifted<false, 2>,
                                            cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        e != cudaSuccess)
        return e;
    if (const auto e = cudaFuncSetAttribute(retained_shifted<true, 2>,
                                            cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        e != cudaSuccess)
        return e;
    if (const auto e = prep_ar_ntile<1>(dev); e != cudaSuccess)
        return e;
    return prep_ar_ntile<2>(dev);
}
cudaError_t mhc_pack_proj(const float* proj, void* packed, cudaStream_t s) {
    pack_mhc_proj_k<<<(kPackElems + kThr - 1) / kThr, kThr, 0, s>>>(proj, as<uint4*>(packed));
    return cudaGetLastError();
}
int32_t mhc_shifted_supported(int32_t rows) noexcept {
    return ok_rows(rows) ? 1 : 0;
}
int32_t mhc_ar_shifted_supported(int32_t rows) noexcept {
    return rows > 0 && rows <= kArMaxRows ? 1 : 0;
}
cudaError_t mhc_launch_ar_shifted(const SglangOpsDeepSeekMhcShiftedV1* req,
                                  const SglangOpsDeepSeekArPeersV1* ar, cudaStream_t s) {
    if (req == nullptr || ar == nullptr || req->packed == nullptr || req->branch_out == nullptr ||
        req->post_out == nullptr || req->rows <= 0 || req->rows > kArMaxRows || ar->rank < 0 ||
        ar->rank >= SGLANG_OPS_DEEPSEEK_DEP_RANKS)
        return cudaErrorInvalidValue;
    if (as<size_t>(req->rows) * 3U * kArRowBytes > ar->buffer_size_bytes)
        return cudaErrorInvalidValue;
    for (int r = 0; r < SGLANG_OPS_DEEPSEEK_DEP_RANKS; ++r)
        if (ar->uc_ptrs[r] == 0 || ar->flags[r] == nullptr)
            return cudaErrorInvalidValue;
    int dev = -1;
    if (const auto e = cudaGetDevice(&dev); e != cudaSuccess)
        return e;
    const MhcPrenormBatch b{req->residual, req->previous, req->current, req->input, req->rows};
    const ShiftedW sw{req->scale, req->base, req->norm, as<const uint4*>(req->packed)};
    const int nt = b.rows <= 96 ? 1 : 2;
    const int ncl = dev >= 0 && dev < 64
                        ? ar_max_clusters_slot(dev, nt - 1).load(std::memory_order_relaxed)
                        : 0;
    const int lim = ncl > 0 ? ncl : 8;
    const int ny = (b.rows + (nt * kToks) - 1) / (nt * kToks);
    const dim3 grid(kSlices, std::min(ny, lim));
    if (nt == 1)
        return launch_ar_rank<1>(ar->rank, grid, b, sw, as<const bf16*>(req->branch_out),
                                 as<bf16*>(req->post_out), *ar, s);
    return launch_ar_rank<2>(ar->rank, grid, b, sw, as<const bf16*>(req->branch_out),
                             as<bf16*>(req->post_out), *ar, s);
}
cudaError_t mhc_launch_shifted(const SglangOpsDeepSeekMhcShiftedV1* req, int32_t with_post,
                               cudaStream_t s) {
    if (req == nullptr || !ok_rows(req->rows) || req->packed == nullptr)
        return cudaErrorInvalidValue;
    const MhcPrenormBatch b{req->residual, req->previous, req->current, req->input, req->rows};
    const ShiftedW sw{req->scale, req->base, req->norm, as<const uint4*>(req->packed)};
    if (with_post != 0) {
        if (b.rows <= 96)
            retained_shifted<true, 1>
                <<<dim3(kSlices, (b.rows + kToks - 1) / kToks), kThreads, 0, s>>>(
                    b, sw, as<const bf16*>(req->branch_out), as<bf16*>(req->post_out));
        else
            retained_shifted<true, 2>
                <<<dim3(kSlices, (b.rows + (2 * kToks) - 1) / (2 * kToks)), kThreads, 0, s>>>(
                    b, sw, as<const bf16*>(req->branch_out), as<bf16*>(req->post_out));
    } else {
        if (b.rows <= 96)
            retained_shifted<false, 1>
                <<<dim3(kSlices, (b.rows + kToks - 1) / kToks), kThreads, 0, s>>>(b, sw, nullptr,
                                                                                  nullptr);
        else
            retained_shifted<false, 2>
                <<<dim3(kSlices, (b.rows + (2 * kToks) - 1) / (2 * kToks)), kThreads, 0, s>>>(
                    b, sw, nullptr, nullptr);
    }
    return cudaGetLastError();
}
cudaError_t engram_pack_requests(const int32_t* h, const uint32_t* tm, EngramHashLayout l,
                                 int32_t n, int32_t rank, EngramRoutes r, cudaStream_t s) {
    pack_requests<<<(n + kWpb - 1) / kWpb, kThr, 0, s>>>(h, tm, as<unsigned>(n), l, rank, r);
    return cudaGetLastError();
}
cudaError_t engram_pack_responses(const uint32_t* req, AbiMatrix sh, EngramPackedRow* res,
                                  int32_t n, cudaStream_t s) {
    pack_responses<<<(n + kWpb - 1) / kWpb, kThr, 0, s>>>(req, sh, res, as<unsigned>(n));
    return cudaGetLastError();
}
cudaError_t engram_unpack(const uint32_t* r, int32_t stride, EngramOffsets offs, AbiMatrix sh,
                          const EngramPackedRow* res, void* out, int32_t rows, cudaStream_t s) {
    const int n = rows * engram_columns;
    unpack<<<(n + kWpb - 1) / kWpb, kThr, 0, s>>>(r, as<unsigned>(stride), offs, sh, res,
                                                  as<uint4*>(out), as<unsigned>(n));
    return cudaGetLastError();
}
cudaError_t engram_gather_p2p(const int32_t* h, const uint32_t* tm, EngramHashLayout l,
                              EngramPeerTables peers, void* out, int32_t rows, cudaStream_t s) {
    if (rows <= 0)
        return cudaSuccess;
    const int n = rows * engram_columns;
    gather_p2p<<<(n + kWpb - 1) / kWpb, kThr, 0, s>>>(h, tm, as<unsigned>(rows), l, peers,
                                                      as<uint4*>(out));
    return cudaGetLastError();
}
}
