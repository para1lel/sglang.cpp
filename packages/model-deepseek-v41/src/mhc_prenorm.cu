#include "sglang/model_deepseek_v41/core.h"
#include "sglang/ops/deepseek_v41.h"
#include <atomic>
#include <cooperative_groups.h>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math_constants.h>
#include <stdexcept>
#include <string>
namespace sglang::deepseek_v41 {
namespace {
using bf16 = __nv_bfloat16;
using bf162 = __nv_bfloat162;
namespace cg = cooperative_groups;
template <class T, class U> __host__ __device__ constexpr T as(U x) noexcept {
    return static_cast<T>(x);
}
constexpr int kWarp = 32, kThr = 256, kSink = 20, kResW = hc_streams * hidden_width, kSlices = 16,
              kSlice = hidden_width / kSlices, kWarps = 10, kSteps = 8, kToks = 8,
              kChunks = kSlice / 8, kThreads = kWarps * kWarp, kParts = hc_coefficients + 2,
              kPackElems = kSlices * kSteps * kWarps * 3 * kWarp, kTileT = 4 * kThr,
              kTiles = (vocabulary + kTileT - 1) / kTileT, kWpb = kThr / kWarp, kFragW = 8,
              kFragP = kFragW / 2, kFragR = 3, kRowW = kThr * kFragW,
              kProjW = (hc_streams + 1) * hidden_width;
constexpr unsigned kFull = 0xffffffffU;
constexpr uint32_t kLocBit = 1U << 31;
constexpr float kMixEps = 1e-6F, kInvSqrt = 0x1.c9f25cp-7F, kLog2E = 0x1.715476p+0F;
constexpr double kCumErr = 0x1p-20;
static_assert(kTiles <= kThr && vocabulary % 2 == 0 &&
              sizeof(EngramPackedRow) == engram_row_width + engram_scale_width &&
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
    const auto* res = as<const bf16*>(b.residual) + as<ptrdiff_t>(pos.row * kResW) + col;
    const auto* out = branch + as<ptrdiff_t>(pos.row * hidden_width) + col;
    const auto* mix = b.previous + as<ptrdiff_t>(pos.row * hc_coefficients);
    auto* next = post + as<ptrdiff_t>(pos.row * kResW) + col;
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
            const auto* src = res + as<ptrdiff_t>(min(first + tok, b.rows - 1) * kResW) +
                              as<ptrdiff_t>((wd / kSlice) * hidden_width) + start + (wd % kSlice);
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
                             CollapseCtx(b.previous + as<ptrdiff_t>(row * hc_coefficients),
                                         col_in + as<ptrdiff_t>(g * kSlice), ck),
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
    __shared__ float partials[kG * kParts], coeffs[hc_coefficients], inv0, invs[kG];
    const int slice = as<int>(cg::cluster_group::block_rank());
    const int first = as<int>(blockIdx.y) * kG;
    const int lane = as<int>(threadIdx.x);
    shifted_proj<Fused, NTile>(b, w.packed, partials, collapsed, first, slice, branch, post);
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
        auto* mix = b.current + as<ptrdiff_t>((first + slice) * hc_coefficients);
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
        *reinterpret_cast<uint4*>(as<bf16*>(b.input) + as<ptrdiff_t>((first + tok) * hidden_width) +
                                  soff + col) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
    }
}
#undef SGLANG_RETAINED_CLUSTER
bool ok_rows(int r) {
    return r > 0 && r <= 256;
}
struct Maximum {
    float val;
    int tok;
    unsigned nan;
};
struct ReadMax {
    __device__ Maximum operator()(Maximum l, Maximum r) const {
        const unsigned nan = l.nan | r.nan;
        if (r.val > l.val || (r.val == l.val && r.tok < l.tok))
            l = r;
        return {l.val, l.tok, nan};
    }
};
struct Tile {
    Maximum mx;
    double wsum, mass, norm;
};
using MaxRed = cub::BlockReduce<Maximum, kThr>;
using MassRed = cub::BlockReduce<double, kThr>;
using MassScan = cub::BlockScan<double, kThr>;
using TokRed = cub::BlockReduce<int32_t, kThr>;
__device__ float score(const uint16_t* row, int t) {
    return __uint_as_float(as<uint32_t>(row[t]) << 16U);
}
__device__ Tile* row_tiles(const OrdinarySampling& b, int lane) {
    return as<Tile*>(b.tiles) + (as<size_t>(lane) * kTiles);
}
__device__ const uint16_t* logits(const OrdinarySampling& b, int lane) {
    return b.logits + (as<size_t>(b.inputs[lane].score_offset) * vocabulary);
}
__device__ Maximum tile_max(const Tile* tiles, int tid) {
    return tid < kTiles ? tiles[tid].mx : Maximum{-CUDART_INF_F, vocabulary, 0};
}
__global__ void widen(const ushort2* in, float2* out, int pairs) {
    if (const auto i = as<int>((blockIdx.x * blockDim.x) + threadIdx.x); i < pairs) {
        const auto b = in[i];
        out[i] = make_float2(__uint_as_float(as<uint32_t>(b.x) << 16U),
                             __uint_as_float(as<uint32_t>(b.y) << 16U));
    }
}
__global__ void find_maximum(OrdinarySampling b) {
    const int lane = as<int>(blockIdx.y);
    const int tile = as<int>(blockIdx.x);
    const int first = tile * kTileT;
    const auto* row = logits(b, lane);
    Maximum loc{-CUDART_INF_F, vocabulary, 0};
    for (int t = first + as<int>(threadIdx.x); t < min(first + kTileT, vocabulary); t += kThr) {
        const float v = score(row, t);
        const bool nan = isnan(v);
        loc = ReadMax{}(loc, {nan ? -CUDART_INF_F : v, t, nan ? 1U : 0U});
    }
    __shared__ MaxRed::TempStorage s;
    const Maximum mx = MaxRed(s).Reduce(loc, ReadMax{});
    if (threadIdx.x == 0)
        row_tiles(b, lane)[tile].mx = mx;
}
__global__ void calc_weights(OrdinarySampling b) {
    const int lane = as<int>(blockIdx.y);
    const int tile = as<int>(blockIdx.x);
    const int tid = as<int>(threadIdx.x);
    if (b.inputs[lane].greedy)
        return;
    auto* tiles = row_tiles(b, lane);
    __shared__ union {
        MaxRed::TempStorage m;
        MassRed::TempStorage s;
    } tmp;
    __shared__ Maximum mx;
    const auto sel = MaxRed(tmp.m).Reduce(tile_max(tiles, tid), ReadMax{});
    if (tid == 0)
        mx = sel;
    __syncthreads();
    if (mx.nan != 0 || !isfinite(mx.val)) {
        if (tid == 0)
            tiles[tile].wsum = 0;
        return;
    }
    const auto* row = logits(b, lane);
    auto* wts = b.weights + (as<size_t>(lane) * vocabulary);
    const int first = tile * kTileT;
    double loc = 0;
    for (int t = first + tid; t < min(first + kTileT, vocabulary); t += kThr) {
        const auto w = as<float>(exp(as<double>(score(row, t)) - mx.val));
        wts[t] = w, loc += w;
    }
    const double sum = MassRed(tmp.s).Sum(loc);
    if (tid == 0)
        tiles[tile].wsum = sum;
}
__global__ void calc_masses(OrdinarySampling b) {
    const int lane = as<int>(blockIdx.y);
    const int tile = as<int>(blockIdx.x);
    const int tid = as<int>(threadIdx.x);
    if (b.inputs[lane].greedy)
        return;
    auto* tiles = row_tiles(b, lane);
    __shared__ MassRed::TempStorage s;
    __shared__ double norm;
    const double tot = MassRed(s).Sum(tid < kTiles ? tiles[tid].wsum : 0);
    if (tid == 0) {
        norm = tot;
        if (tile == 0)
            tiles[0].norm = tot;
    }
    __syncthreads();
    if (norm == 0)
        return;
    const auto* wts = b.weights + (as<size_t>(lane) * vocabulary);
    const int first = tile * kTileT;
    double loc = 0;
    for (int t = first + tid; t < min(first + kTileT, vocabulary); t += kThr)
        loc += as<float>(as<double>(wts[t]) / norm);
    const double mass = MassRed(s).Sum(loc);
    if (tid == 0)
        tiles[tile].mass = mass;
}
struct StripeQ {
    const float* weights;
    double norm, pfx, u;
    int stripe;
};
__device__ int32_t scan_stripe(StripeQ q, int tid, MassScan::TempStorage& sc,
                               TokRed::TempStorage& r) {
    int32_t cand = vocabulary;
    for (int f = q.stripe * kTileT; f < (q.stripe + 1) * kTileT; f += kThr) {
        const int t = f + tid;
        const double m = t < vocabulary ? as<float>(as<double>(q.weights[t]) / q.norm) : 0;
        double b0 = 0;
        double tot = 0;
        MassScan(sc).ExclusiveSum(m, b0, tot);
        if (q.u > (q.pfx + b0) + kCumErr && q.u < (q.pfx + b0 + m) - kCumErr)
            cand = t;
        q.pfx += tot, __syncthreads();
    }
    return TokRed(r).Reduce(cand, cuda::minimum<>{});
}
__global__ void select_token(OrdinarySampling b) {
    const int lane = as<int>(blockIdx.x);
    const int tid = as<int>(threadIdx.x);
    const auto* tiles = row_tiles(b, lane);
    __shared__ union {
        MaxRed::TempStorage m;
        MassScan::TempStorage sc;
        TokRed::TempStorage r;
    } tmp;
    if (b.inputs[lane].greedy) {
        const auto mx = MaxRed(tmp.m).Reduce(tile_max(tiles, tid), ReadMax{});
        if (tid == 0)
            b.tokens[lane] = isfinite(mx.val) && !isnan(score(logits(b, lane), 0)) ? mx.tok : -1;
        return;
    }
    if (tiles[0].norm == 0) {
        if (tid == 0)
            b.tokens[lane] = -1;
        return;
    }
    __shared__ int stripe;
    __shared__ double pfx_tbl[kTiles];
    const double u = b.inputs[lane].uniform;
    const double mass = tid < kTiles ? tiles[tid].mass : 0;
    double before = 0;
    MassScan(tmp.sc).ExclusiveSum(mass, before);
    __syncthreads();
    const int win =
        TokRed(tmp.r).Reduce(mass > 0 && u <= before + mass ? tid : kTiles, cuda::minimum<>{});
    if (tid == 0)
        stripe = win;
    if (tid < kTiles)
        pfx_tbl[tid] = before;
    __syncthreads();
    const int32_t tok = stripe == kTiles
                            ? vocabulary
                            : scan_stripe(StripeQ(b.weights + (as<size_t>(lane) * vocabulary),
                                                  tiles[0].norm, pfx_tbl[stripe], u, stripe),
                                          tid, tmp.sc, tmp.r);
    if (tid == 0)
        b.tokens[lane] = tok == vocabulary ? ordinary_sample_host : tok;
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
__global__ void pack_responses(const uint32_t* reqs, Matrix shard, EngramPackedRow* res,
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
__global__ void unpack(const uint32_t* routes, unsigned stride, EngramOffsets offs, Matrix shard,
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
struct Pair {
    unsigned long long bits;
    __device__ Pair operator+(Pair r) const {
        Pair o{};
        asm("add.f32x2 %0, %1, %2;" : "=l"(o.bits) : "l"(bits), "l"(r.bits));
        return o;
    }
    __device__ Pair operator*(Pair r) const {
        Pair o{};
        asm("mul.f32x2 %0, %1, %2;" : "=l"(o.bits) : "l"(bits), "l"(r.bits));
        return o;
    }
};
__device__ Pair fma_pair(Pair a, Pair b, Pair c) {
    Pair o{};
    asm("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(o.bits) : "l"(a.bits), "l"(b.bits), "l"(c.bits));
    return o;
}
__device__ void to_frag(Pair (&out)[kFragP], uint4 f) {
    const uint32_t v[4]{f.x, f.y, f.z, f.w};
#pragma unroll
    for (int i = 0; i < 4; ++i)
        out[i] = {((as<unsigned long long>(v[i]) & 0xffff0000ULL) << 32) | (v[i] << 16)};
}
__device__ float reg_sum(const Pair (&a)[kFragR][kFragP], const Pair (&b)[kFragR][kFragP]) {
    Pair s[kFragR];
#pragma unroll
    for (int r = 0; r < kFragR; ++r)
        s[r] = fma_pair(a[r][0], b[r][0], a[r][1] * b[r][1]) +
               fma_pair(a[r][2], b[r][2], a[r][3] * b[r][3]);
    const Pair tot = (s[0] + s[1]) + s[2];
    return __uint_as_float(as<uint32_t>(tot.bits)) + __uint_as_float(as<uint32_t>(tot.bits >> 32));
}
struct GateSums {
    float hsq, ksq, dot;
};
__device__ GateSums warp_sum(GateSums s, int st) {
#pragma unroll
    for (; st > 0; st /= 2)
        s.hsq += __shfl_xor_sync(kFull, s.hsq, st), s.ksq += __shfl_xor_sync(kFull, s.ksq, st),
            s.dot += __shfl_xor_sync(kFull, s.dot, st);
    return s;
}
__device__ float div_f32(float2 p) {
    float r{};
    asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(p.x), "f"(p.y));
    return r;
}
struct GateIn {
    const uint4 *proj, *qw, *kw;
};
__device__ __forceinline__ float gate_coeff(GateSums sums) {
    float rh{};
    float rk{};
    float root{};
    float ex{};
    asm("rsqrt.approx.ftz.f32 %0, %1;"
        : "=f"(rh)
        : "f"(div_f32({sums.hsq, hidden_width}) + rms_epsilon));
    asm("rsqrt.approx.ftz.f32 %0, %1;"
        : "=f"(rk)
        : "f"(div_f32({sums.ksq, hidden_width}) + rms_epsilon));
    const float sc = (rh * rk) * kInvSqrt * sums.dot;
    asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(root) : "f"(fmaxf(fabsf(sc), kMixEps)));
    asm("ex2.approx.f32 %0, %1;" : "=f"(ex) : "f"((sc < 0.0F ? root : -root) * kLog2E));
    return div_f32({1.0F, 1.0F + ex});
}
__global__ void gate(uint4* res, GateIn in, const uint16_t* imask) {
    const auto row = as<size_t>(blockIdx.x / hc_streams);
    if (imask != nullptr && imask[row] != 0)
        return;
    const auto st = as<size_t>(blockIdx.x % hc_streams);
    const auto woff = st * (hidden_width / kFragW);
    const int tid = as<int>(threadIdx.x);
    const int lane = tid % kWarp;
    const int warp = tid / kWarp;
    auto* hid = res + (row * hc_streams * hidden_width / kFragW) + woff;
    const auto* proj = in.proj + (row * kProjW / kFragW);
    const auto* key = proj + woff;
    const auto* val = proj + (hc_streams * hidden_width / kFragW);
    Pair x[kFragR][kFragP];
    Pair k[kFragR][kFragP];
    Pair q[kFragR][kFragP];
#pragma unroll
    for (int i = 0; i < kFragR; ++i) {
        const int f = tid + (i * kThr);
        const bool ok = (i * kRowW) + (tid * kFragW) < hidden_width;
        const uint4 z{};
        Pair g[kFragP];
        to_frag(x[i], ok ? hid[f] : z), to_frag(k[i], ok ? key[f] : z),
            to_frag(q[i], ok ? in.qw[woff + f] : z), to_frag(g, ok ? in.kw[woff + f] : z);
#pragma unroll
        for (int p = 0; p < kFragP; ++p)
            q[i][p] = (x[i][p] * q[i][p]) * g[p];
    }
    GateSums sums = warp_sum({reg_sum(x, x), reg_sum(k, k), reg_sum(q, k)}, kWarp / 2);
    __shared__ GateSums wsums[kWpb];
    __shared__ float gval;
    if (lane == 0)
        wsums[warp] = sums;
    __syncthreads();
    if (warp == 0) {
        sums = warp_sum(wsums[lane % kWpb], kWpb / 2);
        if (lane == 0)
            gval = gate_coeff(sums);
    }
    __syncthreads();
    const auto bits = as<unsigned long long>(__float_as_uint(gval));
    const Pair gp{(bits << 32) | bits};
#pragma unroll
    for (int i = 0; i < kFragR; ++i) {
        const int f = tid + (i * kThr);
        if ((i * kRowW) + (tid * kFragW) < hidden_width) {
            Pair v[kFragP];
            to_frag(v, val[f]);
            uint32_t out[kFragP];
#pragma unroll
            for (int p = 0; p < kFragP; ++p) {
                const Pair r = fma_pair(gp, v[p], x[i][p]);
                asm("cvt.rn.bf16x2.f32 %0, %1, %2;"
                    : "=r"(out[p])
                    : "f"(__uint_as_float(as<uint32_t>(r.bits >> 32))),
                      "f"(__uint_as_float(as<uint32_t>(r.bits))));
            }
            hid[f] = make_uint4(out[0], out[1], out[2], out[3]);
        }
    }
}
}
bool mhc_shifted_post(const MhcWeights& w, const MhcPrenormBatch& b, const void* br, void* post) {
    if (!ok_rows(b.rows) || w.packed == nullptr)
        return false;
    const ShiftedW sw{w.scale, w.base, w.norm, as<const uint4*>(w.packed)};
    if (b.rows <= 96)
        retained_shifted<true, 1>
            <<<dim3(kSlices, (b.rows + kToks - 1) / kToks), kThreads, 0, b.stream>>>(
                b, sw, as<const bf16*>(br), as<bf16*>(post));
    else
        retained_shifted<true, 2>
            <<<dim3(kSlices, (b.rows + (2 * kToks) - 1) / (2 * kToks)), kThreads, 0, b.stream>>>(
                b, sw, as<const bf16*>(br), as<bf16*>(post));
    check_cuda(cudaGetLastError());
    return true;
}
void mhc_shifted(const MhcWeights& w, const MhcPrenormBatch& b) {
    if (ok_rows(b.rows) && w.packed != nullptr) {
        const ShiftedW sw{w.scale, w.base, w.norm, as<const uint4*>(w.packed)};
        if (b.rows <= 96)
            retained_shifted<false, 1>
                <<<dim3(kSlices, (b.rows + kToks - 1) / kToks), kThreads, 0, b.stream>>>(
                    b, sw, nullptr, nullptr);
        else
            retained_shifted<false, 2><<<dim3(kSlices, (b.rows + (2 * kToks) - 1) / (2 * kToks)),
                                         kThreads, 0, b.stream>>>(b, sw, nullptr, nullptr);
        check_cuda(cudaGetLastError());
        return;
    }
    begin_mhc(w, b.residual, b.previous, b.current, b.input, b.rows, b.stream, MhcPrecision::tf32,
              b.scratch);
}
MhcWeights load_mhc(const RankWeights& w, std::string_view pfx, MhcBranch branch) {
    static std::atomic<uint64_t> ready{0};
    const int dev = w.device();
    const bool configure = dev < 0 || dev >= 64 ||
                           (ready.fetch_or(uint64_t{1} << as<unsigned>(dev)) &
                            (uint64_t{1} << as<unsigned>(dev))) == 0;
    const DeviceGuard guard(dev);
    if (configure) {
        check_cuda(cudaFuncSetAttribute(retained_shifted<false, 1>,
                                        cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
        check_cuda(cudaFuncSetAttribute(retained_shifted<true, 1>,
                                        cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
        check_cuda(cudaFuncSetAttribute(retained_shifted<false, 2>,
                                        cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
        check_cuda(cudaFuncSetAttribute(retained_shifted<true, 2>,
                                        cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    }
    const bool attn = branch == MhcBranch::attention;
    const std::string p(pfx);
    const std::string hc = p + (attn ? ".hc_attn" : ".hc_ffn");
    const Matrix proj = w.at(hc + "_fn");
    const Matrix sc = w.at(hc + "_scale");
    const Matrix base = w.at(hc + "_base");
    const Matrix norm = w.at(p + (attn ? ".attn_norm.weight" : ".ffn_norm.weight"));
    if (proj.rows != hc_coefficients || proj.cols != kResW || proj.format != WeightFormat::fp32 ||
        sc.rows != 3 || sc.cols != 1 || sc.format != WeightFormat::fp32 ||
        base.rows != hc_coefficients || base.cols != 1 || base.format != WeightFormat::fp32 ||
        norm.rows != hidden_width || norm.cols != 1 || norm.format != WeightFormat::bf16)
        throw std::invalid_argument("Invalid DeepSeek mHC tensors at " + hc);
    auto packed = std::make_shared<DeviceBuffer>(dev, as<size_t>(kPackElems) * sizeof(uint4));
    pack_mhc_proj_k<<<(kPackElems + kThr - 1) / kThr, kThr>>>(as<const float*>(proj.data),
                                                              as<uint4*>(packed->data()));
    check_cuda(cudaGetLastError());
    check_cuda(cudaStreamSynchronize(nullptr));
    const void* packed_ptr = packed->data();
    return {
        as<const float*>(proj.data),
        as<const float*>(sc.data),
        as<const float*>(base.data),
        norm.data,
        packed_ptr,
        std::move(packed),
    };
}
void begin_mhc(const MhcWeights& w, const void* res, const float* prev, float* cur, void* in,
               int rows, cudaStream_t s, MhcPrecision prec, float* scratch) {
    if (prec == MhcPrecision::tf32 && scratch != nullptr)
        mhc_mix_tf32(w, res, cur, scratch, rows, s);
    else
        check_cuda(mhc_mix(res, w.projection, w.scale, w.base, cur, rows, hidden_width, rms_epsilon,
                           kMixEps, kSink, s, prec));
    check_cuda(mhc_pre_rms_norm(res, prev != nullptr ? prev : cur, w.norm, in, rows, hidden_width,
                                rms_epsilon, s));
}
void finish_mhc(const void* out, void* res, const float* cur, int rows, cudaStream_t s) {
    check_cuda(mhc_post(out, res, cur, res, rows, hidden_width, s));
}
cudaError_t widen_target_scores(const void* in, float* out, int32_t rows, cudaStream_t s) {
    const int pairs = rows * (vocabulary / 2);
    widen<<<(pairs + kThr - 1) / kThr, kThr, 0, s>>>(as<const ushort2*>(in),
                                                     reinterpret_cast<float2*>(out), pairs);
    return cudaGetLastError();
}
size_t ordinary_sampling_tile_bytes(int32_t rows) noexcept {
    return as<size_t>(rows) * kTiles * sizeof(Tile);
}
cudaError_t sample_ordinary(const OrdinarySampling& b, int32_t rows, cudaStream_t s) {
    if (rows == 0)
        return cudaSuccess;
    const dim3 g(kTiles, as<unsigned>(rows));
    find_maximum<<<g, kThr, 0, s>>>(b);
    if (b.weights != nullptr)
        calc_weights<<<g, kThr, 0, s>>>(b), calc_masses<<<g, kThr, 0, s>>>(b);
    select_token<<<rows, kThr, 0, s>>>(b);
    return cudaGetLastError();
}
cudaError_t engram_pack_requests(const int32_t* h, const uint32_t* tm, EngramHashLayout l, int n,
                                 int rank, EngramRoutes r, cudaStream_t s) {
    pack_requests<<<(n + kWpb - 1) / kWpb, kThr, 0, s>>>(h, tm, as<unsigned>(n), l, rank, r);
    return cudaGetLastError();
}
cudaError_t engram_pack_responses(const uint32_t* req, Matrix sh, EngramPackedRow* res, int n,
                                  cudaStream_t s) {
    pack_responses<<<(n + kWpb - 1) / kWpb, kThr, 0, s>>>(req, sh, res, as<unsigned>(n));
    return cudaGetLastError();
}
cudaError_t engram_unpack(const uint32_t* r, int stride, EngramOffsets offs, Matrix sh,
                          const EngramPackedRow* res, void* out, int rows, cudaStream_t s) {
    const int n = rows * engram_columns;
    unpack<<<(n + kWpb - 1) / kWpb, kThr, 0, s>>>(r, as<unsigned>(stride), offs, sh, res,
                                                  as<uint4*>(out), as<unsigned>(n));
    return cudaGetLastError();
}
cudaError_t engram_gather_p2p(const int32_t* h, const uint32_t* tm, EngramHashLayout l,
                              EngramPeerTables peers, void* out, int rows, cudaStream_t s) {
    if (rows <= 0)
        return cudaSuccess;
    const int n = rows * engram_columns;
    gather_p2p<<<(n + kWpb - 1) / kWpb, kThr, 0, s>>>(h, tm, as<unsigned>(rows), l, peers,
                                                      as<uint4*>(out));
    return cudaGetLastError();
}
cudaError_t engram_gate(void* res, const Matrix& qw, const void* proj, const Matrix& kw,
                        const uint16_t* imask, int rows, cudaStream_t s) {
    gate<<<rows * hc_streams, kThr, 0, s>>>(
        as<uint4*>(res),
        {as<const uint4*>(proj), as<const uint4*>(qw.data), as<const uint4*>(kw.data)}, imask);
    return cudaGetLastError();
}
}
