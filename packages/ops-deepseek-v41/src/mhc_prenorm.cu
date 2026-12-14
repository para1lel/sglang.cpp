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
struct MhcPrenormBatch {
    const void* residual;
    const float* previous;
    float* current;
    void* input;
    int rows;
};
namespace cg = cooperative_groups;
template <class T, class U> __host__ __device__ constexpr T as(U x) noexcept {
    return static_cast<T>(x);
}
constexpr int kWarp = 32, kThr = 256, kSink = 20, kResW = hc_streams * hidden_width, kSlices = 8,
              kSlice = hidden_width / kSlices, kWarps = 10, kSteps = 16, kToksPerPass = 4,
              kChunks = kSlice / 8, kThreads = kWarps * kWarp, kParts = hc_coefficients + 2,
              kPackElems = kSlices * kSteps * kWarps * 3 * kWarp, kArRowPacks = hidden_width / 8,
              kArMaxRows = 1024;
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
}
__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}
template <typename Kernel, typename... Args>
cudaError_t launch_pdl(Kernel kernel, dim3 grid, dim3 block, cudaStream_t stream, Args... args) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.stream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, kernel, args...);
}
constexpr unsigned kFull = 0xffffffffU;
constexpr uint32_t kArSentinel = 0x80000000U, kArRowBytes = hidden_width * 2U, kArNumBufs = 3U;
constexpr float kMixEps = 1e-6F;
static_assert(hidden_width == 5120);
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
    const int s = st / 4;
    const int sub = st % 4;
    const int pos = (warp * 64) + (sub * 16) + (pair * 4);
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
template <int Toks>
__device__ __forceinline__ void shifted_mma_tiles(const bf16 (&tile)[Toks][hc_streams * kSlice],
                                                  const uint4* pk, int slice,
                                                  float (&sums)[kWarps][hc_coefficients][Toks]) {
    const int t = as<int>(threadIdx.x);
    const int warp = t / kWarp;
    const int lane = t % kWarp;
    const int grp = lane / 4;
    const int pair = lane % 4;
    float acc[3][4]{};
#pragma unroll
    for (int st = 0; st < kSteps; ++st) {
        const int s = st / 4;
        const int sub = st % 4;
        const int pos = (warp * 64) + (sub * 16) + (pair * 4);
        uint32_t bv[2]{0U, 0U};
        if (grp < Toks) {
            const auto* v = tile[grp] + (as<ptrdiff_t>(s) * kSlice) + pos;
            bv[0] = packed_pair(v), bv[1] = packed_pair(v + 2);
        }
        const auto pk_off =
            (as<ptrdiff_t>((((slice * kSteps) + st) * kWarps) + warp) * 3 * kWarp) + lane;
        const uint4* pk_st = pk + pk_off;
#pragma unroll
        for (int blk = 0; blk < 3; ++blk) {
            const uint4 av = pk_st[as<ptrdiff_t>(blk) * kWarp];
            const uint32_t a[]{av.x, av.y, av.z, av.w};
            shifted_mma(a, bv, acc[blk]);
        }
    }
    if (pair * 2 < Toks) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int tok = (pair * 2) + j;
            sums[warp][grp][tok] = acc[0][j] + acc[1][j + 2],
            sums[warp][grp + 8][tok] = acc[0][j + 2] + acc[2][j],
            sums[warp][grp + 16][tok] = acc[1][j] + acc[2][j + 2];
        }
    }
}
template <int Toks>
__device__ __forceinline__ void
shifted_reduce_parts(const float (&sums)[kWarps][hc_coefficients][Toks],
                     const float (&sq)[Toks][kChunks][2], float* parts, int first,
                     const MhcPrenormBatch& b) {
    for (int pt = as<int>(threadIdx.x); pt < Toks * kParts; pt += kThreads) {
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
template <bool Fused, int Toks>
__device__ __forceinline__ void shifted_proj(MhcPrenormBatch b, const uint4* pk, float* parts,
                                             bf16* col_in, int first, int slice, const bf16* branch,
                                             bf16* post) {
    constexpr int kPasses = Toks / kToksPerPass;
    __shared__ alignas(16) bf16 tile[Toks][hc_streams * kSlice];
    __shared__ float sums[kWarps][hc_coefficients][Toks], sq[Toks][kChunks][2];
    const int t = as<int>(threadIdx.x);
    const int start = slice * kSlice;
    const int tk = t / kChunks;
    const int ck = t % kChunks;
    if constexpr (Fused) {
#pragma unroll
        for (int p = 0; p < kPasses; ++p) {
            const int g = (p * kToksPerPass) + tk;
            load_shifted_post(b, branch, post, {first + g, slice, ck}, tile[g]);
        }
    } else {
        const auto* res = as<const bf16*>(b.residual);
        for (int i = t; i < Toks * hc_streams * kChunks; i += kThreads) {
            const int tok = i / (hc_streams * kChunks);
            const int wd = (i % (hc_streams * kChunks)) * 8;
            const auto* src = res + (as<ptrdiff_t>(min(first + tok, b.rows - 1)) * kResW) +
                              (as<ptrdiff_t>(wd / kSlice) * hidden_width) + start + (wd % kSlice);
            *reinterpret_cast<uint4*>(tile[tok] + wd) = *reinterpret_cast<const uint4*>(src);
        }
    }
    __syncthreads();
    shifted_mma_tiles<Toks>(tile, pk, slice, sums);
#pragma unroll
    for (int p = 0; p < kPasses; ++p) {
        const int g = (p * kToksPerPass) + tk;
        const int row = first + g;
        if (row < b.rows)
            shifted_collapse(tile[g],
                             CollapseCtx(b.previous + (as<ptrdiff_t>(row) * hc_coefficients),
                                         col_in + (as<ptrdiff_t>(g) * kSlice), ck),
                             sq[g][ck]);
    }
    __syncthreads();
    shifted_reduce_parts<Toks>(sums, sq, parts, first, b);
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
struct MhcFp8Out {
    uint8_t* values;
    uint8_t* row_scales;
    uint8_t* swizzled_scales;
    const int32_t* req_rows;
};
struct MhcFp8Pos {
    int row, col, actual, lane;
};
__device__ __forceinline__ size_t mhc_sc_off(int r, int c) {
    constexpr size_t kScCols = hidden_width / 32;
    const size_t tile =
        ((static_cast<size_t>(r) / 128U) * (kScCols / 4U)) + (static_cast<size_t>(c) / 4U);
    return (tile * 512U) + ((static_cast<size_t>(r) % 32U) * 16U) +
           (((static_cast<size_t>(r) % 128U) / 32U) * 4U) + (static_cast<size_t>(c) % 4U);
}
__device__ __forceinline__ unsigned mhc_ue8m0_exp(float amax) {
    const unsigned raw =
        ((__float_as_uint(fmaxf(amax, 1.0e-4F) * (1.0F / 448.0F)) + 0x007fffffU) & 0x7f800000U) >>
        23U;
    return min(254U, max(1U, raw));
}
__device__ __forceinline__ void emit_mhc_fp8_quad(const uint32_t (&ow)[4], MhcFp8Pos pos,
                                                  const MhcFp8Out& fp8) {
    constexpr int kScCols = hidden_width / 32;
    const int col_blk = pos.col / 32;
    if (pos.row >= pos.actual) {
        if ((pos.lane % 4) == 0 && fp8.swizzled_scales != nullptr)
            fp8.swizzled_scales[mhc_sc_off(pos.row, col_blk)] = 0;
        return;
    }
    const float a0 = __uint_as_float(ow[0] << 16U);
    const float a1 = __uint_as_float(ow[0] & 0xffff0000U);
    const float a2 = __uint_as_float(ow[1] << 16U);
    const float a3 = __uint_as_float(ow[1] & 0xffff0000U);
    const float a4 = __uint_as_float(ow[2] << 16U);
    const float a5 = __uint_as_float(ow[2] & 0xffff0000U);
    const float a6 = __uint_as_float(ow[3] << 16U);
    const float a7 = __uint_as_float(ow[3] & 0xffff0000U);
    float m = fmaxf(fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3))),
                    fmaxf(fmaxf(fabsf(a4), fabsf(a5)), fmaxf(fabsf(a6), fabsf(a7))));
    const unsigned mask = 0xfU << (static_cast<unsigned>(pos.lane) & 28U);
    m = fmaxf(m, __shfl_xor_sync(mask, m, 2));
    m = fmaxf(m, __shfl_xor_sync(mask, m, 1));
    const unsigned exp = mhc_ue8m0_exp(m);
    const float inv = __uint_as_float((254U - exp) << 23U);
    if (fp8.values != nullptr) {
        const uint32_t lo =
            __nv_cvt_float2_to_fp8x2({a0 * inv, a1 * inv}, __NV_SATFINITE, __NV_E4M3) |
            (static_cast<unsigned>(
                 __nv_cvt_float2_to_fp8x2({a2 * inv, a3 * inv}, __NV_SATFINITE, __NV_E4M3))
             << 16U);
        const uint32_t hi =
            __nv_cvt_float2_to_fp8x2({a4 * inv, a5 * inv}, __NV_SATFINITE, __NV_E4M3) |
            (static_cast<unsigned>(
                 __nv_cvt_float2_to_fp8x2({a6 * inv, a7 * inv}, __NV_SATFINITE, __NV_E4M3))
             << 16U);
        *reinterpret_cast<uint2*>(fp8.values + (as<size_t>(pos.row) * hidden_width) + pos.col) =
            make_uint2(lo, hi);
    }
    if ((pos.lane % 4) == 0) {
        const auto s = static_cast<uint8_t>(exp);
        if (fp8.row_scales != nullptr)
            fp8.row_scales[(as<size_t>(pos.row) * kScCols) + col_blk] = s;
        if (fp8.swizzled_scales != nullptr)
            fp8.swizzled_scales[mhc_sc_off(pos.row, col_blk)] = s;
    }
}
template <int Toks, bool EmitFp8>
__device__ __forceinline__ void shifted_write_norm(MhcPrenormBatch b, const void* norm_ptr,
                                                   const bf16* collapsed, const float (&invs)[Toks],
                                                   ShiftedPos pos, const MhcFp8Out& fp8) {
    const int soff = pos.slice * kSlice;
    const auto* norm = as<const bf16*>(norm_ptr) + soff;
    const int actual = EmitFp8 && fp8.req_rows != nullptr ? *fp8.req_rows : b.rows;
    for (int wd = pos.thread - kWarp; pos.thread >= kWarp && wd < Toks * kChunks;
         wd += kThreads - kWarp) {
        const int tok = wd / kChunks;
        if (pos.row + tok >= b.rows)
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
        *reinterpret_cast<uint4*>(as<bf16*>(b.input) +
                                  (as<ptrdiff_t>(pos.row + tok) * hidden_width) + soff + col) =
            make_uint4(ow[0], ow[1], ow[2], ow[3]);
        if constexpr (EmitFp8)
            emit_mhc_fp8_quad(ow, {pos.row + tok, soff + col, actual, pos.thread}, fp8);
    }
    if constexpr (EmitFp8) {
        if (fp8.swizzled_scales != nullptr && blockIdx.y + 1U == gridDim.y) {
            constexpr int kSliceBlks = kSlice / 32;
            const int tail = (((b.rows + 127) / 128) * 128) - b.rows;
            for (int i = pos.thread; i < tail * kSliceBlks; i += kThreads)
                fp8.swizzled_scales[mhc_sc_off(b.rows + (i / kSliceBlks),
                                               (pos.slice * kSliceBlks) + (i % kSliceBlks))] = 0;
        }
    }
}
template <int Toks, bool EmitFp8 = false>
__device__ __forceinline__ void shifted_finish(MhcPrenormBatch b, ShiftedW w, int first, int slice,
                                               const bf16* collapsed, float* partials,
                                               MhcFp8Out fp8) {
    __shared__ float coeffs[hc_coefficients], inv0, invs[Toks];
    const int lane = as<int>(threadIdx.x);
    cg::cluster_group::sync();
    if (slice < Toks && first + slice < b.rows && lane < kWarp) {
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
    if (lane < Toks)
        invs[lane] = *cg::cluster_group::map_shared_rank(&inv0, lane);
    cg::cluster_group::sync();
    if (slice < Toks && first + slice < b.rows && lane < 16) {
        auto* mix = b.current + (as<ptrdiff_t>(first + slice) * hc_coefficients);
        if (lane < 8) {
            const auto e = shifted_exp(-coeffs[lane]);
            const float sig = shifted_rcp(fminf(__fmaf_rn(e.x, e.y, 1.F), 0x1p126F));
            mix[lane] = lane < 4 ? sig + kMixEps : sig * 2.F;
        }
        shifted_mix(coeffs, mix, lane);
    }
    shifted_write_norm<Toks, EmitFp8>(b, w.norm, collapsed, invs, {first, slice, lane}, fp8);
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
__device__ __forceinline__ uint32_t ar_add_pair2(uint32_t a, uint32_t b) {
    const float lo = __uint_as_float(a << 16) + __uint_as_float(b << 16);
    const float hi = __uint_as_float(a & 0xFFFF0000U) + __uint_as_float(b & 0xFFFF0000U);
    uint32_t out = 0;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
    return out;
}
__device__ __forceinline__ uint4 ar_add_u4_2(uint4 p0, uint4 p1) {
    return {
        ar_add_pair2(p0.x, p1.x),
        ar_add_pair2(p0.y, p1.y),
        ar_add_pair2(p0.z, p1.z),
        ar_add_pair2(p0.w, p1.w),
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
__device__ __forceinline__ void ar_poll1(const uint4* a1, uint4& p1) {
    p1 = ar_ld_vol(a1);
    while (!ar_ready(p1))
        p1 = ar_ld_vol(a1);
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
template <int World, int R>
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
    uint4 bv4{};
    if constexpr (World == 2) {
        constexpr int p1 = 1 - R;
        uint4 pk[2];
        pk[R] = use_cached ? v_loc : ar_sanitize_u4(branch4[idx]);
        ar_poll1(src.s1 + idx, pk[p1]);
        bv4 = ar_add_u4_2(pk[0], pk[1]);
    } else {
        constexpr int p1 = (R + 1) % 4;
        constexpr int p2 = (R + 2) % 4;
        constexpr int p3 = (R + 3) % 4;
        uint4 pk[4];
        pk[R] = use_cached ? v_loc : ar_sanitize_u4(branch4[idx]);
        ar_poll3(src.s1 + idx, src.s2 + idx, src.s3 + idx, pk[p1], pk[p2], pk[p3]);
        bv4 = ar_add_u4_4(pk[0], pk[1], pk[2], pk[3]);
    }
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
template <bool Fused, int Toks>
__global__ __launch_bounds__(kThreads, 3) void __attribute__((SGLANG_RETAINED_CLUSTER))
retained_shifted(MhcPrenormBatch b, ShiftedW w, const bf16* branch, bf16* post) {
    pdl_wait();
    __shared__ alignas(16) bf16 collapsed[Toks * kSlice];
    __shared__ float partials[Toks * kParts];
    const int slice = as<int>(cg::cluster_group::block_rank());
    const int first = as<int>(blockIdx.y) * Toks;
    shifted_proj<Fused, Toks>(b, w.packed, partials, collapsed, first, slice, branch, post);
    shifted_finish<Toks>(b, w, first, slice, collapsed, partials, MhcFp8Out{});
    __syncthreads();
    pdl_trigger();
}
template <bool Fused, int Toks>
__global__ __launch_bounds__(kThreads, 3) void __attribute__((SGLANG_RETAINED_CLUSTER))
retained_shifted_fp8(MhcPrenormBatch b, ShiftedW w, const bf16* branch, bf16* post, MhcFp8Out fp8) {
    pdl_wait();
    __shared__ alignas(16) bf16 collapsed[Toks * kSlice];
    __shared__ float partials[Toks * kParts];
    const int slice = as<int>(cg::cluster_group::block_rank());
    const int first = as<int>(blockIdx.y) * Toks;
    shifted_proj<Fused, Toks>(b, w.packed, partials, collapsed, first, slice, branch, post);
    shifted_finish<Toks, true>(b, w, first, slice, collapsed, partials, fp8);
    __syncthreads();
    pdl_trigger();
}
struct ArScatterSpec {
    size_t cur_off, tot;
    int rows, num_y, slice, tk, ck;
    bool single;
};
struct ArDstPeers {
    uint4 *d1, *d2, *d3;
};
template <int World, int R>
__device__ __forceinline__ ArDstPeers make_ar_dst(const SglangOpsDeepSeekArPeersV1& ar,
                                                  const ArScatterSpec& sp) {
    if constexpr (World == 2)
        return {reinterpret_cast<uint4*>(ar.uc_ptrs[1 - R]) + sp.cur_off, nullptr, nullptr};
    constexpr int p1 = (R + 1) % 4;
    constexpr int p2 = (R + 2) % 4;
    constexpr int p3 = (R + 3) % 4;
    constexpr unsigned s1 = R < p1 ? R : R - 1;
    constexpr unsigned s2 = R < p2 ? R : R - 1;
    constexpr unsigned s3 = R < p3 ? R : R - 1;
    return {
        reinterpret_cast<uint4*>(ar.uc_ptrs[p1]) + sp.cur_off + (as<size_t>(s1) * sp.tot),
        reinterpret_cast<uint4*>(ar.uc_ptrs[p2]) + sp.cur_off + (as<size_t>(s2) * sp.tot),
        reinterpret_cast<uint4*>(ar.uc_ptrs[p3]) + sp.cur_off + (as<size_t>(s3) * sp.tot),
    };
}
template <int World, int R, int Toks>
__device__ __forceinline__ void
ar_scatter_tiles(const uint4* branch4, const SglangOpsDeepSeekArPeersV1& ar, ArScatterSpec sp,
                 uint4 (&cached)[Toks / kToksPerPass]) {
    constexpr int kPasses = Toks / kToksPerPass;
    const ArDstPeers dst = make_ar_dst<World, R>(ar, sp);
    for (int ty = as<int>(blockIdx.y); ty < sp.num_y; ty += as<int>(gridDim.y)) {
        const int first = ty * Toks;
#pragma unroll
        for (int p = 0; p < kPasses; ++p) {
            const int row = first + (p * kToksPerPass) + sp.tk;
            if (row >= sp.rows)
                continue;
            const size_t idx =
                (as<size_t>(row) * kArRowPacks) + (as<size_t>(sp.slice) * kChunks) + sp.ck;
            const uint4 v = ar_sanitize_u4(branch4[idx]);
            if (sp.single)
                cached[p] = v;
            dst.d1[idx] = v;
            if constexpr (World == 4)
                dst.d2[idx] = v, dst.d3[idx] = v;
        }
    }
}
template <int World>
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
        state->dirty_bytes = {as<uint32_t>(rows) * as<uint32_t>(World - 1) * kArRowBytes, 0U};
        state->arrivals = 0U;
    }
}
template <int World, int R, int Toks>
__global__ __launch_bounds__(kThreads, Toks == 4 ? 2 : 3) void
    __attribute__((SGLANG_RETAINED_CLUSTER))
    ar_retained_shifted(MhcPrenormBatch b, ShiftedW w, const bf16* branch, bf16* post,
                        SglangOpsDeepSeekArPeersV1 ar) {
    pdl_wait();
    constexpr int kPasses = Toks / kToksPerPass;
    __shared__ alignas(16) bf16 tile[Toks][hc_streams * kSlice];
    __shared__ alignas(16) bf16 collapsed[Toks * kSlice];
    __shared__ float sums[kWarps][hc_coefficients][Toks];
    __shared__ float sq[Toks][kChunks][2];
    __shared__ float partials[Toks * kParts];
    auto* const state = static_cast<ArLamportState*>(ar.flags[R]);
    const uint4 lay = state->layout;
    const uint2 dirty = state->dirty_bytes;
    const size_t cur_off = as<size_t>(lay.x) * (lay.z / sizeof(uint4));
    const size_t tot = as<size_t>(b.rows) * kArRowPacks;
    const int slice = as<int>(cg::cluster_group::block_rank());
    const int t = as<int>(threadIdx.x);
    const int tk = t / kChunks;
    const int ck = t % kChunks;
    const int num_y = (b.rows + Toks - 1) / Toks;
    const bool single = num_y <= as<int>(gridDim.y);
    const auto* branch4 = reinterpret_cast<const uint4*>(branch);
    uint4 cached[kPasses]{};
    ar_scatter_tiles<World, R, Toks>(branch4, ar,
                                     {cur_off, tot, b.rows, num_y, slice, tk, ck, single}, cached);
    ar_clear_stage(reinterpret_cast<uint4*>(ar.uc_ptrs[R]), lay, dirty, 0U);
    ar_clear_stage(reinterpret_cast<uint4*>(ar.uc_ptrs[R]), lay, dirty, 1U);
    auto* const loc_cur = reinterpret_cast<uint4*>(ar.uc_ptrs[R]) + cur_off;
    ArSrcPeers src{loc_cur, nullptr, nullptr};
    if constexpr (World == 4) {
        constexpr int p1 = (R + 1) % 4;
        constexpr int p2 = (R + 2) % 4;
        constexpr int p3 = (R + 3) % 4;
        constexpr unsigned rs1 = p1 < R ? p1 : p1 - 1;
        constexpr unsigned rs2 = p2 < R ? p2 : p2 - 1;
        constexpr unsigned rs3 = p3 < R ? p3 : p3 - 1;
        src = {
            loc_cur + (as<size_t>(rs1) * tot),
            loc_cur + (as<size_t>(rs2) * tot),
            loc_cur + (as<size_t>(rs3) * tot),
        };
    }
    for (int ty = as<int>(blockIdx.y); ty < num_y; ty += as<int>(gridDim.y)) {
        const int first = ty * Toks;
#pragma unroll
        for (int p = 0; p < kPasses; ++p) {
            const int g = (p * kToksPerPass) + tk;
            load_shifted_post_ar<World, R>(b, branch4, post, {first + g, slice, ck}, tile[g], src,
                                           cached[p], single);
        }
        __syncthreads();
        shifted_mma_tiles<Toks>(tile, w.packed, slice, sums);
#pragma unroll
        for (int p = 0; p < kPasses; ++p) {
            const int g = (p * kToksPerPass) + tk;
            if (first + g < b.rows)
                shifted_collapse(
                    tile[g],
                    CollapseCtx(b.previous + (as<ptrdiff_t>(first + g) * hc_coefficients),
                                collapsed + (as<ptrdiff_t>(g) * kSlice), ck),
                    sq[g][ck]);
        }
        __syncthreads();
        shifted_reduce_parts<Toks>(sums, sq, partials, first, b);
        shifted_finish<Toks>(b, w, first, slice, collapsed, partials, MhcFp8Out{});
        if (ty + as<int>(gridDim.y) < num_y)
            cg::cluster_group::sync();
    }
    ar_rotate_state<World>(state, lay, b.rows);
    __syncthreads();
    pdl_trigger();
}
#undef SGLANG_RETAINED_CLUSTER
bool ok_rows(int r) {
    return r > 0;
}
std::atomic<int>& ar_max_clusters_slot(int dev, int widx, int idx) noexcept {
    static std::atomic<int> table[64][2][2]{};
    return table[dev][widx][idx];
}
template <int Toks>
cudaError_t launch_ar_rank(dim3 grid, MhcPrenormBatch b, ShiftedW sw, const bf16* br, bf16* post,
                           SglangOpsDeepSeekArPeersV1 ar, cudaStream_t s) {
    const dim3 blk(kThreads);
    if (ar.num_ranks == 2) {
        if (ar.rank == 0)
            return launch_pdl(ar_retained_shifted<2, 0, Toks>, grid, blk, s, b, sw, br, post, ar);
        if (ar.rank == 1)
            return launch_pdl(ar_retained_shifted<2, 1, Toks>, grid, blk, s, b, sw, br, post, ar);
        return cudaErrorInvalidValue;
    }
    switch (ar.rank) {
    case 0:
        return launch_pdl(ar_retained_shifted<4, 0, Toks>, grid, blk, s, b, sw, br, post, ar);
    case 1:
        return launch_pdl(ar_retained_shifted<4, 1, Toks>, grid, blk, s, b, sw, br, post, ar);
    case 2:
        return launch_pdl(ar_retained_shifted<4, 2, Toks>, grid, blk, s, b, sw, br, post, ar);
    case 3:
        return launch_pdl(ar_retained_shifted<4, 3, Toks>, grid, blk, s, b, sw, br, post, ar);
    default:
        return cudaErrorInvalidValue;
    }
}
template <int Toks> cudaError_t prep_ar_toks(int32_t dev) {
    const int idx = Toks == 4 ? 0 : 1;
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
        if (cudaOccupancyMaxActiveClusters(&ncl, ar_retained_shifted<2, 0, Toks>, &cfg) ==
                cudaSuccess &&
            ncl > 0)
            ar_max_clusters_slot(dev, 0, idx).store(ncl, std::memory_order_relaxed);
        ncl = 0;
        if (cudaOccupancyMaxActiveClusters(&ncl, ar_retained_shifted<4, 0, Toks>, &cfg) ==
                cudaSuccess &&
            ncl > 0)
            ar_max_clusters_slot(dev, 1, idx).store(ncl, std::memory_order_relaxed);
    }
    return cudaSuccess;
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
    if (const auto e = prep_ar_toks<4>(dev); e != cudaSuccess)
        return e;
    return prep_ar_toks<8>(dev);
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
        req->post_out == nullptr || req->rows <= 0 || req->rows > kArMaxRows ||
        (ar->num_ranks != 2 && ar->num_ranks != 4) || ar->rank < 0 || ar->rank >= ar->num_ranks)
        return cudaErrorInvalidValue;
    if (as<size_t>(req->rows) * as<size_t>(ar->num_ranks - 1) * kArRowBytes > ar->buffer_size_bytes)
        return cudaErrorInvalidValue;
    for (int r = 0; r < ar->num_ranks; ++r)
        if (ar->uc_ptrs[r] == 0 || ar->flags[r] == nullptr)
            return cudaErrorInvalidValue;
    int dev = -1;
    if (const auto e = cudaGetDevice(&dev); e != cudaSuccess)
        return e;
    const MhcPrenormBatch b{req->residual, req->previous, req->current, req->input, req->rows};
    const ShiftedW sw{req->scale, req->base, req->norm, as<const uint4*>(req->packed)};
    const int toks = b.rows <= 64 ? 4 : 8;
    const int idx = toks == 4 ? 0 : 1;
    const int widx = ar->num_ranks == 2 ? 0 : 1;
    const int ncl = dev >= 0 && dev < 64
                        ? ar_max_clusters_slot(dev, widx, idx).load(std::memory_order_relaxed)
                        : 0;
    const int lim = ncl > 0 ? ncl : 16;
    const int ny = (b.rows + toks - 1) / toks;
    const dim3 grid(kSlices, std::min(ny, lim));
    if (toks == 4)
        return launch_ar_rank<4>(grid, b, sw, as<const bf16*>(req->branch_out),
                                 as<bf16*>(req->post_out), *ar, s);
    return launch_ar_rank<8>(grid, b, sw, as<const bf16*>(req->branch_out),
                             as<bf16*>(req->post_out), *ar, s);
}
cudaError_t mhc_launch_shifted(const SglangOpsDeepSeekMhcShiftedV1* req, int32_t with_post,
                               cudaStream_t s) {
    if (req == nullptr || !ok_rows(req->rows) || req->packed == nullptr)
        return cudaErrorInvalidValue;
    if (req->rows >= 2048 || (with_post == 0 && req->rows >= 1024))
        return mhc_launch_shifted_large(req, nullptr, with_post, s);
    const MhcPrenormBatch b{req->residual, req->previous, req->current, req->input, req->rows};
    const ShiftedW sw{req->scale, req->base, req->norm, as<const uint4*>(req->packed)};
    const dim3 blk(kThreads);
    if (with_post != 0) {
        if (b.rows <= 64)
            return launch_pdl(retained_shifted<true, 4>, dim3(kSlices, (b.rows + 3) / 4), blk, s, b,
                              sw, as<const bf16*>(req->branch_out), as<bf16*>(req->post_out));
        return launch_pdl(retained_shifted<true, 8>, dim3(kSlices, (b.rows + 7) / 8), blk, s, b, sw,
                          as<const bf16*>(req->branch_out), as<bf16*>(req->post_out));
    }
    if (b.rows <= 64)
        return launch_pdl(retained_shifted<false, 4>, dim3(kSlices, (b.rows + 3) / 4), blk, s, b,
                          sw, static_cast<const bf16*>(nullptr), static_cast<bf16*>(nullptr));
    return launch_pdl(retained_shifted<false, 8>, dim3(kSlices, (b.rows + 7) / 8), blk, s, b, sw,
                      static_cast<const bf16*>(nullptr), static_cast<bf16*>(nullptr));
}
cudaError_t mhc_launch_shifted_fp8(const SglangOpsDeepSeekMhcShiftedV1* req,
                                   const SglangOpsDeepSeekMhcFp8OutV1* fp8, int32_t with_post,
                                   cudaStream_t s) {
    if (fp8 == nullptr ||
        (fp8->values == nullptr && fp8->row_scales == nullptr && fp8->swizzled_scales == nullptr))
        return mhc_launch_shifted(req, with_post, s);
    if (req == nullptr || !ok_rows(req->rows) || req->packed == nullptr)
        return cudaErrorInvalidValue;
    if (req->rows >= 2048 || (with_post == 0 && req->rows >= 1024))
        return mhc_launch_shifted_large(req, fp8, with_post, s);
    const MhcPrenormBatch b{req->residual, req->previous, req->current, req->input, req->rows};
    const ShiftedW sw{req->scale, req->base, req->norm, as<const uint4*>(req->packed)};
    const MhcFp8Out out{fp8->values, fp8->row_scales, fp8->swizzled_scales, fp8->req_rows};
    const dim3 blk(kThreads);
    if (with_post != 0) {
        if (b.rows <= 64)
            return launch_pdl(retained_shifted_fp8<true, 4>, dim3(kSlices, (b.rows + 3) / 4), blk,
                              s, b, sw, as<const bf16*>(req->branch_out), as<bf16*>(req->post_out),
                              out);
        return launch_pdl(retained_shifted_fp8<true, 8>, dim3(kSlices, (b.rows + 7) / 8), blk, s, b,
                          sw, as<const bf16*>(req->branch_out), as<bf16*>(req->post_out), out);
    }
    if (b.rows <= 64)
        return launch_pdl(retained_shifted_fp8<false, 4>, dim3(kSlices, (b.rows + 3) / 4), blk, s,
                          b, sw, static_cast<const bf16*>(nullptr), static_cast<bf16*>(nullptr),
                          out);
    return launch_pdl(retained_shifted_fp8<false, 8>, dim3(kSlices, (b.rows + 7) / 8), blk, s, b,
                      sw, static_cast<const bf16*>(nullptr), static_cast<bf16*>(nullptr), out);
}
}
