#include "sglang/ops_deepseek_v41/detail/kernels.h"
#include <atomic>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
namespace sglang::ops_deepseek_v41 {
namespace {
using namespace sglang::deepseek_v41;
using bf16 = __nv_bfloat16;
template <class T, class U> __host__ __device__ constexpr T as(U x) noexcept {
    return static_cast<T>(x);
}
constexpr int kWarp = 32, kSink = 20, kResW = hc_streams * hidden_width, kSlices = 8,
              kSlice = hidden_width / kSlices, kWarps = 10, kThreads = kWarps * kWarp,
              kScCols = hidden_width / 32, kRowVecs = hidden_width / 8, kProjStages = 3;
constexpr unsigned kFull = 0xffffffffU;
constexpr float kMixEps = 1e-6F;
static_assert(hidden_width == 5120 && kRowVecs == 2 * kThreads);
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
__device__ __forceinline__ uint4 ld_cs_u4(const void* p) {
    uint4 v{};
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}
__device__ __forceinline__ void st_cs_u2(void* p, uint2 v) {
    asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" : : "l"(p), "r"(v.x), "r"(v.y) : "memory");
}
__device__ __forceinline__ void st_cs_u4(void* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}
__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    const auto dst = as<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(gmem_ptr) : "memory");
}
__device__ __forceinline__ void cp_async_ca_16(void* smem_ptr, const void* gmem_ptr) {
    const auto dst = as<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(gmem_ptr) : "memory");
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}
template <int N> __device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}
__device__ __forceinline__ float2 unpack_bf162(uint32_t p) {
    float2 r;
    asm("cvt.f32.bf16 %0, %1;" : "=f"(r.x) : "h"(as<uint16_t>(p)));
    asm("cvt.f32.bf16 %0, %1;" : "=f"(r.y) : "h"(as<uint16_t>(p >> 16U)));
    return r;
}
__device__ __forceinline__ uint32_t pack_bf162(float2 v) {
    uint32_t out = 0;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(v.y), "f"(v.x));
    return out;
}
__device__ __forceinline__ void mma_bf16(const uint32_t (&a)[4], uint2 b, float (&acc)[4]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
}
__device__ __forceinline__ float2 fast_exp(float x) {
    const float sat = __saturatef(__fmaf_rn(x, __uint_as_float(0x3bbb989dU), 0.5F));
    const float enc = __fmaf_rd(sat, 252.F, __uint_as_float(0x4b400001U));
    const float corr = enc - __uint_as_float(0x4b40007fU);
    const float sec = __fmaf_rn(x, __uint_as_float(0x32a57060U),
                                __fmaf_rn(x, __uint_as_float(0x3fb8aa3bU), -corr));
    float frac{};
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(frac) : "f"(sec));
    return {frac, __uint_as_float(__float_as_uint(enc) << 23U)};
}
__device__ __forceinline__ float fast_rcp(float v) {
    float a{};
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(a) : "f"(v));
    return __fmaf_rn(a, -__fmaf_rn(v, a, -1.F), a);
}
__device__ __forceinline__ float rsum_xor(float x, unsigned mask) {
    x += __shfl_xor_sync(mask, x, 1);
    x += __shfl_xor_sync(mask, x, 2);
    return x;
}
__device__ __forceinline__ float csum_xor(float x, unsigned mask) {
    x += __shfl_xor_sync(mask, x, 4);
    x += __shfl_xor_sync(mask, x, 8);
    return x;
}
__device__ __forceinline__ size_t sc_off(int r, int c) {
    const size_t tile =
        ((as<size_t>(r) / 128U) * (as<size_t>(kScCols) / 4U)) + (as<size_t>(c) / 4U);
    return (tile * 512U) + ((as<size_t>(r) % 32U) * 16U) + (((as<size_t>(r) % 128U) / 32U) * 4U) +
           (as<size_t>(c) % 4U);
}
__device__ __forceinline__ unsigned ue8m0_exp(float amax) {
    const unsigned raw =
        ((__float_as_uint(fmaxf(amax, 1.0e-4F) * (1.0F / 448.0F)) + 0x007fffffU) & 0x7f800000U) >>
        23U;
    return min(254U, max(1U, raw));
}
struct LargeBatch {
    const void* residual;
    const float* previous;
    float* current;
    void* input;
    const bf16* branch;
    bf16* post;
    int rows;
};
struct LargeW {
    const float *scale, *base;
    const void* norm;
    const uint4* packed;
};
struct LargeFp8 {
    uint8_t* values;
    uint8_t* row_scales;
    uint8_t* swizzled_scales;
    const int32_t* req_rows;
};
struct Fp8Pos {
    int row, col, actual, lane;
};
__device__ __forceinline__ void emit_fp8_quad(const uint32_t (&ow)[4], Fp8Pos pos,
                                              const LargeFp8& fp8) {
    const int col_blk = pos.col / 32;
    if (pos.row >= pos.actual) {
        if ((pos.lane % 4) == 0 && fp8.swizzled_scales != nullptr)
            fp8.swizzled_scales[sc_off(pos.row, col_blk)] = 0;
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
    const unsigned mask = 0xfU << (as<unsigned>(pos.lane) & 28U);
    m = fmaxf(m, __shfl_xor_sync(mask, m, 2));
    m = fmaxf(m, __shfl_xor_sync(mask, m, 1));
    const unsigned exp = ue8m0_exp(m);
    const float inv = __uint_as_float((254U - exp) << 23U);
    if (fp8.values != nullptr) {
        const uint32_t lo =
            __nv_cvt_float2_to_fp8x2({a0 * inv, a1 * inv}, __NV_SATFINITE, __NV_E4M3) |
            (as<unsigned>(__nv_cvt_float2_to_fp8x2({a2 * inv, a3 * inv}, __NV_SATFINITE, __NV_E4M3))
             << 16U);
        const uint32_t hi =
            __nv_cvt_float2_to_fp8x2({a4 * inv, a5 * inv}, __NV_SATFINITE, __NV_E4M3) |
            (as<unsigned>(__nv_cvt_float2_to_fp8x2({a6 * inv, a7 * inv}, __NV_SATFINITE, __NV_E4M3))
             << 16U);
        st_cs_u2(fp8.values + (as<size_t>(pos.row) * hidden_width) + pos.col, make_uint2(lo, hi));
    }
    if ((pos.lane % 4) == 0) {
        const auto s = as<uint8_t>(exp);
        if (fp8.row_scales != nullptr)
            fp8.row_scales[(as<size_t>(pos.row) * kScCols) + col_blk] = s;
        if (fp8.swizzled_scales != nullptr)
            fp8.swizzled_scales[sc_off(pos.row, col_blk)] = s;
    }
}
__device__ __forceinline__ uint4 collapse_vec(const uint4 (&r4)[hc_streams], const float* pre,
                                              float& rsq, float& csq) {
    uint32_t ow[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        float v0 = 0.F;
        float v1 = 0.F;
#pragma unroll
        for (int s = 0; s < hc_streams; ++s) {
            const uint32_t rw[4]{r4[s].x, r4[s].y, r4[s].z, r4[s].w};
            const auto fx = unpack_bf162(rw[p]);
            rsq = __fmaf_rn(fx.x, fx.x, rsq);
            rsq = __fmaf_rn(fx.y, fx.y, rsq);
            v0 = __fmaf_rn(pre[s], fx.x, v0);
            v1 = __fmaf_rn(pre[s], fx.y, v1);
        }
        ow[p] = pack_bf162({v0, v1});
        const auto fr = unpack_bf162(ow[p]);
        csq = __fmaf_rn(fr.x, fr.x, csq);
        csq = __fmaf_rn(fr.y, fr.y, csq);
    }
    return make_uint4(ow[0], ow[1], ow[2], ow[3]);
}
__device__ __forceinline__ uint4 post_mix_vec(const LargeBatch& b, const float* mix, int row,
                                              int col, float& rsq, float& csq) {
    const auto* res = as<const bf16*>(b.residual) + (as<ptrdiff_t>(row) * kResW) + col;
    const auto* out = b.branch + (as<ptrdiff_t>(row) * hidden_width) + col;
    auto* next = b.post + (as<ptrdiff_t>(row) * kResW) + col;
    const uint4 r0 = ld_cs_u4(res);
    const uint4 r1 = ld_cs_u4(res + hidden_width);
    const uint4 r2 = ld_cs_u4(res + as<ptrdiff_t>(2 * hidden_width));
    const uint4 r3 = ld_cs_u4(res + as<ptrdiff_t>(3 * hidden_width));
    const uint4 bv = ld_cs_u4(out);
    uint4 p4[hc_streams];
#pragma unroll
    for (int d = 0; d < hc_streams; ++d) {
        const float mw = mix[hc_streams + d];
        const float m0 = mix[(2 * hc_streams) + d];
        const float m1 = mix[(3 * hc_streams) + d];
        const float m2 = mix[(4 * hc_streams) + d];
        const float m3 = mix[(5 * hc_streams) + d];
        auto mix2 = [&](uint32_t bw, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
            const auto bp = unpack_bf162(bw);
            const auto v0 = unpack_bf162(w0);
            const auto v1 = unpack_bf162(w1);
            const auto v2 = unpack_bf162(w2);
            const auto v3 = unpack_bf162(w3);
            float x = __fmaf_rn(m0, v0.x, mw * bp.x);
            float y = __fmaf_rn(m0, v0.y, mw * bp.y);
            x = __fmaf_rn(m1, v1.x, x), y = __fmaf_rn(m1, v1.y, y);
            x = __fmaf_rn(m2, v2.x, x), y = __fmaf_rn(m2, v2.y, y);
            x = __fmaf_rn(m3, v3.x, x), y = __fmaf_rn(m3, v3.y, y);
            return pack_bf162({x, y});
        };
        p4[d] = make_uint4(mix2(bv.x, r0.x, r1.x, r2.x, r3.x), mix2(bv.y, r0.y, r1.y, r2.y, r3.y),
                           mix2(bv.z, r0.z, r1.z, r2.z, r3.z), mix2(bv.w, r0.w, r1.w, r2.w, r3.w));
        st_cs_u4(next + as<ptrdiff_t>(d * hidden_width), p4[d]);
    }
    return collapse_vec(p4, mix, rsq, csq);
}
template <bool EmitFp8>
__device__ __forceinline__ void write_norm_pair(const LargeBatch& b, uint4 sv0, uint4 sv1,
                                                float inv, const void* norm_ptr, int row,
                                                const LargeFp8& fp8) {
    const int t = as<int>(threadIdx.x);
    const auto* norm = as<const bf16*>(norm_ptr);
    auto* row_in = as<bf16*>(b.input) + (as<ptrdiff_t>(row) * hidden_width);
    const int actual = EmitFp8 && fp8.req_rows != nullptr ? *fp8.req_rows : b.rows;
    const uint4 sv[2]{sv0, sv1};
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int col = ((p * kThreads) + t) * 8;
        const uint4 nv = *reinterpret_cast<const uint4*>(norm + col);
        const uint32_t sw[4]{sv[p].x, sv[p].y, sv[p].z, sv[p].w};
        const uint32_t nw[4]{nv.x, nv.y, nv.z, nv.w};
        uint32_t ow[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const auto v = unpack_bf162(sw[i]);
            const auto n2 = unpack_bf162(nw[i]);
            ow[i] = pack_bf162({(v.x * inv) * n2.x, (v.y * inv) * n2.y});
        }
        st_cs_u4(row_in + col, make_uint4(ow[0], ow[1], ow[2], ow[3]));
        if constexpr (EmitFp8)
            emit_fp8_quad(ow, {row, col, actual, t}, fp8);
    }
    if constexpr (EmitFp8) {
        if (fp8.swizzled_scales != nullptr && blockIdx.x + 1U == gridDim.x) {
            const int tail = (((b.rows + 127) / 128) * 128) - b.rows;
            for (int i = t; i < tail * kScCols; i += kThreads)
                fp8.swizzled_scales[sc_off(b.rows + (i / kScCols), i % kScCols)] = 0;
        }
    }
}
template <bool EmitFp8>
__global__ __launch_bounds__(kThreads, 3) void mhc_post_norm_fused_k(LargeBatch b,
                                                                     const void* norm_ptr,
                                                                     LargeFp8 fp8) {
    pdl_wait();
    __shared__ alignas(16) uint4 col_s[kRowVecs];
    __shared__ float mix_s[hc_coefficients];
    __shared__ float wred[kWarps][2];
    const int row = as<int>(blockIdx.x);
    const int t = as<int>(threadIdx.x);
    if (t < 0 || t >= kThreads)
        __builtin_unreachable();
    const int warp = t / kWarp;
    const int lane = t % kWarp;
    if (t < hc_coefficients)
        mix_s[t] = b.previous[(as<ptrdiff_t>(row) * hc_coefficients) + t];
    __syncthreads();
    float rsq = 0.F;
    float csq = 0.F;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int vec = (p * kThreads) + t;
        col_s[vec] = post_mix_vec(b, mix_s, row, vec * 8, rsq, csq);
    }
#pragma unroll
    for (int d = kWarp / 2; d > 0; d /= 2) {
        rsq += __shfl_xor_sync(kFull, rsq, d);
        csq += __shfl_xor_sync(kFull, csq, d);
    }
    if (lane == 0)
        wred[warp][0] = rsq, wred[warp][1] = csq;
    __syncthreads();
    float rt = 0.F;
    float ct = 0.F;
#pragma unroll
    for (const auto& wp : wred)
        rt += wp[0], ct += wp[1];
    if (t == 0)
        b.current[as<ptrdiff_t>(row) * hc_coefficients] = rt;
    __syncthreads();
    pdl_trigger();
    const float inv = rsqrtf((ct / hidden_width) + rms_epsilon);
    write_norm_pair<EmitFp8>(b, col_s[t], col_s[kThreads + t], inv, norm_ptr, row, fp8);
}
template <bool EmitFp8>
__global__ __launch_bounds__(kThreads, 4) void mhc_post_norm_nopost_k(LargeBatch b,
                                                                      const void* norm_ptr,
                                                                      LargeFp8 fp8) {
    pdl_wait();
    __shared__ float wred[kWarps][2];
    const int row = as<int>(blockIdx.x);
    const int t = as<int>(threadIdx.x);
    if (t < 0 || t >= kThreads)
        __builtin_unreachable();
    const int warp = t / kWarp;
    const int lane = t % kWarp;
    const float* mix = b.previous + (as<ptrdiff_t>(row) * hc_coefficients);
    float pre[hc_streams];
#pragma unroll
    for (int s = 0; s < hc_streams; ++s)
        pre[s] = mix[s];
    float rsq = 0.F;
    float csq = 0.F;
    uint4 col_r[2];
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int col = ((p * kThreads) + t) * 8;
        const auto* res = as<const bf16*>(b.residual) + (as<ptrdiff_t>(row) * kResW) + col;
        uint4 r4[hc_streams];
#pragma unroll
        for (int s = 0; s < hc_streams; ++s)
            r4[s] = ld_cs_u4(res + as<ptrdiff_t>(s * hidden_width));
        col_r[p] = collapse_vec(r4, pre, rsq, csq);
    }
#pragma unroll
    for (int d = kWarp / 2; d > 0; d /= 2) {
        rsq += __shfl_xor_sync(kFull, rsq, d);
        csq += __shfl_xor_sync(kFull, csq, d);
    }
    if (lane == 0)
        wred[warp][0] = rsq, wred[warp][1] = csq;
    __syncthreads();
    float rt = 0.F;
    float ct = 0.F;
#pragma unroll
    for (const auto& wp : wred)
        rt += wp[0], ct += wp[1];
    if (t == 0)
        b.current[as<ptrdiff_t>(row) * hc_coefficients] = rt;
    __syncthreads();
    pdl_trigger();
    const float inv = rsqrtf((ct / hidden_width) + rms_epsilon);
    write_norm_pair<EmitFp8>(b, col_r[0], col_r[1], inv, norm_ptr, row, fp8);
}
template <int Toks> struct ProjAsyncShared {
    union {
        struct {
            alignas(16) uint4 v[kProjStages][Toks / 8][kWarps][8][4];
            alignas(16) uint4 w[kProjStages][2][kWarps][3][kWarp];
        } pipe;
        struct {
            float sums[kWarps][Toks][hc_coefficients + 1];
            float invs[Toks];
        } red;
    };
};
struct TokCol {
    int g;
    int col;
};
template <int Toks>
__device__ __forceinline__ float sum_warp_col(const ProjAsyncShared<Toks>& sh, TokCol tc) {
    float tot = 0.F;
#pragma unroll
    for (int wp = 0; wp < kWarps; ++wp)
        tot += sh.red.sums[wp][tc.g][tc.col];
    return tot;
}
template <int Toks>
__device__ __noinline__ void proj_finish_mix(ProjAsyncShared<Toks>& sh, const LargeW& w,
                                             float* current, int first, int rows) {
    constexpr int kHalfs = 2 * kWarps;
    constexpr int kIters = (Toks + kHalfs - 1) / kHalfs;
    const unsigned ut = threadIdx.x;
    if (ut >= as<unsigned>(kThreads))
        return;
    const unsigned half_id = ut / 16U;
    if (half_id >= as<unsigned>(kHalfs))
        return;
    const unsigned hmask = 0x0000ffffU << (ut & 16U);
    const int hl = as<int>(ut & 15U);
    const float sc0 = w.scale[0];
    const float sc1 = w.scale[1];
    const float sc2 = w.scale[2];
    const float b_lo = hl < 8 ? w.base[hl] : 0.F;
    const float b_hi = w.base[8 + hl];
    const float s_lo = hl < 4 ? sc0 : sc1;
    float nv[kIters];
    int gs[kIters];
#pragma unroll
    for (int k = 0; k < kIters; ++k) {
        const unsigned ug = half_id + (as<unsigned>(k) * as<unsigned>(kHalfs));
        const int g = as<int>(ug);
        gs[k] = g;
        if (ug < as<unsigned>(Toks) && first + g < rows) {
            const float inv = sh.red.invs[ug];
            if (hl < 8) {
                const float tot0 = sum_warp_col(sh, {g, hl});
                const auto e = fast_exp(-__fmaf_rn(tot0 * inv, s_lo, b_lo));
                const float sig = fast_rcp(fminf(__fmaf_rn(e.x, e.y, 1.F), 0x1p126F));
                current[(as<ptrdiff_t>(first + g) * hc_coefficients) + hl] =
                    hl < 4 ? sig + kMixEps : sig * 2.F;
            }
            const float tot = sum_warp_col(sh, {g, 8 + hl});
            const float v = __fmaf_rn(tot * inv, sc2, b_hi);
            float mx = fmaxf(v, __shfl_xor_sync(hmask, v, 1));
            mx = fmaxf(mx, __shfl_xor_sync(hmask, mx, 2));
            const auto e = fast_exp(v - mx);
            const float ex = e.x * e.y;
            float n = __fmaf_rn(ex, fast_rcp(rsum_xor(ex, hmask)), kMixEps);
            n *= fast_rcp(csum_xor(n, hmask) + kMixEps);
            nv[k] = n;
        } else {
            nv[k] = 1.F;
        }
    }
#pragma unroll 4
    for (int i = 1; i < kSink; ++i) {
#pragma unroll
        for (int k = 0; k < kIters; ++k)
            nv[k] *= fast_rcp(rsum_xor(nv[k], hmask) + kMixEps);
#pragma unroll
        for (int k = 0; k < kIters; ++k)
            nv[k] *= fast_rcp(csum_xor(nv[k], hmask) + kMixEps);
    }
#pragma unroll
    for (int k = 0; k < kIters; ++k) {
        const int g = gs[k];
        if (g >= 0 && g < Toks && first + g < rows)
            current[(as<ptrdiff_t>(first + g) * hc_coefficients) + 8 + hl] = nv[k];
    }
}
struct ProjIdx {
    int warp, lane, grp, pair, wr_slot, p0, p1, hi, first, rows;
};
template <int Toks>
__device__ __forceinline__ void proj_issue_stage(ProjAsyncShared<Toks>& sh, const bf16* src_res,
                                                 const LargeW& w, ProjIdx idx, unsigned k2) {
    constexpr int kN = Toks / 8;
    const unsigned stg = k2 % as<unsigned>(kProjStages);
    const int slice = as<int>(k2 >> 3U);
    const int s = as<int>((k2 >> 1U) & 3U);
    const int sub2 = as<int>(k2 & 1U);
    const int off =
        (s * hidden_width) + (slice * kSlice) + (idx.warp * 64) + (sub2 * 32) + (idx.pair * 8);
#pragma unroll
    for (int n = 0; n < kN; ++n) {
        const int r = min(idx.first + (n * 8) + idx.grp, idx.rows - 1);
        cp_async_cg_16(&sh.pipe.v[stg][n][idx.warp][idx.grp][idx.wr_slot],
                       src_res + (as<ptrdiff_t>(r) * kResW) + off);
    }
    const int kstep0 = as<int>(k2 * 2U);
    const uint4* pk0 =
        w.packed + (as<ptrdiff_t>(((kstep0 * kWarps) + idx.warp) * 3 * kWarp) + idx.lane);
    const uint4* pk1 =
        w.packed + (as<ptrdiff_t>((((kstep0 + 1) * kWarps) + idx.warp) * 3 * kWarp) + idx.lane);
#pragma unroll
    for (int b = 0; b < 3; ++b) {
        cp_async_ca_16(&sh.pipe.w[stg][0][idx.warp][b][idx.lane], pk0 + (as<ptrdiff_t>(b) * kWarp));
        cp_async_ca_16(&sh.pipe.w[stg][1][idx.warp][b][idx.lane], pk1 + (as<ptrdiff_t>(b) * kWarp));
    }
    cp_async_commit();
}
template <int Toks, int Half>
__device__ __forceinline__ void proj_mma_half(const ProjAsyncShared<Toks>& sh, int cur, ProjIdx idx,
                                              float (&acc)[Toks / 8][3][4]) {
    constexpr int kN = Toks / 8;
    const int pslot = Half == 0 ? idx.p0 : idx.p1;
#pragma unroll
    for (int b = 0; b < 3; ++b) {
        const uint4 av = sh.pipe.w[cur][Half][idx.warp][b][idx.lane];
        const uint32_t a[]{av.x, av.y, av.z, av.w};
#pragma unroll
        for (int n = 0; n < kN; ++n) {
            const auto* p =
                reinterpret_cast<const uint2*>(&sh.pipe.v[cur][n][idx.warp][idx.grp][pslot]);
            mma_bf16(a, p[idx.hi], acc[n][b]);
        }
    }
}
template <int Toks, int MinBlocks>
__global__ __launch_bounds__(kThreads, MinBlocks) void mhc_proj_mix_large_k(const bf16* src_res,
                                                                            float* current,
                                                                            LargeW w, int rows) {
    pdl_wait();
    extern __shared__ char raw_smem[];
    auto& sh = *reinterpret_cast<ProjAsyncShared<Toks>*>(raw_smem);
    constexpr int kN = Toks / 8;
    constexpr auto kPre = as<unsigned>(kProjStages - 1);
    const unsigned ut = threadIdx.x;
    const int t = as<int>(ut);
    if (t < 0 || t >= kThreads)
        __builtin_unreachable();
    const unsigned ulane = ut % as<unsigned>(kWarp);
    const unsigned ugrp = ulane / 4U;
    const unsigned upair = ulane % 4U;
    const unsigned uswiz = ugrp & 2U;
    const ProjIdx idx{
        as<int>(ut / as<unsigned>(kWarp)),
        as<int>(ulane),
        as<int>(ugrp),
        as<int>(upair),
        as<int>(upair ^ uswiz),
        as<int>((upair >> 1U) ^ uswiz),
        as<int>(((upair >> 1U) + 2U) ^ uswiz),
        as<int>(upair & 1U),
        as<int>(blockIdx.x) * Toks,
        rows,
    };
    float my_inv = 0.F;
    if (t < Toks && idx.first + t < rows)
        my_inv =
            rsqrtf((current[as<ptrdiff_t>(idx.first + t) * hc_coefficients] / kResW) + rms_epsilon);
    float acc[kN][3][4]{};
#pragma unroll
    for (unsigned st = 0U; st < kPre; ++st)
        proj_issue_stage(sh, src_res, w, idx, st);
#pragma unroll 1
    for (unsigned k2 = 0U; k2 < 64U; ++k2) {
        const int cur = as<int>(k2 % as<unsigned>(kProjStages));
        if (k2 < 63U)
            cp_async_wait<1>();
        else
            cp_async_wait<0>();
        __syncwarp();
        if (k2 + kPre < 64U)
            proj_issue_stage(sh, src_res, w, idx, k2 + kPre);
        proj_mma_half<Toks, 0>(sh, cur, idx, acc);
        proj_mma_half<Toks, 1>(sh, cur, idx, acc);
    }
    __syncthreads();
    if (t < Toks)
        sh.red.invs[t] = my_inv;
#pragma unroll
    for (int n = 0; n < kN; ++n) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int tok = (n * 8) + (idx.pair * 2) + j;
            sh.red.sums[idx.warp][tok][idx.grp] = acc[n][0][j] + acc[n][1][j + 2];
            sh.red.sums[idx.warp][tok][idx.grp + 8] = acc[n][0][j + 2] + acc[n][2][j];
            sh.red.sums[idx.warp][tok][idx.grp + 16] = acc[n][1][j] + acc[n][2][j + 2];
        }
    }
    __syncthreads();
    proj_finish_mix<Toks>(sh, w, current, idx.first, rows);
    __syncthreads();
    pdl_trigger();
}
template <typename Kernel, typename... Args>
cudaError_t launch_pdl(Kernel kernel, dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
                       Args... args) {
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, kernel, args...);
}
template <int Toks, int MinBlocks>
cudaError_t launch_proj_impl(const bf16* src, float* current, const LargeW& w, int rows,
                             cudaStream_t s) {
    constexpr size_t smem = sizeof(ProjAsyncShared<Toks>);
    static std::atomic<uint64_t> ready{0};
    int dev = -1;
    if (const auto e = cudaGetDevice(&dev); e != cudaSuccess)
        return e;
    const uint64_t bit = dev >= 0 && dev < 64 ? (uint64_t{1} << as<unsigned>(dev)) : 0ULL;
    if (bit == 0ULL || (ready.load(std::memory_order_acquire) & bit) == 0ULL) {
        if (const auto e =
                cudaFuncSetAttribute(mhc_proj_mix_large_k<Toks, MinBlocks>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, as<int>(smem));
            e != cudaSuccess)
            return e;
        if (bit != 0ULL)
            ready.fetch_or(bit, std::memory_order_release);
    }
    return launch_pdl(mhc_proj_mix_large_k<Toks, MinBlocks>,
                      dim3(as<unsigned>((rows + Toks - 1) / Toks)), dim3(kThreads), smem, s, src,
                      current, w, rows);
}
cudaError_t dispatch_proj(const bf16* src, float* current, const LargeW& w, int rows,
                          cudaStream_t s) {
    constexpr int kSms = 148;
    constexpr int kChoices[7]{8, 16, 24, 32, 40, 48, 56};
    int best = 56;
    int best_waves = (((rows + 55) / 56) + kSms - 1) / kSms;
    for (const int tok : kChoices) {
        const int blocks = (rows + tok - 1) / tok;
        const int waves = (blocks + kSms - 1) / kSms;
        if (waves < best_waves || (waves == best_waves && tok < best)) {
            best = tok;
            best_waves = waves;
        }
    }
    switch (best) {
    case 8:
        return launch_proj_impl<8, 3>(src, current, w, rows, s);
    case 16:
        return launch_proj_impl<16, 2>(src, current, w, rows, s);
    case 24:
        return launch_proj_impl<24, 2>(src, current, w, rows, s);
    case 32:
        return launch_proj_impl<32, 1>(src, current, w, rows, s);
    case 40:
        return launch_proj_impl<40, 1>(src, current, w, rows, s);
    case 48:
        return launch_proj_impl<48, 1>(src, current, w, rows, s);
    default:
        return launch_proj_impl<56, 1>(src, current, w, rows, s);
    }
}
}
cudaError_t mhc_launch_shifted_large(const SglangOpsDeepSeekMhcShiftedV1* req,
                                     const SglangOpsDeepSeekMhcFp8OutV1* fp8, int32_t with_post,
                                     cudaStream_t s) {
    if (req == nullptr || req->rows <= 0 || req->packed == nullptr)
        return cudaErrorInvalidValue;
    const LargeBatch b{
        req->residual,
        req->previous,
        req->current,
        req->input,
        with_post != 0 ? as<const bf16*>(req->branch_out) : nullptr,
        with_post != 0 ? as<bf16*>(req->post_out) : nullptr,
        req->rows,
    };
    const LargeW w{req->scale, req->base, req->norm, as<const uint4*>(req->packed)};
    const bool emit = fp8 != nullptr && (fp8->values != nullptr || fp8->row_scales != nullptr ||
                                         fp8->swizzled_scales != nullptr);
    const LargeFp8 out =
        emit ? LargeFp8{fp8->values, fp8->row_scales, fp8->swizzled_scales, fp8->req_rows}
             : LargeFp8{};
    cudaError_t e = cudaSuccess;
    if (with_post != 0) {
        e = emit ? launch_pdl(mhc_post_norm_fused_k<true>, dim3(as<unsigned>(b.rows)),
                              dim3(kThreads), 0, s, b, w.norm, out)
                 : launch_pdl(mhc_post_norm_fused_k<false>, dim3(as<unsigned>(b.rows)),
                              dim3(kThreads), 0, s, b, w.norm, out);
    } else {
        e = emit ? launch_pdl(mhc_post_norm_nopost_k<true>, dim3(as<unsigned>(b.rows)),
                              dim3(kThreads), 0, s, b, w.norm, out)
                 : launch_pdl(mhc_post_norm_nopost_k<false>, dim3(as<unsigned>(b.rows)),
                              dim3(kThreads), 0, s, b, w.norm, out);
    }
    if (e != cudaSuccess)
        return e;
    const bf16* src = with_post != 0 ? b.post : as<const bf16*>(b.residual);
    return dispatch_proj(src, b.current, w, b.rows, s);
}
}
