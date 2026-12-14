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
              kSlice = hidden_width / kSlices, kWarps = 10, kSteps = 16, kChunks = kSlice / 8,
              kThreads = kWarps * kWarp, kScCols = hidden_width / 32, kRowVecs = hidden_width / 8;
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
__device__ __forceinline__ void st_cs_u4(void* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :
                 : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}
__device__ __forceinline__ float2 unpack_bf162(uint32_t p) {
    float2 r;
    asm("cvt.f32.bf16 %0, %1;" : "=f"(r.x) : "h"(as<uint16_t>(p)));
    asm("cvt.f32.bf16 %0, %1;" : "=f"(r.y) : "h"(as<uint16_t>(p >> 16U)));
    return r;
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
__device__ __forceinline__ void sinkhorn_mix(const float* c, float* mix, int lane) {
    constexpr unsigned act = 0xffffU;
    const int row = as<int>(as<unsigned>(lane) & ~3U);
    const int col = as<int>(as<unsigned>(lane) & 3U);
    const auto rv = [=](float v, int k) { return __shfl_sync(act, v, row + k); };
    const auto cv = [=](float v, int r) { return __shfl_sync(act, v, (r * hc_streams) + col); };
    const auto rsum = [&](float x) { return ((rv(x, 0) + rv(x, 1)) + rv(x, 2)) + rv(x, 3); };
    const auto csum = [&](float x) { return (cv(x, 0) + cv(x, 1)) + (cv(x, 2) + cv(x, 3)); };
    const float v = c[8 + lane];
    const float mx = fmaxf(fmaxf(rv(v, 0), rv(v, 1)), fmaxf(rv(v, 2), rv(v, 3)));
    const auto e = fast_exp(v - mx);
    float n = __fmaf_rn(e.x * e.y, fast_rcp(rsum(e.x * e.y)), kMixEps);
    n *= fast_rcp(csum(n) + kMixEps);
    for (int i = 1; i < kSink; ++i)
        n *= fast_rcp(rsum(n) + kMixEps), n *= fast_rcp(csum(n) + kMixEps);
    mix[8 + lane] = n;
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
        *reinterpret_cast<uint2*>(fp8.values + (as<size_t>(pos.row) * hidden_width) + pos.col) =
            make_uint2(lo, hi);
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
        const auto b2 = __floats2bfloat162_rn(v0, v1);
        ow[p] = *reinterpret_cast<const uint32_t*>(&b2);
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
            const auto r = __floats2bfloat162_rn(x, y);
            return *reinterpret_cast<const uint32_t*>(&r);
        };
        p4[d] = make_uint4(mix2(bv.x, r0.x, r1.x, r2.x, r3.x), mix2(bv.y, r0.y, r1.y, r2.y, r3.y),
                           mix2(bv.z, r0.z, r1.z, r2.z, r3.z), mix2(bv.w, r0.w, r1.w, r2.w, r3.w));
        st_cs_u4(next + as<ptrdiff_t>(d * hidden_width), p4[d]);
    }
    return collapse_vec(p4, mix, rsq, csq);
}
template <bool EmitFp8>
__device__ __forceinline__ void write_norm_row(const LargeBatch& b, const uint4* col_s, float inv,
                                               const void* norm_ptr, int row, const LargeFp8& fp8) {
    const int t = as<int>(threadIdx.x);
    const auto* norm = as<const bf16*>(norm_ptr);
    auto* row_in = as<bf16*>(b.input) + (as<ptrdiff_t>(row) * hidden_width);
    const int actual = EmitFp8 && fp8.req_rows != nullptr ? *fp8.req_rows : b.rows;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int vec = (p * kThreads) + t;
        const int col = vec * 8;
        const uint4 sv = col_s[vec];
        const uint4 nv = *reinterpret_cast<const uint4*>(norm + col);
        const uint32_t sw[4]{sv.x, sv.y, sv.z, sv.w};
        const uint32_t nw[4]{nv.x, nv.y, nv.z, nv.w};
        uint32_t ow[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const auto v = unpack_bf162(sw[i]);
            const auto n2 = unpack_bf162(nw[i]);
            const auto r = __floats2bfloat162_rn((v.x * inv) * n2.x, (v.y * inv) * n2.y);
            ow[i] = *reinterpret_cast<const uint32_t*>(&r);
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
template <bool Fused, bool EmitFp8>
__global__ __launch_bounds__(kThreads, 3) void mhc_post_norm_large_k(LargeBatch b,
                                                                     const void* norm_ptr,
                                                                     LargeFp8 fp8) {
    pdl_wait();
    __shared__ alignas(16) uint4 col_s[kRowVecs];
    __shared__ float mix_s[hc_coefficients];
    __shared__ float wred[kWarps][2];
    __shared__ float inv_c;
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
        const int col = vec * 8;
        if constexpr (Fused) {
            col_s[vec] = post_mix_vec(b, mix_s, row, col, rsq, csq);
        } else {
            const auto* res = as<const bf16*>(b.residual) + (as<ptrdiff_t>(row) * kResW) + col;
            uint4 r4[hc_streams];
#pragma unroll
            for (int s = 0; s < hc_streams; ++s)
                r4[s] = ld_cs_u4(res + as<ptrdiff_t>(s * hidden_width));
            col_s[vec] = collapse_vec(r4, mix_s, rsq, csq);
        }
    }
#pragma unroll
    for (int d = kWarp / 2; d > 0; d /= 2) {
        rsq += __shfl_xor_sync(kFull, rsq, d);
        csq += __shfl_xor_sync(kFull, csq, d);
    }
    if (lane == 0)
        wred[warp][0] = rsq, wred[warp][1] = csq;
    __syncthreads();
    if (t == 0) {
        float rt = 0.F;
        float ct = 0.F;
        for (const auto& w : wred)
            rt += w[0], ct += w[1];
        b.current[as<ptrdiff_t>(row) * hc_coefficients] = rt;
        inv_c = rsqrtf((ct / hidden_width) + rms_epsilon);
    }
    __syncthreads();
    write_norm_row<EmitFp8>(b, col_s, inv_c, norm_ptr, row, fp8);
    __syncthreads();
    pdl_trigger();
}
__device__ __forceinline__ void cp_async_16(void* smem_ptr, const void* gmem_ptr) {
    const auto dst = as<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(gmem_ptr) : "memory");
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}
template <int N> __device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}
template <int Toks> struct ProjShared {
    union {
        alignas(16) bf16 tile[2][Toks][kSlice];
        struct {
            float sums[kWarps][hc_coefficients][Toks];
            float coeffs[Toks][hc_coefficients];
        } red;
    };
};
template <int Toks>
__device__ __forceinline__ void proj_finish_mix(ProjShared<Toks>& sh, const LargeW& w,
                                                float* current, int first, int rows) {
    const int t = as<int>(threadIdx.x);
    const int warp = t / kWarp;
    const int lane = t % kWarp;
    for (int g = warp; g < Toks; g += kWarps) {
        const int row = first + g;
        if (row >= rows)
            continue;
        auto* mix = current + (as<ptrdiff_t>(row) * hc_coefficients);
        const float sq = mix[0];
        if (lane < hc_coefficients) {
            float tot = 0.F;
#pragma unroll
            for (int wp = 0; wp < kWarps; ++wp)
                tot += sh.red.sums[wp][lane][g];
            sh.red.coeffs[g][lane] = __fmaf_rn(tot * rsqrtf((sq / kResW) + rms_epsilon),
                                               w.scale[min(lane / hc_streams, 2)], w.base[lane]);
        }
        __syncwarp();
        if (lane < 16) {
            if (lane < 8) {
                const auto e = fast_exp(-sh.red.coeffs[g][lane]);
                const float sig = fast_rcp(fminf(__fmaf_rn(e.x, e.y, 1.F), 0x1p126F));
                mix[lane] = lane < 4 ? sig + kMixEps : sig * 2.F;
            }
            sinkhorn_mix(sh.red.coeffs[g], mix, lane);
        }
    }
}
struct StageIdx {
    int step, cur;
};
template <int Toks>
__device__ __forceinline__ void mma_stream_stage(const bf16 (&tile)[Toks][kSlice], const uint4* pk,
                                                 StageIdx si, float (&acc)[Toks / 8][3][4]) {
    constexpr int kN = Toks / 8;
    const int t = as<int>(threadIdx.x);
    const int warp = t / kWarp;
    const int lane = t % kWarp;
    const int grp = lane / 4;
    const int pair = lane % 4;
    const int slice = si.step / hc_streams;
    const int s = si.step % hc_streams;
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        const int st = (s * 4) + sub;
        const int pos = (warp * 64) + (sub * 16) + (pair * 4);
        uint2 bv[kN];
#pragma unroll
        for (int n = 0; n < kN; ++n)
            bv[n] = *reinterpret_cast<const uint2*>(tile[(n * 8) + grp] + pos);
        const auto pk_off =
            (as<ptrdiff_t>((((slice * kSteps) + st) * kWarps) + warp) * 3 * kWarp) + lane;
        const uint4* pk_st = pk + pk_off;
#pragma unroll
        for (int blk = 0; blk < 3; ++blk) {
            const uint4 av = pk_st[as<ptrdiff_t>(blk) * kWarp];
            const uint32_t a[]{av.x, av.y, av.z, av.w};
#pragma unroll
            for (int n = 0; n < kN; ++n)
                mma_bf16(a, bv[n], acc[n][blk]);
        }
    }
}
template <int Toks>
__global__ __launch_bounds__(kThreads,
                             Toks == 8 ? 4 : 2) void mhc_proj_mix_large_k(const bf16* src_res,
                                                                          float* current, LargeW w,
                                                                          int rows) {
    pdl_wait();
    extern __shared__ char raw_smem[];
    auto& sh = *reinterpret_cast<ProjShared<Toks>*>(raw_smem);
    constexpr int kN = Toks / 8;
    constexpr int kTotalS = kSlices * hc_streams;
    const int t = as<int>(threadIdx.x);
    if (t < 0 || t >= kThreads)
        __builtin_unreachable();
    const int warp = t / kWarp;
    const int lane = t % kWarp;
    const int grp = lane / 4;
    const int pair = lane % 4;
    const int tk = t / kChunks;
    const int ck = t % kChunks;
    const int first = as<int>(blockIdx.x) * Toks;
    auto issue_stage = [&](int step_idx, int stage) {
        const int slice = step_idx / hc_streams;
        const int s = step_idx % hc_streams;
        const int s_off = (s * hidden_width) + (slice * kSlice) + (ck * 8);
#pragma unroll
        for (int g = tk; g < Toks; g += 4) {
            const int r = min(first + g, rows - 1);
            cp_async_16(sh.tile[stage][g] + (as<ptrdiff_t>(ck) * 8),
                        src_res + (as<ptrdiff_t>(r) * kResW) + s_off);
        }
        cp_async_commit();
    };
    float acc[kN][3][4]{};
    issue_stage(0, 0);
    for (int step_idx = 0; step_idx < kTotalS; ++step_idx) {
        const int cur = step_idx % 2;
        if (step_idx + 1 < kTotalS)
            issue_stage(step_idx + 1, 1 - cur);
        if (step_idx + 1 < kTotalS)
            cp_async_wait<1>();
        else
            cp_async_wait<0>();
        __syncthreads();
        mma_stream_stage<Toks>(sh.tile[cur], w.packed, {step_idx, cur}, acc);
        __syncthreads();
    }
#pragma unroll
    for (int n = 0; n < kN; ++n) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int tok = (n * 8) + (pair * 2) + j;
            sh.red.sums[warp][grp][tok] = acc[n][0][j] + acc[n][1][j + 2];
            sh.red.sums[warp][grp + 8][tok] = acc[n][0][j + 2] + acc[n][2][j];
            sh.red.sums[warp][grp + 16][tok] = acc[n][1][j] + acc[n][2][j + 2];
        }
    }
    __syncthreads();
    proj_finish_mix<Toks>(sh, w, current, first, rows);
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
template <int Toks>
cudaError_t launch_proj_impl(const bf16* src, float* current, const LargeW& w, int rows,
                             cudaStream_t s) {
    constexpr size_t smem = sizeof(ProjShared<Toks>);
    static std::atomic<uint64_t> ready{0};
    int dev = -1;
    if (const auto e = cudaGetDevice(&dev); e != cudaSuccess)
        return e;
    const uint64_t bit = dev >= 0 && dev < 64 ? (uint64_t{1} << as<unsigned>(dev)) : 0ULL;
    if (bit == 0ULL || (ready.load(std::memory_order_acquire) & bit) == 0ULL) {
        if (const auto e =
                cudaFuncSetAttribute(mhc_proj_mix_large_k<Toks>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, as<int>(smem));
            e != cudaSuccess)
            return e;
        if (bit != 0ULL)
            ready.fetch_or(bit, std::memory_order_release);
    }
    return launch_pdl(mhc_proj_mix_large_k<Toks>, dim3(as<unsigned>((rows + Toks - 1) / Toks)),
                      dim3(kThreads), smem, s, src, current, w, rows);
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
        e = emit ? launch_pdl(mhc_post_norm_large_k<true, true>, dim3(as<unsigned>(b.rows)),
                              dim3(kThreads), 0, s, b, w.norm, out)
                 : launch_pdl(mhc_post_norm_large_k<true, false>, dim3(as<unsigned>(b.rows)),
                              dim3(kThreads), 0, s, b, w.norm, out);
    } else {
        e = emit ? launch_pdl(mhc_post_norm_large_k<false, true>, dim3(as<unsigned>(b.rows)),
                              dim3(kThreads), 0, s, b, w.norm, out)
                 : launch_pdl(mhc_post_norm_large_k<false, false>, dim3(as<unsigned>(b.rows)),
                              dim3(kThreads), 0, s, b, w.norm, out);
    }
    if (e != cudaSuccess)
        return e;
    const bf16* src = with_post != 0 ? b.post : as<const bf16*>(b.residual);
    if (b.rows > 2560)
        return launch_proj_impl<24>(src, b.current, w, b.rows, s);
    return launch_proj_impl<8>(src, b.current, w, b.rows, s);
}
}
