#include "sglang/ops_deepseek_v41/detail/ops.h"
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cmath>
namespace sglang::deepseek_v41 {
namespace {
using bf16 = __nv_bfloat16;
using u8 = uint8_t;
using u32 = uint32_t;
using i32t = int32_t;
using i64t = int64_t;
template <class T, class U> __host__ __device__ constexpr T as(U v) noexcept {
    return static_cast<T>(v);
}
template <class T> __host__ __device__ constexpr i32t i32(T v) noexcept {
    return as<i32t>(v);
}
template <class T> __host__ __device__ constexpr i64t i64(T v) noexcept {
    return as<i64t>(v);
}
__device__ i64t gid() {
    return (i64(blockIdx.x) * blockDim.x) + threadIdx.x;
}
__device__ i64t gstep() {
    return i64(gridDim.x) * blockDim.x;
}
constexpr i32t kT = 256, kW = 32, kPost = hc_streams, kComb = 2 * hc_streams, kModW = 5120,
               kModSz = hc_streams * kModW;
enum class MixOp { expand, pre, post, standalone_post, mean };
struct RopeA {
    bf16* in;
    const float* freq;
    const i32t* pos;
    i64t n;
    i32t heads, w, rw;
    bool inv;
};
struct CompA {
    const float *proj, *gates, *sv, *svg;
    const PairEmission* em;
    const bf16* norm;
    bf16* lat;
    float eps;
};
struct MixP {
    const float *w, *scale, *base;
    float norm_eps, mix_eps;
    i32t iters;
};
struct ApplyA {
    const bf16 *in, *res;
    const float* coeff;
    bf16* out;
    i64t n;
    i32t w, stride;
};
struct DsparkS {
    const i32t* anc;
    i32t* out;
    i64t n;
    i32t bs, noise;
};
i32t grid_for(i64t n) {
    return i32(n > i64(kT) * 65535 ? 65535 : ((n - 1) / kT) + 1);
}
__device__ float rsum(float v) {
    for (i32t d = 16; d > 0; d /= 2)
        v += __shfl_down_sync(0xffffffffU, v, d);
    return v;
}
__device__ float sig(float v) {
    return 1.0F / (1.0F + expf(-v));
}
__device__ float block_rms(float sum, i32t w, float eps, float* sm) {
    const i32t lane = i32(threadIdx.x) % 32;
    const i32t warp = i32(threadIdx.x) / 32;
    sum = rsum(sum);
    if (lane == 0)
        sm[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        sum = rsum(lane < kT / 32 ? sm[lane] : 0.0F);
        if (lane == 0)
            sm[0] = rsqrtf((sum / as<float>(w)) + eps);
    }
    __syncthreads();
    return sm[0];
}
__global__ void gather_k(const bf16* in, i32t rows, const i32t* ids, i32t w, bf16* out, i32t src) {
    const i64t n = i64(rows) * w;
    for (i64t i = gid(); i < n; i += gstep()) {
        const i32t r = ids[i / w];
        out[i] = r >= 0 && r < src ? in[(i64(r) * w) + (i % w)] : __float2bfloat16(0.0F);
    }
}
template <typename T>
__global__ void rms_k(const T* vals, const bf16* wt, bf16* out, i32t w, float eps) {
    __shared__ float sm[kT / 32];
    const i64t base = i64(blockIdx.x) * w;
    float sum = 0.0F;
    for (auto i = i32(threadIdx.x); i < w; i += kT) {
        const auto v = as<float>(vals[base + i]);
        sum = fmaf(v, v, sum);
    }
    const float inv = block_rms(sum, w, eps, sm);
    for (auto i = i32(threadIdx.x); i < w; i += kT)
        out[base + i] = __float2bfloat16(as<float>(vals[base + i]) * inv *
                                         (wt == nullptr ? 1.0F : __bfloat162float(wt[i])));
}
__global__ void rope_k(RopeA a) {
    const i32t pairs = a.rw / 2;
    for (i64t i = gid(); i < a.n; i += gstep()) {
        const i64t p = i % pairs;
        const i64t tok = i / pairs / a.heads;
        const i64t off = ((i / pairs) * a.w) + a.w - a.rw + (p * 2);
        float s = NAN;
        float c = NAN;
        sincosf(as<float>(a.pos[tok]) * a.freq[p], &s, &c);
        const float x = __bfloat162float(a.in[off]);
        const float y = __bfloat162float(a.in[off + 1]);
        s = a.inv ? -s : s;
        a.in[off] = __float2bfloat16((x * c) - (y * s)),
        a.in[off + 1] = __float2bfloat16((x * s) + (y * c));
    }
}
__global__ void dspark_tok_k(DsparkS s) {
    for (i64t i = gid(); i < s.n; i += gstep())
        s.out[i] = i % s.bs == 0 ? s.anc[i / s.bs] : s.noise;
}
template <typename T>
cudaError_t norm_rows(const T* in, const void* wt, void* out, i32t n, i32t w, float eps,
                      cudaStream_t s) {
    if (n == 0)
        return cudaSuccess;
    if (n < 0 || w <= 0 || !(eps > 0.0F) || in == nullptr || out == nullptr)
        return cudaErrorInvalidValue;
    rms_k<<<n, kT, 0, s>>>(in, as<const bf16*>(wt), as<bf16*>(out), w, eps);
    return cudaGetLastError();
}
template <CacheFormat fmt> __device__ float pack_scale(float mx, u8& sb) {
    if constexpr (fmt == CacheFormat::global_nvfp4) {
        const auto q = __nv_fp8_e4m3(fminf(fmaxf(mx * (1.0F / 6.0F), 0x1p-9F), 448.0F));
        sb = q.__x;
        return as<float>(q);
    }
    constexpr bool fp8 = fmt == CacheFormat::swa_mxfp8;
    constexpr float flr = fp8 ? 1.e-4F : 6.0F * 0x1p-126F;
    constexpr float inv = fp8 ? 1.0F / 448.0F : 1.0F / 6.0F;
    sb = (__float_as_uint(fmaxf(mx, flr) * inv) + 0x007fffffU) >> 23;
    return __uint_as_float(as<u32>(sb) << 23);
}
template <CacheFormat fmt, bool paged = false>
__global__ void pack_k(const bf16* in, const float* freq, const i32t* pos, const i64t* slots,
                       u8* out) {
    constexpr bool fp8 = fmt == CacheFormat::swa_mxfp8;
    constexpr bool nv4 = fmt == CacheFormat::global_nvfp4;
    constexpr i32t w = fmt == CacheFormat::index_mxfp4 ? index_width : head_width;
    constexpr i32t vb = fp8 ? w : w / 2;
    constexpr i32t grp = nv4 ? 16 : 32;
    constexpr i32t bytes = vb + (w / grp);
    const i64t row = blockIdx.x;
    const i64t slot = slots != nullptr ? slots[row] : row;
    if (slot < 0)
        return;
    const auto col = i32(threadIdx.x);
    float v = __bfloat162float(in[(row * w) + col]);
    if constexpr (nv4) {
        if (col >= head_width - 64) {
            const float oth = __shfl_xor_sync(0xffffffffU, v, 1);
            float s = NAN;
            float c = NAN;
            sincosf(as<float>(pos[row]) * freq[(col - (head_width - 64)) / 2], &s, &c);
            v = (v * c) + (oth * (col % 2 == 0 ? -s : s));
        }
    }
    auto* vals = out + (slot * bytes);
    auto* scales = vals + vb;
    if constexpr (paged) {
        const auto rel = slot % index_subpage_rows;
        auto* sub = out + ((slot - rel) * bytes);
        vals = sub + (rel * vb), scales = sub + (index_subpage_rows * i64t{vb}) + (rel * (w / 32));
    }
    float mx = fabsf(v);
    for (i32t d = grp / 2; d > 0; d /= 2)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffU, mx, d));
    u8 sb = 0;
    const float sc = pack_scale<fmt>(mx, sb);
    if (col % grp == 0)
        scales[col / grp] = sb;
    if constexpr (fp8) {
        vals[col] = __nv_fp8_e4m3(v / sc).__x;
    } else {
        const u8 cd =
            __nv_cvt_float_to_fp4(nv4 ? __fdiv_rn(v, sc) : v / sc, __NV_E2M1, cudaRoundNearest);
        const u32 oth = __shfl_xor_sync(0xffffffffU, as<u32>(cd), 1);
        if (col % 2 == 0)
            vals[col / 2] = cd | (oth << 4);
    }
}
__global__ void copy_rows_k(const u32* src, const i32t* sr, const i64t* dr, u32* dst, i32t words) {
    const auto row = i32(blockIdx.x);
    const i32t s = sr != nullptr ? sr[row] : row;
    const i64t d = dr != nullptr ? dr[row] : row;
    if (s >= 0 && d >= 0)
        for (auto w = i32(threadIdx.x); w < words; w += kT)
            dst[(d * words) + w] = src[(i64(s) * words) + w];
}
struct LayerStrides {
    i64t src, dst;
};
__global__ void copy_rows_layers_k(const u32* src, const i32t* sr, const i64t* dr, u32* dst,
                                   i32t words, LayerStrides ls) {
    const auto row = i32(blockIdx.x);
    const auto layer = i64(blockIdx.y);
    const i32t s = sr != nullptr ? sr[row] : row;
    const i64t d = dr != nullptr ? dr[row] : row;
    if (s >= 0 && d >= 0) {
        const u32* sp = src + (layer * ls.src) + (i64(s) * words);
        u32* dp = dst + (layer * ls.dst) + (d * words);
        for (auto w = i32(threadIdx.x); w < words; w += kT)
            dp[w] = sp[w];
    }
}
__global__ void compress_k(CompA a) {
    __shared__ float sm[kT / 32];
    const PairEmission e = a.em[blockIdx.x];
    if (e.right < 0)
        return;
    const auto lp = [&](const float* cur, const float* saved) {
        return e.left >= 0 ? cur + (i64(e.left) * head_width)
                           : saved + ((-i64(e.left) - 1) * head_width);
    };
    const float* l = lp(a.proj, a.sv);
    const float* lg = lp(a.gates, a.svg);
    const float* r = a.proj + (i64(e.right) * head_width);
    const float* rg = a.gates + (i64(e.right) * head_width);
    float pooled[head_width / kT];
    float sum = 0.0F;
    for (i32t i = 0; i < head_width / kT; ++i) {
        const i32t c = (i * kT) + i32(threadIdx.x);
        const float m = fmaxf(lg[c], rg[c]);
        const float ea = __expf(lg[c] - m);
        const float eb = __expf(rg[c] - m);
        const float inv = __fdividef(1.0F, ea + eb);
        pooled[i] = __fadd_rn(__fmul_rn(ea * inv, l[c]), __fmul_rn(eb * inv, r[c])),
        sum = __fadd_rn(sum, __fmul_rn(pooled[i], pooled[i]));
    }
    const float inv = block_rms(sum, head_width, a.eps, sm);
    for (i32t i = 0; i < head_width / kT; ++i) {
        const i32t c = (i * kT) + i32(threadIdx.x);
        a.lat[(i64(blockIdx.x) * head_width) + c] = __float2bfloat16(
            pooled[i] * inv * (a.norm != nullptr ? __bfloat162float(a.norm[c]) : 1.0F));
    }
}
template <bool cols> __device__ float comb_sum(float v, float seed) {
    const auto lane = i32(threadIdx.x);
    const i32t f = cols ? lane % hc_streams : (lane / hc_streams) * hc_streams;
#pragma unroll
    for (i32t i = 0; i < hc_streams; ++i)
        seed += __shfl_sync(0xffffffffU, v, f + (i * (cols ? hc_streams : 1)));
    return seed;
}
template <i32t tpb, bool tf32>
__global__ void proj_mix_k(const bf16* res, const float* wt, float* coeff, i32t rows) {
    const i32t tok = (i32(blockIdx.x) * tpb) + (i32(threadIdx.x) / kW);
    if (tok >= rows)
        return;
    const i32t lane = i32(threadIdx.x) % kW;
    const auto* in4 = reinterpret_cast<const uint4*>(res + (i64(tok) * kModSz));
    const auto* pr4 = reinterpret_cast<const float4*>(wt + (i64(blockIdx.y) * kModSz));
    const auto rnd = [](float v) {
        return tf32 ? __uint_as_float((__float_as_uint(v) + 0x1000U) & 0xffffe000U) : v;
    };
    float dot = 0.0F;
#pragma unroll 4
    for (i32t c = lane; c < kModSz / 8; c += kW) {
        const uint4 iv = in4[c];
        const float4 w0 = pr4[i64(c) * 2];
        const float4 w1 = pr4[(i64(c) * 2) + 1];
        dot = fmaf(__uint_as_float(iv.x << 16U), rnd(w0.x), dot);
        dot = fmaf(__uint_as_float(iv.x & 0xffff0000U), rnd(w0.y), dot);
        dot = fmaf(__uint_as_float(iv.y << 16U), rnd(w0.z), dot);
        dot = fmaf(__uint_as_float(iv.y & 0xffff0000U), rnd(w0.w), dot);
        dot = fmaf(__uint_as_float(iv.z << 16U), rnd(w1.x), dot);
        dot = fmaf(__uint_as_float(iv.z & 0xffff0000U), rnd(w1.y), dot);
        dot = fmaf(__uint_as_float(iv.w << 16U), rnd(w1.z), dot);
        dot = fmaf(__uint_as_float(iv.w & 0xffff0000U), rnd(w1.w), dot);
    }
    dot = rsum(dot);
    if (lane == 0)
        coeff[(i64(tok) * hc_coefficients) + blockIdx.y] = dot;
}
__global__ void fin_mix_k(const bf16* res, MixP p, float* coeff) {
    __shared__ float sm[kT / kW];
    const auto* in4 = reinterpret_cast<const uint4*>(res + (i64(blockIdx.x) * kModSz));
    const auto t = i32(threadIdx.x);
    float sum = 0.0F;
#pragma unroll 4
    for (i32t c = t; c < kModSz / 8; c += kT) {
        const uint4 iv = in4[c];
        const float v0 = __uint_as_float(iv.x << 16U);
        const float v1 = __uint_as_float(iv.x & 0xffff0000U);
        const float v2 = __uint_as_float(iv.y << 16U);
        const float v3 = __uint_as_float(iv.y & 0xffff0000U);
        const float v4 = __uint_as_float(iv.z << 16U);
        const float v5 = __uint_as_float(iv.z & 0xffff0000U);
        const float v6 = __uint_as_float(iv.w << 16U);
        const float v7 = __uint_as_float(iv.w & 0xffff0000U);
        sum = fmaf(v0, v0, sum), sum = fmaf(v1, v1, sum);
        sum = fmaf(v2, v2, sum), sum = fmaf(v3, v3, sum);
        sum = fmaf(v4, v4, sum), sum = fmaf(v5, v5, sum);
        sum = fmaf(v6, v6, sum), sum = fmaf(v7, v7, sum);
    }
    const float fac = block_rms(sum, kModSz, p.norm_eps, sm);
    if (t >= kW)
        return;
    auto* out = coeff + (i64(blockIdx.x) * hc_coefficients);
    constexpr i32t csz = hc_streams * hc_streams;
    const i32t idx = t < csz ? t + kComb : t - csz;
    const i32t f = (t / hc_streams) * hc_streams;
    const float logit = t < hc_coefficients ? out[idx] * fac : 0.0F;
    const float comb = t < csz ? (logit * p.scale[2]) + p.base[idx] : 0.0F;
    float mx = -CUDART_INF_F;
#pragma unroll
    for (i32t i = 0; i < hc_streams; ++i)
        mx = fmaxf(mx, __shfl_sync(0xffffffffU, comb, f + i));
    float val = (expf(comb - mx) / comb_sum<false>(expf(comb - mx), 0.0F)) + p.mix_eps;
    val /= comb_sum<true>(val, p.mix_eps);
    for (i32t it = 1; it < p.iters; ++it)
        val /= comb_sum<false>(val, p.mix_eps), val /= comb_sum<true>(val, p.mix_eps);
    if (t < csz)
        out[idx] = val;
    else if (t < hc_coefficients)
        out[idx] = idx < kPost ? sig((logit * p.scale[0]) + p.base[idx]) + p.mix_eps
                               : 2.0F * sig((logit * p.scale[1]) + p.base[idx]);
}
template <i32t tpb, bool tf32>
cudaError_t proj_mix(const bf16* in, MixP p, float* coeff, i32t rows, cudaStream_t s) {
    proj_mix_k<tpb, tf32>
        <<<dim3(((rows - 1) / tpb) + 1, hc_coefficients), tpb * kW, 0, s>>>(in, p.w, coeff, rows);
    if (const auto st = cudaGetLastError(); st != cudaSuccess)
        return st;
    fin_mix_k<<<rows, kT, 0, s>>>(in, p, coeff);
    return cudaGetLastError();
}
template <bool solo>
__device__ void apply_post(const ApplyA& a, i64t i, const float (&vals)[hc_streams], i64t base) {
    const auto* mix = a.coeff + ((i / a.w) * hc_coefficients);
    const float val = __bfloat162float(a.in[i]);
    for (i32t d = 0; d < hc_streams; ++d) {
        float sum = solo ? __fmaf_rn(mix[kPost + d], val, __fmul_rn(mix[kComb + d], vals[0]))
                         : mix[kPost + d] * val;
        for (i32t s = solo ? 1 : 0; s < hc_streams; ++s)
            sum = fmaf(mix[kComb + (s * hc_streams) + d], vals[s], sum);
        a.out[base + (i64(d) * a.w)] = __float2bfloat16(sum);
    }
}
struct VecPos {
    i64t row;
    i64t col8;
    i64t i8;
    i64t base8;
};
template <bool solo>
__device__ void apply_post_vec8(const ApplyA& a, VecPos p, const uint4 (&rraw)[hc_streams]) {
    const auto* mix = a.coeff + (p.row * hc_coefficients);
    const uint4 in_v = reinterpret_cast<const uint4*>(a.in)[p.i8];
    const auto* iv = reinterpret_cast<const bf16*>(&in_v);
    float rv[hc_streams][8];
#pragma unroll
    for (i32t s = 0; s < hc_streams; ++s) {
        const auto* sv = reinterpret_cast<const bf16*>(&rraw[s]);
#pragma unroll
        for (i32t k = 0; k < 8; ++k)
            rv[s][k] = __bfloat162float(sv[k]);
    }
    float in_f[8];
#pragma unroll
    for (i32t k = 0; k < 8; ++k)
        in_f[k] = __bfloat162float(iv[k]);
    const i64t w8 = a.w / 8;
    auto* out8 = reinterpret_cast<uint4*>(a.out);
#pragma unroll
    for (i32t d = 0; d < hc_streams; ++d) {
        const float mp = mix[kPost + d];
        float mc[hc_streams];
#pragma unroll
        for (i32t s = 0; s < hc_streams; ++s)
            mc[s] = mix[kComb + (s * hc_streams) + d];
        uint4 ov{};
        auto* ob = reinterpret_cast<bf16*>(&ov);
#pragma unroll
        for (i32t k = 0; k < 8; ++k) {
            float sum = solo ? __fmaf_rn(mp, in_f[k], __fmul_rn(mc[0], rv[0][k])) : mp * in_f[k];
#pragma unroll
            for (i32t s = solo ? 1 : 0; s < hc_streams; ++s)
                sum = fmaf(mc[s], rv[s][k], sum);
            ob[k] = __float2bfloat16(sum);
        }
        out8[p.base8 + (i64(d) * w8)] = ov;
    }
}
template <MixOp op>
__device__ void apply_mix_vec8(const ApplyA& a, VecPos p, const uint4 (&rraw)[hc_streams]) {
    float coeff[hc_streams];
    if constexpr (op == MixOp::pre) {
        const auto* mix = a.coeff + (p.row * hc_coefficients);
#pragma unroll
        for (i32t s = 0; s < hc_streams; ++s)
            coeff[s] = mix[s];
    }
    uint4 ov{};
    auto* ob = reinterpret_cast<bf16*>(&ov);
#pragma unroll
    for (i32t k = 0; k < 8; ++k) {
        float sum = 0.0F;
#pragma unroll
        for (i32t s = 0; s < hc_streams; ++s) {
            const float v = __bfloat162float(reinterpret_cast<const bf16*>(&rraw[s])[k]);
            sum = op == MixOp::mean ? sum + v : fmaf(coeff[s], v, sum);
        }
        ob[k] = __float2bfloat16(op == MixOp::mean ? sum / hc_streams : sum);
    }
    const i64t dst = op == MixOp::mean ? (p.row * (a.stride / 8)) + p.col8 : p.i8;
    reinterpret_cast<uint4*>(a.out)[dst] = ov;
}
template <MixOp op> __global__ void apply_vec8_k(ApplyA a) {
    const i64t w8 = a.w / 8;
    const i64t n8 = a.n / 8;
    const auto* res8 = reinterpret_cast<const uint4*>(a.res);
    auto* out8 = reinterpret_cast<uint4*>(a.out);
    for (i64t i8 = gid(); i8 < n8; i8 += gstep()) {
        const i64t row = i8 / w8;
        const i64t col8 = i8 % w8;
        const VecPos p{row, col8, i8, (row * hc_streams * w8) + col8};
        if constexpr (op == MixOp::expand) {
            const uint4 v = reinterpret_cast<const uint4*>(a.in)[i8];
#pragma unroll
            for (i32t s = 0; s < hc_streams; ++s)
                out8[p.base8 + (i64(s) * w8)] = v;
        } else {
            uint4 rraw[hc_streams];
#pragma unroll
            for (i32t s = 0; s < hc_streams; ++s)
                rraw[s] = res8[p.base8 + (i64(s) * w8)];
            if constexpr (op == MixOp::mean || op == MixOp::pre)
                apply_mix_vec8<op>(a, p, rraw);
            else
                apply_post_vec8<op == MixOp::standalone_post>(a, p, rraw);
        }
    }
}
template <MixOp op> __global__ void apply_k(ApplyA a) {
    for (i64t i = gid(); i < a.n; i += gstep()) {
        const i64t row = i / a.w;
        const i64t col = i % a.w;
        const i64t base = (row * hc_streams * a.w) + col;
        if constexpr (op == MixOp::expand) {
            for (i32t s = 0; s < hc_streams; ++s)
                a.out[base + (i64(s) * a.w)] = a.in[i];
        } else {
            float vals[hc_streams];
            for (i32t s = 0; s < hc_streams; ++s)
                vals[s] = __bfloat162float(a.res[base + (i64(s) * a.w)]);
            if constexpr (op == MixOp::mean) {
                a.out[(row * a.stride) + col] =
                    __float2bfloat16((vals[0] + vals[1] + vals[2] + vals[3]) / hc_streams);
            } else if constexpr (op == MixOp::pre) {
                const auto* mix = a.coeff + (row * hc_coefficients);
                float sum = 0.0F;
                for (i32t s = 0; s < hc_streams; ++s)
                    sum = fmaf(mix[s], vals[s], sum);
                a.out[i] = __float2bfloat16(sum);
            } else {
                apply_post<op == MixOp::standalone_post>(a, i, vals, base);
            }
        }
    }
}
__global__ void init_coeff_k(float* coeff, i32t rows) {
    const i64t n = i64(rows) * hc_coefficients;
    for (i64t i = gid(); i < n; i += gstep())
        coeff[i] = i % hc_coefficients == 0 ? 1.0F : 0.0F;
}
__global__ void mhc_pre_rms_vec8_k(const uint4* res8, const float* coeff, const uint4* wt8,
                                   uint4* out8, float eps) {
    constexpr i32t kPreThr = 320;
    constexpr i32t kPreWarps = kPreThr / kW;
    constexpr i32t w8 = kModW / 8;
    __shared__ float sm[kPreWarps];
    const i64t row = blockIdx.x;
    const auto tid = i32(threadIdx.x);
    const auto* r8 = res8 + (row * hc_streams * w8);
    auto* o8 = out8 + (row * w8);
    const float* mix = coeff + (row * hc_coefficients);
    const float c0 = mix[0];
    const float c1 = mix[1];
    const float c2 = mix[2];
    const float c3 = mix[3];
    uint4 colv[2];
    float sum_sq = 0.0F;
#pragma unroll
    for (i32t u = 0; u < 2; ++u) {
        const i32t col = tid + (u * kPreThr);
        const uint4 s0 = r8[col];
        const uint4 s1 = r8[w8 + col];
        const uint4 s2 = r8[(2 * w8) + col];
        const uint4 s3 = r8[(3 * w8) + col];
        uint4 ov{};
        auto* ob = reinterpret_cast<bf16*>(&ov);
        const auto* b0 = reinterpret_cast<const bf16*>(&s0);
        const auto* b1 = reinterpret_cast<const bf16*>(&s1);
        const auto* b2 = reinterpret_cast<const bf16*>(&s2);
        const auto* b3 = reinterpret_cast<const bf16*>(&s3);
#pragma unroll
        for (i32t k = 0; k < 8; ++k) {
            float s = fmaf(c0, __bfloat162float(b0[k]), 0.0F);
            s = fmaf(c1, __bfloat162float(b1[k]), s);
            s = fmaf(c2, __bfloat162float(b2[k]), s);
            s = fmaf(c3, __bfloat162float(b3[k]), s);
            const bf16 bv = __float2bfloat16(s);
            ob[k] = bv;
            const float fv = __bfloat162float(bv);
            sum_sq = fmaf(fv, fv, sum_sq);
        }
        colv[u] = ov;
    }
    const i32t lane = tid % kW;
    const i32t warp = tid / kW;
    sum_sq = rsum(sum_sq);
    if (lane == 0)
        sm[warp] = sum_sq;
    __syncthreads();
    if (warp == 0) {
        const float tot = rsum(lane < kPreWarps ? sm[lane] : 0.0F);
        if (lane == 0)
            sm[0] = rsqrtf((tot / as<float>(kModW)) + eps);
    }
    __syncthreads();
    const float inv = sm[0];
#pragma unroll
    for (i32t u = 0; u < 2; ++u) {
        const i32t col = tid + (u * kPreThr);
        const uint4 wv = wt8 != nullptr ? wt8[col] : uint4{};
        const auto* wb = reinterpret_cast<const bf16*>(&wv);
        const auto* cb = reinterpret_cast<const bf16*>(&colv[u]);
        uint4 ov{};
        auto* ob = reinterpret_cast<bf16*>(&ov);
#pragma unroll
        for (i32t k = 0; k < 8; ++k)
            ob[k] = __float2bfloat16(__bfloat162float(cb[k]) * inv *
                                     (wt8 != nullptr ? __bfloat162float(wb[k]) : 1.0F));
        o8[col] = ov;
    }
}
template <MixOp op>
cudaError_t apply(const void* in, const void* res, const float* c, void* out, i32t rows, i32t w,
                  i32t st, cudaStream_t s) {
    if (rows == 0)
        return cudaSuccess;
    constexpr bool post = op == MixOp::post || op == MixOp::standalone_post;
    if (rows < 0 || w <= 0 || out == nullptr || (op != MixOp::expand && res == nullptr) ||
        (op == MixOp::mean && st < w) || ((post || op == MixOp::expand) && in == nullptr) ||
        ((op == MixOp::pre || post) && c == nullptr))
        return cudaErrorInvalidValue;
    const i64t n = i64(rows) * w;
    const ApplyA args{as<const bf16*>(in), as<const bf16*>(res), c, as<bf16*>(out), n, w, st};
    const bool need_in = post || op == MixOp::expand;
    const bool aln = (reinterpret_cast<uintptr_t>(out) & 15U) == 0U &&
                     (op == MixOp::expand || (reinterpret_cast<uintptr_t>(res) & 15U) == 0U) &&
                     (!need_in || (reinterpret_cast<uintptr_t>(in) & 15U) == 0U);
    if (w % 8 == 0 && (op != MixOp::mean || st % 8 == 0) && aln)
        apply_vec8_k<op><<<grid_for(n / 8), kT, 0, s>>>(args);
    else
        apply_k<op><<<grid_for(n), kT, 0, s>>>(args);
    return cudaGetLastError();
}
}
cudaError_t embedding(const void* t, i32t v, i32t w, const i32t* tok, void* out, i32t n,
                      cudaStream_t s) {
    if (n == 0)
        return cudaSuccess;
    if (n < 0 || w <= 0 || v <= 0 || t == nullptr || tok == nullptr || out == nullptr)
        return cudaErrorInvalidValue;
    gather_k<<<grid_for(i64(n) * w), kT, 0, s>>>(as<const bf16*>(t), n, tok, w, as<bf16*>(out), v);
    return cudaGetLastError();
}
cudaError_t gather_rows(const void* in, const i32t* idx, void* out, i32t n, i32t w,
                        cudaStream_t s) {
    return embedding(in, INT32_MAX, w, idx, out, n, s);
}
cudaError_t rms_norm(const void* in, const void* wt, void* out, i32t n, i32t w, float eps,
                     cudaStream_t s) {
    return norm_rows(as<const bf16*>(in), wt, out, n, w, eps, s);
}
cudaError_t rms_norm_fp32(const float* in, const void* wt, void* out, i32t n, i32t w, float eps,
                          cudaStream_t s) {
    return norm_rows(in, wt, out, n, w, eps, s);
}
cudaError_t rope(void* in, const float* fq, const i32t* pos, i32t r, i32t h, i32t w, i32t rw,
                 bool inv, cudaStream_t s) {
    if (r == 0 || rw == 0)
        return cudaSuccess;
    if (r < 0 || h <= 0 || rw < 0 || rw % 2 != 0 || rw > w || in == nullptr || fq == nullptr ||
        pos == nullptr || i64(r) * h > INT64_MAX / w)
        return cudaErrorInvalidValue;
    const auto n = i64(r) * h * (rw / 2);
    rope_k<<<grid_for(n), kT, 0, s>>>({as<bf16*>(in), fq, pos, n, h, w, rw, inv});
    return cudaGetLastError();
}
cudaError_t dspark_tokens(const i32t* anc, i32t noise, i32t* out, i32t r, i32t bs, cudaStream_t s) {
    if (r == 0)
        return cudaSuccess;
    if (r < 0 || bs <= 0 || noise < 0 || anc == nullptr || out == nullptr)
        return cudaErrorInvalidValue;
    const i64t n = i64(r) * bs;
    dspark_tok_k<<<grid_for(n), kT, 0, s>>>({anc, out, n, bs, noise});
    return cudaGetLastError();
}
cudaError_t pack(const void* in, const i64t* sl, u8* out, i32t n, CacheFormat fmt, cudaStream_t s) {
    if (n == 0)
        return cudaSuccess;
    if (n < 0 || in == nullptr || out == nullptr)
        return cudaErrorInvalidValue;
    const auto* v = as<const bf16*>(in);
    if (fmt == CacheFormat::swa_mxfp8)
        pack_k<CacheFormat::swa_mxfp8><<<n, head_width, 0, s>>>(v, nullptr, nullptr, sl, out);
    else if (fmt == CacheFormat::index_mxfp4)
        pack_k<CacheFormat::index_mxfp4><<<n, index_width, 0, s>>>(v, nullptr, nullptr, sl, out);
    else if (fmt == CacheFormat::index_mxfp4_page64)
        pack_k<CacheFormat::index_mxfp4, true>
            <<<n, index_width, 0, s>>>(v, nullptr, nullptr, sl, out);
    else
        return cudaErrorInvalidValue;
    return cudaGetLastError();
}
cudaError_t pack_global_nvfp4(const void* in, const float* fq, const i32t* pos, const i64t* sl,
                              u8* out, i32t n, cudaStream_t s) {
    if (n == 0)
        return cudaSuccess;
    if (n < 0 || in == nullptr || fq == nullptr || pos == nullptr || out == nullptr)
        return cudaErrorInvalidValue;
    pack_k<CacheFormat::global_nvfp4>
        <<<n, head_width, 0, s>>>(as<const bf16*>(in), fq, pos, sl, out);
    return cudaGetLastError();
}
cudaError_t copy_cache_rows(const void* src, const i32t* sr, const i64t* dr, void* dst, i32t n,
                            i32t rb, cudaStream_t s) {
    if (n == 0)
        return cudaSuccess;
    if (n < 0 || src == nullptr || dst == nullptr || rb <= 0 || rb % 4 != 0 ||
        (reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) % 4 != 0)
        return cudaErrorInvalidValue;
    copy_rows_k<<<n, kT, 0, s>>>(as<const u32*>(src), sr, dr, as<u32*>(dst), rb / 4);
    return cudaGetLastError();
}
cudaError_t copy_cache_rows_layers(const void* src, const i32t* sr, const i64t* dr, void* dst,
                                   i32t n, i32t rb, i32t layers, i64t src_layer_bytes,
                                   i64t dst_layer_bytes, cudaStream_t s) {
    if (n == 0 || layers == 0)
        return cudaSuccess;
    if (n < 0 || layers < 0 || src == nullptr || dst == nullptr || rb <= 0 || rb % 4 != 0 ||
        src_layer_bytes < 0 || src_layer_bytes % 4 != 0 || dst_layer_bytes < 0 ||
        dst_layer_bytes % 4 != 0 ||
        (reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) % 4 != 0)
        return cudaErrorInvalidValue;
    copy_rows_layers_k<<<dim3(n, layers), kT, 0, s>>>(
        as<const u32*>(src), sr, dr, as<u32*>(dst), rb / 4,
        LayerStrides{src_layer_bytes / 4, dst_layer_bytes / 4});
    return cudaGetLastError();
}
cudaError_t compress_pairs(const float* p, const float* g, const float* sv, const float* svg,
                           const PairEmission* em, const void* nm, void* lat, i32t n, float eps,
                           cudaStream_t s) {
    if (n == 0)
        return cudaSuccess;
    if (n < 0 || p == nullptr || g == nullptr || em == nullptr || lat == nullptr || !(eps > 0.0F) ||
        ((sv == nullptr) != (svg == nullptr)))
        return cudaErrorInvalidValue;
    compress_k<<<n, kT, 0, s>>>({p, g, sv, svg, em, as<const bf16*>(nm), as<bf16*>(lat), eps});
    return cudaGetLastError();
}
cudaError_t mhc_expand(const void* in, void* res, float* pre, i32t n, i32t w, cudaStream_t s) {
    const auto st = apply<MixOp::expand>(in, nullptr, nullptr, res, n, w, w, s);
    if (st != cudaSuccess || n == 0 || pre == nullptr)
        return st;
    init_coeff_k<<<grid_for(i64(n) * hc_coefficients), kT, 0, s>>>(pre, n);
    return cudaGetLastError();
}
cudaError_t mhc_mix(const void* res, const float* pr, const float* sc, const float* bs, float* c,
                    i32t n, i32t w, float ne, float me, i32t it, cudaStream_t s, MhcPrecision m) {
    if (n == 0)
        return cudaSuccess;
    if (n < 0 || w != kModW || res == nullptr || pr == nullptr || sc == nullptr || bs == nullptr ||
        c == nullptr || !(ne > 0.0F) || !(me >= 0.0F) || it <= 0)
        return cudaErrorInvalidValue;
    const MixP cfg{pr, sc, bs, ne, me, it};
    const auto* in = as<const bf16*>(res);
    if (m == MhcPrecision::tf32)
        return n <= 6 ? proj_mix<1, true>(in, cfg, c, n, s) : proj_mix<8, true>(in, cfg, c, n, s);
    return n <= 6 ? proj_mix<1, false>(in, cfg, c, n, s) : proj_mix<8, false>(in, cfg, c, n, s);
}
cudaError_t mhc_pre(const void* res, const float* c, void* out, i32t n, i32t w, cudaStream_t s) {
    return apply<MixOp::pre>(nullptr, res, c, out, n, w, w, s);
}
cudaError_t mhc_pre_rms_norm(const void* res, const float* c, const void* wt, void* out, i32t n,
                             i32t w, float eps, cudaStream_t s) {
    if (n == 0)
        return cudaSuccess;
    if (n < 0 || w <= 0 || !(eps > 0.0F) || res == nullptr || c == nullptr || out == nullptr)
        return cudaErrorInvalidValue;
    const bool aln = ((reinterpret_cast<uintptr_t>(res) | reinterpret_cast<uintptr_t>(out) |
                       reinterpret_cast<uintptr_t>(wt)) &
                      15U) == 0U;
    if (w == kModW && aln) {
        mhc_pre_rms_vec8_k<<<n, 320, 0, s>>>(as<const uint4*>(res), c, as<const uint4*>(wt),
                                             as<uint4*>(out), eps);
        return cudaGetLastError();
    }
    const auto st = mhc_pre(res, c, out, n, w, s);
    return st != cudaSuccess ? st : rms_norm(out, wt, out, n, w, eps, s);
}
cudaError_t mhc_post(const void* in, const void* res, const float* c, void* out, i32t n, i32t w,
                     cudaStream_t s, bool solo) {
    return solo ? apply<MixOp::standalone_post>(in, res, c, out, n, w, w, s)
                : apply<MixOp::post>(in, res, c, out, n, w, w, s);
}
namespace {
__global__ void gather_vocab_shards_k(VocabShards shards, uint4* out, i32t u4_shard) {
    const i32t row = as<i32t>(blockIdx.y);
    const i32t total = u4_shard * shards.num_shards;
    const i32t idx = as<i32t>((blockIdx.x * kT) + threadIdx.x);
    if (idx >= total)
        return;
    const i32t r = idx / u4_shard;
    const i32t col = idx % u4_shard;
    const auto* src = as<const uint4*>(shards.ptr[r]);
    out[(i64(row) * total) + idx] = src[(i64(row) * u4_shard) + col];
}
}
cudaError_t gather_vocab_shards(VocabShards shards, void* out, i32t rows, i32t shard_bytes,
                                cudaStream_t s) {
    if (rows == 0)
        return cudaSuccess;
    if (rows < 0 || shard_bytes <= 0 || shard_bytes % 16 != 0 || out == nullptr ||
        shards.num_shards <= 0 || shards.num_shards > dep_ranks)
        return cudaErrorInvalidValue;
    for (i32t i = 0; i < shards.num_shards; ++i)
        if (shards.ptr[i] == nullptr)
            return cudaErrorInvalidValue;
    const i32t u4_shard = shard_bytes / 16;
    const i32t total = u4_shard * shards.num_shards;
    gather_vocab_shards_k<<<dim3((total + kT - 1) / kT, rows), kT, 0, s>>>(shards, as<uint4*>(out),
                                                                           u4_shard);
    return cudaGetLastError();
}
cudaError_t mhc_mean(const void* res, void* out, i32t n, i32t w, i32t st, cudaStream_t s) {
    return apply<MixOp::mean>(nullptr, res, nullptr, out, n, w, st, s);
}
}
