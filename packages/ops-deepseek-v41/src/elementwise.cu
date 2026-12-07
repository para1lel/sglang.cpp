#include "sglang/ops/deepseek_v41.h"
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
template <class T> __host__ __device__ constexpr i32t i32(T v) {
    return static_cast<i32t>(v);
}
template <class T> __host__ __device__ constexpr i64t i64(T v) {
    return static_cast<i64t>(v);
}
__device__ i64t gid() {
    return (i64(blockIdx.x) * blockDim.x) + threadIdx.x;
}
__device__ i64t gstep() {
    return i64(gridDim.x) * blockDim.x;
}
constexpr i32t kT = 256, kW = 32, kPost = hc_streams, kComb = 2 * hc_streams;
constexpr i32t kModW = 5120, kModSz = hc_streams * kModW;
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
            sm[0] = rsqrtf((sum / static_cast<float>(w)) + eps);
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
        const auto v = static_cast<float>(vals[base + i]);
        sum = fmaf(v, v, sum);
    }
    const float inv = block_rms(sum, w, eps, sm);
    for (auto i = i32(threadIdx.x); i < w; i += kT)
        out[base + i] = __float2bfloat16(static_cast<float>(vals[base + i]) * inv *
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
        sincosf(static_cast<float>(a.pos[tok]) * a.freq[p], &s, &c);
        const float x = __bfloat162float(a.in[off]);
        const float y = __bfloat162float(a.in[off + 1]);
        s = a.inv ? -s : s;
        a.in[off] = __float2bfloat16((x * c) - (y * s));
        a.in[off + 1] = __float2bfloat16((x * s) + (y * c));
    }
}
__global__ void dspark_tok_k(DsparkS s) {
    for (i64t i = gid(); i < s.n; i += gstep())
        s.out[i] = i % s.bs == 0 ? s.anc[i / s.bs] : s.noise;
}
template <typename T>
cudaError_t norm_rows(const T* in, const void* wt, void* out, i32t rows, i32t w, float eps,
                      cudaStream_t s) {
    if (rows == 0)
        return cudaSuccess;
    if (rows < 0 || w <= 0 || !(eps > 0.0F) || in == nullptr || out == nullptr)
        return cudaErrorInvalidValue;
    rms_k<<<rows, kT, 0, s>>>(in, static_cast<const bf16*>(wt), static_cast<bf16*>(out), w, eps);
    return cudaGetLastError();
}
template <CacheFormat fmt> __device__ float pack_scale(float mx, u8& sb) {
    if constexpr (fmt == CacheFormat::global_nvfp4) {
        const auto q = __nv_fp8_e4m3(fminf(fmaxf(mx * (1.0F / 6.0F), 0x1p-9F), 448.0F));
        sb = q.__x;
        return static_cast<float>(q);
    }
    constexpr bool fp8 = fmt == CacheFormat::swa_mxfp8;
    constexpr float flr = fp8 ? 1.e-4F : 6.0F * 0x1p-126F;
    constexpr float inv = fp8 ? 1.0F / 448.0F : 1.0F / 6.0F;
    sb = (__float_as_uint(fmaxf(mx, flr) * inv) + 0x007fffffU) >> 23;
    return __uint_as_float(static_cast<u32>(sb) << 23);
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
            sincosf(static_cast<float>(pos[row]) * freq[(col - (head_width - 64)) / 2], &s, &c);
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
        const u32 oth = __shfl_xor_sync(0xffffffffU, static_cast<u32>(cd), 1);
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
        pooled[i] = __fadd_rn(__fmul_rn(ea * inv, l[c]), __fmul_rn(eb * inv, r[c]));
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
    const auto* in = res + (i64(tok) * kModSz);
    const auto* pr = wt + (i64(blockIdx.y) * kModSz);
    float dot = 0.0F;
#pragma unroll 16
    for (i32t c = lane; c < kModSz; c += kW) {
        const float w =
            tf32 ? __uint_as_float((__float_as_uint(pr[c]) + 0x1000U) & 0xffffe000U) : pr[c];
        dot = fmaf(__bfloat162float(in[c]), w, dot);
    }
    dot = rsum(dot);
    if (lane == 0)
        coeff[(i64(tok) * hc_coefficients) + blockIdx.y] = dot;
}
__global__ void fin_mix_k(const bf16* res, MixP p, float* coeff) {
    __shared__ float sm[kT / kW];
    const auto* in = res + (i64(blockIdx.x) * kModSz);
    const auto t = i32(threadIdx.x);
    float sum = 0.0F;
#pragma unroll 8
    for (i32t c = t; c < kModSz; c += kT) {
        const float v = __bfloat162float(in[c]);
        sum = fmaf(v, v, sum);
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
    const auto st = cudaGetLastError();
    if (st != cudaSuccess)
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
template <MixOp op> __global__ void apply_k(ApplyA a) {
    for (i64t i = gid(); i < a.n; i += gstep()) {
        const i64t row = i / a.w;
        const i64t col = i % a.w;
        const i64t base = (row * hc_streams * a.w) + col;
        if constexpr (op == MixOp::expand) {
            for (i32t s = 0; s < hc_streams; ++s)
                a.out[base + (i64(s) * a.w)] = a.in[i];
            continue;
        }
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
__global__ void init_coeff_k(float* coeff, i32t rows) {
    const i64t n = i64(rows) * hc_coefficients;
    for (i64t i = gid(); i < n; i += gstep())
        coeff[i] = i % hc_coefficients == 0 ? 1.0F : 0.0F;
}
template <MixOp op>
cudaError_t apply(const void* in, const void* res, const float* coeff, void* out, i32t rows, i32t w,
                  i32t stride, cudaStream_t s) {
    if (rows == 0)
        return cudaSuccess;
    constexpr bool post = op == MixOp::post || op == MixOp::standalone_post;
    if (rows < 0 || w <= 0 || out == nullptr || (op != MixOp::expand && res == nullptr) ||
        (op == MixOp::mean && stride < w) || ((post || op == MixOp::expand) && in == nullptr) ||
        ((op == MixOp::pre || post) && coeff == nullptr))
        return cudaErrorInvalidValue;
    const i64t n = i64(rows) * w;
    const auto* ip = static_cast<const bf16*>(in);
    const auto* rp = static_cast<const bf16*>(res);
    auto* dp = static_cast<bf16*>(out);
    apply_k<op><<<grid_for(n), kT, 0, s>>>(ApplyA{ip, rp, coeff, dp, n, w, stride});
    return cudaGetLastError();
}
}
cudaError_t embedding(const void* table, int32_t vocabulary, int32_t width, const int32_t* tokens,
                      void* output, int32_t rows, cudaStream_t stream) {
    if (rows == 0)
        return cudaSuccess;
    if (rows < 0 || width <= 0 || vocabulary <= 0 || table == nullptr || tokens == nullptr ||
        output == nullptr)
        return cudaErrorInvalidValue;
    gather_k<<<grid_for(i64(rows) * width), kT, 0, stream>>>(
        static_cast<const bf16*>(table), rows, tokens, width, static_cast<bf16*>(output),
        vocabulary);
    return cudaGetLastError();
}
cudaError_t gather_rows(const void* input, const int32_t* indices, void* output, int32_t rows,
                        int32_t width, cudaStream_t stream) {
    return embedding(input, INT32_MAX, width, indices, output, rows, stream);
}
cudaError_t rms_norm(const void* input, const void* weight, void* output, int32_t rows,
                     int32_t width, float epsilon, cudaStream_t stream) {
    return norm_rows(static_cast<const bf16*>(input), weight, output, rows, width, epsilon, stream);
}
cudaError_t rms_norm_fp32(const float* input, const void* weight, void* output, int32_t rows,
                          int32_t width, float epsilon, cudaStream_t stream) {
    return norm_rows(input, weight, output, rows, width, epsilon, stream);
}
cudaError_t rope(void* input, const float* frequencies, const int32_t* positions, int32_t rows,
                 int32_t heads, int32_t width, int32_t rotary_width, bool inverse,
                 cudaStream_t stream) {
    if (rows == 0 || rotary_width == 0)
        return cudaSuccess;
    if (rows < 0 || heads <= 0 || rotary_width < 0 || rotary_width % 2 != 0 ||
        rotary_width > width || input == nullptr || frequencies == nullptr ||
        positions == nullptr || i64(rows) * heads > INT64_MAX / width)
        return cudaErrorInvalidValue;
    const auto n = i64(rows) * heads * (rotary_width / 2);
    auto* inp = static_cast<bf16*>(input);
    const RopeA a{inp, frequencies, positions, n, heads, width, rotary_width, inverse};
    rope_k<<<grid_for(n), kT, 0, stream>>>(a);
    return cudaGetLastError();
}
cudaError_t dspark_tokens(const int32_t* anchors, int32_t noise_token, int32_t* output,
                          int32_t rows, int32_t block_size, cudaStream_t stream) {
    if (rows == 0)
        return cudaSuccess;
    if (rows < 0 || block_size <= 0 || noise_token < 0 || anchors == nullptr || output == nullptr)
        return cudaErrorInvalidValue;
    const int64_t n = i64(rows) * block_size;
    dspark_tok_k<<<grid_for(n), kT, 0, stream>>>({anchors, output, n, block_size, noise_token});
    return cudaGetLastError();
}
cudaError_t pack(const void* input, const int64_t* slots, uint8_t* output, int32_t rows,
                 CacheFormat format, cudaStream_t stream) {
    if (rows == 0)
        return cudaSuccess;
    if (rows < 0 || input == nullptr || output == nullptr)
        return cudaErrorInvalidValue;
    const auto* v = static_cast<const bf16*>(input);
    if (format == CacheFormat::swa_mxfp8)
        pack_k<CacheFormat::swa_mxfp8>
            <<<rows, head_width, 0, stream>>>(v, nullptr, nullptr, slots, output);
    else if (format == CacheFormat::index_mxfp4)
        pack_k<CacheFormat::index_mxfp4>
            <<<rows, index_width, 0, stream>>>(v, nullptr, nullptr, slots, output);
    else if (format == CacheFormat::index_mxfp4_page64)
        pack_k<CacheFormat::index_mxfp4, true>
            <<<rows, index_width, 0, stream>>>(v, nullptr, nullptr, slots, output);
    else
        return cudaErrorInvalidValue;
    return cudaGetLastError();
}
cudaError_t pack_global_nvfp4(const void* normalized, const float* frequencies,
                              const int32_t* positions, const int64_t* slots, uint8_t* output,
                              int32_t rows, cudaStream_t stream) {
    if (rows == 0)
        return cudaSuccess;
    if (rows < 0 || normalized == nullptr || frequencies == nullptr || positions == nullptr ||
        output == nullptr)
        return cudaErrorInvalidValue;
    pack_k<CacheFormat::global_nvfp4><<<rows, head_width, 0, stream>>>(
        static_cast<const bf16*>(normalized), frequencies, positions, slots, output);
    return cudaGetLastError();
}
cudaError_t copy_cache_rows(const void* source, const int32_t* source_rows,
                            const int64_t* destination_rows, void* destination, int32_t rows,
                            int32_t row_bytes, cudaStream_t stream) {
    if (rows == 0)
        return cudaSuccess;
    if (rows < 0 || source == nullptr || destination == nullptr || row_bytes <= 0 ||
        row_bytes % 4 != 0 ||
        (reinterpret_cast<uintptr_t>(source) | reinterpret_cast<uintptr_t>(destination)) % 4 != 0)
        return cudaErrorInvalidValue;
    copy_rows_k<<<rows, kT, 0, stream>>>(static_cast<const uint32_t*>(source), source_rows,
                                         destination_rows, static_cast<uint32_t*>(destination),
                                         row_bytes / 4);
    return cudaGetLastError();
}
cudaError_t compress_pairs(const float* projected, const float* gates, const float* saved,
                           const float* saved_gates, const PairEmission* emissions,
                           const void* norm, void* latent, int32_t rows, float epsilon,
                           cudaStream_t stream) {
    if (rows == 0)
        return cudaSuccess;
    if (rows < 0 || projected == nullptr || gates == nullptr || emissions == nullptr ||
        latent == nullptr || !(epsilon > 0.0F) || ((saved == nullptr) != (saved_gates == nullptr)))
        return cudaErrorInvalidValue;
    const auto* np = static_cast<const bf16*>(norm);
    auto* lp = static_cast<bf16*>(latent);
    const CompA a{projected, gates, saved, saved_gates, emissions, np, lp, epsilon};
    compress_k<<<rows, kT, 0, stream>>>(a);
    return cudaGetLastError();
}
cudaError_t mhc_expand(const void* input, void* residual, float* initial_pre, int32_t rows,
                       int32_t width, cudaStream_t stream) {
    const auto st =
        apply<MixOp::expand>(input, nullptr, nullptr, residual, rows, width, width, stream);
    if (st != cudaSuccess || rows == 0 || initial_pre == nullptr)
        return st;
    init_coeff_k<<<grid_for(i64(rows) * hc_coefficients), kT, 0, stream>>>(initial_pre, rows);
    return cudaGetLastError();
}
cudaError_t mhc_mix(const void* residual, const float* projection, const float* scale,
                    const float* base, float* coefficients, int32_t rows, int32_t width,
                    float norm_epsilon, float mix_epsilon, int32_t iterations, cudaStream_t stream,
                    MhcPrecision precision) {
    if (rows == 0)
        return cudaSuccess;
    if (rows < 0 || width != kModW || residual == nullptr || projection == nullptr ||
        scale == nullptr || base == nullptr || coefficients == nullptr || !(norm_epsilon > 0.0F) ||
        !(mix_epsilon >= 0.0F) || iterations <= 0)
        return cudaErrorInvalidValue;
    const MixP cfg{projection, scale, base, norm_epsilon, mix_epsilon, iterations};
    const auto* in = static_cast<const bf16*>(residual);
    if (precision == MhcPrecision::tf32)
        return rows <= 6 ? proj_mix<1, true>(in, cfg, coefficients, rows, stream)
                         : proj_mix<8, true>(in, cfg, coefficients, rows, stream);
    return rows <= 6 ? proj_mix<1, false>(in, cfg, coefficients, rows, stream)
                     : proj_mix<8, false>(in, cfg, coefficients, rows, stream);
}
cudaError_t mhc_pre(const void* residual, const float* coefficients, void* output, int32_t rows,
                    int32_t width, cudaStream_t stream) {
    return apply<MixOp::pre>(nullptr, residual, coefficients, output, rows, width, width, stream);
}
cudaError_t mhc_post(const void* input, const void* residual, const float* coefficients,
                     void* output, int32_t rows, int32_t width, cudaStream_t stream) {
    return apply<MixOp::post>(input, residual, coefficients, output, rows, width, width, stream);
}
cudaError_t mhc_post_standalone(const void* input, const void* residual, const float* coefficients,
                                void* output, int32_t rows, int32_t width, cudaStream_t stream) {
    return apply<MixOp::standalone_post>(input, residual, coefficients, output, rows, width, width,
                                         stream);
}
cudaError_t mhc_mean(const void* residual, void* output, int32_t rows, int32_t width,
                     int32_t output_stride, cudaStream_t stream) {
    return apply<MixOp::mean>(nullptr, residual, nullptr, output, rows, width, output_stride,
                              stream);
}
}
