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
template <class T> __host__ __device__ constexpr int32_t i32(T v) {
    return static_cast<int32_t>(v);
}
template <class T> __host__ __device__ constexpr int64_t i64(T v) {
    return static_cast<int64_t>(v);
}
constexpr int32_t threads = 256;
constexpr int32_t warp_w = 32;
constexpr int32_t mix_warps = 8;
constexpr int32_t post_base = hc_streams;
constexpr int32_t comb_base = 2 * hc_streams;
constexpr int32_t model_w = 5120;
constexpr int32_t model_sz = hc_streams * model_w;
enum class MixOp { expand, pre, post, standalone_post, mean };
struct RopeArgs {
    bf16* in;
    const float* freq;
    const int32_t* pos;
    int64_t n;
    int32_t heads, w, rw;
    bool inv;
};
struct CompressArgs {
    const float *proj, *gates, *sv, *svg;
    const PairEmission* em;
    const bf16* norm;
    bf16* lat;
    float eps;
};
struct MixProj {
    const float *w, *scale, *base;
    float norm_eps, mix_eps;
    int32_t iters;
};
struct ApplyArgs {
    const bf16 *in, *res;
    const float* coeff;
    bf16* out;
    int64_t n;
    int32_t w, stride;
};
int32_t blocks_for(int64_t n) {
    return i32(n > i64(threads) * 65535 ? 65535 : ((n - 1) / threads) + 1);
}
__device__ float rsum(float v) {
    for (int32_t d = 16; d > 0; d /= 2)
        v += __shfl_down_sync(0xffffffffU, v, d);
    return v;
}
__device__ float sig(float v) {
    return 1.0F / (1.0F + expf(-v));
}
__device__ float block_rms(float sum, int32_t w, float eps, float* sm) {
    const int32_t lane = i32(threadIdx.x) % 32;
    const int32_t warp = i32(threadIdx.x) / 32;
    sum = rsum(sum);
    if (lane == 0)
        sm[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        sum = rsum(lane < threads / 32 ? sm[lane] : 0.0F);
        if (lane == 0)
            sm[0] = rsqrtf((sum / static_cast<float>(w)) + eps);
    }
    __syncthreads();
    return sm[0];
}
__global__ void gather_k(const bf16* in, int32_t rows, const int32_t* ids, int32_t w, bf16* out,
                         int32_t src_rows) {
    const int64_t n = i64(rows) * w;
    for (int64_t i = (i64(blockIdx.x) * blockDim.x) + threadIdx.x; i < n;
         i += i64(gridDim.x) * blockDim.x) {
        const int32_t r = ids[i / w];
        out[i] = r >= 0 && r < src_rows ? in[(i64(r) * w) + (i % w)] : __float2bfloat16(0.0F);
    }
}
template <typename T>
__global__ void rms_k(const T* vals, const bf16* wt, bf16* out, int32_t w, float eps) {
    __shared__ float sm[threads / 32];
    const int64_t base = i64(blockIdx.x) * w;
    float sum = 0.0F;
    for (auto i = i32(threadIdx.x); i < w; i += threads) {
        const auto v = static_cast<float>(vals[base + i]);
        sum = fmaf(v, v, sum);
    }
    const float inv = block_rms(sum, w, eps, sm);
    for (auto i = i32(threadIdx.x); i < w; i += threads) {
        const float g = wt == nullptr ? 1.0F : __bfloat162float(wt[i]);
        out[base + i] = __float2bfloat16(static_cast<float>(vals[base + i]) * inv * g);
    }
}
__global__ void rope_k(RopeArgs a) {
    const int32_t pairs = a.rw / 2;
    for (int64_t i = (i64(blockIdx.x) * blockDim.x) + threadIdx.x; i < a.n;
         i += i64(gridDim.x) * blockDim.x) {
        const int64_t pair = i % pairs;
        const int64_t row = i / pairs / a.heads;
        const int64_t off = ((i / pairs) * a.w) + a.w - a.rw + (pair * 2);
        float s = NAN;
        float c = NAN;
        sincosf(static_cast<float>(a.pos[row]) * a.freq[pair], &s, &c);
        const float x = __bfloat162float(a.in[off]);
        const float y = __bfloat162float(a.in[off + 1]);
        s = a.inv ? -s : s;
        a.in[off] = __float2bfloat16((x * c) - (y * s));
        a.in[off + 1] = __float2bfloat16((x * s) + (y * c));
    }
}
__global__ void dspark_tok_k(const int32_t* anc, int32_t noise, int32_t* out, int64_t n,
                             const int32_t* unused_tag, int32_t bs) {
    (void)unused_tag;
    for (int64_t i = (i64(blockIdx.x) * blockDim.x) + threadIdx.x; i < n;
         i += i64(gridDim.x) * blockDim.x)
        out[i] = i % bs == 0 ? anc[i / bs] : noise;
}
template <typename T>
cudaError_t norm_rows(const T* in, const void* wt, void* out, int32_t rows, int32_t w, float eps,
                      cudaStream_t s) {
    if (rows == 0)
        return cudaSuccess;
    if (rows < 0 || w <= 0 || !(eps > 0.0F) || in == nullptr || out == nullptr)
        return cudaErrorInvalidValue;
    rms_k<<<rows, threads, 0, s>>>(in, static_cast<const bf16*>(wt), static_cast<bf16*>(out), w,
                                   eps);
    return cudaGetLastError();
}
template <CacheFormat fmt>
__device__ void pack_val(uint8_t* vals, int32_t col, uint8_t* scales, float v) {
    constexpr bool fp8 = fmt == CacheFormat::swa_mxfp8;
    constexpr bool nvfp4 = fmt == CacheFormat::global_nvfp4;
    constexpr int32_t grp = nvfp4 ? 16 : 32;
    float mx = fabsf(v);
    for (int32_t d = grp / 2; d > 0; d /= 2)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffU, mx, d));
    uint8_t sb = 0;
    float sc = NAN;
    if constexpr (nvfp4) {
        const auto q = __nv_fp8_e4m3(fminf(fmaxf(mx * (1.0F / 6.0F), 0x1p-9F), 448.0F));
        sb = q.__x;
        sc = static_cast<float>(q);
    } else {
        constexpr float flr = fp8 ? 1.e-4F : 6.0F * 0x1p-126F;
        constexpr float inv = fp8 ? (1.0F / 448.0F) : (1.0F / 6.0F);
        sb = (__float_as_uint(fmaxf(mx, flr) * inv) + 0x007fffffU) >> 23;
        sc = __uint_as_float(static_cast<uint32_t>(sb) << 23);
    }
    if (col % grp == 0)
        scales[col / grp] = sb;
    if constexpr (fp8) {
        vals[col] = __nv_fp8_e4m3(v / sc).__x;
    } else {
        const uint8_t code =
            __nv_cvt_float_to_fp4(nvfp4 ? __fdiv_rn(v, sc) : v / sc, __NV_E2M1, cudaRoundNearest);
        const uint32_t oth = __shfl_xor_sync(0xffffffffU, static_cast<uint32_t>(code), 1);
        if (col % 2 == 0)
            vals[col / 2] = code | (oth << 4);
    }
}
template <CacheFormat fmt, bool paged = false>
__global__ void pack_k(const bf16* in, const int64_t* slots, uint8_t* out) {
    constexpr int32_t w = fmt == CacheFormat::index_mxfp4 ? index_width : head_width;
    constexpr int32_t vb = fmt == CacheFormat::swa_mxfp8 ? w : w / 2;
    constexpr int32_t bytes = vb + (w / 32);
    const int64_t row = blockIdx.x;
    const int64_t slot = slots != nullptr ? slots[row] : row;
    if (slot < 0)
        return;
    const auto col = i32(threadIdx.x);
    auto* vals = out + (slot * bytes);
    auto* sc = vals + vb;
    if constexpr (paged) {
        const auto rel = slot % index_subpage_rows;
        auto* sub = out + ((slot - rel) * bytes);
        vals = sub + (rel * vb);
        sc = sub + (index_subpage_rows * int64_t{vb}) + (rel * (w / 32));
    }
    pack_val<fmt>(vals, col, sc, __bfloat162float(in[(row * w) + col]));
}
__global__ void pack_global_k(const bf16* norm, const float* freq, const int32_t* pos,
                              const int64_t* slots, uint8_t* out) {
    constexpr int32_t rf = head_width - 64;
    const int64_t row = blockIdx.x;
    const int64_t slot = slots != nullptr ? slots[row] : row;
    if (slot < 0)
        return;
    const auto col = i32(threadIdx.x);
    const float v = __bfloat162float(norm[(row * head_width) + col]);
    float rot = v;
    if (col >= rf) {
        const float oth = __shfl_xor_sync(0xffffffffU, v, 1);
        float s = NAN;
        float c = NAN;
        sincosf(static_cast<float>(pos[row]) * freq[(col - rf) / 2], &s, &c);
        rot = (v * c) + (oth * (col % 2 == 0 ? -s : s));
    }
    auto* rec = out + (slot * global_row_bytes);
    pack_val<CacheFormat::global_nvfp4>(rec, col, rec + (head_width / 2), rot);
}
__global__ void copy_rows_k(const uint32_t* src, const int32_t* sr, const int64_t* dr,
                            uint32_t* dst, int32_t words) {
    const auto row = i32(blockIdx.x);
    const int32_t s = sr != nullptr ? sr[row] : row;
    const int64_t d = dr != nullptr ? dr[row] : row;
    if (s >= 0 && d >= 0)
        for (auto w = i32(threadIdx.x); w < words; w += threads)
            dst[(d * words) + w] = src[(i64(s) * words) + w];
}
__global__ void compress_k(CompressArgs a) {
    __shared__ float sm[threads / 32];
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
    float pooled[head_width / threads];
    float sum = 0.0F;
    for (int32_t i = 0; i < head_width / threads; ++i) {
        const int32_t c = (i * threads) + i32(threadIdx.x);
        const float m = fmaxf(lg[c], rg[c]);
        const float ea = __expf(lg[c] - m);
        const float eb = __expf(rg[c] - m);
        const float inv = __fdividef(1.0F, ea + eb);
        pooled[i] = __fadd_rn(__fmul_rn(ea * inv, l[c]), __fmul_rn(eb * inv, r[c]));
        sum = __fadd_rn(sum, __fmul_rn(pooled[i], pooled[i]));
    }
    const float inv = block_rms(sum, head_width, a.eps, sm);
    for (int32_t i = 0; i < head_width / threads; ++i) {
        const int32_t c = (i * threads) + i32(threadIdx.x);
        const float w = a.norm != nullptr ? __bfloat162float(a.norm[c]) : 1.0F;
        a.lat[(i64(blockIdx.x) * head_width) + c] = __float2bfloat16(pooled[i] * inv * w);
    }
}
template <bool cols> __device__ float comb_sum(float v, float seed) {
    const auto lane = i32(threadIdx.x);
    const int32_t first = cols ? lane % hc_streams : (lane / hc_streams) * hc_streams;
#pragma unroll
    for (int32_t i = 0; i < hc_streams; ++i)
        seed += __shfl_sync(0xffffffffU, v, first + (i * (cols ? hc_streams : 1)));
    return seed;
}
template <int32_t tpb, bool tf32>
__global__ void proj_mix_k(const bf16* res, const float* wt, float* coeff, int32_t rows) {
    const int32_t tok = (i32(blockIdx.x) * tpb) + (i32(threadIdx.x) / warp_w);
    if (tok >= rows)
        return;
    const int32_t lane = i32(threadIdx.x) % warp_w;
    const auto* in = res + (i64(tok) * model_sz);
    const auto* pr = wt + (i64(blockIdx.y) * model_sz);
    float dot = 0.0F;
#pragma unroll 16
    for (int32_t c = lane; c < model_sz; c += warp_w) {
        const float w =
            tf32 ? __uint_as_float((__float_as_uint(pr[c]) + 0x1000U) & 0xffffe000U) : pr[c];
        dot = fmaf(__bfloat162float(in[c]), w, dot);
    }
    dot = rsum(dot);
    if (lane == 0)
        coeff[(i64(tok) * hc_coefficients) + blockIdx.y] = dot;
}
__global__ void fin_mix_k(const bf16* res, MixProj p, float* coeff) {
    __shared__ float parts[mix_warps];
    const auto* in = res + (i64(blockIdx.x) * model_sz);
    const auto t = i32(threadIdx.x);
    float sum = 0.0F;
#pragma unroll 8
    for (int32_t c = t; c < model_sz; c += threads) {
        const float v = __bfloat162float(in[c]);
        sum = fmaf(v, v, sum);
    }
    sum = rsum(sum);
    if (t % warp_w == 0)
        parts[t / warp_w] = sum;
    __syncthreads();
    if (t >= warp_w)
        return;
    sum = 0.0F;
    for (const float q : parts)
        sum += q;
    auto* out = coeff + (i64(blockIdx.x) * hc_coefficients);
    const float fac = rsqrtf((sum / static_cast<float>(model_sz)) + p.norm_eps);
    const float eps = p.mix_eps;
    constexpr int32_t csz = hc_streams * hc_streams;
    const int32_t idx = t < csz ? t + comb_base : t - csz;
    const int32_t first = (t / hc_streams) * hc_streams;
    const float logit = t < hc_coefficients ? out[idx] * fac : 0.0F;
    const float comb = t < csz ? (logit * p.scale[2]) + p.base[idx] : 0.0F;
    float mx = -CUDART_INF_F;
#pragma unroll
    for (int32_t i = 0; i < hc_streams; ++i)
        mx = fmaxf(mx, __shfl_sync(0xffffffffU, comb, first + i));
    float val = (expf(comb - mx) / comb_sum<false>(expf(comb - mx), 0.0F)) + eps;
    val /= comb_sum<true>(val, eps);
    for (int32_t it = 1; it < p.iters; ++it) {
        val /= comb_sum<false>(val, eps);
        val /= comb_sum<true>(val, eps);
    }
    if (t < csz)
        out[idx] = val;
    else if (t < hc_coefficients)
        out[idx] = idx < post_base ? sig((logit * p.scale[0]) + p.base[idx]) + eps
                                   : 2.0F * sig((logit * p.scale[1]) + p.base[idx]);
}
template <int32_t tpb, bool tf32>
cudaError_t proj_mix(const bf16* in, MixProj p, float* coeff, int32_t rows, cudaStream_t s) {
    proj_mix_k<tpb, tf32><<<dim3(((rows - 1) / tpb) + 1, hc_coefficients), tpb * warp_w, 0, s>>>(
        in, p.w, coeff, rows);
    if (const auto st = cudaGetLastError(); st != cudaSuccess)
        return st;
    fin_mix_k<<<rows, threads, 0, s>>>(in, p, coeff);
    return cudaGetLastError();
}
template <bool solo>
__device__ void post_store(const ApplyArgs& a, int64_t i, const float* vals, int64_t base) {
    const auto* mix = a.coeff + ((i / a.w) * hc_coefficients);
    const float val = __bfloat162float(a.in[i]);
    for (int32_t d = 0; d < hc_streams; ++d) {
        float sum = solo
                        ? __fmaf_rn(mix[post_base + d], val, __fmul_rn(mix[comb_base + d], vals[0]))
                        : mix[post_base + d] * val;
        for (int32_t s = solo ? 1 : 0; s < hc_streams; ++s)
            sum = fmaf(mix[comb_base + (s * hc_streams) + d], vals[s], sum);
        a.out[base + (i64(d) * a.w)] = __float2bfloat16(sum);
    }
}
template <MixOp op> __global__ void apply_k(ApplyArgs a) {
    for (int64_t i = (i64(blockIdx.x) * blockDim.x) + threadIdx.x; i < a.n;
         i += i64(gridDim.x) * blockDim.x) {
        const int64_t row = i / a.w;
        const int64_t col = i % a.w;
        const int64_t base = (row * hc_streams * a.w) + col;
        if constexpr (op == MixOp::expand) {
            for (int32_t s = 0; s < hc_streams; ++s)
                a.out[base + (i64(s) * a.w)] = a.in[i];
        } else {
            float vals[hc_streams];
            for (int32_t s = 0; s < hc_streams; ++s)
                vals[s] = __bfloat162float(a.res[base + (i64(s) * a.w)]);
            if constexpr (op == MixOp::mean) {
                a.out[(row * a.stride) + col] =
                    __float2bfloat16((vals[0] + vals[1] + vals[2] + vals[3]) / hc_streams);
            } else if constexpr (op == MixOp::pre) {
                const auto* mix = a.coeff + (row * hc_coefficients);
                float sum = 0.0F;
                for (int32_t s = 0; s < hc_streams; ++s)
                    sum = fmaf(mix[s], vals[s], sum);
                a.out[i] = __float2bfloat16(sum);
            } else {
                post_store<op == MixOp::standalone_post>(a, i, vals, base);
            }
        }
    }
}
__global__ void init_coeff_k(float* coeff, int32_t rows) {
    const int64_t n = i64(rows) * hc_coefficients;
    for (int64_t i = (i64(blockIdx.x) * blockDim.x) + threadIdx.x; i < n;
         i += i64(gridDim.x) * blockDim.x)
        coeff[i] = i % hc_coefficients == 0 ? 1.0F : 0.0F;
}
template <MixOp op>
cudaError_t apply(const void* in, const void* res, const float* coeff, void* out, int32_t rows,
                  int32_t w, int32_t stride, cudaStream_t s) {
    if (rows == 0)
        return cudaSuccess;
    constexpr bool post = op == MixOp::post || op == MixOp::standalone_post;
    if (rows < 0 || w <= 0 || out == nullptr || (op != MixOp::expand && res == nullptr) ||
        (op == MixOp::mean && stride < w) || ((post || op == MixOp::expand) && in == nullptr) ||
        ((op == MixOp::pre || post) && coeff == nullptr))
        return cudaErrorInvalidValue;
    const int64_t n = i64(rows) * w;
    const ApplyArgs args{
        static_cast<const bf16*>(in),
        static_cast<const bf16*>(res),
        coeff,
        static_cast<bf16*>(out),
        n,
        w,
        stride,
    };
    apply_k<op><<<blocks_for(n), threads, 0, s>>>(args);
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
    gather_k<<<blocks_for(i64(rows) * width), threads, 0, stream>>>(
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
    rope_k<<<blocks_for(n), threads, 0, stream>>>({
        static_cast<bf16*>(input),
        frequencies,
        positions,
        n,
        heads,
        width,
        rotary_width,
        inverse,
    });
    return cudaGetLastError();
}
cudaError_t dspark_tokens(const int32_t* anchors, int32_t noise_token, int32_t* output,
                          int32_t rows, int32_t block_size, cudaStream_t stream) {
    if (rows == 0)
        return cudaSuccess;
    if (rows < 0 || block_size <= 0 || noise_token < 0 || anchors == nullptr || output == nullptr)
        return cudaErrorInvalidValue;
    const int64_t n = i64(rows) * block_size;
    dspark_tok_k<<<blocks_for(n), threads, 0, stream>>>(anchors, noise_token, output, n, nullptr,
                                                        block_size);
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
        pack_k<CacheFormat::swa_mxfp8><<<rows, head_width, 0, stream>>>(v, slots, output);
    else if (format == CacheFormat::index_mxfp4)
        pack_k<CacheFormat::index_mxfp4><<<rows, index_width, 0, stream>>>(v, slots, output);
    else if (format == CacheFormat::index_mxfp4_page64)
        pack_k<CacheFormat::index_mxfp4, true><<<rows, index_width, 0, stream>>>(v, slots, output);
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
    pack_global_k<<<rows, head_width, 0, stream>>>(static_cast<const bf16*>(normalized),
                                                   frequencies, positions, slots, output);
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
    copy_rows_k<<<rows, threads, 0, stream>>>(static_cast<const uint32_t*>(source), source_rows,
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
    compress_k<<<rows, threads, 0, stream>>>({
        projected,
        gates,
        saved,
        saved_gates,
        emissions,
        static_cast<const bf16*>(norm),
        static_cast<bf16*>(latent),
        epsilon,
    });
    return cudaGetLastError();
}
cudaError_t mhc_expand(const void* input, void* residual, float* initial_pre, int32_t rows,
                       int32_t width, cudaStream_t stream) {
    const auto st =
        apply<MixOp::expand>(input, nullptr, nullptr, residual, rows, width, width, stream);
    if (st != cudaSuccess || rows == 0 || initial_pre == nullptr)
        return st;
    init_coeff_k<<<blocks_for(i64(rows) * hc_coefficients), threads, 0, stream>>>(initial_pre,
                                                                                  rows);
    return cudaGetLastError();
}
cudaError_t mhc_mix(const void* residual, const float* projection, const float* scale,
                    const float* base, float* coefficients, int32_t rows, int32_t width,
                    float norm_epsilon, float mix_epsilon, int32_t iterations, cudaStream_t stream,
                    MhcPrecision precision) {
    if (rows == 0)
        return cudaSuccess;
    if (rows < 0 || width != model_w || residual == nullptr || projection == nullptr ||
        scale == nullptr || base == nullptr || coefficients == nullptr || !(norm_epsilon > 0.0F) ||
        !(mix_epsilon >= 0.0F) || iterations <= 0)
        return cudaErrorInvalidValue;
    const MixProj cfg{projection, scale, base, norm_epsilon, mix_epsilon, iterations};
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
