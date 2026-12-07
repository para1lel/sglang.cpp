#include "sglang/model_deepseek_v41/core.h"
#include "sglang/ops/deepseek_v41.h"
#include <atomic>
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <stdexcept>
#include <string>
namespace sglang::deepseek_v41 {
namespace {
constexpr int warp_size = 32, sinkhorn_iterations = 20, residual_width = hc_streams * hidden_width,
              shifted_slices = 16, shifted_slice = hidden_width / shifted_slices,
              shifted_warps = 10, shifted_steps = 8, shifted_tokens = 8,
              shifted_chunks = shifted_slice / 8, shifted_threads = shifted_warps * warp_size,
              shifted_parts = hc_coefficients + 2;
constexpr float mix_epsilon = 1e-6F;
__device__ uint32_t tf32(float v) {
    return (__float_as_uint(v) + 0x1000U) & 0xffffe000U;
}
__device__ uint32_t packed_pair(const __nv_bfloat16* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}
__device__ __forceinline__ float2 shifted_unpack(uint32_t packed) {
    float2 r;
    asm("cvt.f32.bf16 %0, %1;" : "=f"(r.x) : "h"(static_cast<uint16_t>(packed)));
    asm("cvt.f32.bf16 %0, %1;" : "=f"(r.y) : "h"(static_cast<uint16_t>(packed >> 16U)));
    return r;
}
__device__ __forceinline__ float2 post_pair(const __nv_bfloat16* p) {
    const auto* pair = reinterpret_cast<const __nv_bfloat162_raw*>(p);
    return make_float2(__bfloat162float(__ushort_as_bfloat16(pair->x)),
                       __bfloat162float(__ushort_as_bfloat16(pair->y)));
}
__device__ uint32_t packed_weight(const float* v, bool low) {
    const float a = __uint_as_float(tf32(v[0]));
    const float b = __uint_as_float(tf32(v[1]));
    const auto ha = __float2bfloat16_rn(a);
    const auto hb = __float2bfloat16_rn(b);
    const auto pa = low ? __float2bfloat16_rn(a - __bfloat162float(ha)) : ha;
    const auto pb = low ? __float2bfloat16_rn(b - __bfloat162float(hb)) : hb;
    return static_cast<uint32_t>(__bfloat16_as_ushort(pa)) |
           (static_cast<uint32_t>(__bfloat16_as_ushort(pb)) << 16U);
}
__device__ void shifted_mma(const uint32_t (&a)[4], const uint32_t (&b)[2], float (&acc)[4]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
struct ShiftedTilePosition {
    int row, slice, thread;
};
__device__ __forceinline__ void load_shifted_post(MhcPrenormBatch batch,
                                                  const __nv_bfloat16* branch, __nv_bfloat16* post,
                                                  ShiftedTilePosition pos, __nv_bfloat16* tile) {
    const int chunk_offset = pos.thread * 8;
    const int col = (pos.slice * shifted_slice) + chunk_offset;
    const auto* res = static_cast<const __nv_bfloat16*>(batch.residual) +
                      static_cast<ptrdiff_t>(pos.row * residual_width) + col;
    const auto* out = branch + static_cast<ptrdiff_t>(pos.row * hidden_width) + col;
    const auto* mix = batch.previous + static_cast<ptrdiff_t>(pos.row * hc_coefficients);
    auto* next = post + static_cast<ptrdiff_t>(pos.row * residual_width) + col;
#pragma unroll
    for (int pair = 0; pair < 8; pair += 2) {
        float2 vals[hc_streams];
#pragma unroll
        for (int src = 0; src < hc_streams; ++src)
            vals[src] = post_pair(res + static_cast<ptrdiff_t>(src * hidden_width) + pair);
        const auto bv = post_pair(out + pair);
#pragma unroll
        for (int dst = 0; dst < hc_streams; ++dst) {
            const float w = mix[hc_streams + dst];
            float x = w * bv.x;
            float y = w * bv.y;
#pragma unroll
            for (int src = 0; src < hc_streams; ++src) {
                const float c = mix[((2 + src) * hc_streams) + dst];
                x = __fmaf_rn(c, vals[src].x, x);
                y = __fmaf_rn(c, vals[src].y, y);
            }
            const auto r = __floats2bfloat162_rn(x, y);
            *reinterpret_cast<__nv_bfloat162*>(next + static_cast<ptrdiff_t>(dst * hidden_width) +
                                               pair) = r;
            *reinterpret_cast<__nv_bfloat162*>(tile + static_cast<ptrdiff_t>(dst * shifted_slice) +
                                               chunk_offset + pair) = r;
        }
    }
}
struct CollapseCtx {
    const float* pre;
    __nv_bfloat16* out_in;
    int chunk;
};
__device__ __forceinline__ void shifted_collapse(const __nv_bfloat16* tile_tok, CollapseCtx c,
                                                 float (&dst)[2]) {
    float res_sq[2]{};
    float col_sq[2]{};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float val = 0.F;
#pragma unroll
        for (int s = 0; s < hc_streams; ++s) {
            const float x = __bfloat162float(tile_tok[(s * shifted_slice) + (c.chunk * 8) + i]);
            res_sq[i % 2] = __fmaf_rn(x, x, res_sq[i % 2]);
            val = __fmaf_rn(c.pre[s], x, val);
        }
        const auto word = __float2bfloat16_rn(val);
        c.out_in[(c.chunk * 8) + i] = word;
        const float r = __bfloat162float(word);
        col_sq[i % 2] = __fmaf_rn(r, r, col_sq[i % 2]);
    }
    dst[0] = res_sq[0] + res_sq[1];
    dst[1] = col_sq[0] + col_sq[1];
}
template <bool fused_post>
__device__ __forceinline__ void
shifted_projection(MhcPrenormBatch batch, const float* weights, float* parts,
                   __nv_bfloat16* collapsed_input, int first, int slice,
                   const __nv_bfloat16* branch, __nv_bfloat16* post) {
    __shared__ alignas(16) __nv_bfloat16 tile[shifted_tokens][hc_streams * shifted_slice];
    __shared__ float sums[shifted_warps][hc_coefficients][shifted_tokens];
    __shared__ float sq[shifted_tokens][shifted_chunks][2];
    const int t = static_cast<int>(threadIdx.x);
    const int start = slice * shifted_slice;
    if constexpr (fused_post) {
        load_shifted_post(batch, branch, post,
                          {first + (t / shifted_chunks), slice, t % shifted_chunks},
                          tile[t / shifted_chunks]);
    } else {
        const auto* res = static_cast<const __nv_bfloat16*>(batch.residual);
        for (int i = t; i < shifted_tokens * hc_streams * shifted_chunks; i += shifted_threads) {
            const int tok = i / (hc_streams * shifted_chunks);
            const int word = (i % (hc_streams * shifted_chunks)) * 8;
            const auto* src =
                res + static_cast<ptrdiff_t>(min(first + tok, batch.rows - 1) * residual_width) +
                static_cast<ptrdiff_t>((word / shifted_slice) * hidden_width) + start +
                (word % shifted_slice);
            *reinterpret_cast<uint4*>(tile[tok] + word) = *reinterpret_cast<const uint4*>(src);
        }
    }
    __syncthreads();
    const int warp = t / warp_size;
    const int group = (t % warp_size) / 4;
    const int pair = t % 4;
    float acc[3][4]{};
#pragma unroll
    for (int step = 0; step < shifted_steps; ++step) {
        const int pos = (warp * 32) + ((step % 2) * 4) + (pair * 8);
        const int s = step / 2;
        const auto* v = tile[group] + static_cast<ptrdiff_t>(s * shifted_slice) + pos;
        const uint32_t b[]{packed_pair(v), packed_pair(v + 2)};
        const int k = (s * hidden_width) + start + pos;
#pragma unroll
        for (int blk = 0; blk < 3; ++blk) {
            const int r0 = (blk * 16) + group;
            const int r1 = r0 + 8;
            const auto* w0 =
                weights + static_cast<ptrdiff_t>((r0 % hc_coefficients) * residual_width) + k;
            const auto* w1 =
                weights + static_cast<ptrdiff_t>((r1 % hc_coefficients) * residual_width) + k;
            const uint32_t a[]{
                packed_weight(w0, r0 >= hc_coefficients),
                packed_weight(w1, r1 >= hc_coefficients),
                packed_weight(w0 + 2, r0 >= hc_coefficients),
                packed_weight(w1 + 2, r1 >= hc_coefficients),
            };
            shifted_mma(a, b, acc[blk]);
        }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int tok = (pair * 2) + j;
        sums[warp][group][tok] = acc[0][j] + acc[1][j + 2];
        sums[warp][group + 8][tok] = acc[0][j + 2] + acc[2][j];
        sums[warp][group + 16][tok] = acc[1][j] + acc[2][j + 2];
    }
    const int tok = t / shifted_chunks;
    const int chunk = t % shifted_chunks;
    const int row = first + tok;
    if (row < batch.rows)
        shifted_collapse(tile[tok],
                         CollapseCtx(batch.previous + static_cast<ptrdiff_t>(row * hc_coefficients),
                                     collapsed_input + static_cast<ptrdiff_t>(tok * shifted_slice),
                                     chunk),
                         sq[tok][chunk]);
    __syncthreads();
    const int out_row = first + (t / shifted_parts);
    const int idx = t % shifted_parts;
    if (t < shifted_tokens * shifted_parts && out_row < batch.rows) {
        const int r = t / shifted_parts;
        float val = 0.F;
        if (idx < hc_coefficients) {
#pragma unroll
            for (const auto& sum : sums)
                val += sum[idx][r];
        } else {
#pragma unroll
            for (int c = 0; c < shifted_chunks; ++c)
                val += sq[r][c][idx - hc_coefficients];
        }
        parts[t] = val;
    }
}
__device__ float2 shifted_exp(float x) {
    const float sat = __saturatef(__fmaf_rn(x, __uint_as_float(0x3bbb989dU), 0.5F));
    const float enc = __fmaf_rd(sat, 252.F, __uint_as_float(0x4b400001U));
    const float corr = enc - __uint_as_float(0x4b40007fU);
    const float second = __fmaf_rn(x, __uint_as_float(0x32a57060U),
                                   __fmaf_rn(x, __uint_as_float(0x3fb8aa3bU), -corr));
    float frac{};
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(frac) : "f"(second));
    return {frac, __uint_as_float(__float_as_uint(enc) << 23U)};
}
__device__ float shifted_rcp(float value) {
    float approx{};
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(approx) : "f"(value));
    return __fmaf_rn(approx, -__fmaf_rn(value, approx, -1.F), approx);
}
__device__ __forceinline__ void shifted_mix_parallel(const float* coeffs, float* mix, int lane) {
    constexpr unsigned active = 0xffffU;
    const int row = static_cast<int>(static_cast<unsigned>(lane) & ~3U);
    const int col = static_cast<int>(static_cast<unsigned>(lane) & 3U);
    const auto rv = [=](float v, int k) { return __shfl_sync(active, v, row + k); };
    const auto cv = [=](float v, int r) { return __shfl_sync(active, v, (r * hc_streams) + col); };
    const float v = coeffs[8 + lane];
    const float mx = fmaxf(fmaxf(rv(v, 0), rv(v, 1)), fmaxf(rv(v, 2), rv(v, 3)));
    const auto exp = shifted_exp(v - mx);
    const auto rsum = [&](float x) { return ((rv(x, 0) + rv(x, 1)) + rv(x, 2)) + rv(x, 3); };
    const auto csum = [&](float x) { return (cv(x, 0) + cv(x, 1)) + (cv(x, 2) + cv(x, 3)); };
    float norm = __fmaf_rn(exp.x * exp.y, shifted_rcp(rsum(exp.x * exp.y)), mix_epsilon);
    norm *= shifted_rcp(csum(norm) + mix_epsilon);
    for (int i = 1; i < sinkhorn_iterations; ++i) {
        norm *= shifted_rcp(rsum(norm) + mix_epsilon);
        norm *= shifted_rcp(csum(norm) + mix_epsilon);
    }
    mix[8 + lane] = norm;
}
#ifdef __NVCC__
    #define SGLANG_RETAINED_CLUSTER cluster_dims(shifted_slices, 1, 1)
#else
    #define SGLANG_RETAINED_CLUSTER
#endif
template <bool fused_post>
__global__ void __attribute__((SGLANG_RETAINED_CLUSTER))
retained_shifted(MhcPrenormBatch batch, MhcWeights weights, const __nv_bfloat16* branch,
                 __nv_bfloat16* post) {
    __shared__ alignas(16) __nv_bfloat16 collapsed[shifted_tokens * shifted_slice];
    __shared__ float partials[shifted_tokens * shifted_parts], coefficients[hc_coefficients],
        inverse, inverses[shifted_tokens];
    const int slice = static_cast<int>(cooperative_groups::cluster_group::block_rank());
    const int first = static_cast<int>(blockIdx.y) * shifted_tokens;
    const int lane = static_cast<int>(threadIdx.x);
    shifted_projection<fused_post>(batch, weights.projection, partials, collapsed, first, slice,
                                   branch, post);
    cooperative_groups::cluster_group::sync();
    if (slice < shifted_tokens && lane < warp_size) {
        float total = 0.F;
        if (lane < shifted_parts) {
#pragma unroll
            for (int peer = 0; peer < shifted_slices; ++peer)
                total += cooperative_groups::cluster_group::map_shared_rank(
                    partials, peer)[(slice * shifted_parts) + lane];
        }
        const float sq = __shfl_sync(0xffffffffU, total, hc_coefficients);
        if (lane < hc_coefficients)
            coefficients[lane] =
                __fmaf_rn(total * rsqrtf((sq / residual_width) + rms_epsilon),
                          weights.scale[min(lane / hc_streams, 2)], weights.base[lane]);
        if (lane == hc_coefficients + 1)
            inverse = rsqrtf((total / hidden_width) + rms_epsilon);
    }
    cooperative_groups::cluster_group::sync();
    if (lane < shifted_tokens)
        inverses[lane] = *cooperative_groups::cluster_group::map_shared_rank(&inverse, lane);
    cooperative_groups::cluster_group::sync();
    if (slice < shifted_tokens && lane < 16) {
        auto* mix = batch.current + static_cast<ptrdiff_t>((first + slice) * hc_coefficients);
        if (lane < 8) {
            const auto exp = shifted_exp(-coefficients[lane]);
            const float sig = shifted_rcp(fminf(__fmaf_rn(exp.x, exp.y, 1.F), 0x1p126F));
            mix[lane] = lane < 4 ? sig + mix_epsilon : sig * 2.F;
        }
        shifted_mix_parallel(coefficients, mix, lane);
    }
    const int slice_offset = slice * shifted_slice;
    const auto* norm = static_cast<const __nv_bfloat16*>(weights.norm) + slice_offset;
    for (int word = lane - warp_size; lane >= warp_size && word < shifted_tokens * shifted_chunks;
         word += shifted_threads - warp_size) {
        const int tok = word / shifted_chunks;
        const int col = (word % shifted_chunks) * 8;
        const auto* src = collapsed + static_cast<ptrdiff_t>(tok * shifted_slice) + col;
        auto* pairs = reinterpret_cast<__nv_bfloat162*>(
            static_cast<__nv_bfloat16*>(batch.input) +
            static_cast<ptrdiff_t>((first + tok) * hidden_width) + slice_offset + col);
        const float inv = inverses[tok];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const auto off = static_cast<ptrdiff_t>(i) * 2;
            const auto v = shifted_unpack(packed_pair(src + off));
            const auto w = shifted_unpack(packed_pair(norm + col + off));
            pairs[i] = __floats2bfloat162_rn((v.x * inv) * w.x, (v.y * inv) * w.y);
        }
    }
}
#undef SGLANG_RETAINED_CLUSTER
}
bool mhc_shifted_post(const MhcWeights& weights, const MhcPrenormBatch& batch, const void* branch,
                      void* post) {
    if (batch.rows != 48 && batch.rows != 64 && batch.rows != 72)
        return false;
    retained_shifted<true>
        <<<dim3(shifted_slices, static_cast<unsigned>(batch.rows / shifted_tokens)),
           shifted_threads, 0, batch.stream>>>(batch, weights,
                                               static_cast<const __nv_bfloat16*>(branch),
                                               static_cast<__nv_bfloat16*>(post));
    check_cuda(cudaGetLastError());
    return true;
}
void mhc_shifted(const MhcWeights& weights, const MhcPrenormBatch& batch) {
    if (batch.rows == 48 || batch.rows == 64 || batch.rows == 72) {
        retained_shifted<false>
            <<<dim3(shifted_slices, static_cast<unsigned>(batch.rows / shifted_tokens)),
               shifted_threads, 0, batch.stream>>>(batch, weights, nullptr, nullptr);
        check_cuda(cudaGetLastError());
        return;
    }
    begin_mhc(weights, batch.residual, batch.previous, batch.current, batch.input, batch.rows,
              batch.stream, MhcPrecision::tf32);
}
MhcWeights load_mhc(const RankWeights& weights, std::string_view layer_prefix, MhcBranch branch) {
    static std::atomic<uint64_t> cluster_ready{0};
    int dev = 0;
    check_cuda(cudaGetDevice(&dev));
    const uint64_t bit = uint64_t{1} << static_cast<unsigned>(dev);
    if ((cluster_ready.fetch_or(bit) & bit) == 0) {
        check_cuda(cudaFuncSetAttribute(retained_shifted<false>,
                                        cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
        check_cuda(cudaFuncSetAttribute(retained_shifted<true>,
                                        cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    }
    const std::string p(layer_prefix);
    const bool attn = branch == MhcBranch::attention;
    const std::string mix = p + (attn ? ".hc_attn_fn" : ".hc_ffn_fn");
    const Matrix proj = weights.at(mix + ".linear_mix.weight");
    const Matrix scale = weights.at(mix + ".scale_factor");
    const Matrix base = weights.at(mix + ".base_mix");
    const Matrix norm = weights.at(p + (attn ? ".attn_norm.weight" : ".ffn_norm.weight"));
    if (proj.rows != hc_coefficients || proj.cols != residual_width ||
        proj.format != WeightFormat::fp32 || scale.rows != 3 || scale.cols != 1 ||
        scale.format != WeightFormat::fp32 || base.rows != hc_coefficients || base.cols != 1 ||
        base.format != WeightFormat::fp32 || norm.rows != hidden_width || norm.cols != 1 ||
        norm.format != WeightFormat::bf16)
        throw std::invalid_argument("Invalid DeepSeek mHC tensors at " + mix);
    return {
        static_cast<const float*>(proj.data),
        static_cast<const float*>(scale.data),
        static_cast<const float*>(base.data),
        norm.data,
    };
}
void begin_mhc(const MhcWeights& weights, const void* residual, const float* previous,
               float* current, void* input, int rows, cudaStream_t stream, MhcPrecision precision) {
    check_cuda(mhc_mix(residual, weights.projection, weights.scale, weights.base, current, rows,
                       hidden_width, rms_epsilon, mix_epsilon, sinkhorn_iterations, stream,
                       precision));
    check_cuda(mhc_pre(residual, previous != nullptr ? previous : current, input, rows,
                       hidden_width, stream));
    check_cuda(rms_norm(input, weights.norm, input, rows, hidden_width, rms_epsilon, stream));
}
void finish_mhc(const void* output, void* residual, const float* current, int rows,
                cudaStream_t stream) {
    check_cuda(mhc_post(output, residual, current, residual, rows, hidden_width, stream));
}
}
