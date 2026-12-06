#include "sglang/model_deepseek_v41/core.h"
#include <cooperative_groups.h>
#include <cuda_bf16.h>
namespace sglang::deepseek_v41 {
namespace {
constexpr int warp_size = 32;
constexpr float mix_epsilon = 1e-6F;
constexpr int sinkhorn_iterations = 20;
constexpr int residual_width = hc_streams * hidden_width;
constexpr int shifted_slices = 16;
constexpr int shifted_slice = hidden_width / shifted_slices;
constexpr int shifted_warps = 10;
constexpr int shifted_steps = 8;
constexpr int shifted_tokens = 8;
constexpr int shifted_chunks = shifted_slice / 8;
constexpr int shifted_threads = shifted_warps * warp_size;
constexpr int shifted_parts = hc_coefficients + 2;
__device__ uint32_t tf32(float value) {
    return (__float_as_uint(value) + 0x1000U) & 0xffffe000U;
}
__device__ uint32_t packed_pair(const __nv_bfloat16* address) {
    return *reinterpret_cast<const uint32_t*>(address);
}
__device__ __forceinline__ float2 shifted_unpack(uint32_t packed) {
    const auto lo = static_cast<uint16_t>(packed);
    const auto hi = static_cast<uint16_t>(packed >> 16U);
    float2 r;
    asm("cvt.f32.bf16 %0, %1;" : "=f"(r.x) : "h"(lo));
    asm("cvt.f32.bf16 %0, %1;" : "=f"(r.y) : "h"(hi));
    return r;
}
__device__ __forceinline__ float2 post_pair(const __nv_bfloat16* address) {
    const auto* pair = reinterpret_cast<const __nv_bfloat162_raw*>(address);
    return make_float2(__bfloat162float(__ushort_as_bfloat16(pair->x)),
                       __bfloat162float(__ushort_as_bfloat16(pair->y)));
}
__device__ uint32_t packed_weight(const float* value, bool low) {
    const float a = __uint_as_float(tf32(value[0]));
    const float b = __uint_as_float(tf32(value[1]));
    const auto hi_a = __float2bfloat16_rn(a);
    const auto hi_b = __float2bfloat16_rn(b);
    const auto pa = low ? __float2bfloat16_rn(a - __bfloat162float(hi_a)) : hi_a;
    const auto pb = low ? __float2bfloat16_rn(b - __bfloat162float(hi_b)) : hi_b;
    return static_cast<uint32_t>(__bfloat16_as_ushort(pa)) |
           (static_cast<uint32_t>(__bfloat16_as_ushort(pb)) << 16U);
}
__device__ void shifted_mma(const uint32_t (&a)[4], const uint32_t (&b)[2], float (&acc)[4]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
struct ChunkSquares {
    float residual[2]{};
    float collapsed[2]{};
};
__device__ void sum_square_chunk(const __nv_bfloat16* slice, const float* pre, __nv_bfloat16* input,
                                 int offset, ChunkSquares& squares) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float value = 0.F;
#pragma unroll
        for (int s = 0; s < hc_streams; ++s) {
            const float x = __bfloat162float(slice[(s * shifted_slice) + offset + i]);
            squares.residual[i % 2] = __fmaf_rn(x, x, squares.residual[i % 2]);
            value = __fmaf_rn(pre[s], x, value);
        }
        const auto word = __float2bfloat16_rn(value);
        input[offset + i] = word;
        const float rounded = __bfloat162float(word);
        squares.collapsed[i % 2] = __fmaf_rn(rounded, rounded, squares.collapsed[i % 2]);
    }
}
struct ShiftedTilePosition {
    int row;
    int slice;
    int thread;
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
                const float comb = mix[((2 + src) * hc_streams) + dst];
                x = __fmaf_rn(comb, vals[src].x, x);
                y = __fmaf_rn(comb, vals[src].y, y);
            }
            const auto r = __floats2bfloat162_rn(x, y);
            *reinterpret_cast<__nv_bfloat162*>(next + static_cast<ptrdiff_t>(dst * hidden_width) +
                                               pair) = r;
            *reinterpret_cast<__nv_bfloat162*>(tile + static_cast<ptrdiff_t>(dst * shifted_slice) +
                                               chunk_offset + pair) = r;
        }
    }
}
__device__ __forceinline__ void
load_shifted_residual(MhcPrenormBatch batch,
                      __nv_bfloat16 (&tile)[shifted_tokens][hc_streams * shifted_slice],
                      ShiftedTilePosition pos) {
    const auto* res = static_cast<const __nv_bfloat16*>(batch.residual);
    const int start = pos.slice * shifted_slice;
    constexpr int loads = shifted_tokens * hc_streams * shifted_chunks;
    for (int i = pos.thread; i < loads; i += shifted_threads) {
        const int tok = i / (hc_streams * shifted_chunks);
        const int word = i % (hc_streams * shifted_chunks) * 8;
        const int row = min(pos.row + tok, batch.rows - 1);
        const auto* src = res + static_cast<ptrdiff_t>(row * residual_width) +
                          static_cast<ptrdiff_t>((word / shifted_slice) * hidden_width) + start +
                          (word % shifted_slice);
        *reinterpret_cast<uint4*>(tile[tok] + word) = *reinterpret_cast<const uint4*>(src);
    }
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
        const int tok = t / shifted_chunks;
        load_shifted_post(batch, branch, post, {first + tok, slice, t % shifted_chunks}, tile[tok]);
    } else {
        load_shifted_residual(batch, tile, {first, slice, t});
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
    if (row < batch.rows) {
        ChunkSquares squares;
        sum_square_chunk(tile[tok], batch.previous + static_cast<ptrdiff_t>(row * hc_coefficients),
                         collapsed_input + static_cast<ptrdiff_t>(tok * shifted_slice), chunk * 8,
                         squares);
        sq[tok][chunk][0] = squares.residual[0] + squares.residual[1];
        sq[tok][chunk][1] = squares.collapsed[0] + squares.collapsed[1];
    }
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
struct Exponent {
    float fraction;
    float power;
};
__device__ Exponent shifted_exp(float x) {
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
    float norm = __fmaf_rn(exp.fraction * exp.power, shifted_rcp(rsum(exp.fraction * exp.power)),
                           mix_epsilon);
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
    __shared__ float partials[shifted_tokens * shifted_parts];
    __shared__ float coefficients[hc_coefficients];
    __shared__ float inverse;
    __shared__ float inverses[shifted_tokens];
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
        if (lane < hc_coefficients) {
            const float factor = rsqrtf((sq / residual_width) + rms_epsilon);
            coefficients[lane] = __fmaf_rn(total * factor, weights.scale[min(lane / hc_streams, 2)],
                                           weights.base[lane]);
        }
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
            const float sig = shifted_rcp(fminf(__fmaf_rn(exp.fraction, exp.power, 1.F), 0x1p126F));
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
TargetMhcPrenorm::TargetMhcPrenorm(int device) : device_(device) {
    const DeviceGuard guard(device_);
    check_cuda(cudaFuncSetAttribute(retained_shifted<false>,
                                    cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
    check_cuda(cudaFuncSetAttribute(retained_shifted<true>,
                                    cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
}
void TargetMhcPrenorm::reserve([[maybe_unused]] int rows) {
}
bool TargetMhcPrenorm::shifted_post(const MhcWeights& weights, const MhcPrenormBatch& batch,
                                    const void* branch, void* post) {
    if (batch.rows != 48 && batch.rows != 64 && batch.rows != 72)
        return false;
    const dim3 grid(shifted_slices, static_cast<unsigned>(batch.rows / shifted_tokens));
    retained_shifted<true><<<grid, shifted_threads, 0, batch.stream>>>(
        batch, weights, static_cast<const __nv_bfloat16*>(branch),
        static_cast<__nv_bfloat16*>(post));
    check_cuda(cudaGetLastError());
    return true;
}
void TargetMhcPrenorm::shifted(const MhcWeights& weights, const MhcPrenormBatch& batch) {
    if (batch.rows == 48 || batch.rows == 64 || batch.rows == 72) {
        const dim3 grid(shifted_slices, static_cast<unsigned>(batch.rows / shifted_tokens));
        retained_shifted<false>
            <<<grid, shifted_threads, 0, batch.stream>>>(batch, weights, nullptr, nullptr);
        check_cuda(cudaGetLastError());
        return;
    }
    begin_mhc(weights, batch.residual, batch.previous, batch.current, batch.input, batch.rows,
              batch.stream, MhcPrecision::tf32);
}
size_t TargetMhcPrenorm::device_bytes() noexcept {
    return 0;
}
}
