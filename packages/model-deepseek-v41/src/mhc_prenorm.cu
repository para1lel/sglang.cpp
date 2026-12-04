#include "sglang/model_deepseek_v41/detail/mhc_prenorm.h"

#include <cooperative_groups.h>
#include <cuda_bf16.h>

namespace sglang::deepseek_v41 {
namespace {

constexpr int warp_size = 32;
constexpr float mix_epsilon = 1e-6F;
constexpr int sinkhorn_iterations = 20;
constexpr int residual_width = hc_streams * hidden_width;

__device__ uint32_t tf32(float value) {
    return (__float_as_uint(value) + 0x1000U) & 0xffffe000U;
}

constexpr int shifted_slices = 16;
constexpr int shifted_slice = hidden_width / shifted_slices;
constexpr int shifted_warps = 10;
constexpr int shifted_steps = 8;
constexpr int shifted_tokens = 8;
constexpr int shifted_chunks = shifted_slice / 8;
constexpr int shifted_threads = shifted_warps * warp_size;
constexpr int shifted_parts = hc_coefficients + 2;
constexpr int shifted_clusters = 14;
constexpr int shifted_tile = 24;
constexpr int shifted_max = shifted_clusters * shifted_tile;

__device__ uint32_t packed_pair(const __nv_bfloat16* address) {
    return *reinterpret_cast<const uint32_t*>(address);
}

__device__ __forceinline__ float2 shifted_unpack(uint32_t packed) {
    const auto low = static_cast<uint16_t>(packed);
    const auto high = static_cast<uint16_t>(packed >> 16U);
    float2 result;
    asm("cvt.f32.bf16 %0, %1;" : "=f"(result.x) : "h"(low));
    asm("cvt.f32.bf16 %0, %1;" : "=f"(result.y) : "h"(high));
    return result;
}

__device__ __forceinline__ float2 post_pair(const __nv_bfloat16* address) {
    const auto* pair = reinterpret_cast<const __nv_bfloat162_raw*>(address);
    const float low = __bfloat162float(__ushort_as_bfloat16(pair->x));
    const float high = __bfloat162float(__ushort_as_bfloat16(pair->y));
    return make_float2(low, high);
}

__device__ uint32_t packed_weight(const float* value, bool low) {
    const float a = __uint_as_float(tf32(value[0]));
    const float b = __uint_as_float(tf32(value[1]));
    const auto hi_a = __float2bfloat16_rn(a);
    const auto hi_b = __float2bfloat16_rn(b);
    const auto packed_a = low ? __float2bfloat16_rn(a - __bfloat162float(hi_a)) : hi_a;
    const auto packed_b = low ? __float2bfloat16_rn(b - __bfloat162float(hi_b)) : hi_b;
    return static_cast<uint32_t>(__bfloat16_as_ushort(packed_a)) |
           (static_cast<uint32_t>(__bfloat16_as_ushort(packed_b)) << 16U);
}

__device__ void shifted_mma(const uint32_t (&a)[4], const uint32_t (&b)[2], float (&acc)[4]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ bool two_square_chunks(int row, int rows) {
    const int tile = (rows + shifted_clusters - 1) / shifted_clusters;
    constexpr unsigned single_tiles = (1U << 9) | (1U << 10) | (1U << 11) | (1U << 12) |
                                      (1U << 13) | (1U << 14) | (1U << 17) | (1U << 18) |
                                      (1U << 19) | (1U << 21) | (1U << 23);
    if (tile <= 8 || ((single_tiles >> static_cast<unsigned>(tile)) & 1U) != 0U)
        return false;
    return row % tile < 16 || tile > 24;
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
            auto& square = squares.residual[i % 2];
            square = __fmaf_rn(x, x, square);
            value = __fmaf_rn(pre[s], x, value);
        }
        const auto word = __float2bfloat16_rn(value);
        input[offset + i] = word;
        const float rounded = __bfloat162float(word);
        auto& square = squares.collapsed[i % 2];
        square = __fmaf_rn(rounded, rounded, square);
    }
}

struct ShiftedTilePosition {
    int row;
    int slice;
    int thread;
};

__device__ __forceinline__ void load_shifted_post(MhcPrenormBatch batch,
                                                  const __nv_bfloat16* branch, __nv_bfloat16* post,
                                                  ShiftedTilePosition position,
                                                  __nv_bfloat16* tile) {
    const int chunk_offset = position.thread * 8;
    const int column = (position.slice * shifted_slice) + chunk_offset;
    const int row = position.row;
    const auto* residual = static_cast<const __nv_bfloat16*>(batch.residual) +
                           static_cast<ptrdiff_t>(row * residual_width) + column;
    const auto* output = branch + static_cast<ptrdiff_t>(row * hidden_width) + column;
    const auto* mix = batch.previous + static_cast<ptrdiff_t>(row * hc_coefficients);
    auto* next = post + static_cast<ptrdiff_t>(row * residual_width) + column;
#pragma unroll
    for (int pair = 0; pair < 8; pair += 2) {
        float2 values[hc_streams];
#pragma unroll
        for (int src = 0; src < hc_streams; ++src) {
            const auto* source = residual + static_cast<ptrdiff_t>(src * hidden_width) + pair;
            values[src] = post_pair(source);
        }
        const auto branch_value = post_pair(output + pair);
#pragma unroll
        for (int dest = 0; dest < hc_streams; ++dest) {
            const float weight = mix[hc_streams + dest];
            float x = weight * branch_value.x;
            float y = weight * branch_value.y;
#pragma unroll
            for (int src = 0; src < hc_streams; ++src) {
                const float comb = mix[((2 + src) * hc_streams) + dest];
                x = __fmaf_rn(comb, values[src].x, x);
                y = __fmaf_rn(comb, values[src].y, y);
            }
            const auto result = __floats2bfloat162_rn(x, y);
            auto* next_pair = next + static_cast<ptrdiff_t>(dest * hidden_width) + pair;
            auto* tile_pair =
                tile + static_cast<ptrdiff_t>(dest * shifted_slice) + chunk_offset + pair;
            *reinterpret_cast<__nv_bfloat162*>(next_pair) = result;
            *reinterpret_cast<__nv_bfloat162*>(tile_pair) = result;
        }
    }
}

__device__ __forceinline__ void
load_shifted_residual(MhcPrenormBatch batch,
                      __nv_bfloat16 (&tile)[shifted_tokens][hc_streams * shifted_slice],
                      ShiftedTilePosition position) {
    const auto* residual = static_cast<const __nv_bfloat16*>(batch.residual);
    const int start = position.slice * shifted_slice;
    constexpr int loads = shifted_tokens * hc_streams * shifted_chunks;
    for (int i = position.thread; i < loads; i += shifted_threads) {
        const int token = i / (hc_streams * shifted_chunks);
        const int word = i % (hc_streams * shifted_chunks) * 8;
        const int stream = word / shifted_slice;
        const int column = word % shifted_slice;
        const int row = min(position.row + token, batch.rows - 1);
        const auto* src = residual + static_cast<ptrdiff_t>(row * residual_width) +
                          static_cast<ptrdiff_t>(stream * hidden_width) + start + column;
        *reinterpret_cast<uint4*>(tile[token] + word) = *reinterpret_cast<const uint4*>(src);
    }
}

template <bool cluster>
__device__ __forceinline__ void
store_shifted_partial(MhcPrenormBatch batch, float* parts,
                      const float (&sums)[shifted_warps][hc_coefficients][shifted_tokens],
                      const float (&sq)[shifted_tokens][shifted_chunks][2],
                      ShiftedTilePosition position) {
    const int t = position.thread;
    const int out_row = position.row + (t / shifted_parts);
    const int index = t % shifted_parts;
    if (t < shifted_tokens * shifted_parts && out_row < batch.rows) {
        const int r = t / shifted_parts;
        float value = 0.F;
        if (index < hc_coefficients) {
#pragma unroll
            for (const auto& sum : sums)
                value += sum[index][r];
        } else {
#pragma unroll
            for (int c = 0; c < shifted_chunks; ++c)
                value += sq[r][c][index - hc_coefficients];
        }
        if constexpr (cluster)
            parts[t] = value;
        else
            parts[(((out_row * shifted_slices) + position.slice) * shifted_parts) + index] = value;
    }
}

template <bool cluster, bool fused_post = false>
__device__ __forceinline__ void
shifted_projection(MhcPrenormBatch batch, const float* weights, float* parts,
                   __nv_bfloat16* collapsed_input, int first, int slice,
                   const __nv_bfloat16* branch = nullptr, __nv_bfloat16* post = nullptr) {
    __shared__ alignas(16) __nv_bfloat16 tile[shifted_tokens][hc_streams * shifted_slice];
    __shared__ float sums[shifted_warps][hc_coefficients][shifted_tokens];
    __shared__ float sq[shifted_tokens][shifted_chunks][2];
    const int t = static_cast<int>(threadIdx.x);
    const int start = slice * shifted_slice;
    if constexpr (fused_post) {
        const int token = t / shifted_chunks;
        load_shifted_post(batch, branch, post, {first + token, slice, t % shifted_chunks},
                          tile[token]);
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
        const int stream = step / 2;
        const auto* value = tile[group] + static_cast<ptrdiff_t>(stream * shifted_slice) + pos;
        const uint32_t b[]{packed_pair(value), packed_pair(value + 2)};
        const int k = (stream * hidden_width) + start + pos;
#pragma unroll
        for (int block = 0; block < 3; ++block) {
            const int r0 = (block * 16) + group;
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
            shifted_mma(a, b, acc[block]);
        }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int token = (pair * 2) + j;
        sums[warp][group][token] = acc[0][j] + acc[1][j + 2];
        sums[warp][group + 8][token] = acc[0][j + 2] + acc[2][j];
        sums[warp][group + 16][token] = acc[1][j] + acc[2][j + 2];
    }
    const int token = t / shifted_chunks;
    const int chunk = t % shifted_chunks;
    const int row = first + token;
    if (row < batch.rows) {
        ChunkSquares squares;
        const bool pair_chunks = !cluster && two_square_chunks(row, batch.rows);
        if (!pair_chunks || chunk < shifted_chunks / 2) {
            const auto* pre = batch.previous + static_cast<ptrdiff_t>(row * hc_coefficients);
            auto* collapsed =
                cluster ? collapsed_input + static_cast<ptrdiff_t>(token * shifted_slice)
                        : collapsed_input + static_cast<ptrdiff_t>(row * hidden_width) + start;
            sum_square_chunk(tile[token], pre, collapsed, chunk * 8, squares);
            if (pair_chunks)
                sum_square_chunk(tile[token], pre, collapsed, (chunk + (shifted_chunks / 2)) * 8,
                                 squares);
        }
        sq[token][chunk][0] = squares.residual[0] + squares.residual[1];
        sq[token][chunk][1] = squares.collapsed[0] + squares.collapsed[1];
    }
    __syncthreads();
    store_shifted_partial<cluster>(batch, parts, sums, sq, {first, slice, t});
}

__global__ void shifted_project(MhcPrenormBatch batch, const float* weights, float* parts) {
    shifted_projection<false>(batch, weights, parts, static_cast<__nv_bfloat16*>(batch.input),
                              static_cast<int>(blockIdx.x) * shifted_tokens,
                              static_cast<int>(blockIdx.y));
}

struct Exponent {
    float fraction;
    float power;
};

__device__ Exponent shifted_exp(float x) {
    const float saturated = __saturatef(__fmaf_rn(x, __uint_as_float(0x3bbb989dU), 0.5F));
    const float encoded = __fmaf_rd(saturated, 252.F, __uint_as_float(0x4b400001U));
    const float correction = encoded - __uint_as_float(0x4b40007fU);
    const float first = __fmaf_rn(x, __uint_as_float(0x3fb8aa3bU), -correction);
    const float second = __fmaf_rn(x, __uint_as_float(0x32a57060U), first);
    float fraction{};
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(fraction) : "f"(second));
    return {fraction, __uint_as_float(__float_as_uint(encoded) << 23U)};
}

__device__ float shifted_rcp(float value) {
    float approximate{};
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(approximate) : "f"(value));
    const float error = __fmaf_rn(value, approximate, -1.F);
    return __fmaf_rn(approximate, -error, approximate);
}

__device__ void shifted_columns(float (&values)[hc_streams][hc_streams]) {
#pragma unroll
    for (int k = 0; k < hc_streams; ++k) {
        const float inv = shifted_rcp(
            ((values[0][k] + values[1][k]) + (values[2][k] + values[3][k])) + mix_epsilon);
#pragma unroll
        for (auto& value : values)
            value[k] *= inv;
    }
}

__device__ __forceinline__ void shifted_mix(const float* coefficients, float* mix) {
    float comb[hc_streams][hc_streams];
#pragma unroll
    for (int r = 0; r < hc_streams; ++r) {
        const auto* c = coefficients + (8 + (r * hc_streams));
        const float maximum = fmaxf(fmaxf(c[0], c[1]), fmaxf(c[2], c[3]));
#pragma unroll
        for (int k = 0; k < hc_streams; ++k) {
            const auto exp = shifted_exp(c[k] - maximum);
            comb[r][k] = exp.fraction * exp.power;
        }
        const float inv = shifted_rcp(((comb[r][0] + comb[r][1]) + comb[r][2]) + comb[r][3]);
#pragma unroll
        for (int k = 0; k < hc_streams; ++k)
            comb[r][k] = __fmaf_rn(comb[r][k], inv, mix_epsilon);
    }
    shifted_columns(comb);
    for (int i = 1; i < sinkhorn_iterations; ++i) {
#pragma unroll
        for (auto& values : comb) {
            const float inv =
                shifted_rcp((((values[0] + values[1]) + values[2]) + values[3]) + mix_epsilon);
#pragma unroll
            for (auto& value : values)
                value *= inv;
        }
        shifted_columns(comb);
    }
#pragma unroll
    for (int r = 0; r < hc_streams; ++r) {
#pragma unroll
        for (int k = 0; k < hc_streams; ++k)
            mix[8 + (r * hc_streams) + k] = comb[r][k];
    }
}

__device__ __forceinline__ void shifted_mix_parallel(const float* coefficients, float* mix,
                                                     int lane) {
    constexpr unsigned active = 0xffffU;
    const auto index = static_cast<unsigned>(lane);
    const int row = static_cast<int>(index & ~3U);
    const int column = static_cast<int>(index & 3U);
    const auto row_value = [=](float value, int k) { return __shfl_sync(active, value, row + k); };
    const auto column_value = [=](float value, int r) {
        return __shfl_sync(active, value, (r * hc_streams) + column);
    };
    const float value = coefficients[8 + lane];
    const float maximum = fmaxf(fmaxf(row_value(value, 0), row_value(value, 1)),
                                fmaxf(row_value(value, 2), row_value(value, 3)));
    const auto exp = shifted_exp(value - maximum);
    const auto row_sum = [&](float x) {
        return ((row_value(x, 0) + row_value(x, 1)) + row_value(x, 2)) + row_value(x, 3);
    };
    const auto column_sum = [&](float x) {
        return (column_value(x, 0) + column_value(x, 1)) +
               (column_value(x, 2) + column_value(x, 3));
    };
    float normalized = exp.fraction * exp.power;
    normalized = __fmaf_rn(normalized, shifted_rcp(row_sum(normalized)), mix_epsilon);
    normalized *= shifted_rcp(column_sum(normalized) + mix_epsilon);
    for (int i = 1; i < sinkhorn_iterations; ++i) {
        normalized *= shifted_rcp(row_sum(normalized) + mix_epsilon);
        normalized *= shifted_rcp(column_sum(normalized) + mix_epsilon);
    }
    mix[8 + lane] = normalized;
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
    shifted_projection<true, fused_post>(batch, weights.projection, partials, collapsed, first,
                                         slice, branch, post);
    cooperative_groups::cluster_group::sync();

    if (slice < shifted_tokens && lane < warp_size) {
        float total = 0.F;
        if (lane < shifted_parts) {
#pragma unroll
            for (int peer = 0; peer < shifted_slices; ++peer) {
                const auto* source =
                    cooperative_groups::cluster_group::map_shared_rank(partials, peer);
                total += source[(slice * shifted_parts) + lane];
            }
        }
        const float squares = __shfl_sync(0xffffffffU, total, hc_coefficients);
        if (lane < hc_coefficients) {
            const float factor = rsqrtf((squares / residual_width) + rms_epsilon);
            const int group = min(lane / hc_streams, 2);
            coefficients[lane] =
                __fmaf_rn(total * factor, weights.scale[group], weights.base[lane]);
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
            const float sigmoid =
                shifted_rcp(fminf(__fmaf_rn(exp.fraction, exp.power, 1.F), 0x1p126F));
            mix[lane] = lane < 4 ? sigmoid + mix_epsilon : sigmoid * 2.F;
        }
        shifted_mix_parallel(coefficients, mix, lane);
    }
    const int slice_offset = slice * shifted_slice;
    const auto* norm = static_cast<const __nv_bfloat16*>(weights.norm) + slice_offset;
    for (int word = lane - warp_size; lane >= warp_size && word < shifted_tokens * shifted_chunks;
         word += shifted_threads - warp_size) {
        const int token = word / shifted_chunks;
        const int column = (word % shifted_chunks) * 8;
        const auto* source = collapsed + static_cast<ptrdiff_t>(token * shifted_slice) + column;
        auto* out = static_cast<__nv_bfloat16*>(batch.input) +
                    static_cast<ptrdiff_t>((first + token) * hidden_width) + slice_offset + column;
        auto* pairs = reinterpret_cast<__nv_bfloat162*>(out);
        const float inv = inverses[token];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int pair_offset = 2 * i;
            const auto value = shifted_unpack(packed_pair(source + pair_offset));
            const auto weight = shifted_unpack(packed_pair(norm + column + pair_offset));
            pairs[i] =
                __floats2bfloat162_rn((value.x * inv) * weight.x, (value.y * inv) * weight.y);
        }
    }
}

#undef SGLANG_RETAINED_CLUSTER

template <bool parallel>
__global__ void shifted_finish(MhcPrenormBatch batch, MhcWeights weights, const float* parts) {
    __shared__ float totals[shifted_parts];
    __shared__ float coefficients[hc_coefficients];
    const int row = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const auto* row_parts = parts + static_cast<size_t>(row * shifted_slices * shifted_parts);
    if (lane < shifted_parts) {
        float sum = 0.F;
#pragma unroll
        for (int s = 0; s < shifted_slices; ++s)
            sum += row_parts[(s * shifted_parts) + lane];
        totals[lane] = sum;
    }
    __syncthreads();
    const float factor = rsqrtf((totals[hc_coefficients] / residual_width) + rms_epsilon);
    if (lane < hc_coefficients) {
        const int group = min(lane / hc_streams, 2);
        coefficients[lane] =
            __fmaf_rn(totals[lane] * factor, weights.scale[group], weights.base[lane]);
    }
    __syncthreads();
    auto* mix = batch.current + static_cast<size_t>(row * hc_coefficients);
    if (lane < 8) {
        const auto exp = shifted_exp(-coefficients[lane]);
        const float sigmoid = shifted_rcp(fminf(__fmaf_rn(exp.fraction, exp.power, 1.F), 0x1p126F));
        mix[lane] = lane < 4 ? sigmoid + mix_epsilon : sigmoid * 2.F;
    }
    if constexpr (parallel) {
        if (lane < 16)
            shifted_mix_parallel(coefficients, mix, lane);
    } else if (lane == 8) {
        shifted_mix(coefficients, mix);
    }
    auto* input =
        static_cast<__nv_bfloat16*>(batch.input) + static_cast<size_t>(row * hidden_width);
    const auto* norm = static_cast<const __nv_bfloat16*>(weights.norm);
    const float inverse = rsqrtf((totals[hc_coefficients + 1] / hidden_width) + rms_epsilon);
    if constexpr (parallel) {
        auto* pairs = reinterpret_cast<__nv_bfloat162*>(input);
        const auto* norm_pairs = reinterpret_cast<const uint32_t*>(norm);
        for (int col = lane - warp_size; lane >= warp_size && col < hidden_width / 2;
             col += 128 - warp_size) {
            const auto value = shifted_unpack(packed_pair(input + static_cast<ptrdiff_t>(2 * col)));
            const auto weight = shifted_unpack(norm_pairs[col]);
            pairs[col] = __floats2bfloat162_rn((value.x * inverse) * weight.x,
                                               (value.y * inverse) * weight.y);
        }
    } else {
        for (int col = lane; col < hidden_width; col += static_cast<int>(blockDim.x))
            input[col] = __float2bfloat16_rn((__bfloat162float(input[col]) * inverse) *
                                             __bfloat162float(norm[col]));
    }
}

}

TargetMhcPrenorm::TargetMhcPrenorm(int device) : device_(device) {
    const DeviceGuard guard(device_);
    check_cuda(cudaFuncSetAttribute(retained_shifted<false>,
                                    cudaFuncAttributeNonPortableClusterSizeAllowed, 1),
               "Allow DeepSeek retained mHC cluster");
    check_cuda(cudaFuncSetAttribute(retained_shifted<true>,
                                    cudaFuncAttributeNonPortableClusterSizeAllowed, 1),
               "Allow DeepSeek retained post mHC cluster");
}

void TargetMhcPrenorm::reserve(int rows) {
    const auto parts = rows <= shifted_max
                           ? static_cast<size_t>(rows) * shifted_slices * shifted_parts
                           : wide_partial_count(rows);
    partials_.reserve(device_, parts * sizeof(float));
}

bool TargetMhcPrenorm::shifted_post(const MhcWeights& weights, const MhcPrenormBatch& batch,
                                    const void* branch, void* post) {
    if (batch.rows != 48 && batch.rows != 64 && batch.rows != 72)
        return false;
    const dim3 grid(shifted_slices, static_cast<unsigned>(batch.rows / shifted_tokens));
    retained_shifted<true><<<grid, shifted_threads, 0, batch.stream>>>(
        batch, weights, static_cast<const __nv_bfloat16*>(branch),
        static_cast<__nv_bfloat16*>(post));
    check_cuda(cudaGetLastError(), "Normalize retained DeepSeek post mHC");
    return true;
}

void TargetMhcPrenorm::shifted(const MhcWeights& weights, const MhcPrenormBatch& batch) {
    if (batch.rows == 48 || batch.rows == 64 || batch.rows == 72) {
        const dim3 grid(shifted_slices, static_cast<unsigned>(batch.rows / shifted_tokens));
        retained_shifted<false>
            <<<grid, shifted_threads, 0, batch.stream>>>(batch, weights, nullptr, nullptr);
        check_cuda(cudaGetLastError(), "Normalize retained DeepSeek mHC");
        return;
    }
    reserve(batch.rows);
    auto* parts = static_cast<float*>(partials_.data());
    if (batch.rows > shifted_max) {
        wide_shifted(weights, batch);
        return;
    }
    const auto blocks = static_cast<unsigned>((batch.rows + shifted_tokens - 1) / shifted_tokens);
    shifted_project<<<dim3(blocks, shifted_slices), shifted_warps * warp_size, 0, batch.stream>>>(
        batch, weights.projection, parts);
    check_cuda(cudaGetLastError(), "Project compact shifted DeepSeek mHC");
    if (batch.rows == 6 || batch.rows == 12)
        shifted_finish<true><<<batch.rows, 128, 0, batch.stream>>>(batch, weights, parts);
    else
        shifted_finish<false><<<batch.rows, 128, 0, batch.stream>>>(batch, weights, parts);
    check_cuda(cudaGetLastError(), "Normalize compact shifted DeepSeek mHC");
}

size_t TargetMhcPrenorm::device_bytes() const noexcept {
    return partials_.size();
}

}
