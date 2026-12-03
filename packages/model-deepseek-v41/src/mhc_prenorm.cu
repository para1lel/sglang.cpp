#include "sglang/model_deepseek_v41/detail/mhc_prenorm.h"

#include "sglang/model_deepseek_v41/detail/operators.h"

#include <algorithm>
#include <cuda_bf16.h>

namespace sglang::deepseek_v41 {
namespace {

constexpr int tile_rows = 32;
constexpr int tile_k = 64;
constexpr int mma_rows = 16;
constexpr int mma_coefficients = 8;
constexpr int mma_k = 8;
constexpr int warp_size = 32;
constexpr int block_threads = 256;
constexpr int projection_splits = 16;
constexpr int direct_parts = hc_coefficients + 1;
constexpr int wide_projection_splits = 4;
constexpr float mix_epsilon = 1e-6F;
constexpr int sinkhorn_iterations = 20;
constexpr int residual_width = hc_streams * hidden_width;
constexpr int collapse_threads = 64;
constexpr int collapse_vector = 8;
constexpr int collapse_half_tile = collapse_threads * collapse_vector;
constexpr int collapse_tile = 2 * collapse_half_tile;

__device__ uint32_t tf32(float value) {
    return (__float_as_uint(value) + 0x1000U) & 0xffffe000U;
}

__device__ void project_tile(const uint32_t (&a)[4], const uint32_t (&b)[2], float (&value)[4]) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(value[0]), "+f"(value[1]), "+f"(value[2]), "+f"(value[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

struct ProjectionTile {
    int row;
    int coefficient;
    int lane_group;
    int lane_item;
};

__device__ ProjectionTile projection_tile() {
    const auto thread = static_cast<int>(threadIdx.x);
    const int warp = thread / warp_size;
    const int lane = thread % warp_size;
    return {(warp / 3) * mma_rows, (warp % 3) * mma_coefficients, lane / 4, lane % 4};
}

template <int width>
__global__ void prenorm_project(const __nv_bfloat16* residual, const float* weights, float* dots,
                                int rows) {
    __shared__ uint32_t input[tile_rows][tile_k + 4];
    __shared__ uint32_t weight[hc_coefficients][tile_k + 4];
    const auto block_row = static_cast<int>(blockIdx.x) * tile_rows;
    const auto split = static_cast<int>(blockIdx.y);
    const auto splits = static_cast<int>(gridDim.y);
    const int tiles = width / tile_k;
    const int count = tiles / splits;
    const int remainder = tiles % splits;
    const int first_tile = (count * split) + min(split, remainder);
    const int last_tile = first_tile + count + (split < remainder);
    const int thread = static_cast<int>(threadIdx.x);
    const auto tile = projection_tile();
    float accum[4]{};
    float square_even = 0.F;
    float square_odd = 0.F;
    const int square_row = thread / 4;
    const int square_column = 2 * (thread % 4);
    for (int k_tile = first_tile; k_tile < last_tile; ++k_tile) {
        const int start = k_tile * tile_k;
        for (int item = thread; item < tile_rows * tile_k; item += block_threads) {
            const int row = item / tile_k;
            const int column = item % tile_k;
            input[row][column] = block_row + row < rows
                                     ? __float_as_uint(__bfloat162float(
                                           residual[(static_cast<size_t>(block_row + row) * width) +
                                                    start + column]))
                                     : 0U;
        }
        for (int item = thread; item < hc_coefficients * tile_k; item += block_threads) {
            const int row = item / tile_k;
            const int column = item % tile_k;
            const auto bits = __float_as_uint(weights[(row * residual_width) + start + column]);
            weight[row][column] = (bits + 0xfffU + ((bits >> 13U) & 1U)) & 0xffffe000U;
        }
        __syncthreads();
        if (square_row < tile_rows) {
            for (int column = square_column; column < tile_k; column += 8) {
                const float even = __uint_as_float(input[square_row][column]);
                const float odd = __uint_as_float(input[square_row][column + 1]);
                square_even = __fmaf_rn(even, even, square_even);
                square_odd = __fmaf_rn(odd, odd, square_odd);
            }
        }
        if (tile.row < tile_rows) {
            const int a_row = tile.row + tile.lane_group;
            const int b_row = tile.coefficient + tile.lane_group;
            for (int k = tile.lane_item; k < tile_k; k += mma_k) {
                const uint32_t a[]{
                    input[a_row][k],
                    input[a_row + 8][k],
                    input[a_row][k + 4],
                    input[a_row + 8][k + 4],
                };
                const uint32_t b[]{weight[b_row][k], weight[b_row][k + 4]};
                project_tile(a, b, accum);
            }
        }
        __syncthreads();
    }
    auto* partial = dots + (static_cast<size_t>(split) * rows * direct_parts);
    float squares = square_even + square_odd;
    squares += __shfl_xor_sync(0xffffffffU, squares, 2);
    squares += __shfl_xor_sync(0xffffffffU, squares, 1);
    if (square_row < tile_rows && block_row + square_row < rows && square_column == 0)
        partial[((block_row + square_row) * direct_parts) + hc_coefficients] = squares;
    if (tile.row >= tile_rows)
        return;
    const int row = block_row + tile.row + tile.lane_group;
    const int column = tile.coefficient + (2 * tile.lane_item);
    if (row < rows) {
        partial[(row * direct_parts) + column] = accum[0];
        partial[(row * direct_parts) + column + 1] = accum[1];
    }
    if (row + 8 < rows) {
        partial[((row + 8) * direct_parts) + column] = accum[2];
        partial[((row + 8) * direct_parts) + column + 1] = accum[3];
    }
}

template <int stride> __device__ float sinkhorn_sum(float value) {
    value += __shfl_xor_sync(0xffffffffU, value, 2 * stride);
    return value + __shfl_xor_sync(0xffffffffU, value, stride);
}

struct PrenormPartials {
    float* dots;
    int rows;
    int splits;
};

template <int width>
__global__ void prenorm_coefficients(PrenormPartials partials, MhcWeights weights,
                                     float* coefficients) {
    const int row = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    float dot = 0.0F;
    float sumsq = 0.F;
    const int coefficient = lane % hc_coefficients;
    for (int split = 0; split < partials.splits; ++split) {
        const int entry = ((split * partials.rows) + row) * direct_parts;
        dot += partials.dots[entry + coefficient];
        sumsq += partials.dots[entry + hc_coefficients];
    }
    const float normalized = dot * rsqrtf((sumsq / width) + rms_epsilon);
    auto* output = coefficients + (static_cast<size_t>(row) * hc_coefficients);
    if (lane < 8) {
        const int group = lane / hc_streams;
        const float logit = fmaf(normalized, weights.scale[group], weights.base[lane]);
        const float sigmoid = 1.0F / (1.0F + expf(-logit));
        output[lane] = group == 0 ? sigmoid + mix_epsilon : sigmoid * 2.0F;
    }
    const int index = (lane % (hc_streams * hc_streams)) + (2 * hc_streams);
    const float value = __shfl_sync(0xffffffffU, normalized, index);
    float logit = fmaf(value, weights.scale[2], weights.base[index]);
    float maximum = fmaxf(logit, __shfl_xor_sync(0xffffffffU, logit, 2));
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffU, maximum, 1));
    logit = expf(logit - maximum);
    logit = (logit / sinkhorn_sum<1>(logit)) + mix_epsilon;
    logit /= sinkhorn_sum<4>(logit) + mix_epsilon;
    for (int iteration = 1; iteration < sinkhorn_iterations; ++iteration) {
        logit /= sinkhorn_sum<1>(logit) + mix_epsilon;
        logit /= sinkhorn_sum<4>(logit) + mix_epsilon;
    }
    if (lane < 16)
        output[index] = logit;
}

__device__ float reduce_collapse(float sum, float* workspace, int lane) {
    workspace[lane] = sum;
    __syncthreads();
    sum += workspace[static_cast<unsigned>(lane) ^ 32U];
    for (int offset = 16; offset > 0; offset /= 2)
        sum += __shfl_xor_sync(0xffffffffU, sum, offset);
    return sum;
}

__global__ void delayed_input(MhcPrenormBatch batch, const __nv_bfloat16* norm) {
    __shared__ __nv_bfloat16 collapsed[hidden_width];
    __shared__ float workspace[collapse_threads];
    const auto row = static_cast<size_t>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const auto* residual =
        static_cast<const __nv_bfloat16*>(batch.residual) + (row * residual_width);
    const auto* pre = batch.previous + (row * hc_coefficients);
    auto* input = static_cast<__nv_bfloat16*>(batch.input) + (row * hidden_width);
    float partials[2][collapse_vector]{};
    for (int start = 0; start < hidden_width; start += collapse_tile) {
        for (int half = 0; half < 2; ++half) {
            for (int item = 0; item < collapse_vector; ++item) {
                const int column =
                    start + (half * collapse_half_tile) + (lane * collapse_vector) + item;
                float value = 0.0F;
                for (int stream = 0; stream < hc_streams; ++stream)
                    value =
                        fmaf(pre[stream],
                             __bfloat162float(residual[(stream * hidden_width) + column]), value);
                collapsed[column] = __float2bfloat16_rn(value);
                const float rounded = __bfloat162float(collapsed[column]);
                partials[half][item] = fmaf(rounded, rounded, partials[half][item]);
            }
        }
    }
    float sum = 0.0F;
    for (int item = 0; item < collapse_vector; ++item) {
        sum += partials[0][item];
        sum += partials[1][item];
    }
    const float inverse =
        rsqrtf((reduce_collapse(sum, workspace, lane) / hidden_width) + rms_epsilon);
    for (int start = 0; start < hidden_width; start += collapse_half_tile) {
        for (int item = 0; item < collapse_vector; ++item) {
            const int column = start + (lane * collapse_vector) + item;
            input[column] = __float2bfloat16_rn(__bfloat162float(collapsed[column]) * inverse *
                                                __bfloat162float(norm[column]));
        }
    }
}

constexpr int shifted_slices = 16;
constexpr int shifted_slice = hidden_width / shifted_slices;
constexpr int shifted_warps = 10;
constexpr int shifted_steps = 8;
constexpr int shifted_tokens = 8;
constexpr int shifted_parts = hc_coefficients + 2;
constexpr int shifted_clusters = 14;
constexpr int shifted_tile = 24;
constexpr int shifted_max = shifted_clusters * shifted_tile;

__device__ uint32_t packed_pair(const __nv_bfloat16* address) {
    return *reinterpret_cast<const uint32_t*>(address);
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

__global__ void shifted_project(MhcPrenormBatch batch, const float* weights, float* parts) {
    __shared__ alignas(16) __nv_bfloat16 tile[shifted_tokens][hc_streams * shifted_slice];
    __shared__ float sums[shifted_warps][hc_coefficients][shifted_tokens];
    __shared__ float sq[shifted_tokens][shifted_slice / 8][2];
    const int t = static_cast<int>(threadIdx.x);
    const int first = static_cast<int>(blockIdx.x) * shifted_tokens;
    const int start = static_cast<int>(blockIdx.y) * shifted_slice;
    const auto* residual = static_cast<const __nv_bfloat16*>(batch.residual);
    auto* input = static_cast<__nv_bfloat16*>(batch.input);
    constexpr int loads = shifted_tokens * hc_streams * shifted_slice / 8;
    for (int i = t; i < loads; i += shifted_warps * warp_size) {
        const int token = i / (hc_streams * shifted_slice / 8);
        const int word = i % (hc_streams * shifted_slice / 8) * 8;
        const int stream = word / shifted_slice;
        const int column = word % shifted_slice;
        const int row = min(first + token, batch.rows - 1);
        const auto* src = residual + static_cast<ptrdiff_t>(row * residual_width) +
                          static_cast<ptrdiff_t>(stream * hidden_width) + start + column;
        *reinterpret_cast<uint4*>(tile[token] + word) = *reinterpret_cast<const uint4*>(src);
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
    constexpr int chunks = shifted_slice / 8;
    const int token = t / chunks;
    const int chunk = t % chunks;
    const int row = first + token;
    if (row < batch.rows) {
        ChunkSquares squares;
        const bool pair_chunks = two_square_chunks(row, batch.rows);
        if (!pair_chunks || chunk < chunks / 2) {
            const auto* pre = batch.previous + static_cast<ptrdiff_t>(row * hc_coefficients);
            auto* collapsed = input + static_cast<ptrdiff_t>(row * hidden_width) + start;
            sum_square_chunk(tile[token], pre, collapsed, chunk * 8, squares);
            if (pair_chunks)
                sum_square_chunk(tile[token], pre, collapsed, (chunk + (chunks / 2)) * 8, squares);
        }
        sq[token][chunk][0] = squares.residual[0] + squares.residual[1];
        sq[token][chunk][1] = squares.collapsed[0] + squares.collapsed[1];
    }
    __syncthreads();
    const int out_row = first + (t / shifted_parts);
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
            for (int c = 0; c < chunks; ++c)
                value += sq[r][c][index - hc_coefficients];
        }
        const int slice = (out_row * shifted_slices) + static_cast<int>(blockIdx.y);
        parts[(slice * shifted_parts) + index] = value;
    }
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

__device__ __forceinline__ float2 shifted_unpack(uint32_t packed) {
    const auto low = static_cast<uint16_t>(packed);
    const auto high = static_cast<uint16_t>(packed >> 16U);
    float2 result;
    asm("cvt.f32.bf16 %0, %1;" : "=f"(result.x) : "h"(low));
    asm("cvt.f32.bf16 %0, %1;" : "=f"(result.y) : "h"(high));
    return result;
}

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

constexpr int mega_parts = hc_coefficients + 2;
constexpr int mega_min_splits = 16;
constexpr int mega_max_splits = 20;
constexpr int mega_target_sms = 148;
constexpr int mega_task_rows = 64;
constexpr int mega_max_split_rows = (mega_target_sms / mega_max_splits) * mega_task_rows;

int mega_splits(int rows) {
    constexpr int blocks = hidden_width / tile_k;
    const int row_tasks = (rows + mega_task_rows - 1) / mega_task_rows;
    const int target = std::clamp(mega_target_sms / row_tasks, mega_min_splits, 64);
    const int group = (blocks + target - 1) / target;
    return (blocks + group - 1) / group;
}

constexpr int mega_step = 2 * mma_k;
constexpr int mega_span = hc_streams * mega_step;
constexpr int mega_stage_steps = 2;

struct WideShiftedTile {
    uint32_t input[tile_rows][mega_span + 4];
    uint32_t weight[hc_coefficients][mega_span + 4];
};

__device__ void load_wide_shifted_tiles(const MhcPrenormBatch& batch, const float* weights,
                                        int column, WideShiftedTile (&tiles)[mega_stage_steps]) {
    const auto thread = static_cast<int>(threadIdx.x);
    const int first_row = static_cast<int>(blockIdx.x) * tile_rows;
    const auto* residual = static_cast<const __nv_bfloat16*>(batch.residual);
    constexpr int vector_width = 4;
    constexpr int step_vectors = mega_span / vector_width;
    constexpr int stage_vectors = mega_stage_steps * step_vectors;
    for (int i = thread; i < tile_rows * stage_vectors; i += block_threads) {
        const int lane = i / stage_vectors;
        const int row = first_row + lane;
        const int step = (i % stage_vectors) / step_vectors;
        const int offset = (i % step_vectors) * vector_width;
        const int route = offset / mega_step;
        const int c = offset % mega_step;
        auto* target = tiles[step].input[lane] + offset;
        uint2 packed{};
        if (row < batch.rows) {
            const auto* source = residual + static_cast<ptrdiff_t>(row * residual_width) +
                                 static_cast<ptrdiff_t>(route * hidden_width) + column +
                                 static_cast<ptrdiff_t>(step * mega_step) + c;
            packed = *reinterpret_cast<const uint2*>(source);
        }
        target[0] = packed.x << 16;
        target[1] = packed.x & 0xffff0000U;
        target[2] = packed.y << 16;
        target[3] = packed.y & 0xffff0000U;
    }
    for (int i = thread; i < hc_coefficients * stage_vectors; i += block_threads) {
        const int coefficient = i / stage_vectors;
        const int step = (i % stage_vectors) / step_vectors;
        const int offset = (i % step_vectors) * vector_width;
        const int route = offset / mega_step;
        const int c = offset % mega_step;
        const auto* source = weights + static_cast<ptrdiff_t>(coefficient * residual_width) +
                             static_cast<ptrdiff_t>(route * hidden_width) + column +
                             static_cast<ptrdiff_t>(step * mega_step) + c;
        const auto packed = *reinterpret_cast<const uint4*>(source);
        const uint32_t bits[]{packed.x, packed.y, packed.z, packed.w};
        auto* target = tiles[step].weight[coefficient] + offset;
#pragma unroll
        for (int j = 0; j < vector_width; ++j)
            target[j] = (bits[j] + 0xfffU + ((bits[j] >> 13U) & 1U)) & 0xffffe000U;
    }
}

__device__ void multiply_wide_tile(const ProjectionTile& tile,
                                   const uint32_t (&input)[tile_rows][mega_span + 4],
                                   const uint32_t (&weight)[hc_coefficients][mega_span + 4],
                                   float (&accum)[4]) {
    if (tile.row >= tile_rows)
        return;
    const int a_row = tile.row + tile.lane_group;
    const int b_row = tile.coefficient + tile.lane_group;
#pragma unroll
    for (int atom = 0; atom < mega_step; atom += mma_k) {
#pragma unroll
        for (int route = 0; route < hc_streams; ++route) {
            const int k = (route * mega_step) + atom + tile.lane_item;
            const uint32_t a[]{
                input[a_row][k],
                input[a_row + 8][k],
                input[a_row][k + 4],
                input[a_row + 8][k + 4],
            };
            const uint32_t b[]{weight[b_row][k], weight[b_row][k + 4]};
            project_tile(a, b, accum);
        }
    }
}

__global__ void wide_shifted_project(MhcPrenormBatch batch, const float* weights, float* parts) {
    __shared__ WideShiftedTile tiles[mega_stage_steps];
    __shared__ float row_squares[tile_rows][2];
    __shared__ float norm_squares[tile_rows][2];
    const int first_row = static_cast<int>(blockIdx.x) * tile_rows;
    const int split = static_cast<int>(blockIdx.y);
    const int splits = static_cast<int>(gridDim.y);
    const int blocks = hidden_width / tile_k;
    const int count = blocks / splits;
    const int remainder = blocks % splits;
    const int first = ((count * split) + min(split, remainder)) * tile_k;
    const int end = first + ((count + static_cast<int>(split < remainder)) * tile_k);
    const int thread = static_cast<int>(threadIdx.x);
    const int stat_row = thread / 8;
    const int worker = (thread % 8) / 4;
    const int pair = 2 * (thread % 4);
    const auto tile = projection_tile();
    auto* layer_input = static_cast<__nv_bfloat16*>(batch.input);
    float accum[4]{};
    float residual_sq[2]{};
    float input_sq[2]{};
    static_assert(tile_k % (mega_stage_steps * mega_step) == 0);
    const int input_row = first_row + stat_row;
    float pre[hc_streams]{};
    if (input_row < batch.rows) {
        const auto* previous = batch.previous + (static_cast<size_t>(input_row) * hc_coefficients);
#pragma unroll
        for (int route = 0; route < hc_streams; ++route)
            pre[route] = previous[route];
    }
    for (int column = first; column < end; column += mega_stage_steps * mega_step) {
        load_wide_shifted_tiles(batch, weights, column, tiles);
        __syncthreads();
#pragma unroll
        for (int step = 0; step < mega_stage_steps; ++step) {
            const auto& stage = tiles[step];
            if (input_row < batch.rows) {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int c = (worker * mma_k) + pair + half;
                    float collapsed = 0.F;
#pragma unroll
                    for (int route = 0; route < hc_streams; ++route) {
                        const float value =
                            __uint_as_float(stage.input[stat_row][(route * mega_step) + c]);
                        residual_sq[half] = __fmaf_rn(value, value, residual_sq[half]);
                        collapsed = __fmaf_rn(value, pre[route], collapsed);
                    }
                    const auto rounded = __float2bfloat16_rn(collapsed);
                    layer_input[(input_row * hidden_width) + column + (step * mega_step) + c] =
                        rounded;
                    const float value = __bfloat162float(rounded);
                    input_sq[half] = __fmaf_rn(value, value, input_sq[half]);
                }
            }
            multiply_wide_tile(tile, stage.input, stage.weight, accum);
        }
        __syncthreads();
    }
    const float residual_sum = sinkhorn_sum<1>(residual_sq[0] + residual_sq[1]);
    const float input_sum = sinkhorn_sum<1>(input_sq[0] + input_sq[1]);
    if (pair == 0) {
        row_squares[stat_row][worker] = residual_sum;
        norm_squares[stat_row][worker] = input_sum;
    }
    __syncthreads();
    auto* partial = parts + (static_cast<size_t>(split) * batch.rows * mega_parts);
    if (pair == 0 && worker == 0 && first_row + stat_row < batch.rows) {
        auto* out =
            partial + (static_cast<size_t>(first_row + stat_row) * mega_parts) + hc_coefficients;
        out[0] = row_squares[stat_row][0] + row_squares[stat_row][1];
        out[1] = norm_squares[stat_row][0] + norm_squares[stat_row][1];
    }
    const int row = first_row + tile.row + tile.lane_group;
    const int coefficient = tile.coefficient + (2 * tile.lane_item);
    if (tile.row < tile_rows && row < batch.rows) {
        partial[(row * mega_parts) + coefficient] = accum[0];
        partial[(row * mega_parts) + coefficient + 1] = accum[1];
        if (row + 8 < batch.rows) {
            partial[((row + 8) * mega_parts) + coefficient] = accum[2];
            partial[((row + 8) * mega_parts) + coefficient + 1] = accum[3];
        }
    }
}

__device__ float mega_rcp(float x) {
    float reciprocal = 0.F;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(reciprocal) : "f"(x));
    return reciprocal;
}

__device__ float mega_col_sum(float x) {
    x += __shfl_xor_sync(0xffffffffU, x, 4);
    return x + __shfl_xor_sync(0xffffffffU, x, 24);
}

__global__ void wide_shifted_finish(MhcPrenormBatch batch, MhcWeights weights, const float* parts,
                                    int splits) {
    const int row = static_cast<int>(blockIdx.x);
    const int thread = static_cast<int>(threadIdx.x);
    const int lane = thread % warp_size;
    __shared__ float inverse;
    const auto partial = [&](int split) {
        return parts + (((static_cast<size_t>(split) * batch.rows) + row) * mega_parts);
    };
    if (thread < warp_size) {
        const int coefficient = min(lane, hc_coefficients - 1);
        float dot = 0.F;
        for (int split = 0; split < splits; ++split)
            dot += partial(split)[coefficient];
        float sq = 0.F;
        if (lane < splits)
            sq = partial(lane)[hc_coefficients];
#pragma unroll
        for (int offset = 16; offset > 0; offset /= 2)
            sq += __shfl_xor_sync(0xffffffffU, sq, offset);
        const float factor =
            rsqrtf(__fmaf_rn(sq, 1.F / static_cast<float>(residual_width), rms_epsilon));
        const int group = min(coefficient / hc_streams, 2);
        float value = __fmaf_rn(dot * factor, weights.scale[group], weights.base[coefficient]);
        auto* mix = batch.current + (static_cast<size_t>(row) * hc_coefficients);
        if (lane < 8) {
            const float sigmoid = mega_rcp(1.F + __expf(-value));
            mix[lane] = lane < 4 ? sigmoid + mix_epsilon : sigmoid * 2.F;
        }
        if (lane < 8 || lane >= hc_coefficients)
            value = 0.F;
        float maximum = fmaxf(value, __shfl_xor_sync(0xffffffffU, value, 2));
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffU, maximum, 1));
        value = __expf(value - maximum);
        value = __fmaf_rn(value, mega_rcp(sinkhorn_sum<1>(value)), mix_epsilon);
        value *= mega_rcp(mega_col_sum(value) + mix_epsilon);
        for (int i = 1; i < sinkhorn_iterations; ++i) {
            value *= mega_rcp(sinkhorn_sum<1>(value) + mix_epsilon);
            value *= mega_rcp(mega_col_sum(value) + mix_epsilon);
        }
        if (lane >= 8 && lane < hc_coefficients)
            mix[lane] = value;
    }
    if (thread == 0) {
        float sq = 0.F;
        for (int split = 0; split < splits; ++split)
            sq += partial(split)[hc_coefficients + 1];
        inverse = rsqrtf(__fmaf_rn(sq, 1.F / static_cast<float>(hidden_width), rms_epsilon));
    }
    __syncthreads();
    auto* input =
        static_cast<__nv_bfloat16*>(batch.input) + (static_cast<size_t>(row) * hidden_width);
    const auto* norm = static_cast<const __nv_bfloat16*>(weights.norm);
    for (int c = thread; c < hidden_width; c += static_cast<int>(blockDim.x))
        input[c] =
            __float2bfloat16_rn((__bfloat162float(input[c]) * inverse) * __bfloat162float(norm[c]));
}
}

TargetMhcPrenorm::TargetMhcPrenorm(int device) : device_(device) {
}

void TargetMhcPrenorm::reserve(int rows) {
    const auto wide_tiles =
        std::max(static_cast<size_t>(rows) * mega_min_splits,
                 static_cast<size_t>(std::min(rows, mega_max_split_rows)) * mega_max_splits);
    const auto parts = rows <= shifted_max
                           ? static_cast<size_t>(rows) * shifted_slices * shifted_parts
                           : wide_tiles * mega_parts;
    partials_.reserve(device_, parts * sizeof(float));
}

template <int width>
void TargetMhcPrenorm::project(const MhcWeights& weights, const MhcPrenormBatch& batch) {
    const int rows = batch.rows;
    const int splits = rows <= 144 ? projection_splits : wide_projection_splits;
    reserve(rows);
    auto* dots = static_cast<float*>(partials_.data());
    const dim3 grid(static_cast<unsigned>((rows + tile_rows - 1) / tile_rows),
                    static_cast<unsigned>(splits));
    const auto* input = static_cast<const __nv_bfloat16*>(batch.residual);
    prenorm_project<width>
        <<<grid, block_threads, 0, batch.stream>>>(input, weights.projection, dots, rows);
    check_cuda(cudaGetLastError(), "Project DeepSeek mHC coefficients");
    prenorm_coefficients<width>
        <<<rows, warp_size, 0, batch.stream>>>({dots, rows, splits}, weights, batch.current);
    check_cuda(cudaGetLastError(), "Normalize DeepSeek mHC coefficients");
}

void TargetMhcPrenorm::initial(const Operators& operators, const MhcWeights& weights, void* input,
                               float* coefficients, int rows, cudaStream_t stream) {
    project<hidden_width>(weights, {input, nullptr, coefficients, input, rows, stream});
    check_cuda(
        operators.rms_norm(input, weights.norm, input, rows, hidden_width, rms_epsilon, stream),
        "Normalize DeepSeek initial attention input");
}

void TargetMhcPrenorm::delayed(const MhcWeights& weights, const MhcPrenormBatch& batch) {
    project<residual_width>(weights, batch);
    delayed_input<<<batch.rows, collapse_threads, 0, batch.stream>>>(
        batch, static_cast<const __nv_bfloat16*>(weights.norm));
    check_cuda(cudaGetLastError(), "Normalize DeepSeek delayed attention input");
}

void TargetMhcPrenorm::shifted(const MhcWeights& weights, const MhcPrenormBatch& batch) {
    reserve(batch.rows);
    auto* parts = static_cast<float*>(partials_.data());
    if (batch.rows > shifted_max) {
        const int splits = mega_splits(batch.rows);
        const auto blocks = static_cast<unsigned>((batch.rows + tile_rows - 1) / tile_rows);
        wide_shifted_project<<<dim3(blocks, static_cast<unsigned>(splits)), block_threads, 0,
                               batch.stream>>>(batch, weights.projection, parts);
        check_cuda(cudaGetLastError(), "Project wide shifted DeepSeek mHC");
        wide_shifted_finish<<<batch.rows, 128, 0, batch.stream>>>(batch, weights, parts, splits);
        check_cuda(cudaGetLastError(), "Normalize wide shifted DeepSeek mHC");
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
