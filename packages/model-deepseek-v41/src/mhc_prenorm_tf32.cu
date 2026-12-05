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

size_t TargetMhcPrenorm::wide_partial_count(int rows) {
    const auto wide_tiles =
        std::max(static_cast<size_t>(rows) * mega_min_splits,
                 static_cast<size_t>(std::min(rows, mega_max_split_rows)) * mega_max_splits);
    return wide_tiles * mega_parts;
}

void TargetMhcPrenorm::wide_shifted(const MhcWeights& weights, const MhcPrenormBatch& batch) {
    auto* parts = static_cast<float*>(partials_.data());
    const int splits = mega_splits(batch.rows);
    const auto blocks = static_cast<unsigned>((batch.rows + tile_rows - 1) / tile_rows);
    wide_shifted_project<<<dim3(blocks, static_cast<unsigned>(splits)), block_threads, 0,
                           batch.stream>>>(batch, weights.projection, parts);
    check_cuda(cudaGetLastError(), "Project wide shifted DeepSeek mHC");
    wide_shifted_finish<<<batch.rows, 128, 0, batch.stream>>>(batch, weights, parts, splits);
    check_cuda(cudaGetLastError(), "Normalize wide shifted DeepSeek mHC");
}

}
