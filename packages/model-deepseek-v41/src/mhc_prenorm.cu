#include "sglang/model_deepseek_v41/detail/mhc_prenorm.h"

#include "sglang/model_deepseek_v41/detail/operators.h"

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
    const int first_tile = ((width / tile_k) * split) / splits;
    const int last_tile = ((width / tile_k) * (split + 1)) / splits;
    const int thread = static_cast<int>(threadIdx.x);
    const auto tile = projection_tile();
    float accum[4]{};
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
            weight[row][column] = tf32(weights[(row * residual_width) + start + column]);
        }
        __syncthreads();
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
    if (tile.row >= tile_rows)
        return;
    const int row = block_row + tile.row + tile.lane_group;
    const int column = tile.coefficient + (2 * tile.lane_item);
    auto* partial = dots + (static_cast<size_t>(split) * rows * hc_coefficients);
    if (row < rows) {
        partial[(row * hc_coefficients) + column] = accum[0];
        partial[(row * hc_coefficients) + column + 1] = accum[1];
    }
    if (row + 8 < rows) {
        partial[((row + 8) * hc_coefficients) + column] = accum[2];
        partial[((row + 8) * hc_coefficients) + column + 1] = accum[3];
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
                                     const __nv_bfloat16* input, float* coefficients) {
    const int row = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    float dot = 0.0F;
    const int coefficient = lane % hc_coefficients;
    for (int split = 0; split < partials.splits; ++split) {
        const int entry = (split * partials.rows) + row;
        dot += partials.dots[(entry * hc_coefficients) + coefficient];
    }
    const auto* values = input + (static_cast<size_t>(row) * width);
    float sumsq = 0.0F;
    for (int column = lane; column < width; column += warp_size) {
        const float value = __bfloat162float(values[column]);
        sumsq = fmaf(value, value, sumsq);
    }
    for (int offset = warp_size / 2; offset > 0; offset /= 2) {
        sumsq += __shfl_xor_sync(0xffffffffU, sumsq, offset);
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

}

TargetMhcPrenorm::TargetMhcPrenorm(int device) : device_(device) {
}

void TargetMhcPrenorm::reserve(int rows) {
    const int splits = rows <= 144 ? projection_splits : wide_projection_splits;
    partials_.reserve(device_,
                      static_cast<size_t>(rows) * splits * hc_coefficients * sizeof(float));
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
        <<<rows, warp_size, 0, batch.stream>>>({dots, rows, splits}, weights, input, batch.current);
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

size_t TargetMhcPrenorm::device_bytes() const noexcept {
    return partials_.size();
}

}
