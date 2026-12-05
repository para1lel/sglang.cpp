#include "sglang/model_deepseek_v41/detail/vision/kernels.h"

#include "sglang/model_deepseek_v41/checkpoint.h"
#include "sglang/model_deepseek_v41/device.h"

#include <algorithm>
#include <bit>

namespace sglang::deepseek_v41::vision {
namespace {

constexpr int threads = 256;
constexpr int qkv_width = 3 * model_width;
constexpr int rotary_pairs = head_width / 2;
constexpr int rotary_axis_pairs = rotary_pairs / 2;
constexpr int merge_area = merge_edge * merge_edge;
constexpr int rotary_positions = (max_image_rows - 3) * merge_edge;
#include "rotary_rounding.inc"
static_assert(sizeof(rotary_rounding) == rotary_positions * sizeof(uint64_t));

int blocks(int count) {
    return (count + threads - 1) / threads;
}

__device__ int linear_thread() {
    return static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
}

__global__ void convert_kernel(const float* input, Bf16* out, int count) {
    const int i = linear_thread();
    if (i < count)
        out[i] = __float2bfloat16(input[i]);
}

struct RmsInput {
    const Bf16* rows;
    const Bf16* weight;
};

__global__ void rms_kernel(RmsInput input, Bf16* out) {
    constexpr int vector = 4;
    constexpr int warp = 32;
    __shared__ float partial[threads];
    const int row = static_cast<int>(blockIdx.x) * model_width;
    const int lane = static_cast<int>(threadIdx.x);
    const int lanes = static_cast<int>(blockDim.x);
    float sums[vector]{};
    for (int col = lane * vector; col < model_width; col += lanes * vector) {
#pragma unroll
        for (int i = 0; i < vector; ++i) {
            const float x = __bfloat162float(input.rows[row + col + i]);
            sums[i] = __fadd_rn(sums[i], x * x);
        }
    }
    float total = ((sums[0] + sums[1]) + sums[2]) + sums[3];
    if (lanes > warp) {
        partial[lane] = total;
        for (int step = lanes / 2; step >= warp; step /= 2) {
            __syncthreads();
            if (lane < step) {
                total += partial[lane + step];
                partial[lane] = total;
            }
        }
    }
    if (lane < warp) {
        for (int step = warp / 2; step > 0; step /= 2)
            total += __shfl_down_sync(0xffffffff, total, step);
        if (lane == 0)
            partial[0] = rsqrtf((total / model_width) + 1e-6F);
    }
    __syncthreads();
    for (int col = lane; col < model_width; col += lanes) {
        const float x = __bfloat162float(input.rows[row + col]) * partial[0];
        out[row + col] = __float2bfloat16(x * __bfloat162float(input.weight[col]));
    }
}

enum class RotaryRounding : uint64_t {};

__device__ float apply_rotary_rounding(float coefficient, RotaryRounding rounding) {
    const auto bits = static_cast<uint64_t>(rounding);
    const int offset = static_cast<int>(bits & 1U) - static_cast<int>(bits & 2U);
    return __uint_as_float(__float_as_uint(coefficient) + static_cast<unsigned>(offset));
}

__global__ void rope_coefficients_kernel(float2* coefficients, VisionGrid grid, int count) {
    const int i = linear_thread();
    if (i < count) {
        const int row = i / rotary_pairs;
        const int pair = i % rotary_pairs;
        const int position = pair < rotary_axis_pairs ? row / grid.width : row % grid.width;
        const auto frequency_index = static_cast<unsigned>(pair % rotary_axis_pairs);
        const double exponent = static_cast<double>(frequency_index) / rotary_axis_pairs;
        const float frequency =
            1.0F / static_cast<float>(pow(static_cast<double>(rope_theta), exponent));
        const float angle = static_cast<float>(position) * frequency;
        double sine = 0.0;
        double cosine = 0.0;
        sincos(static_cast<double>(angle), &sine, &cosine);
        const auto correction = rotary_rounding[position] >> (4U * frequency_index);
        coefficients[i] = make_float2(
            apply_rotary_rounding(static_cast<float>(cosine), RotaryRounding{correction}),
            apply_rotary_rounding(static_cast<float>(sine), RotaryRounding{correction >> 2}));
    }
}

__global__ void rotate_kernel(Bf16* qkv, const float2* coefficients, int count) {
    const int i = linear_thread();
    if (i >= count)
        return;
    const int row = i / (heads * rotary_pairs);
    const int head = i / rotary_pairs % heads;
    const int pair = i % rotary_pairs;
    const float2 rope = coefficients[(row * rotary_pairs) + pair];
    Bf16* first = qkv + (static_cast<size_t>(row) * qkv_width) +
                  (static_cast<size_t>(head) * head_width) + pair;
    for (int tensor = 0; tensor < 2; ++tensor, first += model_width) {
        const float x = __bfloat162float(first[0]);
        const float y = __bfloat162float(first[rotary_pairs]);
        first[0] = __float2bfloat16(__fsub_rn(x * rope.x, y * rope.y));
        first[rotary_pairs] = __float2bfloat16(__fadd_rn(y * rope.x, x * rope.y));
    }
}

__global__ void add_kernel(Bf16* residual, const Bf16* branch, int count) {
    const int i = linear_thread();
    if (i < count)
        residual[i] = __hadd(residual[i], branch[i]);
}

__global__ void gate_kernel(const Bf16* gate_up, Bf16* out, int count) {
    const int i = linear_thread();
    if (i < count) {
        const int src = ((i / mlp_width) * mlp_width) + i;
        const float x = __bfloat162float(gate_up[src]);
        const Bf16 activated = __float2bfloat16(x / (1.0F + expf(-x)));
        out[i] = __hmul(activated, gate_up[src + mlp_width]);
    }
}

__global__ void merge_kernel(const Bf16* input, Bf16* out, VisionGrid grid, VisionGrid merged_grid,
                             int count) {
    const int i = linear_thread();
    if (i >= count)
        return;
    const int row = i / merge_width;
    const int channel = i % merge_width / merge_area;
    const int patch = i % merge_area;
    const int h = ((row / merged_grid.width) * merge_edge) + (patch / merge_edge);
    const int w = ((row % merged_grid.width) * merge_edge) + (patch % merge_edge);
    const int source = (((h * grid.width) + w) * model_width) + channel;
    out[i] = h < grid.height && w < grid.width ? input[source] : __float2bfloat16(0.0F);
}

__global__ void gelu_kernel(Bf16* input, int count) {
    const int i = linear_thread();
    if (i < count) {
        const float x = __bfloat162float(input[i]);
        input[i] = __float2bfloat16((x * 0.5F) * (1.0F + erff(x * 0.7071067811865475F)));
    }
}

struct PackedGrid {
    int width;
    int rows;
};

__global__ void pack_kernel(const Bf16* input, Boundaries boundaries, Bf16* out, PackedGrid grid) {
    const int i = linear_thread();
    const int width = grid.width;
    const int rows = grid.rows;
    if (i >= rows * hidden_width)
        return;
    const int row = i / hidden_width;
    const int col = i % hidden_width;
    const int grid_col = (row - 1) % (width + 1);
    const Bf16* source = boundaries.start;
    if (row == rows - 1) {
        source = boundaries.end;
    } else if (row > 0) {
        const int cell = (((row - 1) / (width + 1)) * width) + grid_col;
        source = grid_col == width ? boundaries.newline
                                   : input + (static_cast<size_t>(cell) * hidden_width);
    }
    out[i] = source[col];
}

}

void convert(const float* input, Bf16* out, int rows, cudaStream_t stream) {
    const int count = rows * patch_width;
    convert_kernel<<<blocks(count), threads, 0, stream>>>(input, out, count);
    check_cuda(cudaGetLastError(), "Convert DeepSeek vision patches");
}

void rms(const Bf16* input, const Bf16* weight, Bf16* out, int rows, cudaStream_t stream) {
    constexpr int reference_threads = 512;
    constexpr int warp = 32;
    const auto split_rows = std::min(std::bit_floor(static_cast<unsigned>(rows)),
                                     static_cast<unsigned>(reference_threads / warp));
    const auto width = std::min(static_cast<unsigned>(threads), reference_threads / split_rows);
    rms_kernel<<<rows, width, 0, stream>>>(RmsInput{input, weight}, out);
    check_cuda(cudaGetLastError(), "Normalize DeepSeek vision rows");
}

void rope_coefficients(float2* coefficients, VisionGrid grid, cudaStream_t stream) {
    const int count = grid.height * grid.width * rotary_pairs;
    rope_coefficients_kernel<<<blocks(count), threads, 0, stream>>>(coefficients, grid, count);
    check_cuda(cudaGetLastError(), "Generate DeepSeek vision rotary coefficients");
}

void rotate(Bf16* qkv, const float2* coefficients, int rows, cudaStream_t stream) {
    const int count = rows * heads * rotary_pairs;
    rotate_kernel<<<blocks(count), threads, 0, stream>>>(qkv, coefficients, count);
    check_cuda(cudaGetLastError(), "Rotate DeepSeek vision queries and keys");
}

void add(Bf16* residual, const Bf16* branch, int rows, cudaStream_t stream) {
    const int count = rows * model_width;
    add_kernel<<<blocks(count), threads, 0, stream>>>(residual, branch, count);
    check_cuda(cudaGetLastError(), "Add DeepSeek vision residual");
}

void gate(const Bf16* gate_up, Bf16* out, int rows, cudaStream_t stream) {
    const int count = rows * mlp_width;
    gate_kernel<<<blocks(count), threads, 0, stream>>>(gate_up, out, count);
    check_cuda(cudaGetLastError(), "Apply DeepSeek vision SiLU gate");
}

void merge(const Bf16* input, Bf16* out, VisionGrid grid, VisionGrid merged_grid,
           cudaStream_t stream) {
    const int count = merged_grid.height * merged_grid.width * merge_width;
    merge_kernel<<<blocks(count), threads, 0, stream>>>(input, out, grid, merged_grid, count);
    check_cuda(cudaGetLastError(), "Merge DeepSeek vision patches");
}

void gelu(Bf16* input, int rows, cudaStream_t stream) {
    const int count = rows * hidden_width;
    gelu_kernel<<<blocks(count), threads, 0, stream>>>(input, count);
    check_cuda(cudaGetLastError(), "Apply DeepSeek vision aligner GELU");
}

void pack(const Bf16* input, const Boundaries& boundaries, Bf16* out, VisionGrid merged_grid,
          cudaStream_t stream) {
    const int rows = (merged_grid.height * (merged_grid.width + 1)) + 2;
    pack_kernel<<<blocks(rows * hidden_width), threads, 0, stream>>>(
        input, boundaries, out, PackedGrid{merged_grid.width, rows});
    check_cuda(cudaGetLastError(), "Pack DeepSeek vision image span");
}

}
