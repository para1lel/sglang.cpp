#include "sglang/model_deepseek_v41/core.h"
#include <cutlass/gemm/device/gemm.h>
#include <algorithm>
#include <bit>
#include <stdexcept>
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
using Element = cutlass::bfloat16_t;
using Row = cutlass::layout::RowMajor;
using Column = cutlass::layout::ColumnMajor;
using Output = cutlass::epilogue::thread::LinearCombination<Element, 8, float, float>;
using Swizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
template <int alignment, int tile_m, int tile_n>
using Gemm = cutlass::gemm::device::Gemm<
    Element, Row, Element, Column, Element, Row, float, cutlass::arch::OpClassTensorOp,
    cutlass::arch::Sm80, cutlass::gemm::GemmShape<tile_m, tile_n, 32>,
    cutlass::gemm::GemmShape<32, 32, 32>, cutlass::gemm::GemmShape<16, 8, 16>, Output, Swizzle, 3,
    alignment, alignment>;
template <typename Kernel>
void run_gemm(const Bf16* input, const Projection& projection, Bf16* out, int rows,
              cudaStream_t stream) {
    const auto& w = projection.weight;
    const auto* bias = reinterpret_cast<const Element*>(projection.bias);
    auto* output = reinterpret_cast<Element*>(out);
    const typename Kernel::Arguments args{
        {rows, w.rows, w.cols},
        {reinterpret_cast<const Element*>(input), w.cols},
        {static_cast<const Element*>(w.data), w.cols},
        {bias != nullptr ? bias : output, bias != nullptr ? 0 : w.rows},
        {output, w.rows},
        {1.0F, bias != nullptr ? 1.0F : 0.0F},
    };
    const auto status = Kernel{}(args, nullptr, stream);
    if (status != cutlass::Status::kSuccess)
        throw std::runtime_error(std::string("Project vision rows: ") +
                                 cutlassGetStatusString(status));
}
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
    const Bf16 *rows, *weight;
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
struct RotarySample {
    float coeff;
    uint64_t bits;
};
__device__ float apply_rotary_rounding(RotarySample sample) {
    const int off = static_cast<int>(sample.bits & 1U) - static_cast<int>(sample.bits & 2U);
    return __uint_as_float(__float_as_uint(sample.coeff) + static_cast<unsigned>(off));
}
__global__ void rope_coefficients_kernel(float2* coefficients, VisionGrid grid, int count) {
    const int i = linear_thread();
    if (i >= count)
        return;
    const int row = i / rotary_pairs;
    const int pair = i % rotary_pairs;
    const int pos = pair < rotary_axis_pairs ? row / grid.width : row % grid.width;
    const auto fidx = static_cast<unsigned>(pair % rotary_axis_pairs);
    const float freq =
        1.0F / static_cast<float>(pow(static_cast<double>(rope_theta),
                                      static_cast<double>(fidx) / rotary_axis_pairs));
    double s = 0.0;
    double c = 0.0;
    sincos(static_cast<double>(static_cast<float>(pos) * freq), &s, &c);
    const auto corr = rotary_rounding[pos] >> (4U * fidx);
    coefficients[i] = make_float2(apply_rotary_rounding({static_cast<float>(c), corr}),
                                  apply_rotary_rounding({static_cast<float>(s), corr >> 2}));
}
__global__ void rotate_kernel(Bf16* qkv, const float2* coefficients, int count) {
    const int i = linear_thread();
    if (i >= count)
        return;
    const int row = i / (heads * rotary_pairs);
    const int head = i / rotary_pairs % heads;
    const int pair = i % rotary_pairs;
    const float2 r = coefficients[(row * rotary_pairs) + pair];
    Bf16* first = qkv + (static_cast<size_t>(row) * qkv_width) +
                  (static_cast<size_t>(head) * head_width) + pair;
    for (int t = 0; t < 2; ++t, first += model_width) {
        const float x = __bfloat162float(first[0]);
        const float y = __bfloat162float(first[rotary_pairs]);
        first[0] = __float2bfloat16(__fsub_rn(x * r.x, y * r.y));
        first[rotary_pairs] = __float2bfloat16(__fadd_rn(y * r.x, x * r.y));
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
        out[i] = __hmul(__float2bfloat16(x / (1.0F + expf(-x))), gate_up[src + mlp_width]);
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
    const int src = (((h * grid.width) + w) * model_width) + channel;
    out[i] = h < grid.height && w < grid.width ? input[src] : __float2bfloat16(0.0F);
}
__global__ void gelu_kernel(Bf16* input, int count) {
    const int i = linear_thread();
    if (i < count) {
        const float x = __bfloat162float(input[i]);
        input[i] = __float2bfloat16((x * 0.5F) * (1.0F + erff(x * 0.7071067811865475F)));
    }
}
struct PackedGrid {
    int width, rows;
};
__global__ void pack_kernel(const Bf16* input, Boundaries boundaries, Bf16* out, PackedGrid grid) {
    const int i = linear_thread();
    if (i >= grid.rows * hidden_width)
        return;
    const int row = i / hidden_width;
    const int col = i % hidden_width;
    const int grid_col = (row - 1) % (grid.width + 1);
    const Bf16* src = boundaries.start;
    if (row == grid.rows - 1) {
        src = boundaries.end;
    } else if (row > 0) {
        const int cell = (((row - 1) / (grid.width + 1)) * grid.width) + grid_col;
        src = grid_col == grid.width ? boundaries.newline
                                     : input + (static_cast<size_t>(cell) * hidden_width);
    }
    out[i] = src[col];
}
}
void project(const Bf16* input, const Projection& projection, Bf16* out, int rows,
             cudaStream_t stream) {
    if (projection.weight.cols == patch_width)
        run_gemm<Gemm<4, 64, 64>>(input, projection, out, rows, stream);
    else if (rows <= 32)
        run_gemm<Gemm<8, 32, 128>>(input, projection, out, rows, stream);
    else
        run_gemm<Gemm<8, 64, 64>>(input, projection, out, rows, stream);
}
void convert(const float* input, Bf16* out, int rows, cudaStream_t stream) {
    const int n = rows * patch_width;
    convert_kernel<<<blocks(n), threads, 0, stream>>>(input, out, n);
    check_cuda(cudaGetLastError());
}
void rms(const Bf16* input, const Bf16* weight, Bf16* out, int rows, cudaStream_t stream) {
    constexpr int ref = 512;
    constexpr int warp = 32;
    const auto split =
        std::min(std::bit_floor(static_cast<unsigned>(rows)), static_cast<unsigned>(ref / warp));
    const auto width = std::min(static_cast<unsigned>(threads), ref / split);
    rms_kernel<<<rows, width, 0, stream>>>(RmsInput{input, weight}, out);
    check_cuda(cudaGetLastError());
}
void rope_coefficients(float2* coefficients, VisionGrid grid, cudaStream_t stream) {
    const int n = grid.height * grid.width * rotary_pairs;
    rope_coefficients_kernel<<<blocks(n), threads, 0, stream>>>(coefficients, grid, n);
    check_cuda(cudaGetLastError());
}
void rotate(Bf16* qkv, const float2* coefficients, int rows, cudaStream_t stream) {
    const int n = rows * heads * rotary_pairs;
    rotate_kernel<<<blocks(n), threads, 0, stream>>>(qkv, coefficients, n);
    check_cuda(cudaGetLastError());
}
void add(Bf16* residual, const Bf16* branch, int rows, cudaStream_t stream) {
    const int n = rows * model_width;
    add_kernel<<<blocks(n), threads, 0, stream>>>(residual, branch, n);
    check_cuda(cudaGetLastError());
}
void gate(const Bf16* gate_up, Bf16* out, int rows, cudaStream_t stream) {
    const int n = rows * mlp_width;
    gate_kernel<<<blocks(n), threads, 0, stream>>>(gate_up, out, n);
    check_cuda(cudaGetLastError());
}
void merge(const Bf16* input, Bf16* out, VisionGrid grid, VisionGrid merged_grid,
           cudaStream_t stream) {
    const int n = merged_grid.height * merged_grid.width * merge_width;
    merge_kernel<<<blocks(n), threads, 0, stream>>>(input, out, grid, merged_grid, n);
    check_cuda(cudaGetLastError());
}
void gelu(Bf16* input, int rows, cudaStream_t stream) {
    const int n = rows * hidden_width;
    gelu_kernel<<<blocks(n), threads, 0, stream>>>(input, n);
    check_cuda(cudaGetLastError());
}
void pack(const Bf16* input, const Boundaries& boundaries, Bf16* out, VisionGrid merged_grid,
          cudaStream_t stream) {
    const int rows = (merged_grid.height * (merged_grid.width + 1)) + 2;
    pack_kernel<<<blocks(rows * hidden_width), threads, 0, stream>>>(
        input, boundaries, out, PackedGrid{merged_grid.width, rows});
    check_cuda(cudaGetLastError());
}
}
