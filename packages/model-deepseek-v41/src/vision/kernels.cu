#include "sglang/model_deepseek_v41/core.h"
#include <cutlass/gemm/device/gemm.h>
#include <algorithm>
#include <bit>
#include <stdexcept>
namespace sglang::deepseek_v41::vision {
namespace {
constexpr int threads = 256, qkv_width = 3 * model_width, rotary_pairs = head_width / 2,
              rotary_axis_pairs = rotary_pairs / 2, merge_area = merge_edge * merge_edge,
              rotary_positions = (max_image_rows - 3) * merge_edge;
#include "rotary_rounding.inc"
static_assert(sizeof(rotary_rounding) == rotary_positions * sizeof(uint64_t));
using Element = cutlass::bfloat16_t;
template <int alignment, int tile_m, int tile_n>
using Gemm = cutlass::gemm::device::Gemm<
    Element, cutlass::layout::RowMajor, Element, cutlass::layout::ColumnMajor, Element,
    cutlass::layout::RowMajor, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<tile_m, tile_n, 32>, cutlass::gemm::GemmShape<32, 32, 32>,
    cutlass::gemm::GemmShape<16, 8, 16>,
    cutlass::epilogue::thread::LinearCombination<Element, 8, float, float>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 3, alignment, alignment>;
template <typename Kernel>
void run_gemm(const Bf16* input, const Projection& p, Bf16* out, int rows, cudaStream_t stream) {
    const auto& w = p.weight;
    const auto* bias = reinterpret_cast<const Element*>(p.bias);
    auto* output = reinterpret_cast<Element*>(out);
    const typename Kernel::Arguments args{
        {rows, w.rows, w.cols},
        {reinterpret_cast<const Element*>(input), w.cols},
        {static_cast<const Element*>(w.data), w.cols},
        {bias != nullptr ? bias : output, bias != nullptr ? 0 : w.rows},
        {output, w.rows},
        {1.0F, bias != nullptr ? 1.0F : 0.0F},
    };
    if (const auto s = Kernel{}(args, nullptr, stream); s != cutlass::Status::kSuccess)
        throw std::runtime_error(std::string("Project vision rows: ") + cutlassGetStatusString(s));
}
template <typename Kernel, typename... Args>
void launch_1d(Kernel kernel, int n, cudaStream_t stream, Args... args) {
    kernel<<<(n + threads - 1) / threads, threads, 0, stream>>>(args...);
    check_cuda(cudaGetLastError());
}
__device__ int tid1d() {
    return static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
}
__global__ void convert_kernel(const float* in, Bf16* out, int n) {
    if (const int i = tid1d(); i < n)
        out[i] = __float2bfloat16(in[i]);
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
            if (lane < step)
                partial[lane] = total += partial[lane + step];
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
__device__ float2 round_rotary(float2 cs, uint64_t corr) {
    const int cx = static_cast<int>(corr & 1U) - static_cast<int>(corr & 2U);
    const int cy = static_cast<int>((corr >> 2) & 1U) - static_cast<int>((corr >> 2) & 2U);
    return make_float2(__uint_as_float(__float_as_uint(cs.x) + static_cast<unsigned>(cx)),
                       __uint_as_float(__float_as_uint(cs.y) + static_cast<unsigned>(cy)));
}
__global__ void rope_coefficients_kernel(float2* coeff, VisionGrid grid, int n) {
    const int i = tid1d();
    if (i >= n)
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
    coeff[i] = round_rotary(make_float2(static_cast<float>(c), static_cast<float>(s)), corr);
}
__global__ void rotate_kernel(Bf16* qkv, const float2* coeff, int n) {
    const int i = tid1d();
    if (i >= n)
        return;
    const int row = i / (heads * rotary_pairs);
    const int head = i / rotary_pairs % heads;
    const int pair = i % rotary_pairs;
    const float2 r = coeff[(row * rotary_pairs) + pair];
    Bf16* first = qkv + (static_cast<size_t>(row) * qkv_width) +
                  (static_cast<size_t>(head) * head_width) + pair;
    for (int t = 0; t < 2; ++t, first += model_width) {
        const float x = __bfloat162float(first[0]);
        const float y = __bfloat162float(first[rotary_pairs]);
        first[0] = __float2bfloat16(__fsub_rn(x * r.x, y * r.y));
        first[rotary_pairs] = __float2bfloat16(__fadd_rn(y * r.x, x * r.y));
    }
}
__global__ void add_kernel(Bf16* res, const Bf16* br, int n) {
    if (const int i = tid1d(); i < n)
        res[i] = __hadd(res[i], br[i]);
}
__global__ void gate_kernel(const Bf16* gu, Bf16* out, int n) {
    if (const int i = tid1d(); i < n) {
        const int src = ((i / mlp_width) * mlp_width) + i;
        const float x = __bfloat162float(gu[src]);
        out[i] = __hmul(__float2bfloat16(x / (1.0F + expf(-x))), gu[src + mlp_width]);
    }
}
__global__ void merge_kernel(const Bf16* in, Bf16* out, VisionGrid g, VisionGrid mg, int n) {
    const int i = tid1d();
    if (i >= n)
        return;
    const int row = i / merge_width;
    const int ch = i % merge_width / merge_area;
    const int p = i % merge_area;
    const int h = ((row / mg.width) * merge_edge) + (p / merge_edge);
    const int w = ((row % mg.width) * merge_edge) + (p % merge_edge);
    out[i] = h < g.height && w < g.width ? in[(((h * g.width) + w) * model_width) + ch]
                                         : __float2bfloat16(0.0F);
}
__global__ void gelu_kernel(Bf16* in, int n) {
    if (const int i = tid1d(); i < n) {
        const float x = __bfloat162float(in[i]);
        in[i] = __float2bfloat16((x * 0.5F) * (1.0F + erff(x * 0.7071067811865475F)));
    }
}
struct PackedGrid {
    int width, rows;
};
__global__ void pack_kernel(const Bf16* in, Boundaries b, Bf16* out, PackedGrid g) {
    const int i = tid1d();
    if (i >= g.rows * hidden_width)
        return;
    const int row = i / hidden_width;
    const int col = i % hidden_width;
    const int gcol = (row - 1) % (g.width + 1);
    const Bf16* src = b.start;
    if (row == g.rows - 1) {
        src = b.end;
    } else if (row > 0) {
        const int cell = (((row - 1) / (g.width + 1)) * g.width) + gcol;
        src = gcol == g.width ? b.newline : in + (static_cast<size_t>(cell) * hidden_width);
    }
    out[i] = src[col];
}
}
void project(const Bf16* in, const Projection& p, Bf16* out, int rows, cudaStream_t stream) {
    if (p.weight.cols == patch_width)
        run_gemm<Gemm<4, 64, 64>>(in, p, out, rows, stream);
    else if (rows <= 32)
        run_gemm<Gemm<8, 32, 128>>(in, p, out, rows, stream);
    else
        run_gemm<Gemm<8, 64, 64>>(in, p, out, rows, stream);
}
void convert(const float* in, Bf16* out, int rows, cudaStream_t stream) {
    launch_1d(convert_kernel, rows * patch_width, stream, in, out, rows * patch_width);
}
void rms(const Bf16* in, const Bf16* weight, Bf16* out, int rows, cudaStream_t stream) {
    constexpr int ref = 512;
    constexpr int warp = 32;
    const auto split =
        std::min(std::bit_floor(static_cast<unsigned>(rows)), static_cast<unsigned>(ref / warp));
    rms_kernel<<<rows, std::min(static_cast<unsigned>(threads), ref / split), 0, stream>>>(
        RmsInput{in, weight}, out);
    check_cuda(cudaGetLastError());
}
void rope_coefficients(float2* coeff, VisionGrid grid, cudaStream_t stream) {
    const int n = grid.height * grid.width * rotary_pairs;
    launch_1d(rope_coefficients_kernel, n, stream, coeff, grid, n);
}
void rotate(Bf16* qkv, const float2* coeff, int rows, cudaStream_t stream) {
    const int n = rows * heads * rotary_pairs;
    launch_1d(rotate_kernel, n, stream, qkv, coeff, n);
}
void add(Bf16* res, const Bf16* br, int rows, cudaStream_t stream) {
    launch_1d(add_kernel, rows * model_width, stream, res, br, rows * model_width);
}
void gate(const Bf16* gu, Bf16* out, int rows, cudaStream_t stream) {
    launch_1d(gate_kernel, rows * mlp_width, stream, gu, out, rows * mlp_width);
}
void merge(const Bf16* in, Bf16* out, VisionGrid g, VisionGrid mg, cudaStream_t stream) {
    const int n = mg.height * mg.width * merge_width;
    launch_1d(merge_kernel, n, stream, in, out, g, mg, n);
}
void gelu(Bf16* in, int rows, cudaStream_t stream) {
    launch_1d(gelu_kernel, rows * hidden_width, stream, in, rows * hidden_width);
}
void pack(const Bf16* in, const Boundaries& b, Bf16* out, VisionGrid mg, cudaStream_t stream) {
    const int rows = (mg.height * (mg.width + 1)) + 2;
    launch_1d(pack_kernel, rows * hidden_width, stream, in, b, out, PackedGrid{mg.width, rows});
}
}
