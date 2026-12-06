#include "sglang/ops/deepseek_v41.h"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <mma.h>
namespace sglang::deepseek_v41 {
namespace warp_projection {
bool supports(const void* input, Matrix weight, const void* output, Scalar output_type);
cudaError_t launch(const void* input, Matrix weight, void* output, int rows, cudaStream_t stream);
}
namespace {
constexpr int tile = 32;
constexpr int half_tile = 16;
constexpr int threads = 128;
constexpr int packed_vector_lanes = 16;
constexpr int packed_vector_max_width = 5120;
__device__ float static_scale(uint8_t exponent) {
    return exponent == 255 ? CUDART_NAN_F
                           : __uint_as_float(static_cast<uint32_t>(exponent) << 23) +
                                 (exponent == 0 ? 0x1p-127F : 0.0F);
}
__device__ float quantize_warp(float val) {
    float maximum = fabsf(val);
    for (int32_t d = 16; d > 0; d /= 2)
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffU, maximum, d));
    const auto scaled = __float_as_uint(fmaxf(maximum, 1.e-4F) * (1.0F / 448.0F));
    const float scale = __uint_as_float(((scaled + 0x007fffffU) & 0x7f800000U));
    return static_cast<float>(__nv_fp8_e4m3(val / scale)) * scale;
}
__device__ float load_weight(Matrix w, int32_t row, int32_t col) {
    const int64_t off = (static_cast<int64_t>(row) * w.cols) + col;
    if (w.format == WeightFormat::bf16)
        return __bfloat162float(static_cast<const __nv_bfloat16*>(w.data)[off]);
    __nv_fp8_e4m3 v{};
    v.__x = static_cast<const uint8_t*>(w.data)[off];
    return static_cast<float>(v) *
           static_scale(w.scales[(static_cast<int64_t>(row / 32) * (w.cols / 32)) + (col / 32)]);
}
__device__ void store_scalar(void* data, int64_t off, Scalar type, float v) {
    if (type == Scalar::fp32)
        static_cast<float*>(data)[off] = v;
    else
        static_cast<__nv_bfloat16*>(data)[off] = __float2bfloat16(v);
}
__global__ void tensor_linear_kernel(const __nv_bfloat16* input, Matrix w, void* output,
                                     int32_t rows, Scalar output_type) {
    using namespace nvcuda;
    __shared__ alignas(32) __nv_bfloat16 a[tile][tile];
    __shared__ alignas(32) __nv_bfloat16 b[tile][tile];
    __shared__ alignas(32) float c[tile][tile];
    const auto groups = static_cast<int32_t>(gridDim.z);
    const auto group = static_cast<int32_t>(blockIdx.z);
    const int32_t cols = w.rows / groups;
    const int32_t m = static_cast<int32_t>(blockIdx.y) * tile;
    const int32_t n = static_cast<int32_t>(blockIdx.x) * tile;
    const bool quantized = w.format == WeightFormat::mxfp8;
    const auto lane = static_cast<int32_t>(threadIdx.x % 32);
    const auto warp = static_cast<int32_t>(threadIdx.x / 32);
    const int32_t wm = (warp / 2) * half_tile;
    const int32_t wn = (warp % 2) * half_tile;
    wmma::fragment<wmma::accumulator, half_tile, half_tile, half_tile, float> acc;
    wmma::fill_fragment(acc, 0.0F);
    for (int32_t k = 0; k < w.cols; k += tile) {
        for (auto x = static_cast<int32_t>(threadIdx.x); x < tile * tile; x += threads) {
            const int32_t r = x / tile;
            const int32_t j = x % tile;
            const int32_t col = k + j;
            const float val =
                (m + r < rows && col < w.cols)
                    ? __bfloat162float(
                          input[(((static_cast<int64_t>(m + r) * groups) + group) * w.cols) + col])
                    : 0.0F;
            a[r][lane] = __float2bfloat16(quantized ? quantize_warp(val) : val);
            b[r][j] = __float2bfloat16(
                n + r < cols && col < w.cols ? load_weight(w, (group * cols) + n + r, col) : 0.0F);
        }
        __syncthreads();
        for (int32_t inner = 0; inner < tile; inner += half_tile) {
            wmma::fragment<wmma::matrix_a, half_tile, half_tile, half_tile, __nv_bfloat16,
                           wmma::row_major>
                left;
            wmma::fragment<wmma::matrix_b, half_tile, half_tile, half_tile, __nv_bfloat16,
                           wmma::col_major>
                right;
            wmma::load_matrix_sync(left, &a[wm][inner], tile);
            wmma::load_matrix_sync(right, &b[wn][inner], tile);
            wmma::mma_sync(acc, left, right, acc);
        }
        __syncthreads();
    }
    wmma::store_matrix_sync(&c[wm][wn], acc, tile, wmma::mem_row_major);
    __syncthreads();
    for (auto x = static_cast<int32_t>(threadIdx.x); x < tile * tile; x += threads) {
        const int32_t r = x / tile;
        const int32_t j = x % tile;
        if (m + r < rows && n + j < cols)
            store_scalar(output,
                         (static_cast<int64_t>(m + r) * w.rows) +
                             (static_cast<int64_t>(group) * cols) + n + j,
                         output_type, c[r][j]);
    }
}
__global__ void vector_linear_kernel(const __nv_bfloat16* input, Matrix w, void* output,
                                     int32_t rows, Scalar output_type, bool quantized) {
    const auto groups = static_cast<int32_t>(gridDim.z);
    const auto group = static_cast<int32_t>(blockIdx.z);
    const int32_t cols = w.rows / groups;
    const auto row = static_cast<int32_t>(blockIdx.y);
    const int32_t col = (static_cast<int32_t>(blockIdx.x) * (threads / 32)) +
                        (static_cast<int32_t>(threadIdx.x) / 32);
    if (col >= cols || row >= rows)
        return;
    const auto lane = static_cast<int32_t>(threadIdx.x % 32);
    const int64_t in_off = ((static_cast<int64_t>(row) * groups) + group) * w.cols;
    float sum = 0.0F;
    for (int32_t k = lane; k < w.cols; k += 32) {
        const float val = __bfloat162float(input[in_off + k]);
        sum = fmaf(quantized ? quantize_warp(val) : val, load_weight(w, (group * cols) + col, k),
                   sum);
    }
    for (int32_t d = 16; d > 0; d /= 2)
        sum += __shfl_down_sync(0xffffffffU, sum, d);
    if (lane == 0)
        store_scalar(output,
                     (static_cast<int64_t>(row) * w.rows) + (static_cast<int64_t>(group) * cols) +
                         col,
                     output_type, sum);
}
__global__ void packed_mxfp8_vector_kernel(const __nv_bfloat16* input, Matrix w,
                                           __nv_bfloat16* output, int32_t rows) {
    __shared__ float act[packed_vector_max_width];
    constexpr int cta_cols = threads / packed_vector_lanes;
    const auto groups = static_cast<int32_t>(gridDim.z);
    const auto group = static_cast<int32_t>(blockIdx.z);
    const int32_t cols = w.rows / groups;
    const auto row = static_cast<int32_t>(blockIdx.y);
    if (row >= rows)
        return;
    const auto* row_in = input + (((static_cast<int64_t>(row) * groups) + group) * w.cols);
    for (int k = static_cast<int>(threadIdx.x); k < w.cols; k += threads)
        act[k] = quantize_warp(__bfloat162float(row_in[k]));
    __syncthreads();
    const int col = (static_cast<int>(blockIdx.x) * cta_cols) +
                    (static_cast<int>(threadIdx.x) / packed_vector_lanes);
    const auto active = __ballot_sync(0xffffffffU, static_cast<int>(col < cols));
    if (col >= cols)
        return;
    const auto lane = static_cast<int>(threadIdx.x) % packed_vector_lanes;
    const int64_t w_row = (static_cast<int64_t>(group) * cols) + col;
    const auto* packed = static_cast<const uint16_t*>(w.data) + (w_row * (w.cols / 2));
    const auto* scales = w.scales + ((w_row / tile) * (w.cols / tile));
    float even = 0.0F;
    float odd = 0.0F;
#pragma unroll 4
    for (int b = 0; b < w.cols / 32; ++b) {
        unsigned pair = 0;
        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;"
            : "=r"(pair)
            : "h"(packed[(b * packed_vector_lanes) + lane]));
        const float s = static_scale(scales[b]);
        even = fmaf(act[(b * 32) + (lane * 2)], __uint_as_float(pair << 16) * s, even);
        odd = fmaf(act[(b * 32) + (lane * 2) + 1], __uint_as_float(pair & 0xffff0000U) * s, odd);
    }
    for (int d = 8; d > 0; d /= 2) {
        even += __shfl_down_sync(active, even, d, packed_vector_lanes);
        odd += __shfl_down_sync(active, odd, d, packed_vector_lanes);
    }
    if (lane == 0)
        output[(static_cast<int64_t>(row) * w.rows) + w_row] = __float2bfloat16(even + odd);
}
struct LinearTypes {
    Scalar input;
    Scalar output;
};
cudaError_t launch_linear(const void* input, Matrix w, void* output, int32_t rows, int32_t groups,
                          LinearTypes types, cudaStream_t stream) {
    const Scalar input_type = types.input;
    const Scalar output_type = types.output;
    if (rows == 0)
        return cudaSuccess;
    const bool quantized = w.format == WeightFormat::mxfp8;
    if (rows < 0 || groups <= 0 || groups > 65535 || input == nullptr || w.data == nullptr ||
        output == nullptr || w.rows <= 0 || w.cols <= 0 || w.rows % groups != 0 ||
        input_type != Scalar::bf16 || (quantized && (w.scales == nullptr || w.cols % 32 != 0)))
        return cudaErrorInvalidValue;
    const int32_t cols = w.rows / groups;
    if (groups == 1 && rows >= expert_tensor_min_rows && rows < 128 &&
        warp_projection::supports(input, w, output, output_type))
        return warp_projection::launch(input, w, output, rows, stream);
    const auto* in = static_cast<const __nv_bfloat16*>(input);
    if (rows < expert_tensor_min_rows && cols >= 256 && output_type == Scalar::bf16 && quantized &&
        w.cols <= packed_vector_max_width && reinterpret_cast<uintptr_t>(w.data) % 2 == 0) {
        constexpr int cta_cols = threads / packed_vector_lanes;
        packed_mxfp8_vector_kernel<<<dim3(((cols - 1) / cta_cols) + 1, rows, groups), threads, 0,
                                     stream>>>(in, w, static_cast<__nv_bfloat16*>(output), rows);
        return cudaGetLastError();
    }
    if (rows < expert_tensor_min_rows)
        vector_linear_kernel<<<dim3(((cols - 1) / (threads / 32)) + 1, rows, groups), threads, 0,
                               stream>>>(in, w, output, rows, output_type, quantized);
    else
        tensor_linear_kernel<<<dim3(((cols - 1) / tile) + 1, ((rows - 1) / tile) + 1, groups),
                               threads, 0, stream>>>(in, w, output, rows, output_type);
    return cudaGetLastError();
}
}
cudaError_t linear(const void* input, Matrix weight, void* output, int32_t rows, Scalar input_type,
                   Scalar output_type, cudaStream_t stream) {
    return launch_linear(input, weight, output, rows, 1, {input_type, output_type}, stream);
}
cudaError_t grouped_linear_compact(const void* input, Matrix weight, void* output, int32_t rows,
                                   int32_t groups, cudaStream_t stream) {
    return launch_linear(input, weight, output, rows, groups, {Scalar::bf16, Scalar::bf16}, stream);
}
}
