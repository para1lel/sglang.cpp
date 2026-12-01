#include "sglang/model_deepseek_v41/detail/dspark/kernels.h"
#include "sglang/model_deepseek_v41/checkpoint.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace sglang::deepseek_v41 {
namespace {

constexpr int width = 3 * hidden_width;
constexpr int warp = 32;
constexpr int threads = 256;
constexpr unsigned lanes = 0xffffffffU;

__global__ void quantize_context(const __nv_bfloat16* input, float* quantized) {
    const auto offset = static_cast<int>((blockIdx.x * threads) + threadIdx.x);
    const float value = __bfloat162float(input[offset]);
    float maximum = fabsf(value);
    for (int delta = 16; delta > 0; delta /= 2) {
        maximum = fmaxf(maximum, __shfl_xor_sync(lanes, maximum, delta));
    }
    const unsigned scaled = __float_as_uint(fmaxf(maximum, 1.e-4F) * (1.0F / 448.0F));
    const float scale = __uint_as_float((scaled + 0x007fffffU) & 0x7f800000U);
    quantized[offset] = static_cast<float>(__nv_fp8_e4m3(value / scale)) * scale;
}

__device__ float weight_scale(uint8_t exponent) {
    return exponent == 255 ? CUDART_NAN_F
                           : __uint_as_float(static_cast<unsigned>(exponent) << 23) +
                                 (exponent == 0 ? 0x1p-127F : 0.0F);
}

struct ContextWeights {
    const uint8_t* codes;
    const uint8_t* scales;
};

template <int Rows>
__global__ void project_context(const float* input, ContextWeights weights, __nv_bfloat16* output,
                                int row_count) {
    const auto column = static_cast<int>((blockIdx.x * (threads / warp)) + (threadIdx.x / warp));
    const auto lane = static_cast<int>(threadIdx.x % warp);
    const auto row = static_cast<int>(blockIdx.y) * Rows;
    const auto code_offset = (column * width) + lane;
    const auto scale_offset = (column / warp) * (width / warp);
    const auto value_offset = (row * width) + lane;
    const auto* codes = weights.codes + code_offset;
    const auto* scale = weights.scales + scale_offset;
    const auto* values = input + value_offset;
    float sums[Rows]{};
    const int available = row_count - row;
#pragma unroll 4
    for (int group = 0; group < width / warp; ++group) {
        __nv_fp8_e4m3 weight{};
        const auto group_offset = group * warp;
        weight.__x = codes[group_offset];
        const float w = static_cast<float>(weight) * weight_scale(scale[group]);
#pragma unroll
        for (int i = 0; i < Rows; ++i) {
            if (i < available) {
                const auto offset = (i * width) + group_offset;
                sums[i] = fmaf(values[offset], w, sums[i]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < Rows; ++i) {
        if (i < available) {
            for (int delta = 16; delta > 0; delta /= 2) {
                sums[i] += __shfl_down_sync(lanes, sums[i], delta);
            }
            if (lane == 0) {
                output[((row + i) * hidden_width) + column] = __float2bfloat16(sums[i]);
            }
        }
    }
}

template <int Rows>
void project(const float* input, Matrix weight, __nv_bfloat16* output, int rows,
             cudaStream_t stream) {
    const dim3 grid(hidden_width / (threads / warp), (rows + Rows - 1) / Rows);
    project_context<Rows><<<grid, threads, 0, stream>>>(
        input, {static_cast<const uint8_t*>(weight.data), weight.scales}, output, rows);
}

}

cudaError_t draft_project_context(const void* input, Matrix weight, void* output, float* quantized,
                                  int32_t rows, cudaStream_t stream) {
    quantize_context<<<rows*(width / threads), threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(input), quantized);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) {
        return error;
    }
    auto* const result = static_cast<__nv_bfloat16*>(output);
    if (rows >= 8) {
        project<8>(quantized, weight, result, rows, stream);
    } else if (rows >= 2) {
        project<4>(quantized, weight, result, rows, stream);
    } else {
        project<1>(quantized, weight, result, rows, stream);
    }
    return cudaGetLastError();
}

}
