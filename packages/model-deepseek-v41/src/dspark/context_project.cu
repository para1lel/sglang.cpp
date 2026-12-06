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
constexpr int kv_reduction_lanes = 16;
constexpr int kv_projection_rows = 4;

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

struct ContextKeyWeights {
    const uint16_t* codes;
    const uint8_t* scales;
};

__device__ unsigned decode_pair(uint16_t codes) {
    unsigned result = 0;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(result) : "h"(codes));
    return result;
}

template <int Rows, bool Vectorized>
__device__ __forceinline__ void project_kv_rows(const float* input, ContextKeyWeights weights,
                                                __nv_bfloat16* output, int row_count) {
    const auto thread = static_cast<int>(threadIdx.x);
    const auto column = (static_cast<int>(blockIdx.x) * (threads / kv_reduction_lanes)) +
                        (thread / kv_reduction_lanes);
    const auto lane = thread % kv_reduction_lanes;
    const auto row = static_cast<int>(blockIdx.y) * Rows;
    const auto* codes =
        weights.codes + (static_cast<ptrdiff_t>(column) * (hidden_width / 2)) + lane;
    const auto* scales =
        weights.scales + (static_cast<ptrdiff_t>(column / warp) * (hidden_width / warp));
    const auto* values =
        input + (static_cast<ptrdiff_t>(row) * hidden_width) + (static_cast<ptrdiff_t>(lane) * 2);
    const int available = row_count - row;
    float even[Rows]{};
    float odd[Rows]{};
#pragma unroll 4
    for (int group = 0; group < hidden_width / warp; ++group) {
        const auto pair = decode_pair(codes[static_cast<ptrdiff_t>(group) * kv_reduction_lanes]);
        const float scale = weight_scale(scales[group]);
        const float first = __uint_as_float(pair << 16) * scale;
        const float second = __uint_as_float(pair & 0xffff0000U) * scale;
#pragma unroll
        for (int i = 0; i < Rows; ++i) {
            if (i < available) {
                const auto offset = (i * hidden_width) + (group * warp);
                float2 activation;
                if constexpr (Vectorized) {
                    activation = __ldg(reinterpret_cast<const float2*>(values + offset));
                } else {
                    activation = {values[offset], values[offset + 1]};
                }
                even[i] = fmaf(activation.x, first, even[i]);
                odd[i] = fmaf(activation.y, second, odd[i]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < Rows; ++i) {
        if (i < available) {
            for (int delta = 8; delta > 0; delta /= 2) {
                even[i] += __shfl_down_sync(lanes, even[i], delta, kv_reduction_lanes);
                odd[i] += __shfl_down_sync(lanes, odd[i], delta, kv_reduction_lanes);
            }
            if (lane == 0) {
                output[((row + i) * head_width) + column] = __float2bfloat16(even[i] + odd[i]);
            }
        }
    }
}

__global__ void project_context_kv(const float* input, ContextKeyWeights weights,
                                   __nv_bfloat16* output, int row_count) {
    project_kv_rows<kv_projection_rows, false>(input, weights, output, row_count);
}

struct JoinedContextWeights {
    ContextKeyWeights banks[3];
};

__global__ void project_context_kv_joined(const float* input,
                                          const __grid_constant__ JoinedContextWeights weights,
                                          __nv_bfloat16* output, int row_count) {
    const auto bank = blockIdx.z;
    const auto offset = static_cast<ptrdiff_t>(bank) * row_count * head_width;
    project_kv_rows<kv_projection_rows, true>(input, weights.banks[bank], output + offset,
                                              row_count);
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

cudaError_t draft_quantize_context(const void* input, float* quantized, int32_t rows,
                                   cudaStream_t stream) {
    quantize_context<<<rows*(hidden_width / threads), threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(input), quantized);
    return cudaGetLastError();
}

cudaError_t draft_project_context_kv(const float* input, Matrix weight, void* output, int32_t rows,
                                     cudaStream_t stream) {
    const dim3 grid(head_width / (threads / kv_reduction_lanes),
                    (rows + kv_projection_rows - 1) / kv_projection_rows);
    project_context_kv<<<grid, threads, 0, stream>>>(
        input, {static_cast<const uint16_t*>(weight.data), weight.scales},
        static_cast<__nv_bfloat16*>(output), rows);
    return cudaGetLastError();
}

cudaError_t draft_project_context_kv_joined(const float* input, const Matrix (&weights)[3],
                                            void* output, int32_t rows, cudaStream_t stream) {
    JoinedContextWeights joined{};
    joined.banks[0] = {static_cast<const uint16_t*>(weights[0].data), weights[0].scales};
    joined.banks[1] = {static_cast<const uint16_t*>(weights[1].data), weights[1].scales};
    joined.banks[2] = {static_cast<const uint16_t*>(weights[2].data), weights[2].scales};
    const dim3 grid(head_width / (threads / kv_reduction_lanes),
                    (rows + kv_projection_rows - 1) / kv_projection_rows, 3);
    project_context_kv_joined<<<grid, threads, 0, stream>>>(
        input, joined, static_cast<__nv_bfloat16*>(output), rows);
    return cudaGetLastError();
}
}
