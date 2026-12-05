#include "sglang/ops/deepseek_v41.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>

namespace sglang::deepseek_v41 {
namespace {

constexpr int32_t threads = 256;

int32_t blocks_for(int64_t elements) {
    return static_cast<int32_t>(
        elements > static_cast<int64_t>(threads) * 65535 ? 65535 : ((elements - 1) / threads) + 1);
}

__global__ void gather_kernel(const __nv_bfloat16* input, const int32_t* ids, __nv_bfloat16* output,
                              int32_t rows, int32_t width, int32_t source_rows) {
    const int64_t elements = static_cast<int64_t>(rows) * width;
    for (int64_t i = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x; i < elements;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int32_t row = ids[i / width];
        output[i] = row >= 0 && row < source_rows
                        ? input[(static_cast<int64_t>(row) * width) + (i % width)]
                        : __float2bfloat16(0.0F);
    }
}

template <typename T> struct RmsInput {
    const T* values;
    const __nv_bfloat16* weight;
};

template <typename T>
__global__ void rms_kernel(RmsInput<T> input, __nv_bfloat16* output, int32_t width, float epsilon) {
    __shared__ float sums[threads / 32];
    const int64_t base = static_cast<int64_t>(blockIdx.x) * width;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) % 32;
    const int32_t warp = static_cast<int32_t>(threadIdx.x) / 32;
    float sum = 0.0F;
    for (auto i = static_cast<int32_t>(threadIdx.x); i < width; i += threads) {
        const auto v = static_cast<float>(input.values[base + i]);
        sum = fmaf(v, v, sum);
    }
    for (int32_t delta = 16; delta > 0; delta /= 2) {
        sum += __shfl_down_sync(0xffffffffU, sum, delta);
    }
    if (lane == 0) {
        sums[warp] = sum;
    }
    __syncthreads();
    if (warp == 0) {
        sum = lane < threads / 32 ? sums[lane] : 0.0F;
        for (int32_t delta = 16; delta > 0; delta /= 2) {
            sum += __shfl_down_sync(0xffffffffU, sum, delta);
        }
        if (lane == 0) {
            sums[0] = rsqrtf((sum / static_cast<float>(width)) + epsilon);
        }
    }
    __syncthreads();
    for (auto i = static_cast<int32_t>(threadIdx.x); i < width; i += threads) {
        const float w = input.weight == nullptr ? 1.0F : __bfloat162float(input.weight[i]);
        output[base + i] =
            __float2bfloat16(static_cast<float>(input.values[base + i]) * sums[0] * w);
    }
}

struct RotaryShape {
    int64_t elements;
    int32_t heads;
    int32_t width;
    int32_t rotary_width;
};

__global__ void rope_kernel(__nv_bfloat16* input, const float* frequencies,
                            const int32_t* positions, RotaryShape shape, bool inverse) {
    const int32_t pairs = shape.rotary_width / 2;
    for (int64_t i = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
         i < shape.elements; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t pair = i % pairs;
        const int64_t row = i / pairs / shape.heads;
        const int64_t offset =
            ((i / pairs) * shape.width) + shape.width - shape.rotary_width + (pair * 2);
        const float angle = static_cast<float>(positions[row]) * frequencies[pair];
        float sine = NAN;
        float cosine = NAN;
        sincosf(angle, &sine, &cosine);
        const float x = __bfloat162float(input[offset]);
        const float y = __bfloat162float(input[offset + 1]);
        sine = inverse ? -sine : sine;
        input[offset] = __float2bfloat16((x * cosine) - (y * sine));
        input[offset + 1] = __float2bfloat16((x * sine) + (y * cosine));
    }
}

__global__ void quantize_kernel(__nv_bfloat16* input, int64_t elements) {
    for (int64_t i = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x; i < elements;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const float value = __bfloat162float(input[i]);
        float maximum = fabsf(value);
        for (int32_t delta = 16; delta > 0; delta /= 2) {
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffU, maximum, delta));
        }
        const uint32_t scaled = __float_as_uint(fmaxf(maximum, 1.e-4F) * (1.0F / 448.0F));
        const float scale = __uint_as_float((scaled + 0x007fffffU) & 0x7f800000U);
        input[i] = __float2bfloat16(static_cast<float>(__nv_fp8_e4m3(value / scale)) * scale);
    }
}

__global__ void add_kernel(__nv_bfloat16* destination, const __nv_bfloat16* source,
                           int64_t elements) {
    for (int64_t i = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x; i < elements;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        destination[i] =
            __float2bfloat16(__bfloat162float(destination[i]) + __bfloat162float(source[i]));
    }
}

struct SwiGluInput {
    const __nv_bfloat16* gate;
    const __nv_bfloat16* up;
    const float* weights;
    int64_t elements;
    int32_t width;
    float limit;
};

__global__ void swiglu_kernel(SwiGluInput input, __nv_bfloat16* output) {
    for (int64_t i = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
         i < input.elements; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        float g = __bfloat162float(input.gate[i]);
        float u = __bfloat162float(input.up[i]);
        if (input.limit > 0.0F) {
            g = fminf(g, input.limit);
            u = fminf(fmaxf(u, -input.limit), input.limit);
        }
        const float w = input.weights == nullptr ? 1.0F : input.weights[i / input.width];
        output[i] = __float2bfloat16((g / (1.0F + expf(-g))) * u * w);
    }
}

}

cudaError_t embedding(const void* table, int32_t vocabulary, int32_t width, const int32_t* tokens,
                      void* output, int32_t rows, cudaStream_t stream) {
    if (rows == 0) {
        return cudaSuccess;
    }
    if (rows < 0 || width <= 0 || vocabulary <= 0 || table == nullptr || tokens == nullptr ||
        output == nullptr) {
        return cudaErrorInvalidValue;
    }
    gather_kernel<<<blocks_for(static_cast<int64_t>(rows) * width), threads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(table), tokens, static_cast<__nv_bfloat16*>(output), rows,
        width, vocabulary);
    return cudaGetLastError();
}

cudaError_t gather_rows(const void* input, const int32_t* indices, void* output, int32_t rows,
                        int32_t width, cudaStream_t stream) {
    return embedding(input, INT32_MAX, width, indices, output, rows, stream);
}

template <typename T>
static cudaError_t normalize_rows(const T* input, const void* weight, void* output, int32_t rows,
                                  int32_t width, float epsilon, cudaStream_t stream) {
    if (rows == 0) {
        return cudaSuccess;
    }
    if (rows < 0 || width <= 0 || !(epsilon > 0.0F) || input == nullptr || output == nullptr) {
        return cudaErrorInvalidValue;
    }
    rms_kernel<<<rows, threads, 0, stream>>>(
        RmsInput{
            .values = input,
            .weight = static_cast<const __nv_bfloat16*>(weight),
        },
        static_cast<__nv_bfloat16*>(output), width, epsilon);
    return cudaGetLastError();
}

cudaError_t rms_norm(const void* input, const void* weight, void* output, int32_t rows,
                     int32_t width, float epsilon, cudaStream_t stream) {
    return normalize_rows(static_cast<const __nv_bfloat16*>(input), weight, output, rows, width,
                          epsilon, stream);
}

cudaError_t rms_norm_fp32(const float* input, const void* weight, void* output, int32_t rows,
                          int32_t width, float epsilon, cudaStream_t stream) {
    return normalize_rows(input, weight, output, rows, width, epsilon, stream);
}

cudaError_t rope(void* input, const float* frequencies, const int32_t* positions, int32_t rows,
                 int32_t heads, int32_t width, int32_t rotary_width, bool inverse,
                 cudaStream_t stream) {
    if (rows == 0 || rotary_width == 0) {
        return cudaSuccess;
    }
    if (rows < 0 || heads <= 0 || rotary_width < 0 || rotary_width % 2 != 0 ||
        rotary_width > width || input == nullptr || frequencies == nullptr ||
        positions == nullptr || static_cast<int64_t>(rows) * heads > INT64_MAX / width) {
        return cudaErrorInvalidValue;
    }
    const auto elements = static_cast<int64_t>(rows) * heads * (rotary_width / 2);
    rope_kernel<<<blocks_for(elements), threads, 0, stream>>>(static_cast<__nv_bfloat16*>(input),
                                                              frequencies, positions,
                                                              RotaryShape{
                                                                  .elements = elements,
                                                                  .heads = heads,
                                                                  .width = width,
                                                                  .rotary_width = rotary_width,
                                                              },
                                                              inverse);
    return cudaGetLastError();
}

cudaError_t quantize_mxfp8(void* input, int32_t rows, int32_t width, cudaStream_t stream) {
    if (rows == 0) {
        return cudaSuccess;
    }
    if (rows < 0 || width <= 0 || width % 32 != 0 || input == nullptr) {
        return cudaErrorInvalidValue;
    }
    const int64_t elements = static_cast<int64_t>(rows) * width;
    quantize_kernel<<<blocks_for(elements), threads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(input), elements);
    return cudaGetLastError();
}

cudaError_t add(void* destination, const void* source, int64_t elements, cudaStream_t stream) {
    if (elements == 0) {
        return cudaSuccess;
    }
    if (elements < 0 || destination == nullptr || source == nullptr) {
        return cudaErrorInvalidValue;
    }
    add_kernel<<<blocks_for(elements), threads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(destination), static_cast<const __nv_bfloat16*>(source),
        elements);
    return cudaGetLastError();
}

cudaError_t swiglu(const void* gate, const void* up, const float* weights, void* output,
                   int32_t rows, int32_t width, float limit, cudaStream_t stream) {
    if (rows == 0) {
        return cudaSuccess;
    }
    if (rows < 0 || width <= 0 || gate == nullptr || up == nullptr || output == nullptr) {
        return cudaErrorInvalidValue;
    }
    const int64_t elements = static_cast<int64_t>(rows) * width;
    swiglu_kernel<<<blocks_for(elements), threads, 0, stream>>>(
        SwiGluInput{
            .gate = static_cast<const __nv_bfloat16*>(gate),
            .up = static_cast<const __nv_bfloat16*>(up),
            .weights = weights,
            .elements = elements,
            .width = width,
            .limit = limit,
        },
        static_cast<__nv_bfloat16*>(output));
    return cudaGetLastError();
}

}
