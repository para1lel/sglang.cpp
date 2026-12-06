#include "sglang/ops/deepseek_v41.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace sglang::deepseek_v41 {
namespace {

constexpr int32_t threads = 256;
constexpr int32_t warp_width = 32;
constexpr int32_t mix_warps = threads / warp_width;
constexpr int32_t post_base = hc_streams;
constexpr int32_t combination_base = 2 * hc_streams;

enum class MixOperation { expand, pre, post, standalone_post, mean };

int32_t blocks_for(int64_t elements) {
    return static_cast<int32_t>(
        elements > static_cast<int64_t>(threads) * 65535 ? 65535 : ((elements - 1) / threads) + 1);
}

__device__ float sigmoid(float value) {
    return 1.0F / (1.0F + expf(-value));
}

struct SinkhornSettings {
    float epsilon;
    int32_t iterations;
};

template <bool columns> __device__ void normalize_combination(float* matrix, float epsilon) {
    constexpr int32_t outer = columns ? 1 : hc_streams;
    constexpr int32_t inner = columns ? hc_streams : 1;
    for (int32_t i = 0; i < hc_streams; ++i) {
        float sum = epsilon;
        for (int32_t j = 0; j < hc_streams; ++j) {
            sum += matrix[(i * outer) + (j * inner)];
        }
        for (int32_t j = 0; j < hc_streams; ++j) {
            matrix[(i * outer) + (j * inner)] /= sum;
        }
    }
}

__device__ void sinkhorn(float* output, const float* logits, const float* scales, const float* base,
                         SinkhornSettings settings) {
    const float epsilon = settings.epsilon;
    for (int32_t i = 0; i < hc_streams; ++i) {
        output[i] = sigmoid((logits[i] * scales[0]) + base[i]) + epsilon;
        const int32_t post = post_base + i;
        output[post] = 2.0F * sigmoid((logits[post] * scales[1]) + base[post]);
        float values[hc_streams];
        float maximum = -CUDART_INF_F;
        for (int32_t j = 0; j < hc_streams; ++j) {
            const int32_t idx = combination_base + (i * hc_streams) + j;
            values[j] = (logits[idx] * scales[2]) + base[idx];
            maximum = fmaxf(maximum, values[j]);
        }
        float sum = 0.0F;
        for (float& value : values) {
            value = expf(value - maximum);
            sum += value;
        }
        for (int32_t j = 0; j < hc_streams; ++j) {
            output[combination_base + (i * hc_streams) + j] = (values[j] / sum) + epsilon;
        }
    }
    auto* combination = output + combination_base;
    normalize_combination<true>(combination, epsilon);
    for (int32_t iteration = 1; iteration < settings.iterations; ++iteration) {
        normalize_combination<false>(combination, epsilon);
        normalize_combination<true>(combination, epsilon);
    }
}

__device__ float reduce_sum(float value) {
    for (int32_t delta = 16; delta > 0; delta /= 2) {
        value += __shfl_down_sync(0xffffffffU, value, delta);
    }
    return value;
}

struct MixProjection {
    const float* weight;
    const float* scale;
    const float* base;
    int32_t width;
    float norm_epsilon;
    SinkhornSettings sinkhorn;
};

template <bool tf32> __device__ float projection_value(float value) {
    if constexpr (tf32)
        return __uint_as_float((__float_as_uint(value) + 0x1000U) & 0xffffe000U);
    return value;
}

template <bool tf32>
__global__ void mix_kernel(const __nv_bfloat16* residual, MixProjection projection,
                           float* coefficients) {
    __shared__ float parts[mix_warps];
    __shared__ float logits[hc_coefficients];
    const int32_t size = hc_streams * projection.width;
    const auto* input = residual + (static_cast<int64_t>(blockIdx.x) * size);
    const auto thread = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = thread % warp_width;
    const int32_t warp = thread / warp_width;
    float sum = 0.0F;
    for (int32_t col = thread; col < size; col += threads) {
        const float value = __bfloat162float(input[col]);
        sum = fmaf(value, value, sum);
    }
    sum = reduce_sum(sum);
    if (lane == 0) {
        parts[warp] = sum;
    }
    __syncthreads();
    sum = 0.0F;
    for (const float part : parts) {
        sum += part;
    }
    const float factor = rsqrtf((sum / static_cast<float>(size)) + projection.norm_epsilon);
    for (int32_t mix = warp; mix < hc_coefficients; mix += mix_warps) {
        float dot = 0.0F;
        const float* row = projection.weight + (static_cast<int64_t>(mix) * size);
        for (int32_t col = lane; col < size; col += warp_width) {
            dot = fmaf(__bfloat162float(input[col]), projection_value<tf32>(row[col]), dot);
        }
        dot = reduce_sum(dot);
        if (lane == 0) {
            logits[mix] = dot * factor;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        auto* output = coefficients + (static_cast<int64_t>(blockIdx.x) * hc_coefficients);
        sinkhorn(output, logits, projection.scale, projection.base, projection.sinkhorn);
    }
}

constexpr int32_t model_width = 5120;
constexpr int32_t model_size = hc_streams * model_width;

template <int32_t tokens_per_block, bool tf32>
__global__ void project_mix_kernel(const __nv_bfloat16* residual, const float* weight,
                                   float* coefficients, int32_t rows) {
    const int32_t token = (static_cast<int32_t>(blockIdx.x) * tokens_per_block) +
                          (static_cast<int32_t>(threadIdx.x) / warp_width);
    if (token >= rows) {
        return;
    }
    const int32_t lane = static_cast<int32_t>(threadIdx.x) % warp_width;
    const auto* input = residual + (static_cast<int64_t>(token) * model_size);
    const auto* projection = weight + (static_cast<int64_t>(blockIdx.y) * model_size);
    float dot = 0.0F;
#pragma unroll 16
    for (int32_t col = lane; col < model_size; col += warp_width) {
        dot = fmaf(__bfloat162float(input[col]), projection_value<tf32>(projection[col]), dot);
    }
    dot = reduce_sum(dot);
    if (lane == 0) {
        coefficients[(static_cast<int64_t>(token) * hc_coefficients) + blockIdx.y] = dot;
    }
}

template <bool columns> __device__ float combination_sum(float value, float seed) {
    const auto lane = static_cast<int32_t>(threadIdx.x);
    const int32_t first = columns ? lane % hc_streams : (lane / hc_streams) * hc_streams;
    constexpr int32_t stride = columns ? hc_streams : 1;
#pragma unroll
    for (int32_t i = 0; i < hc_streams; ++i) {
        seed += __shfl_sync(0xffffffffU, value, first + (i * stride));
    }
    return seed;
}

__device__ float combination_exp(float value) {
    const auto lane = static_cast<int32_t>(threadIdx.x);
    const int32_t first = (lane / hc_streams) * hc_streams;
    float maximum = -CUDART_INF_F;
#pragma unroll
    for (int32_t i = 0; i < hc_streams; ++i) {
        maximum = fmaxf(maximum, __shfl_sync(0xffffffffU, value, first + i));
    }
    return expf(value - maximum);
}

__device__ void solve_mix(float* coefficients, MixProjection projection, float factor) {
    const auto lane = static_cast<int32_t>(threadIdx.x);
    constexpr int32_t combination_size = hc_streams * hc_streams;
    const float epsilon = projection.sinkhorn.epsilon;
    const int32_t index =
        lane < combination_size ? lane + combination_base : lane - combination_size;
    const float logit = lane < hc_coefficients ? coefficients[index] * factor : 0.0F;
    const float combination_logit =
        lane < combination_size ? (logit * projection.scale[2]) + projection.base[index] : 0.0F;
    float value = combination_exp(combination_logit);
    const float initial_sum = combination_sum<false>(value, 0.0F);
    value = (value / initial_sum) + epsilon;
    value /= combination_sum<true>(value, epsilon);
    for (int32_t iteration = 1; iteration < projection.sinkhorn.iterations; ++iteration) {
        value /= combination_sum<false>(value, epsilon);
        value /= combination_sum<true>(value, epsilon);
    }
    if (lane < combination_size) {
        coefficients[index] = value;
    } else if (lane < hc_coefficients) {
        coefficients[index] =
            index < post_base
                ? sigmoid((logit * projection.scale[0]) + projection.base[index]) + epsilon
                : 2.0F * sigmoid((logit * projection.scale[1]) + projection.base[index]);
    }
}

__global__ void finalize_mix_kernel(const __nv_bfloat16* residual, MixProjection projection,
                                    float* coefficients) {
    __shared__ float parts[mix_warps];
    const auto* input = residual + (static_cast<int64_t>(blockIdx.x) * model_size);
    const auto thread = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = thread % warp_width;
    float sum = 0.0F;
#pragma unroll 8
    for (int32_t col = thread; col < model_size; col += threads) {
        const float value = __bfloat162float(input[col]);
        sum = fmaf(value, value, sum);
    }
    sum = reduce_sum(sum);
    if (lane == 0) {
        parts[thread / warp_width] = sum;
    }
    __syncthreads();
    if (thread < warp_width) {
        sum = 0.0F;
        for (const float part : parts) {
            sum += part;
        }
        const int32_t size = hc_streams * projection.width;
        const float factor = rsqrtf((sum / static_cast<float>(size)) + projection.norm_epsilon);
        solve_mix(coefficients + (static_cast<int64_t>(blockIdx.x) * hc_coefficients), projection,
                  factor);
    }
}

template <int32_t tokens_per_block, bool tf32>
cudaError_t project_mix(const __nv_bfloat16* input, MixProjection projection, float* coefficients,
                        int32_t rows, cudaStream_t stream) {
    const dim3 grid(((rows - 1) / tokens_per_block) + 1, hc_coefficients);
    project_mix_kernel<tokens_per_block, tf32><<<grid, tokens_per_block * warp_width, 0, stream>>>(
        input, projection.weight, coefficients, rows);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) {
        return status;
    }
    finalize_mix_kernel<<<rows, threads, 0, stream>>>(input, projection, coefficients);
    return cudaGetLastError();
}

template <bool tf32>
cudaError_t launch_mix(const __nv_bfloat16* input, MixProjection config, float* coefficients,
                       int32_t rows, cudaStream_t stream) {
    if (config.width == model_width) {
        if (rows <= 6)
            return project_mix<1, tf32>(input, config, coefficients, rows, stream);
        return project_mix<8, tf32>(input, config, coefficients, rows, stream);
    }
    mix_kernel<tf32><<<rows, threads, 0, stream>>>(input, config, coefficients);
    return cudaGetLastError();
}

struct MixInput {
    const __nv_bfloat16* input;
    const __nv_bfloat16* residual;
    const float* coefficients;
    int64_t elements;
    int32_t width;
    int32_t stride;
};

template <bool standalone>
__device__ void apply_post(const float (&values)[hc_streams], const float* mix, float value,
                           __nv_bfloat16* output, int32_t width) {
    for (int32_t dest = 0; dest < hc_streams; ++dest) {
        float sum = 0.0F;
        if constexpr (standalone) {
            sum = __fmul_rn(mix[combination_base + dest], values[0]);
            sum = __fmaf_rn(mix[post_base + dest], value, sum);
        } else {
            sum = mix[post_base + dest] * value;
        }
        for (int32_t src = standalone ? 1 : 0; src < hc_streams; ++src) {
            sum = fmaf(mix[combination_base + (src * hc_streams) + dest], values[src], sum);
        }
        output[static_cast<int64_t>(dest) * width] = __float2bfloat16(sum);
    }
}

template <MixOperation operation>
__global__ void apply_kernel(MixInput input, __nv_bfloat16* output) {
    const int32_t width = input.width;
    for (int64_t i = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
         i < input.elements; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int64_t row = i / width;
        const int64_t col = i % width;
        const int64_t base = (row * hc_streams * width) + col;
        if constexpr (operation == MixOperation::expand) {
            const auto value = input.input[i];
            for (int32_t stream = 0; stream < hc_streams; ++stream) {
                output[base + (static_cast<int64_t>(stream) * width)] = value;
            }
        } else {
            float values[hc_streams];
            for (int32_t stream = 0; stream < hc_streams; ++stream) {
                values[stream] =
                    __bfloat162float(input.residual[base + (static_cast<int64_t>(stream) * width)]);
            }
            if constexpr (operation == MixOperation::mean) {
                float sum = 0.0F;
                for (const float v : values) {
                    sum += v;
                }
                output[(row * input.stride) + col] = __float2bfloat16(sum / hc_streams);
            } else if constexpr (operation == MixOperation::pre) {
                const auto* mix = input.coefficients + (row * hc_coefficients);
                float sum = 0.0F;
                for (int32_t stream = 0; stream < hc_streams; ++stream) {
                    sum = fmaf(mix[stream], values[stream], sum);
                }
                output[i] = __float2bfloat16(sum);
            } else {
                const auto* mix = input.coefficients + (row * hc_coefficients);
                apply_post<operation == MixOperation::standalone_post>(
                    values, mix, __bfloat162float(input.input[i]), output + base, width);
            }
        }
    }
}

__global__ void initial_coefficients_kernel(float* coefficients, int32_t rows) {
    const int64_t elements = static_cast<int64_t>(rows) * hc_coefficients;
    for (int64_t i = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x; i < elements;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        coefficients[i] = i % hc_coefficients == 0 ? 1.0F : 0.0F;
    }
}

template <MixOperation operation>
cudaError_t apply(const void* input, const void* residual, const float* coefficients, void* output,
                  int32_t rows, int32_t width, int32_t stride, cudaStream_t stream) {
    if (rows == 0) {
        return cudaSuccess;
    }
    constexpr bool post =
        operation == MixOperation::post || operation == MixOperation::standalone_post;
    if (rows < 0 || width <= 0 || width > INT32_MAX / hc_streams || output == nullptr ||
        (operation != MixOperation::expand && residual == nullptr) ||
        (operation == MixOperation::mean && stride < width) ||
        ((post || operation == MixOperation::expand) && input == nullptr) ||
        ((operation == MixOperation::pre || post) && coefficients == nullptr)) {
        return cudaErrorInvalidValue;
    }
    const int64_t elements = static_cast<int64_t>(rows) * width;
    apply_kernel<operation><<<blocks_for(elements), threads, 0, stream>>>(
        MixInput{
            .input = static_cast<const __nv_bfloat16*>(input),
            .residual = static_cast<const __nv_bfloat16*>(residual),
            .coefficients = coefficients,
            .elements = elements,
            .width = width,
            .stride = stride,
        },
        static_cast<__nv_bfloat16*>(output));
    return cudaGetLastError();
}

}

cudaError_t mhc_expand(const void* input, void* residual, float* initial_pre, int32_t rows,
                       int32_t width, cudaStream_t stream) {
    if (rows == 0) {
        return cudaSuccess;
    }
    if (initial_pre == nullptr) {
        return cudaErrorInvalidValue;
    }
    const auto status =
        apply<MixOperation::expand>(input, nullptr, nullptr, residual, rows, width, width, stream);
    if (status != cudaSuccess) {
        return status;
    }
    initial_coefficients_kernel<<<blocks_for(static_cast<int64_t>(rows) * hc_coefficients), threads,
                                  0, stream>>>(initial_pre, rows);
    return cudaGetLastError();
}

cudaError_t mhc_mix(const void* residual, const float* projection, const float* scale,
                    const float* base, float* coefficients, int32_t rows, int32_t width,
                    float norm_epsilon, float mix_epsilon, int32_t iterations, cudaStream_t stream,
                    MhcPrecision precision) {
    if (rows == 0) {
        return cudaSuccess;
    }
    if (rows < 0 || width <= 0 || width > INT32_MAX / hc_streams || residual == nullptr ||
        projection == nullptr || scale == nullptr || base == nullptr || coefficients == nullptr ||
        !(norm_epsilon > 0.0F) || !(mix_epsilon > 0.0F) || iterations <= 0) {
        return cudaErrorInvalidValue;
    }
    const auto* input = static_cast<const __nv_bfloat16*>(residual);
    const MixProjection config{
        .weight = projection,
        .scale = scale,
        .base = base,
        .width = width,
        .norm_epsilon = norm_epsilon,
        .sinkhorn = {.epsilon = mix_epsilon, .iterations = iterations},
    };
    if (precision == MhcPrecision::tf32)
        return launch_mix<true>(input, config, coefficients, rows, stream);
    return launch_mix<false>(input, config, coefficients, rows, stream);
}

cudaError_t mhc_pre(const void* residual, const float* coefficients, void* output, int32_t rows,
                    int32_t width, cudaStream_t stream) {
    return apply<MixOperation::pre>(nullptr, residual, coefficients, output, rows, width, width,
                                    stream);
}

cudaError_t mhc_post(const void* input, const void* residual, const float* coefficients,
                     void* output, int32_t rows, int32_t width, cudaStream_t stream) {
    return apply<MixOperation::post>(input, residual, coefficients, output, rows, width, width,
                                     stream);
}

cudaError_t mhc_post_standalone(const void* input, const void* residual, const float* coefficients,
                                void* output, int32_t rows, int32_t width, cudaStream_t stream) {
    return apply<MixOperation::standalone_post>(input, residual, coefficients, output, rows, width,
                                                width, stream);
}

cudaError_t mhc_mean(const void* residual, void* output, int32_t rows, int32_t width,
                     int32_t output_stride, cudaStream_t stream) {
    return apply<MixOperation::mean>(nullptr, residual, nullptr, output, rows, width, output_stride,
                                     stream);
}

}
