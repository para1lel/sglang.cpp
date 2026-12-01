#include "sglang/ops/deepseek_v41.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace sglang::deepseek_v41 {
namespace {

constexpr int32_t threads = 256;
constexpr int32_t max_experts = 1024;

struct RouteChoice {
    float score;
    int32_t expert;
};

__device__ RouteChoice best(RouteChoice a, RouteChoice b) {
    return b.score > a.score || (b.score == a.score && b.expert < a.expert) ? b : a;
}

__device__ RouteChoice warp_max(RouteChoice value) {
    for (int32_t delta = 16; delta > 0; delta /= 2) {
        RouteChoice other{
            __shfl_xor_sync(0xffffffffU, value.score, delta),
            __shfl_xor_sync(0xffffffffU, value.expert, delta),
        };
        value = best(value, other);
    }
    return value;
}

struct RouteInput {
    const float* logits;
    const float* bias;
    int32_t experts;
    int32_t top_k;
    float temperature;
    float scale;
};

__device__ void normalize_routes(float* row, const RouteInput& input, int32_t lane) {
    if (lane >= input.top_k) {
        return;
    }
    float sum = 0.0F;
    for (int32_t i = 0; i < input.top_k; ++i) {
        sum += row[i];
    }
    const float value = row[lane];
    __syncwarp(__activemask());
    row[lane] = value / (input.top_k > 1 ? sum + 1.e-20F : 1.0F) * input.scale;
}

__global__ void route_kernel(RouteInput input, int32_t* ids, float* weights) {
    constexpr int32_t warps = threads / 32;
    __shared__ RouteChoice choices[warps];
    __shared__ RouteChoice winner;
    const auto t = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = t % 32;
    const int32_t warp = t / 32;
    float scores[max_experts / threads];
    for (int32_t i = 0; i < max_experts / threads; ++i) {
        const int32_t expert = (i * threads) + t;
        if (expert < input.experts) {
            const float x =
                input.logits[(static_cast<int64_t>(blockIdx.x) * input.experts) + expert] /
                input.temperature;
            scores[i] = sqrtf(x > 20.0F ? x : log1pf(expf(x)));
        }
    }
    auto* row_weights = weights + (static_cast<int64_t>(blockIdx.x) * input.top_k);
    auto* row_ids = ids + (static_cast<int64_t>(blockIdx.x) * input.top_k);
    for (int32_t slot = 0; slot < input.top_k; ++slot) {
        RouteChoice choice{-CUDART_INF_F, INT32_MAX};
        for (int32_t i = 0; i < max_experts / threads; ++i) {
            const int32_t expert = (i * threads) + t;
            if (expert < input.experts) {
                const float biased =
                    scores[i] + (input.bias != nullptr ? input.bias[expert] : 0.0F);
                choice = best(choice, {biased, expert});
            }
        }
        choice = warp_max(choice);
        if (lane == 0) {
            choices[warp] = choice;
        }
        __syncthreads();
        if (t == 0) {
            for (int32_t i = 1; i < warps; ++i) {
                choice = best(choice, choices[i]);
            }
            winner = choice;
        }
        __syncthreads();
        if (winner.expert % threads == t) {
            const int32_t i = winner.expert / threads;
            row_weights[slot] = scores[i];
            row_ids[slot] = winner.expert;
            scores[i] = -CUDART_INF_F;
        }
        __syncthreads();
    }
    normalize_routes(row_weights, input, t);
}

struct DraftTokenShape {
    int64_t elements;
    int32_t block_size;
};

__global__ void dspark_tokens_kernel(const int32_t* anchors, int32_t noise, int32_t* output,
                                     DraftTokenShape shape) {
    for (int64_t i = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
         i < shape.elements; i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        output[i] = i % shape.block_size == 0 ? anchors[i / shape.block_size] : noise;
    }
}

struct MarkovInputs {
    const __nv_bfloat16* embed;
    const __nv_bfloat16* head;
    int32_t vocabulary;
    int32_t rank;
};

__global__ void markov_kernel(const float* base, const int32_t* previous, MarkovInputs inputs,
                              float* output) {
    constexpr int32_t warps = threads / 32;
    const int32_t token =
        (static_cast<int32_t>(blockIdx.x) * warps) + (static_cast<int32_t>(threadIdx.x) / 32);
    if (token >= inputs.vocabulary) {
        return;
    }
    const auto row = static_cast<int32_t>(blockIdx.y);
    const int32_t lane = static_cast<int32_t>(threadIdx.x) % 32;
    const int32_t preceding = previous[row];
    float dot = 0.0F;
    if (preceding >= 0 && preceding < inputs.vocabulary) {
        const auto* from = inputs.embed + (static_cast<int64_t>(preceding) * inputs.rank);
        const auto* to = inputs.head + (static_cast<int64_t>(token) * inputs.rank);
        for (int32_t i = lane; i < inputs.rank; i += 32) {
            dot = fmaf(__bfloat162float(from[i]), __bfloat162float(to[i]), dot);
        }
        for (int32_t delta = 16; delta > 0; delta /= 2) {
            dot += __shfl_down_sync(0xffffffffU, dot, delta);
        }
    }
    if (lane == 0) {
        const int64_t i = (static_cast<int64_t>(row) * inputs.vocabulary) + token;
        output[i] = base[i] + dot;
    }
}

}

cudaError_t route(const float* logits, const float* bias, int32_t* expert_ids, float* weights,
                  int32_t rows, int32_t experts, int32_t top_k, float temperature,
                  float route_scale, cudaStream_t stream) {
    if (rows == 0) {
        return cudaSuccess;
    }
    if (rows < 0 || experts <= 0 || experts > max_experts || top_k <= 0 || top_k > experts ||
        top_k > 32 || !(temperature > 0.0F) || !(route_scale > 0.0F) || logits == nullptr ||
        expert_ids == nullptr || weights == nullptr) {
        return cudaErrorInvalidValue;
    }
    route_kernel<<<rows, threads, 0, stream>>>(
        RouteInput{
            .logits = logits,
            .bias = bias,
            .experts = experts,
            .top_k = top_k,
            .temperature = temperature,
            .scale = route_scale,
        },
        expert_ids, weights);
    return cudaGetLastError();
}

cudaError_t dspark_tokens(const int32_t* anchors, int32_t noise_token, int32_t* output,
                          int32_t rows, int32_t block_size, cudaStream_t stream) {
    if (rows == 0) {
        return cudaSuccess;
    }
    if (rows < 0 || block_size <= 0 || noise_token < 0 || anchors == nullptr || output == nullptr) {
        return cudaErrorInvalidValue;
    }
    const int64_t elements = static_cast<int64_t>(rows) * block_size;
    const auto blocks = static_cast<int32_t>(
        elements > static_cast<int64_t>(threads) * 65535 ? 65535 : ((elements - 1) / threads) + 1);
    dspark_tokens_kernel<<<blocks, threads, 0, stream>>>(
        anchors, noise_token, output,
        DraftTokenShape{.elements = elements, .block_size = block_size});
    return cudaGetLastError();
}

cudaError_t dspark_markov(const float* base_logits, const int32_t* previous, const void* embed,
                          const void* head, float* output, int32_t rows, int32_t vocabulary,
                          int32_t rank, cudaStream_t stream) {
    if (rows == 0) {
        return cudaSuccess;
    }
    if (rows < 0 || rows > 65535 || vocabulary <= 0 || rank <= 0 || base_logits == nullptr ||
        previous == nullptr || embed == nullptr || head == nullptr || output == nullptr) {
        return cudaErrorInvalidValue;
    }
    constexpr int32_t warps = threads / 32;
    markov_kernel<<<dim3(((vocabulary - 1) / warps) + 1, rows), threads, 0, stream>>>(
        base_logits, previous,
        MarkovInputs{
            .embed = static_cast<const __nv_bfloat16*>(embed),
            .head = static_cast<const __nv_bfloat16*>(head),
            .vocabulary = vocabulary,
            .rank = rank,
        },
        output);
    return cudaGetLastError();
}

}
