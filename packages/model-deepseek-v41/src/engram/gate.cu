#include "sglang/model_deepseek_v41/engram/kernels.h"

#include "sglang/model_deepseek_v41/checkpoint.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace sglang::deepseek_v41 {
namespace {

constexpr int warp_size = 32;
constexpr int block_threads = 256;
constexpr int warps_per_block = block_threads / warp_size;
constexpr int channels_per_thread = hidden_width / block_threads;
constexpr int projection_width = (hc_streams + 1) * hidden_width;
constexpr float gate_clamp = 1e-6F;
static_assert(hidden_width % block_threads == 0);

struct GateSums {
    float hidden_squared;
    float key_squared;
    float dot;
};

struct GateWeights {
    const __nv_bfloat16* query;
    const __nv_bfloat16* key;
};

__device__ GateSums warp_sum(GateSums sums) {
#pragma unroll
    for (int step = 16; step > 0; step /= 2) {
        sums.hidden_squared += __shfl_down_sync(0xffffffff, sums.hidden_squared, step);
        sums.key_squared += __shfl_down_sync(0xffffffff, sums.key_squared, step);
        sums.dot += __shfl_down_sync(0xffffffff, sums.dot, step);
    }
    return sums;
}

__global__ void gate(__nv_bfloat16* residual, const __nv_bfloat16* projection,
                     GateWeights weights) {
    const auto row = static_cast<size_t>(blockIdx.x);
    const auto stream = static_cast<size_t>(blockIdx.y);
    const int thread = static_cast<int>(threadIdx.x);
    const int lane = thread % warp_size;
    const int warp = thread / warp_size;
    const auto weight_offset = stream * hidden_width;
    const auto hidden_offset = (row * hc_streams * hidden_width) + weight_offset;
    auto* hidden = residual + hidden_offset;
    const auto* projected = projection + (row * projection_width);
    const auto* key = projected + weight_offset;
    const auto* value = projected + (static_cast<size_t>(hc_streams) * hidden_width);
    const auto* query_weight = weights.query + weight_offset;
    const auto* key_weight = weights.key + weight_offset;
    __shared__ GateSums warp_sums[warps_per_block];
    __shared__ float gate_value;
    GateSums sums{};
    float x[channels_per_thread];
#pragma unroll
    for (int i = 0; i < channels_per_thread; ++i) {
        const int column = thread + (i * block_threads);
        x[i] = __bfloat162float(hidden[column]);
        const float k = __bfloat162float(key[column]);
        const float w =
            __bfloat162float(query_weight[column]) * __bfloat162float(key_weight[column]);
        sums.hidden_squared += x[i] * x[i];
        sums.key_squared += k * k;
        sums.dot += x[i] * w * k;
    }
    sums = warp_sum(sums);
    if (lane == 0) {
        warp_sums[warp] = sums;
    }
    __syncthreads();
    if (warp == 0) {
        sums = warp_sum(lane < warps_per_block ? warp_sums[lane] : GateSums{});
        if (lane == 0) {
            const float rstd_x = rsqrtf((sums.hidden_squared / hidden_width) + rms_epsilon);
            const float rstd_k = rsqrtf((sums.key_squared / hidden_width) + rms_epsilon);
            const float dot = sums.dot * (rstd_x * rstd_k) * rsqrtf(hidden_width);
            const float root = copysignf(sqrtf(fmaxf(fabsf(dot), gate_clamp)), dot);
            gate_value = 1.0F / (1.0F + expf(-root));
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < channels_per_thread; ++i) {
        const int column = thread + (i * block_threads);
        const float update = __fmul_rn(gate_value, __bfloat162float(value[column]));
        hidden[column] = __float2bfloat16_rn(x[i] + update);
    }
}

}

cudaError_t engram_gate(void* residual, const void* projection, const Matrix& q_weight,
                        const Matrix& k_weight, int rows, cudaStream_t stream) {
    const GateWeights weights{
        static_cast<const __nv_bfloat16*>(q_weight.data),
        static_cast<const __nv_bfloat16*>(k_weight.data),
    };
    gate<<<dim3(rows, hc_streams), block_threads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(residual), static_cast<const __nv_bfloat16*>(projection),
        weights);
    return cudaGetLastError();
}

}
