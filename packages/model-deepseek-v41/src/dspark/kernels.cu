#include "sglang/model_deepseek_v41/detail/dspark/kernels.h"

#include "sglang/model_deepseek_v41/checkpoint.h"

#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cuda/functional>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace sglang::deepseek_v41 {
namespace {

constexpr int32_t threads = 256;
using MaxReduce = cub::BlockReduce<float, threads>;
using TokenReduce = cub::BlockReduce<int32_t, threads>;
using MassScan = cub::BlockScan<double, threads>;

__global__ void context_inputs(const uint16_t* tap0, const uint16_t* tap1, const uint16_t* tap2,
                               uint16_t* context, int32_t* positions, int64_t* slots, int32_t lane,
                               int32_t first) {
    const auto row = static_cast<int32_t>(blockIdx.x);
    const int32_t position = first + row;
    if (threadIdx.x == 0) {
        positions[row] = position;
        slots[row] = (static_cast<int64_t>(lane) * draft_window) + (position % draft_window);
    }
    for (auto col = static_cast<int32_t>(threadIdx.x); col < hidden_width; col += threads) {
        const int32_t source = (row * hidden_width) + col;
        const int32_t destination = (row * 3 * hidden_width) + col;
        context[destination] = tap0[source];
        context[destination + hidden_width] = tap1[source];
        context[destination + (2 * hidden_width)] = tap2[source];
    }
}

__global__ __launch_bounds__(threads) void sample(float* logits, const DraftDraws* draws,
                                                  int32_t* tokens, int32_t step) {
    const auto row = static_cast<int32_t>(blockIdx.x);
    float* weights = logits + (static_cast<int64_t>(row) * vocabulary);
    const auto thread = static_cast<int32_t>(threadIdx.x);
    if (thread < 0 || thread >= threads) {
        __builtin_unreachable();
    }
    __shared__ MaxReduce::TempStorage max_scratch;
    __shared__ TokenReduce::TempStorage token_scratch;
    __shared__ MassScan::TempStorage mass_scratch;
    __shared__ float row_maximum;
    __shared__ double stripe_ends[threads];
    __shared__ int32_t winning_stripe;

    float maximum = -CUDART_INF_F;
    for (int32_t token = thread; token < vocabulary; token += threads) {
        maximum = fmaxf(maximum, weights[token]);
    }
    maximum = MaxReduce(max_scratch).Reduce(maximum, cuda::maximum<>{});
    if (thread == 0) {
        row_maximum = maximum;
        tokens[row] = -1;
    }
    __syncthreads();
    if (!isfinite(row_maximum)) {
        return;
    }

    const double temperature = draws[row].temperature;
    if (temperature == 0.0) {
        int32_t first = vocabulary;
        for (int32_t token = thread; token < vocabulary; token += threads) {
            if (weights[token] == row_maximum) {
                first = token;
                break;
            }
        }
        const int32_t argmax = TokenReduce(token_scratch).Reduce(first, cuda::minimum<>{});
        if (thread == 0) {
            tokens[row] = argmax;
        }
        return;
    }

    double subtotal = 0.0;
    for (int32_t token = thread; token < vocabulary; token += threads) {
        const double delta = static_cast<double>(weights[token]) - row_maximum;
        const float weight = expf(static_cast<float>(delta / temperature));
        weights[token] = weight;
        subtotal += weight;
    }
    MassScan(mass_scratch).InclusiveSum(subtotal, stripe_ends[thread]);
    __syncthreads();
    const double mass = stripe_ends[threads - 1];
    const double threshold = fmin(draws[row].uniform[step] * mass, nextafter(mass, 0.0));
    const int32_t candidate = subtotal > 0.0 && threshold < stripe_ends[thread] ? thread : threads;
    const int32_t winner = TokenReduce(token_scratch).Reduce(candidate, cuda::minimum<>{});
    if (thread == 0) {
        winning_stripe = winner;
    }
    __syncthreads();
    if (thread != winning_stripe) {
        return;
    }
    const double stripe_begin = thread == 0 ? 0.0 : stripe_ends[thread - 1];
    const double local_threshold = fmin(threshold - stripe_begin, nextafter(subtotal, 0.0));
    double cumulative = 0.0;
    for (int32_t token = thread; token < vocabulary; token += threads) {
        cumulative += weights[token];
        if (weights[token] > 0.0F && cumulative > local_threshold) {
            tokens[row] = token;
            return;
        }
    }
}

}

cudaError_t draft_context_inputs(const void* tap0, const void* tap1, const void* tap2,
                                 void* context, int32_t* positions, int64_t* slots, int32_t lane,
                                 int32_t first, int32_t rows, cudaStream_t stream) {
    context_inputs<<<rows, threads, 0, stream>>>(
        static_cast<const uint16_t*>(tap0), static_cast<const uint16_t*>(tap1),
        static_cast<const uint16_t*>(tap2), static_cast<uint16_t*>(context), positions, slots, lane,
        first);
    return cudaGetLastError();
}

cudaError_t draft_sample(float* logits, const DraftDraws* draws, int32_t* tokens, int32_t rows,
                         int32_t step, cudaStream_t stream) {
    sample<<<rows, threads, 0, stream>>>(logits, draws, tokens, step);
    return cudaGetLastError();
}

}
