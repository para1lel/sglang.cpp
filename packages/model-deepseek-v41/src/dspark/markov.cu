#include "sglang/model_deepseek_v41/detail/dspark/kernels.h"

#include "sglang/model_deepseek_v41/checkpoint.h"
#include "sglang/model_deepseek_v41/detail/operators.h"

#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cuda/functional>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace sglang::deepseek_v41 {
namespace {

constexpr int32_t threads = 256;
constexpr int32_t warp_width = 32;
constexpr int32_t markov_rank = 256;
constexpr int32_t tokens_per_tile = 4096;
constexpr int32_t tiles = (vocabulary + tokens_per_tile - 1) / tokens_per_tile;
constexpr int32_t stripe_count = vocabulary / threads;
constexpr int32_t stripes_per_tile = 16;
constexpr int32_t prefixes = (stripe_count + warp_width - 1) / warp_width;
constexpr size_t sampling_workspace_per_row =
    (sizeof(double) * threads * prefixes) + (sizeof(float) * tiles) + (sizeof(int32_t) * threads);
static_assert(vocabulary % threads == 0 && tiles == warp_width);
static_assert(sampling_workspace_per_row <= sizeof(uint16_t) * draft_block_size * hidden_width);

using MaxReduce = cub::BlockReduce<float, threads>;
using TokenReduce = cub::BlockReduce<int32_t, threads>;
using MassScan = cub::BlockScan<double, threads>;

struct MarkovInput {
    const __nv_bfloat16* embed;
    const __nv_bfloat16* head;
    const int32_t* previous;
};

struct SamplingWorkspace {
    double* cumulative;
    float* maxima;
    int32_t* greedy;
};

struct SamplingRows {
    const int32_t* active = nullptr;
    int32_t step = 0;
};

__device__ int32_t active_rows(SamplingRows shape, int32_t fallback) {
    return shape.active == nullptr ? fallback : *shape.active;
}

__device__ int64_t first_row(SamplingRows shape) {
    return static_cast<int64_t>(shape.step) * active_rows(shape, 0);
}

template <int32_t Rows>
__global__ __launch_bounds__(threads) void markov_tile(float* logits, MarkovInput input,
                                                       int32_t bucket, SamplingRows shape) {
    constexpr int32_t tokens_per_block = threads / warp_width;
    const auto thread = static_cast<int32_t>(threadIdx.x);
    if (thread < 0 || thread >= threads) {
        __builtin_unreachable();
    }
    const auto token =
        (static_cast<int32_t>(blockIdx.x) * tokens_per_block) + (thread / warp_width);
    const auto lane = thread % warp_width;
    const auto first = static_cast<int32_t>(blockIdx.y) * Rows;
    const int32_t rows = active_rows(shape, bucket);
    if (first >= rows) {
        return;
    }
    logits += first_row(shape) * vocabulary;
    if (shape.step > 0) {
        input.previous += (static_cast<int64_t>(shape.step) - 1) * rows;
    }
    __shared__ __nv_bfloat16 embeddings[Rows][markov_rank];
    bool valid[Rows]{};
#pragma unroll
    for (int32_t row = 0; row < Rows; ++row) {
        const int32_t previous = first + row < rows ? input.previous[first + row] : -1;
        valid[row] = previous >= 0 && previous < vocabulary;
        embeddings[row][thread] =
            valid[row] ? input.embed[(static_cast<int64_t>(previous) * markov_rank) + thread]
                       : __float2bfloat16(0.0F);
    }
    __syncthreads();
    const auto* head = input.head + (static_cast<int64_t>(token) * markov_rank);
    float dot[Rows]{};
#pragma unroll
    for (int32_t col = lane; col < markov_rank; col += warp_width) {
        const float to = __bfloat162float(head[col]);
#pragma unroll
        for (int32_t row = 0; row < Rows; ++row) {
            dot[row] = fmaf(__bfloat162float(embeddings[row][col]), to, dot[row]);
        }
    }
#pragma unroll
    for (int32_t row = 0; row < Rows; ++row) {
#pragma unroll
        for (int32_t delta = warp_width / 2; delta > 0; delta /= 2) {
            dot[row] += __shfl_down_sync(0xffffffffU, dot[row], delta);
        }
        if (lane == 0 && first + row < rows) {
            auto& item = logits[(static_cast<int64_t>(first + row) * vocabulary) + token];
            item += valid[row] ? dot[row] : 0.0F;
        }
    }
}

__global__ void tile_maximum(const float* logits, float* maxima, SamplingRows shape) {
    const auto row = static_cast<int32_t>(blockIdx.y);
    if (shape.active != nullptr && row >= *shape.active) {
        return;
    }
    const auto tile = static_cast<int32_t>(blockIdx.x);
    const auto begin = tile * tokens_per_tile;
    const auto end = min(begin + tokens_per_tile, vocabulary);
    const auto thread = static_cast<int32_t>(threadIdx.x);
    const auto* values = logits + ((first_row(shape) + row) * vocabulary);
    __shared__ MaxReduce::TempStorage scratch;
    float maximum = -CUDART_INF_F;
    for (int32_t token = begin + thread; token < end; token += threads) {
        maximum = fmaxf(maximum, values[token]);
    }
    maximum = MaxReduce(scratch).Reduce(maximum, cuda::maximum<>{});
    if (thread == 0) {
        maxima[(row * tiles) + tile] = maximum;
    }
}

__device__ float row_maximum(const float* maxima, int32_t thread) {
    float maximum = maxima[thread % warp_width];
    for (int32_t delta = warp_width / 2; delta > 0; delta /= 2) {
        maximum = fmaxf(maximum, __shfl_down_sync(0xffffffffU, maximum, delta));
    }
    return __shfl_sync(0xffffffffU, maximum, 0);
}

__global__ __launch_bounds__(threads) void weight_prefixes(float* logits, const DraftDraws* draws,
                                                           SamplingWorkspace workspace,
                                                           SamplingRows shape) {
    const auto row = static_cast<int64_t>(blockIdx.y);
    if (shape.active != nullptr && row >= *shape.active) {
        return;
    }
    const auto group = static_cast<int32_t>(blockIdx.x);
    const auto thread = static_cast<int32_t>(threadIdx.x);
    if (thread < 0 || thread >= threads) {
        __builtin_unreachable();
    }
    const auto first = group * stripes_per_tile;
    auto* weights = logits + ((first_row(shape) + row) * vocabulary);
    const double temperature = draws[row].temperature;
    const float maximum = row_maximum(&workspace.maxima[row * tiles], thread);
    if (!isfinite(maximum)) {
        return;
    }
    if (temperature == 0.0) {
        if (thread < stripes_per_tile) {
            int32_t token = vocabulary;
            for (int32_t i = first + thread; i < vocabulary; i += threads) {
                if (weights[i] == maximum) {
                    token = i;
                    break;
                }
            }
            workspace.greedy[(row * threads) + first + thread] = token;
        }
        return;
    }
    __shared__ float tile[stripe_count * stripes_per_tile];
    for (int32_t i = thread; i < stripe_count * stripes_per_tile; i += threads) {
        const int32_t token = ((i / stripes_per_tile) * threads) + first + (i % stripes_per_tile);
        const double delta = static_cast<double>(weights[token]) - maximum;
        const float weight = expf(static_cast<float>(delta / temperature));
        weights[token] = weight;
        tile[i] = weight;
    }
    __syncthreads();
    if (thread < stripes_per_tile) {
        auto* prefix = &workspace.cumulative[((row * threads) + first + thread) * prefixes];
        double total = 0.0;
        for (int32_t i = 0; i < stripe_count; ++i) {
            total += tile[(i * stripes_per_tile) + thread];
            if ((i + 1) % warp_width == 0 || i + 1 == stripe_count) {
                prefix[i / warp_width] = total;
            }
        }
    }
}

__global__ __launch_bounds__(threads) void select_token(const float* logits,
                                                        const DraftDraws* draws,
                                                        SamplingWorkspace workspace,
                                                        int32_t* tokens, int32_t step,
                                                        SamplingRows shape) {
    const auto row = static_cast<int64_t>(blockIdx.x);
    if (shape.active != nullptr && row >= *shape.active) {
        return;
    }
    tokens += first_row(shape);
    const auto thread = static_cast<int32_t>(threadIdx.x);
    if (thread < 0 || thread >= threads) {
        __builtin_unreachable();
    }
    const auto* weights = logits + ((first_row(shape) + row) * vocabulary);
    __shared__ TokenReduce::TempStorage token_scratch;
    __shared__ MassScan::TempStorage mass_scratch;
    __shared__ double stripe_ends[threads];
    __shared__ int32_t winning_stripe;
    if (thread == 0) {
        tokens[row] = -1;
    }
    if (!isfinite(row_maximum(&workspace.maxima[row * tiles], thread))) {
        return;
    }
    if (draws[row].temperature == 0.0) {
        const auto token =
            TokenReduce(token_scratch)
                .Reduce(workspace.greedy[(row * threads) + thread], cuda::minimum<>{});
        if (thread == 0) {
            tokens[row] = token;
        }
        return;
    }
    const auto* prefix = &workspace.cumulative[((row * threads) + thread) * prefixes];
    const double subtotal = prefix[prefixes - 1];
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
    int32_t block = 0;
    while (block < prefixes - 1 && prefix[block] <= local_threshold) {
        ++block;
    }
    double accumulated = block == 0 ? 0.0 : prefix[block - 1];
    const auto end = min((block + 1) * warp_width, stripe_count);
    for (int32_t stripe = block * warp_width; stripe < end; ++stripe) {
        const auto token = thread + (stripe * threads);
        accumulated += weights[token];
        if (weights[token] > 0.0F && accumulated > local_threshold) {
            tokens[row] = token;
            return;
        }
    }
}

SamplingWorkspace sampling_workspace(void* scratch, int32_t rows) {
    const auto count = static_cast<int64_t>(rows);
    auto* cumulative = static_cast<double*>(scratch);
    auto* maxima = reinterpret_cast<float*>(cumulative + (count * threads * prefixes));
    return {
        .cumulative = cumulative,
        .maxima = maxima,
        .greedy = reinterpret_cast<int32_t*>(maxima + (count * tiles)),
    };
}

void sample_step(float* logits, const DraftDraws* draws, int32_t* tokens,
                 SamplingWorkspace workspace, int32_t bucket, int32_t step, SamplingRows shape,
                 cudaStream_t stream) {
    tile_maximum<<<dim3(tiles, bucket), threads, 0, stream>>>(logits, workspace.maxima, shape);
    weight_prefixes<<<dim3(threads / stripes_per_tile, bucket), threads, 0, stream>>>(
        logits, draws, workspace, shape);
    select_token<<<bucket, threads, 0, stream>>>(logits, draws, workspace, tokens, step, shape);
}
}

cudaError_t draft_markov(const Operators& operators, float* logits, const int32_t* previous,
                         DraftMarkovWeights weights, int32_t rows, cudaStream_t stream) {
    constexpr int32_t tokens_per_block = threads / warp_width;
    constexpr int32_t rows_per_tile = 4;
    static_assert(vocabulary % tokens_per_block == 0);
    const MarkovInput input{
        .embed = static_cast<const __nv_bfloat16*>(weights.embed),
        .head = static_cast<const __nv_bfloat16*>(weights.head),
        .previous = previous,
    };
    if (rows == 1) {
        markov_tile<1>
            <<<vocabulary / tokens_per_block, threads, 0, stream>>>(logits, input, rows, {});
    } else if (rows < rows_per_tile - 1) {
        return operators.dspark_markov(logits, previous, weights.embed, weights.head, logits, rows,
                                       vocabulary, markov_rank, stream);
    } else {
        const dim3 grid(vocabulary / tokens_per_block, (rows + rows_per_tile - 1) / rows_per_tile);
        markov_tile<rows_per_tile><<<grid, threads, 0, stream>>>(logits, input, rows, {});
    }
    return cudaGetLastError();
}

cudaError_t draft_sample(float* logits, const DraftDraws* draws, int32_t* tokens, void* scratch,
                         int32_t rows, int32_t step, cudaStream_t stream) {
    constexpr SamplingRows shape{};
    sample_step(logits, draws, tokens, sampling_workspace(scratch, rows), rows, step, shape,
                stream);
    return cudaGetLastError();
}

cudaError_t draft_sample_bucket(const DraftSamplingBatch& batch, int32_t bucket,
                                cudaStream_t stream) {
    constexpr int32_t tokens_per_block = threads / warp_width;
    constexpr int32_t rows_per_tile = 4;
    const auto workspace = sampling_workspace(batch.scratch, bucket);
    for (int32_t step = 0; step < draft_block_size; ++step) {
        const MarkovInput input{
            .embed = static_cast<const __nv_bfloat16*>(batch.weights.embed),
            .head = static_cast<const __nv_bfloat16*>(batch.weights.head),
            .previous = step == 0 ? batch.anchors : batch.tokens,
        };
        const SamplingRows shape{batch.active, step};
        if (bucket < rows_per_tile - 1) {
            const dim3 grid(vocabulary / tokens_per_block, bucket);
            markov_tile<1><<<grid, threads, 0, stream>>>(batch.logits, input, bucket, shape);
        } else {
            const dim3 grid(vocabulary / tokens_per_block,
                            (bucket + rows_per_tile - 1) / rows_per_tile);
            markov_tile<rows_per_tile>
                <<<grid, threads, 0, stream>>>(batch.logits, input, bucket, shape);
        }
        sample_step(batch.logits, batch.draws, batch.tokens, workspace, bucket, step, shape,
                    stream);
    }
    return cudaGetLastError();
}
}
