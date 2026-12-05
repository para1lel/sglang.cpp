#include "sglang/model_deepseek_v41/detail/ordinary_sampling.h"

#include "sglang/model_deepseek_v41/checkpoint.h"

#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace sglang::deepseek_v41 {
namespace {

constexpr int threads = 256;
constexpr int tile_tokens = 4 * threads;
constexpr int tile_count = (vocabulary + tile_tokens - 1) / tile_tokens;
constexpr double cumulative_error = 0x1p-20;
static_assert(tile_count <= threads);

struct Maximum {
    float value;
    int token;
    unsigned nan;
};

struct ReadMaximum {
    __device__ Maximum operator()(Maximum left, Maximum right) const {
        const unsigned nan = left.nan | right.nan;
        if (right.value > left.value || (right.value == left.value && right.token < left.token))
            left = right;
        return {left.value, left.token, nan};
    }
};

struct Tile {
    Maximum maximum;
    double weight_sum;
    double mass;
    double normalization;
};

struct TileSelection {
    int stripe;
    double initial;
    double normalization;
    double uniform;
};

using MaximumReduce = cub::BlockReduce<Maximum, threads>;
using MassReduce = cub::BlockReduce<double, threads>;
using MassScan = cub::BlockScan<double, threads>;
using TokenReduce = cub::BlockReduce<int32_t, threads>;

__device__ float score(const uint16_t* row, int token) {
    return __uint_as_float(static_cast<uint32_t>(row[token]) << 16U);
}

__device__ Tile* row_tiles(const OrdinarySampling& batch, int lane) {
    return static_cast<Tile*>(batch.tiles) + (static_cast<size_t>(lane) * tile_count);
}

__device__ const uint16_t* logits(const OrdinarySampling& batch, int lane) {
    return batch.logits + (static_cast<size_t>(batch.inputs[lane].score_offset) * vocabulary);
}

__device__ Maximum tile_maximum(const Tile* tiles, int thread) {
    if (thread < tile_count)
        return tiles[thread].maximum;
    return {-CUDART_INF_F, vocabulary, 0};
}

__global__ void find_maximum(OrdinarySampling batch) {
    const int lane = static_cast<int>(blockIdx.y);
    const int tile = static_cast<int>(blockIdx.x);
    const int first = tile * tile_tokens;
    const auto* row = logits(batch, lane);
    Maximum local{-CUDART_INF_F, vocabulary, 0};
    for (int token = first + static_cast<int>(threadIdx.x);
         token < min(first + tile_tokens, vocabulary); token += threads) {
        const float value = score(row, token);
        const bool nan = isnan(value);
        local = ReadMaximum{}(local, {nan ? -CUDART_INF_F : value, token, nan ? 1U : 0U});
    }
    __shared__ MaximumReduce::TempStorage scratch;
    const Maximum maximum = MaximumReduce(scratch).Reduce(local, ReadMaximum{});
    if (threadIdx.x == 0)
        row_tiles(batch, lane)[tile].maximum = maximum;
}

__global__ void calculate_weights(OrdinarySampling batch) {
    const int lane = static_cast<int>(blockIdx.y);
    const int tile = static_cast<int>(blockIdx.x);
    if (batch.inputs[lane].greedy)
        return;
    auto* tiles = row_tiles(batch, lane);
    const int thread = static_cast<int>(threadIdx.x);
    __shared__ MaximumReduce::TempStorage max_scratch;
    __shared__ MassReduce::TempStorage mass_scratch;
    __shared__ Maximum maximum;
    const auto selected =
        MaximumReduce(max_scratch).Reduce(tile_maximum(tiles, thread), ReadMaximum{});
    if (thread == 0)
        maximum = selected;
    __syncthreads();
    if (maximum.nan != 0 || !isfinite(maximum.value)) {
        if (thread == 0)
            tiles[tile].weight_sum = 0;
        return;
    }
    const auto* row = logits(batch, lane);
    auto* weights = batch.weights + (static_cast<size_t>(lane) * vocabulary);
    const int first = tile * tile_tokens;
    const int end = min(first + tile_tokens, vocabulary);
    double local = 0;
    for (int token = first + thread; token < end; token += threads) {
        const auto weight =
            static_cast<float>(exp(static_cast<double>(score(row, token)) - maximum.value));
        weights[token] = weight;
        local += weight;
    }
    const double sum = MassReduce(mass_scratch).Sum(local);
    if (thread == 0)
        tiles[tile].weight_sum = sum;
}

__device__ float probability(float weight, double normalization) {
    return static_cast<float>(static_cast<double>(weight) / normalization);
}

__global__ void calculate_masses(OrdinarySampling batch) {
    const int lane = static_cast<int>(blockIdx.y);
    const int tile = static_cast<int>(blockIdx.x);
    if (batch.inputs[lane].greedy)
        return;
    auto* tiles = row_tiles(batch, lane);
    const int thread = static_cast<int>(threadIdx.x);
    __shared__ MassReduce::TempStorage scratch;
    __shared__ double normalization;
    const double total =
        MassReduce(scratch).Sum(thread < tile_count ? tiles[thread].weight_sum : 0);
    if (thread == 0) {
        normalization = total;
        if (tile == 0)
            tiles[0].normalization = total;
    }
    __syncthreads();
    if (normalization == 0)
        return;
    const auto* weights = batch.weights + (static_cast<size_t>(lane) * vocabulary);
    const int first = tile * tile_tokens;
    double local = 0;
    for (int token = first + thread; token < min(first + tile_tokens, vocabulary); token += threads)
        local += probability(weights[token], normalization);
    const double mass = MassReduce(scratch).Sum(local);
    if (thread == 0)
        tiles[tile].mass = mass;
}

__device__ void select_greedy(const OrdinarySampling& batch, int lane, const Tile* tiles,
                              int thread) {
    __shared__ MaximumReduce::TempStorage scratch;
    const auto maximum = MaximumReduce(scratch).Reduce(tile_maximum(tiles, thread), ReadMaximum{});
    if (thread == 0)
        batch.tokens[lane] =
            isfinite(maximum.value) && !isnan(score(logits(batch, lane), 0)) ? maximum.token : -1;
}

__device__ int32_t select_tile_token(const float* weights, TileSelection selection) {
    const auto [stripe, initial, normalization, uniform] = selection;
    __shared__ MassScan::TempStorage scan;
    __shared__ TokenReduce::TempStorage reduce;
    const int thread = static_cast<int>(threadIdx.x);
    int32_t candidate = vocabulary;
    double prefix = initial;
    for (int first = stripe * tile_tokens; first < (stripe + 1) * tile_tokens; first += threads) {
        const int token = first + thread;
        const double mass = token < vocabulary ? probability(weights[token], normalization) : 0;
        double before = 0;
        double total = 0;
        MassScan(scan).ExclusiveSum(mass, before, total);
        if (uniform > (prefix + before) + cumulative_error &&
            uniform < (prefix + before + mass) - cumulative_error)
            candidate = token;
        prefix += total;
        __syncthreads();
    }
    return TokenReduce(reduce).Reduce(candidate, cuda::minimum<>{});
}

__global__ void select_token(OrdinarySampling batch) {
    const int lane = static_cast<int>(blockIdx.x);
    const int thread = static_cast<int>(threadIdx.x);
    const auto* tiles = row_tiles(batch, lane);
    if (batch.inputs[lane].greedy) {
        select_greedy(batch, lane, tiles, thread);
        return;
    }
    if (tiles[0].normalization == 0) {
        if (thread == 0)
            batch.tokens[lane] = -1;
        return;
    }
    __shared__ MassScan::TempStorage scan;
    __shared__ TokenReduce::TempStorage reduce;
    __shared__ int stripe;
    __shared__ double prefix[tile_count];
    const double uniform = batch.inputs[lane].uniform;
    const double mass = thread < tile_count ? tiles[thread].mass : 0;
    double before = 0;
    MassScan(scan).ExclusiveSum(mass, before);
    const int candidate = mass > 0 && uniform <= before + mass ? thread : tile_count;
    const int winner = TokenReduce(reduce).Reduce(candidate, cuda::minimum<>{});
    if (thread == 0)
        stripe = winner;
    if (thread < tile_count)
        prefix[thread] = before;
    __syncthreads();
    int32_t token = vocabulary;
    if (stripe != tile_count) {
        const auto* weights = batch.weights + (static_cast<size_t>(lane) * vocabulary);
        const TileSelection selection{stripe, prefix[stripe], tiles[0].normalization, uniform};
        token = select_tile_token(weights, selection);
    }
    if (thread == 0)
        batch.tokens[lane] = token == vocabulary ? ordinary_sample_host : token;
}

}

size_t ordinary_sampling_tile_bytes(int32_t rows) noexcept {
    return static_cast<size_t>(rows) * tile_count * sizeof(Tile);
}

cudaError_t sample_ordinary(const OrdinarySampling& batch, int32_t rows, cudaStream_t stream) {
    if (rows == 0)
        return cudaSuccess;
    const dim3 grid(tile_count, static_cast<unsigned>(rows));
    find_maximum<<<grid, threads, 0, stream>>>(batch);
    if (batch.weights != nullptr) {
        calculate_weights<<<grid, threads, 0, stream>>>(batch);
        calculate_masses<<<grid, threads, 0, stream>>>(batch);
    }
    select_token<<<rows, threads, 0, stream>>>(batch);
    return cudaGetLastError();
}

}
