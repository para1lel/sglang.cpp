#include "sglang/model_deepseek_v41/core.h"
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
static_assert(tile_count <= threads && vocabulary % 2 == 0);
struct Maximum {
    float value;
    int token;
    unsigned nan;
};
struct ReadMaximum {
    __device__ Maximum operator()(Maximum l, Maximum r) const {
        const unsigned nan = l.nan | r.nan;
        if (r.value > l.value || (r.value == l.value && r.token < l.token))
            l = r;
        return {l.value, l.token, nan};
    }
};
struct Tile {
    Maximum maximum;
    double weight_sum, mass, normalization;
};
struct TileSelection {
    int stripe;
    double initial, normalization, uniform;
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
    return thread < tile_count ? tiles[thread].maximum : Maximum{-CUDART_INF_F, vocabulary, 0};
}
__device__ float probability(float weight, double norm) {
    return static_cast<float>(static_cast<double>(weight) / norm);
}
__global__ void widen(const ushort2* input, float2* output, int pairs) {
    const auto i = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    if (i < pairs) {
        const auto b = input[i];
        output[i] = make_float2(__uint_as_float(static_cast<uint32_t>(b.x) << 16U),
                                __uint_as_float(static_cast<uint32_t>(b.y) << 16U));
    }
}
__global__ void find_maximum(OrdinarySampling batch) {
    const int lane = static_cast<int>(blockIdx.y);
    const int tile = static_cast<int>(blockIdx.x);
    const int first = tile * tile_tokens;
    const auto* row = logits(batch, lane);
    Maximum local{-CUDART_INF_F, vocabulary, 0};
    for (int t = first + static_cast<int>(threadIdx.x); t < min(first + tile_tokens, vocabulary);
         t += threads) {
        const float v = score(row, t);
        const bool nan = isnan(v);
        local = ReadMaximum{}(local, {nan ? -CUDART_INF_F : v, t, nan ? 1U : 0U});
    }
    __shared__ MaximumReduce::TempStorage scratch;
    const Maximum mx = MaximumReduce(scratch).Reduce(local, ReadMaximum{});
    if (threadIdx.x == 0)
        row_tiles(batch, lane)[tile].maximum = mx;
}
__global__ void calculate_weights(OrdinarySampling batch) {
    const int lane = static_cast<int>(blockIdx.y);
    const int tile = static_cast<int>(blockIdx.x);
    if (batch.inputs[lane].greedy)
        return;
    auto* tiles = row_tiles(batch, lane);
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ MaximumReduce::TempStorage max_s;
    __shared__ MassReduce::TempStorage mass_s;
    __shared__ Maximum mx;
    const auto sel = MaximumReduce(max_s).Reduce(tile_maximum(tiles, tid), ReadMaximum{});
    if (tid == 0)
        mx = sel;
    __syncthreads();
    if (mx.nan != 0 || !isfinite(mx.value)) {
        if (tid == 0)
            tiles[tile].weight_sum = 0;
        return;
    }
    const auto* row = logits(batch, lane);
    auto* weights = batch.weights + (static_cast<size_t>(lane) * vocabulary);
    const int first = tile * tile_tokens;
    const int end = min(first + tile_tokens, vocabulary);
    double local = 0;
    for (int t = first + tid; t < end; t += threads) {
        const auto w = static_cast<float>(exp(static_cast<double>(score(row, t)) - mx.value));
        weights[t] = w;
        local += w;
    }
    const double sum = MassReduce(mass_s).Sum(local);
    if (tid == 0)
        tiles[tile].weight_sum = sum;
}
__global__ void calculate_masses(OrdinarySampling batch) {
    const int lane = static_cast<int>(blockIdx.y);
    const int tile = static_cast<int>(blockIdx.x);
    if (batch.inputs[lane].greedy)
        return;
    auto* tiles = row_tiles(batch, lane);
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ MassReduce::TempStorage scratch;
    __shared__ double norm;
    const double total = MassReduce(scratch).Sum(tid < tile_count ? tiles[tid].weight_sum : 0);
    if (tid == 0) {
        norm = total;
        if (tile == 0)
            tiles[0].normalization = total;
    }
    __syncthreads();
    if (norm == 0)
        return;
    const auto* weights = batch.weights + (static_cast<size_t>(lane) * vocabulary);
    const int first = tile * tile_tokens;
    double local = 0;
    for (int t = first + tid; t < min(first + tile_tokens, vocabulary); t += threads)
        local += probability(weights[t], norm);
    const double mass = MassReduce(scratch).Sum(local);
    if (tid == 0)
        tiles[tile].mass = mass;
}
__device__ int32_t select_tile_token(const float* weights, TileSelection sel) {
    const auto [stripe, initial, norm, uniform] = sel;
    __shared__ MassScan::TempStorage scan;
    __shared__ TokenReduce::TempStorage reduce;
    const int tid = static_cast<int>(threadIdx.x);
    int32_t cand = vocabulary;
    double prefix = initial;
    for (int first = stripe * tile_tokens; first < (stripe + 1) * tile_tokens; first += threads) {
        const int t = first + tid;
        const double mass = t < vocabulary ? probability(weights[t], norm) : 0;
        double before = 0;
        double total = 0;
        MassScan(scan).ExclusiveSum(mass, before, total);
        if (uniform > (prefix + before) + cumulative_error &&
            uniform < (prefix + before + mass) - cumulative_error)
            cand = t;
        prefix += total;
        __syncthreads();
    }
    return TokenReduce(reduce).Reduce(cand, cuda::minimum<>{});
}
__global__ void select_token(OrdinarySampling batch) {
    const int lane = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const auto* tiles = row_tiles(batch, lane);
    if (batch.inputs[lane].greedy) {
        __shared__ MaximumReduce::TempStorage s;
        const auto mx = MaximumReduce(s).Reduce(tile_maximum(tiles, tid), ReadMaximum{});
        if (tid == 0)
            batch.tokens[lane] =
                isfinite(mx.value) && !isnan(score(logits(batch, lane), 0)) ? mx.token : -1;
        return;
    }
    if (tiles[0].normalization == 0) {
        if (tid == 0)
            batch.tokens[lane] = -1;
        return;
    }
    __shared__ MassScan::TempStorage scan;
    __shared__ TokenReduce::TempStorage reduce;
    __shared__ int stripe;
    __shared__ double prefix[tile_count];
    const double uniform = batch.inputs[lane].uniform;
    const double mass = tid < tile_count ? tiles[tid].mass : 0;
    double before = 0;
    MassScan(scan).ExclusiveSum(mass, before);
    const int winner = TokenReduce(reduce).Reduce(
        mass > 0 && uniform <= before + mass ? tid : tile_count, cuda::minimum<>{});
    if (tid == 0)
        stripe = winner;
    if (tid < tile_count)
        prefix[tid] = before;
    __syncthreads();
    int32_t token = vocabulary;
    if (stripe != tile_count) {
        const auto* weights = batch.weights + (static_cast<size_t>(lane) * vocabulary);
        token =
            select_tile_token(weights, {stripe, prefix[stripe], tiles[0].normalization, uniform});
    }
    if (tid == 0)
        batch.tokens[lane] = token == vocabulary ? ordinary_sample_host : token;
}
}
cudaError_t widen_target_scores(const void* input, float* output, int32_t rows,
                                cudaStream_t stream) {
    const int pairs = rows * (vocabulary / 2);
    widen<<<(pairs + threads - 1) / threads, threads, 0, stream>>>(
        static_cast<const ushort2*>(input), reinterpret_cast<float2*>(output), pairs);
    return cudaGetLastError();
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
