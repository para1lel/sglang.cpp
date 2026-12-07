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
struct ReadMax {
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
using MaxReduce = cub::BlockReduce<Maximum, threads>;
using MassReduce = cub::BlockReduce<double, threads>;
using MassScan = cub::BlockScan<double, threads>;
using TokenReduce = cub::BlockReduce<int32_t, threads>;
__device__ float score(const uint16_t* row, int t) {
    return __uint_as_float(static_cast<uint32_t>(row[t]) << 16U);
}
__device__ Tile* row_tiles(const OrdinarySampling& b, int lane) {
    return static_cast<Tile*>(b.tiles) + (static_cast<size_t>(lane) * tile_count);
}
__device__ const uint16_t* logits(const OrdinarySampling& b, int lane) {
    return b.logits + (static_cast<size_t>(b.inputs[lane].score_offset) * vocabulary);
}
__device__ Maximum tile_max(const Tile* tiles, int tid) {
    return tid < tile_count ? tiles[tid].maximum : Maximum{-CUDART_INF_F, vocabulary, 0};
}
__global__ void widen(const ushort2* in, float2* out, int pairs) {
    const auto i = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    if (i < pairs) {
        const auto b = in[i];
        out[i] = make_float2(__uint_as_float(static_cast<uint32_t>(b.x) << 16U),
                             __uint_as_float(static_cast<uint32_t>(b.y) << 16U));
    }
}
__global__ void find_maximum(OrdinarySampling b) {
    const int lane = static_cast<int>(blockIdx.y);
    const int tile = static_cast<int>(blockIdx.x);
    const int first = tile * tile_tokens;
    const auto* row = logits(b, lane);
    Maximum local{-CUDART_INF_F, vocabulary, 0};
    for (int t = first + static_cast<int>(threadIdx.x); t < min(first + tile_tokens, vocabulary);
         t += threads) {
        const float v = score(row, t);
        const bool nan = isnan(v);
        local = ReadMax{}(local, {nan ? -CUDART_INF_F : v, t, nan ? 1U : 0U});
    }
    __shared__ MaxReduce::TempStorage s;
    const Maximum mx = MaxReduce(s).Reduce(local, ReadMax{});
    if (threadIdx.x == 0)
        row_tiles(b, lane)[tile].maximum = mx;
}
__global__ void calc_weights(OrdinarySampling b) {
    const int lane = static_cast<int>(blockIdx.y);
    const int tile = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (b.inputs[lane].greedy)
        return;
    auto* tiles = row_tiles(b, lane);
    __shared__ union {
        MaxReduce::TempStorage m;
        MassReduce::TempStorage s;
    } tmp;
    __shared__ Maximum mx;
    const auto sel = MaxReduce(tmp.m).Reduce(tile_max(tiles, tid), ReadMax{});
    if (tid == 0)
        mx = sel;
    __syncthreads();
    if (mx.nan != 0 || !isfinite(mx.value)) {
        if (tid == 0)
            tiles[tile].weight_sum = 0;
        return;
    }
    const auto* row = logits(b, lane);
    auto* weights = b.weights + (static_cast<size_t>(lane) * vocabulary);
    const int first = tile * tile_tokens;
    double local = 0;
    for (int t = first + tid; t < min(first + tile_tokens, vocabulary); t += threads) {
        const auto w = static_cast<float>(exp(static_cast<double>(score(row, t)) - mx.value));
        weights[t] = w;
        local += w;
    }
    const double sum = MassReduce(tmp.s).Sum(local);
    if (tid == 0)
        tiles[tile].weight_sum = sum;
}
__global__ void calc_masses(OrdinarySampling b) {
    const int lane = static_cast<int>(blockIdx.y);
    const int tile = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (b.inputs[lane].greedy)
        return;
    auto* tiles = row_tiles(b, lane);
    __shared__ MassReduce::TempStorage s;
    __shared__ double norm;
    const double total = MassReduce(s).Sum(tid < tile_count ? tiles[tid].weight_sum : 0);
    if (tid == 0) {
        norm = total;
        if (tile == 0)
            tiles[0].normalization = total;
    }
    __syncthreads();
    if (norm == 0)
        return;
    const auto* weights = b.weights + (static_cast<size_t>(lane) * vocabulary);
    const int first = tile * tile_tokens;
    double local = 0;
    for (int t = first + tid; t < min(first + tile_tokens, vocabulary); t += threads)
        local += static_cast<float>(static_cast<double>(weights[t]) / norm);
    const double mass = MassReduce(s).Sum(local);
    if (tid == 0)
        tiles[tile].mass = mass;
}
struct StripeQuery {
    const float* weights;
    double norm;
    double pfx;
    double u;
    int stripe;
};
__device__ int32_t scan_stripe(StripeQuery q, int tid, MassScan::TempStorage& sc,
                               TokenReduce::TempStorage& r) {
    int32_t cand = vocabulary;
    for (int f = q.stripe * tile_tokens; f < (q.stripe + 1) * tile_tokens; f += threads) {
        const int t = f + tid;
        const double m =
            t < vocabulary ? static_cast<float>(static_cast<double>(q.weights[t]) / q.norm) : 0;
        double b0 = 0;
        double tot = 0;
        MassScan(sc).ExclusiveSum(m, b0, tot);
        if (q.u > (q.pfx + b0) + cumulative_error && q.u < (q.pfx + b0 + m) - cumulative_error)
            cand = t;
        q.pfx += tot;
        __syncthreads();
    }
    return TokenReduce(r).Reduce(cand, cuda::minimum<>{});
}
__global__ void select_token(OrdinarySampling b) {
    const int lane = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const auto* tiles = row_tiles(b, lane);
    __shared__ union {
        MaxReduce::TempStorage m;
        MassScan::TempStorage sc;
        TokenReduce::TempStorage r;
    } tmp;
    if (b.inputs[lane].greedy) {
        const auto mx = MaxReduce(tmp.m).Reduce(tile_max(tiles, tid), ReadMax{});
        if (tid == 0)
            b.tokens[lane] =
                isfinite(mx.value) && !isnan(score(logits(b, lane), 0)) ? mx.token : -1;
        return;
    }
    if (tiles[0].normalization == 0) {
        if (tid == 0)
            b.tokens[lane] = -1;
        return;
    }
    __shared__ int stripe;
    __shared__ double prefix_tbl[tile_count];
    const double u = b.inputs[lane].uniform;
    const double mass = tid < tile_count ? tiles[tid].mass : 0;
    double before = 0;
    MassScan(tmp.sc).ExclusiveSum(mass, before);
    __syncthreads();
    const int win = TokenReduce(tmp.r).Reduce(mass > 0 && u <= before + mass ? tid : tile_count,
                                              cuda::minimum<>{});
    if (tid == 0)
        stripe = win;
    if (tid < tile_count)
        prefix_tbl[tid] = before;
    __syncthreads();
    int32_t token = vocabulary;
    if (stripe != tile_count)
        token = scan_stripe(StripeQuery(b.weights + (static_cast<size_t>(lane) * vocabulary),
                                        tiles[0].normalization, prefix_tbl[stripe], u, stripe),
                            tid, tmp.sc, tmp.r);
    if (tid == 0)
        b.tokens[lane] = token == vocabulary ? ordinary_sample_host : token;
}
}
cudaError_t widen_target_scores(const void* in, float* out, int32_t rows, cudaStream_t stream) {
    const int pairs = rows * (vocabulary / 2);
    widen<<<(pairs + threads - 1) / threads, threads, 0, stream>>>(
        static_cast<const ushort2*>(in), reinterpret_cast<float2*>(out), pairs);
    return cudaGetLastError();
}
size_t ordinary_sampling_tile_bytes(int32_t rows) noexcept {
    return static_cast<size_t>(rows) * tile_count * sizeof(Tile);
}
cudaError_t sample_ordinary(const OrdinarySampling& b, int32_t rows, cudaStream_t stream) {
    if (rows == 0)
        return cudaSuccess;
    const dim3 grid(tile_count, static_cast<unsigned>(rows));
    find_maximum<<<grid, threads, 0, stream>>>(b);
    if (b.weights != nullptr) {
        calc_weights<<<grid, threads, 0, stream>>>(b);
        calc_masses<<<grid, threads, 0, stream>>>(b);
    }
    select_token<<<rows, threads, 0, stream>>>(b);
    return cudaGetLastError();
}
}
