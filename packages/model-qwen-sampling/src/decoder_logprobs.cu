#include "sglang/model_qwen_sampling/detail/sampling_kernels.h"

#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_reduce.cuh>
#include <math_constants.h>

#include <cfloat>
#include <cstdint>
#include <type_traits>

namespace sglang::decoder::sampling_kernels {
namespace {

constexpr int threads = 256;
constexpr int items = 4;
constexpr int tile_size = threads * items;
constexpr int max_vocabulary = threads * tile_size;
constexpr unsigned token_bits = 18;
constexpr unsigned token_mask = (1U << token_bits) - 1;
static_assert(max_vocabulary == token_mask + 1);
using Key = std::uint64_t;
using Sort = cub::BlockRadixSort<Key, threads, items>;
using FloatReduce = cub::BlockReduce<float, threads>;
using KeyReduce = cub::BlockReduce<Key, threads>;

struct Tile {
    float maximum;
    float mass;
    Key ranked[decoder_max_generated_top_logprobs];
};

struct Scratch {
    Tile tiles[threads];
    GeneratedLogprobReadback result;
};

struct Ranking {
    int vocabulary;
    int top;
};

struct RowSelection {
    const TextLogitCandidate* winner;
    int token;
};

template <typename Score> __device__ Key rank_key(Score raw, unsigned token) {
    constexpr bool bf16 = std::is_same_v<Score, __nv_bfloat16>;
    constexpr unsigned sign = bf16 ? 0x8000U : 0x80000000U;
    constexpr unsigned mask = bf16 ? 0xffffU : 0xffffffffU;
    unsigned bits = 0;
    if constexpr (bf16) {
        bits = __bfloat16_as_ushort(raw);
    } else {
        bits = __float_as_uint(raw);
    }
    if ((bits & (sign - 1)) == 0) {
        bits = 0;
    }
    const unsigned ordered = bits ^ (bits & sign ? mask : sign);
    return (Key{ordered} << token_bits) | (token_mask - token);
}

__device__ int token_id(Key key) {
    return static_cast<int>(token_mask - (key & token_mask));
}

template <typename Score>
__global__ void measure_tiles(const Score* logits, Ranking ranking, Tile* tiles) {
    __shared__ union {
        FloatReduce::TempStorage reduce;
        Sort::TempStorage sort;
    } temporary;
    __shared__ float maximum;
    __shared__ int invalid;
    float scores[items];
    Key keys[items];
    float local_max = -CUDART_INF_F;
    bool bad = false;
    const int thread = static_cast<int>(threadIdx.x);
    const int base = (static_cast<int>(blockIdx.x) * tile_size) + thread;
    for (int item = 0; item < items; ++item) {
        const int token = base + (item * threads);
        const auto raw =
            token < ranking.vocabulary ? logits[token] : static_cast<Score>(-CUDART_INF_F);
        const auto score = static_cast<float>(raw);
        scores[item] = score;
        if (ranking.top != 0) {
            keys[item] =
                token < ranking.vocabulary ? rank_key(raw, static_cast<unsigned>(token)) : 0;
        }
        bad |= isnan(score) || score == CUDART_INF_F;
        local_max = fmaxf(local_max, score);
    }
    const int bad_count = __syncthreads_count(bad);
    const float best = FloatReduce(temporary.reduce).Reduce(local_max, cuda::maximum<>{});
    if (threadIdx.x == 0) {
        maximum = best;
        invalid = bad_count;
    }
    __syncthreads();
    float mass = 0;
    if (isfinite(maximum)) {
        for (float score : scores) {
            mass += expf(score - maximum);
        }
    }
    const float tile_mass = FloatReduce(temporary.reduce).Sum(mass);
    auto& tile = tiles[blockIdx.x];
    if (threadIdx.x == 0) {
        tile.maximum = invalid ? CUDART_INF_F : maximum;
        tile.mass = tile_mass;
    }
    if (ranking.top != 0) {
        __syncthreads();
        constexpr int key_bits = token_bits + (8 * sizeof(Score));
        Sort(temporary.sort).SortDescendingBlockedToStriped(keys, 0, key_bits);
        if (thread < ranking.top) {
            tile.ranked[thread] = keys[0];
        }
    }
}

__device__ float log_probability(float score, float maximum, float log_mass) {
    return fmaxf(-FLT_MAX, (score - maximum) - log_mass);
}

template <typename Score>
__global__ void finish_row(const Score* logits, Ranking ranking, RowSelection selection, int count,
                           Scratch* scratch) {
    __shared__ union {
        FloatReduce::TempStorage reduce;
        KeyReduce::TempStorage rank;
    } temporary;
    __shared__ float maximum;
    __shared__ float log_mass;
    __shared__ Key best;
    const int index = static_cast<int>(threadIdx.x);
    const auto* tile = index < count ? scratch->tiles + index : nullptr;
    const float tile_max = tile ? tile->maximum : -CUDART_INF_F;
    const float row_max = FloatReduce(temporary.reduce).Reduce(tile_max, cuda::maximum<>{});
    if (index == 0) {
        maximum = row_max;
        scratch->result.selected = {-1, 0.0F};
    }
    __syncthreads();
    const int chosen = selection.winner ? selection.winner->token_id : selection.token;
    if (!isfinite(maximum) || chosen < 0 || chosen >= ranking.vocabulary) {
        return;
    }
    const float mass = isfinite(tile_max) ? tile->mass * expf(tile_max - maximum) : 0.0F;
    const float total = FloatReduce(temporary.reduce).Sum(mass);
    if (index == 0) {
        log_mass = logf(total);
        scratch->result.selected = {
            chosen,
            log_probability(static_cast<float>(logits[chosen]), maximum, log_mass),
        };
    }
    __syncthreads();
    int cursor = 0;
    for (int rank = 0; rank < ranking.top; ++rank) {
        const Key candidate = tile ? tile->ranked[cursor] : 0;
        const Key key = KeyReduce(temporary.rank).Reduce(candidate, cuda::maximum<>{});
        if (index == 0) {
            best = key;
            const int token = token_id(key);
            scratch->result.alternatives[rank] = {
                token,
                log_probability(static_cast<float>(logits[token]), maximum, log_mass),
            };
        }
        __syncthreads();
        cursor += candidate == best;
        __syncthreads();
    }
}

template <typename Score>
cudaError_t enqueue_logprobs(const Score* logits, Ranking ranking, RowSelection selection,
                             void* workspace, GeneratedLogprobReadback* host, cudaStream_t stream) {
    const auto [vocabulary, top] = ranking;
    if (!logits || (!selection.winner && (selection.token < 0 || selection.token >= vocabulary)) ||
        !workspace || !host || vocabulary < 1 || vocabulary > max_vocabulary || top < 0 ||
        top > decoder_max_generated_top_logprobs || top > vocabulary) {
        return cudaErrorInvalidValue;
    }
    auto* scratch = static_cast<Scratch*>(workspace);
    const int count = (vocabulary + tile_size - 1) / tile_size;
    auto status = cudaMemsetAsync(&scratch->result, 0, sizeof(scratch->result), stream);
    if (status != cudaSuccess)
        return status;
    measure_tiles<<<count, threads, 0, stream>>>(logits, ranking, scratch->tiles);
    status = cudaGetLastError();
    if (status != cudaSuccess)
        return status;
    finish_row<<<1, threads, 0, stream>>>(logits, ranking, selection, count, scratch);
    status = cudaGetLastError();
    if (status != cudaSuccess)
        return status;
    return cudaMemcpyAsync(host, &scratch->result,
                           offsetof(GeneratedLogprobReadback, alternatives) +
                               (top * sizeof(DecoderLogprob)),
                           cudaMemcpyDeviceToHost, stream);
}
}

std::size_t generated_logprob_workspace_bytes() {
    return sizeof(Scratch);
}

cudaError_t enqueue_generated_logprobs(const __nv_bfloat16* logits, int vocabulary,
                                       const TextLogitCandidate* winner, int top, void* workspace,
                                       GeneratedLogprobReadback* host, cudaStream_t stream,
                                       const float* biased_logits) {
    if (winner == nullptr)
        return cudaErrorInvalidValue;
    if (biased_logits != nullptr) {
        return enqueue_logprobs(biased_logits, {vocabulary, top}, {winner, 0}, workspace, host,
                                stream);
    }
    return enqueue_logprobs(logits, {vocabulary, top}, {winner, 0}, workspace, host, stream);
}

cudaError_t enqueue_prompt_logprobs(const __nv_bfloat16* logits, int vocabulary, int token, int top,
                                    void* workspace, GeneratedLogprobReadback* host,
                                    cudaStream_t stream) {
    return enqueue_logprobs(logits, {vocabulary, top}, {nullptr, token}, workspace, host, stream);
}

}
