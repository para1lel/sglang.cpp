#include "sglang/model_qwen_sampling/detail/sampling_kernels.h"

#include <cub/block/block_reduce.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cfloat>
#include <type_traits>

namespace sglang::decoder {
namespace {

constexpr int group_size = 256;
constexpr int max_vocabulary = 1 << 18;
using ScoreKey = std::uint64_t;

template <typename Reached>
__device__ __forceinline__ int first_reached(int first, int last, Reached reached) {
    while (first < last) {
        const int mid = first + ((last - first) / 2);
        if (reached(mid))
            last = mid;
        else
            first = mid + 1;
    }
    return first;
}

__device__ bool is_allowed(LogitMasks m, int tok) {
    const auto bit = std::uint32_t{1} << (static_cast<unsigned>(tok) % 32U);
    const int w = tok / 32;
    return (m.allowed == nullptr || (m.allowed[w] & bit) != 0U) &&
           (m.denied == nullptr || (m.denied[w] & bit) == 0U);
}

__device__ float subtract_history(float score, OutputPenalties p, int tok, int prev, bool& seen) {
    float total = 0.0F;
    if (p.frequency_totals != nullptr) {
        total = p.frequency_totals[tok];
        if (tok == prev) {
            total += p.frequency;
            p.frequency_totals[tok] = total;
        }
    }
    if (p.seen != nullptr) {
        if (tok == prev)
            p.seen[tok] = 1;
        seen = p.seen[tok] != 0;
        if (seen)
            total += p.presence;
    }
    return score - total;
}

struct BestDouble {
    double score;
    int token;
};
struct BestDoubleOp {
    __device__ BestDouble operator()(BestDouble a, BestDouble b) const {
        if (a.token < 0)
            return b;
        if (b.token < 0)
            return a;
        if (a.score == b.score)
            return a.token < b.token ? a : b;
        return a.score > b.score ? a : b;
    }
};
struct RepState {
    unsigned invalid;
    BestDouble tiles[1024];
    GeneratedLogprobReadback logprobs;
};
struct RankScratch {
    RepState* state;
    double* scores;
    ScoreKey *keys, *skeys;
    int *tokens, *ranked;
    double *weights, *prefix;
    void* temporary;
    std::size_t overhead;
};

RankScratch make_scratch(void* workspace, int vocab, bool has_scores, bool ranked) {
    const auto base = reinterpret_cast<std::uintptr_t>(workspace);
    auto align = [](std::size_t n) { return (n + 255) & ~std::size_t{255}; };
    std::size_t off = align(sizeof(RepState));
    const auto v = static_cast<std::size_t>(vocab);
    const auto take = [&](std::size_t bytes) {
        const auto ptr = base + off;
        off += align(bytes);
        return ptr;
    };
    RankScratch s{};
    s.state = static_cast<RepState*>(workspace);
    if (has_scores)
        s.scores = reinterpret_cast<double*>(take(v * sizeof(double)));
    if (ranked) {
        s.keys = reinterpret_cast<ScoreKey*>(take(v * sizeof(ScoreKey)));
        s.skeys = reinterpret_cast<ScoreKey*>(take(v * sizeof(ScoreKey)));
        s.tokens = reinterpret_cast<int*>(take(v * sizeof(int)));
        s.ranked = reinterpret_cast<int*>(take(v * sizeof(int)));
        s.weights = reinterpret_cast<double*>(take(v * sizeof(double)));
        s.prefix = reinterpret_cast<double*>(take(v * sizeof(double)));
    }
    s.temporary = reinterpret_cast<void*>(base + off);
    s.overhead = off;
    return s;
}

template <typename T> __global__ void encode_keys(const T* scores, int vocab, RankScratch s) {
    const int tok = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    if (tok >= vocab)
        return;
    const auto v = static_cast<double>(scores[tok]);
    ScoreKey key = 0ULL;
    if (isnan(v) || v == CUDART_INF) {
        key = ~ScoreKey{0};
        atomicOr(&s.state->invalid, 1U);
    } else if (v != -CUDART_INF) {
        const auto bits = static_cast<ScoreKey>(__double_as_longlong(v == 0.0 ? 0.0 : v));
        key = bits ^ ((bits & (ScoreKey{1} << 63)) != 0ULL ? ~ScoreKey{0} : (ScoreKey{1} << 63));
    }
    s.keys[tok] = key;
    s.tokens[tok] = tok;
}

template <typename T>
__global__ void calc_weights(const T* scores, int vocab, RankScratch s, double temp) {
    const int rank = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    if (rank >= vocab)
        return;
    const auto peak = static_cast<double>(scores[s.ranked[0]]);
    const auto v = static_cast<double>(scores[s.ranked[rank]]);
    s.weights[rank] = (s.state->invalid == 0U && isfinite(peak) && isfinite(v))
                          ? exp(fmin(0.0, (v - peak) / temp))
                          : 0.0;
}

__device__ int choose_rank(RankScratch s, int vocab, SamplingParameters p, double u) {
    const auto cross = [&](int n, double cut) {
        return first_reached(0, n, [=](int i) { return s.prefix[i] > cut; });
    };
    int keep = min(vocab, p.top_k);
    if (p.top_p < 1.0)
        keep = min(keep, cross(keep, p.top_p * s.prefix[vocab - 1]) + 1);
    if (p.min_p > 0.0)
        keep = first_reached(1, keep, [=](int i) { return !(s.weights[i] >= p.min_p); });
    const double mass = s.prefix[keep - 1];
    return cross(keep, min(u * mass, nextafter(mass, 0.0)));
}

__global__ void sample_ranked(RankScratch s, int vocab, SamplingParameters p, double u,
                              int* token) {
    *token = s.prefix[vocab - 1] > 0.0 ? s.ranked[choose_rank(s, vocab, p, u)] : -1;
}

__global__ void score_ranked(int vocab, RankScratch s, int top, int* token) {
    const int rank = static_cast<int>(threadIdx.x);
    const int winner = s.ranked[0];
    const double mass = s.prefix[vocab - 1];
    if (rank == 0) {
        *token = mass > 0.0 ? winner : -1;
        s.state->logprobs.selected = {*token, mass > 0.0 ? static_cast<float>(-log(mass)) : 0.0F};
    }
    if (rank < top && mass > 0.0) {
        const int id = s.ranked[rank];
        const double lp = (s.scores[id] - s.scores[winner]) - log(mass);
        s.state->logprobs.alternatives[rank] = {
            id,
            static_cast<float>(fmax(-static_cast<double>(FLT_MAX), lp)),
        };
    }
}

template <typename T>
cudaError_t sort_and_weight(const T* scores, int vocab, RankScratch s, double temp,
                            cudaStream_t stream, std::size_t bytes) {
    const int blocks = (vocab + group_size - 1) / group_size;
    encode_keys<<<blocks, group_size, 0, stream>>>(scores, vocab, s);
    auto st = cudaGetLastError();
    auto temp_bytes = bytes - s.overhead;
    if (st == cudaSuccess)
        st = cub::DeviceRadixSort::SortPairsDescending(s.temporary, temp_bytes, s.keys, s.skeys,
                                                       s.tokens, s.ranked, vocab, 0, 64, stream);
    if (st == cudaSuccess) {
        calc_weights<<<blocks, group_size, 0, stream>>>(scores, vocab, s, temp);
        st = cudaGetLastError();
    }
    temp_bytes = bytes - s.overhead;
    if (st == cudaSuccess)
        st = cub::DeviceScan::InclusiveSum(s.temporary, temp_bytes, s.weights, s.prefix, vocab,
                                           stream);
    return st;
}

std::size_t ranked_temp_bytes(int vocab) {
    std::size_t sort = 0;
    std::size_t scan = 0;
    cub::DeviceRadixSort::SortPairsDescending(
        nullptr, sort, static_cast<ScoreKey*>(nullptr), static_cast<ScoreKey*>(nullptr),
        static_cast<int*>(nullptr), static_cast<int*>(nullptr), vocab);
    cub::DeviceScan::InclusiveSum(nullptr, scan, static_cast<double*>(nullptr),
                                  static_cast<double*>(nullptr), vocab);
    return std::max(sort, scan);
}

__global__ void init_f32_scores(const __nv_bfloat16* src, float* scores, int vocab,
                                LogitMasks masks, OutputPenalties p, int prev) {
    const int tok = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    if (tok < vocab) {
        bool seen = false;
        const float s = subtract_history(__bfloat162float(src[tok]), p, tok, prev, seen);
        scores[tok] = is_allowed(masks, tok) ? s : -CUDART_INF_F;
    }
}

template <typename T>
__global__ void add_bias_kernel(T* scores, const DecoderLogitBias* bias, int count) {
    const int i = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    if (i < count)
        scores[bias[i].token_id] += static_cast<T>(bias[i].bias);
}

__global__ void prepare_rep(const __nv_bfloat16* src, int vocab, LogitMasks masks,
                            OutputPenalties p, int prev, RankScratch s) {
    const int tok = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    if (tok >= vocab)
        return;
    bool seen = false;
    float base = subtract_history(__bfloat162float(src[tok]), p, tok, prev, seen);
    if (!is_allowed(masks, tok))
        base = -CUDART_INF_F;
    auto v = static_cast<double>(base);
    if (seen && isfinite(v))
        v = v < 0.0 ? v * p.repetition : v / p.repetition;
    s.scores[tok] = v;
}

template <bool Final>
__global__ void rep_argmax(RankScratch s, int count, bool constrained, int* winner) {
    using Reduce = cub::BlockReduce<BestDouble, group_size>;
    __shared__ typename Reduce::TempStorage tmp;
    BestDouble best{-CUDART_INF, -1};
    for (int i = static_cast<int>((blockIdx.x * group_size) + threadIdx.x); i < count;
         i += static_cast<int>(gridDim.x * group_size)) {
        BestDouble cur = Final ? s.state->tiles[i] : BestDouble{s.scores[i], i};
        if (!Final && (isnan(cur.score) || (constrained && !isfinite(cur.score))))
            cur.token = -1;
        best = BestDoubleOp{}(best, cur);
    }
    const BestDouble chosen = Reduce(tmp).Reduce(best, BestDoubleOp{});
    if (threadIdx.x == 0) {
        if constexpr (Final)
            *winner = chosen.token;
        else
            s.state->tiles[blockIdx.x] = chosen;
    }
}

__global__ void validate_allowed(const float* scores, int* token) {
    if (*token >= 0 && !isfinite(scores[*token]))
        *token = -1;
}
}

std::size_t biased_sampling_workspace_bytes(int vocabulary) {
    return make_scratch(nullptr, vocabulary, false, true).overhead + ranked_temp_bytes(vocabulary);
}

cudaError_t sample_logits(const float* scores, int vocabulary, int* token,
                          SamplingParameters parameters, int position, void* workspace,
                          std::size_t workspace_bytes, cudaStream_t stream) {
    if (workspace == nullptr || vocabulary < 1 || vocabulary > max_vocabulary ||
        parameters.top_k < 1)
        return cudaErrorInvalidValue;
    const auto s = make_scratch(workspace, vocabulary, false, true);
    if (workspace_bytes <= s.overhead)
        return cudaErrorInvalidValue;
    auto st = cudaMemsetAsync(s.state, 0, sizeof(unsigned), stream);
    if (st == cudaSuccess)
        st =
            sort_and_weight(scores, vocabulary, s, parameters.temperature, stream, workspace_bytes);
    if (st != cudaSuccess)
        return st;
    sample_ranked<<<1, 1, 0, stream>>>(s, vocabulary, parameters,
                                       sampling_uniform(parameters.seed, position), token);
    return cudaGetLastError();
}

cudaError_t adjust_logits(const __nv_bfloat16* source, float* scores, int vocabulary,
                          const DecoderLogitBias* bias, int count, LogitMasks masks,
                          OutputPenalties penalties, int previous_token, cudaStream_t stream) {
    if (penalties.repetition != 1.0)
        return cudaErrorInvalidValue;
    init_f32_scores<<<(vocabulary + group_size - 1) / group_size, group_size, 0, stream>>>(
        source, scores, vocabulary, masks, penalties, previous_token);
    const auto st = cudaGetLastError();
    if (st != cudaSuccess || count == 0)
        return st;
    add_bias_kernel<<<(count + group_size - 1) / group_size, group_size, 0, stream>>>(scores, bias,
                                                                                      count);
    return cudaGetLastError();
}

std::size_t repetition_workspace_bytes(int vocabulary, bool ranked) {
    return make_scratch(nullptr, vocabulary, true, ranked).overhead +
           (ranked ? ranked_temp_bytes(vocabulary) : 0);
}

cudaError_t select_repetition_logits(const __nv_bfloat16* source, int vocabulary,
                                     const DecoderLogitBias* bias, int bias_count, LogitMasks masks,
                                     OutputPenalties penalties, int previous_token,
                                     RepetitionSelection sel, void* workspace, std::size_t bytes,
                                     cudaStream_t stream) {
    if (workspace == nullptr || vocabulary < 1 || vocabulary > max_vocabulary ||
        sel.token == nullptr || !(penalties.repetition > 0) ||
        sel.top > SGLANG_QWEN_MAX_TOP_LOGPROBS || sel.top > vocabulary ||
        (sel.top >= 0 && sel.logprobs == nullptr)) {
        return cudaErrorInvalidValue;
    }
    const bool ranked = sel.sampling != nullptr || sel.logprobs != nullptr;
    const auto s = make_scratch(workspace, vocabulary, true, ranked);
    if (bytes < s.overhead)
        return cudaErrorInvalidValue;
    const int blocks = (vocabulary + group_size - 1) / group_size;
    auto st = cudaMemsetAsync(s.state, 0, sizeof(unsigned), stream);
    if (st == cudaSuccess) {
        prepare_rep<<<blocks, group_size, 0, stream>>>(source, vocabulary, masks, penalties,
                                                       previous_token, s);
        st = cudaGetLastError();
    }
    if (st == cudaSuccess && bias_count != 0) {
        add_bias_kernel<<<(bias_count + group_size - 1) / group_size, group_size, 0, stream>>>(
            s.scores, bias, bias_count);
        st = cudaGetLastError();
    }
    if (st != cudaSuccess)
        return st;
    if (!ranked) {
        const bool masked = masks.allowed != nullptr || masks.denied != nullptr;
        rep_argmax<false><<<blocks, group_size, 0, stream>>>(s, vocabulary, masked, nullptr);
        if (const auto err = cudaGetLastError(); err != cudaSuccess)
            return err;
        rep_argmax<true><<<1, group_size, 0, stream>>>(s, blocks, masked, sel.token);
        return cudaGetLastError();
    }
    st = sort_and_weight(s.scores, vocabulary, s,
                         sel.sampling != nullptr ? sel.sampling->temperature : 1.0, stream, bytes);
    if (st != cudaSuccess)
        return st;
    if (sel.sampling != nullptr) {
        sample_ranked<<<1, 1, 0, stream>>>(s, vocabulary, *sel.sampling,
                                           sampling_uniform(sel.sampling->seed, sel.position),
                                           sel.token);
        return cudaGetLastError();
    }
    score_ranked<<<1, group_size, 0, stream>>>(vocabulary, s, sel.top, sel.token);
    if (const auto err = cudaGetLastError(); err != cudaSuccess)
        return err;
    return cudaMemcpyAsync(sel.logprobs, &s.state->logprobs,
                           offsetof(GeneratedLogprobReadback, alternatives) +
                               (sel.top * sizeof(DecoderLogprob)),
                           cudaMemcpyDeviceToHost, stream);
}

cudaError_t check_allowed_logit(const float* scores, int* token, cudaStream_t stream) {
    validate_allowed<<<1, 1, 0, stream>>>(scores, token);
    return cudaGetLastError();
}
}
