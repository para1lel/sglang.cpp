#include "sglang/model_qwen_sampling/detail/sampling_kernels.h"

#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cuda/functional>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace sglang::decoder {

double sampling_uniform(std::uint64_t seed, int position) {
    auto b = seed + (0x9e3779b97f4a7c15ULL * (static_cast<std::uint64_t>(position) + 1));
    b = (b ^ (b >> 30)) * 0xbf58476d1ce4e5b9ULL;
    b = (b ^ (b >> 27)) * 0x94d049bb133111ebULL;
    return static_cast<double>((b ^ (b >> 31)) >> 11) * 0x1.0p-53;
}

namespace {

constexpr int kBlock = 256;
constexpr int kKeys = kBlock * kBlock;
constexpr int kStripe = 2048;
constexpr int kMaxStripes = 128;
constexpr int kMaxRows = 20;
constexpr int kHistBlocks = 128;
constexpr unsigned kSharedBins = 2048;
constexpr unsigned kMask = 0xffffffffU;

using IntReduce = cub::BlockReduce<int, kBlock>;
using DblReduce = cub::BlockReduce<double, kBlock>;
using FltReduce = cub::BlockReduce<float, kBlock>;
using Scan = cub::BlockScan<int, kBlock, cub::BLOCK_SCAN_WARP_SCANS>;

struct Histogram {
    int counts[kKeys];
    int highest;
};
struct MassGroup {
    double mass;
    int count;
};
struct Scratch {
    Histogram hist;
    double weights[kKeys];
    MassGroup groups[kBlock];
    int stripes[kMaxStripes];
    int key;
    int ordinal;
};
struct Draw {
    const __nv_bfloat16* scores = nullptr;
    int* token = nullptr;
    SamplingParameters p{};
    double u = 0.0;
};

template <int Cap> struct Rows {
    Draw e[Cap];
    template <typename S> __device__ __forceinline__ const Draw& bind(S*& s) const {
        const unsigned i = Cap == 1 ? 0U : blockIdx.y;
        s += i;
        return e[i];
    }
};

__device__ int score_key(__nv_bfloat16 v) {
    unsigned b = __bfloat16_as_ushort(v);
    if ((b & 0x7f80U) == 0x7f80U)
        return b == 0xff80U ? 0 : kKeys;
    if ((b & 0x7fffU) == 0)
        b = 0;
    return static_cast<int>((b & 0x8000U) != 0U ? (b ^ 0xffffU) : (b ^ 0x8000U));
}

__device__ double key_score(int k) {
    const auto o = static_cast<unsigned>(k);
    const auto b = static_cast<unsigned short>((o & 0x8000U) != 0U ? (o ^ 0x8000U) : (o ^ 0xffffU));
    return __bfloat162float(__ushort_as_bfloat16(b));
}

template <typename F> __device__ __forceinline__ int first_reached(int lo, int hi, F pred) {
    while (lo < hi) {
        const int mid = lo + ((hi - lo) / 2);
        if (pred(mid))
            hi = mid;
        else
            lo = mid + 1;
    }
    return lo;
}

template <bool Combine>
__device__ __forceinline__ void accumulate_bin(unsigned* local, Histogram* h, int k, unsigned c) {
    if constexpr (Combine) {
        const auto uk = static_cast<unsigned>(k);
        const unsigned slot = (uk ^ (uk >> 11)) & (kSharedBins - 1);
        const unsigned p = atomicCAS(local + slot, 0U, (uk << 16) | c);
        if (p != 0U) {
            if ((p >> 16) == uk)
                atomicAdd(local + slot, c);
            else
                atomicAdd(h->counts + uk, static_cast<int>(c));
        }
    } else {
        atomicAdd(&h->counts[k], static_cast<int>(c));
    }
}

template <int Cap, bool Combine>
__global__ void histogram_scores(const __grid_constant__ Rows<Cap> rows, int vocab, Scratch* s) {
    const auto* scores = rows.bind(s).scores;
    auto* h = &s->hist;
    __shared__ unsigned local[Combine ? kSharedBins : 1];
    if constexpr (Combine) {
        for (unsigned i = threadIdx.x; i < kSharedBins; i += blockDim.x)
            local[i] = 0;
        __syncthreads();
    }
    __shared__ IntReduce::TempStorage tmp;
    int hi = 0;
    for (int base = static_cast<int>(blockIdx.x * blockDim.x); base < vocab;
         base += static_cast<int>(gridDim.x * blockDim.x)) {
        const int tok = base + static_cast<int>(threadIdx.x);
        const int k = tok < vocab ? score_key(scores[tok]) : 0;
        hi = max(hi, k);
        const bool ok = k > 0 && k < kKeys;
        const unsigned active = __ballot_sync(kMask, ok);
        if (!ok)
            continue;
        const unsigned m = __match_any_sync(active, k);
        if (static_cast<int>(threadIdx.x % 32) == __ffs(static_cast<int>(m)) - 1)
            accumulate_bin<Combine>(local, h, k, static_cast<unsigned>(__popc(m)));
    }
    if constexpr (Combine) {
        __syncthreads();
        for (unsigned i = threadIdx.x; i < kSharedBins; i += blockDim.x) {
            if (const unsigned p = local[i]; p != 0U)
                atomicAdd(h->counts + (p >> 16), static_cast<int>(p & 0xffffU));
        }
    }
    const int peak = IntReduce(tmp).Reduce(hi, cuda::maximum<>{});
    if (threadIdx.x == 0)
        atomicMax(&h->highest, peak);
}

template <int Cap>
__global__ void measure_groups(const __grid_constant__ Rows<Cap> rows, Scratch* s) {
    const double temp = rows.bind(s).p.temperature;
    const int hi = s->hist.highest;
    if (hi == 0 || hi == kKeys)
        return;
    const int k = static_cast<int>((blockIdx.x * kBlock) + threadIdx.x);
    const int c = s->hist.counts[k];
    const double w = c != 0 ? exp((key_score(k) - key_score(hi)) / temp) : 0.0;
    s->weights[k] = w;
    __shared__ DblReduce::TempStorage tmp_d;
    __shared__ IntReduce::TempStorage tmp_i;
    const double mass = DblReduce(tmp_d).Sum(c * w);
    __syncthreads();
    const int toks = IntReduce(tmp_i).Sum(c);
    if (threadIdx.x == 0)
        s->groups[blockIdx.x] = {mass, toks};
}

__device__ MassGroup collect_kept(const Scratch* s, int hi, SamplingParameters p, double cut) {
    if (hi < 0 || hi >= kKeys)
        return {};
    const int lo = p.min_p == 0.0 ? 0 : first_reached(0x0080, hi, [=, pk = key_score(hi)](int k) {
        return exp((key_score(k) - pk) / p.temperature) >= p.min_p;
    });
    const int lo_group = max(0, lo / kBlock);
    MassGroup kept{};
    for (int g = hi / kBlock; g >= 0 && g >= lo_group && kept.count < p.top_k && kept.mass <= cut;
         --g) {
        const auto cur = s->groups[g];
        const int st = g * kBlock;
        if (st >= lo && kept.count + cur.count <= p.top_k && kept.mass + cur.mass <= cut) {
            kept = {kept.mass + cur.mass, kept.count + cur.count};
            continue;
        }
        for (int k = st + kBlock - 1; k >= max(st, lo) && kept.count < p.top_k && kept.mass <= cut;
             --k) {
            int c = min(s->hist.counts[k], p.top_k - kept.count);
            const double w = s->weights[k];
            if (c != 0 && kept.mass + (c * w) > cut) {
                const double base = kept.mass;
                c = first_reached(1, c, [=](int i) { return base + (i * w) > cut; });
                kept = {base + (c * w), kept.count + c};
                break;
            }
            kept = {kept.mass + (c * w), kept.count + c};
        }
    }
    return kept;
}

template <int Cap>
__global__ void choose_score(const __grid_constant__ Rows<Cap> rows, Scratch* s) {
    const auto& row = rows.bind(s);
    const auto& p = row.p;
    s->key = 0;
    const int hi = s->hist.highest;
    if (hi <= 0 || hi >= kKeys)
        return;
    double cut = CUDART_INF;
    if (p.top_p < 1.0) {
        double full = 0;
        for (int g = hi / kBlock; g >= 0; --g)
            full += s->groups[g].mass;
        cut = p.top_p * full;
    }
    const MassGroup kept = collect_kept(s, hi, p, cut);
    const double draw = min(row.u * kept.mass, nextafter(kept.mass, 0.0));
    double mass = 0;
    int rem = kept.count;
    for (int g = hi / kBlock; g >= 0 && rem > 0; --g) {
        const auto cur = s->groups[g];
        if (cur.count <= rem && mass + cur.mass <= draw) {
            mass += cur.mass;
            rem -= cur.count;
            continue;
        }
        for (int k = (g * kBlock) + kBlock - 1; k >= g * kBlock && rem > 0; --k) {
            const int c = min(s->hist.counts[k], rem);
            const double w = s->weights[k];
            if (c != 0 && mass + (c * w) > draw) {
                s->key = k;
                s->ordinal = first_reached(1, c, [=](int i) { return mass + (i * w) > draw; }) - 1;
                return;
            }
            if (c != 0 && w > 0.0) {
                s->key = k;
                s->ordinal = c - 1;
            }
            mass += c * w;
            rem -= c;
        }
    }
}

template <int Cap>
__global__ void count_stripes(const __grid_constant__ Rows<Cap> rows, int vocab, Scratch* s) {
    const auto* scores = rows.bind(s).scores;
    if (s->key == 0)
        return;
    const int st = static_cast<int>(blockIdx.x * kStripe);
    const int end = min(st + kStripe, vocab);
    int c = 0;
    for (int t = st + static_cast<int>(threadIdx.x); t < end; t += static_cast<int>(blockDim.x))
        c += score_key(scores[t]) == s->key;
    __shared__ IntReduce::TempStorage tmp;
    const int sum = IntReduce(tmp).Sum(c);
    if (threadIdx.x == 0)
        s->stripes[blockIdx.x] = sum;
}

template <int Cap>
__global__ void choose_token(const __grid_constant__ Rows<Cap> rows, int vocab, const Scratch* s,
                             int nstripes) {
    const auto& row = rows.bind(s);
    __shared__ int begin;
    __shared__ int ordinal;
    __shared__ Scan::TempStorage tmp;
    if (threadIdx.x == 0) {
        *row.token = -1;
        begin = vocab;
        if (s->key != 0) {
            int rem = s->ordinal;
            for (int i = 0; i < nstripes; ++i) {
                if (rem < s->stripes[i]) {
                    begin = i * kStripe;
                    ordinal = rem;
                    break;
                }
                rem -= s->stripes[i];
            }
        }
    }
    __syncthreads();
    const int end = min(begin + kStripe, vocab);
    int target = begin < end ? ordinal : 0;
    for (int off = begin; off < end; off += static_cast<int>(blockDim.x)) {
        const int idx = off + static_cast<int>(threadIdx.x);
        const bool m = idx < end && score_key(row.scores[idx]) == s->key;
        int pre = 0;
        int tot = 0;
        Scan(tmp).ExclusiveSum(static_cast<int>(m), pre, tot);
        if (m && pre == target)
            *row.token = idx;
        target -= tot;
        if (target < 0)
            return;
        __syncthreads();
    }
}

template <int Cap>
cudaError_t launch_sampling(const Rows<Cap>& rows, int count, int vocab, Scratch* s,
                            cudaStream_t stream) {
    const auto st =
        count == 1 ? cudaMemsetAsync(s, 0, sizeof(Histogram), stream)
                   : cudaMemset2DAsync(s, sizeof(Scratch), 0, sizeof(Histogram), count, stream);
    if (st != cudaSuccess)
        return st;
    const int nstripes = (vocab + kStripe - 1) / kStripe;
    const dim3 hgrid(kHistBlocks, count);
    if (vocab >= kHistBlocks * kBlock)
        histogram_scores<Cap, true><<<hgrid, kBlock, 0, stream>>>(rows, vocab, s);
    else
        histogram_scores<Cap, false><<<hgrid, kBlock, 0, stream>>>(rows, vocab, s);
    measure_groups<<<dim3(kBlock, count), kBlock, 0, stream>>>(rows, s);
    choose_score<<<dim3(1, count), 1, 0, stream>>>(rows, s);
    count_stripes<<<dim3(nstripes, count), kBlock, 0, stream>>>(rows, vocab, s);
    choose_token<<<dim3(1, count), kBlock, 0, stream>>>(rows, vocab, s, nstripes);
    return cudaGetLastError();
}

constexpr int kLpItems = 4;
constexpr int kLpTile = kBlock * kLpItems;
constexpr unsigned kLpBits = 18;
constexpr unsigned kLpMask = (1U << kLpBits) - 1;
using LpKey = std::uint64_t;
using LpSort = cub::BlockRadixSort<LpKey, kBlock, kLpItems>;
using KeyReduce = cub::BlockReduce<LpKey, kBlock>;

struct LpTile {
    float max_v, mass;
    LpKey ranked[SGLANG_QWEN_MAX_TOP_LOGPROBS];
};
struct LpScratch {
    LpTile tiles[kBlock];
    GeneratedLogprobReadback result;
};

struct LpSpec {
    int vocab;
    int top;
};

template <typename T> __device__ __forceinline__ LpKey encode_lp_key(T raw, int tok) {
    constexpr bool bf16 = std::is_same_v<T, __nv_bfloat16>;
    constexpr unsigned sign = bf16 ? 0x8000U : 0x80000000U;
    constexpr unsigned mask = bf16 ? 0xffffU : 0xffffffffU;
    unsigned b = bf16 ? static_cast<unsigned>(__bfloat16_as_ushort(raw)) : __float_as_uint(raw);
    if ((b & (sign - 1)) == 0)
        b = 0;
    const unsigned key = b ^ ((b & sign) != 0U ? mask : sign);
    return (LpKey{key} << kLpBits) | (kLpMask - static_cast<unsigned>(tok));
}

template <typename T> __global__ void lp_tiles(const T* logits, LpSpec spec, LpTile* tiles) {
    __shared__ FltReduce::TempStorage tmp_r;
    __shared__ LpSort::TempStorage tmp_s;
    __shared__ float peak;
    __shared__ int bad_n;
    float sc[kLpItems];
    LpKey ks[kLpItems];
    float lmax = -CUDART_INF_F;
    bool bad = false;
    const int tid = static_cast<int>(threadIdx.x);
    const int base = (static_cast<int>(blockIdx.x) * kLpTile) + tid;
    for (int i = 0; i < kLpItems; ++i) {
        const int tok = base + (i * kBlock);
        const bool in = tok < spec.vocab;
        const auto raw = in ? logits[tok] : static_cast<T>(-CUDART_INF_F);
        sc[i] = static_cast<float>(raw);
        if (spec.top != 0)
            ks[i] = in ? encode_lp_key(raw, tok) : 0;
        bad |= isnan(sc[i]) || sc[i] == CUDART_INF_F;
        lmax = fmaxf(lmax, sc[i]);
    }
    const int bc = __syncthreads_count(bad);
    const float best = FltReduce(tmp_r).Reduce(lmax, cuda::maximum<>{});
    if (tid == 0) {
        peak = best;
        bad_n = bc;
    }
    __syncthreads();
    float m = 0;
    if (isfinite(peak))
        for (const float v : sc)
            m += expf(v - peak);
    const float tm = FltReduce(tmp_r).Sum(m);
    auto& tile = tiles[blockIdx.x];
    if (tid == 0) {
        tile.max_v = bad_n != 0 ? CUDART_INF_F : peak;
        tile.mass = tm;
    }
    if (spec.top != 0) {
        __syncthreads();
        LpSort(tmp_s).SortDescendingBlockedToStriped(ks, 0,
                                                     static_cast<int>(kLpBits + (8 * sizeof(T))));
        if (tid < spec.top)
            tile.ranked[tid] = ks[0];
    }
}

template <typename T>
__global__ void lp_finish(const T* logits, LpSpec spec, const TextLogitCandidate* win, int tok,
                          LpScratch* s, int count) {
    __shared__ FltReduce::TempStorage tmp_r;
    __shared__ KeyReduce::TempStorage tmp_k;
    __shared__ float peak;
    __shared__ float lmass;
    __shared__ LpKey best;
    const int tid = static_cast<int>(threadIdx.x);
    const auto* tile = tid < count ? s->tiles + tid : nullptr;
    const float tmax = tile != nullptr ? tile->max_v : -CUDART_INF_F;
    const float rmax = FltReduce(tmp_r).Reduce(tmax, cuda::maximum<>{});
    if (tid == 0) {
        peak = rmax;
        s->result.selected = {-1, 0.0F};
    }
    __syncthreads();
    const int chosen = win != nullptr ? win->token_id : tok;
    if (!isfinite(peak) || chosen < 0 || chosen >= spec.vocab)
        return;
    const float tot = FltReduce(tmp_r).Sum(isfinite(tmax) ? tile->mass * expf(tmax - peak) : 0.0F);
    const auto lp = [&](int t) {
        return fmaxf(-FLT_MAX, (static_cast<float>(logits[t]) - peak) - lmass);
    };
    if (tid == 0) {
        lmass = logf(tot);
        s->result.selected = {chosen, lp(chosen)};
    }
    __syncthreads();
    int cur = 0;
    for (int r = 0; r < spec.top; ++r) {
        const LpKey cand = tile != nullptr ? tile->ranked[cur] : 0;
        const LpKey key = KeyReduce(tmp_k).Reduce(cand, cuda::maximum<>{});
        if (tid == 0) {
            best = key;
            const int id = static_cast<int>(kLpMask - (key & kLpMask));
            s->result.alternatives[r] = {id, lp(id)};
        }
        __syncthreads();
        cur += static_cast<int>(cand == best);
        __syncthreads();
    }
}

template <typename T>
cudaError_t enqueue_lp(const T* logits, int vocab, int top, const TextLogitCandidate* win, int tok,
                       void* ws, GeneratedLogprobReadback* host, cudaStream_t stream) {
    if (logits == nullptr || (win == nullptr && (tok < 0 || tok >= vocab)) || ws == nullptr ||
        host == nullptr || vocab < 1 || vocab > kBlock * kLpTile || top < 0 ||
        top > SGLANG_QWEN_MAX_TOP_LOGPROBS || top > vocab) {
        return cudaErrorInvalidValue;
    }
    auto* s = static_cast<LpScratch*>(ws);
    const int n = (vocab + kLpTile - 1) / kLpTile;
    const LpSpec spec{vocab, top};
    auto st = cudaMemsetAsync(&s->result, 0, sizeof(s->result), stream);
    if (st == cudaSuccess) {
        lp_tiles<<<n, kBlock, 0, stream>>>(logits, spec, s->tiles);
        st = cudaGetLastError();
    }
    if (st == cudaSuccess) {
        lp_finish<<<1, kBlock, 0, stream>>>(logits, spec, win, tok, s, n);
        st = cudaGetLastError();
    }
    if (st != cudaSuccess)
        return st;
    return cudaMemcpyAsync(host, &s->result,
                           offsetof(GeneratedLogprobReadback, alternatives) +
                               (top * sizeof(SglangQwenLogprobV1)),
                           cudaMemcpyDeviceToHost, stream);
}

__global__ void gather_k(const __nv_bfloat16* src, const int* ids, __nv_bfloat16* dst, int n) {
    if (const int i = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x); i < n)
        dst[i] = src[ids[i]];
}
__global__ void mask_k(const __nv_bfloat16* src, const std::uint32_t* mask, __nv_bfloat16* dst,
                       int n) {
    if (const int i = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x); i < n)
        dst[i] = ((mask[i / 32] >> (static_cast<unsigned>(i) % 32U)) & 1U) != 0
                     ? src[i]
                     : __ushort_as_bfloat16(0xff80);
}
__global__ void remap_k(const __nv_bfloat16* logits, const int* ids, int n, int* tok) {
    const int i = *tok;
    if (i < 0 || i >= n || !isfinite(__bfloat162float(logits[i]))) {
        *tok = -1;
        return;
    }
    *tok = ids != nullptr ? ids[i] : i;
}
}

std::size_t sampling_workspace_bytes() {
    return sizeof(Scratch);
}

cudaError_t sample_logits(const __nv_bfloat16* scores, int vocabulary, int* token,
                          SamplingParameters parameters, int position, void* workspace,
                          cudaStream_t stream) {
    const SamplingRow r{scores, token, parameters, position};
    return sample_logits_rows(&r, 1, vocabulary, workspace, 0, nullptr, stream);
}

cudaError_t sample_logits_rows(const SamplingRow* rows, int count, int vocabulary, void* single_ws,
                               std::size_t batch_bytes, void* batch_ws, cudaStream_t stream) {
    if (count < 0 || vocabulary < 1 || vocabulary > kMaxStripes * kStripe)
        return cudaErrorInvalidValue;
    const int cap =
        batch_ws != nullptr
            ? static_cast<int>(std::min<std::size_t>(kMaxRows, batch_bytes / sizeof(Scratch)))
            : 0;
    if (single_ws == nullptr && cap > 0)
        single_ws = batch_ws;
    if (count > 0 && single_ws == nullptr)
        return cudaErrorInvalidValue;
    const auto mk = [](const SamplingRow& r) -> Draw {
        return {r.scores, r.token, r.parameters, sampling_uniform(r.parameters.seed, r.position)};
    };
    for (int i = 0; i < count;) {
        const int n = std::max(1, std::min(cap, count - i));
        cudaError_t st = cudaSuccess;
        if (n == 1) {
            st = launch_sampling(Rows<1>{{mk(rows[i])}}, 1, vocabulary,
                                 static_cast<Scratch*>(single_ws), stream);
        } else {
            Rows<kMaxRows> b{};
            for (int j = 0; j < n; ++j)
                b.e[j] = mk(rows[i + j]);
            st = launch_sampling(b, n, vocabulary, static_cast<Scratch*>(batch_ws), stream);
        }
        if (st != cudaSuccess)
            return st;
        i += n;
    }
    return cudaSuccess;
}

std::size_t generated_logprob_workspace_bytes() {
    return sizeof(LpScratch);
}

cudaError_t enqueue_generated_logprobs(const __nv_bfloat16* logits, int vocabulary,
                                       const TextLogitCandidate* winner, int top, void* workspace,
                                       GeneratedLogprobReadback* host, cudaStream_t stream,
                                       const float* biased_logits) {
    if (winner == nullptr)
        return cudaErrorInvalidValue;
    return biased_logits != nullptr
               ? enqueue_lp(biased_logits, vocabulary, top, winner, 0, workspace, host, stream)
               : enqueue_lp(logits, vocabulary, top, winner, 0, workspace, host, stream);
}

cudaError_t enqueue_prompt_logprobs(const __nv_bfloat16* logits, int vocabulary, int token, int top,
                                    void* workspace, GeneratedLogprobReadback* host,
                                    cudaStream_t stream) {
    return enqueue_lp(logits, vocabulary, top, nullptr, token, workspace, host, stream);
}

cudaError_t mask_constrained_logits(const __nv_bfloat16* src, const std::uint32_t* mask,
                                    __nv_bfloat16* dst, int n, cudaStream_t stream) {
    mask_k<<<(n + 127) / 128, 128, 0, stream>>>(src, mask, dst, n);
    return cudaGetLastError();
}

cudaError_t gather_constrained_logits(const __nv_bfloat16* src, const int* ids, __nv_bfloat16* dst,
                                      int n, cudaStream_t stream) {
    gather_k<<<(n + 127) / 128, 128, 0, stream>>>(src, ids, dst, n);
    return cudaGetLastError();
}

cudaError_t remap_constrained_token(const __nv_bfloat16* logits, const int* ids, int n, int* tok,
                                    cudaStream_t stream) {
    remap_k<<<1, 1, 0, stream>>>(logits, ids, n, tok);
    return cudaGetLastError();
}
}
