#include "sglang/model_deepseek_v41/attention.h"
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cuda/functional>
#include <math_constants.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>
namespace sglang::deepseek_v41 {
namespace {
constexpr int32_t threads = 256;
constexpr int32_t partitions = (vocabulary + threads - 1) / threads;
using FloatRed = cub::BlockReduce<float, threads>;
using MassRed = cub::BlockReduce<double, threads>;
using TokRed = cub::BlockReduce<int32_t, threads>;
using MassScan = cub::BlockScan<double, threads>;
std::vector<double> normalize_host(std::span<const float> logits) {
    const float mx = *std::max_element(logits.begin(), logits.end());
    std::vector<double> probs(logits.size());
    double mass = 0.0;
    for (size_t i = 0; i < logits.size(); ++i)
        mass += (probs[i] = std::exp(static_cast<double>(logits[i]) - static_cast<double>(mx)));
    if (!std::isfinite(mass) || mass <= 0.0)
        throw std::runtime_error("DSpark verifier distribution has non-positive probability mass");
    for (double& p : probs)
        p /= mass;
    return probs;
}
int32_t sample_host(std::span<const double> w, DraftRandom& random) {
    double mass = 0.0;
    double cum = 0.0;
    for (const double v : w)
        mass += v;
    if (!std::isfinite(mass) || mass <= 0.0)
        throw std::runtime_error("DSpark verifier residual distribution has zero mass");
    const double cut = random.uniform() * mass;
    for (int32_t i = 0; i < static_cast<int32_t>(w.size()); ++i) {
        cum += w[i];
        if (w[i] > 0.0 && cum >= cut)
            return i;
    }
    for (int32_t i = static_cast<int32_t>(w.size()) - 1; i >= 0; --i)
        if (w[i] > 0.0)
            return i;
    throw std::runtime_error("DSpark verifier failed to draw a token");
}
__device__ int32_t prop_count(const DeviceVerification& w) {
    return (w.geometry != nullptr) ? w.geometry->proposal_count : w.proposal_count;
}
__device__ bool active_lane(const DeviceVerification& w, int32_t lane) {
    return (w.geometry == nullptr) || lane < w.geometry->active;
}
__device__ const float* prop_w(const DeviceVerification& w, int32_t row, int32_t step) {
    return w.proposal_weights + (((static_cast<int64_t>(step) * prop_count(w)) + row) * vocabulary);
}
__device__ float* tgt_w(const DeviceVerification& w, int32_t off, int32_t step) {
    auto* l = (w.geometry != nullptr) ? w.geometry->target_logits : w.target_logits;
    return l + ((static_cast<int64_t>(off) + step) * vocabulary);
}
__device__ double sanitize_positive(double v) {
    return isfinite(v) && v > 0.0 ? v : 0.0;
}
__global__ void normalize_rows(const DeviceVerification w) {
    const auto lane = static_cast<int32_t>(blockIdx.x);
    const auto step = static_cast<int32_t>(blockIdx.y);
    if (!active_lane(w, lane))
        return;
    const auto& it = w.items[lane].item;
    auto& row = w.rows[(lane * (draft_block_size + 1)) + step];
    auto* t = tgt_w(w, it.score_offset, step);
    const float* p = step < draft_block_size ? prop_w(w, it.proposal_row, step) : nullptr;
    __shared__ union {
        FloatRed::TempStorage f;
        MassRed::TempStorage d;
    } sc;
    __shared__ double smx;
    float mx = -CUDART_INF_F;
    for (auto tok = static_cast<int32_t>(threadIdx.x); tok < vocabulary; tok += threads)
        mx = fmaxf(mx, t[tok]);
    const float rmx = FloatRed(sc.f).Reduce(mx, cuda::maximum<>{});
    if (threadIdx.x == 0)
        smx = static_cast<double>(rmx);
    __syncthreads();
    double sum = 0.0;
    double dsum = 0.0;
    for (auto tok = static_cast<int32_t>(threadIdx.x); tok < vocabulary; tok += threads) {
        const auto wt = static_cast<float>(exp(static_cast<double>(t[tok]) - smx));
        t[tok] = wt;
        sum += wt;
        if (p != nullptr)
            dsum += p[tok];
    }
    const double mass = MassRed(sc.d).Sum(sum);
    __syncthreads();
    const double dmass = (p != nullptr) ? MassRed(sc.d).Sum(dsum) : 0.0;
    if (threadIdx.x == 0) {
        const double norm = sanitize_positive(mass);
        row.target_mass = norm;
        const double clean = norm > 0.0 ? sanitize_positive(dmass) : 0.0;
        row.proposal_inverse_mass = clean > 0.0 ? 1.0 / clean : 0.0;
    }
}
struct ResidualDist {
    const float *target, *proposal;
    double t_inv, p_inv, prefix;
};
__device__ double residual(const ResidualDist& d, int32_t tok) {
    return fmax(__dsub_rn(__dmul_rn(d.prefix, d.target[tok] * d.t_inv), d.proposal[tok] * d.p_inv),
                0.0);
}
__global__ void evaluate_prefix(const DeviceVerification w) {
    const auto lane = static_cast<int32_t>(blockIdx.x);
    if (!active_lane(w, lane))
        return;
    const auto len = static_cast<int32_t>(blockIdx.y) + 1;
    if (len < 1 || len > draft_block_size)
        __builtin_unreachable();
    const auto tid = static_cast<int32_t>(threadIdx.x);
    const auto& in = w.items[lane];
    auto* rows = w.rows + (static_cast<int64_t>(lane) * (draft_block_size + 1));
    const auto prow = in.item.proposal_row;
    const auto soff = in.item.score_offset;
    __shared__ MassRed::TempStorage sc;
    __shared__ double prefix;
    if (tid == 0) {
        double cap = 1.0;
        for (int32_t s = 0; s < len; ++s) {
            const int32_t tok = w.tokens[(s * prop_count(w)) + prow];
            const double q = prop_w(w, prow, s)[tok] * rows[s].proposal_inverse_mass;
            const double p = tgt_w(w, soff, s)[tok] * (1.0 / rows[s].target_mass);
            cap = fmin(cap * (p / q), 1.0);
        }
        prefix = rows[len].prefix = cap;
    }
    __syncthreads();
    const double u = in.uniform[len - 1];
    if (len == draft_block_size) {
        if (tid == 0)
            rows[len].accepted = u <= prefix;
        return;
    }
    const ResidualDist d{
        tgt_w(w, soff, len),
        prop_w(w, prow, len),
        1.0 / rows[len].target_mass,
        rows[len].proposal_inverse_mass,
        prefix,
    };
    double sub = 0.0;
    for (int32_t tok = tid; tok < vocabulary; tok += threads)
        sub += residual(d, tok);
    const double mass = MassRed(sc).Sum(sub);
    if (tid == 0) {
        const double denom = mass + (1.0 - prefix);
        rows[len].accepted = denom == 0.0 || u <= mass / denom;
    }
}
template <typename Row> __device__ int32_t accepted_steps(const Row* rows) {
    int32_t acc = 0;
    for (int32_t s = 0; s <= draft_block_size; ++s) {
        if (rows[s].target_mass <= 0.0 ||
            (s < draft_block_size && rows[s].proposal_inverse_mass <= 0.0))
            return -1;
        if (s > 0 && rows[s].accepted)
            acc = s;
    }
    return acc;
}
__device__ double token_weight(const ResidualDist& d, int32_t tok) {
    return d.proposal != nullptr ? residual(d, tok) : d.target[tok];
}
__global__ __launch_bounds__(threads) void select_token(const DeviceVerification w) {
    const auto lane = static_cast<int32_t>(blockIdx.x);
    const auto tid = static_cast<int32_t>(threadIdx.x);
    if (!active_lane(w, lane))
        return;
    if (tid < 0 || tid >= threads)
        __builtin_unreachable();
    const auto& in = w.items[lane];
    const auto* rows = w.rows + (static_cast<int64_t>(lane) * (draft_block_size + 1));
    if (tid == 0)
        w.results[lane] = {{0, -1}, in.random};
    const int32_t acc = accepted_steps(rows);
    if (acc < 0)
        return;
    __syncthreads();
    const auto& ch = rows[acc];
    const ResidualDist d(tgt_w(w, in.item.score_offset, acc),
                         acc < draft_block_size ? prop_w(w, in.item.proposal_row, acc) : nullptr,
                         1.0 / ch.target_mass, ch.proposal_inverse_mass,
                         acc == 0 ? 1.0 : ch.prefix);
    const int32_t first = tid * partitions;
    const int32_t end = min(first + partitions, vocabulary);
    __shared__ MassScan::TempStorage scan_sc;
    __shared__ TokRed::TempStorage tok_sc;
    __shared__ double cuts[threads];
    __shared__ int32_t stripe;
    double sub = 0.0;
    double cum = 0.0;
    for (int32_t tok = first; tok < end; ++tok)
        sub += token_weight(d, tok);
    MassScan(scan_sc).InclusiveSum(sub, cuts[tid]);
    __syncthreads();
    const double mass = cuts[threads - 1];
    const double thresh = fmin(in.uniform[draft_block_size] * mass, nextafter(mass, 0.0));
    const int32_t win =
        TokRed(tok_sc).Reduce(sub > 0.0 && thresh < cuts[tid] ? tid : threads, cuda::minimum<>{});
    if (tid == 0)
        stripe = win;
    __syncthreads();
    if (tid != stripe)
        return;
    const double loc = fmin(thresh - (tid == 0 ? 0.0 : cuts[tid - 1]), nextafter(sub, 0.0));
    for (int32_t tok = first; tok < end; ++tok) {
        const double wt = token_weight(d, tok);
        cum += wt;
        if (wt > 0.0 && cum > loc) {
            w.results[lane] = {{acc, tok}, in.random};
            return;
        }
    }
}
}
double DraftRandom::uniform() {
    uint64_t v = (seed ^ (counter++ * 0x9e3779b97f4a7c15ULL)) + 0x9e3779b97f4a7c15ULL;
    v = (v ^ (v >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    v = (v ^ (v >> 27U)) * 0x94d049bb133111ebULL;
    return static_cast<double>((v ^ (v >> 31U)) >> 11U) * (1.0 / 9007199254740992.0);
}
int32_t DraftCommit::target_rows_to_commit() const noexcept {
    return accepted + 1;
}
DraftCommit verify_draft(const std::array<int32_t, draft_block_size>& draft_tokens,
                         std::span<const float> target_rows,
                         const std::array<std::span<const float>, draft_block_size>& draft_rows,
                         int32_t vocab, bool greedy, DraftRandom& random) {
    if (vocab <= 0 || target_rows.size() != static_cast<size_t>(draft_block_size + 1) * vocab)
        throw std::invalid_argument("DSpark verifier received mismatched target logit rows");
    if (greedy) {
        for (int32_t s = 0; s <= draft_block_size; ++s) {
            const auto row = target_rows.subspan(static_cast<size_t>(s) * vocab, vocab);
            const auto t =
                static_cast<int32_t>(std::max_element(row.begin(), row.end()) - row.begin());
            if (s == draft_block_size || t != draft_tokens[s])
                return {s, t};
        }
    }
    std::array<std::vector<double>, draft_block_size + 1> tgt;
    std::array<std::vector<double>, draft_block_size> prop;
    for (int32_t s = 0; s <= draft_block_size; ++s)
        tgt[s] = normalize_host(target_rows.subspan(static_cast<size_t>(s) * vocab, vocab));
    for (int32_t s = 0; s < draft_block_size; ++s) {
        if (draft_rows[s].size() != static_cast<size_t>(vocab))
            throw std::invalid_argument("DSpark verifier received mismatched draft logit rows");
        prop[s] = normalize_host(draft_rows[s]);
    }
    int32_t acc = 0;
    double acc_pref = 1.0;
    double pref = 1.0;
    for (int32_t len = 1; len <= draft_block_size; ++len) {
        const int32_t tok = draft_tokens[len - 1];
        if (tok < 0 || tok >= vocab)
            throw std::invalid_argument("DSpark draft token out of vocabulary range");
        pref = std::min(pref * (tgt[len - 1][tok] / prop[len - 1][tok]), 1.0);
        const double u = random.uniform();
        double mass = 0.0;
        if (len < draft_block_size)
            for (int32_t v = 0; v < vocab; ++v)
                mass += std::max((pref * tgt[len][v]) - prop[len][v], 0.0);
        const double denom = mass + (1.0 - pref);
        if (len == draft_block_size ? u <= pref : (denom == 0.0 || u <= mass / denom)) {
            acc = len;
            acc_pref = pref;
        }
    }
    if (acc == draft_block_size)
        return {draft_block_size, sample_host(tgt[draft_block_size], random)};
    std::vector<double> res(vocab);
    for (int32_t v = 0; v < vocab; ++v)
        res[v] = std::max((acc_pref * tgt[acc][v]) - prop[acc][v], 0.0);
    return {acc, sample_host(res, random)};
}
cudaError_t draft_verify_device(const DeviceVerification& w, int32_t count, cudaStream_t stream) {
    const auto blks = static_cast<uint32_t>(count);
    normalize_rows<<<dim3(blks, draft_block_size + 1), threads, 0, stream>>>(w);
    if (const auto e = cudaGetLastError(); e != cudaSuccess)
        return e;
    evaluate_prefix<<<dim3(blks, draft_block_size), threads, 0, stream>>>(w);
    if (const auto e = cudaGetLastError(); e != cudaSuccess)
        return e;
    select_token<<<blks, threads, 0, stream>>>(w);
    return cudaGetLastError();
}
}
