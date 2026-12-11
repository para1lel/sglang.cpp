#include "sglang/model_deepseek_v41/core.h"
#include "sglang/model_deepseek_v41/detail/ops_client.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>
namespace sglang::deepseek_v41 {
namespace {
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
void add_branch(cudaGraph_t graph, cudaStream_t stream, const int32_t* active, int32_t target,
                const std::function<void(int32_t)>& enqueue) {
    cudaGraph_t body = nullptr;
    check_cuda(ops_deepseek_v41().dspark.add_graph_switch_branch(graph, active, target, &body));
    check_cuda(cudaStreamBeginCaptureToGraph(stream, body, nullptr, nullptr, 0,
                                             cudaStreamCaptureModeRelaxed));
    try {
        enqueue(target);
    } catch (...) {
        cudaGraph_t disc = nullptr;
        static_cast<void>(cudaStreamEndCapture(stream, &disc));
        throw;
    }
    cudaGraph_t cap = nullptr;
    check_cuda(cudaStreamEndCapture(stream, &cap));
}
DraftCommit verify_greedy(const std::array<int32_t, draft_block_size>& draft_tokens,
                          std::span<const float> target_rows, int32_t vocab) {
    for (int32_t s = 0; s <= draft_block_size; ++s) {
        const auto row = target_rows.subspan(static_cast<size_t>(s) * vocab, vocab);
        const auto t = static_cast<int32_t>(std::max_element(row.begin(), row.end()) - row.begin());
        if (s == draft_block_size || t != draft_tokens[s])
            return {s, t};
    }
    return {draft_block_size, 0};
}
}
bool DecodeGraph::capture_switch(const int32_t* active, int32_t first, int32_t last,
                                 const std::function<void(int32_t)>& enqueue) {
    if (exec_)
        return false;
    const DeviceGuard guard(device_);
    cudaGraph_t graph = nullptr;
    check_cuda(cudaGraphCreate(&graph, 0));
    cudaGraphExec_t raw = nullptr;
    try {
        for (int32_t t = first; t <= last; ++t)
            add_branch(graph, stream_, active, t, enqueue);
        check_cuda(cudaGraphInstantiate(&raw, graph, 0));
    } catch (...) {
        static_cast<void>(cudaGraphDestroy(graph));
        throw;
    }
    static_cast<void>(cudaGraphDestroy(graph));
    const int dev = device_;
    exec_ = {raw, [dev](cudaGraphExec_t e) {
                 int prev = -1;
                 if (cudaGetDevice(&prev) == cudaSuccess && cudaSetDevice(dev) == cudaSuccess) {
                     static_cast<void>(cudaGraphExecDestroy(e));
                     static_cast<void>(cudaSetDevice(prev));
                 }
             }};
    return true;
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
    if (greedy)
        return verify_greedy(draft_tokens, target_rows, vocab);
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
namespace detail {
namespace {
constexpr size_t align16(size_t n) noexcept {
    return (n + 15U) & ~size_t{15};
}
}
DraftMetaLayout draft_meta_layout(size_t cap) noexcept {
    DraftMetaLayout l{};
    size_t off = 0;
    const auto next = [&](size_t bytes) {
        const size_t r = off;
        off += align16(bytes);
        return r;
    };
    const size_t n = cap * draft_block_size;
    l.act = next(sizeof(int32_t)), l.dr = next(cap * sizeof(DraftDraws)),
    l.an = next(cap * sizeof(int32_t)), l.pos = next(n * sizeof(int32_t)),
    l.sp = next(n * sizeof(QuerySpan)), l.ho = next(n * sizeof(int32_t)), l.total = off;
    return l;
}
size_t fused_bkt_idx(int32_t n) noexcept {
    for (size_t i = 0; i < kFusedBkts.size(); ++i)
        if (n <= kFusedBkts[i])
            return i;
    return kFusedBkts.size();
}
size_t ctx_bkt_idx(int32_t n) noexcept {
    for (size_t i = 0; i < kCtxBkts.size(); ++i)
        if (n <= kCtxBkts[i])
            return i;
    return kCtxBkts.size();
}
std::shared_ptr<CUgraphExec_st> capture_tp_exec(int32_t dev, cudaStream_t s,
                                                const std::function<void()>& fn) {
    const DeviceGuard g0(dev);
    if (cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) != cudaSuccess)
        return {};
    std::exception_ptr fail;
    try {
        fn();
    } catch (...) {
        fail = std::current_exception();
    }
    cudaGraph_t graph = nullptr;
    const auto end = cudaStreamEndCapture(s, &graph);
    if (fail) {
        if (graph != nullptr)
            static_cast<void>(cudaGraphDestroy(graph));
        std::rethrow_exception(fail);
    }
    if (end != cudaSuccess)
        return {};
    cudaGraphExec_t raw = nullptr;
    const auto inst = cudaGraphInstantiateWithFlags(&raw, graph, 0);
    check_cuda(cudaGraphDestroy(graph));
    if (inst != cudaSuccess)
        return {};
    return {raw, [dev](cudaGraphExec_t e) {
                int prev = -1;
                if (cudaGetDevice(&prev) == cudaSuccess && cudaSetDevice(dev) == cudaSuccess)
                    static_cast<void>(cudaGraphExecDestroy(e)),
                        static_cast<void>(cudaSetDevice(prev));
            }};
}
void fill_draft_rotary_freqs(std::span<float> h) noexcept {
    const auto w = static_cast<double>(h.size() * 2);
    for (size_t i = 0; i < h.size(); ++i)
        h[i] = static_cast<float>(std::pow(10000.0, -2.0 * static_cast<double>(i) / w));
}
void unpack_draft_proposals(const int32_t* prop_ids, int32_t n, std::span<DraftTokens> result) {
    for (int32_t k = 0; k < draft_block_size; ++k)
        for (int32_t i = 0; i < n; ++i) {
            const int32_t t = prop_ids[(static_cast<size_t>(k) * static_cast<size_t>(n)) + i];
            if (t < 0 || t >= vocabulary)
                throw std::runtime_error("DSpark produced an invalid proposal token");
            result[i].tokens[k] = t;
        }
}
void fill_verification_draws(std::span<const DraftVerification> items,
                             std::span<const DraftTokens> result, std::span<const DraftDraws> draws,
                             std::span<const int32_t> fb_rows, VerificationDraws* out) {
    for (size_t i = 0; i < items.size(); ++i) {
        const auto it = items[i];
        const auto& prop = result[it.proposal_row];
        const double temp = draws[it.proposal_row].temperature;
        if (it.score_offset < 0 || (temp != 1.0 && temp != 0.0) || fb_rows[it.proposal_row] >= 0)
            throw std::logic_error("invalid DSpark device verification request");
        auto& in = out[i];
        in.item = it, in.random = prop.random, in.greedy = temp == 0.0;
        if (!in.greedy)
            for (auto& u : in.uniform)
                u = in.random.uniform();
    }
}
size_t validate_tp_ctx_rows(std::span<const DraftContext> list) {
    size_t tot = 0;
    for (const auto& it : list)
        if (it.count != 0) {
            if (it.count < 0 || it.count > draft_window || it.first < 0 ||
                it.first > max_positions - it.count)
                throw std::invalid_argument("invalid DSpark committed context range");
            if (it.count >= 8)
                return 0;
            tot += static_cast<size_t>(it.count);
        }
    return tot;
}
void pack_draft_meta(uint8_t* dst, const DraftMetaLayout& lay, const DraftMetaSrc& src) noexcept {
    std::memset(dst, 0, lay.total);
    std::memcpy(dst + lay.act, &src.n, sizeof(src.n));
    std::memcpy(dst + lay.dr, src.dr.data(), src.dr.size_bytes());
    std::memcpy(dst + lay.an, src.an.data(), src.an.size_bytes());
    std::memcpy(dst + lay.pos, src.pos.data(), src.pos.size_bytes());
    std::memcpy(dst + lay.sp, src.sp.data(), src.sp.size_bytes());
    std::memcpy(dst + lay.ho, src.ho.data(), src.ho.size_bytes());
}
size_t prepare_draft_wave(std::span<const DraftRequest> reqs,
                          std::span<const std::pair<int32_t, int32_t>> ctx, DraftReqOut out) {
    constexpr int32_t kBlk = draft_block_size;
    const auto n = static_cast<int32_t>(reqs.size());
    const int32_t rows = n * kBlk;
    size_t dev_cnt = 0;
    std::ranges::fill(*out.used, uint8_t{0});
    out.draws->resize(n), out.anchors->resize(n), out.positions->resize(rows),
        out.spans->resize(rows), out.head_order->resize(rows);
    for (int32_t r = 0; r < n; ++r) {
        const auto& it = reqs[r];
        const auto [first, end] = ctx[it.lane];
        const bool ok = it.anchor_position >= 0 && it.anchor_position < max_positions &&
                        ((it.anchor_position == 0 && end < 0) ||
                         (end == it.anchor_position &&
                          first <= std::max(0, it.anchor_position - draft_window)));
        if ((*out.used)[it.lane] != 0 || !std::isfinite(it.temperature) || it.temperature < 0.0 ||
            it.anchor < 0 || it.anchor >= vocabulary ||
            (it.device_verify && it.temperature != 1.0 && it.temperature != 0.0) || !ok)
            throw std::invalid_argument("invalid DSpark draft request or missing taps");
        (*out.used)[it.lane] = 1, (*out.anchors)[r] = it.anchor,
        (*out.result)[r].random = it.random;
        (*out.draws)[r] = {it.temperature, {}};
        if (it.device_verify)
            ++dev_cnt;
        if (it.temperature > 0.0) {
            if (!it.device_verify)
                (*out.fb_rows)[r] = static_cast<int32_t>(out.fb_ids->size()),
                out.fb_ids->push_back(r);
            for (auto& u : (*out.draws)[r].uniform)
                u = (*out.result)[r].random.uniform();
        }
        const int32_t blk = r * kBlk;
        const QuerySpan sp(static_cast<int64_t>(it.lane) * draft_window, blk, draft_window, first,
                           it.anchor_position + kBlk, it.anchor_position, -1, 0, attention_prefill);
        for (int32_t s = 0; s < kBlk; ++s)
            (*out.positions)[blk + s] = it.anchor_position + s, (*out.spans)[blk + s] = sp,
                                   (*out.head_order)[(static_cast<size_t>(s) * n) + r] = blk + s;
    }
    return dev_cnt;
}
}
DraftContextBatch make_draft_ctx_batch(std::span<const DraftContext> list) noexcept {
    DraftContextBatch batch{};
    for (const auto& it : list) {
        if (it.count == 0)
            continue;
        batch.items[batch.lanes++] = {it.taps, it.lane, it.first, it.count, batch.total_rows};
        batch.total_rows += it.count;
    }
    return batch;
}
}
