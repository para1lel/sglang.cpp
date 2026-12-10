#include "sglang/model_deepseek_v41/core.h"
#include "sglang/model_deepseek_v41/detail/ops_client.h"
#include <algorithm>
#include <cmath>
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
}
