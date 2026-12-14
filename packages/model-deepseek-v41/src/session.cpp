#include "sglang/model_deepseek_v41/detail/target_state.h"
#include "sglang/model_deepseek_v41/protocol.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <stdexcept>
#include <unordered_map>
namespace sglang::deepseek_v41 {
namespace {
using sz = size_t;
using i32 = int32_t;
using SpanF = std::span<const float>;
struct Opts {
    i32 page_tokens = 0, page_capacity = 0, max_lanes = 0, max_target_rows = 0, mtp_steps = 0,
        cuda_graphs = 0;
};
struct MediaReplay {
    i32 restore_slot = -1;
    SglangModelDepMediaCaptureV2 capture[SGLANG_MODEL_DEP_CAPTURES_V2]{{-1, 0}, {-1, 0}};
};
using LanePlan = SglangModelDepLanePlanV2;
using MediaCap = SglangModelDepMediaCaptureV2;
using TokLp = SglangModelTokenLogprobsV2;
constexpr int kVer = draft_block_size + 1, kV = vocabulary, kRanks = max_ranks;
constexpr sz kPage = SGLANG_MODEL_DEP_PAGE_BYTES_V2;
constexpr float kForbid = -std::numeric_limits<float>::infinity();
constexpr auto kPre = SGLANG_MODEL_DEP_PHASE_PREFILL, kDec = SGLANG_MODEL_DEP_PHASE_DECODE;
constexpr auto kFNone = SGLANG_MODEL_FINISH_NONE_V2, kFStop = SGLANG_MODEL_FINISH_STOP_V2,
               kFLen = SGLANG_MODEL_FINISH_LENGTH_V2, kFCons = SGLANG_MODEL_FINISH_CONSTRAINT_V2,
               kFAbort = SGLANG_MODEL_FINISH_ABORTED_V2,
               kFCancel = SGLANG_MODEL_FINISH_CANCELLED_V2;
template <class T, class U> constexpr T as(U x) noexcept {
    return static_cast<T>(x);
}
template <class F> void par_ranks(const RankLaunchPool* pool, int world, const F& fn) {
    RankLaunchPool::dispatch(
        pool, world, [](int r, const void* p) { (*static_cast<const F*>(p))(r); }, &fn);
}
bool valid_tok(i32 t) {
    return t >= 0 && t < kV;
}
bool within(double v, double lo, double hi) {
    return std::isfinite(v) && v >= lo && v <= hi;
}
std::vector<i32> copy_tokens(SglangTokenSpanV2 t) {
    const std::span v(t.data, t.size);
    if (!std::ranges::all_of(v, valid_tok))
        throw std::invalid_argument("Token ID falls outside the DeepSeek vocabulary");
    return {v.begin(), v.end()};
}
float score_logit(SpanF v, int tok, double norm) {
    return as<float>(std::max(v[tok] - norm, -double{std::numeric_limits<float>::max()}));
}
double log_norm(SpanF lg) {
    const auto mx = *std::ranges::max_element(lg);
    if (!std::isfinite(mx))
        throw std::runtime_error("Target logits have no finite probability mass");
    double sum = 0;
    for (const float v : lg)
        sum += std::exp(as<double>(v) - mx);
    if (!std::isfinite(sum))
        throw std::runtime_error("Target logits contain a nonfinite value");
    return mx + std::log(sum);
}
struct TokenScore {
    TokLp value{};
    std::vector<SglangModelLogprobV2> alts;
};
std::unique_ptr<TokenScore> logprob(SpanF lg, i32 tok, sz top) {
    auto sc = std::make_unique<TokenScore>();
    const auto norm = log_norm(lg);
    if (top > 0) {
        std::vector<i32> ord(lg.size());
        std::iota(ord.begin(), ord.end(), 0);
        std::partial_sort(
            ord.begin(), ord.begin() + as<ptrdiff_t>(top), ord.end(),
            [lg](i32 a, i32 b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
        sc->alts.reserve(top);
        for (sz i = 0; i < top; ++i)
            sc->alts.push_back({ord[i], score_logit(lg, ord[i], norm)});
    }
    sc->value = {{tok, score_logit(lg, tok, norm)}, sc->alts.data(), sc->alts.size()};
    return sc;
}
std::vector<double> label_logprobs(SpanF lg, std::span<const i32> toks) {
    const auto norm = log_norm(lg);
    std::vector<double> sc(toks.size());
    for (sz i = 0; i < toks.size(); ++i)
        sc[i] = score_logit(lg, toks[i], norm);
    return sc;
}
struct Request {
    Request(const void* inst, const SglangModelRequestV2& req, std::pair<i32, i32> pfx,
            uint64_t seed)
        : options(req), prompt(copy_tokens(req.prompt)),
          stops(copy_tokens(options.additional_stop_token_ids)),
          labels(copy_tokens(options.label_token_ids)), random{seed, 0}, committed(pfx.second),
          prefix_hit(pfx.first), replay_begin(pfx.second), callbacks(req.callback_ctx),
          text_stop(req.text_stop), claim_completion(req.claim_completion) {
        const auto& o = options;
        const sz n = prompt.size();
        if (n == 0 || n > max_positions || o.max_new_tokens < 0 ||
            as<sz>(o.max_new_tokens) > max_positions - n || o.min_new_tokens < 0 ||
            o.min_new_tokens > o.max_new_tokens ||
            (o.stop_token_id != -1 && !valid_tok(o.stop_token_id)) ||
            (o.mtp_steps != 0 && o.mtp_steps != draft_block_size))
            throw std::invalid_argument("Invalid DeepSeek context length or generation budget");
        if (o.generated_top_logprobs < -1 || o.generated_top_logprobs > 20 ||
            (score_prompt() && (o.generated_top_logprobs < 0 || o.prompt_logprob_start < 0 ||
                                as<sz>(o.prompt_logprob_start) >= n)))
            throw std::invalid_argument("Invalid DeepSeek logprob options");
        if (!std::isfinite(o.temperature) || o.temperature < 0 || !within(o.top_p, 0, 1) ||
            o.top_p == 0 || !within(o.min_p, 0, 1) || (o.top_k != -1 && o.top_k < 1) ||
            !within(o.frequency_penalty, -2, 2) || !within(o.presence_penalty, -2, 2) ||
            !within(o.repetition_penalty, 0, 2) || o.repetition_penalty == 0)
            throw std::invalid_argument("Invalid DeepSeek sampling configuration");
        if (replay_begin < 0 || replay_begin > prefix_hit || prefix_hit >= as<i32>(n))
            throw std::invalid_argument("Invalid DeepSeek prefill admission");
        for (const auto b : std::span(o.logit_bias, o.logit_bias_count)) {
            if (!valid_tok(b.token_id) || !std::isfinite(b.bias))
                throw std::invalid_argument("Invalid DeepSeek logit bias");
            biases.push_back(b);
        }
        if (o.constraint != nullptr)
            if (constraint = native_constraint(inst, o.constraint);
                o.max_new_tokens < constraint->minimum_tokens())
                throw std::invalid_argument(constraint->budget_error());
        if (o.repetition_penalty != 1)
            for (const auto t : prompt)
                ++history_counts[t];
        if (score_prompt())
            prompt_scores.reserve(n - as<sz>(o.prompt_logprob_start) - 1);
    }
    bool score_prompt() const noexcept {
        return (options.flags & SGLANG_MODEL_REQ_FLAG_SCORE_PROMPT) != 0U;
    }
    bool ignore_eos() const noexcept {
        return (options.flags & SGLANG_MODEL_REQ_FLAG_IGNORE_EOS) != 0U;
    }
    i32 token_at(i32 pos) const {
        if (pos < 0)
            return padding_id;
        return as<sz>(pos) < prompt.size() ? prompt[pos] : generated[as<sz>(pos) - prompt.size()];
    }
    int remaining() const {
        return options.max_new_tokens - as<i32>(generated.size());
    }
    bool has_penalties() const {
        return options.frequency_penalty != 0 || options.presence_penalty != 0 ||
               options.repetition_penalty != 1;
    }
    bool allows_draft() const {
        return options.mtp_steps == draft_block_size && remaining() >= 2 && !constraint &&
               !has_penalties() && biases.empty() &&
               generated.size() >= as<sz>(options.min_new_tokens);
    }
    i32 append(i32 tok) {
        generated.push_back(tok);
        if (options.repetition_penalty != 1)
            ++history_counts[tok];
        if (options.frequency_penalty != 0 || options.presence_penalty != 0)
            ++generated_counts[tok];
        const bool stop = (!ignore_eos() && tok == eos_id) || tok == options.stop_token_id ||
                          std::ranges::find(stops, tok) != stops.end();
        i32 fin = kFNone;
        if (constraint && constraint->commit(constraint_state, tok, remaining()))
            fin = kFCons;
        else if (stop)
            fin = kFStop;
        else if (remaining() == 0)
            fin = kFLen;
        if (text_stop != nullptr)
            if (const i32 r = text_stop(callbacks, {&tok, 1}, as<i32>(fin != kFNone));
                r == 1 || r < 0)
                fin = r == 1 ? kFStop : kFAbort;
        return fin;
    }
    SglangModelRequestV2 options;
    std::vector<i32> prompt, generated, stops, labels;
    std::vector<RequestImage> images;
    std::vector<SglangModelLogitBiasV2> biases;
    std::shared_ptr<const DeepSeekConstraint> constraint;
    int32_t constraint_state = 0;
    DraftRandom random;
    i32 committed, prefix_hit, replay_begin;
    const void* callbacks;
    i32 (*text_stop)(const void*, SglangTokenSpanV2, i32);
    i32 (*claim_completion)(const void*);
    std::unordered_map<i32, i32> history_counts, generated_counts;
    std::vector<std::unique_ptr<TokenScore>> prompt_scores;
};
void adjust_logits(const Request& r, std::span<float> lg) {
    const auto& o = r.options;
    if (o.repetition_penalty != 1)
        for (const auto& [tok, _] : r.history_counts)
            lg[tok] = as<float>(lg[tok] < 0 ? lg[tok] * o.repetition_penalty
                                            : lg[tok] / o.repetition_penalty);
    for (const auto& [tok, n] : r.generated_counts)
        lg[tok] -= as<float>(o.presence_penalty + (n * o.frequency_penalty));
    for (const auto& b : r.biases)
        lg[b.token_id] += b.bias;
    if (r.generated.size() < as<sz>(o.min_new_tokens)) {
        lg[eos_id] = kForbid;
        if (o.stop_token_id >= 0)
            lg[o.stop_token_id] = kForbid;
        for (const auto stop : r.stops)
            lg[stop] = kForbid;
    }
}
struct Sampler {
    bool distribution(Request& r, SpanF lg, std::span<float> res) {
        const auto& o = r.options;
        if (r.has_penalties() || !r.biases.empty() || r.generated.size() < as<sz>(o.min_new_tokens))
            adj.assign(lg.begin(), lg.end()), adjust_logits(r, adj), lg = adj;
        if (r.constraint)
            r.constraint->candidates(r.constraint_state, r.remaining(), ord);
        else
            ord.resize(kV), std::iota(ord.begin(), ord.end(), 0);
        const auto ranked = [lg](i32 a, i32 b) {
            return lg[a] > lg[b] || (lg[a] == lg[b] && a < b);
        };
        if (ord.empty())
            return false;
        const i32 best = *std::ranges::min_element(ord, ranked);
        const float mx = lg[best];
        if (!std::isfinite(mx))
            return false;
        if (std::ranges::fill(res, 0.0F); o.temperature == 0)
            return res[best] = 1, true;
        if (const sz k = o.top_k > 0 ? as<sz>(o.top_k) : ord.size(); k < ord.size())
            std::nth_element(ord.begin(), ord.begin() + as<ptrdiff_t>(k), ord.end(), ranked),
                ord.resize(k);
        const double temp = std::max(o.temperature, 1e-5);
        double tot = 0;
        double ret = 0;
        for (const auto t : ord)
            res[t] = as<float>(std::exp((as<double>(lg[t]) - mx) / temp)), tot += res[t];
        if (tot <= 0 || !std::isfinite(tot))
            return false;
        if (o.top_p < 1) {
            std::ranges::sort(ord, ranked);
            const double lim = tot * o.top_p;
            tot = 0;
            for (const auto t : ord)
                res[t] = tot >= lim ? 0 : res[t], tot += res[t];
        }
        for (const auto t : ord)
            res[t] = res[t] < o.min_p ? 0 : res[t], ret += res[t];
        for (const auto t : ord)
            res[t] = as<float>(res[t] / ret);
        return true;
    }
    i32 sample(Request& r, SpanF lg) {
        if (r.options.temperature == 0 && !r.constraint && !r.has_penalties() && r.biases.empty() &&
            r.generated.size() >= as<sz>(r.options.min_new_tokens)) {
            const auto best = std::ranges::max_element(lg);
            return std::isfinite(*best) ? as<i32>(best - lg.begin()) : -1;
        }
        if (probs.resize(kV); !distribution(r, lg, probs))
            return -1;
        if (r.options.temperature == 0)
            return as<i32>(std::ranges::max_element(probs) - probs.begin());
        auto draw = r.random.uniform();
        i32 last = -1;
        for (i32 t = 0; t < kV; ++t)
            if (probs[t] > 0) {
                if (draw -= probs[t]; draw <= 0)
                    return t;
                last = t;
            }
        return last;
    }
    std::vector<float> adj, probs;
    std::vector<i32> ord;
};
std::pair<sz, sz> device_memory(int dev) {
    const DeviceGuard g(dev);
    sz fb = 0;
    sz cap = 0;
    return check_cuda(cudaMemGetInfo(&fb, &cap)), std::pair{cap, fb};
}
sz ceiling_of(sz cap, double util) noexcept {
    return std::min(memory_budget(cap, util), cap - std::min(cap, sz{2} << 30));
}
bool dev_verifiable(const Request& r) {
    const auto& o = r.options;
    return (o.temperature == 1 || o.temperature == 0) && o.top_p == 1 && o.min_p == 0 &&
           (o.top_k == -1 || o.top_k >= kV) && o.generated_top_logprobs == -1 &&
           !r.score_prompt() && r.labels.empty();
}
struct WaveLane {
    const LanePlan* plan = nullptr;
    Request* request = nullptr;
    i32 start_row = 0, end = 0;
    std::optional<sz> proposal, verification, ordinary;
    sz host_score_offset = 0, score_count = 0;
    const MediaReplay* media = nullptr;
};
struct RankWave {
    std::vector<WaveLane> lanes;
    std::vector<DraftRequest> drafts;
    std::vector<DraftTokens> proposals;
    std::vector<AttentionLane> attention;
    std::vector<i32> tokens, score_indices;
    std::vector<std::array<i32, 4>> history;
    std::vector<ImageSlice> images;
    std::vector<TargetScoreRange> host_ranges;
    std::vector<DraftVerification> verifications;
    std::vector<OrdinarySample> samples;
    std::array<i32, lane_limit> ends{};
    std::array<TargetContext, lane_limit> ctxs{};
    sz host_score_rows = 0;
    Sampler sampler;
    std::vector<float> target_probs;
};
struct Output {
    i32 committed = 0, drafted = 0, accepted = 0, finish = kFNone;
    bool decode = false, present = false, constraint_failed = false, sampling_failed = false,
         prompt_scored = false;
    std::vector<i32> tokens;
    std::vector<std::unique_ptr<TokenScore>> scores;
    std::vector<const TokLp*> prompt_scores;
    std::vector<double> labels;
};
std::shared_ptr<SglangGpuCommGroupV2> make_group(const Runtime& rt) {
    SglangGpuCommGroupV2* ptr = nullptr;
    SglangErrorV1 e{};
    const i32 kind = rt.settings.tp_size > 1 ? SGLANG_GPU_COMM_TP : SGLANG_GPU_COMM_DEP;
    if (rt.gpu.comm->create(rt.gpu_context, kind, rt.devices.data(), as<i32>(rt.devices.size()),
                            nullptr, &ptr, &e) != 0)
        throw std::runtime_error(e.message);
    return {ptr, [&rt](SglangGpuCommGroupV2* p) {
                if (SglangErrorV1 err{}; p != nullptr)
                    static_cast<void>(rt.gpu.comm->destroy(rt.gpu_context, p, &err));
            }};
}
Opts check_opts(const Runtime& rt, const SglangModelSessionOptionsV2& in) {
    const Opts o(in.dep_page_tokens, in.dep_page_capacity, in.max_lanes, in.max_num_batched_tokens,
                 in.dep_mtp_steps, in.cuda_graphs);
    if (o.page_tokens != SGLANG_MODEL_DEP_PAGE_TOKENS_V2 || o.page_capacity < 0 ||
        o.page_capacity > SGLANG_MODEL_DEP_MAX_PAGES_V2 || o.max_lanes < 1 ||
        o.max_lanes > lane_limit || o.max_target_rows < 1 || o.max_target_rows > row_limit ||
        (o.mtp_steps != 0 && o.mtp_steps != draft_block_size) ||
        o.mtp_steps > rt.settings.draft_steps || (o.cuda_graphs != 0 && o.cuda_graphs != 1))
        throw std::invalid_argument("Invalid DeepSeek DEP model session options");
    return o;
}
void check_lane(const LanePlan& p, const Request& r, const Opts& o) {
    const auto pr = as<i32>(r.prompt.size());
    const auto gn = as<i32>(r.generated.size());
    if (p.begin != r.committed || p.end <= p.begin || p.end > max_positions ||
        p.prefix_hit != r.prefix_hit || p.replay_begin != r.replay_begin ||
        p.page_count < as<sz>((p.end + o.page_tokens - 1) / o.page_tokens))
        throw std::invalid_argument("Invalid DeepSeek committed positions or page leases");
    const bool pre = p.phase == kPre && p.end <= pr && gn == 0;
    const bool dec = p.phase == kDec && gn > 0 && r.remaining() > 0 && p.begin == pr + gn - 1 &&
                     p.end - p.begin <= kVer;
    if (!pre && !dec)
        throw std::invalid_argument("Invalid DeepSeek lane phase or anchor position");
}
int emit(const WaveLane& lane, const Output& res, int rank, SglangModelStepSinkV2 sink, void* ctx) {
    std::array<const TokLp*, kVer> sc{};
    for (sz i = 0; i < res.scores.size(); ++i)
        sc[i] = &res.scores[i]->value;
    const TokLp* empty_pr = nullptr;
    const TokLp* const* pr_sc = res.prompt_scored ? &empty_pr : nullptr;
    if (!res.prompt_scores.empty())
        pr_sc = res.prompt_scores.data();
    SglangModelStepV2 out{};
    out.rank = rank, out.lane = lane.plan->lane, out.committed_end = res.committed,
    out.draft_rows = res.drafted,
    out.token = res.present && !res.tokens.empty() ? res.tokens.front() : -1;
    if (res.present) {
        out.finish_reason = res.finish, out.decode = as<i32>(res.decode),
        out.mtp_drafted_tokens = res.drafted, out.mtp_accepted_tokens = res.accepted,
        out.sampling_failed = as<i32>(res.sampling_failed),
        out.constraint_failed = as<i32>(res.constraint_failed),
        out.mtp_verified_rows = res.drafted == 0 ? 0 : res.drafted + 1,
        out.generated_logprobs = sc.front(), out.extra_generated_logprobs = sc.data() + 1,
        out.prompt_logprobs = pr_sc, out.prompt_logprob_count = res.prompt_scores.size(),
        out.label_logprobs = res.labels.empty() ? nullptr : res.labels.data(),
        out.label_logprob_count = res.labels.size();
        if (res.tokens.size() > 1)
            out.extra_tokens = {res.tokens.data() + 1, res.tokens.size() - 1};
    }
    return sink(ctx, &out);
}
TargetModel make_target(const Runtime& rt, const Opts& o, SglangGpuCommGroupV2* g,
                        const DevicePools& pools) {
    const DevicePoolScope scope(pools);
    const ParallelConfig par{rt.settings.tp_size, rt.settings.dp_size, rt.settings.ep_size};
    return {
        rt.checkpoint,
        rt.tokenizer(),
        rt.gpu,
        rt.gpu_context,
        g,
        TargetModelConfig(o.max_lanes, o.page_tokens, 1, o.max_target_rows, o.mtp_steps != 0, par)};
}
void push_token(Output& out, Request& r, i32 tok, SpanF lg) {
    if (tok < 0) {
        out.constraint_failed = r.constraint != nullptr,
        out.sampling_failed = !out.constraint_failed, out.finish = kFAbort;
        return;
    }
    out.tokens.push_back(tok);
    if (r.options.generated_top_logprobs >= 0)
        out.scores.push_back(logprob(lg, tok, as<sz>(r.options.generated_top_logprobs)));
    out.finish = r.append(tok);
}
std::array<i32, 4> masked_history(const Request& r, i32 pos, std::array<i32, 4> h) {
    if (!r.images.empty() && pos - 3 < as<i32>(r.prompt.size())) {
        bool blk = false;
        i32 q = pos;
        for (auto& v : h)
            blk = blk || q < 0 || (as<sz>(q) < r.prompt.size() && v == image_token_id),
            v = blk ? padding_id : v, --q;
    }
    return h;
}
void append_lane_tokens(RankWave& w, const WaveLane& l, const DraftTokens* d) {
    const auto& p = *l.plan;
    const auto& r = *l.request;
    const auto tok = [&](int pos) {
        return d != nullptr && pos > p.begin ? d->tokens[pos - p.begin - 1] : r.token_at(pos);
    };
    for (auto pos = p.begin; pos < l.end; ++pos) {
        const i32 cur = tok(pos);
        w.tokens.push_back(cur), w.history.push_back(masked_history(
                                     r, pos, {cur, tok(pos - 1), tok(pos - 2), tok(pos - 3)}));
    }
}
void score_prefill_prompt(TargetModel& model, i32 rank, const WaveLane& l) {
    const auto& p = *l.plan;
    auto& r = *l.request;
    const i32 last = std::min(l.end, as<i32>(r.prompt.size()) - 1);
    std::array<i32, target_prompt_score_rows> idx{};
    for (i32 pos = std::max(p.begin, r.options.prompt_logprob_start); pos < last;) {
        const i32 n = std::min(last - pos, target_prompt_score_rows);
        std::iota(idx.begin(), idx.begin() + n, l.start_row + pos - p.begin);
        const auto lg = model.logits(rank, {idx.data(), as<sz>(n)});
        for (int i = 0; i < n; ++i)
            r.prompt_scores.push_back(logprob(lg.subspan(as<sz>(i) * kV, kV), r.prompt[pos + i + 1],
                                              as<sz>(r.options.generated_top_logprobs)));
        pos += n;
    }
}
void classify_lane_scores(RankWave& w, WaveLane& l, sz off) {
    const auto& r = *l.request;
    const auto& o = r.options;
    l.score_count = w.score_indices.size() - off, l.verification.reset(), l.ordinary.reset();
    if (l.proposal && w.drafts[*l.proposal].device_verify) {
        l.verification = w.verifications.size(),
        w.verifications.emplace_back(as<i32>(*l.proposal), as<i32>(off));
    } else if (l.score_count == 1 && !l.proposal && !r.constraint && !r.has_penalties() &&
               r.biases.empty() && r.labels.empty() &&
               r.generated.size() >= as<sz>(o.min_new_tokens) && o.generated_top_logprobs == -1 &&
               (o.temperature == 0 || dev_verifiable(r))) {
        const bool greedy = o.temperature == 0;
        auto rng = r.random;
        l.ordinary = w.samples.size(),
        w.samples.emplace_back(greedy ? 0.0 : rng.uniform(), as<i32>(off), greedy);
    } else if (l.host_score_offset = w.host_score_rows, w.host_score_rows += l.score_count;
               l.score_count != 0) {
        if (!w.host_ranges.empty() &&
            w.host_ranges.back().offset + w.host_ranges.back().count == off)
            w.host_ranges.back().count += l.score_count;
        else
            w.host_ranges.emplace_back(off, l.score_count);
    }
}
Output finish_prefill(Sampler& sampler, const WaveLane& l, SpanF lg, std::optional<i32> sampled) {
    auto& r = *l.request;
    Output out{};
    if (out.committed = l.end; as<sz>(l.end) != r.prompt.size())
        return out;
    out.present = true, out.prompt_scored = r.score_prompt();
    for (const auto& s : r.prompt_scores)
        out.prompt_scores.push_back(&s->value);
    if (r.remaining() == 0 && r.labels.empty())
        return out.finish = kFLen, std::move(out);
    if (!r.labels.empty())
        return out.labels = label_logprobs(lg, r.labels), out.finish = kFLen, std::move(out);
    return push_token(out, r, sampled ? *sampled : sampler.sample(r, lg), lg), std::move(out);
}
}
struct SessionState {
    SessionState(Runtime& r, const SglangModelSessionOptionsV2& o)
        : rt(r), dp_ranks(r.settings.dp_size), world(as<int>(r.devices.size())),
          opts(check_opts(r, o)), group(make_group(r)),
          pools(r.gpu_runtime, r.devices, r.settings.utilization),
          model(make_target(r, opts, group.get(), pools)), seed(std::random_device{}()), bytes(0) {
        for (int rk = 0; rk < dp_ranks; ++rk)
            reqs[rk].resize(opts.max_lanes);
        plan_cache();
    }
    void quiesce() {
        if (SglangErrorV1 e{};
            rt.gpu.control(rt.gpu_context, group.get(), SGLANG_GPU_CTRL_QUIESCE_GROUP, nullptr, 0,
                           nullptr, nullptr, nullptr, &e) != 0)
            throw std::runtime_error(e.message);
        model.quiesce_kv_transfer(), model.synchronize();
    }
    void prep_graphs() {
        model.prepare_decode_graphs(
            std::min(opts.max_target_rows, opts.max_lanes * (opts.mtp_steps + 1)),
            opts.cuda_graphs != 0, opts.mtp_steps != 0);
        for (auto* d : model.draft())
            if (opts.cuda_graphs != 0 && d != nullptr)
                d->prepare_graphs();
        model.synchronize();
    }
    void plan_cache() {
        const DevicePoolScope scope(pools);
        model.reserve_workspace(opts.max_target_rows), model.prepare_transport(), prep_graphs();
        const i32 req = opts.page_capacity;
        const double u = rt.settings.utilization;
        const sz img_rows = as<sz>(opts.max_lanes) * ((3 * vision::max_image_rows) - 2);
        const sz margin = req == 0 ? (sz{128} << 20) : 0;
        const sz ws =
            workspace_backing_bytes((as<sz>(opts.max_target_rows) + img_rows) * hidden_width * 2);
        std::array<sz, kRanks> rank_pages{};
        sz safe = SGLANG_MODEL_DEP_MAX_PAGES_V2;
        for (int r = 0; r < world; ++r) {
            const auto [cap, fb] = device_memory(rt.devices[r]);
            const sz c = ceiling_of(cap, u);
            const sz room = c - std::min(c, cap - fb - kPage);
            rank_pages[r] = (room - std::min(room, ws + margin)) / kPage,
            safe = std::min(rank_pages[r], safe);
        }
        if (safe == 0 || as<sz>(req) > safe)
            throw std::invalid_argument("DeepSeek DEP page budget exceeded: safe=" +
                                        std::to_string(safe) + " req=" + std::to_string(req));
        opts.page_capacity = req == 0 ? as<i32>(safe) : req;
        for (;;) {
            if (opts.cuda_graphs != 0)
                model.prepare_decode_graphs(0);
            model.allocate_pages(opts.page_capacity);
            if (opts.cuda_graphs != 0)
                prep_graphs(), bytes.store(model.device_bytes());
            sz excess = 0;
            for (int r = 0; r < world; ++r) {
                const auto [cap, fb] = device_memory(rt.devices[r]);
                const auto c = ceiling_of(cap, u);
                const auto used = cap - fb + ws + margin;
                excess = std::max(excess, used - std::min(c, used));
            }
            if (excess == 0)
                break;
            const sz red = (excess + kPage - 1) / kPage;
            if (req != 0 || red >= as<sz>(opts.page_capacity))
                throw std::invalid_argument("DeepSeek DEP pages exceed the GPU memory budget");
            opts.page_capacity -= as<i32>(red);
        }
        pools.commit(ws, model.streams()), report_cache_plan(req, rank_pages, ws),
            bytes.store(model.device_bytes());
    }
    void report_cache_plan(i32 req, const std::array<sz, kRanks>& rank_pages, sz ws) const {
        const double u = rt.settings.utilization;
        for (int r = 0; r < world; ++r) {
            const auto [cap, fb] = device_memory(rt.devices[r]);
            const sz c = ceiling_of(cap, u);
            const sz cache = model.index_page_bytes(r);
            if (cache != as<sz>(opts.page_capacity) * kPage || cap - fb > c)
                throw std::runtime_error("DeepSeek DEP page allocation exceeds the GPU budget");
            std::cerr << "DeepSeek-V4.1-Flash rank=" << r
                      << " phase=cache-plan requested_pages=" << req
                      << " page_capacity=" << opts.page_capacity << " safe_pages=" << rank_pages[r]
                      << " page_bytes=" << kPage << " hbm_capacity_bytes=" << cap
                      << " hbm_budget_bytes=" << memory_budget(cap, u)
                      << " allocation_ceiling_bytes=" << c
                      << " ceiling_residual_bytes=" << (c - (cap - fb))
                      << " fixed_bytes=" << (cap - fb - cache - ws)
                      << " workspace_reserve_bytes=" << ws
                      << " driver_headroom_bytes=" << (sz{2} << 30) << " cache_bytes=" << cache
                      << " hbm_free_bytes=" << fb << '\n';
        }
    }
    void prepare_rank(RankWave& w, const SglangModelDepRankPlanV2& plan, DraftModel* draft) {
        std::array<bool, lane_limit> occ{};
        w.lanes.clear(), w.drafts.clear(), w.proposals.clear();
        i32 total = 0;
        for (const auto& l : std::span(plan.lanes, plan.lane_count)) {
            if (l.lane < 0 || l.lane >= opts.max_lanes || occ[l.lane])
                throw std::invalid_argument("Invalid, duplicate, or unadmitted DeepSeek wave lane");
            auto& slot = reqs[plan.rank][l.lane];
            if (!slot)
                throw std::invalid_argument("Invalid, duplicate, or unadmitted DeepSeek wave lane");
            auto& entry = *slot;
            occ[l.lane] = true, check_lane(l, entry, opts);
            WaveLane a{&l, &entry, total, l.end, {}, {}, {}, 0, 0, &media[plan.rank][l.lane]};
            if (l.phase == kDec) {
                if (draft != nullptr && entry.allows_draft() && l.end - l.begin == kVer &&
                    draft->ready({l.lane, l.begin}))
                    a.proposal = w.drafts.size(),
                    w.drafts.emplace_back(l.lane, entry.token_at(l.begin), l.begin,
                                          entry.options.temperature, entry.random,
                                          dev_verifiable(entry));
                else
                    a.end = l.begin + 1;
            }
            if (total += a.end - l.begin; total > opts.max_target_rows)
                throw std::invalid_argument("DeepSeek target wave exceeds the rank row budget");
            w.lanes.push_back(a);
        }
        if (!w.drafts.empty() &&
            std::ranges::all_of(w.lanes, [](const auto& a) { return a.plan->phase == kDec; })) {
            std::ranges::stable_partition(w.lanes, [](const auto& a) { return bool{a.proposal}; });
            for (i32 row = 0; auto& a : w.lanes)
                a.start_row = row, row += a.end - a.plan->begin;
        }
    }
    static bool should_trim(const std::array<RankWave, kRanks>& waves, int dp) {
        return std::ranges::any_of(std::span(waves).first(as<sz>(dp)), [](const RankWave& w) {
            i32 rows = 0;
            return std::ranges::any_of(w.lanes, [&](const WaveLane& l) {
                rows += l.end - l.plan->begin;
                return (l.plan->phase == kPre && l.end > 512) || rows > 512;
            });
        });
    }
    static bool is_full_verification(const RankWave& w) {
        return std::ranges::all_of(
            w.lanes, [](const auto& l) { return l.proposal && l.end - l.plan->begin == kVer; });
    }
    static i32 build_attention_rows(RankWave& w, bool allow_trim) {
        w.attention.clear(), w.images.clear();
        i32 rows = 0;
        for (const auto& l : w.lanes) {
            const auto& p = *l.plan;
            const auto& r = *l.request;
            const bool pre = p.phase == kPre;
            const bool up = r.images.empty() && !r.score_prompt() && r.options.top_logits == 0 &&
                            r.labels.empty();
            const i32 rb = l.media->restore_slot < 0
                               ? p.replay_begin
                               : std::max(0, p.replay_begin - (attention_window - 1));
            const std::span<const MediaCap> caps =
                pre ? std::span<const MediaCap>{l.media->capture} : std::span<const MediaCap>{};
            w.attention.emplace_back(p.lane, p.begin, l.end, p.prefix_hit, rb,
                                     std::span<const i32>{p.pages, p.page_count},
                                     pre ? l.end : p.begin + 1, pre, allow_trim && up, caps);
            if (pre)
                for (auto& img : l.request->images)
                    if (const auto b = std::max(p.begin, img.offset);
                        b < std::min(l.end, img.offset + img.input->rows))
                        w.images.emplace_back(&img, b - img.offset, l.start_row + b - p.begin,
                                              std::min(l.end, img.offset + img.input->rows) - b);
            rows += l.end - p.begin;
        }
        return rows;
    }
    std::vector<TargetAttentionSpec> make_attention_specs() {
        const bool trim = should_trim(waves, dp_ranks);
        std::vector<TargetAttentionSpec> specs(as<sz>(dp_ranks));
        par_ranks(model.state_->pool.get(), dp_ranks, [&](int r) {
            auto& w = waves[r];
            const i32 n = build_attention_rows(w, trim);
            specs[r] = {w.attention, n, !w.images.empty(), is_full_verification(w)};
        });
        return specs;
    }
    std::vector<TargetRankBatch> make_batches(bool attention_ready = false) {
        const bool trim = !attention_ready && should_trim(waves, dp_ranks);
        std::vector<TargetRankBatch> batches(as<sz>(dp_ranks));
        par_ranks(model.state_->pool.get(), dp_ranks, [&](int r) {
            auto& w = waves[r];
            if (!attention_ready)
                static_cast<void>(build_attention_rows(w, trim));
            w.tokens.clear(), w.history.clear();
            for (const auto& l : w.lanes)
                append_lane_tokens(w, l, l.proposal ? &w.proposals[*l.proposal] : nullptr);
            batches[r] = {w.attention, w.tokens, w.history, w.images, is_full_verification(w)};
        });
        return batches;
    }
    void launch_scores(i32 rank, RankWave& w, DraftModel* draft, bool graphs) {
        w.score_indices.clear(), w.host_ranges.clear(), w.verifications.clear(), w.samples.clear();
        w.host_score_rows = 0;
        for (auto& l : w.lanes) {
            const auto& p = *l.plan;
            const auto& r = *l.request;
            const sz off = w.score_indices.size();
            if (p.phase == kDec) {
                for (i32 row = l.start_row; row < l.start_row + l.end - p.begin; ++row)
                    w.score_indices.push_back(row);
            } else {
                if (r.score_prompt())
                    score_prefill_prompt(model, rank, l);
                if (as<sz>(l.end) == r.prompt.size() && (r.remaining() != 0 || !r.labels.empty()))
                    w.score_indices.push_back(l.start_row + l.end - p.begin - 1);
            }
            classify_lane_scores(w, l, off);
        }
        if (auto* const logits = model.launch_logits(rank, w.score_indices, w.host_ranges,
                                                     w.samples, !w.verifications.empty());
            !w.verifications.empty())
            draft->launch_verification(logits, w.verifications, graphs);
    }
    static Output decode(const WaveLane& l, RankWave& w, DraftModel* draft, SpanF lg,
                         std::span<const DraftVerificationResult> results,
                         std::optional<i32> sampled) {
        auto& r = *l.request;
        Output out{};
        out.committed = l.plan->begin + 1, out.decode = true, out.present = true;
        if (!l.proposal)
            return push_token(out, r, sampled ? *sampled : w.sampler.sample(r, lg), lg),
                   std::move(out);
        const auto prop = *l.proposal;
        r.random = w.proposals[prop].random, out.drafted = draft_block_size;
        DraftCommit ver{};
        if (l.verification) {
            const auto& res = results[*l.verification];
            if (ver = res.commit; ver.next_token >= 0)
                r.random = res.random;
        } else if (r.options.temperature == 0) {
            ver = draft->verify(prop, lg, r.random);
        } else {
            w.target_probs.resize(sz{kVer} * kV);
            bool ok = true;
            for (sz i = 0; i < kVer && ok; ++i)
                ok = w.sampler.distribution(r, lg.subspan(i * kV, kV),
                                            std::span(w.target_probs).subspan(i * kV, kV));
            ver = ok ? draft->verify(prop, w.target_probs, r.random) : DraftCommit{0, -1};
        }
        if (ver.next_token < 0)
            return push_token(out, r, -1, {}), std::move(out);
        const auto row_lg = [&](int i) {
            return l.verification ? SpanF{} : lg.subspan(as<sz>(i) * kV, kV);
        };
        for (int i = 0; i < ver.accepted; ++i)
            if (push_token(out, r, w.proposals[prop].tokens[i], row_lg(i)), ++out.accepted,
                ++out.committed;
                out.finish != kFNone)
                return out;
        return push_token(out, r, ver.next_token, row_lg(ver.accepted)), std::move(out);
    }
    std::vector<Output> consume_rank(i32 rank, RankWave& w, DraftModel* draft) {
        const auto scores = model.read_logits(rank);
        const auto samples = model.read_samples(rank);
        const auto ver = w.verifications.empty() ? std::span<const DraftVerificationResult>{}
                                                 : draft->verification_results();
        std::vector<Output> outs;
        outs.reserve(w.lanes.size());
        for (sz i = 0; i < w.lanes.size(); ++i) {
            const auto& l = w.lanes[i];
            SpanF lg;
            std::optional<i32> sampled;
            if (l.ordinary) {
                const auto& sm = w.samples[*l.ordinary];
                if (const auto tok = samples[*l.ordinary]; tok == ordinary_sample_host)
                    sampled = w.sampler.sample(*l.request,
                                               model.read_sample_logits({rank, sm.score_offset}));
                else
                    sampled = tok,
                    l.request->random.counter += static_cast<uint64_t>(tok >= 0 && !sm.greedy);
            } else if (!l.verification) {
                lg = scores.subspan(l.host_score_offset * kV, l.score_count * kV);
            }
            outs.push_back(l.plan->phase == kDec ? decode(l, w, draft, lg, ver, sampled)
                                                 : finish_prefill(w.sampler, l, lg, sampled));
            w.ends[i] = l.request->committed = outs.back().committed;
            w.ctxs[i] = {l.plan->lane, l.start_row, l.plan->begin, w.ends[i] - l.plan->begin};
        }
        return outs;
    }
    sz sync_images() {
        if (std::ranges::none_of(reqs, [](const auto& rr) {
                return std::ranges::any_of(rr,
                                           [](const auto& e) { return e && !e->images.empty(); });
            }))
            return model.device_bytes();
        model.synchronize();
        sz total = model.device_bytes();
        for (int r = 0; r < dp_ranks; ++r)
            for (auto& e : reqs[r])
                if (e.has_value())
                    for (auto& rq = e.value(); auto& img : rq.images) {
                        if (rq.committed >= img.offset + img.input->rows)
                            for (auto& emb : img.embeddings)
                                emb = DeviceBuffer{};
                        for (const auto& emb : img.embeddings)
                            total += emb.size();
                    }
        return total;
    }
    bool try_device_handoff(std::span<DraftModel* const> drafts) {
        if (!model.state_->can_device_handoff())
            return false;
        using HBuf = std::array<std::array<std::array<i32, 4>, lane_limit>, kRanks>;
        HBuf abuf{};
        HBuf hbuf{};
        std::array<std::array<i32, lane_limit>, kRanks> tbuf{};
        std::array<RankHandoff, kRanks> hsp{};
        for (int r = 0; r < dp_ranks; ++r) {
            const auto& w = waves[r];
            if (!w.images.empty())
                return false;
            sz dn = 0;
            sz en = 0;
            for (const auto& l : w.lanes) {
                const i32 pos = l.plan->begin;
                const auto& rq = *l.request;
                const auto tok = [&](i32 d) { return rq.token_at(pos - d); };
                if (l.plan->phase != kDec)
                    return false;
                if (l.proposal) {
                    if (*l.proposal != dn || en != 0 || l.start_row != as<i32>(dn * kVer) ||
                        l.end - pos != kVer || !rq.images.empty())
                        return false;
                    abuf[r][dn++] = {tok(0), tok(1), tok(2), tok(3)};
                } else {
                    if (l.end - pos != 1 || l.start_row != as<i32>((dn * kVer) + en))
                        return false;
                    tbuf[r][en] = tok(0),
                    hbuf[r][en++] = masked_history(rq, pos, {tok(0), tok(1), tok(2), tok(3)});
                }
            }
            hsp[r] = {{abuf[r].data(), dn}, {tbuf[r].data(), en}, {hbuf[r].data(), en}};
        }
        return model.state_->forward_from_draft(drafts, {hsp.data(), as<sz>(dp_ranks)}), true;
    }
    std::array<std::vector<Output>, kRanks> finish_ranks(std::span<DraftModel* const> drafts) {
        const auto* const lp = model.state_->pool.get();
        const auto sync = [&](int r) {
            if (auto& rk = *model.state_->ranks[r]; rk.scores_pending)
                rk.stream.synchronize(), rk.scores_pending = false;
        };
        std::array<std::vector<Output>, kRanks> results;
        const auto commit = [&](int r) {
            model.commit(r, {waves[r].ends.data(), results[r].size()},
                         {waves[r].ctxs.data(), results[r].size()});
        };
        if (std::ranges::any_of(std::span(waves).first(as<sz>(dp_ranks)), [](const RankWave& w) {
                return std::ranges::any_of(
                    w.lanes, [](const auto& l) { return l.request->text_stop != nullptr; });
            })) {
            par_ranks(lp, dp_ranks, sync);
            for (int r = 0; r < dp_ranks; ++r)
                results[r] = consume_rank(r, waves[r], drafts[r]);
            par_ranks(lp, dp_ranks, commit);
        } else {
            par_ranks(lp, dp_ranks, [&](int r) {
                sync(r), results[r] = consume_rank(r, waves[r], drafts[r]), commit(r);
            });
        }
        return results;
    }
    void collect_props(std::span<DraftModel* const> drafts) {
        auto props = DraftModel::finish_propose_wave(drafts);
        for (int r = 0; r < dp_ranks; ++r)
            waves[r].proposals = std::move(props[r]);
    }
    static void destroy_state(SessionState* st) {
        try {
            st->quiesce();
        } catch (const std::exception& e) {
            st->pools.quarantine(), std::cerr << "DeepSeek-V4.1-Flash: " << e.what() << '\n';
        }
        delete st;
    }
    Runtime& rt;
    int dp_ranks = 4, world = 4;
    Opts opts;
    std::shared_ptr<SglangGpuCommGroupV2> group;
    DevicePools pools;
    TargetModel model;
    std::array<std::vector<std::optional<Request>>, kRanks> reqs;
    std::array<std::array<MediaReplay, lane_limit>, kRanks> media{};
    std::array<RankWave, kRanks> waves;
    uint64_t admissions = 0, seed;
    std::atomic<sz> bytes;
    std::atomic<bool> ok{true};
};
Session::Session(Runtime& rt, const SglangModelSessionOptionsV2& opts)
    : state_(new SessionState(rt, opts), &SessionState::destroy_state),
      kv_xfer_(state_->model.state_->kv_xfer) {
}
void Session::admit(i32 rank, i32 lane, const SglangModelRequestV2& req,
                    const SglangModelDepAdmitV2& dep) {
    auto& s = *state_;
    if (rank < 0 || rank >= s.dp_ranks || lane < 0 || lane >= s.opts.max_lanes ||
        s.reqs[rank][lane])
        throw std::invalid_argument("Invalid or in-use DeepSeek rank or lane");
    if (!s.ok.load())
        throw std::runtime_error("DeepSeek execution session failed");
    const auto sd = (req.flags & SGLANG_MODEL_REQ_FLAG_HAS_SEED) != 0U ? as<uint64_t>(req.seed)
                                                                       : s.seed + ++s.admissions;
    Request admitted(&s.rt, req, {dep.hit, dep.replay_begin}, sd);
    admitted.images = request_images(&s.rt, req.media, admitted.prompt),
    s.media[rank][lane] = {-1, {{-1, 0}, {-1, 0}}};
    if (dep.has_media_replay != 0) {
        if (admitted.images.empty() || dep.restore_slot >= SGLANG_MODEL_DEP_MEDIA_ROOTS_V2)
            throw std::invalid_argument("Invalid DeepSeek media replay root");
        for (const auto& c : dep.captures)
            if (c.slot >= SGLANG_MODEL_DEP_MEDIA_ROOTS_V2 ||
                (c.slot >= 0 && (c.replay_begin < dep.replay_begin ||
                                 c.replay_begin >= as<int>(admitted.prompt.size()))))
                throw std::invalid_argument("Invalid DeepSeek media replay capture");
        if (dep.restore_slot >= 0)
            s.model.restore_media_root({rank, lane, dep.restore_slot, dep.replay_begin, dep.hit});
        s.media[rank][lane] = {dep.restore_slot, {dep.captures[0], dep.captures[1]}};
    }
    for (int r = 0; r < s.world; ++r)
        if (auto* d = s.model.draft()[r]; (s.rt.settings.tp_size > 1 || r == rank) && d != nullptr)
            d->reset(lane);
    s.reqs[rank][lane].emplace(std::move(admitted));
}
void Session::cancel(i32 rank, i32 lane) {
    auto& s = *state_;
    if (rank < 0 || rank >= s.dp_ranks || lane < 0 || lane >= s.opts.max_lanes)
        throw std::invalid_argument("Invalid DeepSeek rank or lane");
    if (auto& entry = s.reqs[rank][lane]; entry) {
        if (s.ok.load()) {
            sz img_b = 0;
            if (!entry->images.empty())
                s.model.synchronize();
            for (const auto& img : entry->images)
                for (const auto& emb : img.embeddings)
                    img_b += emb.size();
            s.bytes.fetch_sub(img_b);
        }
        entry.reset();
    }
}
int Session::advance(uint64_t wave_id, std::span<const SglangModelDepRankPlanV2> plans,
                     SglangModelStepSinkV2 sink, void* ctx, SglangErrorV1* error) {
    static_cast<void>(wave_id);
    auto& s = *state_;
    if (!s.ok.load())
        throw std::runtime_error("DeepSeek execution session failed");
    if (plans.size() != as<sz>(s.dp_ranks))
        throw std::invalid_argument("DeepSeek wave rank plan count mismatch");
    const auto drafts = s.model.draft();
    const auto* const lp = s.model.state_->pool.get();
    std::array<std::span<const DraftRequest>, kRanks> dreqs{};
    par_ranks(lp, s.dp_ranks, [&](int r) {
        if (plans[r].rank != r)
            throw std::invalid_argument("DeepSeek wave rank plans must be in rank order");
        s.prepare_rank(s.waves[r], plans[r], drafts[r]), dreqs[r] = s.waves[r].drafts;
    });
    const auto aw = std::span(s.waves).first(as<sz>(s.dp_ranks));
    const bool propose = std::ranges::any_of(aw, [](const auto& w) { return !w.drafts.empty(); });
    const bool graphs = s.opts.cuda_graphs != 0 &&
                        std::ranges::any_of(aw, [](const auto& w) { return !w.lanes.empty(); });
    try {
        const DevicePoolScope scope(s.pools);
        bool dev_handoff = false;
        if (propose) {
            DraftModel::launch_propose_wave(drafts, {dreqs.data(), as<sz>(s.world)}, graphs);
            s.model.prepare_attention(s.make_attention_specs(), graphs);
            if (dev_handoff = s.try_device_handoff(drafts); !dev_handoff)
                s.collect_props(drafts), s.model.forward(s.make_batches(true), graphs);
        } else {
            s.model.forward(s.make_batches(false), graphs);
        }
        par_ranks(lp, s.dp_ranks,
                  [&](int r) { s.launch_scores(r, s.waves[r], drafts[r], graphs); });
        if (dev_handoff)
            s.collect_props(drafts);
        auto results = s.finish_ranks(drafts);
        s.bytes.store(s.sync_images());
        for (int r = 0; r < s.dp_ranks; ++r)
            for (sz i = 0; i < s.waves[r].lanes.size(); ++i) {
                auto& out = results[r][i];
                if (const auto& l = s.waves[r].lanes[i];
                    out.finish != kFNone && l.request->claim_completion != nullptr &&
                    l.request->claim_completion(l.request->callbacks) == 0)
                    out.finish = kFCancel;
                if (emit(s.waves[r].lanes[i], out, r, sink, ctx) != 0)
                    throw std::runtime_error("DeepSeek wave consumer failed");
            }
        return SGLANG_MODEL_V2_OK;
    } catch (...) {
        return s.ok.store(false), exception_status(error);
    }
}
SglangGpuCommGroupV2* Session::comm_group() const noexcept {
    return state_->group.get();
}
i32 Session::page_capacity() const noexcept {
    return state_->opts.page_capacity;
}
sz Session::workspace_available(sz rank) const {
    return state_->pools.available(rank);
}
sz Session::device_bytes() const noexcept {
    return state_->bytes.load();
}
bool Session::available() const noexcept {
    return state_->ok.load();
}
void Session::quiesce() {
    state_->quiesce();
}
}
