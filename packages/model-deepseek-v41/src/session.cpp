#include "sglang/model_deepseek_v41/runtime.h"
#include "sglang/api_protocols/detail/deepseek_v41_media.h"
#include <algorithm>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
namespace sglang::deepseek_v41 {
namespace {
constexpr int verifier_rows = draft_block_size + 1;
constexpr size_t page_bytes = SGLANG_MODEL_DEP_PAGE_BYTES;
constexpr size_t driver_headroom = size_t{2} * 1024 * 1024 * 1024;
std::pair<size_t, size_t> device_memory(int device) {
    const DeviceGuard guard(device);
    size_t fb = 0;
    size_t cap = 0;
    check_cuda(cudaMemGetInfo(&fb, &cap));
    return {cap, fb};
}
size_t ceiling_of(size_t cap, double util) noexcept {
    return std::min(memory_budget(cap, util), cap - std::min(cap, driver_headroom));
}
bool dev_verifiable(const Request& r) {
    const auto& o = r.options;
    return o.temperature == 1 && o.top_p == 1 && o.min_p == 0 &&
           (o.top_k == -1 || o.top_k >= vocabulary) && o.generated_top_logprobs == -1 &&
           o.score_prompt == 0 && r.labels.empty();
}
struct WaveLane {
    const SglangModelDepLanePlanV1* plan = nullptr;
    Request* request = nullptr;
    int32_t start_row = 0, end = 0;
    std::optional<size_t> proposal, verification, ordinary;
    size_t host_score_offset = 0, score_count = 0;
    const SglangModelDepMediaReplayV1* media = nullptr;
};
struct RankWave {
    std::vector<WaveLane> lanes;
    std::vector<DraftRequest> drafts;
    std::vector<DraftTokens> proposals;
    std::vector<AttentionLane> attention;
    std::vector<int32_t> tokens, score_indices;
    std::vector<std::array<int32_t, 4>> history;
    std::vector<ImageSlice> images;
    std::vector<TargetScoreRange> host_ranges;
    std::vector<DraftVerification> verifications;
    std::vector<OrdinarySample> samples;
    size_t host_score_rows = 0;
};
struct Output {
    int32_t committed = 0, drafted = 0, accepted = 0, finish = SGLANG_MODEL_FINISH_NONE;
    bool decode = false, present = false, constraint_failed = false, sampling_failed = false,
         prompt_scored = false;
    std::vector<int32_t> tokens;
    std::vector<std::unique_ptr<TokenScore>> scores;
    std::vector<const SglangModelTokenLogprobsV1*> prompt_scores;
    std::vector<double> labels;
};
struct DepGroup {
    explicit DepGroup(const Runtime& r) : rt(r) {
        SglangErrorV1 e{};
        if (rt.dep.create(rt.dep_context, rt.devices.data(), &ptr, &e) != 0)
            throw std::runtime_error(e.message);
    }
    ~DepGroup() {
        SglangErrorV1 e{};
        static_cast<void>(rt.dep.destroy(rt.dep_context, ptr, &e));
    }
    DepGroup(const DepGroup&) = delete;
    DepGroup& operator=(const DepGroup&) = delete;
    DepGroup(DepGroup&&) = delete;
    DepGroup& operator=(DepGroup&&) = delete;
    void quiesce() const {
        SglangErrorV1 e{};
        if (rt.dep.quiesce(ptr, &e) != 0)
            throw std::runtime_error(e.message);
    }
    const Runtime& rt;
    SglangDepGroupV1* ptr = nullptr;
};
SglangModelDepOptionsV1 check_opts(const Runtime& rt, const SglangModelDepOptionsV1& o) {
    if (o.page_tokens != SGLANG_MODEL_DEP_PAGE_TOKENS || o.page_capacity < 0 ||
        o.page_capacity > SGLANG_MODEL_DEP_MAX_PAGES || o.max_lanes < 1 ||
        o.max_lanes > lane_limit || o.max_target_rows < 1 || o.max_target_rows > row_limit ||
        (o.mtp_steps != 0 && o.mtp_steps != draft_block_size) ||
        o.mtp_steps > rt.settings.draft_steps || (o.cuda_graphs != 0 && o.cuda_graphs != 1))
        throw std::invalid_argument("Invalid DeepSeek DEP model session options");
    return o;
}
void check_lane(const SglangModelDepLanePlanV1& p, const Request& r,
                const SglangModelDepOptionsV1& o) {
    const auto pr = static_cast<int32_t>(r.prompt.size());
    const auto gn = static_cast<int32_t>(r.generated.size());
    if (p.begin != r.committed || p.end <= p.begin || p.end > max_positions ||
        p.prefix_hit != r.prefix_hit || p.replay_begin != r.replay_begin ||
        p.page_count < static_cast<size_t>((p.end + o.page_tokens - 1) / o.page_tokens))
        throw std::invalid_argument("Invalid DeepSeek committed positions or page leases");
    const bool pre = p.phase == SGLANG_MODEL_DEP_PREFILL && p.end <= pr && gn == 0;
    const bool dec = p.phase == SGLANG_MODEL_DEP_DECODE && gn > 0 && r.remaining() > 0 &&
                     p.begin == pr + gn - 1 && p.end - p.begin <= verifier_rows;
    if (!pre && !dec)
        throw std::invalid_argument("Invalid DeepSeek lane phase or anchor position");
}
int emit(const WaveLane& lane, const Output& res, int rank, SglangModelDepStepSinkV1 sink,
         void* ctx) {
    std::array<const SglangModelTokenLogprobsV1*, verifier_rows> sc{};
    for (size_t i = 0; i < res.scores.size(); ++i)
        sc[i] = &res.scores[i]->value;
    const SglangModelTokenLogprobsV1* empty_pr = nullptr;
    const SglangModelTokenLogprobsV1* const* pr_sc = nullptr;
    if (!res.prompt_scores.empty())
        pr_sc = res.prompt_scores.data();
    else if (res.prompt_scored)
        pr_sc = &empty_pr;
    const SglangModelTokensV1 extra =
        res.tokens.size() > 1 ? SglangModelTokensV1{res.tokens.data() + 1, res.tokens.size() - 1}
                              : SglangModelTokensV1{};
    const SglangModelStepV1 out{
        .token = res.tokens.empty() ? -1 : res.tokens.front(),
        .finish_reason = res.finish,
        .decode = static_cast<int32_t>(res.decode),
        .mtp_drafted_tokens = res.drafted,
        .mtp_accepted_tokens = res.accepted,
        .mtp_replayed_rows = 0,
        .mtp_boundary = 0,
        .extra_tokens = extra,
        .sampling_failed = static_cast<int32_t>(res.sampling_failed),
        .constraint_failed = static_cast<int32_t>(res.constraint_failed),
        .mtp_verified_rows = res.drafted == 0 ? 0 : res.drafted + 1,
        .generated_logprobs = sc.front(),
        .extra_generated_logprobs = sc.data() + 1,
        .prompt_logprobs = pr_sc,
        .prompt_logprob_count = res.prompt_scores.size(),
        .label_logprobs = res.labels.data(),
        .label_logprob_count = res.labels.size(),
    };
    const SglangModelDepStepV1 step{res.committed, res.drafted, res.present ? &out : nullptr};
    return sink(ctx, rank, lane.plan->lane, &step);
}
TargetModel make_target(const Runtime& rt, const SglangModelDepOptionsV1& o, SglangDepGroupV1* g,
                        const DevicePools& pools) {
    const DevicePoolScope scope(pools);
    return {rt.checkpoint,
            rt.tokenizer,
            rt.dep,
            g,
            {o.max_lanes, o.page_tokens, 1, o.max_target_rows, o.mtp_steps != 0}};
}
void push_token(Output& out, Request& r, int32_t tok, std::span<const float> logits) {
    if (tok < 0) {
        out.constraint_failed = static_cast<bool>(r.constraint);
        out.sampling_failed = !out.constraint_failed;
        out.finish = SGLANG_MODEL_FINISH_ABORTED;
        return;
    }
    out.tokens.push_back(tok);
    if (r.options.generated_top_logprobs >= 0)
        out.scores.push_back(
            logprob(logits, {tok, static_cast<size_t>(r.options.generated_top_logprobs)}));
    out.finish = r.append(tok);
}
void append_lane_images(RankWave& w, const WaveLane& l) {
    const auto& p = *l.plan;
    for (auto& img : l.request->images) {
        const auto b = std::max(p.begin, img.offset);
        const auto e = std::min(l.end, img.offset + img.input->rows);
        if (b < e)
            w.images.push_back({&img, b - img.offset, l.start_row + b - p.begin, e - b});
    }
}
void append_lane_tokens(RankWave& w, const WaveLane& l, const DraftTokens* d) {
    const auto& p = *l.plan;
    const auto& r = *l.request;
    const auto tok = [&](int pos) {
        return d != nullptr && pos > p.begin ? d->tokens[pos - p.begin - 1] : r.token_at(pos);
    };
    for (auto pos = p.begin; pos < l.end; ++pos) {
        const int32_t cur = tok(pos);
        w.tokens.push_back(cur);
        std::array h{cur, tok(pos - 1), tok(pos - 2), tok(pos - 3)};
        if (!r.images.empty() && pos - 3 < static_cast<int32_t>(r.prompt.size())) {
            bool blk = false;
            int32_t q = pos;
            for (auto& v : h) {
                blk |= q < 0 || (static_cast<size_t>(q) < r.prompt.size() && v == image_token_id);
                if (blk)
                    v = padding_id;
                --q;
            }
        }
        w.history.push_back(h);
    }
}
void score_prefill_prompt(TargetModel& model, int32_t rank, const WaveLane& l) {
    const auto& p = *l.plan;
    auto& r = *l.request;
    const int32_t last = std::min(l.end, static_cast<int32_t>(r.prompt.size()) - 1);
    std::array<int32_t, target_prompt_score_rows> idx{};
    for (int32_t pos = std::max(p.begin, r.options.prompt_logprob_start); pos < last;) {
        const int32_t n = std::min(last - pos, target_prompt_score_rows);
        std::iota(idx.begin(), idx.begin() + n, l.start_row + pos - p.begin);
        const auto lg = model.logits(rank, {idx.data(), static_cast<size_t>(n)});
        for (int i = 0; i < n; ++i)
            r.score_prompt(pos + i + 1,
                           lg.subspan(static_cast<size_t>(i) * vocabulary, vocabulary));
        pos += n;
    }
}
void classify_lane_scores(RankWave& w, WaveLane& l, size_t off) {
    const auto& r = *l.request;
    l.score_count = w.score_indices.size() - off;
    l.verification.reset();
    l.ordinary.reset();
    const auto& o = r.options;
    if (const auto prop = l.proposal; prop.has_value() && w.drafts[*prop].device_verify) {
        l.verification = w.verifications.size();
        w.verifications.push_back({static_cast<int32_t>(*prop), static_cast<int32_t>(off)});
        return;
    }
    if (l.score_count == 1 && !l.proposal && !r.constraint && !r.has_penalties() &&
        r.biases.empty() && r.labels.empty() &&
        r.generated.size() >= static_cast<size_t>(o.min_new_tokens) &&
        o.generated_top_logprobs == -1 && (o.temperature == 0 || dev_verifiable(r))) {
        const bool greedy = o.temperature == 0;
        auto rng = r.random;
        l.ordinary = w.samples.size();
        w.samples.push_back({greedy ? 0.0 : rng.uniform(), static_cast<int32_t>(off), greedy});
        return;
    }
    l.host_score_offset = w.host_score_rows;
    w.host_score_rows += l.score_count;
    if (l.score_count == 0)
        return;
    if (!w.host_ranges.empty() && w.host_ranges.back().offset + w.host_ranges.back().count == off)
        w.host_ranges.back().count += l.score_count;
    else
        w.host_ranges.push_back({off, l.score_count});
}
Output finish_prefill(Sampler& sampler, const WaveLane& l, std::span<const float> logits,
                      std::optional<int32_t> sampled) {
    auto& r = *l.request;
    Output out;
    out.committed = l.end;
    if (static_cast<size_t>(l.end) != r.prompt.size())
        return out;
    out.present = true;
    out.prompt_scored = r.options.score_prompt != 0;
    for (const auto& s : r.prompt_scores)
        out.prompt_scores.push_back(&s->value);
    if (r.remaining() == 0 && r.labels.empty()) {
        out.finish = SGLANG_MODEL_FINISH_LENGTH;
    } else if (!r.labels.empty()) {
        out.labels = label_logprobs(logits, r.labels);
        out.finish = SGLANG_MODEL_FINISH_LENGTH;
    } else {
        push_token(out, r, sampled ? *sampled : sampler.sample(r, logits), logits);
    }
    return out;
}
bool should_trim_upper(const std::array<RankWave, dep_ranks>& waves) {
    return std::ranges::any_of(waves, [](const RankWave& w) {
        int32_t rows = 0;
        for (const auto& l : w.lanes)
            rows += l.end - l.plan->begin;
        return upper_prefill_enabled(rows);
    });
}
}
struct SessionState {
    SessionState(Runtime& r, const SglangModelDepOptionsV1& o)
        : rt(r), opts(check_opts(r, o)), group(r),
          pools(r.execution, r.devices, r.settings.utilization),
          model(make_target(r, opts, group.ptr, pools)), seed(std::random_device{}()), bytes(0) {
        for (auto& rk : reqs)
            rk.resize(opts.max_lanes);
        plan_cache();
    }
    void prep_graphs() {
        const int32_t rows = std::min(opts.max_target_rows, opts.max_lanes * (opts.mtp_steps + 1));
        model.prepare_decode_graphs(rows, opts.cuda_graphs != 0, opts.mtp_steps != 0);
        if (opts.cuda_graphs != 0)
            for (auto* d : model.draft())
                if (d != nullptr)
                    d->prepare_graphs();
        model.synchronize();
    }
    void plan_cache() {
        const DevicePoolScope scope(pools);
        model.reserve_workspace(opts.max_target_rows);
        model.prepare_transport();
        prep_graphs();
        const int32_t req = opts.page_capacity;
        const size_t ws = workspace_backing_bytes(
            TargetModel::workspace_reserve({opts.max_target_rows, opts.max_lanes}));
        size_t safe = SGLANG_MODEL_DEP_MAX_PAGES;
        std::array<size_t, dep_ranks> rpages{};
        for (int r = 0; r < dep_ranks; ++r) {
            const auto [cap, fb] = device_memory(rt.devices[r]);
            const size_t ceil = ceiling_of(cap, rt.settings.utilization);
            const size_t room = ceil - std::min(ceil, cap - fb - page_bytes);
            rpages[r] = (room - std::min(room, ws)) / page_bytes;
            safe = std::min(rpages[r], safe);
        }
        if (safe == 0 || static_cast<size_t>(req) > safe)
            throw std::invalid_argument("DeepSeek GPU memory budget allows " +
                                        std::to_string(safe) + " DEP pages per rank, requested " +
                                        std::to_string(req));
        opts.page_capacity = req == 0 ? static_cast<int32_t>(safe) : req;
        for (;;) {
            if (opts.cuda_graphs != 0)
                model.prepare_decode_graphs(0);
            model.allocate_pages(opts.page_capacity);
            if (opts.cuda_graphs != 0) {
                prep_graphs();
                bytes.store(model.device_bytes());
            }
            size_t excess = 0;
            for (int r = 0; r < dep_ranks; ++r) {
                const auto [cap, fb] = device_memory(rt.devices[r]);
                const auto ceil = ceiling_of(cap, rt.settings.utilization);
                const auto used = cap - fb + ws;
                excess = std::max(excess, used - std::min(ceil, used));
            }
            if (excess == 0)
                break;
            const size_t red = (excess + page_bytes - 1) / page_bytes;
            if (req != 0 || red >= static_cast<size_t>(opts.page_capacity))
                throw std::invalid_argument("DeepSeek DEP pages exceed the GPU memory budget");
            opts.page_capacity -= static_cast<int32_t>(red);
        }
        pools.commit(ws, model.streams());
        const auto drafts = model.draft();
        for (int r = 0; r < dep_ranks; ++r) {
            const auto [cap, fb] = device_memory(rt.devices[r]);
            const size_t bud = memory_budget(cap, rt.settings.utilization);
            const size_t ceil = ceiling_of(cap, rt.settings.utilization);
            const auto attn = model.attention_memory(r);
            const size_t cache = attn.global_index_pages;
            const size_t used = cap - fb;
            if (cache != static_cast<size_t>(opts.page_capacity) * page_bytes || used > ceil)
                throw std::runtime_error("DeepSeek DEP page allocation exceeds the GPU budget");
            std::cerr << "DeepSeek-V4.1-Flash rank=" << r
                      << " phase=cache-plan requested_pages=" << req
                      << " page_capacity=" << opts.page_capacity << " safe_pages=" << rpages[r]
                      << " page_bytes=" << page_bytes << " hbm_capacity_bytes=" << cap
                      << " hbm_budget_bytes=" << bud << " allocation_ceiling_bytes=" << ceil
                      << " ceiling_residual_bytes=" << (ceil - used)
                      << " fixed_bytes=" << (used - cache - ws) << " workspace_reserve_bytes=" << ws
                      << " driver_headroom_bytes=" << driver_headroom << " cache_bytes=" << cache
                      << " swa_ring_bytes=" << attn.swa_ring
                      << " media_root_bytes=" << attn.media_roots << " draft_window_bytes="
                      << (drafts[r] != nullptr ? drafts[r]->window_bytes() : 0)
                      << " hbm_free_bytes=" << fb << '\n';
        }
        bytes.store(model.device_bytes());
    }
    void prepare_rank(RankWave& w, const SglangModelDepRankPlanV1& plan, DraftModel* draft) {
        std::array<bool, lane_limit> occ{};
        w.lanes.clear();
        w.drafts.clear();
        w.proposals.clear();
        int32_t total = 0;
        for (const auto& l : std::span(plan.lanes, plan.lane_count)) {
            if (l.lane < 0 || l.lane >= opts.max_lanes || occ[l.lane])
                throw std::invalid_argument("Invalid or duplicate DeepSeek wave lane");
            auto& entry = reqs[plan.rank][l.lane];
            if (!entry)
                throw std::invalid_argument("DeepSeek wave lane has no admitted request");
            occ[l.lane] = true;
            check_lane(l, *entry, opts);
            WaveLane a{&l, &*entry, total, l.end, {}, {}, {}, 0, 0, &media[plan.rank][l.lane]};
            if (l.phase == SGLANG_MODEL_DEP_DECODE) {
                if (draft != nullptr && entry->allows_draft() && l.end - l.begin == verifier_rows &&
                    draft->ready({l.lane, l.begin})) {
                    a.proposal = w.drafts.size();
                    w.drafts.push_back({
                        l.lane,
                        entry->token_at(l.begin),
                        l.begin,
                        entry->options.temperature,
                        entry->random,
                        dev_verifiable(*entry),
                    });
                } else {
                    a.end = l.begin + 1;
                }
            }
            total += a.end - l.begin;
            if (total > opts.max_target_rows)
                throw std::invalid_argument("DeepSeek target wave exceeds the rank row budget");
            w.lanes.push_back(a);
        }
    }
    static void build_rows(RankWave& w, bool allow_trim) {
        w.attention.clear();
        w.tokens.clear();
        w.history.clear();
        w.images.clear();
        for (const auto& l : w.lanes) {
            const auto& p = *l.plan;
            const auto& r = *l.request;
            const auto* d = l.proposal ? &w.proposals[*l.proposal] : nullptr;
            const bool pre = p.phase == SGLANG_MODEL_DEP_PREFILL;
            const auto& o = r.options;
            const bool up = r.images.empty() && o.score_prompt == 0 && o.top_logits == 0 &&
                            o.generated_top_logprobs < 0 && r.labels.empty();
            const int32_t rb = l.media->restore_slot < 0
                                   ? p.replay_begin
                                   : TargetAttention::media_floor(p.replay_begin);
            const std::span<const SglangModelDepMediaCaptureV1> caps =
                pre ? std::span<const SglangModelDepMediaCaptureV1>{l.media->capture}
                    : std::span<const SglangModelDepMediaCaptureV1>{};
            w.attention.push_back({
                p.lane,
                p.begin,
                l.end,
                p.prefix_hit,
                rb,
                {p.pages, p.page_count},
                pre ? l.end : p.begin + 1,
                pre,
                allow_trim && up,
                caps,
            });
            if (pre)
                append_lane_images(w, l);
            append_lane_tokens(w, l, d);
        }
    }
    void launch_scores(int32_t rank, RankWave& w, DraftModel* draft, bool graphs) {
        w.score_indices.clear();
        w.host_ranges.clear();
        w.verifications.clear();
        w.samples.clear();
        w.host_score_rows = 0;
        for (auto& l : w.lanes) {
            const auto& p = *l.plan;
            const auto& r = *l.request;
            const size_t off = w.score_indices.size();
            if (p.phase == SGLANG_MODEL_DEP_DECODE) {
                for (int32_t row = l.start_row; row < l.start_row + l.end - p.begin; ++row)
                    w.score_indices.push_back(row);
            } else {
                if (r.options.score_prompt != 0)
                    score_prefill_prompt(model, rank, l);
                if (static_cast<size_t>(l.end) == r.prompt.size() &&
                    (r.remaining() != 0 || !r.labels.empty()))
                    w.score_indices.push_back(l.start_row + l.end - p.begin - 1);
            }
            classify_lane_scores(w, l, off);
        }
        auto* const logits = model.launch_logits(rank, w.score_indices, w.host_ranges, w.samples,
                                                 !w.verifications.empty());
        if (!w.verifications.empty())
            draft->launch_verification(logits, w.verifications, graphs);
    }
    Output decode(const WaveLane& l, const RankWave& w, DraftModel* draft,
                  std::span<const float> logits, std::span<const DraftVerificationResult> results,
                  std::optional<int32_t> sampled) {
        auto& r = *l.request;
        Output out;
        out.committed = l.plan->begin + 1;
        out.decode = true;
        out.present = true;
        if (!l.proposal) {
            push_token(out, r, sampled ? *sampled : sampler.sample(r, logits), logits);
            return out;
        }
        const auto prop = *l.proposal;
        r.random = w.proposals[prop].random;
        out.drafted = draft_block_size;
        DraftCommit ver{};
        if (l.verification) {
            const auto& res = results[*l.verification];
            if (res.commit.next_token >= 0)
                r.random = res.random;
            ver = res.commit;
        } else if (r.options.temperature == 0) {
            ver = draft->verify(prop, logits, r.random);
        } else {
            target_probs.resize(size_t{verifier_rows} * vocabulary);
            const std::span probs(target_probs);
            bool ok = true;
            for (size_t i = 0; i < verifier_rows && ok; ++i)
                ok = sampler.distribution(r, logits.subspan(i * vocabulary, vocabulary),
                                          probs.subspan(i * vocabulary, vocabulary));
            ver = ok ? draft->verify(prop, probs, r.random) : DraftCommit{0, -1};
        }
        if (ver.next_token < 0) {
            push_token(out, r, -1, {});
            return out;
        }
        const auto row_lg = [&](int i) {
            return l.verification ? std::span<const float>{}
                                  : logits.subspan(static_cast<size_t>(i) * vocabulary, vocabulary);
        };
        for (int i = 0; i < ver.accepted; ++i) {
            push_token(out, r, w.proposals[prop].tokens[i], row_lg(i));
            ++out.accepted;
            ++out.committed;
            if (out.finish != SGLANG_MODEL_FINISH_NONE)
                return out;
        }
        push_token(out, r, ver.next_token, row_lg(ver.accepted));
        return out;
    }
    std::vector<Output> consume_rank(int32_t rank, const RankWave& w, DraftModel* draft) {
        const auto scores = model.read_logits(rank);
        const auto samples = model.read_samples(rank);
        const auto ver = w.verifications.empty() ? std::span<const DraftVerificationResult>{}
                                                 : draft->verification_results();
        std::vector<Output> outs;
        outs.reserve(w.lanes.size());
        std::array<int32_t, lane_limit> ends{};
        std::array<TargetContext, lane_limit> ctxs{};
        for (size_t idx = 0; idx < w.lanes.size(); ++idx) {
            const auto& l = w.lanes[idx];
            std::span<const float> logits;
            std::optional<int32_t> sampled;
            if (l.ordinary) {
                const auto i = *l.ordinary;
                const auto tok = samples[i];
                const auto fb = tok == ordinary_sample_host
                                    ? model.read_sample_logits({rank, w.samples[i].score_offset})
                                    : std::span<const float>{};
                sampled = finish_ordinary_sample(sampler, *l.request, w.samples[i], tok, fb);
            } else if (!l.verification) {
                logits =
                    scores.subspan(l.host_score_offset * vocabulary, l.score_count * vocabulary);
            }
            if (l.plan->phase == SGLANG_MODEL_DEP_DECODE)
                outs.push_back(decode(l, w, draft, logits, ver, sampled));
            else
                outs.push_back(finish_prefill(sampler, l, logits, sampled));
            ends[idx] = outs.back().committed;
            ctxs[idx] = {l.plan->lane, l.plan->begin, l.start_row, ends[idx] - l.plan->begin};
            l.request->committed = ends[idx];
        }
        model.commit(rank, {ends.data(), outs.size()}, {ctxs.data(), outs.size()});
        return outs;
    }
    size_t prune_images() {
        size_t total = model.device_bytes();
        for (auto& rank_reqs : reqs)
            for (auto& e : rank_reqs) {
                if (!e.has_value())
                    continue;
                auto& req = *e;
                for (auto& img : req.images) {
                    if (req.committed >= img.offset + img.input->rows)
                        img.embedding = DeviceBuffer{};
                    total += img.embedding.size();
                }
            }
        return total;
    }
    void emit_results(std::array<std::vector<Output>, dep_ranks>& results,
                      SglangModelDepStepSinkV1 sink, void* ctx) const {
        for (int r = 0; r < dep_ranks; ++r) {
            const auto& lanes = waves[r].lanes;
            for (size_t i = 0; i < lanes.size(); ++i) {
                auto& out = results[r][i];
                if (out.finish != SGLANG_MODEL_FINISH_NONE &&
                    lanes[i].request->claim_completion != nullptr &&
                    lanes[i].request->claim_completion(lanes[i].request->callbacks) == 0)
                    out.finish = SGLANG_MODEL_FINISH_CANCELLED;
                if (emit(lanes[i], out, r, sink, ctx) != 0)
                    throw std::runtime_error("DeepSeek wave consumer failed");
            }
        }
    }
    Runtime& rt;
    SglangModelDepOptionsV1 opts;
    DepGroup group;
    DevicePools pools;
    TargetModel model;
    std::array<std::vector<std::optional<Request>>, dep_ranks> reqs;
    std::array<std::array<SglangModelDepMediaReplayV1, lane_limit>, dep_ranks> media{};
    std::array<RankWave, dep_ranks> waves;
    Sampler sampler;
    std::vector<float> target_probs;
    uint64_t admissions = 0, seed;
    std::atomic<size_t> bytes;
    std::atomic<bool> ok{true};
};
Session::Session(Runtime& rt, const SglangModelDepOptionsV1& opts)
    : state_(std::make_unique<SessionState>(rt, opts)) {
}
Session::~Session() {
    try {
        quiesce();
    } catch (const std::exception& e) {
        state_->pools.quarantine();
        std::cerr << "DeepSeek-V4.1-Flash shutdown: " << e.what() << '\n';
    }
}
void Session::admit(int32_t rank, int32_t lane, const SglangModelRequestV1& req, int32_t hit,
                    int32_t replay, const SglangModelDepMediaReplayV1* media) {
    auto& s = *state_;
    if (rank < 0 || rank >= dep_ranks || lane < 0 || lane >= s.opts.max_lanes)
        throw std::invalid_argument("Invalid DeepSeek rank or lane");
    if (!s.ok.load())
        throw std::runtime_error("DeepSeek execution session failed");
    if (req.model_instance != &s.rt || s.reqs[rank][lane])
        throw std::invalid_argument("DeepSeek lane is already in use or belongs to another model");
    const auto sd = req.options.has_seed != 0 ? static_cast<uint64_t>(req.options.seed)
                                              : s.seed + ++s.admissions;
    Request admitted(req, ReplayPrefix{hit, replay}, sd);
    admitted.images = request_images(req.model_instance, req.media, admitted.prompt);
    if (media != nullptr) {
        if (admitted.images.empty() || media->restore_slot >= SGLANG_MODEL_DEP_MEDIA_ROOTS)
            throw std::invalid_argument("Invalid DeepSeek media replay root");
        const auto plen = static_cast<int>(admitted.prompt.size());
        for (const auto& c : media->capture)
            if (c.slot >= SGLANG_MODEL_DEP_MEDIA_ROOTS ||
                (c.slot >= 0 && (c.replay_begin < replay || c.replay_begin >= plen)))
                throw std::invalid_argument("Invalid DeepSeek media replay capture");
        if (media->restore_slot >= 0)
            s.model.restore_media_root({rank, lane, media->restore_slot, replay, hit});
        s.media[rank][lane] = *media;
    } else {
        s.media[rank][lane] = {-1, {{-1, 0}, {-1, 0}}};
    }
    if (auto* d = s.model.draft()[rank]; d != nullptr)
        d->reset(lane);
    s.reqs[rank][lane].emplace(std::move(admitted));
}
void Session::cancel(int32_t rank, int32_t lane) {
    auto& s = *state_;
    if (rank < 0 || rank >= dep_ranks || lane < 0 || lane >= s.opts.max_lanes)
        throw std::invalid_argument("Invalid DeepSeek rank or lane");
    auto& entry = s.reqs[rank][lane];
    size_t img_b = 0;
    if (entry && s.ok.load())
        for (const auto& img : entry->images)
            img_b += img.embedding.size();
    entry.reset();
    if (img_b != 0)
        s.bytes.fetch_sub(img_b);
}
int Session::advance(uint64_t wave_id, std::span<const SglangModelDepRankPlanV1> plans,
                     SglangModelDepStepSinkV1 sink, void* ctx, SglangErrorV1* error) {
    static_cast<void>(wave_id);
    auto& s = *state_;
    if (!s.ok.load())
        throw std::runtime_error("DeepSeek execution session failed");
    if (plans.size() != dep_ranks)
        throw std::invalid_argument("DeepSeek wave requires four rank plans");
    const auto drafts = s.model.draft();
    std::array<std::span<const DraftRequest>, dep_ranks> dreqs{};
    bool propose = false;
    bool pure_dec = s.opts.cuda_graphs != 0;
    bool has_rows = false;
    for (int r = 0; r < dep_ranks; ++r) {
        if (plans[r].rank != r)
            throw std::invalid_argument("DeepSeek wave rank plans must be in rank order");
        s.prepare_rank(s.waves[r], plans[r], drafts[r]);
        dreqs[r] = s.waves[r].drafts;
        propose |= !dreqs[r].empty();
        has_rows |= !s.waves[r].lanes.empty();
        pure_dec &= std::ranges::all_of(s.waves[r].lanes, [](const auto& l) {
            return l.plan->phase == SGLANG_MODEL_DEP_DECODE;
        });
    }
    const bool graphs = pure_dec && has_rows;
    try {
        const DevicePoolScope scope(s.pools);
        if (propose) {
            auto props = DraftModel::propose_wave(s.rt.dep, s.group.ptr, drafts, dreqs, graphs);
            for (int r = 0; r < dep_ranks; ++r)
                s.waves[r].proposals = std::move(props[r]);
        }
        const bool trim = should_trim_upper(s.waves);
        std::array<TargetRankBatch, dep_ranks> batches{};
        for (int r = 0; r < dep_ranks; ++r) {
            auto& w = s.waves[r];
            SessionState::build_rows(w, trim);
            const bool full_v = std::ranges::all_of(w.lanes, [](const auto& l) {
                return l.proposal.has_value() && l.end - l.plan->begin == verifier_rows;
            });
            batches[r] = {w.attention, w.tokens, w.history, w.images, full_v};
        }
        s.model.forward(batches, graphs);
        for (int r = 0; r < dep_ranks; ++r)
            s.launch_scores(r, s.waves[r], drafts[r], graphs);
        std::array<std::vector<Output>, dep_ranks> results;
        for (int r = 0; r < dep_ranks; ++r)
            results[r] = s.consume_rank(r, s.waves[r], drafts[r]);
        s.model.synchronize();
        s.bytes.store(s.prune_images());
        s.emit_results(results, sink, ctx);
        return SGLANG_MODEL_OK;
    } catch (...) {
        s.ok.store(false);
        return exception_status(error);
    }
}
int32_t Session::page_capacity() const noexcept {
    return state_->opts.page_capacity;
}
size_t Session::workspace_available(size_t rank) const {
    return state_->pools.available(rank);
}
size_t Session::device_bytes() const noexcept {
    return state_->bytes.load();
}
bool Session::available() const noexcept {
    return state_->ok.load();
}
void Session::quiesce() {
    state_->group.quiesce();
    state_->model.synchronize();
}
}
