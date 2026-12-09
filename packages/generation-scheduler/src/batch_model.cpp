#include "sglang/generation_scheduler/detail/engine.h"
#include "sglang/runtime/cache/prefix_payload.h"
#include "sglang/sequence_cache_api.h"
#include <algorithm>
#include <array>
#include <bitset>
#include <cstddef>
#include <iostream>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
namespace sglang::server {
namespace {
constexpr std::array kFin{
    DecoderFinishReason::length,     DecoderFinishReason::stop,    DecoderFinishReason::cancelled,
    DecoderFinishReason::constraint, DecoderFinishReason::aborted,
};
constexpr auto mcall = [](auto&& fn) {
    SglangErrorV1 e{};
    check_model_status(fn(&e), e);
};
constexpr auto trap = [](auto&& fn) noexcept {
    try {
        return fn(), SGLANG_MODEL_OK;
    } catch (...) {
        return SGLANG_MODEL_ERROR;
    }
};
std::optional<DecoderFinishReason> read_fin(int r) {
    if (r == SGLANG_MODEL_FINISH_NONE)
        return std::nullopt;
    if (r >= SGLANG_MODEL_FINISH_LENGTH && r <= SGLANG_MODEL_FINISH_ABORTED)
        return kFin[static_cast<std::size_t>(r - SGLANG_MODEL_FINISH_LENGTH)];
    throw std::runtime_error("Invalid model finish reason");
}
std::shared_ptr<const DecoderTokenLogprobs> read_lp(const SglangModelTokenLogprobsV1* p) {
    if (p == nullptr)
        return nullptr;
    auto r = std::make_shared<DecoderTokenLogprobs>();
    r->selected = {p->selected.token_id, p->selected.value};
    for (const auto& a : std::span(p->alternatives, p->alternative_count))
        r->alternatives.push_back({a.token_id, a.value});
    return r;
}
void read_step(const SglangModelStepV1& in, DecoderBatchStep& out) {
    if (in.extra_tokens.size > decoder_batch_max_mtp_steps)
        throw std::runtime_error("Model returned too many output tokens");
    if (in.token >= 0)
        out.token = in.token;
    out.finish_reason = read_fin(in.finish_reason), out.decode = in.decode != 0,
    out.mtp_drafted_tokens = in.mtp_drafted_tokens,
    out.mtp_accepted_tokens = in.mtp_accepted_tokens, out.mtp_replayed_rows = in.mtp_replayed_rows,
    out.mtp_boundary = in.mtp_boundary != 0,
    out.extra_token_count = static_cast<int>(in.extra_tokens.size),
    out.sampling_failed = in.sampling_failed != 0,
    out.constraint_failed = in.constraint_failed != 0, out.mtp_verified_rows = in.mtp_verified_rows,
    out.generated_logprobs = read_lp(in.generated_logprobs);
    if (in.extra_tokens.size != 0)
        std::ranges::copy(std::span(in.extra_tokens.data, in.extra_tokens.size),
                          out.extra_tokens.begin()),
            out.extra_token = out.extra_tokens.front();
    if (in.extra_generated_logprobs != nullptr)
        for (std::size_t i = 0; i < in.extra_tokens.size; ++i)
            out.extra_generated_logprobs[i] = read_lp(in.extra_generated_logprobs[i]);
    if (in.prompt_logprobs != nullptr) {
        auto p = std::make_shared<DecoderPromptLogprobs>();
        for (const auto* s : std::span(in.prompt_logprobs, in.prompt_logprob_count))
            p->push_back(read_lp(s));
        out.prompt_logprobs = std::move(p);
    }
    if (in.label_logprobs != nullptr)
        out.label_logprobs = std::make_shared<const std::vector<double>>(
            in.label_logprobs, in.label_logprobs + in.label_logprob_count);
}
struct ReqView {
    std::vector<int> stops;
    std::vector<SglangModelLogitBiasV1> bias;
    std::vector<const SglangCacheKeysV1*> keys;
    SglangModelRequestV1 value{};
    ReqView(const std::vector<int>& p, const SglangModelConstraintV1* c,
            const SglangModelMediaV1* m, const ModelReqCb& cb)
        : stops(cb.options->additional_stop_token_ids.begin(),
                cb.options->additional_stop_token_ids.end()) {
        const auto& o = *cb.options;
        if (o.logit_bias)
            for (const auto& e : *o.logit_bias)
                bias.push_back({e.token_id, e.bias});
        for (const auto& k : o.prefix_cache_keys)
            keys.push_back(k->handle());
        int32_t pub = 0;
        if (o.publish_prefix_checkpoints)
            pub = o.prompt_retention_end > 0 &&
                          o.prompt_retention_end <=
                              static_cast<int32_t>(SGLANG_MODEL_PREFIX_RETENTION_MASK)
                      ? static_cast<int32_t>(SGLANG_MODEL_PREFIX_RETENTION_TAG |
                                             static_cast<uint32_t>(o.prompt_retention_end))
                      : 1;
        const SglangModelTokensV1 lbl =
            o.label_token_ids
                ? SglangModelTokensV1(o.label_token_ids->data(), o.label_token_ids->size())
                : SglangModelTokensV1{};
        const SglangModelOptionsV1 opt(
            o.max_new_tokens, o.stop_token_id.value_or(-1), o.top_logits, o.mtp_steps,
            SglangModelTokensV1(stops.data(), stops.size()), static_cast<int32_t>(o.eager),
            o.temperature, o.top_p, o.top_k, o.seed.value_or(0),
            static_cast<int32_t>(o.seed.has_value()), c,
            SglangStringV1(o.prefix_cache_salt.data(), o.prefix_cache_salt.size()), o.min_p,
            o.max_num_batched_tokens, static_cast<int32_t>(o.incremental_kv),
            o.generated_top_logprobs, bias.data(), bias.size(), o.frequency_penalty,
            o.presence_penalty, o.repetition_penalty, o.min_new_tokens,
            static_cast<int32_t>(o.ignore_eos), static_cast<int32_t>(o.score_prompt),
            o.prompt_logprob_start, lbl, pub);
        const auto ts =
            +[](const void* ctx, SglangModelTokensV1 t, int32_t term) noexcept -> int32_t {
            try {
                return static_cast<const ModelReqCb*>(ctx)->options->text_stop(
                    t.data, static_cast<int>(t.size), term != 0);
            } catch (...) {
                return -1;
            }
        };
        const auto cc = +[](const void* ctx) noexcept -> int32_t {
            try {
                return static_cast<int32_t>(
                    static_cast<const ModelReqCb*>(ctx)->options->claim_completion());
            } catch (...) {
                return 0;
            }
        };
        value = SglangModelRequestV1(SglangModelTokensV1(p.data(), p.size()), opt, m, &cb,
                                     o.text_stop ? ts : nullptr, o.claim_completion ? cc : nullptr,
                                     keys.data(), keys.size(), cb.model_instance);
    }
};
void read_dep_output(const SglangModelStepV1& in, DepStep& res) {
    if (in.extra_tokens.size <= decoder_batch_max_mtp_steps) {
        read_step(in, res.output);
        return;
    }
    if (in.extra_tokens.size != decoder_batch_max_mtp_steps + 1 || in.token < 0)
        throw std::runtime_error("Model DEP provider returned too many output tokens");
    auto first = in;
    first.extra_tokens.size = decoder_batch_max_mtp_steps,
    first.finish_reason = SGLANG_MODEL_FINISH_NONE,
    first.mtp_accepted_tokens = std::min(in.mtp_accepted_tokens, decoder_batch_max_mtp_steps + 1),
    read_step(first, res.output);
    auto& tail = res.overflow;
    tail.token = in.extra_tokens.data[decoder_batch_max_mtp_steps],
    tail.finish_reason = read_fin(in.finish_reason),
    tail.mtp_accepted_tokens = in.mtp_accepted_tokens - first.mtp_accepted_tokens;
    if (in.extra_generated_logprobs != nullptr)
        tail.generated_logprobs = read_lp(in.extra_generated_logprobs[decoder_batch_max_mtp_steps]);
}
constexpr auto trace_cache = [](const DecoderPrefixCacheStats& s) {
    std::cerr << "prefix cache entries=" << s.entries << " pages=" << s.pages
              << " device_bytes=" << s.device_bytes << " hits=" << s.hits
              << " cached_tokens=" << s.cached_tokens << " prefill_tokens=" << s.prefill_tokens
              << " stores=" << s.stores << " evictions=" << s.evictions << '\n';
};
void trace_active_step(const BatchTrace::Steps& steps, const DecoderBatchStepStats& s,
                       BatchTrace::Limits lim) {
    std::cerr << "batch prefill_rows=";
    for (int i = 0; i < std::max(lim.max_active, decoder_batch_max_mtp_lanes); ++i)
        std::cerr << (i != 0 ? "," : "") << s.prefill_rows[i];
    std::cerr << " workspace_bytes=" << s.prefill_workspace_bytes
              << "\nbatch target_rows=" << s.target_rows
              << " step_budget=" << lim.max_num_batched_tokens << '\n';
    if (s.layerwise_prefill_groups != 0)
        std::cerr << "batch layerwise_prefill_groups=" << s.layerwise_prefill_groups
                  << " rows=" << s.layerwise_prefill_rows << '\n';
    const auto emit = [](const char* k, auto v) {
        if (v != 0)
            std::cerr << "batch " << k << '=' << v << '\n';
    };
    emit("graph_slots", s.graph_slots),
        emit("verification_graph_slots", s.verification_graph_slots),
        emit("sampling_workspace_bytes", s.sampling_workspace_bytes),
        emit("constraint_workspace_bytes", s.constraint_workspace_bytes);
    if (lim.mtp_steps == 0) {
        std::cerr << "batch peak_request_bytes=" << s.peak_request_bytes << '\n';
        return;
    }
    std::cerr << "batch verify lanes=" << s.verification_lanes << " rows=" << s.verification_rows
              << " peak_request_bytes=" << s.peak_request_bytes << '\n';
    for (int i = 0; i < decoder_batch_max_lanes; ++i)
        if (const auto& st = steps[i]; st.mtp_verified_rows != 0 || st.mtp_boundary)
            std::cerr << "batch mtp slot=" << i << " drafted=" << st.mtp_drafted_tokens
                      << " accepted=" << st.mtp_accepted_tokens
                      << " verified=" << st.mtp_verified_rows
                      << " replayed=" << st.mtp_replayed_rows
                      << " boundary=" << static_cast<int>(st.mtp_boundary) << '\n';
}
}
int BatchTopology::device_count() const noexcept {
    return dp_size * tp_size * pp_size;
}
BatchRequestId::BatchRequestId(std::string v) : value(std::move(v)) {
}
bool BatchRequestId::dispatch() {
    auto e = State::waiting;
    return state_.compare_exchange_strong(e, State::dispatched);
}
bool BatchRequestId::abort(bool disp_only) {
    auto e = state_.load();
    while (e == State::dispatched || (!disp_only && e == State::waiting))
        if (state_.compare_exchange_weak(e, e == State::waiting ? State::aborted_waiting
                                                                : State::aborted_running))
            return true;
    return false;
}
bool BatchRequestId::claim_completion() {
    auto e = State::dispatched;
    return state_.compare_exchange_strong(e, State::finishing);
}
bool BatchRequestId::finish() {
    auto e = state_.load();
    while (e == State::dispatched || e == State::finishing)
        if (state_.compare_exchange_weak(e, State::finished))
            return true;
    return false;
}
void BatchRequestId::finish_abort() {
    state_.store(state_.load() == State::aborted_waiting ? State::finished_waiting_abort
                                                         : State::finished_running_abort);
}
bool BatchRequestId::finished() const {
    const auto s = state_.load();
    return s == State::finished || s == State::finished_waiting_abort ||
           s == State::finished_running_abort;
}
bool BatchRequestId::aborted() const {
    const auto s = state_.load();
    return s == State::aborted_waiting || s == State::aborted_running ||
           s == State::finished_waiting_abort || s == State::finished_running_abort;
}
bool BatchRequestId::aborted_waiting() const {
    const auto s = state_.load();
    return s == State::aborted_waiting || s == State::finished_waiting_abort;
}
std::size_t BatchPrompt::prompt_tokens() const {
    return legacy_media || model_media ? expanded_tokens : prompt.size();
}
bool emit_step(const DecoderBatchStep& step, const DecoderCallbacks& cb, DecoderResult& res) {
    if (step.prompt_logprobs)
        res.prompt_logprobs = step.prompt_logprobs;
    if (step.label_logprobs)
        res.label_logprobs = step.label_logprobs;
    if (!step.token)
        return true;
    res.mtp_rounds += static_cast<std::size_t>(step.mtp_drafted_tokens != 0),
        res.mtp_drafted_tokens += step.mtp_drafted_tokens;
    const auto emit = [&](int tok, const auto& lp, bool acc) {
        res.output_token_ids.push_back(tok), res.mtp_accepted_tokens += acc;
        if (lp)
            res.generated_logprobs.push_back(lp);
        return lp && cb.on_scored_token ? cb.on_scored_token(tok, lp)
                                        : !cb.on_token || cb.on_token(tok);
    };
    if (!emit(*step.token, step.generated_logprobs, step.mtp_accepted_tokens > 0))
        return false;
    for (int i = 0; i < step.extra_token_count; ++i)
        if ((cb.is_cancelled && cb.is_cancelled()) ||
            !emit(step.extra_tokens[i], step.extra_generated_logprobs[i],
                  i + 1 < step.mtp_accepted_tokens))
            return false;
    return true;
}
void check_model_status(int st, const SglangErrorV1& e) {
    if (st == SGLANG_MODEL_OK)
        return;
    if (st == SGLANG_MODEL_INVALID)
        throw std::invalid_argument(e.message);
    if (st == SGLANG_MODEL_CAPACITY || st == SGLANG_MODEL_RETRY)
        throw DecoderCapacityError(e.message, st == SGLANG_MODEL_RETRY);
    if (st == SGLANG_MODEL_CONSTRAINT_FAILED)
        throw DecoderConstraintError();
    if (st == SGLANG_MODEL_SAMPLING_FAILED)
        throw DecoderSamplingError();
    throw std::runtime_error(e.message);
}
ModelSession::ModelSession(SchedulerProviders p, const ModelSessionOptions& o)
    : api_(static_cast<const SglangModelBatchV1*>(p.model.api)), inst_(p.model_instance) {
    const SglangModelBatchOptionsV1 in(
        static_cast<int32_t>(o.cuda_graphs), o.max_active, o.max_num_batched_tokens,
        static_cast<int32_t>(o.tp_verification_graphs),
        static_cast<int32_t>(o.resident_prefix_cache), o.prefix_gqa_pages, o.prefix_gdn_slots);
    mcall(
        [&](SglangErrorV1* e) { return api_->session_create(p.model.context, &in, &session_, e); });
    if (session_ == nullptr)
        throw std::runtime_error("Model batch provider returned no session");
}
ModelSession::~ModelSession() {
    if (session_ != nullptr)
        api_->session_release(session_);
}
int ModelSession::admit(int slot, std::vector<int>&& prompt, const DecoderOptions& o,
                        const SglangModelConstraintV1* c, const SglangModelMediaV1* m) {
    auto& cb = cb_.at(slot);
    cb = {&o, inst_};
    const ReqView in(prompt, c, m, cb);
    int cached = 0;
    mcall([&](SglangErrorV1* e) { return api_->admit(session_, slot, &in.value, &cached, e); });
    const auto consumed = std::move(prompt);
    return static_cast<void>(consumed), cached;
}
void ModelSession::cancel(int slot) {
    mcall([&](SglangErrorV1* e) { return api_->cancel(session_, slot, e); });
}
ModelSession::Steps ModelSession::advance_chunked(const Selection& sel, std::span<const int> order,
                                                  DecoderBatchStepStats* st) {
    std::bitset<decoder_batch_max_lanes> lanes;
    for (std::size_t i = 0; i < sel.size(); ++i)
        lanes.set(i, sel[i]);
    Steps steps{};
    SglangModelStepStatsV1 out{};
    if (st != nullptr)
        out.prefill_rows = st->prefill_rows.data(),
        out.prefill_row_capacity = st->prefill_rows.size();
    const auto cb = +[](void* ctx, int32_t slot, const SglangModelStepV1* in) noexcept {
        return trap([&] { read_step(*in, static_cast<Steps*>(ctx)->at(slot)); });
    };
    mcall([&](SglangErrorV1* e) {
        return api_->advance(session_, lanes.to_ullong(), order.data(), order.size(), cb, &steps,
                             st ? &out : nullptr, e);
    });
    if (st != nullptr)
        st->prefill_workspace_bytes = out.prefill_workspace_bytes,
        st->graph_slots = out.graph_slots, st->peak_request_bytes = out.peak_request_bytes,
        st->verification_lanes = out.verification_lanes,
        st->verification_rows = out.verification_rows,
        st->sampling_workspace_bytes = out.sampling_workspace_bytes,
        st->constraint_workspace_bytes = out.constraint_workspace_bytes,
        st->target_rows = out.target_rows,
        st->verification_graph_slots = out.verification_graph_slots,
        st->layerwise_prefill_groups = out.layerwise_prefill_groups,
        st->layerwise_prefill_rows = out.layerwise_prefill_rows;
    return steps;
}
bool ModelSession::available() const {
    return api_->available(session_) != 0;
}
DecoderPrefixCacheStats ModelSession::prefix_cache_stats() const {
    SglangModelCacheStatsV1 v{};
    mcall([&](SglangErrorV1* e) { return api_->prefix_cache_stats(session_, &v, e); });
    return DecoderPrefixCacheStats(
        v.device_bytes, v.entries, v.pages, v.hits, v.cached_tokens, v.prefill_tokens, v.stores,
        v.evictions, v.draft_device_bytes, v.draft_cached_rows, v.draft_prefill_rows,
        v.draft_misses, v.gqa_restored_tokens, v.gqa_read_only_tokens, v.gqa_computed_tokens,
        v.gqa_matched_tokens, v.gdn_matched_tokens, v.prefill_checkpoints_planned,
        v.prefill_checkpoints_resident, v.prefill_checkpoints_published,
        v.prefill_checkpoints_declined, v.pending_release_bytes, v.failed_release_bytes,
        v.gqa_page_capacity, v.gdn_slot_capacity, v.draft_pages, v.gqa_resident_hits,
        v.gqa_resident_tokens, v.gdn_resident_hits, v.gdn_resident_tokens);
}
void ModelSession::reset_prefix_cache() {
    mcall([&](SglangErrorV1* e) { return api_->reset_prefix_cache(session_, e); });
}
std::size_t ModelSession::request_device_allocation_bytes() const {
    std::size_t b = 0;
    return mcall([&](SglangErrorV1* e) {
               return api_->request_device_allocation_bytes(session_, &b, e);
           }),
           b;
}
void ModelSession::release_retired_allocations() {
    mcall([&](SglangErrorV1* e) { return api_->release_retired_allocations(session_, e); });
}
BatchTrace::BatchTrace(bool tc, const DecoderPrefixCacheStats& c)
    : trace_cache_(tc), last_cache_(c) {
    if (trace_cache_)
        trace_cache(c);
}
void BatchTrace::failed(std::size_t bytes) {
    std::cerr << "batch width=0 decode=0 request_bytes=" << bytes << '\n', last_bytes_ = 0;
}
void BatchTrace::step(int width, const Steps& steps, const DecoderBatchStepStats& s,
                      std::size_t bytes, Limits lim) {
    if (width == 0 && bytes == last_bytes_)
        return;
    std::cerr << "batch width=" << width << " decode="
              << static_cast<int>(std::ranges::count_if(steps, &DecoderBatchStep::decode))
              << " request_bytes=" << bytes << '\n';
    if (width != 0)
        trace_active_step(steps, s, lim);
    last_bytes_ = bytes;
}
void BatchTrace::cache(const DecoderPrefixCacheStats& cur, const Steps& steps) {
    if (trace_cache_ &&
        (std::ranges::any_of(steps, [](const auto& s) { return s.finish_reason.has_value(); }) ||
         cur.hits != last_cache_.hits || cur.stores != last_cache_.stores))
        trace_cache(cur), last_cache_ = cur;
}
BatchProfileStep batch_profile_step(std::uint64_t elapsed, int width,
                                    const ModelSession::Steps& steps,
                                    const DecoderBatchStepStats& s) {
    return BatchProfileStep(
        elapsed, width, std::accumulate(s.prefill_rows.begin(), s.prefill_rows.end(), 0),
        static_cast<int>(std::ranges::count_if(steps, &DecoderBatchStep::decode)), s.graph_slots,
        s.verification_graph_slots);
}
DepModel::DepModel(SchedulerProviders p, SglangModelDepOptionsV1& o)
    : api_(static_cast<const SglangModelDepBatchV1*>(p.model.api)), inst_(p.model_instance) {
    constexpr auto kEnd = offsetof(SglangModelDepBatchV1, session_create_dep_planned) +
                          sizeof(SglangModelDepBatchV1::session_create_dep_planned);
    auto res = o;
    const bool planned =
        api_->base.struct_size >= kEnd && api_->session_create_dep_planned != nullptr;
    if (!planned && res.page_capacity == 0)
        throw std::invalid_argument("Model DEP batch provider requires --dep-cache-pages");
    SglangErrorV1 e{};
    const int st = planned ? api_->session_create_dep_planned(p.model.context, &res, &session_, &e)
                           : api_->session_create_dep(p.model.context, &res, &session_, &e);
    try {
        check_model_status(st, e);
        if (session_ == nullptr)
            throw std::runtime_error("Model DEP batch provider returned no session");
        if (res.page_capacity <= 0 || res.page_capacity > SGLANG_MODEL_DEP_MAX_PAGES ||
            (o.page_capacity != 0 && res.page_capacity != o.page_capacity))
            throw std::runtime_error("Model DEP batch provider returned an invalid cache capacity");
    } catch (...) {
        if (session_ != nullptr)
            api_->base.session_release(session_);
        throw;
    }
    o.page_capacity = res.page_capacity;
}
DepModel::~DepModel() {
    if (session_ != nullptr)
        api_->base.session_release(session_);
}
void DepModel::admit(int rank, int lane, const BatchPrompt& p, int hit, int replay_begin,
                     const SglangModelDepMediaReplayV1* m) {
    auto& cb = cb_[rank][lane];
    cb = {&p.options, inst_};
    const ReqView in(p.prompt, p.model_constraint.get(), p.model_media.get(), cb);
    mcall([&](SglangErrorV1* e) {
        return m ? api_->admit_media_rank(session_, rank, lane, &in.value, hit, replay_begin, m, e)
                 : api_->admit_rank(session_, rank, lane, &in.value, hit, replay_begin, e);
    });
}
void DepModel::retire(int rank, int lane) {
    mcall([&](SglangErrorV1* e) { return api_->cancel_rank(session_, rank, lane, e); }),
        cb_[rank][lane] = {};
}
namespace {
int dep_step_cb(void* ctx, int32_t rank, int32_t lane, const SglangModelDepStepV1* in) noexcept {
    return trap([&] {
        auto& res = static_cast<DepSteps*>(ctx)->at(rank).at(lane);
        if ((in == nullptr) || res.committed_end != -1 || in->committed_end < 0)
            throw std::runtime_error("Invalid DEP step");
        res.committed_end = in->committed_end, res.draft_rows = in->draft_rows;
        if (in->output != nullptr)
            read_dep_output(*in->output, res);
    });
}
}
void DepModel::advance(std::uint64_t seq, const DepPlans& plans, DepSteps& steps) {
    mcall([&](SglangErrorV1* e) {
        return api_->advance_wave(session_, seq, plans.data(), plans.size(), dep_step_cb, &steps,
                                  e);
    });
}
SglangModelBackendV1 read_model_backend(SchedulerProviders p) {
    SglangModelBackendV1 b{};
    return mcall([&](SglangErrorV1* e) {
               return static_cast<const SglangModelBatchV1*>(p.model.api)
                   ->backend(p.model.context, &b, e);
           }),
           b;
}
bool read_model_tp_ar(SchedulerProviders p, int tp, decoder::TpArCounters& c) {
    const auto& api = *static_cast<const SglangModelBatchV1*>(p.model.api);
    if (tp <= 1 || api.ar_counters == nullptr)
        return false;
    const auto cb = +[](void* ctx, const SglangModelArV1* a) noexcept {
        return trap([&] {
            auto& out = *static_cast<decoder::TpArCounters*>(ctx);
            out = {};
            out.ranks = static_cast<int>(a->rank_count), out.mnnvl_built = a->mnnvl_built != 0,
            out.mnnvl_active = a->mnnvl_active != 0;
            for (const auto& r : std::span(a->ranks, a->rank_count))
                out.per_rank.emplace_back(
                    r.ar_calls_total, r.ar_mnnvl_oneshot_total, r.ar_mnnvl_twoshot_total,
                    r.ar_nccl_total, r.ar_fallback_disabled_total,
                    r.ar_fallback_setup_unavailable_total, r.ar_fallback_oversize_total,
                    r.ar_fallback_capture_mismatch_total, r.ar_fallback_unaligned_total,
                    r.ar_fallback_after_error_total, r.ar_vendor_failed_total,
                    r.ar_bytes_payload_total, r.ar_bytes_aggregated_total);
            for (const auto& w : std::span(a->widths, a->width_count))
                out.widths.emplace_back(
                    w.width,
                    std::vector<std::uint64_t>(w.mnnvl_calls_total,
                                               w.mnnvl_calls_total + w.rank_count),
                    std::vector<std::uint64_t>(w.nccl_calls_total,
                                               w.nccl_calls_total + w.rank_count),
                    std::vector<std::uint64_t>(w.bytes_payload_total,
                                               w.bytes_payload_total + w.rank_count));
        });
    };
    return mcall([&](SglangErrorV1* e) { return api.ar_counters(p.model.context, cb, &c, e); }),
           true;
}
std::string read_model_cache_identity(SchedulerProviders p) {
    const auto& api = *static_cast<const SglangModelBatchV1*>(p.model.api);
    if ((api.cache_keys == nullptr) || (api.cache_identity == nullptr))
        throw std::invalid_argument("Model batch provider does not export prefix cache support");
    std::string id;
    const auto cb = +[](void* ctx, SglangStringV1 s) noexcept {
        return trap([&] { static_cast<std::string*>(ctx)->assign(s.data, s.size); });
    };
    return mcall([&](SglangErrorV1* e) { return api.cache_identity(p.model.context, cb, &id, e); }),
           id;
}
ModelCacheKeys make_model_cache_keys(SchedulerProviders p, const SglangModelMediaV1* m) {
    return [p, m](const std::vector<int>& tok, std::string_view dom, int world, int rank) {
        const auto [model, cache, inst] = p;
        const auto& api = *static_cast<const SglangModelBatchV1*>(model.api);
        const auto& capi = *static_cast<const SglangSequenceCacheV1*>(cache.api);
        const SglangCacheKeysV1* keys = nullptr;
        mcall([&](SglangErrorV1* e) {
            return api.cache_keys(model.context, {tok.data(), tok.size()}, {dom.data(), dom.size()},
                                  m, inst, world, rank, &keys, e);
        });
        if (!keys)
            throw std::runtime_error("Model batch provider returned no cache keys");
        const std::unique_ptr<const SglangCacheKeysV1, decltype(capi.release_keys)> own(
            keys, capi.release_keys);
        return std::make_shared<decoder::PrefixCacheKeys>(keys, cache);
    };
}
}
