#include "sglang/inference_engine/detail/engine.h"
#include "sglang/json.h"
#include <algorithm>
#include <array>
#include <cstddef>
#include <iostream>
#include <numeric>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
namespace sglang::engine {
namespace {
constexpr std::array kFin{
    FinishReason::length,     FinishReason::stop,    FinishReason::cancelled,
    FinishReason::constraint, FinishReason::aborted,
};
constexpr auto mcall = [](auto&& fn) {
    SglangErrorV1 e{};
    check_model_status(fn(&e), e);
};
constexpr auto trap = [](auto&& fn) noexcept {
    try {
        return fn(), SGLANG_MODEL_V2_OK;
    } catch (...) {
        return SGLANG_MODEL_V2_ERROR;
    }
};
int append_bytes(void* ctx, SglangStringV1 data) noexcept {
    try {
        if (data.data != nullptr && data.size != 0)
            static_cast<std::string*>(ctx)->append(data.data, data.size);
        return 0;
    } catch (...) {
        return 1;
    }
}
std::string query_model_json(ModelProvider prov, const SglangModelSessionV2* session,
                             const char* topic) {
    std::string out;
    mcall([&](SglangErrorV1* e) {
        return prov.api->query_json(prov.ctx, session, topic, append_bytes, &out, e);
    });
    return out;
}
std::optional<FinishReason> read_fin(int32_t r) {
    if (r == SGLANG_MODEL_FINISH_NONE_V2)
        return std::nullopt;
    if (r >= SGLANG_MODEL_FINISH_LENGTH_V2 && r <= SGLANG_MODEL_FINISH_ABORTED_V2)
        return kFin[static_cast<std::size_t>(r - SGLANG_MODEL_FINISH_LENGTH_V2)];
    throw std::runtime_error("Invalid model finish reason");
}
std::shared_ptr<const TokenLogprobs> read_lp(const SglangModelTokenLogprobsV2* p) {
    if (p == nullptr)
        return nullptr;
    auto r = std::make_shared<TokenLogprobs>();
    r->selected = {p->selected.token_id, p->selected.value};
    for (const auto& a : std::span(p->alternatives, p->alternative_count))
        r->alternatives.push_back({a.token_id, a.value});
    return r;
}
void read_step(const SglangModelStepV2& in, EngineStep& out) {
    if (in.extra_tokens.size > kMaxMtpSteps)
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
                          out.extra_tokens.begin());
    if (in.extra_generated_logprobs != nullptr)
        for (std::size_t i = 0; i < in.extra_tokens.size; ++i)
            out.extra_generated_logprobs[i] = read_lp(in.extra_generated_logprobs[i]);
    if (in.prompt_logprobs != nullptr) {
        auto p = std::make_shared<PromptLogprobs>();
        for (const auto* s : std::span(in.prompt_logprobs, in.prompt_logprob_count))
            p->push_back(read_lp(s));
        out.prompt_logprobs = std::move(p);
    }
    if (in.label_logprobs != nullptr)
        out.label_logprobs = std::make_shared<const std::vector<double>>(
            in.label_logprobs, in.label_logprobs + in.label_logprob_count);
}
struct ReqView {
    std::vector<SglangModelLogitBiasV2> bias;
    SglangModelRequestV2 value{};
    ReqView(const std::vector<int>& p, const SglangConstraintHandleV2* c,
            const SglangModelMediaV2* m, const ReqCallbackBox& cb) {
        const auto& o = *cb.options;
        bias.reserve(o.logit_bias.size());
        for (const auto& e : o.logit_bias)
            bias.push_back({e.token_id, e.bias});
        uint32_t flags = SGLANG_MODEL_REQ_FLAG_NONE;
        if (o.eager)
            flags |= SGLANG_MODEL_REQ_FLAG_EAGER;
        if (o.seed.has_value())
            flags |= SGLANG_MODEL_REQ_FLAG_HAS_SEED;
        if (o.incremental_kv)
            flags |= SGLANG_MODEL_REQ_FLAG_INCREMENTAL_KV;
        if (o.ignore_eos)
            flags |= SGLANG_MODEL_REQ_FLAG_IGNORE_EOS;
        if (o.score_prompt)
            flags |= SGLANG_MODEL_REQ_FLAG_SCORE_PROMPT;
        if (o.publish_prefix_checkpoints)
            flags |= SGLANG_MODEL_REQ_FLAG_PUBLISH_PREFIX_CKPT;
        const SglangTokenSpanV2 lbl =
            o.label_token_ids
                ? SglangTokenSpanV2{o.label_token_ids->data(), o.label_token_ids->size()}
                : SglangTokenSpanV2{};
        const auto ts =
            +[](const void* ctx, SglangTokenSpanV2 t, int32_t term) noexcept -> int32_t {
            const auto& opt = *static_cast<const ReqCallbackBox*>(ctx)->options;
            return opt.text_stop != nullptr ? opt.text_stop(opt.callback_ctx, t, term) : -1;
        };
        const auto cc = +[](const void* ctx) noexcept -> int32_t {
            try {
                const auto& opt = *static_cast<const ReqCallbackBox*>(ctx)->options;
                return opt.claim_completion ? static_cast<int32_t>(opt.claim_completion()) : 0;
            } catch (...) {
                return 0;
            }
        };
        value = {
            .prompt = {p.data(), p.size()},
            .max_new_tokens = o.max_new_tokens,
            .min_new_tokens = o.min_new_tokens,
            .stop_token_id = o.stop_token_id.value_or(-1),
            .additional_stop_token_ids =
                {
                    o.additional_stop_token_ids.data(),
                    o.additional_stop_token_ids.size(),
                },
            .top_logits = o.top_logits,
            .mtp_steps = o.mtp_steps,
            .max_num_batched_tokens = o.max_num_batched_tokens,
            .generated_top_logprobs = o.generated_top_logprobs,
            .prompt_logprob_start = o.prompt_logprob_start,
            .label_token_ids = lbl,
            .temperature = o.temperature,
            .top_p = o.top_p,
            .top_k = o.top_k,
            .min_p = o.min_p,
            .frequency_penalty = o.frequency_penalty,
            .presence_penalty = o.presence_penalty,
            .repetition_penalty = o.repetition_penalty,
            .seed = o.seed.value_or(0),
            .flags = flags,
            .prompt_retention_end = o.prompt_retention_end,
            .logit_bias = bias.data(),
            .logit_bias_count = bias.size(),
            .constraint = c,
            .prefix_cache_salt = {o.prefix_cache_salt.data(), o.prefix_cache_salt.size()},
            .media = m,
            .callback_ctx = &cb,
            .text_stop = o.text_stop != nullptr ? ts : nullptr,
            .claim_completion = o.claim_completion ? cc : nullptr,
        };
    }
};
void read_dep_output(const SglangModelStepV2& in, DepStep& res) {
    if (in.extra_tokens.size <= kMaxMtpSteps) {
        read_step(in, res.output);
        return;
    }
    if (in.extra_tokens.size != kMaxMtpSteps + 1 || in.token < 0)
        throw std::runtime_error("Model DEP provider returned too many output tokens");
    auto first = in;
    first.extra_tokens.size = kMaxMtpSteps;
    first.finish_reason = SGLANG_MODEL_FINISH_NONE_V2;
    first.mtp_accepted_tokens = std::min(in.mtp_accepted_tokens, kMaxMtpSteps + 1);
    read_step(first, res.output);
    auto& tail = res.overflow;
    tail.token = in.extra_tokens.data[kMaxMtpSteps];
    tail.finish_reason = read_fin(in.finish_reason);
    tail.mtp_accepted_tokens = in.mtp_accepted_tokens - first.mtp_accepted_tokens;
    if (in.extra_generated_logprobs != nullptr)
        tail.generated_logprobs = read_lp(in.extra_generated_logprobs[kMaxMtpSteps]);
}
uint64_t j_u64(const json::Object& o, std::string_view k) {
    const auto* v = json::get(o, k);
    if (v == nullptr)
        return 0;
    if (const auto u = v->unsigned_integer())
        return *u;
    if (const auto s = v->signed_integer(); s && *s >= 0)
        return static_cast<uint64_t>(*s);
    return 0;
}
int j_int(const json::Object& o, std::string_view k, int def = 0) {
    const auto* v = json::get(o, k);
    if (v == nullptr)
        return def;
    if (const auto s = v->signed_integer())
        return static_cast<int>(*s);
    if (const auto u = v->unsigned_integer())
        return static_cast<int>(*u);
    return def;
}
PrefixCacheStats parse_cache_stats(std::string_view text) {
    PrefixCacheStats s;
    const auto v = json::parse(text);
    const auto* o = v.object();
    if (o == nullptr)
        return s;
    s.device_bytes = j_u64(*o, "device_bytes"), s.entries = j_int(*o, "entries"),
    s.pages = j_int(*o, "pages"), s.hits = j_u64(*o, "hits"),
    s.cached_tokens = j_u64(*o, "cached_tokens"), s.prefill_tokens = j_u64(*o, "prefill_tokens"),
    s.stores = j_u64(*o, "stores"), s.evictions = j_u64(*o, "evictions"),
    s.draft_device_bytes = j_u64(*o, "draft_device_bytes"),
    s.draft_cached_rows = j_u64(*o, "draft_cached_rows"),
    s.draft_prefill_rows = j_u64(*o, "draft_prefill_rows"),
    s.draft_misses = j_u64(*o, "draft_misses"),
    s.gqa_restored_tokens = j_u64(*o, "gqa_restored_tokens"),
    s.gqa_read_only_tokens = j_u64(*o, "gqa_read_only_tokens"),
    s.gqa_computed_tokens = j_u64(*o, "gqa_computed_tokens"),
    s.gqa_matched_tokens = j_u64(*o, "gqa_matched_tokens"),
    s.gdn_matched_tokens = j_u64(*o, "gdn_matched_tokens"),
    s.prefill_checkpoints_planned = j_u64(*o, "prefill_checkpoints_planned"),
    s.prefill_checkpoints_resident = j_u64(*o, "prefill_checkpoints_resident"),
    s.prefill_checkpoints_published = j_u64(*o, "prefill_checkpoints_published"),
    s.prefill_checkpoints_declined = j_u64(*o, "prefill_checkpoints_declined"),
    s.pending_release_bytes = j_u64(*o, "pending_release_bytes"),
    s.failed_release_bytes = j_u64(*o, "failed_release_bytes"),
    s.gqa_page_capacity = j_int(*o, "gqa_page_capacity"),
    s.gdn_slot_capacity = j_int(*o, "gdn_slot_capacity"), s.draft_pages = j_int(*o, "draft_pages"),
    s.gqa_resident_hits = j_u64(*o, "gqa_resident_hits"),
    s.gqa_resident_tokens = j_u64(*o, "gqa_resident_tokens"),
    s.gdn_resident_hits = j_u64(*o, "gdn_resident_hits"),
    s.gdn_resident_tokens = j_u64(*o, "gdn_resident_tokens");
    return s;
}
void parse_step_stats(std::string_view text, EngineStepStats& st) {
    const auto v = json::parse(text);
    const auto* o = v.object();
    if (o == nullptr)
        return;
    if (const auto* pr = json::get(*o, "prefill_rows"); pr != nullptr && pr->array() != nullptr) {
        const auto& a = *pr->array();
        for (std::size_t i = 0; i < std::min(a.size(), st.prefill_rows.size()); ++i)
            st.prefill_rows[i] = static_cast<int>(a[i].signed_integer().value_or(0));
    }
    st.prefill_workspace_bytes = j_u64(*o, "prefill_workspace_bytes"),
    st.graph_slots = static_cast<std::uint32_t>(j_u64(*o, "graph_slots")),
    st.peak_request_bytes = j_u64(*o, "peak_request_bytes"),
    st.verification_lanes = j_int(*o, "verification_lanes"),
    st.verification_rows = j_int(*o, "verification_rows"),
    st.sampling_workspace_bytes = j_u64(*o, "sampling_workspace_bytes"),
    st.constraint_workspace_bytes = j_u64(*o, "constraint_workspace_bytes"),
    st.target_rows = j_int(*o, "target_rows"),
    st.verification_graph_slots = static_cast<std::uint32_t>(j_u64(*o, "verification_graph_slots")),
    st.layerwise_prefill_groups = j_int(*o, "layerwise_prefill_groups"),
    st.layerwise_prefill_rows = j_int(*o, "layerwise_prefill_rows");
}
void write_cache_json(std::ostringstream& o, const PrefixCacheStats& c) {
    o << R"({"device_bytes":)" << c.device_bytes << R"(,"entries":)" << c.entries << R"(,"pages":)"
      << c.pages << R"(,"hits":)" << c.hits << R"(,"cached_tokens":)" << c.cached_tokens
      << R"(,"prefill_tokens":)" << c.prefill_tokens << R"(,"stores":)" << c.stores
      << R"(,"evictions":)" << c.evictions << R"(,"draft_device_bytes":)" << c.draft_device_bytes
      << R"(,"draft_cached_rows":)" << c.draft_cached_rows << R"(,"draft_prefill_rows":)"
      << c.draft_prefill_rows << R"(,"draft_misses":)" << c.draft_misses
      << R"(,"gqa_restored_tokens":)" << c.gqa_restored_tokens << R"(,"gqa_read_only_tokens":)"
      << c.gqa_read_only_tokens << R"(,"gqa_computed_tokens":)" << c.gqa_computed_tokens
      << R"(,"gqa_matched_tokens":)" << c.gqa_matched_tokens << R"(,"gdn_matched_tokens":)"
      << c.gdn_matched_tokens << R"(,"prefill_checkpoints_planned":)"
      << c.prefill_checkpoints_planned << R"(,"prefill_checkpoints_resident":)"
      << c.prefill_checkpoints_resident << R"(,"prefill_checkpoints_published":)"
      << c.prefill_checkpoints_published << R"(,"prefill_checkpoints_declined":)"
      << c.prefill_checkpoints_declined << R"(,"pending_release_bytes":)" << c.pending_release_bytes
      << R"(,"failed_release_bytes":)" << c.failed_release_bytes << R"(,"gqa_page_capacity":)"
      << c.gqa_page_capacity << R"(,"gdn_slot_capacity":)" << c.gdn_slot_capacity
      << R"(,"draft_pages":)" << c.draft_pages << R"(,"gqa_resident_hits":)" << c.gqa_resident_hits
      << R"(,"gqa_resident_tokens":)" << c.gqa_resident_tokens << R"(,"gdn_resident_hits":)"
      << c.gdn_resident_hits << R"(,"gdn_resident_tokens":)" << c.gdn_resident_tokens << '}';
}
void write_dep_json(std::ostringstream& o, const DepMetrics& d,
                    std::optional<std::uint64_t> all_waves) {
    o << R"({"rank_count":)" << d.rank_count << R"(,"max_active_per_rank":)"
      << d.max_active_per_rank << R"(,"max_target_rows_per_rank":)" << d.max_target_rows_per_rank
      << R"(,"rewind_rows":)" << d.rewind_rows << R"(,"page_tokens":)" << d.page_tokens
      << R"(,"page_bytes":)" << d.page_bytes << R"(,"page_capacity_per_rank":)"
      << d.page_capacity_per_rank << R"(,"max_waiting_per_rank":)" << d.max_waiting_per_rank
      << R"(,"cache_epoch":)" << d.cache_epoch << R"(,"waves":)" << d.waves
      << R"(,"all_ranks_active_waves":)" << all_waves.value_or(0) << R"(,"ranks":[)";
    for (int i = 0; i < d.rank_count; ++i) {
        const auto& r = d.ranks[i];
        if (i != 0)
            o << ',';
        o << R"({"routed":)" << r.routed << R"(,"admitted":)" << r.admitted
          << R"(,"queue_wait_ns":)" << r.queue_wait_ns << R"(,"cache_hits":)" << r.cache_hits
          << R"(,"cache_misses":)" << r.cache_misses << R"(,"matched_rows":)" << r.matched_rows
          << R"(,"replay_rows":)" << r.replay_rows << R"(,"fresh_rows":)" << r.fresh_rows
          << R"(,"verify_rows":)" << r.verify_rows << R"(,"draft_rows":)" << r.draft_rows
          << R"(,"accepted_draft_rows":)" << r.accepted_draft_rows << R"(,"evictions":)"
          << r.evictions << R"(,"dummy_waves":)" << r.dummy_waves << R"(,"dummy_wave_ns":)"
          << r.dummy_wave_ns << R"(,"cancelled_waiters":)" << r.cancelled_waiters
          << R"(,"cancelled_active":)" << r.cancelled_active << R"(,"queue_rejections":)"
          << r.queue_rejections << R"(,"capacity_rejections":)" << r.capacity_rejections
          << R"(,"active":)" << r.active << R"(,"waiting":)" << r.waiting << R"(,"resident_pages":)"
          << r.resident_pages << R"(,"pinned_pages":)" << r.pinned_pages
          << R"(,"max_active_observed":)" << r.max_active_observed
          << R"(,"max_target_rows_observed":)" << r.max_target_rows_observed << '}';
    }
    o << "]}";
}
constexpr auto trace_cache = [](const PrefixCacheStats& s) {
    std::cerr << "prefix cache entries=" << s.entries << " pages=" << s.pages
              << " device_bytes=" << s.device_bytes << " hits=" << s.hits
              << " cached_tokens=" << s.cached_tokens << " prefill_tokens=" << s.prefill_tokens
              << " stores=" << s.stores << " evictions=" << s.evictions << '\n';
};
void trace_active_step(const BatchTrace::Steps& steps, const EngineStepStats& s,
                       BatchTrace::Limits lim) {
    std::cerr << "batch prefill_rows=";
    for (int i = 0; i < std::max(lim.max_active, kMaxMtpLanes); ++i)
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
    emit("graph_slots", s.graph_slots);
    emit("verification_graph_slots", s.verification_graph_slots);
    emit("sampling_workspace_bytes", s.sampling_workspace_bytes);
    emit("constraint_workspace_bytes", s.constraint_workspace_bytes);
    if (lim.mtp_steps == 0) {
        std::cerr << "batch peak_request_bytes=" << s.peak_request_bytes << '\n';
        return;
    }
    std::cerr << "batch verify lanes=" << s.verification_lanes << " rows=" << s.verification_rows
              << " peak_request_bytes=" << s.peak_request_bytes << '\n';
    for (int i = 0; i < kMaxLanes; ++i)
        if (const auto& st = steps[i]; st.mtp_verified_rows != 0 || st.mtp_boundary)
            std::cerr << "batch mtp slot=" << i << " drafted=" << st.mtp_drafted_tokens
                      << " accepted=" << st.mtp_accepted_tokens
                      << " verified=" << st.mtp_verified_rows
                      << " replayed=" << st.mtp_replayed_rows
                      << " boundary=" << static_cast<int>(st.mtp_boundary) << '\n';
}
}
SamplingError::SamplingError() : std::runtime_error("Model sampling failed") {
}
ConstraintError::ConstraintError() : std::runtime_error("Model constraint failed") {
}
CapacityError::CapacityError(const char* message, bool retryable)
    : std::runtime_error(message), retryable_(retryable) {
}
bool CapacityError::retryable() const noexcept {
    return retryable_;
}
bool RequestOptions::samples() const noexcept {
    return temperature > 0.0;
}
bool RequestOptions::has_output_penalties() const noexcept {
    return frequency_penalty != 0.0 || presence_penalty != 0.0 || repetition_penalty != 1.0;
}
bool RequestOptions::requires_target_only() const noexcept {
    return has_output_penalties() || !logit_bias.empty() || score_prompt ||
           static_cast<bool>(label_token_ids);
}
std::size_t EnginePrompt::prompt_tokens() const noexcept {
    return media != nullptr && expanded_tokens != 0 ? expanded_tokens : prompt.size();
}
int32_t finish_to_abi(std::optional<FinishReason> reason) noexcept {
    if (!reason)
        return SGLANG_MODEL_FINISH_NONE_V2;
    return SGLANG_MODEL_FINISH_LENGTH_V2 + static_cast<int32_t>(*reason);
}
bool emit_step(const EngineStep& step, EngineResult& res) {
    if (step.prompt_logprobs)
        res.prompt_logprobs = step.prompt_logprobs;
    if (step.label_logprobs)
        res.label_logprobs = step.label_logprobs;
    if (!step.token)
        return true;
    res.mtp_rounds += static_cast<std::size_t>(step.mtp_drafted_tokens != 0);
    res.mtp_drafted_tokens += step.mtp_drafted_tokens;
    const auto push_tok = [&](int tok, const auto& lp, bool acc) {
        res.output_token_ids.push_back(tok);
        res.mtp_accepted_tokens += static_cast<std::size_t>(acc);
        if (lp)
            res.generated_logprobs.push_back(lp);
    };
    push_tok(*step.token, step.generated_logprobs, step.mtp_accepted_tokens > 0);
    for (int i = 0; i < step.extra_token_count; ++i)
        push_tok(step.extra_tokens[i], step.extra_generated_logprobs[i],
                 i + 1 < step.mtp_accepted_tokens);
    return true;
}
void check_model_status(int32_t st, const SglangErrorV1& e) {
    if (st == SGLANG_MODEL_V2_OK)
        return;
    const char* msg = e.message[0] != '\0' ? e.message : "Model operation failed";
    if (st == SGLANG_MODEL_V2_INVALID)
        throw std::invalid_argument(msg);
    if (st == SGLANG_MODEL_V2_CAPACITY || st == SGLANG_MODEL_V2_RETRY)
        throw CapacityError(msg, st == SGLANG_MODEL_V2_RETRY);
    if (st == SGLANG_MODEL_V2_CONSTRAINT_FAILED)
        throw ConstraintError();
    if (st == SGLANG_MODEL_V2_SAMPLING_FAILED)
        throw SamplingError();
    throw std::runtime_error(msg);
}
ModelBackendInfo read_model_backend(ModelProvider prov) {
    const auto text = query_model_json(prov, nullptr, "backend");
    const auto v = json::parse(text);
    const auto* o = v.object();
    if (o == nullptr)
        return {};
    return {
        j_int(*o, "dp_size", 1),
        j_int(*o, "tp_size", 1),
        j_int(*o, "pp_size", 1),
        j_int(*o, "ep_size", 1),
        std::string(json::get_string(*o, "cache_identity").value_or("")),
    };
}
std::string read_model_tp_ar_json(ModelProvider prov, int tp_size) {
    if (tp_size <= 1)
        return R"({"present":false})";
    return query_model_json(prov, nullptr, "tp_ar_counters");
}
std::string format_config_json(const EngineConfig& cfg, std::string_view lmcache_json) {
    std::ostringstream o;
    const std::string_view lm =
        lmcache_json.empty() ? std::string_view(cfg.lmcache_json) : lmcache_json;
    o << R"({"max_active":)" << cfg.max_active << R"(,"max_num_batched_tokens":)"
      << cfg.max_num_batched_tokens << R"(,"mtp_steps":)" << cfg.mtp_steps << R"(,"trace_batches":)"
      << (cfg.trace_batches != 0 ? "true" : "false") << R"(,"eager":)"
      << (cfg.eager != 0 ? "true" : "false") << R"(,"prefix_gqa_pages":)" << cfg.prefix_gqa_pages
      << R"(,"prefix_gdn_slots":)" << cfg.prefix_gdn_slots << R"(,"prefix_cache_enabled":)"
      << (cfg.prefix_cache_enabled != 0 ? "true" : "false") << R"(,"dp_size":)" << cfg.dp_size
      << R"(,"tp_size":)" << cfg.tp_size << R"(,"pp_size":)" << cfg.pp_size << R"(,"ep_size":)"
      << cfg.ep_size;
    if (!lm.empty())
        o << R"(,"lmcache":)" << lm;
    o << '}';
    return o.str();
}
std::string format_state_json(const EngineRuntimeState& st) {
    std::string fm;
    json::append_quoted(fm, st.failure_message);
    std::ostringstream o;
    o << R"({"ready":)" << (st.ready ? "true" : "false") << R"(,"running_requests":)"
      << st.running_requests << R"(,"generation_tokens":)" << st.generation_tokens
      << R"(,"failure_message":)" << fm << '}';
    return o.str();
}
std::string format_dep_prefill_json(const EngineRuntimeState& st) {
    std::string out = "[";
    for (int r = 0; r < st.dep_rank_count; ++r) {
        if (r != 0)
            out += ',';
        out += std::to_string(st.dep_pending_prefill_rows[r]);
    }
    out += ']';
    return out;
}
std::string format_metrics_json(const EngineMetrics& m) {
    std::ostringstream o;
    o << R"({"cache":)";
    write_cache_json(o, m.cache);
    o << R"(,"prompt_tokens":)" << m.prompt_tokens << R"(,"generation_tokens":)"
      << m.generation_tokens << R"(,"prefill_requests":)" << m.prefill_requests << R"(,"tp_ar":)"
      << (m.tp_ar_json.empty() ? R"({"present":false})" : m.tp_ar_json)
      << R"(,"resident_admission_retries":)" << m.resident_admission_retries
      << R"(,"mailbox_grace_timeouts":)" << m.mailbox_grace_timeouts
      << R"(,"admission_waiting_for_capacity":)" << m.admission_waiting_for_capacity
      << R"(,"dep":)";
    if (m.dep)
        write_dep_json(o, *m.dep, m.dep_all_ranks_active_waves);
    else
        o << "null";
    if (!m.lmcache_json.empty())
        o << R"(,"lmcache":)" << m.lmcache_json;
    o << '}';
    return o.str();
}
std::string format_profile_json(const EngineProfile& p) {
    std::string qname;
    json::append_quoted(qname, p.name);
    std::ostringstream o;
    o << R"({"name":)" << qname << R"(,"steps":[)";
    for (std::size_t i = 0; i < p.steps.size(); ++i) {
        const auto& s = p.steps[i];
        if (i != 0)
            o << ',';
        o << R"({"elapsed_ns":)" << s.elapsed_ns << R"(,"width":)" << s.width
          << R"(,"prefill_rows":)" << s.prefill_rows << R"(,"decode_lanes":)" << s.decode_lanes
          << R"(,"graph_slots":)" << s.graph_slots << R"(,"verification_graph_slots":)"
          << s.verification_graph_slots << '}';
    }
    o << "]}";
    return o.str();
}
ModelSession::ModelSession(ModelProvider prov, const ModelSessionOptions& o) : prov_(prov) {
    SglangModelSessionOptionsV2 in{
        SGLANG_MODEL_KIND_STANDARD,
        static_cast<int32_t>(o.cuda_graphs),
        o.max_active,
        o.max_num_batched_tokens,
        static_cast<int32_t>(o.tp_verification_graphs),
        static_cast<int32_t>(o.resident_prefix_cache),
        o.prefix_gqa_pages,
        o.prefix_gdn_slots,
        0,
        0,
        0,
    };
    mcall(
        [&](SglangErrorV1* e) { return prov_.api->session_create(prov_.ctx, &in, &session_, e); });
    if (session_ == nullptr)
        throw std::runtime_error("Model provider returned no session");
}
ModelSession::~ModelSession() {
    if (session_ != nullptr)
        prov_.api->session_destroy(session_);
}
int ModelSession::admit(int slot, std::vector<int>&& prompt, const RequestOptions& o,
                        const SglangConstraintHandleV2* c, const SglangModelMediaV2* m) {
    auto& cb = cb_.at(slot);
    cb = {&o};
    const ReqView in(prompt, c, m, cb);
    int32_t cached = 0;
    mcall([&](SglangErrorV1* e) {
        return prov_.api->admit(session_, 0, slot, &in.value, nullptr, &cached, e);
    });
    const auto consumed = std::move(prompt);
    return static_cast<void>(consumed), cached;
}
void ModelSession::cancel(int slot) {
    mcall([&](SglangErrorV1* e) { return prov_.api->cancel(session_, 0, slot, e); });
}
ModelSession::Steps ModelSession::advance_chunked(const Selection& sel, std::span<const int> order,
                                                  EngineStepStats* st) {
    std::array<int32_t, kMaxLanes> lanes{};
    std::size_t n = 0;
    for (const int s : order)
        if (s >= 0 && s < kMaxLanes && sel[s])
            lanes[n++] = s;
    const SglangModelAdvancePlanV2 plan{
        lanes.data(),
        n,
        nullptr,
        0,
        st != nullptr ? SGLANG_MODEL_ADVANCE_COLLECT_STATS : SGLANG_MODEL_ADVANCE_NONE,
    };
    Steps steps{};
    const auto cb = +[](void* ctx, const SglangModelStepV2* in) noexcept {
        return trap([&] { read_step(*in, static_cast<Steps*>(ctx)->at(in->lane)); });
    };
    mcall([&](SglangErrorV1* e) { return prov_.api->advance(session_, 0, &plan, cb, &steps, e); });
    if (st != nullptr)
        parse_step_stats(query_model_json(prov_, session_, "step_stats"), *st);
    return steps;
}
bool ModelSession::available() const {
    int64_t val = 0;
    mcall([&](SglangErrorV1* e) {
        return prov_.api->session_control(session_, SGLANG_MODEL_SESS_OP_AVAILABLE, &val, e);
    });
    return val != 0;
}
PrefixCacheStats ModelSession::prefix_cache_stats() const {
    return parse_cache_stats(query_model_json(prov_, session_, "prefix_cache_stats"));
}
void ModelSession::reset_prefix_cache() {
    mcall([&](SglangErrorV1* e) {
        return prov_.api->session_control(session_, SGLANG_MODEL_SESS_OP_RESET_PREFIX_CACHE,
                                          nullptr, e);
    });
}
std::size_t ModelSession::request_device_allocation_bytes() const {
    int64_t val = 0;
    mcall([&](SglangErrorV1* e) {
        return prov_.api->session_control(session_, SGLANG_MODEL_SESS_OP_DEVICE_BYTES, &val, e);
    });
    return static_cast<std::size_t>(val);
}
void ModelSession::release_retired_allocations() {
    mcall([&](SglangErrorV1* e) {
        return prov_.api->session_control(session_, SGLANG_MODEL_SESS_OP_RELEASE_RETIRED, nullptr,
                                          e);
    });
}
BatchTrace::BatchTrace(bool tc, const PrefixCacheStats& c) : trace_cache_(tc), last_cache_(c) {
    if (trace_cache_)
        trace_cache(c);
}
void BatchTrace::failed(std::size_t bytes) {
    std::cerr << "batch width=0 decode=0 request_bytes=" << bytes << '\n', last_bytes_ = 0;
}
void BatchTrace::step(int width, const Steps& steps, const EngineStepStats& s, std::size_t bytes,
                      Limits lim) {
    if (width == 0 && bytes == last_bytes_)
        return;
    std::cerr << "batch width=" << width
              << " decode=" << static_cast<int>(std::ranges::count_if(steps, &EngineStep::decode))
              << " request_bytes=" << bytes << '\n';
    if (width != 0)
        trace_active_step(steps, s, lim);
    last_bytes_ = bytes;
}
void BatchTrace::cache(const PrefixCacheStats& cur, const Steps& steps) {
    if (trace_cache_ &&
        (std::ranges::any_of(steps, [](const auto& s) { return s.finish_reason.has_value(); }) ||
         cur.hits != last_cache_.hits || cur.stores != last_cache_.stores))
        trace_cache(cur), last_cache_ = cur;
}
EngineProfileStep make_profile_step(std::uint64_t elapsed, int width,
                                    const ModelSession::Steps& steps, const EngineStepStats& s) {
    return EngineProfileStep{
        elapsed,
        width,
        std::accumulate(s.prefill_rows.begin(), s.prefill_rows.end(), 0),
        static_cast<int>(std::ranges::count_if(steps, &EngineStep::decode)),
        s.graph_slots,
        s.verification_graph_slots,
    };
}
DepModel::DepModel(ModelProvider prov, DepOptions& o) : prov_(prov) {
    SglangModelSessionOptionsV2 in{
        SGLANG_MODEL_KIND_DEP4, o.cuda_graphs,   o.max_lanes, o.max_target_rows, 0, 0, 0, 0,
        o.page_tokens,          o.page_capacity, o.mtp_steps,
    };
    SglangErrorV1 e{};
    const int32_t st = prov_.api->session_create(prov_.ctx, &in, &session_, &e);
    try {
        check_model_status(st, e);
        if (session_ == nullptr)
            throw std::runtime_error("Model DEP provider returned no session");
        if (in.dep_page_capacity <= 0 || in.dep_page_capacity > SGLANG_MODEL_DEP_MAX_PAGES_V2 ||
            (o.page_capacity != 0 && in.dep_page_capacity != o.page_capacity))
            throw std::runtime_error("Model DEP provider returned an invalid cache capacity");
    } catch (...) {
        if (session_ != nullptr)
            prov_.api->session_destroy(session_);
        throw;
    }
    o.page_capacity = in.dep_page_capacity;
}
DepModel::~DepModel() {
    if (session_ != nullptr)
        prov_.api->session_destroy(session_);
}
void DepModel::admit(int rank, int lane, const EnginePrompt& p, const SglangModelDepAdmitV2& dep) {
    auto& cb = cb_[rank][lane];
    cb = {&p.options};
    const ReqView in(p.prompt, p.constraint, p.media, cb);
    mcall([&](SglangErrorV1* e) {
        return prov_.api->admit(session_, rank, lane, &in.value, &dep, nullptr, e);
    });
}
void DepModel::retire(int rank, int lane) {
    mcall([&](SglangErrorV1* e) { return prov_.api->cancel(session_, rank, lane, e); });
    cb_[rank][lane] = {};
}
namespace {
int dep_step_cb(void* ctx, const SglangModelStepV2* in) noexcept {
    return trap([&] {
        if (in == nullptr || in->rank < 0 || in->rank >= SGLANG_MODEL_DEP_RANKS_V2 ||
            in->lane < 0 || in->lane >= kMaxDepLanes || in->committed_end < 0)
            throw std::runtime_error("Invalid DEP step");
        auto& res = static_cast<DepSteps*>(ctx)->at(in->rank).at(in->lane);
        if (res.committed_end != -1)
            throw std::runtime_error("Duplicate DEP step");
        res.committed_end = in->committed_end;
        res.draft_rows = in->draft_rows;
        read_dep_output(*in, res);
    });
}
}
void DepModel::advance(std::uint64_t seq, const DepPlans& plans, int rank_count, DepSteps& steps) {
    const SglangModelAdvancePlanV2 plan{
        nullptr, 0, plans.data(), static_cast<std::size_t>(rank_count), SGLANG_MODEL_ADVANCE_NONE,
    };
    mcall([&](SglangErrorV1* e) {
        return prov_.api->advance(session_, seq, &plan, dep_step_cb, &steps, e);
    });
}
bool DepModel::has_kv_transfer() const noexcept {
    return session_ != nullptr && prov_.api != nullptr &&
           prov_.api->struct_size >= sizeof(SglangModelV2) &&
           prov_.api->kv_staging_acquire != nullptr && prov_.api->kv_staging_release != nullptr &&
           prov_.api->kv_pages_export_async != nullptr &&
           prov_.api->kv_pages_import_async != nullptr && prov_.api->kv_transfer_wait != nullptr;
}
int32_t DepModel::kv_staging_acquire(int rank, uint32_t page_count, SglangModelKvStagingV2& out,
                                     SglangErrorV1* error) const noexcept {
    if (!has_kv_transfer())
        return SGLANG_MODEL_V2_INVALID;
    return prov_.api->kv_staging_acquire(session_, rank, page_count, &out, error);
}
void DepModel::kv_staging_release(uint64_t handle) const noexcept {
    if (has_kv_transfer())
        prov_.api->kv_staging_release(session_, handle);
}
int32_t DepModel::kv_pages_export_async(int rank, const uint32_t* page_ids, uint32_t page_count,
                                        uint64_t staging_handle,
                                        SglangErrorV1* error) const noexcept {
    if (!has_kv_transfer())
        return SGLANG_MODEL_V2_INVALID;
    return prov_.api->kv_pages_export_async(session_, rank, page_ids, page_count, staging_handle,
                                            error);
}
int32_t DepModel::kv_pages_import_async(int rank, const uint32_t* page_ids, uint32_t page_count,
                                        uint64_t staging_handle,
                                        SglangErrorV1* error) const noexcept {
    if (!has_kv_transfer())
        return SGLANG_MODEL_V2_INVALID;
    return prov_.api->kv_pages_import_async(session_, rank, page_ids, page_count, staging_handle,
                                            error);
}
int32_t DepModel::kv_transfer_wait(uint64_t staging_handle, int64_t timeout_ns, int32_t* ready_out,
                                   SglangErrorV1* error) const noexcept {
    if (!has_kv_transfer())
        return SGLANG_MODEL_V2_INVALID;
    return prov_.api->kv_transfer_wait(session_, staging_handle, timeout_ns, ready_out, error);
}
namespace {
struct MediaCtx {
    int end;
    std::vector<cache::DepMediaSpan> spans;
    std::exception_ptr err;
};
int add_dep_span(void* ctx, const SglangMediaPartV2* part, SglangTokenSpanV2 tokens,
                 const SglangModelDepMediaSpanV2* sp) noexcept {
    (void)part;
    (void)tokens;
    auto& o = *static_cast<MediaCtx*>(ctx);
    const int prev = o.spans.empty() ? 0 : o.spans.back().offset + o.spans.back().length;
    try {
        if (sp == nullptr || sp->offset < prev || sp->offset >= o.end || sp->length <= 0 ||
            sp->length > o.end - sp->offset)
            throw std::invalid_argument("Invalid DEP prepared media span");
        auto& item = o.spans.emplace_back(cache::DepMediaSpan{sp->offset, sp->length, {}});
        return std::ranges::copy(sp->digest, item.digest.begin()), SGLANG_MODEL_V2_OK;
    } catch (...) {
        return o.err = std::current_exception(), SGLANG_MODEL_V2_ERROR;
    }
}
}
void read_dep_media(ModelProvider prov, const EnginePrompt& p, int end,
                    std::vector<cache::DepMediaSpan>& spans, bool& rooted) {
    if (p.media == nullptr)
        return;
    if (p.expanded_tokens != 0 && p.expanded_tokens != p.prompt.size())
        throw std::invalid_argument("Expected expanded DEP prompt tokens with prepared media");
    SglangErrorV1 err{};
    MediaCtx out{end, {}, {}};
    const SglangModelMediaPrepV2 req{
        nullptr, {p.prompt.data(), p.prompt.size()}, nullptr, 0, p.media,
    };
    const int32_t st = prov.api->media_prepare(prov.ctx, SGLANG_MODEL_MEDIA_OP_DEP_SPANS, &req,
                                               add_dep_span, &out, &err);
    if (out.err)
        std::rethrow_exception(out.err);
    check_model_status(st, err);
    if (out.spans.empty())
        throw std::invalid_argument("Model DEP provider returned no prepared media spans");
    spans = std::move(out.spans);
    rooted = true;
}
}
