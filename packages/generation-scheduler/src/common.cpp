#include "sglang/generation_scheduler/detail/common.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <span>
#include <stdexcept>
#include <utility>
namespace sglang::server {
namespace {
constexpr std::array kFin{
    DecoderFinishReason::length,     DecoderFinishReason::stop,    DecoderFinishReason::cancelled,
    DecoderFinishReason::constraint, DecoderFinishReason::aborted,
};
struct StatusMap {
    int ok{};
    int inv{};
    int cap{};
    int ret{};
    int cst{};
    int smp{};
    int unav = -999;
};
void throw_status(int st, const SglangErrorV1& e, const StatusMap& m) {
    if (st == m.ok)
        return;
    if (st == m.inv)
        throw std::invalid_argument(e.message);
    if (st == m.cap || st == m.ret)
        throw DecoderCapacityError(e.message, st == m.ret);
    if (st == m.cst)
        throw DecoderConstraintError();
    if (st == m.smp)
        throw DecoderSamplingError();
    if (st == m.unav)
        throw CacheResetUnavailable(e.message);
    throw std::runtime_error(e.message);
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
ModelOptionView::ModelOptionView(const DecoderOptions& o, const SglangModelConstraintV1* c)
    : stops(o.additional_stop_token_ids.begin(), o.additional_stop_token_ids.end()) {
    if (o.logit_bias) {
        bias.reserve(o.logit_bias->size());
        for (const auto& e : *o.logit_bias)
            bias.push_back({e.token_id, e.bias});
    }
    int32_t pub = 0;
    if (o.publish_prefix_checkpoints) {
        const bool ret =
            o.prompt_retention_end > 0 &&
            o.prompt_retention_end <= static_cast<int32_t>(SGLANG_MODEL_PREFIX_RETENTION_MASK);
        pub = ret ? static_cast<int32_t>(SGLANG_MODEL_PREFIX_RETENTION_TAG |
                                         static_cast<uint32_t>(o.prompt_retention_end))
                  : 1;
    }
    const SglangModelTokensV1 lbl =
        o.label_token_ids
            ? SglangModelTokensV1(o.label_token_ids->data(), o.label_token_ids->size())
            : SglangModelTokensV1{};
    value = SglangModelOptionsV1(
        o.max_new_tokens, o.stop_token_id.value_or(-1), o.top_logits, o.mtp_steps,
        SglangModelTokensV1(stops.data(), stops.size()), static_cast<int32_t>(o.eager),
        o.temperature, o.top_p, o.top_k, o.seed.value_or(0),
        static_cast<int32_t>(o.seed.has_value()), c,
        SglangStringV1(o.prefix_cache_salt.data(), o.prefix_cache_salt.size()), o.min_p,
        o.max_num_batched_tokens, static_cast<int32_t>(o.incremental_kv), o.generated_top_logprobs,
        bias.data(), bias.size(), o.frequency_penalty, o.presence_penalty, o.repetition_penalty,
        o.min_new_tokens, static_cast<int32_t>(o.ignore_eos), static_cast<int32_t>(o.score_prompt),
        o.prompt_logprob_start, lbl, pub);
}
DecoderPrefixCacheStats read_model_cache_stats(const SglangModelCacheStatsV1& v) {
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
decoder::TpArCounters read_model_ar(const SglangModelArV1& in) {
    decoder::TpArCounters out;
    out.ranks = static_cast<int>(in.rank_count), out.mnnvl_built = in.mnnvl_built != 0,
    out.mnnvl_active = in.mnnvl_active != 0, out.per_rank.reserve(in.rank_count),
    out.widths.reserve(in.width_count);
    for (const auto& r : std::span(in.ranks, in.rank_count))
        out.per_rank.emplace_back(
            r.ar_calls_total, r.ar_mnnvl_oneshot_total, r.ar_mnnvl_twoshot_total, r.ar_nccl_total,
            r.ar_fallback_disabled_total, r.ar_fallback_setup_unavailable_total,
            r.ar_fallback_oversize_total, r.ar_fallback_capture_mismatch_total,
            r.ar_fallback_unaligned_total, r.ar_fallback_after_error_total,
            r.ar_vendor_failed_total, r.ar_bytes_payload_total, r.ar_bytes_aggregated_total);
    for (const auto& w : std::span(in.widths, in.width_count))
        out.widths.emplace_back(
            w.width,
            std::vector<std::uint64_t>(w.mnnvl_calls_total, w.mnnvl_calls_total + w.rank_count),
            std::vector<std::uint64_t>(w.nccl_calls_total, w.nccl_calls_total + w.rank_count),
            std::vector<std::uint64_t>(w.bytes_payload_total,
                                       w.bytes_payload_total + w.rank_count));
    return out;
}
std::optional<DecoderFinishReason> read_model_finish(int r) {
    if (r == SGLANG_MODEL_FINISH_NONE)
        return std::nullopt;
    if (r >= SGLANG_MODEL_FINISH_LENGTH && r <= SGLANG_MODEL_FINISH_ABORTED)
        return kFin[static_cast<std::size_t>(r - SGLANG_MODEL_FINISH_LENGTH)];
    throw std::runtime_error("Invalid model finish reason");
}
std::shared_ptr<const DecoderTokenLogprobs>
read_model_logprobs(const SglangModelTokenLogprobsV1* p) {
    if (p == nullptr)
        return nullptr;
    auto r = std::make_shared<DecoderTokenLogprobs>();
    r->selected = {p->selected.token_id, p->selected.value},
    r->alternatives.reserve(p->alternative_count);
    for (const auto& a : std::span(p->alternatives, p->alternative_count))
        r->alternatives.push_back({a.token_id, a.value});
    return r;
}
void read_model_step(const SglangModelStepV1& in, DecoderBatchStep& out) {
    if (in.extra_tokens.size > decoder_batch_max_mtp_steps)
        throw std::runtime_error("Model returned too many output tokens");
    if (in.token >= 0)
        out.token = in.token;
    out.finish_reason = read_model_finish(in.finish_reason), out.decode = in.decode != 0,
    out.mtp_drafted_tokens = in.mtp_drafted_tokens,
    out.mtp_accepted_tokens = in.mtp_accepted_tokens, out.mtp_replayed_rows = in.mtp_replayed_rows,
    out.mtp_boundary = in.mtp_boundary != 0,
    out.extra_token_count = static_cast<int>(in.extra_tokens.size),
    out.sampling_failed = in.sampling_failed != 0,
    out.constraint_failed = in.constraint_failed != 0, out.mtp_verified_rows = in.mtp_verified_rows,
    out.generated_logprobs = read_model_logprobs(in.generated_logprobs);
    if (in.extra_tokens.size != 0)
        std::ranges::copy(std::span(in.extra_tokens.data, in.extra_tokens.size),
                          out.extra_tokens.begin()),
            out.extra_token = out.extra_tokens.front();
    if (in.extra_generated_logprobs != nullptr)
        for (std::size_t i = 0; i < in.extra_tokens.size; ++i)
            out.extra_generated_logprobs[i] = read_model_logprobs(in.extra_generated_logprobs[i]);
    if (in.prompt_logprobs != nullptr) {
        auto p = std::make_shared<DecoderPromptLogprobs>();
        p->reserve(in.prompt_logprob_count);
        for (const auto* s : std::span(in.prompt_logprobs, in.prompt_logprob_count))
            p->push_back(read_model_logprobs(s));
        out.prompt_logprobs = std::move(p);
    }
    if (in.label_logprobs != nullptr)
        out.label_logprobs = std::make_shared<const std::vector<double>>(
            in.label_logprobs, in.label_logprobs + in.label_logprob_count);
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
    throw_status(st, e,
                 {
                     SGLANG_MODEL_OK,
                     SGLANG_MODEL_INVALID,
                     SGLANG_MODEL_CAPACITY,
                     SGLANG_MODEL_RETRY,
                     SGLANG_MODEL_CONSTRAINT_FAILED,
                     SGLANG_MODEL_SAMPLING_FAILED,
                 });
}
void check_scheduler_status(int st, const SglangErrorV1& e) {
    throw_status(st, e,
                 {
                     SGLANG_SCHEDULER_OK,
                     SGLANG_SCHEDULER_INVALID,
                     SGLANG_SCHEDULER_CAPACITY,
                     SGLANG_SCHEDULER_RETRY,
                     SGLANG_SCHEDULER_CONSTRAINT_FAILED,
                     SGLANG_SCHEDULER_SAMPLING_FAILED,
                     SGLANG_SCHEDULER_CACHE_UNAVAILABLE,
                 });
}
void set_batch_error(SglangErrorV1* e, std::string_view msg) noexcept {
    if (e == nullptr)
        return;
    const auto n = std::min(msg.size(), sizeof(e->message) - 1);
    std::memcpy(e->message, msg.data(), n), e->message[n] = '\0';
}
int batch_exception(std::exception_ptr fail, SglangErrorV1* e) noexcept {
    auto const ret = [&](const std::exception& ex, int code) {
        return set_batch_error(e, ex.what()), code;
    };
    try {
        std::rethrow_exception(std::move(fail));
    } catch (const DecoderCapacityError& ex) {
        return ret(ex, ex.retryable() ? SGLANG_SCHEDULER_RETRY : SGLANG_SCHEDULER_CAPACITY);
    } catch (const DecoderConstraintError& ex) {
        return ret(ex, SGLANG_SCHEDULER_CONSTRAINT_FAILED);
    } catch (const DecoderSamplingError& ex) {
        return ret(ex, SGLANG_SCHEDULER_SAMPLING_FAILED);
    } catch (const CacheResetUnavailable& ex) {
        return ret(ex, SGLANG_SCHEDULER_CACHE_UNAVAILABLE);
    } catch (const std::invalid_argument& ex) {
        return ret(ex, SGLANG_SCHEDULER_INVALID);
    } catch (const std::exception& ex) {
        return ret(ex, SGLANG_SCHEDULER_ERROR);
    } catch (...) {
        return set_batch_error(e, "Unknown generation scheduler failure"), SGLANG_SCHEDULER_ERROR;
    }
}
std::uint64_t clock_ns(std::chrono::steady_clock::time_point t) {
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch());
    return static_cast<std::uint64_t>(std::max(ns.count(), std::int64_t{0}));
}
std::chrono::steady_clock::time_point time_from_ns(std::uint64_t ns) {
    using D = std::chrono::nanoseconds;
    return std::chrono::steady_clock::time_point(
        D(std::min(ns, static_cast<std::uint64_t>(D::max().count()))));
}
}
