#include "sglang/serving_http/engine_client.h"
#include "sglang/json.h"
#include <algorithm>
#include <array>
#include <charconv>
#include <condition_variable>
#include <mutex>
#include <span>
#include <stdexcept>
#include <utility>

namespace sglang::serving_http {
namespace {

using Str = std::string;
using Sv = std::string_view;
using Sz = std::size_t;
using U64 = std::uint64_t;
using I32 = std::int32_t;
using JObj = json::Object;

int sink_append(void* ctx, SglangStringV1 data) noexcept {
    try {
        if (data.size != 0 && data.data != nullptr)
            static_cast<Str*>(ctx)->append(data.data, data.size);
        return 0;
    } catch (...) {
        return 1;
    }
}

void throw_engine_status(I32 st, Sv msg) {
    if (st == SGLANG_MODEL_V2_OK)
        return;
    const Str m(msg.empty() ? Sv("Engine operation failed") : msg);
    if (st == SGLANG_MODEL_V2_INVALID)
        throw std::invalid_argument(m);
    if (st == SGLANG_MODEL_V2_LENGTH)
        throw std::length_error(m);
    if (st == SGLANG_MODEL_V2_CAPACITY || st == SGLANG_MODEL_V2_RETRY)
        throw DecoderCapacityError(m.c_str(), st == SGLANG_MODEL_V2_RETRY);
    if (st == SGLANG_MODEL_V2_CONSTRAINT_FAILED)
        throw DecoderConstraintError();
    if (st == SGLANG_MODEL_V2_SAMPLING_FAILED)
        throw DecoderSamplingError();
    throw std::runtime_error(m);
}

void check_engine_err(I32 st, const SglangErrorV1& e) {
    throw_engine_status(st, e.message[0] != '\0' ? Sv(e.message) : Sv{});
}

I32 j_i32(const JObj& o, Sv k, I32 def = 0) {
    const auto* v = json::get(o, k);
    if (v == nullptr || v->is_null())
        return def;
    if (const auto b = v->boolean())
        return *b ? 1 : 0;
    if (const auto i = v->signed_integer())
        return static_cast<I32>(*i);
    if (const auto u = v->unsigned_integer())
        return static_cast<I32>(*u);
    return def;
}

U64 j_u64(const JObj& o, Sv k, U64 def = 0) {
    const auto* v = json::get(o, k);
    if (v == nullptr || v->is_null())
        return def;
    if (const auto u = v->unsigned_integer())
        return *u;
    if (const auto i = v->signed_integer(); i && *i >= 0)
        return static_cast<U64>(*i);
    return def;
}

bool j_bool(const JObj& o, Sv k, bool def = false) {
    const auto* v = json::get(o, k);
    if (v == nullptr || v->is_null())
        return def;
    if (const auto b = v->boolean())
        return *b;
    if (const auto i = v->signed_integer())
        return *i != 0;
    if (const auto u = v->unsigned_integer())
        return *u != 0;
    return def;
}

std::vector<U64> j_u64_vec(const JObj& o, Sv k) {
    std::vector<U64> out;
    const auto* v = json::get(o, k);
    const auto* arr = v != nullptr ? v->array() : nullptr;
    if (arr == nullptr)
        return out;
    out.reserve(arr->size());
    for (const auto& item : *arr) {
        if (const auto u = item.unsigned_integer())
            out.push_back(*u);
        else if (const auto i = item.signed_integer(); i && *i >= 0)
            out.push_back(static_cast<U64>(*i));
        else
            out.push_back(0);
    }
    return out;
}

void append_json_scalar(const json::Value& v, Str& out) {
    if (v.is_null()) {
        out += "null";
    } else if (const auto b = v.boolean()) {
        out += *b ? "true" : "false";
    } else if (const auto u = v.unsigned_integer()) {
        out += std::to_string(*u);
    } else if (const auto i = v.signed_integer()) {
        out += std::to_string(*i);
    } else if (const auto d = v.number()) {
        std::array<char, 64> buf{};
        const auto [p, ec] = std::to_chars(buf.data(), buf.data() + buf.size(), *d);
        out += ec == std::errc{} ? Sv(buf.data(), static_cast<Sz>(p - buf.data())) : Sv("0");
    } else if (const auto s = v.string()) {
        json::append_quoted(out, *s);
    }
}

void append_json_value(const json::Value& root, Str& out) {
    struct Item {
        const json::Value* val = nullptr;
        Sv key;
        char delim = '\0';
        bool has_key = false;
    };
    std::vector<Item> stk;
    stk.push_back({&root, {}, '\0', false});
    while (!stk.empty()) {
        const Item cur = stk.back();
        stk.pop_back();
        if (cur.delim != '\0') {
            out += cur.delim;
            continue;
        }
        if (cur.has_key) {
            json::append_quoted(out, cur.key);
            out += ':';
        }
        if (const auto* arr = cur.val->array()) {
            out += '[';
            stk.push_back({nullptr, {}, ']', false});
            for (Sz idx = arr->size(); idx-- > 0;) {
                stk.push_back({&(*arr)[idx], {}, '\0', false});
                if (idx != 0)
                    stk.push_back({nullptr, {}, ',', false});
            }
        } else if (const auto* obj = cur.val->object()) {
            out += '{';
            stk.push_back({nullptr, {}, '}', false});
            Sz rem = obj->size();
            for (auto it = obj->rbegin(); it != obj->rend(); ++it, --rem) {
                stk.push_back({&it->second, it->first, '\0', true});
                if (rem > 1)
                    stk.push_back({nullptr, {}, ',', false});
            }
        } else {
            append_json_scalar(*cur.val, out);
        }
    }
}

LmcacheMetrics parse_lmcache_metrics(const json::Value& v) {
    LmcacheMetrics l{};
    const auto* o = v.object();
    if (o == nullptr)
        return l;
    l.enabled = j_bool(*o, "enabled", false);
    l.ready = j_bool(*o, "ready", false);
    l.disk_capacity_bytes = j_u64(*o, "disk_capacity_bytes");
    l.staging_capacity_bytes = j_u64(*o, "staging_capacity_bytes");
    l.directory_entries = j_u64(*o, "directory_entries");
    l.offload_pages = j_u64(*o, "lmcache_offload_pages");
    l.offload_skipped = j_u64(*o, "lmcache_offload_skipped");
    l.load_hit_pages = j_u64(*o, "lmcache_load_hit_pages");
    l.load_miss_pages = j_u64(*o, "lmcache_load_miss_pages");
    l.load_errors = j_u64(*o, "lmcache_load_errors");
    l.staging_active = j_i32(*o, "lmcache_staging_active");
    append_json_value(v, l.raw_json);
    return l;
}

SchedulerConfig parse_config(Sv raw) {
    const auto root = json::parse(raw);
    const auto* o = root.object();
    if (o == nullptr)
        throw std::runtime_error("Engine returned invalid config JSON");
    SchedulerConfig c{};
    c.max_active = j_i32(*o, "max_active", 8);
    c.max_num_batched_tokens = j_i32(*o, "max_num_batched_tokens", 32768);
    c.mtp_steps = j_i32(*o, "mtp_steps", 0);
    c.trace_batches = j_i32(*o, "trace_batches", 0);
    c.eager = j_i32(*o, "eager", 0);
    c.prefix_gqa_pages = j_i32(*o, "prefix_gqa_pages", 0);
    c.prefix_gdn_slots = j_i32(*o, "prefix_gdn_slots", 0);
    c.prefix_cache_enabled = j_i32(*o, "prefix_cache_enabled", 0);
    c.dp_size = j_i32(*o, "dp_size", 1);
    c.tp_size = j_i32(*o, "tp_size", 1);
    c.pp_size = j_i32(*o, "pp_size", 1);
    c.ep_size = j_i32(*o, "ep_size", 1);
    if (const auto* lm = json::get(*o, "lmcache"); lm != nullptr && lm->object() != nullptr) {
        Str raw_lm;
        append_json_value(*lm, raw_lm);
        c.lmcache_json = std::move(raw_lm);
    }
    return c;
}

PrefixCacheStats parse_cache_stats(const JObj& o) {
    PrefixCacheStats c{};
    c.device_bytes = static_cast<Sz>(j_u64(o, "device_bytes"));
    c.entries = j_i32(o, "entries");
    c.pages = j_i32(o, "pages");
    c.hits = j_u64(o, "hits");
    c.cached_tokens = j_u64(o, "cached_tokens");
    c.prefill_tokens = j_u64(o, "prefill_tokens");
    c.stores = j_u64(o, "stores");
    c.evictions = j_u64(o, "evictions");
    c.draft_device_bytes = static_cast<Sz>(j_u64(o, "draft_device_bytes"));
    c.draft_cached_rows = j_u64(o, "draft_cached_rows");
    c.draft_prefill_rows = j_u64(o, "draft_prefill_rows");
    c.draft_misses = j_u64(o, "draft_misses");
    c.gqa_restored_tokens = j_u64(o, "gqa_restored_tokens");
    c.gqa_read_only_tokens = j_u64(o, "gqa_read_only_tokens");
    c.gqa_computed_tokens = j_u64(o, "gqa_computed_tokens");
    c.gqa_matched_tokens = j_u64(o, "gqa_matched_tokens");
    c.gdn_matched_tokens = j_u64(o, "gdn_matched_tokens");
    c.prefill_checkpoints_planned = j_u64(o, "prefill_checkpoints_planned");
    c.prefill_checkpoints_resident = j_u64(o, "prefill_checkpoints_resident");
    c.prefill_checkpoints_published = j_u64(o, "prefill_checkpoints_published");
    c.prefill_checkpoints_declined = j_u64(o, "prefill_checkpoints_declined");
    c.pending_release_bytes = static_cast<Sz>(j_u64(o, "pending_release_bytes"));
    c.failed_release_bytes = static_cast<Sz>(j_u64(o, "failed_release_bytes"));
    c.gqa_page_capacity = j_i32(o, "gqa_page_capacity");
    c.gdn_slot_capacity = j_i32(o, "gdn_slot_capacity");
    c.draft_pages = j_i32(o, "draft_pages");
    c.gqa_resident_hits = j_u64(o, "gqa_resident_hits");
    c.gqa_resident_tokens = j_u64(o, "gqa_resident_tokens");
    c.gdn_resident_hits = j_u64(o, "gdn_resident_hits");
    c.gdn_resident_tokens = j_u64(o, "gdn_resident_tokens");
    return c;
}

void parse_tp_ar(const JObj& o, BatchMetrics& m) {
    m.tp_ar_present = j_bool(o, "present", false);
    if (!m.tp_ar_present)
        return;
    m.tp_ar.mnnvl_built = j_bool(o, "mnnvl_built");
    m.tp_ar.mnnvl_active = j_bool(o, "mnnvl_active");
    if (const auto* pr = json::get(o, "per_rank"); pr != nullptr && pr->array() != nullptr) {
        for (const auto& item : *pr->array()) {
            const auto* ro = item.object();
            if (ro == nullptr)
                continue;
            TpArRankCounters r{};
            r.ar_calls_total = j_u64(*ro, "ar_calls_total");
            r.ar_mnnvl_oneshot_total = j_u64(*ro, "ar_mnnvl_oneshot_total");
            r.ar_mnnvl_twoshot_total = j_u64(*ro, "ar_mnnvl_twoshot_total");
            r.ar_nccl_total = j_u64(*ro, "ar_nccl_total");
            r.ar_fallback_disabled_total = j_u64(*ro, "ar_fallback_disabled_total");
            r.ar_fallback_setup_unavailable_total =
                j_u64(*ro, "ar_fallback_setup_unavailable_total");
            r.ar_fallback_oversize_total = j_u64(*ro, "ar_fallback_oversize_total");
            r.ar_fallback_capture_mismatch_total = j_u64(*ro, "ar_fallback_capture_mismatch_total");
            r.ar_fallback_unaligned_total = j_u64(*ro, "ar_fallback_unaligned_total");
            r.ar_fallback_after_error_total = j_u64(*ro, "ar_fallback_after_error_total");
            r.ar_vendor_failed_total = j_u64(*ro, "ar_vendor_failed_total");
            r.ar_bytes_payload_total = j_u64(*ro, "ar_bytes_payload_total");
            r.ar_bytes_aggregated_total = j_u64(*ro, "ar_bytes_aggregated_total");
            m.tp_ar.per_rank.push_back(r);
        }
        m.tp_ar.ranks = static_cast<int>(m.tp_ar.per_rank.size());
    }
    if (const auto* ws = json::get(o, "widths"); ws != nullptr && ws->array() != nullptr) {
        for (const auto& item : *ws->array()) {
            const auto* wo = item.object();
            if (wo == nullptr)
                continue;
            m.tp_ar.widths.push_back({
                j_u64(*wo, "width"),
                j_u64_vec(*wo, "mnnvl_calls_total"),
                j_u64_vec(*wo, "nccl_calls_total"),
                j_u64_vec(*wo, "bytes_payload_total"),
            });
        }
    }
}

void parse_dep_metrics(const JObj& o, BatchMetrics& m) {
    DepMetrics d{};
    d.rank_count = std::clamp(j_i32(o, "rank_count"), 0, 4);
    d.max_active_per_rank = j_i32(o, "max_active_per_rank");
    d.max_target_rows_per_rank = j_i32(o, "max_target_rows_per_rank");
    d.rewind_rows = j_i32(o, "rewind_rows");
    d.page_tokens = j_i32(o, "page_tokens");
    d.page_bytes = j_i32(o, "page_bytes");
    d.page_capacity_per_rank = j_i32(o, "page_capacity_per_rank");
    d.max_waiting_per_rank = j_i32(o, "max_waiting_per_rank");
    d.cache_epoch = j_u64(o, "cache_epoch");
    d.waves = j_u64(o, "waves");
    if (const auto* aw = json::get(o, "all_ranks_active_waves"); aw != nullptr && !aw->is_null())
        m.dep_all_ranks_active_waves = j_u64(o, "all_ranks_active_waves");
    if (const auto* rs = json::get(o, "ranks"); rs != nullptr && rs->array() != nullptr) {
        const auto& arr = *rs->array();
        const Sz cnt = std::min<Sz>(arr.size(), 4);
        for (Sz i = 0; i < cnt; ++i) {
            const auto* ro = arr[i].object();
            if (ro == nullptr)
                continue;
            auto& rk = d.ranks[i];
            rk.routed = j_u64(*ro, "routed");
            rk.admitted = j_u64(*ro, "admitted");
            rk.queue_wait_ns = j_u64(*ro, "queue_wait_ns");
            rk.cache_hits = j_u64(*ro, "cache_hits");
            rk.cache_misses = j_u64(*ro, "cache_misses");
            rk.matched_rows = j_u64(*ro, "matched_rows");
            rk.replay_rows = j_u64(*ro, "replay_rows");
            rk.fresh_rows = j_u64(*ro, "fresh_rows");
            rk.verify_rows = j_u64(*ro, "verify_rows");
            rk.draft_rows = j_u64(*ro, "draft_rows");
            rk.accepted_draft_rows = j_u64(*ro, "accepted_draft_rows");
            rk.evictions = j_u64(*ro, "evictions");
            rk.dummy_waves = j_u64(*ro, "dummy_waves");
            rk.dummy_wave_ns = j_u64(*ro, "dummy_wave_ns");
            rk.cancelled_waiters = j_u64(*ro, "cancelled_waiters");
            rk.cancelled_active = j_u64(*ro, "cancelled_active");
            rk.queue_rejections = j_u64(*ro, "queue_rejections");
            rk.capacity_rejections = j_u64(*ro, "capacity_rejections");
            rk.active = j_i32(*ro, "active");
            rk.waiting = j_i32(*ro, "waiting");
            rk.resident_pages = j_i32(*ro, "resident_pages");
            rk.pinned_pages = j_i32(*ro, "pinned_pages");
            rk.max_active_observed = j_i32(*ro, "max_active_observed");
            rk.max_target_rows_observed = j_i32(*ro, "max_target_rows_observed");
        }
    }
    m.dep = d;
}

std::shared_ptr<const DecoderTokenLogprobs> convert_lp(const SglangModelTokenLogprobsV2* p) {
    if (p == nullptr)
        return nullptr;
    auto out = std::make_shared<DecoderTokenLogprobs>();
    out->selected = {p->selected.token_id, p->selected.value};
    out->alternatives.reserve(p->alternative_count);
    for (const auto& a : std::span(p->alternatives, p->alternative_count))
        out->alternatives.push_back({a.token_id, a.value});
    return out;
}

DecoderFinishReason map_finish(I32 r) {
    switch (r) {
    case SGLANG_MODEL_FINISH_LENGTH_V2:
        return DecoderFinishReason::length;
    case SGLANG_MODEL_FINISH_STOP_V2:
        return DecoderFinishReason::stop;
    case SGLANG_MODEL_FINISH_CANCELLED_V2:
        return DecoderFinishReason::cancelled;
    case SGLANG_MODEL_FINISH_CONSTRAINT_V2:
        return DecoderFinishReason::constraint;
    case SGLANG_MODEL_FINISH_ABORTED_V2:
        return DecoderFinishReason::aborted;
    default:
        return DecoderFinishReason::length;
    }
}

struct ItemPrepared {
    std::vector<I32> stops;
    std::vector<SglangModelLogitBiasV2> bias;
    mutable TextStopMatch matcher;
    mutable std::optional<Sz> matched_stop;
    std::function<int(const int*, int, bool)> simple_stop;
    SglangModelRequestV2 req{};
};

I32 item_text_stop_cb(const void* ctx, SglangTokenSpanV2 tokens, I32 terminal) noexcept {
    try {
        const auto& item = *static_cast<const ItemPrepared*>(ctx);
        if (item.matcher)
            return item.matcher(tokens.data, static_cast<int>(tokens.size), terminal != 0,
                                item.matched_stop);
        if (item.simple_stop)
            return item.simple_stop(tokens.data, static_cast<int>(tokens.size), terminal != 0);
        return 0;
    } catch (...) {
        return -1;
    }
}

void build_model_request(const BatchPrompt& bp, ItemPrepared& dst) {
    const auto& o = bp.options;
    dst.stops.assign(o.additional_stop_token_ids.begin(), o.additional_stop_token_ids.end());
    if (o.logit_bias) {
        dst.bias.reserve(o.logit_bias->size());
        for (const auto& b : *o.logit_bias)
            dst.bias.push_back({b.token_id, b.bias});
    }
    if (bp.native_text_stop)
        dst.matcher = bp.native_text_stop();
    else if (bp.text_stops != nullptr)
        dst.matcher = make_native_text_stop(bp.text_stops)();
    else if (o.text_stop)
        dst.simple_stop = o.text_stop;
    std::uint32_t flags = SGLANG_MODEL_REQ_FLAG_NONE;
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
    auto& r = dst.req;
    r = {};
    r.prompt = {bp.prompt.data(), bp.prompt.size()};
    r.max_new_tokens = o.max_new_tokens;
    r.min_new_tokens = o.min_new_tokens;
    r.stop_token_id = o.stop_token_id.value_or(-1);
    r.additional_stop_token_ids = {dst.stops.data(), dst.stops.size()};
    r.top_logits = o.top_logits;
    r.mtp_steps = o.mtp_steps;
    r.max_num_batched_tokens = o.max_num_batched_tokens;
    r.generated_top_logprobs = o.generated_top_logprobs;
    r.prompt_logprob_start = o.prompt_logprob_start;
    if (o.label_token_ids)
        r.label_token_ids = {o.label_token_ids->data(), o.label_token_ids->size()};
    r.temperature = o.temperature;
    r.top_p = o.top_p;
    r.top_k = o.top_k;
    r.min_p = o.min_p;
    r.frequency_penalty = o.frequency_penalty;
    r.presence_penalty = o.presence_penalty;
    r.repetition_penalty = o.repetition_penalty;
    r.seed = o.seed.value_or(0);
    r.flags = flags;
    r.prompt_retention_end = o.prompt_retention_end;
    r.logit_bias = dst.bias.data();
    r.logit_bias_count = dst.bias.size();
    r.constraint = bp.model_constraint ? bp.model_constraint->handle : nullptr;
    r.prefix_cache_salt = {o.prefix_cache_salt.data(), o.prefix_cache_salt.size()};
    r.media = bp.model_media ? bp.model_media->handle : nullptr;
    if (dst.matcher || dst.simple_stop) {
        r.callback_ctx = &dst;
        r.text_stop = item_text_stop_cb;
    }
}

struct SubmitState {
    const std::vector<BatchPrompt>* prompts = nullptr;
    std::vector<ItemPrepared>* prepared = nullptr;
    std::vector<DecoderResult>* results = nullptr;
    const DecoderCallbacks* single_cb = nullptr;
    const BatchCallbacks* batch_cb = nullptr;
    std::atomic<bool> announced{false};
    std::mutex mu;
    std::condition_variable cv;
    bool completed = false;
    I32 complete_status = SGLANG_MODEL_V2_OK;
    Str complete_error;
    std::exception_ptr callback_err;
    std::atomic<bool> cancel_polled{false};
};

void apply_delta(const SglangEngineDeltaV2& d, const ItemPrepared& prep, DecoderResult& res,
                 std::shared_ptr<const DecoderTokenLogprobs>& tok_lp) {
    if (d.cached_prompt_tokens >= 0)
        res.cached_prompt_tokens = static_cast<Sz>(d.cached_prompt_tokens);
    if (d.mtp_drafted_tokens >= 0)
        res.mtp_drafted_tokens = static_cast<Sz>(d.mtp_drafted_tokens);
    if (d.mtp_accepted_tokens >= 0)
        res.mtp_accepted_tokens = static_cast<Sz>(d.mtp_accepted_tokens);
    if (d.mtp_rounds >= 0)
        res.mtp_rounds = static_cast<Sz>(d.mtp_rounds);
    if (d.prompt_logprobs != nullptr) {
        auto pl = std::make_shared<DecoderPromptLogprobs>();
        pl->reserve(d.prompt_logprob_count);
        for (Sz i = 0; i < d.prompt_logprob_count; ++i)
            pl->push_back(convert_lp(d.prompt_logprobs[i]));
        res.prompt_logprobs = std::move(pl);
    }
    if (d.label_logprobs != nullptr)
        res.label_logprobs = std::make_shared<const std::vector<double>>(
            d.label_logprobs, d.label_logprobs + d.label_logprob_count);
    if (d.token_id >= 0) {
        res.output_token_ids.push_back(d.token_id);
        if (d.generated_logprobs != nullptr) {
            tok_lp = convert_lp(d.generated_logprobs);
            res.generated_logprobs.push_back(tok_lp);
        }
    }
    if (d.finish_reason != SGLANG_MODEL_FINISH_NONE_V2) {
        res.finish_reason = map_finish(d.finish_reason);
        if (res.finish_reason == DecoderFinishReason::stop && prep.matched_stop)
            res.matched_text_stop = prep.matched_stop;
    }
}

I32 dispatch_wave_ctrl(const SubmitState& st, I32 token_id) {
    int op = -1;
    if (token_id == -2)
        op = 1;
    else if (token_id == -3)
        op = 0;
    if (st.single_cb != nullptr && st.single_cb->on_wave_batch)
        return st.single_cb->on_wave_batch(op) ? 0 : 1;
    if (st.batch_cb != nullptr && st.batch_cb->on_wave_batch)
        return st.batch_cb->on_wave_batch(op) ? 0 : 1;
    return 0;
}

I32 deliver_delta_cb(const SubmitState& st, const SglangEngineDeltaV2& delta,
                     const DecoderResult& res,
                     const std::shared_ptr<const DecoderTokenLogprobs>& tok_lp) {
    if (st.single_cb != nullptr) {
        if (delta.token_id < 0)
            return 0;
        const bool ok = tok_lp && st.single_cb->on_scored_token
                            ? st.single_cb->on_scored_token(delta.token_id, tok_lp)
                            : (!st.single_cb->on_token || st.single_cb->on_token(delta.token_id));
        return ok ? 0 : 1;
    }
    if (st.batch_cb == nullptr || !st.batch_cb->on_output)
        return 0;
    const bool meaningful = delta.token_id >= 0 || delta.is_final != 0 ||
                            delta.prompt_logprobs != nullptr || delta.label_logprobs != nullptr;
    return !meaningful || st.batch_cb->on_output(delta.item_index, res, delta.is_final != 0) ? 0
                                                                                             : 1;
}

I32 submit_on_delta(void* ctx, const SglangEngineDeltaV2* delta) noexcept {
    auto& st = *static_cast<SubmitState*>(ctx);
    if (delta == nullptr || delta->item_index >= st.results->size())
        return 1;
    try {
        if (delta->token_id <= -2)
            return dispatch_wave_ctrl(st, delta->token_id);
        auto& res = (*st.results)[delta->item_index];
        const auto& prep = (*st.prepared)[delta->item_index];
        std::shared_ptr<const DecoderTokenLogprobs> tok_lp;
        apply_delta(*delta, prep, res, tok_lp);
        return deliver_delta_cb(st, *delta, res, tok_lp);
    } catch (...) {
        const std::scoped_lock lk(st.mu);
        if (!st.callback_err)
            st.callback_err = std::current_exception();
        return 1;
    }
}

I32 submit_is_cancelled(void* ctx) noexcept {
    auto& st = *static_cast<SubmitState*>(ctx);
    st.cancel_polled.store(true, std::memory_order_relaxed);
    try {
        const bool ann = st.announced.load();
        if (st.single_cb != nullptr) {
            const bool c = (st.single_cb->is_cancelled && st.single_cb->is_cancelled()) ||
                           (ann && st.single_cb->on_stream_poll && !st.single_cb->on_stream_poll());
            return c ? 1 : 0;
        }
        if (st.batch_cb != nullptr) {
            const bool c = (st.batch_cb->is_cancelled && st.batch_cb->is_cancelled()) ||
                           (ann && st.batch_cb->on_stream_poll && !st.batch_cb->on_stream_poll());
            return c ? 1 : 0;
        }
        return 0;
    } catch (...) {
        return 1;
    }
}

void submit_on_complete(void* ctx, I32 status, SglangStringV1 msg) noexcept {
    auto& st = *static_cast<SubmitState*>(ctx);
    const std::scoped_lock lk(st.mu);
    st.complete_status = status;
    st.complete_error = Str(view(msg));
    st.completed = true;
    st.cv.notify_all();
}

I32 submit_on_admitted(void* ctx, Sz cached_tokens) noexcept {
    auto& st = *static_cast<SubmitState*>(ctx);
    try {
        st.announced.store(true);
        if (st.single_cb != nullptr) {
            if (st.single_cb->on_prompt_admitted)
                return st.single_cb->on_prompt_admitted(cached_tokens) ? 0 : 1;
            return !st.single_cb->on_admitted || st.single_cb->on_admitted() ? 0 : 1;
        }
        if (st.batch_cb != nullptr)
            return !st.batch_cb->on_admitted || st.batch_cb->on_admitted() ? 0 : 1;
        return 0;
    } catch (...) {
        const std::scoped_lock lk(st.mu);
        if (!st.callback_err)
            st.callback_err = std::current_exception();
        return 1;
    }
}

I32 run_item_abort(const SubmitState& st, SglangEngineAbortOpV2 op) noexcept {
    if (st.prompts == nullptr || op.item_index >= st.prompts->size())
        return 0;
    auto* rid = (*st.prompts)[op.item_index].request_id;
    if (rid == nullptr) {
        if (op.action == SGLANG_ENGINE_ABORT_QUERY ||
            op.action == SGLANG_ENGINE_ABORT_QUERY_WAITING ||
            op.action == SGLANG_ENGINE_ABORT_FINISH_ABORT)
            return 0;
        return 1;
    }
    switch (op.action) {
    case SGLANG_ENGINE_ABORT_QUERY:
        return rid->aborted() ? 1 : 0;
    case SGLANG_ENGINE_ABORT_QUERY_WAITING:
        return rid->aborted_waiting() ? 1 : 0;
    case SGLANG_ENGINE_ABORT_DISPATCH:
        return rid->dispatch() ? 1 : 0;
    case SGLANG_ENGINE_ABORT_CLAIM_COMPLETION:
        return rid->claim_completion() ? 1 : 0;
    case SGLANG_ENGINE_ABORT_FINISH:
        return rid->finish() ? 1 : 0;
    case SGLANG_ENGINE_ABORT_FINISH_ABORT:
        rid->finish_abort();
        return 1;
    default:
        return 0;
    }
}

bool wait_submit(const SglangEngineV2& api, void* engine_ctx, uint64_t ticket, SubmitState& st) {
    std::unique_lock lk(st.mu);
    while (!st.completed) {
        lk.unlock();
        const bool cancel_now = submit_is_cancelled(&st) != 0;
        if (cancel_now && ticket != 0) {
            SglangErrorV1 ce{};
            api.cancel(engine_ctx, ticket, &ce);
        }
        lk.lock();
        if (!st.completed)
            st.cv.wait_for(lk, std::chrono::milliseconds(10));
    }
    if (st.callback_err != nullptr)
        std::rethrow_exception(st.callback_err);
    if (st.complete_status == SGLANG_MODEL_V2_CANCELLED)
        return false;
    throw_engine_status(st.complete_status, st.complete_error);
    return true;
}

bool run_submit(const SglangEngineV2& api, void* engine_ctx, int slot,
                const std::vector<BatchPrompt>& prompts, std::vector<DecoderResult>& results,
                const DecoderCallbacks* single_cb, const BatchCallbacks* batch_cb) {
    std::vector<ItemPrepared> prep(prompts.size());
    std::vector<SglangModelRequestV2> items(prompts.size());
    std::vector<Sz> exp_tokens(prompts.size());
    std::vector<I32> dp_ranks(prompts.size());
    for (Sz i = 0; i < prompts.size(); ++i) {
        build_model_request(prompts[i], prep[i]);
        items[i] = prep[i].req;
        exp_tokens[i] = prompts[i].expanded_tokens;
        dp_ranks[i] = prompts[i].data_parallel_rank;
    }
    std::uint32_t flags = SGLANG_ENGINE_REQ_FLAG_NONE;
    if (single_cb != nullptr) {
        flags |= SGLANG_ENGINE_REQ_FLAG_PER_TOKEN;
        if (single_cb->buffer_decode_output)
            flags |= SGLANG_ENGINE_REQ_FLAG_BUFFER_DECODE;
    } else if (batch_cb != nullptr) {
        flags |= SGLANG_ENGINE_REQ_FLAG_INDEXED;
        if (batch_cb->buffer_decode_output)
            flags |= SGLANG_ENGINE_REQ_FLAG_BUFFER_DECODE;
    }
    SglangEngineRequestV2 req{};
    req.slot = slot;
    req.dp_rank_hint = prompts.empty() ? -1 : prompts.front().data_parallel_rank;
    req.health_probe = 0;
    req.flags = flags;
    if (!prompts.empty() && !prompts.front().session_id.empty())
        req.session_id = bytes(prompts.front().session_id);
    req.expanded_tokens = exp_tokens.data();
    req.item_dp_ranks = dp_ranks.data();
    req.items = items.data();
    req.item_count = items.size();

    SubmitState st;
    st.prompts = &prompts;
    st.prepared = &prep;
    st.results = &results;
    st.single_cb = single_cb;
    st.batch_cb = batch_cb;
    const SglangEngineCallbacksV2 cbs{
        &st,
        submit_on_delta,
        submit_is_cancelled,
        submit_on_complete,
        submit_on_admitted,
        +[](void* ctx, SglangEngineAbortOpV2 op) noexcept -> I32 {
            return run_item_abort(*static_cast<SubmitState*>(ctx), op);
        },
    };
    uint64_t ticket = 0;
    SglangErrorV1 err{};
    const I32 rc = api.submit(engine_ctx, &req, &cbs, &ticket, &err);
    {
        const std::scoped_lock lk(st.mu);
        if (st.callback_err != nullptr)
            std::rethrow_exception(st.callback_err);
    }
    if (rc == SGLANG_MODEL_V2_CANCELLED)
        return false;
    check_engine_err(rc, err);
    return wait_submit(api, engine_ctx, ticket, st);
}

}

EngineClient::EngineClient(SglangCapabilityV1 cap)
    : capability_(cap), api_(static_cast<const SglangEngineV2*>(cap.api)) {
    if (api_ == nullptr || api_->struct_size < sizeof(SglangEngineV2) ||
        capability_.context == nullptr || api_->submit == nullptr || api_->cancel == nullptr ||
        api_->control == nullptr || api_->query_json == nullptr || api_->ready == nullptr)
        throw std::invalid_argument("Invalid engine capability");
    cfg_ = parse_config(query_json("config"));
}

Str EngineClient::query_json(const char* topic) const {
    Str out;
    SglangErrorV1 err{};
    check_engine_err(api_->query_json(capability_.context, topic, sink_append, &out, &err), err);
    return out;
}

void EngineClient::open() {
    SglangErrorV1 err{};
    check_engine_err(
        api_->control(capability_.context, SGLANG_ENGINE_OP_OPEN, {}, nullptr, nullptr, &err), err);
}

void EngineClient::quiesce() {
    SglangErrorV1 err{};
    check_engine_err(
        api_->control(capability_.context, SGLANG_ENGINE_OP_QUIESCE, {}, nullptr, nullptr, &err),
        err);
}

bool EngineClient::ready() const {
    return api_->ready(capability_.context) != 0;
}

void EngineClient::notify_abort() noexcept {
    SglangErrorV1 err{};
    (void)api_->control(capability_.context, SGLANG_ENGINE_OP_NOTIFY_ABORT, {}, nullptr, nullptr,
                        &err);
}

void EngineClient::rethrow_failure() const {
    if (ready())
        return;
    const auto raw = query_json("state");
    const auto root = json::parse(raw);
    const auto* o = root.object();
    const auto msg = o != nullptr ? json::get_string(*o, "failure_message") : std::nullopt;
    throw std::runtime_error(msg && !msg->empty() ? Str(*msg) : Str("Engine worker failed"));
}

const SchedulerConfig& EngineClient::config() const noexcept {
    return cfg_;
}

bool EngineClient::uses_mtp() const noexcept {
    return cfg_.mtp_steps > 0;
}

BatchRuntimeState EngineClient::runtime_state() const {
    const auto raw = query_json("state");
    const auto root = json::parse(raw);
    const auto* o = root.object();
    if (o == nullptr)
        return {ready(), 0, 0};
    return {
        j_bool(*o, "ready", ready()),
        j_i32(*o, "running_requests", 0),
        j_u64(*o, "generation_tokens", 0),
    };
}

BatchMetrics EngineClient::metrics() const {
    const auto raw = query_json("metrics");
    const auto root = json::parse(raw);
    const auto* o = root.object();
    BatchMetrics m{};
    if (o == nullptr)
        return m;
    if (const auto* c = json::get(*o, "cache"); c != nullptr && c->object() != nullptr)
        m.cache = parse_cache_stats(*c->object());
    m.prompt_tokens = j_u64(*o, "prompt_tokens");
    m.generation_tokens = j_u64(*o, "generation_tokens");
    m.prefill_requests = j_u64(*o, "prefill_requests");
    if (const auto* t = json::get(*o, "tp_ar"); t != nullptr && t->object() != nullptr)
        parse_tp_ar(*t->object(), m);
    m.resident_admission_retries = j_u64(*o, "resident_admission_retries");
    m.mailbox_grace_timeouts = j_u64(*o, "mailbox_grace_timeouts");
    m.admission_waiting_for_capacity = j_i32(*o, "admission_waiting_for_capacity");
    if (const auto* d = json::get(*o, "dep"); d != nullptr && d->object() != nullptr)
        parse_dep_metrics(*d->object(), m);
    if (const auto* lm = json::get(*o, "lmcache"); lm != nullptr && lm->object() != nullptr)
        m.lmcache = parse_lmcache_metrics(*lm);
    return m;
}

bool EngineClient::reset_prefix_cache() {
    SglangErrorV1 err{};
    const I32 rc = api_->control(capability_.context, SGLANG_ENGINE_OP_RESET_PREFIX_CACHE, {},
                                 nullptr, nullptr, &err);
    if (rc == SGLANG_MODEL_V2_OK)
        return true;
    if (rc == SGLANG_MODEL_V2_RETRY)
        return false;
    throw CacheResetUnavailable(err.message[0] != '\0' ? err.message
                                                       : "Prefix cache reset unavailable");
}

bool EngineClient::start_profile(Sv name, Sz iterations) {
    Str arg = R"({"name":)";
    json::append_quoted(arg, name);
    arg += R"(,"iterations":)";
    arg += std::to_string(iterations);
    arg += '}';
    SglangErrorV1 err{};
    const I32 rc = api_->control(capability_.context, SGLANG_ENGINE_OP_START_PROFILE, bytes(arg),
                                 nullptr, nullptr, &err);
    if (rc == SGLANG_MODEL_V2_OK)
        return true;
    if (rc == SGLANG_MODEL_V2_RETRY)
        return false;
    check_engine_err(rc, err);
    return false;
}

std::optional<BatchProfile> EngineClient::stop_profile() {
    Str raw;
    SglangErrorV1 err{};
    const I32 rc = api_->control(capability_.context, SGLANG_ENGINE_OP_STOP_PROFILE, {},
                                 sink_append, &raw, &err);
    if (rc == SGLANG_MODEL_V2_RETRY)
        return std::nullopt;
    check_engine_err(rc, err);
    const auto root = json::parse(raw);
    const auto* o = root.object();
    if (o == nullptr)
        return std::nullopt;
    BatchProfile bp;
    bp.name = Str(json::get_string(*o, "name").value_or(""));
    if (const auto* st = json::get(*o, "steps"); st != nullptr && st->array() != nullptr) {
        for (const auto& item : *st->array()) {
            const auto* so = item.object();
            if (so == nullptr)
                continue;
            bp.steps.push_back({
                j_u64(*so, "elapsed_ns"),
                j_i32(*so, "width"),
                j_i32(*so, "prefill_rows"),
                j_i32(*so, "decode_lanes"),
                static_cast<std::uint32_t>(j_u64(*so, "graph_slots")),
                static_cast<std::uint32_t>(j_u64(*so, "verification_graph_slots")),
            });
        }
    }
    return bp;
}

bool EngineClient::wait_for_generation(Clock::time_point deadline,
                                       const std::function<bool()>& cancelled) {
    if ((cancelled && cancelled()) || Clock::now() >= deadline)
        return false;
    static constexpr I32 kProbeToken = 0;
    SglangModelRequestV2 item{};
    item.prompt = {&kProbeToken, 1};
    item.max_new_tokens = 1;
    item.stop_token_id = -1;
    item.generated_top_logprobs = -1;
    item.top_p = 1.0;
    item.top_k = -1;
    item.repetition_penalty = 1.0;
    item.flags = SGLANG_MODEL_REQ_FLAG_NONE;
    SglangEngineRequestV2 req{};
    req.slot = 0;
    req.dp_rank_hint = -1;
    req.health_probe = 1;
    req.flags = SGLANG_ENGINE_REQ_FLAG_NONE;
    req.items = &item;
    req.item_count = 1;
    struct ProbeState {
        const std::function<bool()>* cancelled = nullptr;
        Clock::time_point deadline;
        std::mutex mu;
        std::condition_variable cv;
        bool done = false;
        I32 status = SGLANG_MODEL_V2_OK;
    } ps{&cancelled, deadline, {}, {}, false, SGLANG_MODEL_V2_OK};
    const SglangEngineCallbacksV2 cbs{
        &ps,
        +[](void*, const SglangEngineDeltaV2*) noexcept -> I32 { return 0; },
        +[](void* ctx) noexcept -> I32 {
            const auto& p = *static_cast<const ProbeState*>(ctx);
            try {
                return ((*p.cancelled && (*p.cancelled)()) || Clock::now() >= p.deadline) ? 1 : 0;
            } catch (...) {
                return 1;
            }
        },
        +[](void* ctx, I32 status, SglangStringV1) noexcept {
            auto& p = *static_cast<ProbeState*>(ctx);
            const std::scoped_lock lk(p.mu);
            p.status = status;
            p.done = true;
            p.cv.notify_all();
        },
        nullptr,
        nullptr,
    };
    uint64_t ticket = 0;
    SglangErrorV1 err{};
    const I32 rc = api_->submit(capability_.context, &req, &cbs, &ticket, &err);
    if (rc != SGLANG_MODEL_V2_OK)
        return false;
    std::unique_lock lk(ps.mu);
    while (!ps.done) {
        const auto now = Clock::now();
        if (now >= deadline || (cancelled && cancelled())) {
            lk.unlock();
            if (ticket != 0) {
                SglangErrorV1 ce{};
                api_->cancel(capability_.context, ticket, &ce);
            }
            lk.lock();
            if (!ps.done)
                ps.cv.wait_for(lk, std::chrono::milliseconds(10));
            continue;
        }
        ps.cv.wait_until(lk, std::min(deadline, now + std::chrono::milliseconds(10)));
    }
    return ps.status == SGLANG_MODEL_V2_OK;
}

DecoderResult EngineClient::generate(int slot, const std::vector<int>& prompt,
                                     const DecoderOptions& options,
                                     const DecoderCallbacks& callbacks, ModelMedia media,
                                     Sz expanded_tokens, BatchRequestId* request_id,
                                     ModelConstraint constraint, const TextStopFactory& text_stop,
                                     int data_parallel_rank, Sv session_id) {
    BatchPrompt in;
    in.prompt = prompt;
    in.options = options;
    in.request_id = request_id;
    in.expanded_tokens = expanded_tokens;
    in.model_constraint = std::move(constraint);
    in.model_media = std::move(media);
    in.native_text_stop = text_stop;
    in.data_parallel_rank = data_parallel_rank;
    in.session_id = Str(session_id);
    std::vector<BatchPrompt> one;
    one.push_back(std::move(in));
    std::vector<DecoderResult> results(1);
    if (!run_submit(*api_, capability_.context, slot, one, results, &callbacks, nullptr))
        results[0].finish_reason = DecoderFinishReason::cancelled;
    return std::move(results[0]);
}

std::optional<std::vector<DecoderResult>>
EngineClient::generate_batch(int slot, const std::vector<BatchPrompt>& prompts,
                             const BatchCallbacks& callbacks) {
    std::vector<DecoderResult> results(prompts.size());
    if (!run_submit(*api_, capability_.context, slot, prompts, results, nullptr, &callbacks))
        return std::nullopt;
    return results;
}

}
