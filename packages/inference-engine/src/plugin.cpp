#include "sglang/abi/engine.h"
#include "sglang/abi/kvcache.h"
#include "sglang/inference_engine/detail/engine.h"
#include "sglang/json.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>
namespace sglang::engine {
namespace {
using namespace std::chrono_literals;
using Clock = EngineService::Clock;
struct PluginState {
    std::unique_ptr<EngineService> service;
    std::mutex ticket_mu;
    std::atomic<uint64_t> next_ticket{1};
    std::unordered_map<uint64_t, std::shared_ptr<std::atomic<bool>>> tickets;
};
int32_t set_err(SglangErrorV1* e, int32_t code, std::string_view msg) noexcept {
    if (e != nullptr) {
        const auto n = std::min(msg.size(), sizeof(e->message) - 1);
        if (n != 0)
            std::memcpy(e->message, msg.data(), n);
        e->message[n] = '\0';
    }
    return code;
}
int32_t map_exception(SglangErrorV1* e) noexcept {
    try {
        throw;
    } catch (const CapacityError& x) {
        return set_err(e, x.retryable() ? SGLANG_MODEL_V2_RETRY : SGLANG_MODEL_V2_CAPACITY,
                       x.what());
    } catch (const ConstraintError& x) {
        return set_err(e, SGLANG_MODEL_V2_CONSTRAINT_FAILED, x.what());
    } catch (const SamplingError& x) {
        return set_err(e, SGLANG_MODEL_V2_SAMPLING_FAILED, x.what());
    } catch (const CacheResetUnavailable& x) {
        return set_err(e, SGLANG_MODEL_V2_RETRY, x.what());
    } catch (const std::invalid_argument& x) {
        return set_err(e, SGLANG_MODEL_V2_INVALID, x.what());
    } catch (const std::length_error& x) {
        return set_err(e, SGLANG_MODEL_V2_LENGTH, x.what());
    } catch (const std::exception& x) {
        return set_err(e, SGLANG_MODEL_V2_ERROR, x.what());
    } catch (...) {
        return set_err(e, SGLANG_MODEL_V2_ERROR, "Unknown inference engine error");
    }
}
struct LpView {
    std::array<SglangModelLogprobV2, kMaxTopLogprobs> alts{};
    SglangModelTokenLogprobsV2 value{};
    const SglangModelTokenLogprobsV2* make(const TokenLogprobs* lp) {
        if (lp == nullptr)
            return nullptr;
        const auto n = std::min(lp->alternatives.size(), alts.size());
        for (std::size_t i = 0; i < n; ++i)
            alts[i] = {lp->alternatives[i].token_id, lp->alternatives[i].value};
        value = {{lp->selected.token_id, lp->selected.value}, alts.data(), n};
        return &value;
    }
};
struct DeltaEmitter {
    const SglangEngineCallbacksV2* cbs;
    std::vector<std::size_t> emitted_toks;
    std::vector<bool> emitted_prompt_lp;
    std::vector<bool> emitted_labels;
    struct HeaderData {
        std::vector<LpView> p_store;
        std::vector<const SglangModelTokenLogprobsV2*> p_ptrs;
        const SglangModelTokenLogprobsV2* empty_p = nullptr;
        const SglangModelTokenLogprobsV2* const* p_data = nullptr;
        std::size_t p_cnt = 0;
        double empty_lbl = 0.0;
        const double* lbl_data = nullptr;
        std::size_t lbl_cnt = 0;
    };
    void fill_headers(std::size_t idx, const EngineResult& r, HeaderData& h) {
        if (!emitted_prompt_lp[idx] && r.prompt_logprobs) {
            emitted_prompt_lp[idx] = true;
            h.p_store.resize(r.prompt_logprobs->size());
            h.p_ptrs.reserve(r.prompt_logprobs->size());
            for (const auto& s : *r.prompt_logprobs)
                h.p_ptrs.push_back(h.p_store[h.p_ptrs.size()].make(s.get()));
            h.p_data = h.p_ptrs.empty() ? &h.empty_p : h.p_ptrs.data();
            h.p_cnt = h.p_ptrs.size();
        }
        if (!emitted_labels[idx] && r.label_logprobs) {
            emitted_labels[idx] = true;
            h.lbl_data = r.label_logprobs->empty() ? &h.empty_lbl : r.label_logprobs->data();
            h.lbl_cnt = r.label_logprobs->size();
        }
    }
    static SglangEngineDeltaV2 make_wave_ctrl(std::size_t idx, int32_t code) noexcept {
        return {
            idx,     code, SGLANG_MODEL_FINISH_NONE_V2, 0, -1, -1, -1, -1, nullptr, nullptr, 0,
            nullptr, 0,
        };
    }
    bool emit_tokens(std::size_t idx, const EngineResult& r, bool is_final, std::size_t prev,
                     const HeaderData& h) const {
        const std::size_t total = r.output_token_ids.size();
        const bool batch = total - prev > 1U;
        if (batch) {
            const auto beg = make_wave_ctrl(idx, -2);
            if (cbs->on_delta(cbs->ctx, &beg) != 0)
                return false;
        }
        bool ok = true;
        for (std::size_t k = prev; k < total; ++k) {
            const bool fin = (k + 1 == total) && is_final;
            const bool first = k == prev;
            LpView gen_lp;
            const auto* glp = k < r.generated_logprobs.size()
                                  ? gen_lp.make(r.generated_logprobs[k].get())
                                  : nullptr;
            const SglangEngineDeltaV2 d{
                idx,
                r.output_token_ids[k],
                fin ? finish_to_abi(r.finish_reason) : SGLANG_MODEL_FINISH_NONE_V2,
                static_cast<int32_t>(fin),
                static_cast<int32_t>(r.cached_prompt_tokens),
                static_cast<int32_t>(r.mtp_drafted_tokens),
                static_cast<int32_t>(r.mtp_accepted_tokens),
                static_cast<int32_t>(r.mtp_rounds),
                glp,
                first ? h.p_data : nullptr,
                first ? h.p_cnt : 0,
                first ? h.lbl_data : nullptr,
                first ? h.lbl_cnt : 0,
            };
            if (cbs->on_delta(cbs->ctx, &d) != 0) {
                ok = false;
                break;
            }
        }
        if (batch) {
            const auto end = make_wave_ctrl(idx, ok ? -3 : -4);
            if (cbs->on_delta(cbs->ctx, &end) != 0)
                ok = false;
        }
        return ok;
    }
    bool deliver(std::size_t idx, const EngineResult& r, bool is_final) {
        if (cbs == nullptr || cbs->on_delta == nullptr)
            return true;
        HeaderData h;
        fill_headers(idx, r, h);
        const std::size_t prev = emitted_toks[idx];
        const std::size_t total = r.output_token_ids.size();
        if (total > prev) {
            emitted_toks[idx] = total;
            return emit_tokens(idx, r, is_final, prev, h);
        }
        if (!is_final && h.p_data == nullptr && h.lbl_data == nullptr)
            return true;
        const SglangEngineDeltaV2 d{
            idx,
            -1,
            is_final ? finish_to_abi(r.finish_reason) : SGLANG_MODEL_FINISH_NONE_V2,
            static_cast<int32_t>(is_final),
            static_cast<int32_t>(r.cached_prompt_tokens),
            static_cast<int32_t>(r.mtp_drafted_tokens),
            static_cast<int32_t>(r.mtp_accepted_tokens),
            static_cast<int32_t>(r.mtp_rounds),
            nullptr,
            h.p_data,
            h.p_cnt,
            h.lbl_data,
            h.lbl_cnt,
        };
        return cbs->on_delta(cbs->ctx, &d) == 0;
    }
};
EnginePrompt build_prompt(const SglangEngineRequestV2& req, const SglangModelRequestV2& item,
                          std::size_t idx, const SglangEngineCallbacksV2* cbs) {
    EnginePrompt p;
    if (item.prompt.data != nullptr && item.prompt.size != 0)
        p.prompt.assign(item.prompt.data, item.prompt.data + item.prompt.size);
    auto& o = p.options;
    o.max_new_tokens = item.max_new_tokens;
    o.min_new_tokens = item.min_new_tokens;
    if (item.stop_token_id >= 0)
        o.stop_token_id = item.stop_token_id;
    if (item.additional_stop_token_ids.data != nullptr && item.additional_stop_token_ids.size != 0)
        o.additional_stop_token_ids.assign(item.additional_stop_token_ids.data,
                                           item.additional_stop_token_ids.data +
                                               item.additional_stop_token_ids.size);
    o.top_logits = item.top_logits;
    o.mtp_steps = item.mtp_steps;
    o.max_num_batched_tokens = item.max_num_batched_tokens;
    o.generated_top_logprobs = item.generated_top_logprobs;
    o.prompt_logprob_start = item.prompt_logprob_start;
    if (item.label_token_ids.data != nullptr && item.label_token_ids.size != 0)
        o.label_token_ids = std::make_shared<const std::vector<int>>(
            item.label_token_ids.data, item.label_token_ids.data + item.label_token_ids.size);
    o.temperature = item.temperature;
    o.top_p = item.top_p;
    o.top_k = item.top_k;
    o.min_p = item.min_p;
    o.frequency_penalty = item.frequency_penalty;
    o.presence_penalty = item.presence_penalty;
    o.repetition_penalty = item.repetition_penalty;
    if ((item.flags & SGLANG_MODEL_REQ_FLAG_HAS_SEED) != 0U)
        o.seed = item.seed;
    o.eager = (item.flags & SGLANG_MODEL_REQ_FLAG_EAGER) != 0U;
    o.incremental_kv = (item.flags & SGLANG_MODEL_REQ_FLAG_INCREMENTAL_KV) != 0U;
    o.ignore_eos = (item.flags & SGLANG_MODEL_REQ_FLAG_IGNORE_EOS) != 0U;
    o.score_prompt = (item.flags & SGLANG_MODEL_REQ_FLAG_SCORE_PROMPT) != 0U;
    o.publish_prefix_checkpoints = (item.flags & SGLANG_MODEL_REQ_FLAG_PUBLISH_PREFIX_CKPT) != 0U;
    o.prompt_retention_end = item.prompt_retention_end;
    if (item.logit_bias != nullptr && item.logit_bias_count != 0) {
        o.logit_bias.reserve(item.logit_bias_count);
        for (const auto& b : std::span(item.logit_bias, item.logit_bias_count))
            o.logit_bias.push_back({b.token_id, b.bias});
    }
    if (item.prefix_cache_salt.data != nullptr && item.prefix_cache_salt.size != 0)
        o.prefix_cache_salt.assign(item.prefix_cache_salt.data, item.prefix_cache_salt.size);
    o.callback_ctx = item.callback_ctx;
    o.text_stop = item.text_stop;
    p.constraint = item.constraint;
    p.media = item.media;
    if (req.expanded_tokens != nullptr)
        p.expanded_tokens = req.expanded_tokens[idx];
    if (cbs != nullptr && cbs->item_abort_state != nullptr)
        p.abort_ctl = [fn = cbs->item_abort_state, c = cbs->ctx, idx](int32_t action) {
            return fn(c, SglangEngineAbortOpV2{idx, action});
        };
    return p;
}
int32_t api_submit(void* ctx, const SglangEngineRequestV2* request,
                   const SglangEngineCallbacksV2* callbacks, uint64_t* ticket_out,
                   SglangErrorV1* error) {
    if (ctx == nullptr || request == nullptr)
        return set_err(error, SGLANG_MODEL_V2_INVALID, "Invalid engine submit arguments");
    auto& st = *static_cast<PluginState*>(ctx);
    const uint64_t tid = st.next_ticket.fetch_add(1, std::memory_order_relaxed);
    if (ticket_out != nullptr)
        *ticket_out = tid;
    auto cancelled_flag = std::make_shared<std::atomic<bool>>(false);
    {
        const std::scoped_lock lk(st.ticket_mu);
        st.tickets.emplace(tid, cancelled_flag);
    }
    struct TicketGuard {
        PluginState* s;
        uint64_t id;
        TicketGuard(PluginState* state, uint64_t tid) : s(state), id(tid) {
        }
        ~TicketGuard() {
            const std::scoped_lock lk(s->ticket_mu);
            s->tickets.erase(id);
        }
        TicketGuard(const TicketGuard&) = delete;
        TicketGuard& operator=(const TicketGuard&) = delete;
        TicketGuard(TicketGuard&&) = delete;
        TicketGuard& operator=(TicketGuard&&) = delete;
    } const tg{&st, tid};
    const auto is_cancelled = [&] {
        return cancelled_flag->load(std::memory_order_relaxed) ||
               (callbacks != nullptr && callbacks->is_cancelled != nullptr &&
                callbacks->is_cancelled(callbacks->ctx) != 0);
    };
    int32_t rc = SGLANG_MODEL_V2_OK;
    SglangErrorV1 local_err{};
    try {
        if (request->health_probe != 0) {
            const auto t0 = Clock::now();
            const bool ok =
                st.service->wait_for_generation(request->dp_rank_hint, t0, t0 + 20s, is_cancelled);
            rc = ok ? SGLANG_MODEL_V2_OK
                    : set_err(&local_err, SGLANG_MODEL_V2_ERROR, "Generation health probe failed");
        } else {
            if (request->items == nullptr || request->item_count == 0)
                throw std::invalid_argument("Engine submit requires at least one item");
            std::vector<EnginePrompt> prompts;
            prompts.reserve(request->item_count);
            for (std::size_t i = 0; i < request->item_count; ++i)
                prompts.push_back(build_prompt(*request, request->items[i], i, callbacks));
            DeltaEmitter emitter{
                callbacks,
                std::vector<std::size_t>(prompts.size(), 0),
                std::vector<bool>(prompts.size(), false),
                std::vector<bool>(prompts.size(), false),
            };
            EngineCallbacks ecb;
            ecb.buffer_decode = (request->flags & SGLANG_ENGINE_REQ_FLAG_BUFFER_DECODE) != 0U;
            ecb.per_token = (request->flags & SGLANG_ENGINE_REQ_FLAG_PER_TOKEN) != 0U;
            ecb.indexed = (request->flags & SGLANG_ENGINE_REQ_FLAG_INDEXED) != 0U;
            ecb.is_cancelled = is_cancelled;
            if (callbacks != nullptr && callbacks->on_admitted != nullptr)
                ecb.on_admitted = [callbacks](std::size_t cached) {
                    return callbacks->on_admitted(callbacks->ctx, cached) == 0;
                };
            ecb.on_output = [&emitter](std::size_t idx, const EngineResult& r, bool fin) {
                return emitter.deliver(idx, r, fin);
            };
            const bool ok = st.service->run(request->slot, prompts, request->dp_rank_hint, ecb);
            rc = ok ? SGLANG_MODEL_V2_OK : SGLANG_MODEL_V2_CANCELLED;
        }
    } catch (...) {
        rc = map_exception(&local_err);
    }
    if (error != nullptr && local_err.message[0] != '\0')
        *error = local_err;
    if (callbacks != nullptr && callbacks->on_complete != nullptr)
        callbacks->on_complete(callbacks->ctx, rc,
                               {local_err.message, std::strlen(local_err.message)});
    return rc;
}
int32_t api_cancel(void* ctx, uint64_t ticket, SglangErrorV1* error) {
    if (ctx == nullptr)
        return set_err(error, SGLANG_MODEL_V2_INVALID, "Invalid engine cancel context");
    auto& st = *static_cast<PluginState*>(ctx);
    {
        const std::scoped_lock lk(st.ticket_mu);
        if (const auto it = st.tickets.find(ticket); it != st.tickets.end())
            it->second->store(true, std::memory_order_relaxed);
    }
    st.service->notify_abort();
    return SGLANG_MODEL_V2_OK;
}
int32_t api_control(void* ctx, int32_t op, SglangStringV1 arg, SglangByteSinkV2 sink,
                    void* sink_ctx, SglangErrorV1* error) {
    if (ctx == nullptr)
        return set_err(error, SGLANG_MODEL_V2_INVALID, "Invalid engine control context");
    auto& st = *static_cast<PluginState*>(ctx);
    try {
        switch (op) {
        case SGLANG_ENGINE_OP_OPEN:
            st.service->open();
            return SGLANG_MODEL_V2_OK;
        case SGLANG_ENGINE_OP_QUIESCE:
            st.service->quiesce();
            return SGLANG_MODEL_V2_OK;
        case SGLANG_ENGINE_OP_RESET_PREFIX_CACHE:
        case SGLANG_ENGINE_OP_FLUSH_CACHE:
            return st.service->reset_prefix_cache()
                       ? SGLANG_MODEL_V2_OK
                       : set_err(error, SGLANG_MODEL_V2_RETRY,
                                 "Cannot reset prefix cache with active requests");
        case SGLANG_ENGINE_OP_START_PROFILE: {
            const std::string_view sv =
                arg.data != nullptr ? std::string_view(arg.data, arg.size) : std::string_view{};
            const auto root = json::parse(sv);
            const auto* obj = root.object();
            const auto name = obj != nullptr ? json::get_string(*obj, "name") : std::nullopt;
            const auto* iv = obj != nullptr ? json::get(*obj, "iterations") : nullptr;
            const auto iters = iv != nullptr ? iv->unsigned_integer() : std::nullopt;
            if (!name || !iters)
                return set_err(error, SGLANG_MODEL_V2_INVALID, "Invalid start_profile payload");
            return st.service->start_profile(std::string(*name), *iters)
                       ? SGLANG_MODEL_V2_OK
                       : set_err(error, SGLANG_MODEL_V2_RETRY,
                                 "A native profile is already active");
        }
        case SGLANG_ENGINE_OP_STOP_PROFILE: {
            const auto prof = st.service->stop_profile();
            if (!prof)
                return set_err(error, SGLANG_MODEL_V2_RETRY, "No native profile is active");
            const auto payload = format_profile_json(*prof);
            if (sink != nullptr && sink(sink_ctx, {payload.data(), payload.size()}) != 0)
                return set_err(error, SGLANG_MODEL_V2_CANCELLED, "Profile sink failed");
            return SGLANG_MODEL_V2_OK;
        }
        case SGLANG_ENGINE_OP_NOTIFY_ABORT:
            st.service->notify_abort();
            return SGLANG_MODEL_V2_OK;
        default:
            return set_err(error, SGLANG_MODEL_V2_INVALID, "Unknown engine control operation");
        }
    } catch (...) {
        return map_exception(error);
    }
}
int32_t api_query_json(void* ctx, const char* topic, SglangByteSinkV2 sink, void* sink_ctx,
                       SglangErrorV1* error) {
    if (ctx == nullptr || topic == nullptr || sink == nullptr)
        return set_err(error, SGLANG_MODEL_V2_INVALID, "Invalid engine query arguments");
    auto& st = *static_cast<PluginState*>(ctx);
    try {
        const std::string_view t(topic);
        std::string payload;
        if (t == "config")
            payload = format_config_json(st.service->config(), st.service->lmcache_config_json());
        else if (t == "state")
            payload = format_state_json(st.service->runtime_state());
        else if (t == "metrics")
            payload = format_metrics_json(st.service->metrics());
        else if (t == "dep_prefill") {
            const auto state = st.service->runtime_state();
            if (!state.ready)
                return set_err(error, SGLANG_MODEL_V2_RETRY, "Engine is not ready");
            payload = format_dep_prefill_json(state);
        } else {
            return set_err(error, SGLANG_MODEL_V2_INVALID, "Unknown engine query topic");
        }
        return sink(sink_ctx, {payload.data(), payload.size()}) == 0
                   ? SGLANG_MODEL_V2_OK
                   : set_err(error, SGLANG_MODEL_V2_CANCELLED, "Engine query sink failed");
    } catch (...) {
        return map_exception(error);
    }
}
int32_t api_ready(void* ctx) {
    if (ctx == nullptr)
        return 0;
    try {
        return static_cast<PluginState*>(ctx)->service->ready() ? 1 : 0;
    } catch (...) {
        return 0;
    }
}
constexpr SglangEngineV2 kEngineApi{
    sizeof(SglangEngineV2), api_submit, api_cancel, api_control, api_query_json, api_ready,
};
int plugin_validate(const SglangPluginArgsV1* args, SglangErrorV1* error) {
    try {
        if (args != nullptr)
            EngineService::validate_args(args->argc, args->argv);
        return 0;
    } catch (...) {
        return map_exception(error);
    }
}
int plugin_start(const SglangHostV2* host, const SglangPluginArgsV1* args, void** instance,
                 SglangErrorV1* error) {
    try {
        if (host == nullptr || args == nullptr || instance == nullptr)
            throw std::invalid_argument("Invalid inference-engine start arguments");
        SglangCapabilityV1 model_cap{};
        if (host->resolve(host->ctx, SGLANG_MODEL_CAPABILITY_V2, &model_cap, error) !=
                SGLANG_RESOLVE_FOUND ||
            model_cap.api == nullptr)
            throw std::runtime_error(error != nullptr && error->message[0] != '\0'
                                         ? error->message
                                         : "Missing sglang.model capability");
        KvCacheProvider kv_prov{};
        SglangCapabilityV1 kv_cap{};
        SglangErrorV1 kv_err{};
        if (host->resolve(host->ctx, SGLANG_KVCACHE_EXTERNAL_CAPABILITY, &kv_cap, &kv_err) ==
                SGLANG_RESOLVE_FOUND &&
            kv_cap.api != nullptr && kv_cap.context != nullptr)
            kv_prov = {static_cast<const SglangKvCacheExternalV1*>(kv_cap.api), kv_cap.context};
        auto st = std::make_unique<PluginState>();
        st->service = EngineService::create(
            args->argc, args->argv,
            {static_cast<const SglangModelV2*>(model_cap.api), model_cap.context}, kv_prov);
        *instance = st.release();
        return 0;
    } catch (...) {
        return map_exception(error);
    }
}
int plugin_activate(void* instance, SglangErrorV1* error) {
    try {
        if (instance != nullptr)
            static_cast<PluginState*>(instance)->service->open();
        return 0;
    } catch (...) {
        return map_exception(error);
    }
}
int plugin_quiesce(void* instance, SglangErrorV1* error) {
    try {
        if (instance != nullptr)
            static_cast<PluginState*>(instance)->service->quiesce();
        return 0;
    } catch (...) {
        return map_exception(error);
    }
}
int plugin_stop(void* instance, SglangErrorV1* error) {
    try {
        std::unique_ptr<PluginState> st(static_cast<PluginState*>(instance));
        st.reset();
        return 0;
    } catch (...) {
        return map_exception(error);
    }
}
int plugin_ready(void* instance) {
    return api_ready(instance);
}
int plugin_get_cap(void* instance, const char* name, SglangCapabilityV1* out,
                   SglangErrorV1* error) {
    if (std::strcmp(name, SGLANG_ENGINE_CAPABILITY) == 0) {
        *out = {&kEngineApi, instance};
        return 0;
    }
    return set_err(error, SGLANG_MODEL_V2_INVALID, "Unknown engine capability");
}
constexpr SglangDepV2 kDeps[]{
    {SGLANG_MODEL_CAPABILITY_V2, "^2.0.0", SGLANG_DEP_REQUIRED},
    {SGLANG_KVCACHE_EXTERNAL_CAPABILITY, "^1.0.0", SGLANG_DEP_OPTIONAL},
};
constexpr SglangCapabilitySpecV1 kProvides[]{
    {SGLANG_ENGINE_CAPABILITY, SGLANG_ENGINE_VERSION},
};
constexpr char kUsage[] =
    "Inference engine: [--max-active N] [--max-num-batched-tokens N] [--mtp-steps N] [--eager]\n"
    "                  [--trace-batches] [--prefix-gqa-pages N] [--prefix-gdn-slots N]\n"
    "                  [--prefix-cache-entries 0] [--dep-max-active N] [--dep-max-waiting N]\n"
    "                  [--dep-max-target-rows N] [--dep-cache-pages N] [--dep-prefix-rewind N]\n"
    "                  [--dep-mtp-steps 0|5] [--dep-mixed-prefill-cap N]\n"
    "                  [--dep-max-decode-debt N] [--dep-max-prefill-hold N]\n"
    "                  [--dep-prefill-interval N] [--dep-prefill-flush-cap N]\n";
constexpr SglangPluginV2 kPlugin{
    SGLANG_PLUGIN_ABI_V2,
    sizeof(SglangPluginV2),
    "inference-engine",
    SGLANG_ENGINE_VERSION,
    SGLANG_PLUGIN_FLAG_NONE,
    kDeps,
    std::size(kDeps),
    kProvides,
    std::size(kProvides),
    kUsage,
    plugin_validate,
    plugin_start,
    plugin_activate,
    plugin_quiesce,
    plugin_stop,
    plugin_ready,
    plugin_get_cap,
};
}
}
extern "C" [[gnu::visibility("default")]] const SglangPluginV2* sglang_plugin_v2() {
    return &sglang::engine::kPlugin;
}
