#include "sglang/generation_scheduler/detail/common.h"
#include "sglang/generation_scheduler/detail/engine.h"
#include "sglang/sequence_cache_api.h"
#include "sglang/service_control.h"
#include <algorithm>
#include <array>
#include <charconv>
#include <climits>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
namespace sglang::server {
namespace {
using Sz = std::size_t;
using U64 = std::uint64_t;
using Str = std::string;
using Sv = std::string_view;
using Lock = std::scoped_lock<std::mutex>;
using ULock = std::unique_lock<std::mutex>;
using Err = SglangErrorV1;
constexpr auto chk = [](bool ok, const Str& msg) {
    if (!ok)
        throw std::invalid_argument(msg);
};
constexpr auto chk_run = [](bool ok, const Str& msg) {
    if (!ok)
        throw std::runtime_error(msg);
};
int parse_int(Sv name, int lo, Sv arg, int hi) {
    int v = 0;
    const auto [ptr, ec] = std::from_chars(arg.begin(), arg.end(), v);
    if (ec == std::errc{} && ptr == arg.end() && v >= lo && v <= hi)
        return v;
    chk(name != "--prefix-cache-entries", "Only --prefix-cache-entries 0 is supported");
    throw std::invalid_argument(Str(name == "--mtp-k" ? "--mtp-steps" : name) + " must be in [" +
                                std::to_string(lo) + ", " + std::to_string(hi) + ']');
}
SchedulerOptions parse_options(const SglangPluginArgsV1& args) {
    SchedulerOptions o{{}, {SGLANG_MODEL_DEP_PAGE_TOKENS, 0, 24, 32768, 5, 0}, 140, 64, false};
    o.config.max_active = decoder_default_max_running_requests,
    o.config.max_num_batched_tokens = decoder_default_max_num_batched_tokens,
    o.config.mtp_steps = decoder_max_mtp_steps, o.config.prefix_cache_enabled = 1;
    struct Spec {
        Sv name;
        int* dst;
        int lo;
        int hi;
    };
    const std::array specs{
        Spec("--max-active", &o.config.max_active, 1, 96),
        Spec("--max-num-batched-tokens", &o.config.max_num_batched_tokens, 1,
             decoder_batch_max_step_tokens),
        Spec("--mtp-steps", &o.config.mtp_steps, 0, 5),
        Spec("--mtp-k", &o.config.mtp_steps, 0, 5),
        Spec("--prefix-gqa-pages", &o.config.prefix_gqa_pages, 0, INT_MAX),
        Spec("--prefix-gdn-slots", &o.config.prefix_gdn_slots, 0, INT_MAX),
        Spec("--prefix-cache-entries", &o.config.prefix_cache_enabled, 0, 0),
        Spec("--dep-cache-pages", &o.dep.page_capacity, 0, SGLANG_MODEL_DEP_MAX_PAGES),
        Spec("--dep-max-active", &o.dep.max_lanes, 1, 24),
        Spec("--dep-max-target-rows", &o.dep.max_target_rows, 1, 32768),
        Spec("--dep-max-waiting", &o.dep_max_waiting, 1, 96),
        Spec("--dep-prefix-rewind", &o.dep_prefix_rewind, 0, 1048576),
        Spec("--dep-mtp-steps", &o.dep.mtp_steps, 0, 5),
    };
    for (int i = 1; i < args.argc; ++i) {
        const Sv name(args.argv[i]);
        if (name == "--trace-batches") {
            o.config.trace_batches = 1;
        } else if (name == "--eager") {
            o.config.eager = 1;
        } else if (const auto* sp = std::ranges::find(specs, name, &Spec::name);
                   sp != specs.end()) {
            chk(i + 1 < args.argc && !Sv(args.argv[i + 1]).starts_with("--"),
                "Missing value for " + Str(name));
            const int v = parse_int(name, sp->lo, args.argv[++i], sp->hi);
            *sp->dst = v, o.frontend_explicit |= name == "--max-active";
            if (name == "--max-num-batched-tokens")
                o.dep.max_target_rows = v;
            if (name == "--mtp-steps" || name == "--mtp-k")
                o.dep.mtp_steps = v;
        }
    }
    return o;
}
struct SchedulerService {
    SglangSchedulerConfigV1 config;
    SchedulerProviders prov;
    SglangCapabilityV1 control;
    U64 reg = 0;
    bool dep = false;
    std::unique_ptr<SchedulerEngine> engine;
    std::mutex mu;
    std::condition_variable cv;
    std::array<bool, 96> active{};
    bool accepting = false;
    SchedulerService(const SchedulerOptions& o, SchedulerProviders p, SglangCapabilityV1 c)
        : config(o.config), prov(p), control(c) {
        const auto& api = *static_cast<const SglangModelBatchV1*>(p.model.api);
        if (api.struct_size < offsetof(SglangModelDepBatchV1, capabilities)) {
            chk(config.max_active <= decoder_batch_max_lanes &&
                    config.mtp_steps <= decoder_max_mtp_steps,
                "Invalid model batch scheduler limits");
            engine = make_batch_engine(p, config);
            return;
        }
        const auto b = read_model_backend(p);
        chk(b.dp_size == SGLANG_MODEL_DEP_RANKS && b.tp_size == 1 && b.pp_size == 1,
            "DEP requires TP1, DP4 and PP1");
        const auto& d = *static_cast<const SglangModelDepBatchV1*>(p.model.api);
        constexpr auto kEnd = offsetof(SglangModelDepBatchV1, capabilities) +
                              sizeof(SglangModelDepBatchV1::capabilities);
        const bool graphs =
            api.struct_size >= kEnd && (d.capabilities & SGLANG_MODEL_DEP_DECODE_GRAPHS) != 0;
        config.dp_size = b.dp_size, config.tp_size = b.tp_size, config.pp_size = b.pp_size,
        config.max_active = o.frontend_explicit ? config.max_active : 64,
        config.max_num_batched_tokens = o.dep.max_target_rows,
        config.eager = static_cast<int32_t>(config.eager != 0 || !graphs),
        config.mtp_steps = o.dep.mtp_steps;
        auto res = o;
        res.config = config, res.dep.cuda_graphs = static_cast<int32_t>(config.eager == 0),
        dep = true, engine = make_dep_engine(p, res);
    }
    void begin(int slot) {
        chk(slot >= 0 && slot < config.max_active, "Invalid generation scheduler slot");
        const Lock lk(mu);
        chk_run(accepting, "Generation scheduler is quiescing");
        chk(!active[slot], "Connection already has a generation scheduler request");
        active[slot] = true;
    }
    void complete(int slot) noexcept {
        const Lock lk(mu);
        active[slot] = false, cv.notify_all();
    }
    void quiesce() {
        {
            ULock lk(mu);
            accepting = false;
            cv.wait(lk, [this] { return std::ranges::none_of(active, std::identity{}); });
        }
        engine->quiesce();
    }
};
constexpr auto svc = [](void* ctx) noexcept -> SchedulerService& {
    return *static_cast<SchedulerService*>(ctx);
};
constexpr auto invoke = [](Err* err, auto&& fn) noexcept -> int {
    try {
        return fn(), SGLANG_SCHEDULER_OK;
    } catch (...) {
        return batch_exception(std::current_exception(), err);
    }
};
struct SlotGuard {
    SchedulerService* s;
    int slot;
    SlotGuard(SchedulerService* owner, int sl) : s(owner), slot(sl) {
    }
    SlotGuard(const SlotGuard&) = delete;
    SlotGuard& operator=(const SlotGuard&) = delete;
    SlotGuard(SlotGuard&&) = delete;
    SlotGuard& operator=(SlotGuard&&) = delete;
    ~SlotGuard() {
        s->complete(slot);
    }
};
std::vector<BatchPrompt> prepare_prompts(const SchedulerService& owner, const void* inst,
                                         const BatchPrompt* prompts, Sz n) {
    std::vector<BatchPrompt> reqs(prompts, prompts + n);
    for (auto& p : reqs) {
        chk(!p.prompt.empty(), "Expected model options and prompt tokens");
        chk((!p.model_media && !p.model_constraint && (inst == nullptr)) ||
                inst == owner.prov.model_instance,
            "Opaque request handles belong to another model instance");
        chk(!owner.dep || p.options.prefix_cache_salt.size() <= decoder_prefix_max_salt_bytes,
            "Invalid DEP route strings");
        if (!owner.dep && owner.config.prefix_cache_enabled != 0)
            p.model_cache_keys = make_model_cache_keys(owner.prov, p.model_media.get());
    }
    return reqs;
}
EngineCallbacks make_callbacks(const SglangSchedulerRunCbV1* cb) {
    EngineCallbacks ecb;
    ecb.buffer_decode = cb->buffer_decode != 0, ecb.per_token = cb->per_token != 0,
    ecb.indexed = cb->indexed != 0;
    if (cb->is_cancelled != nullptr)
        ecb.is_cancelled = [cb] { return cb->is_cancelled(cb->ctx) != 0; };
    if (cb->on_admitted != nullptr)
        ecb.on_admitted = [cb](Sz c) { return cb->on_admitted(cb->ctx, c) != 0; };
    if (cb->on_output != nullptr)
        ecb.on_output = [cb](Sz i, const DecoderResult& r, bool fin) {
            return cb->on_output(cb->ctx, i, &r, static_cast<int>(fin)) != 0;
        };
    return ecb;
}
int generate_req(void* ctx, int32_t slot, const void* inst, const BatchPrompt* prompts, Sz n,
                 const SglangSchedulerRunCbV1* cb, int* completed, Err* err) noexcept {
    return invoke(err, [&] {
        chk((ctx != nullptr) && (prompts != nullptr) && (cb != nullptr) && (completed != nullptr) &&
                n > 0 && n <= decoder_batch_max_lanes && (cb->indexed != 0 || n == 1),
            "Invalid generation scheduler submission");
        auto& owner = svc(ctx);
        auto reqs = prepare_prompts(owner, inst, prompts, n);
        owner.begin(slot);
        const SlotGuard guard{&owner, slot};
        auto const ticket = owner.engine->submit(reqs);
        const auto ecb = make_callbacks(cb);
        bool ok = false;
        try {
            ok = owner.engine->generate(slot, reqs, ticket, ecb);
        } catch (...) {
            if (ticket)
                owner.engine->cancel_ticket(ticket), owner.engine->drain_ticket(ticket);
            throw;
        }
        if (ticket) {
            if (!ok)
                owner.engine->cancel_ticket(ticket);
            owner.engine->drain_ticket(ticket);
        }
        *completed = static_cast<int>(ok);
    });
}
int quiesce_svc(void* ctx, Err* err) noexcept {
    return invoke(err, [&] { svc(ctx).quiesce(); });
}
int wait_gen_cb(void* ctx, U64 since, U64 dead, int (*can)(void*), void* cctx, int* out,
                Err* err) noexcept {
    return invoke(err, [&] {
        *out = svc(ctx).engine->wait_for_generation(time_from_ns(since), time_from_ns(dead),
                                                    [can, cctx] { return can && can(cctx); });
    });
}
constexpr SglangServiceHooksV1 kHooks(
    sizeof(SglangServiceHooksV1),
    [](void* ctx, const SglangCompositionV1*, Err* err) noexcept {
        return invoke(err, [&] {
            auto& s = svc(ctx);
            const Lock lk(s.mu);
            s.engine->rethrow_failure(), s.accepting = true;
        });
    },
    nullptr, quiesce_svc,
    [](void* ctx) noexcept { return static_cast<int>(svc(ctx).engine->ready()); });
constexpr SglangGenerationSchedulerV1 kApi(
    sizeof(SglangGenerationSchedulerV1),
    [](void* ctx) noexcept -> const SglangSchedulerConfigV1* { return &svc(ctx).config; },
    generate_req, [](void* ctx) noexcept { svc(ctx).engine->notify_abort(); },
    [](void* ctx, BatchRuntimeState* out, Err* err) noexcept {
        return invoke(err, [&] { *out = svc(ctx).engine->runtime_state(); });
    },
    [](void* ctx, Err* err) noexcept {
        return invoke(err, [&] { svc(ctx).engine->rethrow_failure(); });
    },
    wait_gen_cb,
    [](void* ctx, BatchMetrics* out, Err* err) noexcept {
        return invoke(err, [&] { *out = svc(ctx).engine->metrics(); });
    },
    [](void* ctx, int* out, Err* err) noexcept {
        return invoke(err, [&] { *out = svc(ctx).engine->reset_prefix_cache(); });
    },
    [](void* ctx, SglangStringV1 name, Sz iters, int* out, Err* err) noexcept {
        return invoke(
            err, [&] { *out = svc(ctx).engine->start_profile(Str(name.data, name.size), iters); });
    },
    [](void* ctx, BatchProfile* out, int* present, Err* err) noexcept {
        return invoke(err, [&] {
            if (auto prof = svc(ctx).engine->stop_profile())
                *out = std::move(*prof), *present = 1;
            else
                *present = 0;
        });
    },
    quiesce_svc);
template <typename Api> const Api& table(SglangCapabilityV1 cap, Sz min_size = sizeof(Api)) {
    const auto* ptr = static_cast<const Api*>(cap.api);
    chk(ptr && ptr->struct_size >= min_size,
        "Invalid generation scheduler dependency function table");
    return *ptr;
}
SglangCapabilityV1 resolve(const SglangHostV1& host, const char* name) {
    SglangCapabilityV1 cap{};
    Err err{};
    return chk_run(host.resolve(host.context, name, &cap, &err) == 0, err.message), cap;
}
const void* validate_model(SglangCapabilityV1 model, SglangCapabilityV1 batch) {
    constexpr auto kIdSize =
        offsetof(SglangModelV1, instance_identity) + sizeof(SglangModelV1::instance_identity);
    const auto& m_api = table<SglangModelV1>(model, kIdSize);
    const auto& b_api = table<SglangModelBatchV1>(batch);
    chk((m_api.instance_identity != nullptr) && (b_api.instance_identity != nullptr),
        "Incomplete model instance identity");
    const void* inst = m_api.instance_identity(model.context);
    chk((inst != nullptr) && inst == b_api.instance_identity(batch.context),
        "Model and model batch capabilities must share one instance");
    if (b_api.struct_size >= offsetof(SglangModelDepBatchV1, capabilities)) {
        const auto& d = *static_cast<const SglangModelDepBatchV1*>(batch.api);
        chk((b_api.backend != nullptr) && (b_api.session_release != nullptr) &&
                (d.session_create_dep != nullptr) && (d.admit_rank != nullptr) &&
                (d.cancel_rank != nullptr) && (d.advance_wave != nullptr),
            "Incomplete model DEP batch capability");
        return inst;
    }
    chk((b_api.backend != nullptr) && (b_api.session_create != nullptr) &&
            (b_api.session_release != nullptr) && (b_api.admit != nullptr) &&
            (b_api.cancel != nullptr) && (b_api.advance != nullptr) &&
            (b_api.request_device_allocation_bytes != nullptr) &&
            (b_api.release_retired_allocations != nullptr) &&
            (b_api.prefix_cache_stats != nullptr) && (b_api.reset_prefix_cache != nullptr) &&
            (b_api.available != nullptr),
        "Incomplete model batch capability");
    return inst;
}
constexpr SglangCapabilitySpecV1 kCaps[]{
    {SGLANG_GENERATION_SCHEDULER_CAPABILITY, SGLANG_GENERATION_SCHEDULER_VERSION},
};
constexpr SglangDependencyV1 kDeps[]{
    {SGLANG_MODEL_CAPABILITY, "^1.0.0"},
    {SGLANG_MODEL_BATCH_CAPABILITY, "^2.0.0"},
    {SGLANG_SEQUENCE_CACHE_CAPABILITY, "^2.0.0"},
    {SGLANG_SERVICE_CONTROL_CAPABILITY, "^1.0.0"},
};
constexpr SglangPluginV1 kPlugin(
    SGLANG_PLUGIN_ABI_V1, sizeof(SglangPluginV1), "generation-scheduler",
    SGLANG_GENERATION_SCHEDULER_VERSION, kCaps, std::size(kCaps), kDeps, std::size(kDeps),
    [](const SglangHostV1* host, const SglangPluginArgsV1* args, void** instance,
       Err* err) noexcept {
        return invoke(err, [&] {
            const auto opt = parse_options(*args);
            const auto model = resolve(*host, SGLANG_MODEL_CAPABILITY);
            const auto batch = resolve(*host, SGLANG_MODEL_BATCH_CAPABILITY);
            const auto* inst = validate_model(model, batch);
            const auto cache = resolve(*host, SGLANG_SEQUENCE_CACHE_CAPABILITY);
            const auto ctrl = resolve(*host, SGLANG_SERVICE_CONTROL_CAPABILITY);
            table<SglangSequenceCacheV1>(cache);
            const auto& c_api = table<SglangServiceControlV1>(ctrl);
            chk(c_api.add_hooks && c_api.remove_hooks, "Incomplete service-control capability");
            auto st = std::make_unique<SchedulerService>(
                opt, SchedulerProviders(batch, cache, inst), ctrl);
            Err reg_err{};
            chk_run(c_api.add_hooks(ctrl.context, &kHooks, st.get(), &st->reg, &reg_err) == 0,
                    reg_err.message);
            *instance = st.release();
        });
    },
    [](void* instance, Err* err) noexcept {
        auto* st = static_cast<SchedulerService*>(instance);
        const auto& c_api = *static_cast<const SglangServiceControlV1*>(st->control.api);
        if (const auto status = quiesce_svc(st, err); status != SGLANG_SCHEDULER_OK)
            return status;
        if (c_api.remove_hooks(st->control.context, st->reg, err) != 0)
            return SGLANG_SCHEDULER_ERROR;
        return delete st, SGLANG_SCHEDULER_OK;
    },
    [](void* instance, const char* name, SglangCapabilityV1* cap, Err* err) noexcept {
        if (Sv(name) == SGLANG_GENERATION_SCHEDULER_CAPABILITY)
            return *cap = {&kApi, instance}, SGLANG_SCHEDULER_OK;
        return set_batch_error(err, "Unknown generation scheduler capability"),
               SGLANG_SCHEDULER_INVALID;
    },
    [](const SglangPluginArgsV1* args, Err* err) noexcept {
        return invoke(err, [&] { static_cast<void>(parse_options(*args)); });
    },
    nullptr);
}
}
extern "C" const SglangPluginV1* sglang_plugin_v1() {
    return &sglang::server::kPlugin;
}
