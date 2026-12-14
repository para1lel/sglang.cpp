#include "sglang/inference_engine/detail/engine.h"
#include <algorithm>
#include <array>
#include <charconv>
#include <climits>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
namespace sglang::engine {
namespace {
using Sz = std::size_t;
using Str = std::string;
using Sv = std::string_view;
using Lock = std::scoped_lock<std::mutex>;
using ULock = std::unique_lock<std::mutex>;
void chk(bool ok, const Str& msg) {
    if (!ok)
        throw std::invalid_argument(msg);
}
int parse_int(Sv name, int lo, Sv arg, int hi) {
    int v = 0;
    if (const auto [ptr, ec] = std::from_chars(arg.begin(), arg.end(), v);
        ec == std::errc{} && ptr == arg.end() && v >= lo && v <= hi)
        return v;
    chk(name != "--prefix-cache-entries", "Only --prefix-cache-entries 0 is supported");
    throw std::invalid_argument(Str(name == "--mtp-k" ? "--mtp-steps" : name) + " must be in [" +
                                std::to_string(lo) + ", " + std::to_string(hi) + ']');
}
SchedulerOptions parse_options(int argc, const char* const* argv) {
    SchedulerOptions o{};
    struct Spec {
        Sv name;
        int* dst;
        int lo;
        int hi;
    };
    const std::array specs{
        Spec{"--max-active", &o.config.max_active, 1, 1024},
        Spec{"--max-num-batched-tokens", &o.config.max_num_batched_tokens, 1, kMaxStepTokens},
        Spec{"--mtp-steps", &o.config.mtp_steps, 0, 5},
        Spec{"--mtp-k", &o.config.mtp_steps, 0, 5},
        Spec{"--prefix-gqa-pages", &o.config.prefix_gqa_pages, 0, INT_MAX},
        Spec{"--prefix-gdn-slots", &o.config.prefix_gdn_slots, 0, INT_MAX},
        Spec{"--prefix-cache-entries", &o.config.prefix_cache_enabled, 0, 0},
        Spec{"--dep-cache-pages", &o.dep.page_capacity, 0, SGLANG_MODEL_DEP_MAX_PAGES_V2},
        Spec{"--dep-max-active", &o.dep.max_lanes, 1, kMaxDepLanes},
        Spec{"--dep-max-target-rows", &o.dep.max_target_rows, 1, 32768},
        Spec{"--dep-max-waiting", &o.dep_max_waiting, 1, 512},
        Spec{"--dep-prefix-rewind", &o.dep_prefix_rewind, 0, 1048576},
        Spec{"--dep-mtp-steps", &o.dep.mtp_steps, 0, 5},
        Spec{"--dep-mixed-prefill-cap", &o.dep.mixed_prefill_cap, 0, 32768},
        Spec{"--dep-max-decode-debt", &o.dep.max_decode_debt, 0, 6},
        Spec{"--dep-max-prefill-hold", &o.dep.max_prefill_hold, 0, 6},
        Spec{"--dep-single-rank-heavy-debt", &o.dep.single_rank_heavy_debt, 0, 6},
        Spec{"--dep-prefill-interval", &o.dep.prefill_interval, 0, 256},
        Spec{"--dep-prefill-flush-cap", &o.dep.prefill_flush_cap, 0, 32768},
    };
    for (int i = 1; i < argc; ++i) {
        const Sv raw(argv[i]);
        const auto eq = raw.find('=');
        const Sv name = eq == Sv::npos ? raw : raw.substr(0, eq);
        if (raw == "--trace-batches") {
            o.config.trace_batches = 1;
        } else if (raw == "--eager") {
            o.config.eager = 1;
        } else if (const auto* sp = std::ranges::find(specs, name, &Spec::name);
                   sp != specs.end()) {
            Sv val;
            if (eq != Sv::npos) {
                val = raw.substr(eq + 1);
            } else {
                chk(i + 1 < argc && !Sv(argv[i + 1]).starts_with("--"),
                    "Missing value for " + Str(name));
                val = argv[++i];
            }
            const int v = parse_int(name, sp->lo, val, sp->hi);
            *sp->dst = v;
            o.frontend_explicit |= name == "--max-active";
            if (name == "--max-num-batched-tokens")
                o.dep.max_target_rows = v;
            if (name == "--mtp-steps" || name == "--mtp-k")
                o.dep.mtp_steps = v;
        }
    }
    o.dep.max_waiting = o.dep_max_waiting;
    return o;
}
}
EngineService::EngineService() = default;
EngineService::~EngineService() = default;
EngineService::Ticket EngineService::submit(int dp_rank, std::vector<EnginePrompt>& prompts) {
    (void)dp_rank;
    (void)prompts;
    return {};
}
void EngineService::cancel_ticket(const Ticket& ticket) noexcept {
    (void)ticket;
}
void EngineService::drain_ticket(const Ticket& ticket) noexcept {
    (void)ticket;
}
std::string EngineService::lmcache_config_json() const {
    return {};
}
void EngineService::validate_args(int argc, const char* const* argv) {
    (void)parse_options(argc, argv);
}
std::unique_ptr<EngineService> EngineService::create(int argc, const char* const* argv,
                                                     ModelProvider prov, KvCacheProvider kv_prov) {
    auto o = parse_options(argc, argv);
    chk(prov.api != nullptr && prov.api->struct_size >= sizeof(SglangModelV2) &&
            prov.ctx != nullptr,
        "Missing V2 model capability");
    const auto* prof = prov.api->profile(prov.ctx);
    chk(prof != nullptr, "Missing V2 model profile");
    std::unique_ptr<EngineService> svc;
    bool dep = false;
    if (prof->model_kind == SGLANG_MODEL_KIND_STANDARD) {
        chk(o.config.max_active <= kMaxBatchLanes && o.config.mtp_steps <= kMaxMtpSteps,
            "Invalid model batch scheduler limits");
        svc = make_batch_engine(prov, o.config);
    } else {
        const auto b = read_model_backend(prov);
        const bool valid_dep =
            b.pp_size == 1 &&
            ((b.tp_size == 1 && (b.dp_size == 4 || b.dp_size == SGLANG_MODEL_DEP_RANKS_V2) &&
              (b.ep_size == 1 || b.ep_size == b.dp_size)) ||
             ((b.tp_size == 2 || b.tp_size == 4) && b.dp_size == 1 &&
              (b.ep_size == 1 || b.ep_size == b.tp_size)));
        chk(valid_dep, "DEP requires PP1 with (TP1,DP4/8,EP1/DP) or (TP2/4,DP1,EP1/TP)");
        const bool graphs = (prof->feature_flags & SGLANG_MODEL_FEAT_DECODE_GRAPHS) != 0U;
        o.config.dp_size = b.dp_size;
        o.config.tp_size = b.tp_size;
        o.config.pp_size = b.pp_size;
        o.config.ep_size = b.ep_size;
        o.config.max_active =
            o.frontend_explicit ? o.config.max_active : (o.dep.max_lanes * b.dp_size);
        o.config.max_num_batched_tokens = o.dep.max_target_rows;
        o.config.eager = static_cast<int32_t>(o.config.eager != 0 || !graphs);
        o.config.mtp_steps = o.dep.mtp_steps;
        o.dep.cuda_graphs = static_cast<int32_t>(o.config.eager == 0);
        dep = true;
        svc = make_dep_engine(prov, kv_prov, b.cache_identity, o);
    }
    svc->cfg_ = o.config;
    svc->dep_ = dep;
    svc->active_.assign(static_cast<Sz>(o.config.max_active), false);
    return svc;
}
void EngineService::open() {
    const Lock lk(mu_);
    rethrow_failure();
    accepting_ = true;
}
bool EngineService::run(int slot, std::vector<EnginePrompt>& prompts, int dp_rank,
                        const EngineCallbacks& ecb) {
    const auto lane_cap = static_cast<Sz>(dep_ ? kMaxDepLanes : kMaxBatchLanes);
    chk(!prompts.empty() && prompts.size() <= lane_cap && (ecb.indexed || prompts.size() == 1),
        "Invalid generation scheduler submission");
    for (const auto& p : prompts) {
        chk(!p.prompt.empty(), "Expected model options and prompt tokens");
        chk(!dep_ || p.options.prefix_cache_salt.size() <= kMaxSaltBytes,
            "Invalid DEP prefix cache salt");
    }
    chk(slot >= 0 && slot < cfg_.max_active, "Invalid generation scheduler slot");
    {
        const Lock lk(mu_);
        if (!accepting_)
            throw std::runtime_error("Generation scheduler is quiescing");
        chk(!active_[slot], "Connection already has a generation scheduler request");
        active_[slot] = true;
    }
    struct Guard {
        EngineService* s;
        int sl;
        Guard(EngineService* svc, int slot_id) : s(svc), sl(slot_id) {
        }
        ~Guard() {
            const Lock lk(s->mu_);
            s->active_[sl] = false;
            s->cv_.notify_all();
        }
        Guard(const Guard&) = delete;
        Guard& operator=(const Guard&) = delete;
        Guard(Guard&&) = delete;
        Guard& operator=(Guard&&) = delete;
    } const guard(this, slot);
    const auto ticket = submit(dp_rank, prompts);
    bool ok = false;
    try {
        ok = run_engine(slot, prompts, ticket, ecb);
    } catch (...) {
        if (ticket)
            cancel_ticket(ticket), drain_ticket(ticket);
        throw;
    }
    if (ticket) {
        if (!ok)
            cancel_ticket(ticket);
        drain_ticket(ticket);
    }
    return ok;
}
void EngineService::quiesce() {
    {
        ULock lk(mu_);
        accepting_ = false;
        cv_.wait(lk, [this] { return std::ranges::none_of(active_, std::identity{}); });
    }
    quiesce_engine();
}
const EngineConfig& EngineService::config() const noexcept {
    return cfg_;
}
}
