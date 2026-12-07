#include "sglang/service_control.h"
#include "sglang/telemetry.h"
#include <algorithm>
#include <atomic>
#include <charconv>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <ranges>
#include <string_view>
#include <vector>
namespace {
using U32 = std::uint32_t;
using U64 = std::uint64_t;
using Sv = std::string_view;
using Lock = std::scoped_lock<std::mutex>;
using ULock = std::unique_lock<std::mutex>;
using Err = SglangErrorV1;
constexpr U32 kRep = 1;
constexpr U32 kBad = 2;
constexpr U32 kDisc = 4;
struct Hook {
    U64 id = 0;
    SglangServiceHooksV1 cb{};
    void* ctx = nullptr;
    bool pend = false;
    int cmode = -1;
};
struct Service {
    SglangTelemetryV1 tel;
    void* tctx;
    U32 warm_s = 30;
    std::mutex mu;
    std::condition_variable idle;
    std::vector<Hook> hooks;
    U64 gen = 0;
    U64 nid = 0;
    U64 act = 0;
    U64 rdy = 0;
    U32 phase = SGLANG_SERVICE_OFFLINE;
    bool trans = false;
};
struct Receipt {
    Service& svc;
    SglangTelemetryTicketV1 tk{};
    std::atomic<U64> refs{1};
    std::atomic<U32> fl{0};
};
int fail(Err* e, Sv m) noexcept {
    if (e != nullptr) {
        const auto n = std::min(m.size(), sizeof(e->message) - 1);
        std::copy_n(m.begin(), n, e->message), e->message[n] = '\0';
    }
    return 1;
}
constexpr auto busy = [](const Service& s) noexcept {
    return s.trans || std::ranges::any_of(s.hooks, &Hook::pend);
};
void rrel(void* p) noexcept {
    auto* r = static_cast<Receipt*>(p);
    if (r->refs.fetch_sub(1, std::memory_order_acq_rel) != 1)
        return;
    auto& s = r->svc;
    const auto f = r->fl.load(std::memory_order_relaxed);
    const Lock lk(s.mu);
    s.tel.complete(s.tctx, &r->tk, static_cast<int>((f & kRep) == 0 || (f & kBad) != 0),
                   static_cast<int>((f & kDisc) != 0));
    delete r;
    if (--s.act == 0)
        s.idle.notify_all();
}
int admit(void* ctx, SglangServiceReceiptV1* out, Err* e) noexcept {
    auto& s = *static_cast<Service*>(ctx);
    *out = {};
    try {
        const Lock lk(s.mu);
        if (s.phase != SGLANG_SERVICE_ACTIVE)
            return SGLANG_SERVICE_UNAVAILABLE;
        auto r = std::make_unique<Receipt>(s);
        if (s.tel.admit(s.tctx, s.gen, &r->tk, e) != 0)
            return SGLANG_SERVICE_ERROR;
        ++s.act;
        *out = SglangServiceReceiptV1(
            r.release(),
            [](void* p) noexcept {
                static_cast<Receipt*>(p)->refs.fetch_add(1, std::memory_order_relaxed);
            },
            rrel,
            [](void* p, int bad) noexcept {
                static_cast<Receipt*>(p)->fl.fetch_or(kRep | (bad ? kBad : 0),
                                                      std::memory_order_relaxed);
            },
            [](void* p) noexcept {
                static_cast<Receipt*>(p)->fl.fetch_or(kDisc, std::memory_order_relaxed);
            });
        return SGLANG_SERVICE_ADMITTED;
    } catch (const std::exception& ex) {
        return fail(e, ex.what()), SGLANG_SERVICE_ERROR;
    }
}
int ready(void* ctx) noexcept {
    auto& s = *static_cast<Service*>(ctx);
    ULock lk(s.mu);
    if (s.phase != SGLANG_SERVICE_ACTIVE)
        return 0;
    ++s.rdy, lk.unlock();
    const bool ok = std::ranges::all_of(s.hooks, [](const Hook& h) noexcept {
        try {
            return !h.cb.ready || h.cb.ready(h.ctx) != 0;
        } catch (...) {
            return false;
        }
    });
    lk.lock();
    if (--s.rdy == 0)
        s.idle.notify_all();
    return static_cast<int>(ok && s.phase == SGLANG_SERVICE_ACTIVE);
}
int add_hooks(void* ctx, const SglangServiceHooksV1* hk, void* hctx, U64* reg, Err* e) noexcept {
    auto& s = *static_cast<Service*>(ctx);
    try {
        const Lock lk(s.mu);
        if (hk->struct_size < sizeof(*hk) || ((hk->open == nullptr) && (hk->close == nullptr) &&
                                              (hk->quiesce == nullptr) && (hk->ready == nullptr)))
            return fail(e, "Invalid service lifecycle hooks");
        if (s.phase == SGLANG_SERVICE_ACTIVE || busy(s))
            return fail(e, "Cannot register service hooks during activity or drain");
        if (s.nid == std::numeric_limits<U64>::max())
            return fail(e, "Service hook registration space exhausted");
        return s.hooks.push_back({++s.nid, *hk, hctx}), *reg = s.nid, 0;
    } catch (const std::exception& ex) {
        return fail(e, ex.what());
    }
}
int rm_hooks(void* ctx, U64 reg, Err* e) noexcept {
    auto& s = *static_cast<Service*>(ctx);
    const Lock lk(s.mu);
    if (s.phase == SGLANG_SERVICE_ACTIVE || busy(s))
        return fail(e, "Cannot remove service hooks during activity or drain");
    const auto it = std::ranges::find(s.hooks, reg, &Hook::id);
    return it == s.hooks.end() ? fail(e, "Unknown service lifecycle registration")
                               : (s.hooks.erase(it), 0);
}
int lc_before(void* ctx, int down, Err* e) noexcept {
    auto& s = *static_cast<Service*>(ctx);
    ULock lk(s.mu);
    if (s.trans)
        return fail(e, "Service lifecycle transition is already running");
    s.trans = true, s.phase = (down != 0) ? SGLANG_SERVICE_STOPPING : SGLANG_SERVICE_DRAINING;
    if (s.gen != 0)
        s.tel.begin_update(s.tctx, s.gen);
    int rc = 0;
    try {
        const int mode = static_cast<int>(down != 0);
        s.idle.wait(lk, [&] { return s.rdy == 0; }), lk.unlock();
        for (auto& h : std::views::reverse(s.hooks))
            if (h.pend && h.cmode < mode)
                ((h.cb.close != nullptr) ? h.cb.close(h.ctx, mode) : void()), h.cmode = mode;
        lk.lock(), s.idle.wait(lk, [&] { return s.act == 0; }), lk.unlock();
        for (auto& h : std::views::reverse(s.hooks)) {
            if (!h.pend)
                continue;
            if ((h.cb.quiesce != nullptr) && h.cb.quiesce(h.ctx, e) != 0) {
                rc = 1;
                break;
            }
            h.pend = false;
        }
    } catch (...) {
        rc = fail(e, "Service drain callback threw an exception");
    }
    if (!lk.owns_lock())
        lk.lock();
    s.trans = false;
    if (rc == 0 && down == 0)
        s.phase = SGLANG_SERVICE_OFFLINE;
    return rc;
}
int lc_after(void* ctx, const SglangCompositionV1* comp, Err* e) noexcept {
    auto& s = *static_cast<Service*>(ctx);
    ULock lk(s.mu);
    if (s.phase == SGLANG_SERVICE_ACTIVE || busy(s))
        return fail(e, "Service hooks still need quiescence before activation");
    s.trans = true, lk.unlock();
    int rc = 0;
    try {
        for (auto& h : s.hooks) {
            h.pend = true;
            h.cmode = -1;
            if ((h.cb.open != nullptr) && h.cb.open(h.ctx, comp, e) != 0) {
                rc = 1;
                break;
            }
        }
    } catch (...) {
        rc = fail(e, "Service open callback threw an exception");
    }
    lk.lock();
    if (rc == 0)
        rc = s.tel.publish(s.tctx, comp, s.warm_s, e);
    if (rc == 0)
        s.gen = comp->generation, s.phase = SGLANG_SERVICE_ACTIVE;
    return s.trans = false, rc;
}
int start(const SglangHostV1* host, const SglangPluginArgsV1* args, void** inst, Err* e) noexcept {
    U32 warm = 30;
    bool seen = false;
    constexpr Sv opt = "--service-warm-seconds=";
    for (int i = 0; i < args->argc; ++i) {
        auto a = Sv(args->argv[i]);
        if (!a.starts_with(opt))
            continue;
        a.remove_prefix(opt.size());
        const auto r = std::from_chars(a.data(), a.data() + a.size(), warm);
        if (seen || r.ec != std::errc{} || r.ptr != a.data() + a.size())
            return fail(e, "Expected one unsigned integer in --service-warm-seconds=N");
        seen = true;
    }
    SglangCapabilityV1 cap{};
    if (host->resolve(host->context, SGLANG_TELEMETRY_CAPABILITY, &cap, e) != 0)
        return 1;
    const auto* a = static_cast<const SglangTelemetryV1*>(cap.api);
    if ((a == nullptr) || a->struct_size < sizeof(*a) || (a->publish == nullptr) ||
        (a->begin_update == nullptr) || (a->admit == nullptr) || (a->complete == nullptr) ||
        (a->record_rejection == nullptr))
        return fail(e, "Invalid telemetry function table");
    try {
        return *inst = new Service{*a, cap.context, warm, {}, {}, {}}, 0;
    } catch (const std::exception& ex) {
        return fail(e, ex.what());
    }
}
constexpr SglangServiceControlV1 kApi(
    sizeof(SglangServiceControlV1), admit, ready, add_hooks, rm_hooks,
    [](void* ctx, SglangServiceStateV1* out) noexcept {
        auto& s = *static_cast<Service*>(ctx);
        const Lock lk(s.mu);
        *out = {s.gen, s.act, s.phase};
    },
    [](void* ctx) noexcept {
        auto& s = *static_cast<Service*>(ctx);
        const Lock lk(s.mu);
        if (s.gen != 0)
            s.tel.record_rejection(s.tctx, s.gen);
    });
constexpr SglangLifecycleV1 kLc(sizeof(SglangLifecycleV1), lc_before, lc_after);
constexpr SglangCapabilitySpecV1 kCaps[]{
    {SGLANG_LIFECYCLE_CAPABILITY, SGLANG_LIFECYCLE_VERSION},
    {SGLANG_SERVICE_CONTROL_CAPABILITY, SGLANG_SERVICE_CONTROL_VERSION},
};
constexpr SglangDependencyV1 kDeps[]{{SGLANG_TELEMETRY_CAPABILITY, "^1.0.0"}};
constexpr SglangPluginV1 kPlugin(
    SGLANG_PLUGIN_ABI_V1, sizeof(SglangPluginV1), "service-control", SGLANG_SERVICE_CONTROL_VERSION,
    kCaps, 2, kDeps, 1, start,
    [](void* ctx, Err* e) noexcept {
        auto* s = static_cast<Service*>(ctx);
        {
            const Lock lk(s->mu);
            if (s->act || s->rdy || !s->hooks.empty() || s->phase == SGLANG_SERVICE_ACTIVE ||
                s->trans)
                return fail(e, "Service still owns activity or registered hooks");
        }
        return delete s, 0;
    },
    [](void* ctx, const char* name, SglangCapabilityV1* cap, Err* e) noexcept {
        const Sv n(name);
        if (n == SGLANG_SERVICE_CONTROL_CAPABILITY)
            return *cap = {&kApi, ctx}, 0;
        if (n == SGLANG_LIFECYCLE_CAPABILITY)
            return *cap = {&kLc, ctx}, 0;
        return fail(e, "Unknown service-control capability");
    },
    nullptr, nullptr);
}
extern "C" const SglangPluginV1* sglang_plugin_v1() {
    return &kPlugin;
}
