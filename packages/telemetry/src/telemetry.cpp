#include "sglang/telemetry.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
namespace {
using Clock = std::chrono::steady_clock;
using U32 = std::uint32_t;
using U64 = std::uint64_t;
using Lock = std::scoped_lock<std::mutex>;
using Err = SglangErrorV1;
struct Counts {
    U64 req = 0;
    U64 err = 0;
    U64 act = 0;
    U64 rej = 0;
    U64 first_ns = 0;
    U64 last_ns = 0;
    double lat_ns = 0;
};
struct Epoch {
    std::vector<std::pair<std::string, std::string>> names;
    std::vector<SglangPackageVersionV1> vers;
    U64 warm_until = 0;
    std::optional<U64> upd_beg;
    std::optional<U64> upd_end;
    Counts total{};
    Counts steady{};
    Counts update{};
    Counts warm{};
};
struct Telemetry {
    Clock::time_point origin = Clock::now();
    std::mutex mu;
    std::map<U64, Epoch> epochs;
    U64 act = 0;
    std::size_t snaps = 0;
};
struct Snapshot {
    Telemetry* owner;
    std::vector<SglangTelemetryEpochStatsV1> epochs;
};
int fail(Err* e, std::string_view m) noexcept {
    if (e != nullptr) {
        const auto n = std::min(m.size(), sizeof(e->message) - 1);
        std::copy_n(m.begin(), n, e->message), e->message[n] = '\0';
    }
    return 1;
}
constexpr auto now_ns = [](const Telemetry& t) noexcept {
    return static_cast<U64>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t.origin).count());
};
void finish(Counts& c, const SglangTelemetryTicketV1& tk, bool bad, U64 now, bool disc) noexcept {
    if (--c.act, disc)
        return;
    c.first_ns = c.req == 0 ? tk.admitted_ns : std::min(c.first_ns, tk.admitted_ns),
    c.last_ns = std::max(c.last_ns, now), ++c.req, c.err += static_cast<U64>(bad),
    c.lat_ns += static_cast<double>(now - tk.admitted_ns);
}
void complete_cb(void* ctx, const SglangTelemetryTicketV1* tk, int bad, int disc) noexcept {
    auto& t = *static_cast<Telemetry*>(ctx);
    const Lock lk(t.mu);
    auto& ep = t.epochs.at(tk->generation);
    const auto now = now_ns(t);
    finish(ep.total, *tk, bad != 0, now, disc != 0);
    finish(tk->window != 0 ? ep.warm : ep.steady, *tk, bad != 0, now, disc != 0);
    --t.act;
}
constexpr auto win = [](const Counts& c, U64 dur_ns) noexcept {
    const auto d = static_cast<double>(dur_ns) / 1e9;
    const auto r = static_cast<double>(c.req);
    return SglangTelemetryWindowV1(c.req, c.err, c.act, c.rej, d, d > 0 ? r / d : 0,
                                   c.req ? c.lat_ns / r / 1e6 : 0);
};
int tel_snap(void* ctx, SglangTelemetrySnapshotV1* out, Err* e) noexcept {
    auto& t = *static_cast<Telemetry*>(ctx);
    *out = {};
    try {
        const Lock lk(t.mu);
        const auto now = now_ns(t);
        auto sn = std::make_unique<Snapshot>(&t, std::vector<SglangTelemetryEpochStatsV1>{});
        sn->epochs.reserve(t.epochs.size());
        for (const auto& [gen, ep] : t.epochs) {
            const auto el = ep.upd_beg ? ep.upd_end.value_or(now) - *ep.upd_beg : 0;
            sn->epochs.push_back(SglangTelemetryEpochStatsV1(
                gen, ep.vers.data(), ep.vers.size(),
                win(ep.total, ep.total.last_ns - ep.total.first_ns),
                win(ep.steady, ep.steady.last_ns - ep.steady.first_ns), win(ep.update, el),
                win(ep.warm, ep.warm.last_ns - ep.warm.first_ns)));
        }
        const auto* data = sn->epochs.data();
        const auto n = sn->epochs.size();
        *out = SglangTelemetrySnapshotV1(sn.release(), data, n, [](void* p) noexcept {
            auto s = std::unique_ptr<Snapshot>(static_cast<Snapshot*>(p));
            auto& o = *s->owner;
            s.reset();
            const Lock g(o.mu);
            --o.snaps;
        });
        return ++t.snaps, 0;
    } catch (const std::exception& ex) {
        return fail(e, ex.what());
    }
}
int tel_pub(void* ctx, const SglangCompositionV1* c, U32 warm_s, Err* e) noexcept {
    auto& t = *static_cast<Telemetry*>(ctx);
    try {
        const Lock lk(t.mu);
        if (!t.epochs.empty() && c->generation <= t.epochs.rbegin()->first)
            return fail(e, "Telemetry generation must increase on publication");
        auto* prior = t.epochs.empty() ? nullptr : &t.epochs.rbegin()->second;
        auto& ep = t.epochs[c->generation];
        ep.names.reserve(c->package_count), ep.vers.reserve(c->package_count);
        for (std::size_t i = 0; i < c->package_count; ++i)
            ep.names.emplace_back(c->packages[i].name, c->packages[i].version);
        for (const auto& [nm, vr] : ep.names)
            ep.vers.push_back({nm.c_str(), vr.c_str()});
        const auto now = now_ns(t);
        ep.warm_until = now + (U64{1'000'000'000} * warm_s);
        if ((prior != nullptr) && prior->upd_beg)
            prior->upd_end = now;
        return 0;
    } catch (const std::exception& ex) {
        return fail(e, ex.what());
    }
}
constexpr SglangTelemetryV1 kApi(
    sizeof(SglangTelemetryV1), tel_snap, tel_pub,
    [](void* ctx, U64 gen) noexcept {
        auto& t = *static_cast<Telemetry*>(ctx);
        const Lock lk(t.mu);
        if (const auto it = t.epochs.find(gen); it != t.epochs.end() && !it->second.upd_beg)
            it->second.upd_beg = now_ns(t);
    },
    [](void* ctx, U64 gen, SglangTelemetryTicketV1* tk, Err* e) noexcept -> int {
        auto& t = *static_cast<Telemetry*>(ctx);
        const Lock lk(t.mu);
        const auto it = t.epochs.find(gen);
        if (it == t.epochs.end() || it->second.upd_beg)
            return fail(e, "Telemetry epoch is closed to admission");
        const auto now = now_ns(t);
        const auto warm = static_cast<U32>(now < it->second.warm_until);
        return ++it->second.total.act, ++(warm ? it->second.warm : it->second.steady).act, ++t.act,
               *tk = {gen, now, warm}, 0;
    },
    complete_cb,
    [](void* ctx, U64 gen) noexcept {
        auto& t = *static_cast<Telemetry*>(ctx);
        const Lock lk(t.mu);
        if (const auto it = t.epochs.find(gen); it != t.epochs.end()) {
            auto& ep = it->second;
            ++ep.total.rej;
            auto& open = now_ns(t) < ep.warm_until ? ep.warm : ep.steady;
            ++(ep.upd_beg ? ep.update : open).rej;
        }
    });
constexpr SglangCapabilitySpecV1 kCaps[]{{SGLANG_TELEMETRY_CAPABILITY, SGLANG_TELEMETRY_VERSION}};
constexpr SglangPluginV1 kPlugin(
    SGLANG_PLUGIN_ABI_V1, sizeof(SglangPluginV1), "telemetry", SGLANG_TELEMETRY_VERSION, kCaps, 1,
    nullptr, 0,
    [](const SglangHostV1*, const SglangPluginArgsV1*, void** inst, Err* e) noexcept -> int {
        try {
            return *inst = new Telemetry, 0;
        } catch (const std::exception& ex) {
            return fail(e, ex.what());
        }
    },
    [](void* inst, Err* e) noexcept -> int {
        auto* t = static_cast<Telemetry*>(inst);
        {
            const Lock lk(t->mu);
            if (t->act || t->snaps)
                return fail(e, "Telemetry still owns active tickets or snapshots");
        }
        return delete t, 0;
    },
    [](void* inst, const char* name, SglangCapabilityV1* cap, Err* e) noexcept {
        if (std::string_view(name) == SGLANG_TELEMETRY_CAPABILITY)
            return *cap = {&kApi, inst}, 0;
        return fail(e, "Unknown telemetry capability");
    },
    nullptr, nullptr);
}
extern "C" const SglangPluginV1* sglang_plugin_v1() {
    return &kPlugin;
}
