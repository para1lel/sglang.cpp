#include "sglang/inference_engine/detail/dep_state.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <utility>
namespace sglang::engine::detail {
namespace {
using Clock = EngineService::Clock;
using Lock = std::scoped_lock<std::mutex>;
}
int dep_pages_for(int tok) noexcept {
    return (tok + kDepPageToks - 1) / kDepPageToks;
}
int dep_step_toks(const EngineStep& s) noexcept {
    return static_cast<int>(s.token.has_value()) + s.extra_token_count;
}
void dep_push_hist(std::vector<int>& dst, const EngineStep& s) {
    if (s.token) {
        dst.push_back(*s.token);
        dst.insert(dst.end(), s.extra_tokens.begin(), s.extra_tokens.begin() + s.extra_token_count);
    }
}
std::uint64_t dep_ns_since(Clock::time_point t) noexcept {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t).count());
}
void dep_chk_arg(bool ok, const char* msg) {
    if (!ok)
        throw std::invalid_argument(msg);
}
std::string dep_exception_message(const std::exception_ptr& e) {
    if (!e)
        return {};
    try {
        std::rethrow_exception(e);
    } catch (const std::exception& ex) {
        return ex.what();
    } catch (...) {
        return "Unknown DEP engine error";
    }
}
DepJob::DepJob(std::uint64_t id, EnginePrompt p, int draft, bool h, std::shared_ptr<JobSignal> s)
    : in(std::move(p)), pend(static_cast<int>(in.prompt.size())), seq(id), health(h),
      queued(Clock::now()), sig(std::move(s)) {
    in.options.mtp_steps = draft;
}
bool DepJob::aborted() const {
    return in.abort_ctl && in.abort_ctl(SGLANG_ENGINE_ABORT_QUERY) != 0;
}
int DepJob::rewind(const SchedulerOptions& o) const noexcept {
    return rooted ? std::max(128, o.dep_prefix_rewind) : o.dep_prefix_rewind;
}
int DepJob::pre_rows(int m, const SchedulerOptions& o) const noexcept {
    return pend - m + std::min(m, rewind(o));
}
bool DepJob::has_room() const noexcept {
    return pending_count.load(std::memory_order_acquire) < 2;
}
void DepJob::mark_cancelled() noexcept {
    cancelled = true;
    staging_cancelled.store(true, std::memory_order_release);
}
void DepJob::mark_admitted(int h) {
    {
        const Lock lk(sig->mu);
        hit = h;
        admitted = true;
    }
    sig->cv.notify_one();
}
void DepJob::push_step(DepStep&& s) {
    {
        const Lock lk(sig->mu);
        pending.push_back(std::move(s));
        pending_count.store(static_cast<int>(pending.size()), std::memory_order_release);
    }
    sig->cv.notify_one();
}
void DepJob::set_fin(FinishReason f, bool ret, bool clr) {
    {
        const Lock lk(sig->mu);
        if (clr) {
            pending.clear();
            pending_count.store(0, std::memory_order_release);
        }
        fin = f;
        retired |= ret;
    }
    sig->cv.notify_all();
}
void DepJob::set_err(std::exception_ptr e, bool clr) {
    {
        const Lock lk(sig->mu);
        if (clr) {
            pending.clear();
            pending_count.store(0, std::memory_order_release);
        }
        err = std::move(e);
        retired = true;
    }
    sig->cv.notify_all();
}
DepRank::DepRank(int cap) : cache(cap) {
}
int DepRank::active() const {
    return static_cast<int>(std::ranges::count_if(lanes, [](const auto& j) { return bool(j); }));
}
int DepRank::staging_count() const noexcept {
    return static_cast<int>(staging.size() + staged_ready.size());
}
int DepRank::probe_limit(const DepJob& j) noexcept {
    return j.in.options.score_prompt ? std::clamp(j.in.options.prompt_logprob_start, 1, j.pend) - 1
                                     : j.pend - 1;
}
cache::DepMediaMatch DepRank::probe(const DepJob& j, bool on, int lim) const {
    if (!on)
        return {};
    const int cap = lim < 0 ? probe_limit(j) : lim;
    const auto& salt = j.in.options.prefix_cache_salt;
    return j.rooted ? cache.probe_media(j.in.prompt, salt, cap, j.spans, roots)
                    : cache::DepMediaMatch{cache.probe(j.in.prompt, salt, cap, j.spans), -1};
}
int DepRank::reserve_root(const DepJob& j, int end, int kind) {
    if (const auto f = probe(j, true, end); f.prefix.pages * kDepPageToks == end)
        return ruses[f.slot] = std::max(ruses[f.slot], j.seq), -1;
    int pick = -1;
    for (int s = kind * kPart; s < (kind + 1) * kPart; ++s) {
        if (rpend[s] || s == j.dep_admit.restore_slot)
            continue;
        if (!cache.live(roots[s])) {
            pick = s;
            break;
        }
        if (pick < 0 || ruses[s] < ruses[pick])
            pick = s;
    }
    if (pick >= 0) {
        roots[pick] = {};
        rpend[pick] = true;
    }
    return pick;
}
void DepRank::reserve_media(DepJob& j, int rw) {
    const int first = j.spans.front().offset;
    const std::array ends{
        first / kDepPageToks * kDepPageToks,
        (j.pend - 1) / kDepPageToks * kDepPageToks,
    };
    for (int t = 0; t < SGLANG_MODEL_DEP_CAPTURES_V2; ++t) {
        if (const int end = ends[t]; end > j.hit && (t == 0 || end != ends.front()))
            if (const int s = reserve_root(j, end, t); s >= 0)
                j.mends[t] = end, j.dep_admit.captures[t] = {s, end - std::min(end, rw)};
    }
    if (const int anc = j.spans.back().offset / kDepPageToks * kDepPageToks;
        anc > first && anc > j.hit && anc < ends.back())
        j.anc_slot = reserve_root(j, anc, 2), j.anc_end = anc;
}
void DepRank::pub_root(DepJob& j, int& slot, int end) {
    if (slot < 0 || j.pos < end)
        return;
    const int pg = end / kDepPageToks;
    if (const auto f = probe(j, true, end); f.prefix.pages == pg)
        ruses[f.slot] = std::max(ruses[f.slot], j.seq);
    else
        cache.publish_media(j.lease, j.in.prompt, j.in.options.prefix_cache_salt, end, j.spans),
            roots[slot] = cache.media_root(j.lease, pg), ruses[slot] = j.seq;
    rpend[slot] = false, slot = -1;
}
void DepRank::rel_media(const DepJob& j) {
    if (j.anc_slot >= 0)
        rpend[j.anc_slot] = false;
    for (const auto& c : j.dep_admit.captures)
        if (c.slot >= 0)
            rpend[c.slot] = false;
}
DepWave::DepWave(int n) : rank_count(n) {
    for (int r = 0; r < n; ++r)
        plans[r] = {r, lanes[r].data(), 0};
}
void DepWave::add(int r, const DepJob& j, int ph, int end) {
    const auto& pg = j.lease.pages;
    lanes[r][plans[r].lane_count++] = SglangModelDepLanePlanV2{
        j.lane, ph, j.pos, end, j.hit, j.rbegin, pg.data(), pg.size(),
    };
    ++width;
    rows[r] += end - j.pos;
    ph == SGLANG_MODEL_DEP_PHASE_PREFILL ? (pre += end - j.pos) : ++dec;
}
int dep_choose_rank(const DepJob& j, const std::vector<DepRank>& ranks, int dp_ranks,
                    const SchedulerOptions& opt) {
    if (dp_ranks == 1)
        return 0;
    const auto& sid = j.in.session_id;
    if (!sid.empty())
        for (int r = 0; r < dp_ranks; ++r) {
            const auto hit = [&](const auto& c) {
                return c && !c->cancelled && c->in.session_id == sid;
            };
            if (std::ranges::any_of(ranks[r].lanes, hit) || std::ranges::any_of(ranks[r].q, hit) ||
                std::ranges::any_of(ranks[r].staging, hit) ||
                std::ranges::any_of(ranks[r].staged_ready, hit))
                return r;
        }
    if (j.in.data_parallel_rank >= 0)
        return j.in.data_parallel_rank;
    int aff = static_cast<int>(j.seq % static_cast<std::uint64_t>(dp_ranks));
    if (!sid.empty()) {
        std::uint64_t h = 14695981039346656037ULL;
        for (const unsigned char b : sid)
            h = (h ^ b) * 1099511628211ULL;
        aff = static_cast<int>(h % static_cast<std::uint64_t>(dp_ranks));
    }
    const int ipg = dep_pages_for(j.pend + static_cast<int>(j.in.options.max_new_tokens > 0));
    using Sc = std::tuple<bool, bool, std::uint64_t, std::size_t, std::uint64_t, int, int>;
    std::optional<Sc> best;
    int pick = 0;
    for (int r = 0; r < dp_ranks; ++r) {
        const auto& cur = ranks[r];
        const auto pg = cur.cache.stats();
        const auto h = cur.probe(j, opt.config.prefix_cache_enabled != 0).prefix;
        const std::size_t load = static_cast<std::size_t>(cur.active()) + cur.q.size() +
                                 static_cast<std::size_t>(cur.staging_count());
        std::uint64_t out = cur.qrows;
        for (const auto& c : cur.lanes)
            if (c)
                out += std::max(0, c->pend - c->pos) + opt.dep.mtp_steps + 1;
        const std::uint64_t pre = j.pre_rows(h.pages * kDepPageToks, opt);
        const auto cap_l = static_cast<std::size_t>(opt.dep.max_lanes);
        const std::uint64_t over =
            load >= cap_l ? std::uint64_t{32768} * (load - cap_l + 1) : std::uint64_t{0};
        const std::uint64_t score = (std::uint64_t{4} * pre) + out + (std::uint64_t{2048} * load) +
                                    over + (static_cast<std::uint64_t>(pg.resident_pages) / 64);
        const Sc sc{
            cur.q.size() + static_cast<std::size_t>(cur.staging_count()) >=
                static_cast<std::size_t>(opt.dep_max_waiting),
            ipg - h.pages + h.unpinned > pg.capacity - pg.pinned_pages,
            score,
            load,
            out,
            (r + dp_ranks - aff) % dp_ranks,
            r,
        };
        if (!best || sc < *best)
            best = sc, pick = r;
    }
    return pick;
}
int dep_prefill_cap(PrefillCapArgs args) noexcept {
    static constexpr std::array<int, 5> kCaps{2048, 2048, 3072, 4096, 4096};
    const int idx = args.dp_ranks == 1 ? 0 : std::clamp(args.pre_ranks, 0, 4);
    return std::min(args.max_target_rows,
                    args.any_decode ? kCaps[static_cast<std::size_t>(idx)] : 8192);
}
void dep_plan_prefill(const DepRank& rk, int r, DepWave& w, int pre_cap) {
    if (w.rows[r] >= pre_cap)
        return;
    std::array<const DepJob*, kMaxDepLanes> pre{};
    auto* e = pre.begin();
    for (const auto& j : rk.lanes)
        if (j && j->has_room() && j->pos < j->pend)
            *e++ = j.get();
    std::sort(pre.begin(), e, [pre_cap](const DepJob* x, const DepJob* y) {
        const auto key = [pre_cap](const DepJob* j) {
            const int rem = j->pend - j->pos;
            return std::tuple{rem > pre_cap, rem <= pre_cap ? rem : 0, j->seq};
        };
        return key(x) < key(y);
    });
    for (const auto* it = pre.cbegin(); it != e && w.rows[r] < pre_cap; ++it)
        w.add(r, **it, SGLANG_MODEL_DEP_PHASE_PREFILL,
              std::min((*it)->pend, (*it)->pos + pre_cap - w.rows[r]));
}
DepJob* dep_find_blocked_victim(const DepRank& rk) noexcept {
    DepJob* y = nullptr;
    for (const auto& j : rk.lanes) {
        if (!j)
            continue;
        if (!j->blocked)
            return nullptr;
        if ((y == nullptr) || y->seq < j->seq)
            y = j.get();
    }
    return y;
}
std::pair<int, int> dep_planned_prefill_stats(const DepWave& w) noexcept {
    int n = 0;
    int mx = 0;
    for (int r = 0; r < w.rank_count; ++r) {
        int pr = 0;
        for (std::size_t i = 0; i < w.plans[r].lane_count; ++i)
            pr += w.lanes[r][i].phase == SGLANG_MODEL_DEP_PHASE_PREFILL
                      ? w.lanes[r][i].end - w.lanes[r][i].begin
                      : 0;
        if (pr > 0)
            ++n, mx = std::max(mx, pr);
    }
    return {n, mx};
}
int dep_next_decode_debt(DebtInput d) noexcept {
    if (d.dec_lanes == 0)
        return 0;
    if (d.pre_ranks == 0)
        return std::max(0, d.debt - 1);
    const bool big = d.max_pre_rows > 1024;
    if (d.dec_lanes >= 76)
        return big ? 6 : 4;
    if (d.dec_lanes >= 56)
        return big ? 4 : 3;
    if (d.dec_lanes >= 36)
        return big ? 3 : 1;
    return static_cast<int>(d.dec_lanes >= 16 && d.pre_ranks <= 2 && big);
}
bool dep_decide_skip_prefill(int dp_ranks, int dec_lanes, int ready_pre, int& debt,
                             int& hold) noexcept {
    if (dp_ranks <= 1 || dec_lanes == 0)
        return debt = 0, hold = 0, false;
    if (debt > 0)
        return hold = 0, true;
    if (ready_pre <= 0 || ready_pre >= 3 || dec_lanes < 36)
        return hold = 0, false;
    const int tier = static_cast<int>(dec_lanes >= 56) + static_cast<int>(dec_lanes >= 76);
    static constexpr std::array<int, 3> kLim1{3, 5, 6};
    static constexpr std::array<int, 3> kLim2{1, 2, 3};
    const int lim = (ready_pre == 2 ? kLim2 : kLim1)[static_cast<std::size_t>(tier)];
    const bool skip = hold < lim;
    return hold = skip ? hold + 1 : 0, skip;
}
}
