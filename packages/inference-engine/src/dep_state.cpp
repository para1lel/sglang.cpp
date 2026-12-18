#include "sglang/inference_engine/detail/dep_state.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <functional>
#include <iterator>
#include <span>
#include <stdexcept>
#include <utility>
namespace sglang::engine::detail {
namespace {
using Clock = EngineService::Clock;
using Lock = std::scoped_lock<std::mutex>;
constexpr int kBasePrefillRows = 2048;
constexpr int kBypassDebtLimit = 65536;
constexpr int kDep8BypassDebtLimit = 524288;
constexpr int kDepMaxMixedCap = 6144;
constexpr int kDepDefaultMaxDebt = 5;
constexpr int kSingleRankHeavyRows = 8192;
constexpr int kSingleRankMinDecodes = 8;
constexpr int kDefaultPrefillFlushCap = 16384;
constexpr int kAsymmetricFlushCap = 8192;
constexpr int kHeavyFlushRows = 6144;
constexpr int kLightFlushRows = 1024;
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
StepNotifier::StepNotifier() : worker_([this] { run(); }) {
}
StepNotifier::~StepNotifier() {
    {
        const Lock lk(mu_);
        stopping_ = true;
    }
    cv_.notify_one();
    if (worker_.joinable())
        worker_.join();
}
void StepNotifier::notify_batch(std::vector<std::shared_ptr<JobSignal>>& sigs) {
    if (sigs.empty())
        return;
    {
        const Lock lk(mu_);
        if (queue_.empty()) {
            queue_.swap(sigs);
        } else {
            queue_.insert(queue_.end(), std::make_move_iterator(sigs.begin()),
                          std::make_move_iterator(sigs.end()));
            sigs.clear();
        }
    }
    cv_.notify_one();
}
void StepNotifier::run() {
    std::vector<std::shared_ptr<JobSignal>> batch;
    batch.reserve(static_cast<std::size_t>(kMaxDepLanes) * static_cast<std::size_t>(kDepRanks));
    for (;;) {
        {
            std::unique_lock lk(mu_);
            cv_.wait(lk, [this] { return stopping_ || !queue_.empty(); });
            if (queue_.empty())
                return;
            batch.swap(queue_);
        }
        for (const auto& s : batch)
            s->cv.notify_one();
        batch.clear();
    }
}
bool DepStepQueue::empty() const noexcept {
    return count == 0;
}
std::size_t DepStepQueue::size() const noexcept {
    return static_cast<std::size_t>(count);
}
DepStep& DepStepQueue::front() noexcept {
    return slots[static_cast<std::size_t>(head)];
}
void DepStepQueue::push_back(DepStep&& s) noexcept {
    const int tail = (head + count) % kCap;
    slots[static_cast<std::size_t>(tail)] = std::move(s);
    ++count;
}
void DepStepQueue::pop_front() noexcept {
    slots[static_cast<std::size_t>(head)] = DepStep{};
    head = (head + 1) % kCap;
    --count;
}
void DepStepQueue::clear() noexcept {
    while (count > 0)
        pop_front();
    head = 0;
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
bool DepJob::has_room() const noexcept {
    return pending_count.load(std::memory_order_acquire) < 2;
}
void DepJob::commit_position(int end) noexcept {
    if (pos < pend)
        bypass_debt = std::max(0, bypass_debt - (end - pos));
    pos = end;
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
void DepJob::push_step_quiet(DepStep&& s) {
    const Lock lk(sig->mu);
    pending.push_back(std::move(s));
    pending_count.store(static_cast<int>(pending.size()), std::memory_order_release);
}
void DepJob::push_step(DepStep&& s) {
    push_step_quiet(std::move(s));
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
int DepRank::pending_prefill_rows(const SchedulerOptions& opt, int& running_requests) const {
    int rows = 0;
    const auto count = [&rows](const DepJob& j, int start) {
        if (start < j.pend && !j.health && !j.cancelled && !j.aborted())
            rows += j.pend - start;
    };
    for (const auto& j : q)
        count(*j, 0);
    for (const auto& j : staging)
        count(*j, std::max(0, j->staging_hit - j->rewind(opt)));
    for (const auto& j : staged_ready)
        count(*j, std::max(0, j->hit - j->rewind(opt)));
    for (const auto& j : lanes)
        if (j) {
            running_requests += static_cast<int>(!j->health);
            count(*j, j->pos);
        }
    return rows;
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
void DepWave::reset(int n) noexcept {
    rank_count = n;
    width = 0;
    pre = 0;
    dec = 0;
    page_ids.clear();
    for (int r = 0; r < n; ++r) {
        plans[r] = {r, lanes[r].data(), 0};
        rows[r] = 0;
    }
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
void DepWave::snapshot_pages() {
    std::size_t total = 0;
    for (int r = 0; r < rank_count; ++r)
        for (std::size_t i = 0; i < plans[r].lane_count; ++i)
            total += lanes[r][i].page_count;
    page_ids.clear();
    if (page_ids.capacity() < total)
        page_ids.reserve(total);
    for (int r = 0; r < rank_count; ++r)
        for (std::size_t i = 0; i < plans[r].lane_count; ++i) {
            const auto& ln = lanes[r][i];
            if (ln.page_count != 0)
                page_ids.insert(page_ids.end(), ln.pages, ln.pages + ln.page_count);
        }
    const int32_t* const base = page_ids.data();
    std::size_t cursor = 0;
    for (int r = 0; r < rank_count; ++r)
        for (std::size_t i = 0; i < plans[r].lane_count; ++i) {
            auto& ln = lanes[r][i];
            ln.pages = ln.page_count != 0 ? base + cursor : nullptr;
            cursor += ln.page_count;
        }
}
namespace {
bool runnable_prefill(const DepJob& j) {
    return j.pos < j.pend && !j.cancelled && j.has_room() && !j.aborted();
}
bool has_decoder(const DepRank& rk) noexcept {
    return std::ranges::any_of(rk.lanes, [](const auto& j) { return j && j->pos >= j->pend; });
}
void plan_mixed(std::span<DepJob*> jobs, DepWave& w, int r, int cap) {
    const int bypass_limit = w.rank_count >= 4 ? kDep8BypassDebtLimit : kBypassDebtLimit;
    std::ranges::sort(jobs, {}, &DepJob::seq);
    while (!jobs.empty() && w.rows[r] < cap) {
        const int available = cap - w.rows[r];
        std::size_t pick = 0;
        int shortest = jobs.front()->pend - jobs.front()->pos;
        for (std::size_t i = 1; i < jobs.size() && shortest > 1; ++i) {
            const int remaining = jobs[i]->pend - jobs[i]->pos;
            if (remaining < shortest)
                pick = i, shortest = remaining;
        }
        int rows = std::min(shortest, available);
        for (std::size_t i = pick; i > 0; --i) {
            const auto& older = *jobs[i - 1];
            if (older.bypass_debt + (2 * rows) > bypass_limit) {
                pick = i - 1;
                rows = std::min(older.pend - older.pos, available);
            }
        }
        w.add(r, *jobs[pick], SGLANG_MODEL_DEP_PHASE_PREFILL, jobs[pick]->pos + rows);
        while (pick > 0) {
            jobs[pick] = jobs[pick - 1];
            jobs[pick]->bypass_debt += 2 * rows;
            --pick;
        }
        jobs = jobs.subspan(1);
    }
}
bool planned_heavy_single_rank(const DepRank& rk, const DepWave& w) noexcept {
    for (std::size_t i = 0; i < w.plans[0].lane_count; ++i) {
        const auto& ln = w.lanes[0][i];
        if (ln.phase != SGLANG_MODEL_DEP_PHASE_PREFILL)
            continue;
        const auto& j = rk.lanes[static_cast<std::size_t>(ln.lane)];
        if (j && j->pend - j->pos > kSingleRankHeavyRows)
            return true;
    }
    return false;
}
struct PrefillPlanMode {
    bool any_decode;
    bool skip_heavy;
};
void plan_prefill_impl(const DepRank& rk, int r, DepWave& w, int pre_cap, PrefillPlanMode mode) {
    if (w.rows[r] >= pre_cap)
        return;
    const bool mixed = mode.any_decode && w.rank_count > 1;
    std::array<DepJob*, kMaxDepLanes> jobs{};
    auto* end = jobs.begin();
    const DepJob* oldest = nullptr;
    for (const auto& j : rk.lanes) {
        if (!j || !runnable_prefill(*j))
            continue;
        if (!mixed && mode.skip_heavy && j->pend - j->pos > kSingleRankHeavyRows)
            continue;
        if (mixed || j->pend - j->pos <= pre_cap)
            *end++ = j.get();
        else if (oldest == nullptr || j->seq < oldest->seq)
            oldest = j.get();
    }
    if (mixed) {
        plan_mixed({jobs.begin(), end}, w, r, pre_cap);
        return;
    }
    std::sort(jobs.begin(), end, [](const DepJob* a, const DepJob* b) {
        return std::pair{a->pend - a->pos, a->seq} < std::pair{b->pend - b->pos, b->seq};
    });
    for (const auto* it = jobs.cbegin(); it != end && w.rows[r] < pre_cap; ++it)
        w.add(r, **it, SGLANG_MODEL_DEP_PHASE_PREFILL,
              std::min((*it)->pend, (*it)->pos + pre_cap - w.rows[r]));
    if (oldest != nullptr && w.rows[r] < pre_cap)
        w.add(r, *oldest, SGLANG_MODEL_DEP_PHASE_PREFILL, oldest->pos + pre_cap - w.rows[r]);
}
bool is_asymmetric_flush(const PrefillCapArgs& args) noexcept {
    const bool wait_urgent =
        args.max_waiting > 0 && args.pressure.max_waiting >= std::max(1, args.max_waiting - 4);
    if (!args.any_decode || wait_urgent || args.pressure.rank_count < args.dp_ranks)
        return false;
    int heavy_flush = 0;
    int light_flush = 0;
    const int n = std::min(args.dp_ranks, kDepRanks);
    for (int r = 0; r < n; ++r) {
        const int rows = args.pressure.rank_rows[static_cast<std::size_t>(r)];
        heavy_flush += static_cast<int>(rows > kHeavyFlushRows);
        light_flush += static_cast<int>(rows < kLightFlushRows);
    }
    return heavy_flush > 0 && heavy_flush * 2 < args.dp_ranks && light_flush > 0;
}
struct PacingState {
    int debt = 0;
    int hold = 0;
};
void finish_wave_pacing(std::span<const DepRank> ranks, const DepWave& w, const DepOptions& opt,
                        PacingState& pacing) noexcept {
    if (w.dec == 0) {
        if (w.width == 0 && (pacing.debt != 0 || pacing.hold != 0) &&
            std::ranges::any_of(ranks, has_decoder))
            return;
        pacing.debt = 0;
        pacing.hold = 0;
        return;
    }
    if (w.rank_count <= 1)
        return;
    if (opt.prefill_interval > 0) {
        pacing.debt = 0;
        if (w.pre > 0)
            pacing.hold = 0;
        return;
    }
    const auto [count, maximum] = dep_planned_prefill_stats(w);
    pacing.debt = dep_next_decode_debt(
        {pacing.debt, w.dec, count, maximum, w.rank_count, opt.max_decode_debt});
}
}
void PrefillPressure::add(const DepRank& rk) {
    int rows = 0;
    for (const auto& j : rk.lanes) {
        if (!j || !runnable_prefill(*j))
            continue;
        rows += std::min(j->pend - j->pos, kDepCtx - rows);
    }
    if (rank_count < kDepRanks)
        rank_rows[static_cast<std::size_t>(rank_count++)] = rows;
    ready += static_cast<int>(rows > 0);
    heavy += static_cast<int>(rows > kBasePrefillRows);
    const int waiting = static_cast<int>(rk.q.size()) + rk.staging_count();
    max_waiting = std::max(max_waiting, waiting);
}
int PrefillPressure::quantile_rows(int dp_ranks) const noexcept {
    if (dp_ranks <= 0 || rank_count < dp_ranks)
        return 0;
    auto sorted = rank_rows;
    const auto n = static_cast<std::size_t>(std::min(dp_ranks, kDepRanks));
    std::sort(sorted.begin(), sorted.begin() + static_cast<std::ptrdiff_t>(n), std::greater<>{});
    return sorted[dp_ranks == 4 ? (n - 1U) / 2U : n / 2U];
}
int dep_prefill_cap(PrefillCapArgs args) noexcept {
    int cap = kBasePrefillRows;
    if (args.prefill_interval > 0 && args.dp_ranks > 1) {
        cap = args.prefill_flush_cap > 0 ? args.prefill_flush_cap : kDefaultPrefillFlushCap;
        if (is_asymmetric_flush(args))
            cap = std::min(cap, kAsymmetricFlushCap);
    } else if (!args.any_decode) {
        cap = 8192;
    } else if (args.mixed_prefill_cap > 0) {
        cap = args.mixed_prefill_cap;
    } else if (args.dp_ranks > 1) {
        if (args.pressure.ready * 2 >= args.dp_ranks)
            cap = args.pressure.heavy * 4 >= 3 * args.dp_ranks ? 4096 : 3072;
        if (args.dp_ranks >= 4) {
            const int q = args.pressure.quantile_rows(args.dp_ranks);
            if (q > kBasePrefillRows) {
                const int rounded = ((q + 511) / 512) * 512;
                cap = std::max(cap, std::min(rounded, kDepMaxMixedCap));
            }
        }
    }
    return std::min(args.max_target_rows, cap);
}
void dep_plan_decode(DepRank& rk, int r, DepWave& w, const DepOptions& opt) {
    const int n = opt.max_lanes;
    const int budget = opt.max_target_rows;
    for (int i = 0; i < n; ++i) {
        const auto& j = rk.lanes[(rk.next + i) % n];
        if (!j)
            continue;
        j->blocked = false;
        if (w.rows[r] >= budget || j->pos < j->pend || !j->has_room())
            continue;
        if (rk.cache.reserve(j->lease, dep_pages_for(j->pos + 1)))
            w.add(r, *j, SGLANG_MODEL_DEP_PHASE_DECODE, j->pos + 1);
        else
            j->blocked = true;
    }
    const int d = opt.mtp_steps;
    if (d == 0)
        return;
    for (std::size_t i = 0; i < w.plans[r].lane_count && w.rows[r] + d <= budget; ++i) {
        auto& ln = w.lanes[r][i];
        auto& j = *rk.lanes[ln.lane];
        const int end = ln.end + d;
        if (j.in.options.max_new_tokens - j.emitted >= 2 && end <= kDepCtx &&
            rk.cache.reserve(j.lease, dep_pages_for(end))) {
            ln.end = end;
            ln.pages = j.lease.pages.data();
            ln.page_count = j.lease.pages.size();
            w.rows[r] += d;
        }
    }
}
void dep_plan_prefill(const DepRank& rk, int r, DepWave& w, int pre_cap, bool any_decode) {
    plan_prefill_impl(rk, r, w, pre_cap, {any_decode, false});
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
    if (w.pre == 0)
        return {};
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
    const int ranks = std::max(1, d.dp_ranks);
    const bool big = d.max_pre_rows > 1024;
    int next = static_cast<int>(d.dec_lanes >= 4 * ranks && big);
    if (d.dec_lanes >= 19 * ranks)
        next = big ? 6 : 4;
    else if (d.dec_lanes >= 14 * ranks)
        next = big ? 4 : 3;
    else if (d.dec_lanes >= 9 * ranks)
        next = big ? 3 : 1;
    if (d.dp_ranks >= 4)
        next = std::min(next, big ? kDepDefaultMaxDebt : 4);
    return d.max_decode_debt >= 0 ? std::min(next, d.max_decode_debt) : next;
}
bool dep_decide_skip_prefill(int dp_ranks, int dec_lanes, PrefillPressure pressure, int& debt,
                             int& hold, int max_hold, CadencePolicy cadence) noexcept {
    if (dp_ranks <= 1 || dec_lanes == 0)
        return debt = 0, hold = 0, false;
    if (cadence.interval > 0) {
        debt = 0;
        if (pressure.ready <= 0) {
            hold = std::min(hold + 1, cadence.interval);
            return true;
        }
        const bool wait_urgent =
            cadence.max_waiting > 0 && pressure.max_waiting >= std::max(1, cadence.max_waiting - 4);
        if (wait_urgent || dec_lanes < dp_ranks * 2 || hold >= cadence.interval) {
            hold = 0;
            return false;
        }
        ++hold;
        return true;
    }
    if (debt > 0)
        return hold = 0, true;
    const int hold_base = dp_ranks == 4 ? 14 : 9;
    if (pressure.ready <= 0 || pressure.heavy * 2 >= dp_ranks || dec_lanes < hold_base * dp_ranks)
        return hold = 0, false;
    const int tier = static_cast<int>(dec_lanes >= (hold_base + 5) * dp_ranks) +
                     static_cast<int>(dec_lanes >= (hold_base + 10) * dp_ranks);
    static constexpr std::array<int, 3> kLim1{3, 5, 6};
    static constexpr std::array<int, 3> kLim2{1, 2, 3};
    int lim = (pressure.ready * 2 >= dp_ranks ? kLim2 : kLim1)[static_cast<std::size_t>(tier)];
    if (max_hold >= 0)
        lim = std::min(lim, max_hold);
    const bool skip = hold < lim;
    return hold = skip ? hold + 1 : 0, skip;
}
void dep_complete_plan(std::span<DepRank> ranks, DepWave& w, const DepOptions& opt,
                       int& decode_debt, int& pre_hold) {
    const bool any_decode = w.dec != 0;
    PrefillPressure pressure;
    if (any_decode && w.rank_count > 1 && (decode_debt == 0 || opt.prefill_interval > 0))
        for (const auto& rk : ranks)
            pressure.add(rk);
    const bool single_heavy_mode =
        any_decode && w.rank_count == 1 && opt.single_rank_heavy_debt > 0;
    if (single_heavy_mode) {
        const int cap = dep_prefill_cap({
            w.rank_count,
            opt.max_target_rows,
            any_decode,
            pressure,
            opt.mixed_prefill_cap,
        });
        plan_prefill_impl(ranks[0], 0, w, cap, {any_decode, decode_debt > 0});
        pre_hold = 0;
        if (planned_heavy_single_rank(ranks[0], w) && w.dec >= kSingleRankMinDecodes)
            decode_debt = opt.single_rank_heavy_debt;
        else if (decode_debt > 0)
            --decode_debt;
    } else if (!any_decode || !dep_decide_skip_prefill(w.rank_count, w.dec, pressure, decode_debt,
                                                       pre_hold, opt.max_prefill_hold,
                                                       {opt.prefill_interval, opt.max_waiting})) {
        const int cap = dep_prefill_cap({
            w.rank_count,
            opt.max_target_rows,
            any_decode,
            pressure,
            opt.mixed_prefill_cap,
            opt.prefill_interval,
            opt.prefill_flush_cap,
            opt.max_waiting,
        });
        for (int r = 0; r < w.rank_count; ++r)
            dep_plan_prefill(ranks[r], r, w, cap, any_decode);
    }
    PacingState pacing{decode_debt, pre_hold};
    finish_wave_pacing(ranks, w, opt, pacing);
    decode_debt = pacing.debt;
    pre_hold = pacing.hold;
    if (w.width != 0)
        for (auto& rk : ranks)
            rk.next = (rk.next + 1) % opt.max_lanes;
}
}
