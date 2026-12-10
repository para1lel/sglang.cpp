#include "sglang/inference_engine/dep_page_cache.h"
#include "sglang/inference_engine/detail/engine.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <iostream>
#include <iterator>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>
namespace sglang::engine {
namespace {
using namespace std::chrono_literals;
using Clock = EngineService::Clock;
using U64 = std::uint64_t;
using Sz = std::size_t;
using Lock = std::scoped_lock<std::mutex>;
using ULock = std::unique_lock<std::mutex>;
constexpr int kR = SGLANG_MODEL_DEP_RANKS_V2;
constexpr int kPT = cache::dep_page_tokens;
constexpr int kCtx = 1048576;
constexpr auto pages_for = [](int tok) { return (tok + kPT - 1) / kPT; };
constexpr auto step_toks = [](const EngineStep& s) {
    return static_cast<int>(s.token.has_value()) + s.extra_token_count;
};
constexpr auto push_hist = [](std::vector<int>& dst, const EngineStep& s) {
    if (s.token)
        dst.push_back(*s.token), dst.insert(dst.end(), s.extra_tokens.begin(),
                                            s.extra_tokens.begin() + s.extra_token_count);
};
constexpr auto ns_since = [](Clock::time_point t) {
    return static_cast<U64>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t).count());
};
constexpr auto chk_arg = [](bool ok, const char* m) {
    if (!ok)
        throw std::invalid_argument(m);
};
std::string exception_message(const std::exception_ptr& e) {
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
struct JobSignal {
    std::mutex mu;
    std::condition_variable cv;
};
struct DepJob {
    DepJob(U64 id, EnginePrompt p, int draft, bool h, std::shared_ptr<JobSignal> s)
        : in(std::move(p)), pend(static_cast<int>(in.prompt.size())), seq(id), health(h),
          queued(Clock::now()), sig(std::move(s)) {
        in.options.mtp_steps = draft;
    }
    bool aborted() const {
        return in.abort_ctl && in.abort_ctl(SGLANG_ENGINE_ABORT_QUERY) != 0;
    }
    int rewind(const SchedulerOptions& o) const {
        return rooted ? std::max(128, o.dep_prefix_rewind) : o.dep_prefix_rewind;
    }
    int pre_rows(int m, const SchedulerOptions& o) const {
        return pend - m + std::min(m, rewind(o));
    }
    bool has_room() const noexcept {
        return pending_count.load(std::memory_order_acquire) < 2;
    }
    template <class F> void notify_sig(bool all, const F& fn) {
        {
            const Lock lk(sig->mu);
            fn();
        }
        all ? sig->cv.notify_all() : sig->cv.notify_one();
    }
    void mark_admitted(int h) {
        notify_sig(false, [&] { hit = h, admitted = true; });
    }
    void push_step(DepStep&& s) {
        notify_sig(false, [&] {
            pending.push_back(std::move(s));
            pending_count.store(static_cast<int>(pending.size()), std::memory_order_release);
        });
    }
    void set_fin(FinishReason f, bool ret, bool clr = false) {
        notify_sig(true, [&] {
            if (clr)
                pending.clear(), pending_count.store(0, std::memory_order_release);
            fin = f, retired |= ret;
        });
    }
    void set_err(std::exception_ptr e, bool clr = false) {
        notify_sig(true, [&] {
            if (clr)
                pending.clear(), pending_count.store(0, std::memory_order_release);
            err = std::move(e), retired = true;
        });
    }
    EnginePrompt in;
    int pend;
    U64 seq;
    bool health;
    Clock::time_point queued;
    std::shared_ptr<JobSignal> sig;
    std::vector<cache::DepMediaSpan> spans;
    cache::DepPageLease lease;
    SglangModelDepAdmitV2 dep_admit{0, 0, 0, -1, {{-1, 0}, {-1, 0}}};
    std::array<int, SGLANG_MODEL_DEP_CAPTURES_V2> mends{};
    std::vector<int> hist;
    std::deque<DepStep> pending;
    std::atomic<int> pending_count{0};
    std::optional<FinishReason> fin;
    std::exception_ptr err;
    int anc_slot = -1, anc_end = 0, rank = -1, lane = -1, hit = 0, rbegin = 0, pos = 0, emitted = 0;
    U64 est = 0;
    bool rooted = false, admitted = false, cancelled = false, blocked = false, claimed = false,
         retired = false;
};
using DepTicket = std::vector<std::shared_ptr<DepJob>>;
struct DepRank {
    static constexpr int kPart = SGLANG_MODEL_DEP_MEDIA_ROOTS_V2 / SGLANG_MODEL_DEP_CAPTURES_V2;
    static constexpr int kRoots = SGLANG_MODEL_DEP_MEDIA_ROOTS_V2 + kPart;
    explicit DepRank(int cap = 0) : cache(cap) {
    }
    int active() const {
        return static_cast<int>(
            std::ranges::count_if(lanes, [](const auto& j) { return bool(j); }));
    }
    cache::DepMediaMatch probe(const DepJob& j, bool on, int lim = -1) const {
        if (!on)
            return {};
        int cap = lim;
        if (cap < 0)
            cap = j.in.options.score_prompt
                      ? std::clamp(j.in.options.prompt_logprob_start, 1, j.pend) - 1
                      : j.pend - 1;
        const auto& salt = j.in.options.prefix_cache_salt;
        return j.rooted ? cache.probe_media(j.in.prompt, salt, cap, j.spans, roots)
                        : cache::DepMediaMatch{cache.probe(j.in.prompt, salt, cap, j.spans), -1};
    }
    int reserve_root(const DepJob& j, int end, int kind) {
        if (const auto f = probe(j, true, end); f.prefix.pages * kPT == end)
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
    void reserve_media(DepJob& j, int rw) {
        const int first = j.spans.front().offset;
        const std::array ends{first / kPT * kPT, (j.pend - 1) / kPT * kPT};
        for (int t = 0; t < SGLANG_MODEL_DEP_CAPTURES_V2; ++t) {
            if (const int end = ends[t]; end > j.hit && (t == 0 || end != ends.front()))
                if (const int s = reserve_root(j, end, t); s >= 0)
                    j.mends[t] = end, j.dep_admit.captures[t] = {s, end - std::min(end, rw)};
        }
        if (const int anc = j.spans.back().offset / kPT * kPT;
            anc > first && anc > j.hit && anc < ends.back())
            j.anc_slot = reserve_root(j, anc, 2), j.anc_end = anc;
    }
    void pub_root(DepJob& j, int& slot, int end) {
        if (slot < 0 || j.pos < end)
            return;
        const int pg = end / kPT;
        if (const auto f = probe(j, true, end); f.prefix.pages == pg)
            ruses[f.slot] = std::max(ruses[f.slot], j.seq);
        else
            cache.publish_media(j.lease, j.in.prompt, j.in.options.prefix_cache_salt, end, j.spans),
                roots[slot] = cache.media_root(j.lease, pg), ruses[slot] = j.seq;
        rpend[slot] = false, slot = -1;
    }
    void rel_media(const DepJob& j) {
        if (j.anc_slot >= 0)
            rpend[j.anc_slot] = false;
        for (const auto& c : j.dep_admit.captures)
            if (c.slot >= 0)
                rpend[c.slot] = false;
    }
    std::list<std::shared_ptr<DepJob>> q;
    std::array<std::shared_ptr<DepJob>, kMaxDepLanes> lanes;
    cache::DepPageCache cache;
    std::array<cache::DepMediaRoot, kRoots> roots{};
    std::array<U64, kRoots> ruses{};
    std::array<bool, kRoots> rpend{};
    DepRankMetrics cnt{};
    U64 qrows = 0;
    int next = 0;
};
struct DepWave {
    explicit DepWave(int n) : rank_count(n) {
        for (int r = 0; r < n; ++r)
            plans[r] = {r, lanes[r].data(), 0};
    }
    void add(int r, const DepJob& j, int ph, int end) {
        const auto& pg = j.lease.pages;
        lanes[r][plans[r].lane_count++] = SglangModelDepLanePlanV2{
            j.lane, ph, j.pos, end, j.hit, j.rbegin, pg.data(), pg.size(),
        };
        ++width, rows[r] += end - j.pos,
            ph == SGLANG_MODEL_DEP_PHASE_PREFILL ? (pre += end - j.pos) : ++dec;
    }
    std::array<std::array<SglangModelDepLanePlanV2, kMaxDepLanes>, kR> lanes{};
    DepPlans plans{};
    std::array<int, kR> rows{};
    int rank_count = kR, width = 0, pre = 0, dec = 0;
};
struct DepEngine final : EngineService {
    ModelProvider prov;
    const SchedulerOptions opt;
    const int dp_ranks;
    std::vector<DepRank> ranks;
    mutable std::mutex mu;
    mutable std::condition_variable cv;
    std::exception_ptr fail_err;
    bool closing = false, resetting = false, started = false;
    int idle_waiters = 0, health_waiters = 0;
    U64 waves = 0, all_waves = 0, epoch = 0, prof_ep = 0, seq = 0;
    EngineMetrics cnt;
    Clock::time_point last_gen;
    std::optional<EngineProfile> prof;
    Sz prof_lim = 0;
    std::jthread worker;
    DepEngine(ModelProvider p, const SchedulerOptions& o)
        : prov(p), opt(o), dp_ranks(o.config.dp_size), worker([this] { run(); }) {
    }
    ~DepEngine() override {
        {
            const Lock lk(mu);
            closing = true;
        }
        cv.notify_all();
        if (worker.joinable())
            worker.join();
    }
    DepEngine(const DepEngine&) = delete;
    DepEngine& operator=(const DepEngine&) = delete;
    DepEngine(DepEngine&&) = delete;
    DepEngine& operator=(DepEngine&&) = delete;
    void fail(const std::exception_ptr& e) {
        fail_err = e;
        for (auto& r : ranks) {
            for (const auto& j : r.q) {
                if (j->aborted())
                    j->in.abort_ctl(SGLANG_ENGINE_ABORT_FINISH_ABORT);
                j->set_err(e, false);
            }
            r.q.clear(), r.qrows = 0;
            for (auto& j : r.lanes)
                if (j) {
                    const auto job = j;
                    if (job->in.abort_ctl && job->in.abort_ctl(SGLANG_ENGINE_ABORT_FINISH) == 0)
                        job->in.abort_ctl(SGLANG_ENGINE_ABORT_FINISH_ABORT);
                    r.rel_media(*job), r.cache.release(job->lease), job->lane = -1, j.reset();
                    job->set_err(e, true);
                }
        }
        cv.notify_all();
    }
    static void retire(DepModel& m, DepRank& r, DepJob& j) {
        m.retire(j.rank, j.lane), r.rel_media(j), r.cache.release(j.lease),
            r.lanes[std::exchange(j.lane, -1)].reset();
    }
    void remove_waiters() {
        for (auto& r : ranks)
            for (auto it = r.q.begin(); it != r.q.end();) {
                auto& j = **it;
                const bool ab = j.aborted();
                if (!j.cancelled && !ab) {
                    ++it;
                } else {
                    if (ab)
                        j.in.abort_ctl(SGLANG_ENGINE_ABORT_FINISH_ABORT);
                    r.qrows -= j.est, ++r.cnt.cancelled_waiters;
                    j.set_fin(ab ? FinishReason::aborted : FinishReason::cancelled, true);
                    it = r.q.erase(it);
                }
            }
    }
    void cancel_jobs(const DepTicket& t) {
        for (const auto& j : t)
            if (!j->fin && !j->err && !j->claimed)
                j->cancelled = true;
        remove_waiters();
    }
    bool idle() const {
        return std::ranges::all_of(ranks, [](const auto& r) { return r.q.empty() && !r.active(); });
    }
    bool ready_locked() const {
        return started && !closing && !fail_err;
    }
    void notify_idle() const {
        if (idle_waiters > 0 && idle())
            cv.notify_all();
    }
    int choose_rank(const DepJob& j) {
        if (dp_ranks == 1)
            return 0;
        const auto& sid = j.in.session_id;
        if (!sid.empty())
            for (int r = 0; r < dp_ranks; ++r) {
                const auto hit = [&](const auto& c) {
                    return c && !c->cancelled && c->in.session_id == sid;
                };
                if (std::ranges::any_of(ranks[r].lanes, hit) ||
                    std::ranges::any_of(ranks[r].q, hit))
                    return r;
            }
        if (j.in.data_parallel_rank >= 0)
            return j.in.data_parallel_rank;
        int aff = static_cast<int>(j.seq % static_cast<U64>(dp_ranks));
        if (!sid.empty()) {
            U64 h = 14695981039346656037ULL;
            for (const unsigned char b : sid)
                h = (h ^ b) * 1099511628211ULL;
            aff = static_cast<int>(h % static_cast<U64>(dp_ranks));
        }
        const int ipg = pages_for(j.pend + static_cast<int>(j.in.options.max_new_tokens > 0));
        using Sc = std::tuple<bool, bool, U64, Sz, U64, int, int>;
        std::optional<Sc> best;
        int pick = 0;
        for (int r = 0; r < dp_ranks; ++r) {
            const auto& cur = ranks[r];
            const auto pg = cur.cache.stats();
            const auto h = cur.probe(j, opt.config.prefix_cache_enabled != 0).prefix;
            const Sz load = static_cast<Sz>(cur.active()) + cur.q.size();
            U64 out = cur.qrows;
            for (const auto& c : cur.lanes)
                if (c)
                    out += std::max(0, c->pend - c->pos) + opt.dep.mtp_steps + 1;
            const U64 pre = j.pre_rows(h.pages * kPT, opt);
            const auto cap_l = static_cast<Sz>(opt.dep.max_lanes);
            const U64 over = load >= cap_l ? U64{32768} * (load - cap_l + 1) : U64{0};
            const U64 score = (U64{4} * pre) + out + (U64{2048} * load) + over +
                              (static_cast<U64>(pg.resident_pages) / 64);
            const Sc sc{cur.q.size() >= static_cast<Sz>(opt.dep_max_waiting),
                        ipg - h.pages + h.unpinned > pg.capacity - pg.pinned_pages,
                        score,
                        load,
                        out,
                        (r + dp_ranks - aff) % dp_ranks,
                        r};
            if (!best || sc < *best)
                best = sc, pick = r;
        }
        return pick;
    }
    void enqueue(const std::shared_ptr<DepJob>& j) {
        const auto& in = j->in;
        chk_arg(in.data_parallel_rank >= -1 && in.data_parallel_rank < dp_ranks,
                "Invalid DEP data parallel rank");
        chk_arg(in.options.max_new_tokens >= 0 && j->pend > 0, "Invalid DEP target token count");
        read_dep_media(prov, in, j->pend, j->spans, j->rooted);
        const int r = choose_rank(*j);
        auto& o = ranks[r];
        if (j->pend > kCtx || in.options.max_new_tokens > kCtx - j->pend ||
            pages_for(j->pend + in.options.max_new_tokens) > o.cache.stats().capacity) {
            ++o.cnt.capacity_rejections;
            throw CapacityError("DEP request exceeds context or empty-rank page capacity", false);
        }
        if (o.q.size() >= static_cast<Sz>(opt.dep_max_waiting)) {
            ++o.cnt.queue_rejections;
            throw CapacityError("DEP rank admission queue is full", true);
        }
        const auto h = o.probe(*j, opt.config.prefix_cache_enabled != 0).prefix;
        j->est = j->pre_rows(h.pages * kPT, opt), o.q.push_back(j), o.qrows += j->est, j->rank = r,
        o.cnt.routed += static_cast<U64>(!j->health);
    }
    bool admit_job(DepModel& m, int r, DepRank& rk, const std::shared_ptr<DepJob>& j,
                   const cache::DepMediaMatch& match, bool c, int lane) {
        auto& p = j->in;
        p.options.claim_completion = [this, cur = j.get()] {
            const Lock lk(mu);
            if (cur->cancelled || closing)
                return false;
            cur->claimed =
                !cur->in.abort_ctl || cur->in.abort_ctl(SGLANG_ENGINE_ABORT_CLAIM_COMPLETION) != 0;
            return cur->claimed;
        };
        const int rw = j->rewind(opt);
        j->rbegin = j->hit - std::min(j->hit, rw), j->pos = j->rbegin, j->lane = lane;
        j->dep_admit = {j->hit, j->rbegin, static_cast<int32_t>(j->rooted), -1, {{-1, 0}, {-1, 0}}};
        if (match.slot >= 0) {
            rk.ruses[match.slot] = std::max(rk.ruses[match.slot], j->seq);
            if (match.slot < SGLANG_MODEL_DEP_MEDIA_ROOTS_V2 && j->hit <= j->spans.front().offset)
                j->dep_admit.restore_slot = match.slot;
        }
        if (c && j->rooted && p.options.publish_prefix_checkpoints)
            rk.reserve_media(*j, rw);
        try {
            m.admit(r, j->lane, p, j->dep_admit);
            return true;
        } catch (...) {
            rk.rel_media(*j), rk.cache.release(j->lease), j->lane = -1;
            if (p.abort_ctl && p.abort_ctl(SGLANG_ENGINE_ABORT_FINISH) == 0)
                p.abort_ctl(SGLANG_ENGINE_ABORT_FINISH_ABORT),
                    j->set_fin(FinishReason::aborted, true);
            else
                j->set_err(std::current_exception(), false);
            return false;
        }
    }
    void admit(DepModel& m, int r) {
        auto& rk = ranks[r];
        auto* const end = rk.lanes.begin() + opt.dep.max_lanes;
        auto* slot = std::find(rk.lanes.begin(), end, nullptr);
        while (!rk.q.empty() && slot != end) {
            const auto j = rk.q.front();
            const auto& p = j->in;
            const bool c = opt.config.prefix_cache_enabled != 0 && !j->health;
            const auto match = rk.probe(*j, c);
            if (!rk.cache.acquire(
                    match.prefix,
                    pages_for(j->pend + static_cast<int>(p.options.max_new_tokens > 0)),
                    j->lease)) {
                ++cnt.resident_admission_retries;
                break;
            }
            j->hit = match.prefix.pages * kPT, rk.qrows -= j->est, rk.q.pop_front();
            if (p.abort_ctl && p.abort_ctl(SGLANG_ENGINE_ABORT_DISPATCH) == 0) {
                rk.cache.release(j->lease), p.abort_ctl(SGLANG_ENGINE_ABORT_FINISH_ABORT),
                    j->set_fin(FinishReason::aborted, true), ++rk.cnt.cancelled_waiters;
                continue;
            }
            if (!admit_job(m, r, rk, j, match, c, static_cast<int>(slot - rk.lanes.begin())))
                continue;
            j->mark_admitted(j->hit), *slot = j, slot = std::find(std::next(slot), end, nullptr);
            if (!j->health)
                ++rk.cnt.admitted, rk.cnt.queue_wait_ns += ns_since(j->queued),
                    rk.cnt.cache_hits += static_cast<U64>(j->hit != 0),
                    rk.cnt.cache_misses += static_cast<U64>(j->hit == 0),
                    rk.cnt.matched_rows += j->hit, cnt.cache.hits += static_cast<U64>(j->hit != 0),
                    cnt.cache.cached_tokens += j->hit,
                    rk.cnt.max_active_observed = std::max(rk.cnt.max_active_observed, rk.active());
        }
    }
    int prefill_cap(bool any_decode, int pre_ranks) const noexcept {
        static constexpr std::array<int, 5> kCaps{2048, 2048, 3072, 4096, 4096};
        const int idx = dp_ranks == 1 ? 0 : std::clamp(pre_ranks, 0, 4);
        return std::min(opt.dep.max_target_rows, any_decode ? kCaps[static_cast<Sz>(idx)] : 8192);
    }
    void plan_prefill(int r, DepWave& w, int pre_cap) {
        if (w.rows[r] >= pre_cap)
            return;
        std::array<const DepJob*, kMaxDepLanes> pre{};
        auto* e = pre.begin();
        for (const auto& j : ranks[r].lanes)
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
    struct PlanMode {
        bool any_decode, skip_prefill;
        int pre_ranks;
    };
    void plan(int r, DepWave& w, PlanMode mode) {
        auto& rk = ranks[r];
        const int n = opt.dep.max_lanes;
        const int b = opt.dep.max_target_rows;
        for (const auto& j : rk.lanes)
            if (j)
                j->blocked = false;
        for (int i = 0; i < n && w.rows[r] < b; ++i)
            if (const auto& j = rk.lanes[(rk.next + i) % n];
                j && j->has_room() && j->pos >= j->pend)
                rk.cache.reserve(j->lease, pages_for(j->pos + 1))
                    ? w.add(r, *j, SGLANG_MODEL_DEP_PHASE_DECODE, j->pos + 1)
                    : (void)(j->blocked = true);
        for (Sz i = 0; i < w.plans[r].lane_count; ++i) {
            auto& ln = w.lanes[r][i];
            auto& j = *rk.lanes[ln.lane];
            const int d = opt.dep.mtp_steps;
            const int end = ln.end + d;
            if (d != 0 && j.in.options.max_new_tokens - j.emitted >= 2 && end <= kCtx &&
                w.rows[r] + d <= b && rk.cache.reserve(j.lease, pages_for(end)))
                ln.end = end, ln.pages = j.lease.pages.data(), ln.page_count = j.lease.pages.size(),
                w.rows[r] += d;
        }
        if (!mode.skip_prefill)
            plan_prefill(r, w, prefill_cap(mode.any_decode, mode.pre_ranks));
    }
    void publish_commit(DepRank& rk, DepJob& j, const DepStep& res) const {
        if (j.rooted)
            rk.pub_root(j, j.dep_admit.captures[0].slot, j.mends[0]),
                rk.pub_root(j, j.anc_slot, j.anc_end),
                rk.pub_root(j, j.dep_admit.captures[1].slot, j.mends[1]);
        else if (opt.config.prefix_cache_enabled != 0 && j.in.options.publish_prefix_checkpoints &&
                 !j.health)
            push_hist(j.hist, res.output), push_hist(j.hist, res.overflow),
                rk.cache.publish(j.lease, j.in.prompt, j.hist, j.in.options.prefix_cache_salt,
                                 std::min(j.pos, j.pend + j.emitted), j.spans);
    }
    void commit(DepModel& m, int r, const SglangModelDepLanePlanV2& ln, DepStep& res) {
        auto& rk = ranks[r];
        const auto j = rk.lanes[ln.lane];
        if (res.committed_end < ln.begin || res.committed_end > ln.end || res.draft_rows < 0 ||
            res.draft_rows >= ln.end - ln.begin + 1 ||
            (ln.phase == SGLANG_MODEL_DEP_PHASE_DECODE && res.draft_rows + 1 > ln.end - ln.begin))
            throw std::runtime_error("Invalid model DEP wave result");
        auto& c = rk.cnt;
        if (ln.phase == SGLANG_MODEL_DEP_PHASE_PREFILL && !j->health) {
            const int rp = std::max(0, std::min(ln.end, ln.prefix_hit) - ln.begin);
            const int rows = ln.end - ln.begin;
            c.replay_rows += rp, c.fresh_rows += rows - rp, cnt.prompt_tokens += rows,
                cnt.cache.prefill_tokens += rows,
                cnt.prefill_requests += static_cast<U64>(ln.end == j->pend);
        }
        c.verify_rows += res.output.mtp_verified_rows, c.draft_rows += res.draft_rows,
            c.accepted_draft_rows += res.output.mtp_accepted_tokens;
        if (j->cancelled || j->aborted())
            return;
        const auto fin =
            res.overflow.finish_reason ? res.overflow.finish_reason : res.output.finish_reason;
        const int em = step_toks(res.output) + step_toks(res.overflow);
        const auto& in = j->in;
        if (res.output.sampling_failed || res.output.constraint_failed) {
            const auto err = res.output.sampling_failed
                                 ? std::make_exception_ptr(SamplingError{})
                                 : std::make_exception_ptr(ConstraintError{});
            if (in.abort_ctl)
                in.abort_ctl(SGLANG_ENGINE_ABORT_FINISH);
            retire(m, rk, *j), j->set_err(err, false);
            return;
        }
        if (res.committed_end == ln.begin && !fin)
            throw std::runtime_error("Model DEP wave made no progress");
        j->pos = res.committed_end, j->emitted += em, publish_commit(rk, *j, res);
        if (em != 0) {
            last_gen = Clock::now(), cnt.generation_tokens += j->health ? 0 : em;
            if (health_waiters > 0)
                cv.notify_all();
        }
        if (res.output.token || res.output.prompt_logprobs || res.output.label_logprobs)
            j->push_step(std::move(res));
        if (fin) {
            if (in.abort_ctl)
                in.abort_ctl(SGLANG_ENGINE_ABORT_FINISH);
            retire(m, rk, *j), j->set_fin(*fin, true);
        } else if (ln.phase == SGLANG_MODEL_DEP_PHASE_DECODE) {
            rk.cache.trim(j->lease, pages_for(j->pos + 1));
        }
    }
    void run_wave(ULock& lk, DepModel& m, DepWave& w, DepSteps& res) {
        const auto t0 = Clock::now();
        const auto ep = prof_ep;
        lk.unlock(), m.advance(waves + 1, w.plans, dp_ranks, res), lk.lock();
        const auto ns = ns_since(t0);
        if (++waves; prof && prof_ep == ep && prof->steps.size() < prof_lim)
            prof->steps.push_back({ns, w.width, w.pre, w.dec, 0, 0});
        const bool tr = opt.config.trace_batches != 0;
        for (int idx = 0; idx < w.rank_count; ++idx) {
            const auto& p = w.plans[idx];
            auto& c = ranks[p.rank].cnt;
            const auto before = tr ? c.accepted_draft_rows : 0;
            if (p.lane_count == 0)
                ++c.dummy_waves, c.dummy_wave_ns += ns;
            int rows = 0;
            for (const auto& ln : std::span(p.lanes, p.lane_count)) {
                auto& r = res[p.rank][ln.lane];
                commit(m, p.rank, ln, r), rows += ln.phase == SGLANG_MODEL_DEP_PHASE_PREFILL
                                                      ? ln.end - ln.begin
                                                      : 1 + r.draft_rows;
            }
            c.max_target_rows_observed = std::max(c.max_target_rows_observed, rows);
            if (tr)
                std::cerr << ("verification result wave=" + std::to_string(waves) +
                              " rank=" + std::to_string(p.rank) + " accepted_draft_tokens=" +
                              std::to_string(c.accepted_draft_rows - before) + '\n');
        }
        all_waves += static_cast<U64>(std::all_of(w.rows.begin(), w.rows.begin() + w.rank_count,
                                                  [](int n) { return n > 0; }));
        notify_idle();
    }
    void cancel_closing() {
        for (const auto& r : ranks) {
            for (const auto& j : r.q)
                j->cancelled = true;
            for (const auto& j : r.lanes)
                if (j)
                    j->cancelled = true;
        }
    }
    void sweep_cancelled(DepModel& m) {
        if (closing)
            cancel_closing();
        remove_waiters();
        for (auto& r : ranks)
            for (const auto& j : r.lanes)
                if (j && (j->cancelled || j->aborted())) {
                    const auto job = j;
                    const bool ab = job->aborted();
                    if (ab)
                        job->in.abort_ctl(SGLANG_ENGINE_ABORT_FINISH_ABORT);
                    ++r.cnt.cancelled_active, retire(m, r, *job);
                    job->set_fin(ab ? FinishReason::aborted : FinishReason::cancelled, true, true);
                }
        notify_idle();
    }
    static DepJob* find_blocked_victim(const DepRank& rk) {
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
    void plan_rank(DepModel& m, int r, DepWave& w, PlanMode mode) {
        plan(r, w, mode);
        while (w.plans[r].lane_count == 0) {
            DepJob* const y = find_blocked_victim(ranks[r]);
            if (y == nullptr)
                break;
            const auto victim = ranks[r].lanes[y->lane];
            if (victim->in.abort_ctl)
                victim->in.abort_ctl(SGLANG_ENGINE_ABORT_FINISH);
            ++ranks[r].cnt.capacity_rejections, retire(m, ranks[r], *victim);
            victim->set_err(std::make_exception_ptr(
                                CapacityError("DEP rank cannot grow its active page leases", true)),
                            false);
            plan(r, w, mode);
        }
        ranks[r].next = (ranks[r].next + 1) % opt.dep.max_lanes;
    }
    int ready_decode_lanes() const noexcept {
        int n = 0;
        for (const auto& rk : ranks)
            for (const auto& j : rk.lanes)
                n += static_cast<int>(j && j->has_room() && j->pos >= j->pend);
        return n;
    }
    int ready_prefill_ranks() const noexcept {
        int n = 0;
        for (const auto& rk : ranks)
            n += static_cast<int>(std::ranges::any_of(
                rk.lanes, [](const auto& j) { return j && j->has_room() && j->pos < j->pend; }));
        return n;
    }
    static std::pair<int, int> planned_prefill_stats(const DepWave& w) noexcept {
        int n = 0;
        int mx = 0;
        for (int r = 0; r < w.rank_count; ++r) {
            int pr = 0;
            for (Sz i = 0; i < w.plans[r].lane_count; ++i)
                pr += w.lanes[r][i].phase == SGLANG_MODEL_DEP_PHASE_PREFILL
                          ? w.lanes[r][i].end - w.lanes[r][i].begin
                          : 0;
            if (pr > 0)
                ++n, mx = std::max(mx, pr);
        }
        return {n, mx};
    }
    struct DebtInput {
        int debt, dec_lanes, pre_ranks, max_pre_rows;
    };
    static int next_decode_debt(DebtInput d) noexcept {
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
    bool decide_skip_prefill(int dec_lanes, int ready_pre, int& debt, int& hold) const noexcept {
        if (dp_ranks <= 1 || dec_lanes == 0)
            return debt = 0, hold = 0, false;
        if (debt > 0)
            return hold = 0, true;
        if (ready_pre <= 0 || ready_pre >= 3 || dec_lanes < 36)
            return hold = 0, false;
        const int tier = static_cast<int>(dec_lanes >= 56) + static_cast<int>(dec_lanes >= 76);
        static constexpr std::array<int, 3> kLim1{3, 5, 6};
        static constexpr std::array<int, 3> kLim2{1, 2, 3};
        const int lim = (ready_pre == 2 ? kLim2 : kLim1)[static_cast<Sz>(tier)];
        const bool skip = hold < lim;
        return hold = skip ? hold + 1 : 0, skip;
    }
    void run() {
        try {
            auto dopt = opt.dep;
            DepModel m(prov, dopt);
            ULock lk(mu);
            const int cap = dopt.page_capacity;
            ranks.reserve(static_cast<Sz>(dp_ranks));
            for (int r = 0; r < dp_ranks; ++r)
                ranks.emplace_back(cap);
            started = true, cv.notify_all();
            int decode_debt = 0;
            int pre_hold = 0;
            for (;;) {
                sweep_cancelled(m);
                if (closing)
                    return;
                for (int r = 0; r < dp_ranks; ++r)
                    admit(m, r);
                DepWave w(dp_ranks);
                const int dec_lanes = ready_decode_lanes();
                const int ready_pre = dp_ranks > 1 ? ready_prefill_ranks() : 0;
                const bool skip_prefill =
                    decide_skip_prefill(dec_lanes, ready_pre, decode_debt, pre_hold);
                for (int r = 0; r < dp_ranks; ++r)
                    plan_rank(m, r, w, {dec_lanes > 0, skip_prefill, ready_pre});
                if (w.width == 0 && skip_prefill)
                    for (int r = 0; r < dp_ranks; ++r)
                        plan_rank(m, r, w, {dec_lanes > 0, false, ready_pre});
                if (dp_ranks > 1) {
                    const auto [ppr, pmx] = planned_prefill_stats(w);
                    pre_hold = ppr > 0 ? 0 : pre_hold;
                    decode_debt = next_decode_debt({decode_debt, dec_lanes, ppr, pmx});
                }
                if (w.width != 0) {
                    DepSteps res;
                    run_wave(lk, m, w, res);
                } else if (std::ranges::none_of(
                               ranks, [](const auto& r) { return !r.q.empty() && !r.active(); })) {
                    notify_idle(), cv.wait(lk);
                }
            }
        } catch (...) {
            const Lock lk(mu);
            fail(std::current_exception());
        }
    }
    Ticket submit(std::vector<EnginePrompt>& prompts) override {
        const Lock lk(mu);
        if (fail_err)
            std::rethrow_exception(fail_err);
        if (closing || resetting)
            throw CacheResetUnavailable("DEP scheduler is quiescing");
        remove_waiters();
        auto const sig = std::make_shared<JobSignal>();
        auto const t = std::make_shared<DepTicket>();
        t->reserve(prompts.size());
        try {
            for (auto& p : prompts) {
                auto j =
                    std::make_shared<DepJob>(++seq, std::move(p), opt.dep.mtp_steps, false, sig);
                enqueue(j), t->push_back(std::move(j));
            }
        } catch (...) {
            for (const auto& j : *t)
                ranks[j->rank].q.remove(j), ranks[j->rank].qrows -= j->est,
                    --ranks[j->rank].cnt.routed;
            throw;
        }
        return cv.notify_one(), t;
    }
    void cancel_ticket(const Ticket& tk) noexcept override {
        const Lock lk(mu);
        cancel_jobs(*static_cast<const DepTicket*>(tk.get())), cv.notify_one();
    }
    void drain_ticket(const Ticket& tk) noexcept override {
        const auto& t = *static_cast<const DepTicket*>(tk.get());
        if (t.empty())
            return;
        auto& sig = *t.front()->sig;
        ULock lk(sig.mu);
        sig.cv.wait(
            lk, [&] { return std::ranges::all_of(t, [](const auto& j) { return j->retired; }); });
    }
    bool drain_dep_item(ULock& jlk, Sz i, DepJob& j, Sz& comp, const EngineCallbacks& cb,
                        bool shown, bool& done, EngineResult& out, bool& prog) {
        if (!shown && (cb.indexed || j.admitted))
            return true;
        if (j.err)
            std::rethrow_exception(j.err);
        if (j.fin == FinishReason::cancelled)
            return false;
        if (done || (j.pending.empty() && !j.fin))
            return true;
        std::optional<DepStep> st;
        bool wake_sched = false;
        if (!j.pending.empty()) {
            const int prev_sz = static_cast<int>(j.pending.size());
            st = std::move(j.pending.front()), j.pending.pop_front();
            const int new_sz = static_cast<int>(j.pending.size());
            j.pending_count.store(new_sz, std::memory_order_release);
            wake_sched = prev_sz >= 2 && new_sz < 2;
        }
        const auto fin = j.pending.empty() ? j.fin : std::nullopt;
        out.cached_prompt_tokens = j.hit;
        if (fin)
            out.finish_reason = *fin;
        jlk.unlock();
        if (wake_sched) {
            const Lock slk(mu);
            cv.notify_one();
        }
        if (st)
            emit_step(st->output, out), emit_step(st->overflow, out);
        const bool keep = !cb.on_output || cb.on_output(i, out, fin.has_value());
        if (jlk.lock(); !keep)
            return false;
        prog = true;
        if (fin)
            done = true, ++comp;
        return true;
    }
    bool run_engine(int slot, std::vector<EnginePrompt>& prompts, const Ticket& tk,
                    const EngineCallbacks& cb) override {
        (void)slot;
        (void)prompts;
        const auto& t = *static_cast<const DepTicket*>(tk.get());
        if (t.empty())
            return true;
        auto& sig = *t.front()->sig;
        std::vector<EngineResult> res(t.size());
        std::vector<bool> done(t.size());
        Sz comp = 0;
        bool shown = !cb.on_admitted;
        ULock jlk(sig.mu);
        while (comp != t.size()) {
            for (const auto& j : t)
                if (j->err)
                    std::rethrow_exception(j->err);
            const bool show =
                !shown && (std::ranges::any_of(t, [](const auto& j) { return j->admitted; }) ||
                           (cb.indexed && std::ranges::all_of(t, [](const auto& j) {
                                return j->fin.has_value();
                            })));
            const auto cached = show && !cb.indexed ? static_cast<Sz>(t.front()->hit) : 0;
            jlk.unlock();
            if ((cb.is_cancelled && cb.is_cancelled()) || (show && !cb.on_admitted(cached)))
                return false;
            shown |= show, jlk.lock();
            bool prog = false;
            for (Sz i = 0; i < t.size(); ++i) {
                bool d = done[i];
                if (!drain_dep_item(jlk, i, *t[i], comp, cb, shown, d, res[i], prog))
                    return false;
                done[i] = d;
            }
            if (!prog)
                sig.cv.wait_for(jlk, 10ms);
        }
        return true;
    }
    void notify_abort() noexcept override {
        const Lock lk(mu);
        remove_waiters(), cv.notify_one();
    }
    void quiesce_engine() override {
        ULock lk(mu);
        ++idle_waiters, cv.wait(lk, [&] { return fail_err || idle(); }), --idle_waiters;
    }
    bool ready() const override {
        const Lock lk(mu);
        return ready_locked();
    }
    void rethrow_failure() const override {
        ULock lk(mu);
        cv.wait(lk, [&] { return started || fail_err; });
        if (fail_err)
            std::rethrow_exception(fail_err);
    }
    EngineRuntimeState runtime_state() const override {
        const Lock lk(mu);
        int n = 0;
        for (const auto& r : ranks)
            n += static_cast<int>(
                std::ranges::count_if(r.lanes, [](const auto& j) { return j && !j->health; }));
        return {ready_locked(), n, cnt.generation_tokens, exception_message(fail_err)};
    }
    EngineMetrics metrics() const override {
        EngineMetrics out;
        {
            const Lock lk(mu);
            out = cnt;
            out.dep = DepMetrics{
                dp_ranks,
                opt.dep.max_lanes,
                opt.dep.max_target_rows,
                opt.dep_prefix_rewind,
                kPT,
                cache::dep_page_bytes,
                ranks.empty() ? 0 : ranks.front().cache.stats().capacity,
                opt.dep_max_waiting,
                epoch,
                waves,
                {},
            };
            out.dep_all_ranks_active_waves = all_waves;
            for (int i = 0; i < dp_ranks && i < static_cast<int>(ranks.size()); ++i) {
                const auto& r = ranks[i];
                const auto pg = r.cache.stats();
                auto& rs = out.dep->ranks[i];
                rs = r.cnt, rs.active = r.active(), rs.waiting = static_cast<int>(r.q.size()),
                rs.resident_pages = pg.resident_pages, rs.pinned_pages = pg.pinned_pages,
                rs.evictions = pg.evictions,
                out.cache.device_bytes += static_cast<Sz>(pg.capacity) * cache::dep_page_bytes,
                out.cache.entries += pg.resident_pages, out.cache.pages += pg.resident_pages,
                out.cache.stores += pg.stores, out.cache.evictions += pg.evictions;
            }
        }
        return out.tp_ar_json = read_model_tp_ar_json(prov, opt.config.tp_size), out;
    }
    bool reset_prefix_cache() override {
        ULock lk(mu);
        if (closing || resetting)
            return false;
        resetting = true, ++idle_waiters, cv.wait(lk, [&] { return fail_err || idle(); }),
        --idle_waiters, resetting = false;
        if (fail_err)
            std::rethrow_exception(fail_err);
        for (auto& r : ranks) {
            r.cache.reset();
            r.roots = {};
            r.ruses = {};
            r.rpend = {};
        }
        return ++epoch, cv.notify_all(), true;
    }
    bool wait_for_generation(Clock::time_point since, Clock::time_point deadline,
                             const std::function<bool()>& cancelled) override {
        ULock lk(mu);
        if (!ready_locked() || resetting || cancelled() || Clock::now() >= deadline)
            return false;
        if (last_gen > since && last_gen <= deadline)
            return true;
        EnginePrompt p;
        p.prompt = {0};
        const auto probe =
            std::make_shared<DepJob>(++seq, std::move(p), 0, true, std::make_shared<JobSignal>());
        try {
            enqueue(probe);
        } catch (const CapacityError&) {
            return false;
        }
        ++health_waiters, cv.notify_one();
        while (ready_locked() && !cancelled() && !probe->fin && !probe->err &&
               Clock::now() < deadline && last_gen <= since)
            cv.wait_until(lk, std::min(deadline, Clock::now() + 10ms));
        --health_waiters;
        return cancel_jobs({probe}), cv.notify_one(), last_gen > since && last_gen <= deadline;
    }
    bool start_profile(std::string name, Sz iterations) override {
        const Lock lk(mu);
        return iterations != 0 && !prof &&
               (prof.emplace(EngineProfile{std::move(name), {}}), prof_lim = iterations, ++prof_ep,
                true);
    }
    std::optional<EngineProfile> stop_profile() override {
        const Lock lk(mu);
        return ++prof_ep, std::exchange(prof, std::nullopt);
    }
};
}
std::unique_ptr<EngineService> make_dep_engine(ModelProvider p, const SchedulerOptions& o) {
    auto e = std::make_unique<DepEngine>(p, o);
    return e->rethrow_failure(), std::move(e);
}
}
