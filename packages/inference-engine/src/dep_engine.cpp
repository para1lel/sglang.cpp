#include "sglang/inference_engine/dep_page_cache.h"
#include "sglang/inference_engine/detail/dep_lmcache.h"
#include "sglang/inference_engine/detail/dep_state.h"
#include "sglang/inference_engine/detail/engine.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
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
using detail::DepGpuLauncher;
using detail::DepJob;
using detail::DepRank;
using detail::DepTicket;
using detail::DepWave;
using detail::JobSignal;
using detail::kDepPageToks;
constexpr int kPT = kDepPageToks;
struct PublishTask {
    int rank = 0;
    std::shared_ptr<DepJob> job;
    int commit_end = 0;
    bool release_after = false;
    std::optional<FinishReason> finish_reason;
};
struct WaveTiming {
    Clock::time_point now;
    U64 elapsed_ns = 0;
    U64 prof_ep = 0;
};
struct WavePacing {
    int decode_debt = 0;
    int pre_hold = 0;
};
struct LauncherGuard {
    bool& inflight;
    DepGpuLauncher& launcher;
    ULock& lk;
    LauncherGuard(bool& inf, DepGpuLauncher& g, ULock& u) : inflight(inf), launcher(g), lk(u) {
    }
    ~LauncherGuard() {
        const bool locked = lk.owns_lock();
        if (locked)
            lk.unlock();
        launcher.stop();
        if (locked)
            lk.lock();
        if (lk.owns_lock())
            inflight = false;
    }
    LauncherGuard(const LauncherGuard&) = delete;
    LauncherGuard& operator=(const LauncherGuard&) = delete;
    LauncherGuard(LauncherGuard&&) = delete;
    LauncherGuard& operator=(LauncherGuard&&) = delete;
};
struct DepEngine final : EngineService {
    ModelProvider prov;
    KvCacheProvider kv_prov;
    std::string cache_identity;
    const SchedulerOptions opt;
    const int dp_ranks;
    std::vector<DepRank> ranks;
    mutable std::mutex mu;
    mutable std::condition_variable cv;
    std::shared_ptr<DepLmcache> lmcache;
    std::exception_ptr fail_err;
    std::atomic<bool> engine_inactive{false};
    bool closing = false, resetting = false, started = false, lmcache_wakeup = false;
    bool wave_inflight = false, deferred_wave_pending = false;
    int idle_waiters = 0;
    U64 waves = 0, all_waves = 0, epoch = 0, prof_ep = 0, inflight_prof_ep = 0;
    U64 seq = 0, submit_epoch = 0;
    EngineMetrics cnt;
    std::optional<EngineProfile> prof;
    Sz prof_lim = 0;
    DepSteps step_buf;
    DepWave wave_buf{detail::kDepRanks};
    std::vector<PublishTask> pending_publishes;
    std::vector<cache::DepPublishedPage> wave_new_buf;
    std::vector<Sz> wave_ends_buf;
    std::vector<DepStagedOffload> offload_batch_buf;
    std::vector<DepOffloadDone> done_offloads_buf;
    std::vector<DepLoadDone> done_loads_buf;
    std::vector<std::shared_ptr<JobSignal>> wake_sigs;
    detail::StepNotifier notifier;
    std::jthread worker;
    DepEngine(ModelProvider p, KvCacheProvider kv, std::string cid, const SchedulerOptions& o)
        : prov(p), kv_prov(kv), cache_identity(std::move(cid)), opt(o), dp_ranks(o.config.dp_size),
          worker([this] { run(); }) {
    }
    ~DepEngine() override {
        {
            const Lock lk(mu);
            closing = true;
            engine_inactive.store(true, std::memory_order_release);
        }
        cv.notify_all();
        if (worker.joinable())
            worker.join();
    }
    DepEngine(const DepEngine&) = delete;
    DepEngine& operator=(const DepEngine&) = delete;
    DepEngine(DepEngine&&) = delete;
    DepEngine& operator=(DepEngine&&) = delete;
    void wake_from_lmcache() noexcept {
        {
            const Lock lk(mu);
            lmcache_wakeup = true;
        }
        cv.notify_all();
    }
    void fail(const std::exception_ptr& e) {
        fail_err = e;
        engine_inactive.store(true, std::memory_order_release);
        wave_inflight = false;
        deferred_wave_pending = false;
        for (auto& t : pending_publishes) {
            if (!t.release_after)
                continue;
            auto& rk = ranks[static_cast<Sz>(t.rank)];
            rk.rel_media(*t.job);
            rk.cache.release(t.job->lease);
            t.release_after = false;
            t.job->set_err(e, true);
        }
        pending_publishes.clear();
        for (auto& r : ranks)
            detail::dep_fail_rank(r, e);
        cv.notify_all();
    }
    void retire(DepModel& m, int rank, DepJob& j) {
        auto& r = ranks[rank];
        m.retire(rank, j.lane), r.rel_media(j), r.cache.release(j.lease),
            r.lanes[std::exchange(j.lane, -1)].reset();
    }
    void remove_waiters() {
        for (auto& r : ranks)
            detail::dep_remove_rank_waiters(r);
    }
    void cancel_jobs(std::span<const std::shared_ptr<DepJob>> t) {
        for (const auto& j : t)
            if (!j->fin && !j->err && !j->claimed)
                j->mark_cancelled();
        remove_waiters();
    }
    bool idle() const {
        return !wave_inflight && !deferred_wave_pending && pending_publishes.empty() &&
               std::ranges::all_of(ranks,
                                   [](const auto& r) {
                                       return r.q.empty() && r.staging.empty() &&
                                              r.staged_ready.empty() && !r.active();
                                   }) &&
               (!lmcache || lmcache->is_idle());
    }
    bool ready_locked() const {
        return started && !closing && !fail_err;
    }
    void notify_idle() const {
        if (idle_waiters > 0 && idle())
            cv.notify_all();
    }
    bool drain_lmcache() {
        lmcache_wakeup = false;
        if (!lmcache || !lmcache->has_completions())
            return false;
        lmcache->drain_completions(done_offloads_buf, done_loads_buf);
        for (const auto& d : done_offloads_buf)
            for (const int32_t leaf : d.pin_leaves)
                ranks[static_cast<Sz>(d.rank)].cache.unpin_chain(leaf);
        const bool bad = closing || static_cast<bool>(fail_err);
        for (auto& ld : done_loads_buf)
            detail::dep_handle_completed_load(ranks[static_cast<Sz>(ld.rank)], ld, bad);
        const bool had_work = !done_offloads_buf.empty() || !done_loads_buf.empty();
        if (had_work)
            notify_idle();
        return had_work;
    }
    void flush_pending_offloads(ULock& lk) {
        if (!lmcache || !lmcache->active())
            return;
        offload_batch_buf.clear();
        for (int r = 0; r < dp_ranks; ++r)
            lmcache->stage_flush_offload_rank(r, ranks[static_cast<Sz>(r)].cache,
                                              offload_batch_buf);
        if (!offload_batch_buf.empty()) {
            const auto lm = lmcache;
            lk.unlock();
            if (lm)
                lm->dispatch_offload_batch(offload_batch_buf);
            lk.lock();
        }
    }
    DepRank& request_rank(int rank) {
        if (dp_ranks == 1 && rank == -1)
            return ranks.front();
        detail::dep_chk_arg(rank >= 0 && rank < dp_ranks, "Invalid DEP data parallel rank");
        return ranks[rank];
    }
    void prepare_job(const std::shared_ptr<DepJob>& j) const {
        detail::dep_validate_prompt_tokens(j->in);
        read_dep_media(prov, j->in, j->pend, j->spans, j->rooted);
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
    bool pre_probe_queues(ULock& lk, const DepGpuLauncher& launcher) {
        if (opt.config.prefix_cache_enabled == 0)
            return false;
        bool probed_any = false;
        for (int r = 0; r < dp_ranks; ++r) {
            if (closing)
                break;
            probed_any |= detail::dep_pre_probe_rank(
                ranks[r], {lmcache.get(), &launcher, r, opt.dep.max_lanes, wave_inflight});
            if (r + 1 < dp_ranks && !closing) {
                lk.unlock();
                lk.lock();
            }
        }
        return probed_any;
    }
    bool admit_staged_ready(DepModel& m, int r, std::shared_ptr<DepJob>*& slot,
                            std::shared_ptr<DepJob>* end) {
        auto& rk = ranks[r];
        while (!rk.staged_ready.empty() && slot != end) {
            const auto j = rk.staged_ready.front();
            const auto& p = j->in;
            const bool c = opt.config.prefix_cache_enabled != 0 && !j->health;
            if (!rk.cache.reserve(j->lease,
                                  detail::dep_pages_for(
                                      j->pend + static_cast<int>(p.options.max_new_tokens > 0)))) {
                ++cnt.resident_admission_retries;
                return false;
            }
            rk.staged_ready.pop_front();
            if (p.abort_ctl && p.abort_ctl(SGLANG_ENGINE_ABORT_DISPATCH) == 0) {
                rk.cache.release(j->lease), p.abort_ctl(SGLANG_ENGINE_ABORT_FINISH_ABORT),
                    j->set_fin(FinishReason::aborted, true), ++rk.cnt.cancelled_waiters;
                continue;
            }
            const cache::DepMediaMatch empty_match{};
            if (!admit_job(m, r, rk, j, empty_match, c, static_cast<int>(slot - rk.lanes.begin())))
                continue;
            detail::dep_finish_admit(rk, cnt, j, slot, end);
        }
        return true;
    }
    enum class QueueProbeStatus : std::uint8_t { ready, staged, stop };
    QueueProbeStatus resolve_queued_match(int r, DepRank& rk, const std::shared_ptr<DepJob>& j,
                                          bool c, cache::DepMediaMatch& match) {
        if (!c)
            return QueueProbeStatus::ready;
        if (!j->preprobed)
            return QueueProbeStatus::stop;
        const auto st = rk.cache.stats();
        if (j->preprobe_epoch != st.epoch || j->preprobe_stores != st.stores) {
            j->preprobed = false;
            return QueueProbeStatus::stop;
        }
        match = j->preprobe_match;
        if (!detail::dep_revalidate_match(rk, *j, match)) {
            match = rk.probe(*j, true);
            if (detail::dep_try_stage_lmcache_at(lmcache.get(), r, rk, rk.q.begin(), match.prefix,
                                                 true))
                return QueueProbeStatus::staged;
        } else if (!j->preprobe_lmcache_checked &&
                   detail::dep_try_stage_lmcache_at(lmcache.get(), r, rk, rk.q.begin(),
                                                    match.prefix, true)) {
            return QueueProbeStatus::staged;
        }
        return QueueProbeStatus::ready;
    }
    void admit_fast(DepModel& m, int r) {
        auto& rk = ranks[r];
        if (rk.staged_ready.empty() && rk.q.empty())
            return;
        auto* const end = rk.lanes.begin() + opt.dep.max_lanes;
        auto* slot = std::find(rk.lanes.begin(), end, nullptr);
        if (!admit_staged_ready(m, r, slot, end))
            return;
        while (!rk.q.empty() && slot != end) {
            const auto j = rk.q.front();
            const auto& p = j->in;
            const bool c = opt.config.prefix_cache_enabled != 0 && !j->health;
            cache::DepMediaMatch match{};
            const auto status = resolve_queued_match(r, rk, j, c, match);
            if (status == QueueProbeStatus::stop)
                break;
            if (status == QueueProbeStatus::staged)
                continue;
            if (!rk.cache.acquire(
                    match.prefix,
                    detail::dep_pages_for(j->pend + static_cast<int>(p.options.max_new_tokens > 0)),
                    j->lease)) {
                ++cnt.resident_admission_retries;
                break;
            }
            j->hit = match.prefix.pages * kPT, rk.q.pop_front();
            if (p.abort_ctl && p.abort_ctl(SGLANG_ENGINE_ABORT_DISPATCH) == 0) {
                rk.cache.release(j->lease), p.abort_ctl(SGLANG_ENGINE_ABORT_FINISH_ABORT),
                    j->set_fin(FinishReason::aborted, true), ++rk.cnt.cancelled_waiters;
                continue;
            }
            if (!admit_job(m, r, rk, j, match, c, static_cast<int>(slot - rk.lanes.begin())))
                continue;
            detail::dep_finish_admit(rk, cnt, j, slot, end);
        }
    }
    void finish_or_defer_lane(DepModel& m, int r, const SglangModelDepLanePlanV2& ln,
                              std::optional<FinishReason> fin, bool pub_needed) {
        auto& rk = ranks[r];
        auto& j = *rk.lanes[ln.lane];
        if (fin) {
            const auto keep = rk.lanes[ln.lane];
            if (j.in.abort_ctl)
                j.in.abort_ctl(SGLANG_ENGINE_ABORT_FINISH);
            if (pub_needed) {
                m.retire(r, keep->lane);
                rk.lanes[std::exchange(keep->lane, -1)].reset();
                pending_publishes.push_back(PublishTask{
                    r,
                    keep,
                    std::min(keep->pos, keep->pend + keep->emitted),
                    true,
                    fin,
                });
            } else {
                retire(m, r, *keep), keep->set_fin(*fin, true);
            }
            return;
        }
        if (pub_needed)
            pending_publishes.push_back(PublishTask{
                r,
                rk.lanes[ln.lane],
                std::min(j.pos, j.pend + j.emitted),
                false,
                std::nullopt,
            });
        if (ln.phase == SGLANG_MODEL_DEP_PHASE_DECODE)
            rk.cache.trim(j.lease, detail::dep_pages_for(j.pos + 1));
    }
    void commit_fast(DepModel& m, int r, const SglangModelDepLanePlanV2& ln, DepStep& res,
                     Clock::time_point wave_now, bool& notify_health) {
        auto& rk = ranks[r];
        auto& j = *rk.lanes[ln.lane];
        detail::dep_validate_commit(ln, res);
        auto& c = rk.cnt;
        if (ln.phase == SGLANG_MODEL_DEP_PHASE_PREFILL && !j.health) {
            const int rp = std::max(0, std::min(ln.end, ln.prefix_hit) - ln.begin);
            const int rows = ln.end - ln.begin;
            c.replay_rows += rp, c.fresh_rows += rows - rp, cnt.prompt_tokens += rows,
                cnt.cache.prefill_tokens += rows,
                cnt.prefill_requests += static_cast<U64>(ln.end == j.pend);
        }
        c.verify_rows += res.output.mtp_verified_rows, c.draft_rows += res.draft_rows,
            c.accepted_draft_rows += res.output.mtp_accepted_tokens;
        if (j.cancelled || j.aborted())
            return;
        const auto fin =
            res.overflow.finish_reason ? res.overflow.finish_reason : res.output.finish_reason;
        const int em = detail::dep_step_toks(res.output) + detail::dep_step_toks(res.overflow);
        const auto& in = j.in;
        if (res.output.sampling_failed || res.output.constraint_failed) {
            const auto keep = rk.lanes[ln.lane];
            const auto err = res.output.sampling_failed
                                 ? std::make_exception_ptr(SamplingError{})
                                 : std::make_exception_ptr(ConstraintError{});
            if (in.abort_ctl)
                in.abort_ctl(SGLANG_ENGINE_ABORT_FINISH);
            retire(m, r, *keep), keep->set_err(err, false);
            return;
        }
        if (res.committed_end == ln.begin && !fin)
            throw std::runtime_error("Model DEP wave made no progress");
        j.commit_position(res.committed_end), j.emitted += em;
        const bool pfx_on = opt.config.prefix_cache_enabled != 0;
        if (!j.rooted && pfx_on && in.options.publish_prefix_checkpoints && !j.health) {
            detail::dep_push_hist(j.hist, res.output);
            detail::dep_push_hist(j.hist, res.overflow);
        }
        const bool pub_needed = detail::dep_needs_publish(j, pfx_on);
        if (em != 0) {
            rk.last_gen = wave_now, cnt.generation_tokens += j.health ? 0 : em;
            notify_health |= rk.health_waiters > 0;
        }
        if (res.output.token || res.output.prompt_logprobs || res.output.label_logprobs) {
            j.push_step_quiet(std::move(res));
            if (wake_sigs.empty() || wake_sigs.back().get() != j.sig.get())
                wake_sigs.push_back(j.sig);
        }
        finish_or_defer_lane(m, r, ln, fin, pub_needed);
    }
    void commit_wave_fast(DepModel& m, const DepWave& w, DepSteps& res, WaveTiming timing) {
        if (++waves; prof && prof_ep == timing.prof_ep && prof->steps.size() < prof_lim)
            prof->steps.push_back({timing.elapsed_ns, w.width, w.pre, w.dec, 0, 0});
        bool notify_health = false;
        const bool tr = opt.config.trace_batches != 0;
        for (int idx = 0; idx < w.rank_count; ++idx) {
            const auto& p = w.plans[idx];
            auto& c = ranks[p.rank].cnt;
            const auto before = tr ? c.accepted_draft_rows : 0;
            if (p.lane_count == 0)
                ++c.dummy_waves, c.dummy_wave_ns += timing.elapsed_ns;
            int rows = 0;
            for (const auto& ln : std::span(p.lanes, p.lane_count)) {
                auto& r = res[p.rank][ln.lane];
                commit_fast(m, p.rank, ln, r, timing.now, notify_health);
                rows += ln.phase == SGLANG_MODEL_DEP_PHASE_PREFILL ? ln.end - ln.begin
                                                                   : 1 + r.draft_rows;
                r = DepStep{};
            }
            c.max_target_rows_observed = std::max(c.max_target_rows_observed, rows);
            if (tr)
                std::cerr << ("verification result wave=" + std::to_string(waves) +
                              " rank=" + std::to_string(p.rank) + " accepted_draft_tokens=" +
                              std::to_string(c.accepted_draft_rows - before) + '\n');
        }
        all_waves += static_cast<U64>(std::all_of(w.rows.begin(), w.rows.begin() + w.rank_count,
                                                  [](int n) { return n > 0; }));
        if (notify_health)
            cv.notify_all();
    }
    void release_shutdown_publishes() {
        for (auto& t : pending_publishes) {
            if (!t.release_after)
                continue;
            auto& rk = ranks[static_cast<Sz>(t.rank)];
            rk.rel_media(*t.job);
            rk.cache.release(t.job->lease);
            t.release_after = false;
            t.job->set_fin(t.finish_reason.value_or(FinishReason::cancelled), true);
        }
        pending_publishes.clear();
        deferred_wave_pending = false;
        notify_idle();
    }
    void publish_rank_tasks(int r, Sz& pub_idx, bool offload_on, bool pfx_on) {
        auto& rk = ranks[static_cast<Sz>(r)];
        wave_new_buf.clear();
        wave_ends_buf.clear();
        auto* const new_ptr = offload_on ? &wave_new_buf : nullptr;
        auto* const ends_ptr = offload_on ? &wave_ends_buf : nullptr;
        while (pub_idx < pending_publishes.size() && pending_publishes[pub_idx].rank == r) {
            auto& t = pending_publishes[pub_idx++];
            if (t.release_after) {
                detail::dep_publish_task_item(rk, *t.job, t.commit_end, pfx_on, new_ptr, ends_ptr);
                rk.rel_media(*t.job);
                rk.cache.release(t.job->lease);
                t.release_after = false;
                t.job->set_fin(t.finish_reason.value_or(FinishReason::length), true);
            } else if (t.job->lane >= 0 && !t.job->lease.pages.empty()) {
                detail::dep_publish_task_item(rk, *t.job, t.commit_end, pfx_on, new_ptr, ends_ptr);
            }
        }
        if (offload_on && !wave_new_buf.empty())
            lmcache->stage_offload_wave(r, rk.cache, wave_new_buf, wave_ends_buf,
                                        offload_batch_buf);
        else if (offload_on)
            lmcache->tick_offload_age_staged(r, rk.cache, offload_batch_buf);
    }
    void run_deferred_post_wave(ULock& lk, bool shutdown_only) {
        if (!wake_sigs.empty()) {
            lk.unlock();
            notifier.notify_batch(wake_sigs);
            lk.lock();
        }
        if (shutdown_only) {
            release_shutdown_publishes();
            return;
        }
        const bool offload_on = lmcache && lmcache->active();
        const bool pfx_on = opt.config.prefix_cache_enabled != 0;
        offload_batch_buf.clear();
        Sz pub_idx = 0;
        for (int r = 0; r < dp_ranks; ++r)
            publish_rank_tasks(r, pub_idx, offload_on, pfx_on);
        pending_publishes.clear();
        deferred_wave_pending = false;
        if (!offload_batch_buf.empty()) {
            const auto lm = lmcache;
            lk.unlock();
            if (lm)
                lm->dispatch_offload_batch(offload_batch_buf);
            lk.lock();
        }
        notify_idle();
    }
    void sweep_cancelled_active(DepModel& m) {
        for (int r = 0; r < dp_ranks; ++r)
            for (const auto& j : ranks[r].lanes)
                if (j && (j->cancelled || j->aborted())) {
                    const auto job = j;
                    const bool ab = job->aborted();
                    if (ab)
                        job->in.abort_ctl(SGLANG_ENGINE_ABORT_FINISH_ABORT);
                    ++ranks[r].cnt.cancelled_active, retire(m, r, *job);
                    job->set_fin(ab ? FinishReason::aborted : FinishReason::cancelled, true, true);
                }
    }
    void sweep_cancelled(DepModel& m) {
        if (closing)
            detail::dep_cancel_closing(ranks);
        remove_waiters();
        sweep_cancelled_active(m);
        notify_idle();
    }
    void plan_rank(DepModel& m, int r, DepWave& w) {
        detail::dep_plan_decode(ranks[r], r, w, opt.dep);
        while (w.plans[r].lane_count == 0) {
            DepJob* const y = detail::dep_find_blocked_victim(ranks[r]);
            if (y == nullptr)
                break;
            const auto victim = ranks[r].lanes[y->lane];
            if (victim->in.abort_ctl)
                victim->in.abort_ctl(SGLANG_ENGINE_ABORT_FINISH);
            ++ranks[r].cnt.capacity_rejections, retire(m, r, *victim);
            victim->set_err(std::make_exception_ptr(
                                CapacityError("DEP rank cannot grow its active page leases", true)),
                            false);
            detail::dep_plan_decode(ranks[r], r, w, opt.dep);
        }
    }
    bool should_sleep_idle() const {
        if (opt.config.prefix_cache_enabled != 0 &&
            std::ranges::any_of(ranks, [this](const auto& r) {
                return !r.q.empty() && r.active() < opt.dep.max_lanes && !r.q.front()->health &&
                       !r.q.front()->preprobed;
            }))
            return false;
        return (lmcache && !lmcache->is_idle()) || std::ranges::none_of(ranks, [](const auto& r) {
                   return !r.q.empty() && !r.active() && r.staging.empty();
               });
    }
    bool run_iteration(ULock& lk, DepModel& m, DepGpuLauncher& launcher, WavePacing& pacing) {
        if (wave_inflight) {
            lk.unlock();
            const auto res = launcher.wait();
            lk.lock();
            wave_inflight = false;
            if (res.err)
                std::rethrow_exception(res.err);
            commit_wave_fast(m, wave_buf, step_buf,
                             WaveTiming{res.done_at, res.elapsed_ns, inflight_prof_ep});
            deferred_wave_pending = true;
        }
        if (closing) {
            if (deferred_wave_pending)
                run_deferred_post_wave(lk, true);
            sweep_cancelled(m);
            return false;
        }
        if (!deferred_wave_pending) {
            drain_lmcache();
            remove_waiters();
        }
        const U64 sub_before = submit_epoch;
        sweep_cancelled_active(m);
        for (int r = 0; r < dp_ranks; ++r)
            admit_fast(m, r);
        wave_buf.reset(dp_ranks);
        for (int r = 0; r < dp_ranks; ++r)
            plan_rank(m, r, wave_buf);
        int next_debt = pacing.decode_debt;
        int next_hold = pacing.pre_hold;
        detail::dep_complete_plan(ranks, wave_buf, opt.dep, next_debt, next_hold);
        pacing.decode_debt = next_debt;
        pacing.pre_hold = next_hold;
        if (wave_buf.width != 0) {
            wave_buf.snapshot_pages();
            inflight_prof_ep = prof_ep;
            wave_inflight = true;
            launcher.launch(waves + 1, wave_buf.plans, dp_ranks, step_buf);
        }
        if (deferred_wave_pending)
            run_deferred_post_wave(lk, false);
        bool made_ready = drain_lmcache();
        remove_waiters();
        made_ready |= pre_probe_queues(lk, launcher);
        if (!wave_inflight) {
            flush_pending_offloads(lk);
            if (!made_ready && submit_epoch == sub_before && !lmcache_wakeup && !closing &&
                should_sleep_idle()) {
                notify_idle();
                cv.wait(lk);
            }
        }
        return true;
    }
    void run() {
        try {
            auto dopt = opt.dep;
            DepModel m(prov, dopt);
            DepGpuLauncher launcher(m);
            ULock lk(mu);
            const int cap = dopt.page_capacity;
            ranks.reserve(static_cast<Sz>(dp_ranks));
            for (int r = 0; r < dp_ranks; ++r) {
                ranks.emplace_back(cap);
                ranks.back().cache.set_cache_identity(cache_identity);
            }
            std::shared_ptr<DepLmcache> lm;
            if (kv_prov.api != nullptr && kv_prov.ctx != nullptr) {
                lm = std::make_shared<DepLmcache>(kv_prov, m,
                                                  DepLmcacheOptions{
                                                      dp_ranks,
                                                      opt.dep.max_lanes,
                                                      opt.config.prefix_cache_enabled != 0,
                                                  },
                                                  [this] { wake_from_lmcache(); });
                lmcache = lm;
            }
            struct LmGuard {
                DepEngine* eng;
                std::shared_ptr<DepLmcache>& lm;
                ULock& lk;
                LmGuard(DepEngine* e, std::shared_ptr<DepLmcache>& l, ULock& u)
                    : eng(e), lm(l), lk(u) {
                }
                ~LmGuard() {
                    if (!lm)
                        return;
                    if (lk.owns_lock()) {
                        for (int r = 0;
                             r < eng->dp_ranks && r < static_cast<int>(eng->ranks.size()); ++r)
                            lm->discard_pending_offloads(r, eng->ranks[static_cast<Sz>(r)].cache);
                        lk.unlock();
                    }
                    lm->shutdown();
                    lk.lock();
                    eng->drain_lmcache();
                    eng->lmcache.reset();
                }
                LmGuard(const LmGuard&) = delete;
                LmGuard& operator=(const LmGuard&) = delete;
                LmGuard(LmGuard&&) = delete;
                LmGuard& operator=(LmGuard&&) = delete;
            } const lm_guard{this, lm, lk};
            const LauncherGuard launcher_guard{wave_inflight, launcher, lk};
            started = true, cv.notify_all();
            wake_sigs.reserve(static_cast<Sz>(kMaxDepLanes) * static_cast<Sz>(dp_ranks));
            pending_publishes.reserve(static_cast<Sz>(kMaxDepLanes) * static_cast<Sz>(dp_ranks));
            wave_new_buf.reserve(64);
            wave_ends_buf.reserve(kMaxDepLanes);
            offload_batch_buf.reserve(static_cast<Sz>(dp_ranks) * 2);
            WavePacing pacing{};
            while (run_iteration(lk, m, launcher, pacing)) {
            }
        } catch (...) {
            const Lock lk(mu);
            fail(std::current_exception());
        }
    }
    Ticket submit(int dp_rank, std::vector<EnginePrompt>& prompts) override {
        const bool rank_ok =
            (dp_ranks == 1 && dp_rank == -1) || (dp_rank >= 0 && dp_rank < dp_ranks);
        auto const sig = std::make_shared<JobSignal>();
        auto const t = std::make_shared<DepTicket>();
        bool prepared = false;
        if (rank_ok && !engine_inactive.load(std::memory_order_acquire)) {
            t->reserve(prompts.size());
            for (auto& p : prompts) {
                auto j = std::make_shared<DepJob>(0, std::move(p), opt.dep.mtp_steps, false, sig);
                prepare_job(j);
                t->push_back(std::move(j));
            }
            prepared = true;
        }
        const Lock lk(mu);
        if (fail_err)
            std::rethrow_exception(fail_err);
        if (closing || resetting)
            throw CacheResetUnavailable("DEP scheduler is quiescing");
        auto& rk = request_rank(dp_rank);
        remove_waiters();
        const auto queued = rk.q.size();
        try {
            if (!prepared) {
                t->reserve(prompts.size());
                for (auto& p : prompts) {
                    auto j =
                        std::make_shared<DepJob>(0, std::move(p), opt.dep.mtp_steps, false, sig);
                    prepare_job(j);
                    t->push_back(std::move(j));
                }
            }
            for (const auto& j : *t) {
                j->seq = ++seq;
                detail::dep_enqueue_prepared(rk, j, opt.dep_max_waiting);
            }
        } catch (...) {
            while (rk.q.size() > queued)
                rk.q.pop_back();
            throw;
        }
        rk.cnt.routed += t->size();
        ++submit_epoch;
        return cv.notify_all(), t;
    }
    void cancel_ticket(const Ticket& tk) noexcept override {
        const Lock lk(mu);
        cancel_jobs(*static_cast<const DepTicket*>(tk.get())), cv.notify_all();
    }
    void drain_ticket(const Ticket& tk) noexcept override {
        detail::dep_drain_ticket(*static_cast<const DepTicket*>(tk.get()));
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
            cv.notify_all();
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
            const auto cached =
                show && !cb.indexed && t.front()->admitted ? static_cast<Sz>(t.front()->hit) : 0;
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
                sig.cv.wait_for(jlk, 50ms);
        }
        return true;
    }
    void notify_abort() noexcept override {
        const Lock lk(mu);
        remove_waiters(), cv.notify_all();
    }
    void quiesce_engine() override {
        std::shared_ptr<DepLmcache> lm;
        {
            ULock lk(mu);
            ++idle_waiters, cv.wait(lk, [&] { return fail_err || idle(); }), --idle_waiters;
            lm = lmcache;
        }
        if (lm && lm->active())
            lm->drain_external(false);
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
        EngineRuntimeState out{
            ready_locked(),
            0,
            cnt.generation_tokens,
            detail::dep_exception_message(fail_err),
        };
        out.dep_rank_count = static_cast<int>(ranks.size());
        for (Sz r = 0; r < ranks.size(); ++r)
            out.dep_pending_prefill_rows[r] =
                ranks[r].pending_prefill_rows(opt, out.running_requests);
        return out;
    }
    std::string lmcache_config_json() const override {
        std::shared_ptr<DepLmcache> lm;
        {
            const Lock lk(mu);
            lm = lmcache;
        }
        if (!lm || !lm->present() || opt.config.prefix_cache_enabled == 0)
            return {};
        return lm->query_config_json();
    }
    EngineMetrics metrics() const override {
        EngineMetrics out;
        std::shared_ptr<DepLmcache> lm;
        int staging_active = 0;
        {
            const Lock lk(mu);
            lm = lmcache;
            detail::dep_fill_metrics_locked(
                out, {&cnt, &opt, ranks, dp_ranks, epoch, waves, all_waves}, staging_active);
        }
        out.tp_ar_json = read_model_tp_ar_json(prov, opt.config.tp_size);
        if (lm && lm->present() && opt.config.prefix_cache_enabled != 0)
            out.lmcache_json = lm->query_metrics_json(staging_active);
        return out;
    }
    bool reset_prefix_cache() override {
        ULock lk(mu);
        if (closing || resetting)
            return false;
        struct ResetGuard {
            DepEngine& eng;
            ULock& lock;
            ResetGuard(DepEngine& e, ULock& l) : eng(e), lock(l) {
                eng.resetting = true;
                eng.engine_inactive.store(true, std::memory_order_release);
                ++eng.idle_waiters;
            }
            ResetGuard(const ResetGuard&) = delete;
            ResetGuard& operator=(const ResetGuard&) = delete;
            ResetGuard(ResetGuard&&) = delete;
            ResetGuard& operator=(ResetGuard&&) = delete;
            ~ResetGuard() {
                if (!lock.owns_lock())
                    lock.lock();
                --eng.idle_waiters;
                eng.resetting = false;
                eng.engine_inactive.store(eng.closing || static_cast<bool>(eng.fail_err),
                                          std::memory_order_release);
                eng.cv.notify_all();
            }
        } const guard{*this, lk};
        cv.wait(lk, [&] { return fail_err || idle(); });
        if (fail_err)
            std::rethrow_exception(fail_err);
        if (const auto lm = lmcache; lm && lm->active()) {
            lk.unlock();
            lm->drain_external(true);
            lk.lock();
        }
        for (auto& r : ranks) {
            r.cache.reset();
            r.roots = {};
            r.ruses = {};
            r.rpend = {};
        }
        ++epoch;
        return true;
    }
    bool wait_for_generation(int dp_rank, Clock::time_point since, Clock::time_point deadline,
                             const std::function<bool()>& cancelled) override {
        ULock lk(mu);
        auto& rk = request_rank(dp_rank);
        if (!ready_locked() || resetting || cancelled() || Clock::now() >= deadline)
            return false;
        if (rk.last_gen > since && rk.last_gen <= deadline)
            return true;
        EnginePrompt p;
        p.prompt = {0};
        const auto probe =
            std::make_shared<DepJob>(++seq, std::move(p), 0, true, std::make_shared<JobSignal>());
        try {
            detail::dep_enqueue_prepared(rk, probe, opt.dep_max_waiting);
        } catch (const CapacityError&) {
            return false;
        }
        ++submit_epoch;
        ++rk.health_waiters, cv.notify_all();
        while (ready_locked() && !cancelled() && !probe->fin && !probe->err &&
               Clock::now() < deadline && rk.last_gen <= since)
            cv.wait_until(lk, std::min(deadline, Clock::now() + 10ms));
        --rk.health_waiters;
        cancel_jobs({&probe, 1});
        cv.notify_all();
        return rk.last_gen > since && rk.last_gen <= deadline;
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
std::unique_ptr<EngineService> make_dep_engine(ModelProvider p, KvCacheProvider kv,
                                               std::string cache_identity,
                                               const SchedulerOptions& o) {
    auto e = std::make_unique<DepEngine>(p, kv, std::move(cache_identity), o);
    return e->rethrow_failure(), std::move(e);
}
}
