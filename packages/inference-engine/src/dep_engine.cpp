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
using detail::DepJob;
using detail::DepRank;
using detail::DepTicket;
using detail::DepWave;
using detail::JobSignal;
using detail::kDepCtx;
using detail::kDepPageToks;
constexpr int kPT = kDepPageToks;
constexpr int kMaxStagedPerRank = 2;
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
    bool closing = false, resetting = false, started = false, lmcache_wakeup = false;
    int idle_waiters = 0;
    U64 waves = 0, all_waves = 0, epoch = 0, prof_ep = 0, seq = 0;
    EngineMetrics cnt;
    std::optional<EngineProfile> prof;
    Sz prof_lim = 0;
    DepSteps step_buf;
    DepWave wave_buf{detail::kDepRanks};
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
    static void fail_rank(DepRank& r, const std::exception_ptr& e) {
        for (const auto& j : r.q) {
            if (j->aborted())
                j->in.abort_ctl(SGLANG_ENGINE_ABORT_FINISH_ABORT);
            j->set_err(e, false);
        }
        r.q.clear();
        for (const auto& j : r.staged_ready) {
            if (j->aborted())
                j->in.abort_ctl(SGLANG_ENGINE_ABORT_FINISH_ABORT);
            r.cache.release(j->lease), j->set_err(e, false);
        }
        r.staged_ready.clear();
        for (const auto& j : r.staging) {
            j->mark_cancelled();
            if (j->aborted())
                j->in.abort_ctl(SGLANG_ENGINE_ABORT_FINISH_ABORT);
            j->set_err(e, false);
        }
        for (auto& j : r.lanes) {
            if (!j)
                continue;
            const auto job = j;
            if (job->in.abort_ctl && job->in.abort_ctl(SGLANG_ENGINE_ABORT_FINISH) == 0)
                job->in.abort_ctl(SGLANG_ENGINE_ABORT_FINISH_ABORT);
            r.rel_media(*job), r.cache.release(job->lease), job->lane = -1, j.reset();
            job->set_err(e, true);
        }
    }
    void fail(const std::exception_ptr& e) {
        fail_err = e;
        for (auto& r : ranks)
            fail_rank(r, e);
        cv.notify_all();
    }
    void retire(DepModel& m, int rank, DepJob& j) {
        auto& r = ranks[rank];
        m.retire(rank, j.lane), r.rel_media(j), r.cache.release(j.lease),
            r.lanes[std::exchange(j.lane, -1)].reset();
    }
    static void finish_cancelled_waiter(DepRank& r, DepJob& j) {
        const bool ab = j.aborted();
        if (ab)
            j.in.abort_ctl(SGLANG_ENGINE_ABORT_FINISH_ABORT);
        ++r.cnt.cancelled_waiters;
        j.set_fin(ab ? FinishReason::aborted : FinishReason::cancelled, true);
    }
    static void remove_rank_waiters(DepRank& r) {
        for (auto it = r.q.begin(); it != r.q.end();) {
            auto& j = **it;
            if (!j.cancelled && !j.aborted()) {
                ++it;
            } else {
                finish_cancelled_waiter(r, j);
                it = r.q.erase(it);
            }
        }
        for (auto it = r.staged_ready.begin(); it != r.staged_ready.end();) {
            auto& j = **it;
            if (!j.cancelled && !j.aborted()) {
                ++it;
            } else {
                r.cache.release(j.lease);
                finish_cancelled_waiter(r, j);
                it = r.staged_ready.erase(it);
            }
        }
        for (const auto& j : r.staging)
            if (j->cancelled || j->aborted())
                j->mark_cancelled();
    }
    void remove_waiters() {
        for (auto& r : ranks)
            remove_rank_waiters(r);
    }
    void cancel_jobs(std::span<const std::shared_ptr<DepJob>> t) {
        for (const auto& j : t)
            if (!j->fin && !j->err && !j->claimed)
                j->mark_cancelled();
        remove_waiters();
    }
    bool idle() const {
        return std::ranges::all_of(ranks,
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
    void handle_completed_load(DepLoadDone& ld) {
        auto& rk = ranks[static_cast<Sz>(ld.rank)];
        auto j = std::static_pointer_cast<DepJob>(ld.job);
        rk.staging.remove(j);
        if (j->cancelled || j->aborted() || closing || fail_err) {
            rk.cache.free_staging_pages(ld.phys_ids);
            if (ld.base.pages > 0)
                rk.cache.unpin_chain(ld.base.tail);
            if (!j->fin && !j->err)
                finish_cancelled_waiter(rk, *j);
            return;
        }
        if (ld.loaded_pages <= 0) {
            rk.cache.free_staging_pages(ld.phys_ids);
            if (ld.base.pages > 0)
                rk.cache.unpin_chain(ld.base.tail);
            rk.q.push_front(std::move(j));
            return;
        }
        if (ld.loaded_pages < static_cast<int>(ld.phys_ids.size()))
            rk.cache.free_staging_pages(
                std::span<const int32_t>(ld.phys_ids).subspan(static_cast<Sz>(ld.loaded_pages)));
        std::vector<int32_t> chain;
        rk.cache.install_external_pages(
            ld.base, j->in.prompt, j->in.options.prefix_cache_salt,
            std::span<const int32_t>(ld.phys_ids).first(static_cast<Sz>(ld.loaded_pages)), chain);
        j->lease.pages = chain;
        j->lease.canonical_pages = std::move(chain);
        j->lease.published = ld.base.pages + ld.loaded_pages;
        j->hit = j->lease.published * kPT;
        rk.staged_ready.push_back(std::move(j));
    }
    void drain_lmcache() {
        lmcache_wakeup = false;
        if (!lmcache || !lmcache->has_completions())
            return;
        lmcache->drain_completions(done_offloads_buf, done_loads_buf);
        for (const auto& d : done_offloads_buf)
            for (const int32_t leaf : d.pin_leaves)
                ranks[static_cast<Sz>(d.rank)].cache.unpin_chain(leaf);
        for (auto& ld : done_loads_buf)
            handle_completed_load(ld);
        if (!done_offloads_buf.empty() || !done_loads_buf.empty())
            notify_idle();
    }
    void flush_pending_offloads() {
        if (!lmcache || !lmcache->active())
            return;
        for (int r = 0; r < dp_ranks; ++r)
            lmcache->flush_offload_rank(r, ranks[static_cast<Sz>(r)].cache);
    }
    DepRank& request_rank(int rank) {
        if (dp_ranks == 1 && rank == -1)
            return ranks.front();
        detail::dep_chk_arg(rank >= 0 && rank < dp_ranks, "Invalid DEP data parallel rank");
        return ranks[rank];
    }
    void enqueue(DepRank& o, const std::shared_ptr<DepJob>& j) const {
        const auto& in = j->in;
        detail::dep_chk_arg(in.options.max_new_tokens >= 0 && j->pend > 0,
                            "Invalid DEP target token count");
        read_dep_media(prov, in, j->pend, j->spans, j->rooted);
        if (j->pend > kDepCtx || in.options.max_new_tokens > kDepCtx - j->pend ||
            detail::dep_pages_for(j->pend + in.options.max_new_tokens) > o.cache.stats().capacity) {
            ++o.cnt.capacity_rejections;
            throw CapacityError("DEP request exceeds context or empty-rank page capacity", false);
        }
        if (o.q.size() + static_cast<Sz>(o.staging_count()) >=
            static_cast<Sz>(opt.dep_max_waiting)) {
            ++o.cnt.queue_rejections;
            throw CapacityError("DEP rank admission queue is full", true);
        }
        o.q.push_back(j);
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
    void finish_admit(DepRank& rk, const std::shared_ptr<DepJob>& j, std::shared_ptr<DepJob>*& slot,
                      std::shared_ptr<DepJob>* end) {
        j->mark_admitted(j->hit), *slot = j, slot = std::find(std::next(slot), end, nullptr);
        if (!j->health)
            ++rk.cnt.admitted, rk.cnt.queue_wait_ns += detail::dep_ns_since(j->queued),
                rk.cnt.cache_hits += static_cast<U64>(j->hit != 0),
                rk.cnt.cache_misses += static_cast<U64>(j->hit == 0), rk.cnt.matched_rows += j->hit,
                cnt.cache.hits += static_cast<U64>(j->hit != 0), cnt.cache.cached_tokens += j->hit,
                rk.cnt.max_active_observed = std::max(rk.cnt.max_active_observed, rk.active());
    }
    bool try_stage_lmcache(int r, DepRank& rk, const std::shared_ptr<DepJob>& j,
                           const cache::DepPrefix& local, bool c) {
        if (!lmcache || !lmcache->active() || !c || j->rooted || j->lmcache_attempted ||
            rk.staging_count() >= kMaxStagedPerRank)
            return false;
        const int max_full = DepRank::probe_limit(*j) / kPT;
        if (max_full <= local.pages)
            return false;
        const int suffix_cnt = max_full - local.pages;
        const uint32_t min_pg = lmcache->min_load_pages();
        if (suffix_cnt < static_cast<int>(min_pg)) {
            lmcache->record_hint_miss_pages(static_cast<U64>(suffix_cnt));
            return false;
        }
        std::vector<SglangKvKeyV1> keys;
        const int first_cnt = std::min(suffix_cnt, static_cast<int>(min_pg));
        rk.cache.compute_suffix_keys(local, j->in.prompt, j->in.options.prefix_cache_salt,
                                     local.pages, first_cnt, keys);
        uint32_t hint = lmcache->lookup_prefix_hint(keys);
        if (hint < min_pg) {
            lmcache->record_hint_miss_pages(static_cast<U64>(suffix_cnt));
            return false;
        }
        while (hint == keys.size() && static_cast<int>(keys.size()) < suffix_cnt) {
            const int cur = static_cast<int>(keys.size());
            const int chunk = std::min(suffix_cnt - cur, std::max(32, cur * 2));
            cache::DepPageCache::extend_suffix_keys(keys.back(), j->in.prompt, local.pages + cur,
                                                    chunk, keys);
            const uint32_t more =
                lmcache->lookup_prefix_hint(std::span<const SglangKvKeyV1>(keys).subspan(cur));
            hint += more;
            if (more < static_cast<uint32_t>(chunk))
                break;
        }
        const auto st = rk.cache.stats();
        const int64_t avail =
            static_cast<int64_t>(st.capacity) - static_cast<int64_t>(st.pinned_pages) -
            static_cast<int64_t>(lmcache->decode_headroom()) - static_cast<int64_t>(local.unpinned);
        const int load_pages =
            static_cast<int>(std::min<int64_t>(hint, std::max<int64_t>(0, avail)));
        if (load_pages < static_cast<int>(min_pg)) {
            lmcache->record_hint_miss_pages(static_cast<U64>(suffix_cnt));
            return false;
        }
        if (local.pages > 0)
            rk.cache.pin_chain(local.tail);
        std::vector<int32_t> phys_ids;
        if (!rk.cache.reserve_for_staging(load_pages, lmcache->decode_headroom(), phys_ids)) {
            if (local.pages > 0)
                rk.cache.unpin_chain(local.tail);
            lmcache->record_hint_miss_pages(static_cast<U64>(suffix_cnt));
            return false;
        }
        if (suffix_cnt > load_pages)
            lmcache->record_hint_miss_pages(static_cast<U64>(suffix_cnt - load_pages));
        keys.resize(static_cast<Sz>(load_pages));
        j->lmcache_attempted = true;
        j->staging_hit = local.pages * kPT;
        rk.staging.splice(rk.staging.end(), rk.q, rk.q.begin());
        lmcache->submit_load(DepLoadRequest{
            r,
            local,
            std::move(keys),
            std::move(phys_ids),
            j,
            [j] { return j->staging_cancelled.load(std::memory_order_acquire) || j->aborted(); },
        });
        return true;
    }
    void admit(DepModel& m, int r) {
        auto& rk = ranks[r];
        if (rk.staged_ready.empty() && rk.q.empty())
            return;
        auto* const end = rk.lanes.begin() + opt.dep.max_lanes;
        auto* slot = std::find(rk.lanes.begin(), end, nullptr);
        while (!rk.staged_ready.empty() && slot != end) {
            const auto j = rk.staged_ready.front();
            const auto& p = j->in;
            const bool c = opt.config.prefix_cache_enabled != 0 && !j->health;
            if (!rk.cache.reserve(j->lease,
                                  detail::dep_pages_for(
                                      j->pend + static_cast<int>(p.options.max_new_tokens > 0)))) {
                ++cnt.resident_admission_retries;
                return;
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
            finish_admit(rk, j, slot, end);
        }
        while (!rk.q.empty() && slot != end) {
            const auto j = rk.q.front();
            const auto& p = j->in;
            const bool c = opt.config.prefix_cache_enabled != 0 && !j->health;
            const auto match = rk.probe(*j, c);
            if (try_stage_lmcache(r, rk, j, match.prefix, c))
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
            finish_admit(rk, j, slot, end);
        }
    }
    void publish_commit(DepRank& rk, DepJob& j, const DepStep& res,
                        std::vector<cache::DepPublishedPage>* wave_new,
                        std::vector<Sz>* wave_ends) const {
        if (j.rooted) {
            rk.pub_root(j, j.dep_admit.captures[0].slot, j.mends[0]);
            rk.pub_root(j, j.anc_slot, j.anc_end);
            rk.pub_root(j, j.dep_admit.captures[1].slot, j.mends[1]);
        } else if (opt.config.prefix_cache_enabled != 0 &&
                   j.in.options.publish_prefix_checkpoints && !j.health) {
            detail::dep_push_hist(j.hist, res.output);
            detail::dep_push_hist(j.hist, res.overflow);
            const Sz before = wave_new != nullptr ? wave_new->size() : 0;
            rk.cache.publish(j.lease, j.in.prompt, j.hist, j.in.options.prefix_cache_salt,
                             std::min(j.pos, j.pend + j.emitted), j.spans, wave_new);
            if (wave_new != nullptr && wave_ends != nullptr && wave_new->size() > before)
                wave_ends->push_back(wave_new->size());
        }
    }
    static void validate_commit(const SglangModelDepLanePlanV2& ln, const DepStep& res) {
        const int span = ln.end - ln.begin;
        if (res.committed_end < ln.begin || res.committed_end > ln.end || res.draft_rows < 0 ||
            res.draft_rows >= span + 1 ||
            (ln.phase == SGLANG_MODEL_DEP_PHASE_DECODE && res.draft_rows + 1 > span))
            throw std::runtime_error("Invalid model DEP wave result");
    }
    void commit(DepModel& m, int r, const SglangModelDepLanePlanV2& ln, DepStep& res,
                Clock::time_point wave_now, bool& notify_health,
                std::vector<cache::DepPublishedPage>* wave_new, std::vector<Sz>* wave_ends) {
        auto& rk = ranks[r];
        auto& j = *rk.lanes[ln.lane];
        validate_commit(ln, res);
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
        publish_commit(rk, j, res, wave_new, wave_ends);
        if (em != 0) {
            rk.last_gen = wave_now, cnt.generation_tokens += j.health ? 0 : em;
            notify_health |= rk.health_waiters > 0;
        }
        if (res.output.token || res.output.prompt_logprobs || res.output.label_logprobs) {
            j.push_step_quiet(std::move(res));
            if (wake_sigs.empty() || wake_sigs.back().get() != j.sig.get())
                wake_sigs.push_back(j.sig);
        }
        if (fin) {
            const auto keep = rk.lanes[ln.lane];
            if (in.abort_ctl)
                in.abort_ctl(SGLANG_ENGINE_ABORT_FINISH);
            retire(m, r, *keep), keep->set_fin(*fin, true);
        } else if (ln.phase == SGLANG_MODEL_DEP_PHASE_DECODE) {
            rk.cache.trim(j.lease, detail::dep_pages_for(j.pos + 1));
        }
    }
    void commit_rank(DepModel& m, const SglangModelDepRankPlanV2& p, DepSteps& res,
                     Clock::time_point wave_now, U64 ns, bool offload_on, bool& notify_health) {
        auto& c = ranks[p.rank].cnt;
        const bool tr = opt.config.trace_batches != 0;
        const auto before = tr ? c.accepted_draft_rows : 0;
        if (p.lane_count == 0)
            ++c.dummy_waves, c.dummy_wave_ns += ns;
        int rows = 0;
        wave_new_buf.clear();
        wave_ends_buf.clear();
        auto* const new_ptr = offload_on ? &wave_new_buf : nullptr;
        auto* const ends_ptr = offload_on ? &wave_ends_buf : nullptr;
        for (const auto& ln : std::span(p.lanes, p.lane_count)) {
            auto& r = res[p.rank][ln.lane];
            commit(m, p.rank, ln, r, wave_now, notify_health, new_ptr, ends_ptr);
            rows +=
                ln.phase == SGLANG_MODEL_DEP_PHASE_PREFILL ? ln.end - ln.begin : 1 + r.draft_rows;
            r = DepStep{};
        }
        if (offload_on && !wave_new_buf.empty())
            lmcache->stage_offload_wave(p.rank, ranks[p.rank].cache, wave_new_buf, wave_ends_buf,
                                        offload_batch_buf);
        else if (offload_on)
            lmcache->tick_offload_age_staged(p.rank, ranks[p.rank].cache, offload_batch_buf);
        c.max_target_rows_observed = std::max(c.max_target_rows_observed, rows);
        if (tr)
            std::cerr << ("verification result wave=" + std::to_string(waves) +
                          " rank=" + std::to_string(p.rank) + " accepted_draft_tokens=" +
                          std::to_string(c.accepted_draft_rows - before) + '\n');
    }
    void run_wave(ULock& lk, DepModel& m, DepWave& w, DepSteps& res) {
        const auto t0 = Clock::now();
        const auto ep = prof_ep;
        lk.unlock(), m.advance(waves + 1, w.plans, dp_ranks, res), lk.lock();
        const auto wave_now = Clock::now();
        const auto ns = static_cast<U64>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(wave_now - t0).count());
        if (++waves; prof && prof_ep == ep && prof->steps.size() < prof_lim)
            prof->steps.push_back({ns, w.width, w.pre, w.dec, 0, 0});
        const bool offload_on = lmcache && lmcache->active();
        bool notify_health = false;
        offload_batch_buf.clear();
        for (int idx = 0; idx < w.rank_count; ++idx)
            commit_rank(m, w.plans[idx], res, wave_now, ns, offload_on, notify_health);
        all_waves += static_cast<U64>(std::all_of(w.rows.begin(), w.rows.begin() + w.rank_count,
                                                  [](int n) { return n > 0; }));
        if (notify_health)
            cv.notify_all();
        notify_idle();
        if (!wake_sigs.empty() || !offload_batch_buf.empty()) {
            const auto lm = lmcache;
            lk.unlock();
            notifier.notify_batch(wake_sigs);
            if (lm && !offload_batch_buf.empty())
                lm->dispatch_offload_batch(offload_batch_buf);
            lk.lock();
        }
    }
    void cancel_closing() {
        for (const auto& r : ranks) {
            for (const auto& j : r.q)
                j->mark_cancelled();
            for (const auto& j : r.staging)
                j->mark_cancelled();
            for (const auto& j : r.staged_ready)
                j->mark_cancelled();
            for (const auto& j : r.lanes)
                if (j)
                    j->mark_cancelled();
        }
    }
    void sweep_cancelled(DepModel& m) {
        if (closing)
            cancel_closing();
        remove_waiters();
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
    bool run_iteration(ULock& lk, DepModel& m, int& decode_debt, int& pre_hold) {
        drain_lmcache();
        sweep_cancelled(m);
        if (closing)
            return false;
        for (int r = 0; r < dp_ranks; ++r)
            admit(m, r);
        wave_buf.reset(dp_ranks);
        for (int r = 0; r < dp_ranks; ++r)
            plan_rank(m, r, wave_buf);
        int next_debt = decode_debt;
        int next_hold = pre_hold;
        detail::dep_complete_plan(ranks, wave_buf, opt.dep, next_debt, next_hold);
        if (wave_buf.width != 0)
            run_wave(lk, m, wave_buf, step_buf);
        else
            flush_pending_offloads();
        decode_debt = next_debt;
        pre_hold = next_hold;
        if (wave_buf.width == 0 && !lmcache_wakeup &&
            ((lmcache && !lmcache->is_idle()) || std::ranges::none_of(ranks, [](const auto& r) {
                 return !r.q.empty() && !r.active() && r.staging.empty();
             }))) {
            notify_idle(), cv.wait(lk);
        }
        return true;
    }
    void run() {
        try {
            auto dopt = opt.dep;
            DepModel m(prov, dopt);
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
            started = true, cv.notify_all();
            wake_sigs.reserve(static_cast<Sz>(kMaxDepLanes) * static_cast<Sz>(dp_ranks));
            wave_new_buf.reserve(64);
            wave_ends_buf.reserve(kMaxDepLanes);
            offload_batch_buf.reserve(static_cast<Sz>(dp_ranks) * 2);
            int decode_debt = 0;
            int pre_hold = 0;
            while (run_iteration(lk, m, decode_debt, pre_hold)) {
            }
        } catch (...) {
            const Lock lk(mu);
            fail(std::current_exception());
        }
    }
    Ticket submit(int dp_rank, std::vector<EnginePrompt>& prompts) override {
        const Lock lk(mu);
        if (fail_err)
            std::rethrow_exception(fail_err);
        if (closing || resetting)
            throw CacheResetUnavailable("DEP scheduler is quiescing");
        auto& rk = request_rank(dp_rank);
        remove_waiters();
        const auto queued = rk.q.size();
        auto const sig = std::make_shared<JobSignal>();
        auto const t = std::make_shared<DepTicket>();
        t->reserve(prompts.size());
        try {
            for (auto& p : prompts) {
                auto j =
                    std::make_shared<DepJob>(++seq, std::move(p), opt.dep.mtp_steps, false, sig);
                enqueue(rk, j), t->push_back(std::move(j));
            }
        } catch (...) {
            while (rk.q.size() > queued)
                rk.q.pop_back();
            throw;
        }
        rk.cnt.routed += t->size();
        return cv.notify_all(), t;
    }
    void cancel_ticket(const Ticket& tk) noexcept override {
        const Lock lk(mu);
        cancel_jobs(*static_cast<const DepTicket*>(tk.get())), cv.notify_all();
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
            out = cnt;
            lm = lmcache;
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
                staging_active += r.staging_count();
                rs = r.cnt, rs.active = r.active(),
                rs.waiting = static_cast<int>(r.q.size()) + r.staging_count(),
                rs.resident_pages = pg.resident_pages, rs.pinned_pages = pg.pinned_pages,
                rs.evictions = pg.evictions,
                out.cache.device_bytes += static_cast<Sz>(pg.capacity) * cache::dep_page_bytes,
                out.cache.entries += pg.resident_pages, out.cache.pages += pg.resident_pages,
                out.cache.stores += pg.stores, out.cache.evictions += pg.evictions;
            }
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
            enqueue(rk, probe);
        } catch (const CapacityError&) {
            return false;
        }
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
