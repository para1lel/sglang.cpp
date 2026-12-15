#include "sglang/inference_engine/detail/dep_state.h"
#include <algorithm>
#include <chrono>
#include <exception>
#include <stdexcept>
#include <utility>
namespace sglang::engine::detail {
namespace {
using Clock = EngineService::Clock;
using Lock = std::scoped_lock<std::mutex>;
using ULock = std::unique_lock<std::mutex>;
}
DepGpuLauncher::DepGpuLauncher(DepModel& model) : model_(model), thread_([this] { run(); }) {
}
DepGpuLauncher::~DepGpuLauncher() {
    stop();
}
void DepGpuLauncher::launch(std::uint64_t seq, const DepPlans& plans, int rank_count,
                            DepSteps& steps) {
    {
        const Lock lk(mu_);
        seq_ = seq;
        plans_ = &plans;
        rank_count_ = rank_count;
        steps_ = &steps;
        result_ = {};
        done_.store(false, std::memory_order_release);
        busy_ = true;
    }
    cv_.notify_one();
}
DepGpuWaveResult DepGpuLauncher::wait() {
    ULock lk(mu_);
    cv_.wait(lk, [this] { return !busy_; });
    done_.store(false, std::memory_order_release);
    return std::exchange(result_, {});
}
bool DepGpuLauncher::is_done() const noexcept {
    return done_.load(std::memory_order_acquire);
}
void DepGpuLauncher::stop() noexcept {
    {
        const Lock lk(mu_);
        stopping_ = true;
    }
    cv_.notify_one();
    if (thread_.joinable())
        thread_.join();
}
void DepGpuLauncher::run() {
    for (;;) {
        std::uint64_t seq = 0;
        const DepPlans* plans = nullptr;
        int rank_count = 0;
        DepSteps* steps = nullptr;
        {
            ULock lk(mu_);
            cv_.wait(lk, [this] { return stopping_ || busy_; });
            if (!busy_)
                return;
            seq = seq_;
            plans = plans_;
            rank_count = rank_count_;
            steps = steps_;
        }
        const auto t0 = Clock::now();
        std::exception_ptr err;
        try {
            model_.advance(seq, *plans, rank_count, *steps);
        } catch (...) {
            err = std::current_exception();
        }
        const auto t1 = Clock::now();
        const auto ns = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
        {
            const Lock lk(mu_);
            result_ = {ns, t1, std::move(err)};
            busy_ = false;
            done_.store(true, std::memory_order_release);
        }
        cv_.notify_one();
    }
}
void dep_fail_rank(DepRank& r, const std::exception_ptr& e) {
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
void dep_finish_cancelled_waiter(DepRank& r, DepJob& j) {
    const bool ab = j.aborted();
    if (ab)
        j.in.abort_ctl(SGLANG_ENGINE_ABORT_FINISH_ABORT);
    ++r.cnt.cancelled_waiters;
    j.set_fin(ab ? FinishReason::aborted : FinishReason::cancelled, true);
}
void dep_remove_rank_waiters(DepRank& r) {
    for (auto it = r.q.begin(); it != r.q.end();) {
        auto& j = **it;
        if (!j.cancelled && !j.aborted()) {
            ++it;
        } else {
            dep_finish_cancelled_waiter(r, j);
            it = r.q.erase(it);
        }
    }
    for (auto it = r.staged_ready.begin(); it != r.staged_ready.end();) {
        auto& j = **it;
        if (!j.cancelled && !j.aborted()) {
            ++it;
        } else {
            r.cache.release(j.lease);
            dep_finish_cancelled_waiter(r, j);
            it = r.staged_ready.erase(it);
        }
    }
    for (const auto& j : r.staging)
        if (j->cancelled || j->aborted())
            j->mark_cancelled();
}
bool dep_needs_publish(const DepJob& j, bool prefix_cache_enabled) noexcept {
    if (j.rooted) {
        return (j.dep_admit.captures[0].slot >= 0 && j.pos >= j.mends[0]) ||
               (j.anc_slot >= 0 && j.pos >= j.anc_end) ||
               (j.dep_admit.captures[1].slot >= 0 && j.pos >= j.mends[1]);
    }
    if (!prefix_cache_enabled || !j.in.options.publish_prefix_checkpoints || j.health)
        return false;
    const int end = std::min(j.pos, j.pend + j.emitted);
    return end / kDepPageToks > j.lease.published;
}
bool dep_revalidate_match(const DepRank& rk, const DepJob& j,
                          cache::DepMediaMatch& match) noexcept {
    if (j.rooted) {
        if (match.slot >= 0) {
            if (match.slot >= DepRank::kRoots)
                return false;
            const auto rt = rk.roots[static_cast<std::size_t>(match.slot)];
            if (rt.tail != match.prefix.tail || rt.generation != j.preprobe_tail_gen ||
                !rk.cache.live(rt))
                return false;
        }
        return rk.cache.revalidate_prefix(match.prefix, j.preprobe_tail_gen, true);
    }
    return rk.cache.revalidate_prefix(match.prefix, j.preprobe_tail_gen, false);
}
void dep_validate_prompt_tokens(const EnginePrompt& in) {
    dep_chk_arg(in.options.max_new_tokens >= 0 && !in.prompt.empty(),
                "Invalid DEP target token count");
    const auto non_negative = [](int tok) noexcept { return tok >= 0; };
    dep_chk_arg(std::ranges::all_of(in.prompt, non_negative), "Invalid DEP prompt token ID");
    dep_chk_arg(std::ranges::all_of(in.options.additional_stop_token_ids, non_negative),
                "Invalid DEP stop token ID");
    if (in.options.label_token_ids)
        dep_chk_arg(std::ranges::all_of(*in.options.label_token_ids, non_negative),
                    "Invalid DEP label token ID");
}
void dep_enqueue_prepared(DepRank& o, const std::shared_ptr<DepJob>& j, int max_waiting) {
    const auto& in = j->in;
    if (j->pend > kDepCtx || in.options.max_new_tokens > kDepCtx - j->pend ||
        dep_pages_for(j->pend + in.options.max_new_tokens) > o.cache.stats().capacity) {
        ++o.cnt.capacity_rejections;
        throw CapacityError("DEP request exceeds context or empty-rank page capacity", false);
    }
    if (o.q.size() + static_cast<std::size_t>(o.staging_count()) >=
        static_cast<std::size_t>(max_waiting)) {
        ++o.cnt.queue_rejections;
        throw CapacityError("DEP rank admission queue is full", true);
    }
    o.q.push_back(j);
}
void dep_cancel_closing(std::span<DepRank> ranks) {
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
void dep_validate_commit(const SglangModelDepLanePlanV2& ln, const DepStep& res) {
    const int span = ln.end - ln.begin;
    if (res.committed_end < ln.begin || res.committed_end > ln.end || res.draft_rows < 0 ||
        res.draft_rows >= span + 1 ||
        (ln.phase == SGLANG_MODEL_DEP_PHASE_DECODE && res.draft_rows + 1 > span))
        throw std::runtime_error("Invalid model DEP wave result");
}
void dep_publish_task_item(DepRank& rk, DepJob& j, int commit_end, bool prefix_cache_enabled,
                           std::vector<cache::DepPublishedPage>* wave_new,
                           std::vector<std::size_t>* wave_ends) {
    if (j.rooted) {
        rk.pub_root(j, j.dep_admit.captures[0].slot, j.mends[0]);
        rk.pub_root(j, j.anc_slot, j.anc_end);
        rk.pub_root(j, j.dep_admit.captures[1].slot, j.mends[1]);
    } else if (prefix_cache_enabled && j.in.options.publish_prefix_checkpoints && !j.health) {
        const std::size_t before = wave_new != nullptr ? wave_new->size() : 0;
        rk.cache.publish(j.lease, j.in.prompt, j.hist, j.in.options.prefix_cache_salt, commit_end,
                         j.spans, wave_new);
        if (wave_new != nullptr && wave_ends != nullptr && wave_new->size() > before)
            wave_ends->push_back(wave_new->size());
    }
}
void dep_handle_completed_load(DepRank& rk, DepLoadDone& ld, bool closing_or_failed) {
    auto j = std::static_pointer_cast<DepJob>(ld.job);
    rk.staging.remove(j);
    if (j->cancelled || j->aborted() || closing_or_failed) {
        rk.cache.free_staging_pages(ld.phys_ids);
        if (ld.base.pages > 0)
            rk.cache.unpin_chain(ld.base.tail);
        if (!j->fin && !j->err)
            dep_finish_cancelled_waiter(rk, *j);
        return;
    }
    if (ld.loaded_pages <= 0) {
        rk.cache.free_staging_pages(ld.phys_ids);
        if (ld.base.pages > 0)
            rk.cache.unpin_chain(ld.base.tail);
        j->preprobed = false;
        rk.q.push_front(std::move(j));
        return;
    }
    if (ld.loaded_pages < static_cast<int>(ld.phys_ids.size()))
        rk.cache.free_staging_pages(std::span<const int32_t>(ld.phys_ids)
                                        .subspan(static_cast<std::size_t>(ld.loaded_pages)));
    std::vector<int32_t> chain;
    rk.cache.install_external_pages(
        ld.base, j->in.prompt, j->in.options.prefix_cache_salt,
        std::span<const int32_t>(ld.phys_ids).first(static_cast<std::size_t>(ld.loaded_pages)),
        chain);
    j->lease.pages = chain;
    j->lease.canonical_pages = std::move(chain);
    j->lease.published = ld.base.pages + ld.loaded_pages;
    j->hit = j->lease.published * kDepPageToks;
    rk.staged_ready.push_back(std::move(j));
}
bool dep_try_stage_lmcache_at(DepLmcache* lmcache, int r, DepRank& rk,
                              std::list<std::shared_ptr<DepJob>>::iterator it,
                              const cache::DepPrefix& local, bool c) {
    constexpr int kMaxStagedPerRank = 2;
    const auto& j = *it;
    if (lmcache == nullptr || !lmcache->active() || !c || j->rooted || j->lmcache_attempted ||
        rk.staging_count() >= kMaxStagedPerRank)
        return false;
    const int max_full = DepRank::probe_limit(*j) / kDepPageToks;
    if (max_full <= local.pages)
        return false;
    const int suffix_cnt = max_full - local.pages;
    const uint32_t min_pg = lmcache->min_load_pages();
    if (suffix_cnt < static_cast<int>(min_pg)) {
        lmcache->record_hint_miss_pages(static_cast<std::uint64_t>(suffix_cnt));
        return false;
    }
    std::vector<SglangKvKeyV1> keys;
    const int first_cnt = std::min(suffix_cnt, static_cast<int>(min_pg));
    rk.cache.compute_suffix_keys(local, j->in.prompt, j->in.options.prefix_cache_salt, local.pages,
                                 first_cnt, keys);
    uint32_t hint = lmcache->lookup_prefix_hint(keys);
    if (hint < min_pg) {
        lmcache->record_hint_miss_pages(static_cast<std::uint64_t>(suffix_cnt));
        return false;
    }
    while (hint == keys.size() && static_cast<int>(keys.size()) < suffix_cnt) {
        const int cur = static_cast<int>(keys.size());
        const int chunk = std::min(suffix_cnt - cur, std::max(32, cur * 2));
        cache::DepPageCache::extend_suffix_keys(keys.back(), j->in.prompt, local.pages + cur, chunk,
                                                keys);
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
    const int load_pages = static_cast<int>(std::min<int64_t>(hint, std::max<int64_t>(0, avail)));
    if (load_pages < static_cast<int>(min_pg)) {
        lmcache->record_hint_miss_pages(static_cast<std::uint64_t>(suffix_cnt));
        return false;
    }
    if (local.pages > 0)
        rk.cache.pin_chain(local.tail);
    std::vector<int32_t> phys_ids;
    if (!rk.cache.reserve_for_staging(load_pages, lmcache->decode_headroom(), phys_ids)) {
        if (local.pages > 0)
            rk.cache.unpin_chain(local.tail);
        lmcache->record_hint_miss_pages(static_cast<std::uint64_t>(suffix_cnt));
        return false;
    }
    if (suffix_cnt > load_pages)
        lmcache->record_hint_miss_pages(static_cast<std::uint64_t>(suffix_cnt - load_pages));
    keys.resize(static_cast<std::size_t>(load_pages));
    j->lmcache_attempted = true;
    j->preprobed = false;
    j->staging_hit = local.pages * kDepPageToks;
    rk.staging.splice(rk.staging.end(), rk.q, it);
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
void dep_finish_admit(DepRank& rk, EngineMetrics& cnt, const std::shared_ptr<DepJob>& j,
                      std::shared_ptr<DepJob>*& slot, std::shared_ptr<DepJob>* end) {
    j->mark_admitted(j->hit), *slot = j, slot = std::find(std::next(slot), end, nullptr);
    if (!j->health)
        ++rk.cnt.admitted, rk.cnt.queue_wait_ns += dep_ns_since(j->queued),
            rk.cnt.cache_hits += static_cast<std::uint64_t>(j->hit != 0),
            rk.cnt.cache_misses += static_cast<std::uint64_t>(j->hit == 0),
            rk.cnt.matched_rows += j->hit,
            cnt.cache.hits += static_cast<std::uint64_t>(j->hit != 0),
            cnt.cache.cached_tokens += j->hit,
            rk.cnt.max_active_observed = std::max(rk.cnt.max_active_observed, rk.active());
}
bool dep_pre_probe_rank(DepRank& rk, DepPreProbeArgs args) {
    constexpr int kMaxStagedPerRank = 2;
    if (rk.q.empty())
        return false;
    const int free_lanes = std::max(0, args.max_lanes - rk.active());
    const int budget = std::max(2, free_lanes + 2);
    bool probed_any = false;
    int seen = 0;
    for (auto it = rk.q.begin(); it != rk.q.end() && seen < budget;) {
        const auto next_it = std::next(it);
        const auto j = *it;
        if (j->health) {
            it = next_it;
            continue;
        }
        const auto st = rk.cache.stats();
        const bool already_fresh = j->preprobed && j->preprobe_epoch == st.epoch &&
                                   j->preprobe_stores == st.stores &&
                                   j->preprobe_evictions == st.evictions;
        if (already_fresh) {
            ++seen;
            it = next_it;
            continue;
        }
        if (args.wave_inflight && args.launcher != nullptr && args.launcher->is_done() &&
            (seen > 0 || free_lanes == 0))
            break;
        const auto match = rk.probe(*j, true);
        const bool lm_checked = args.lmcache == nullptr || !args.lmcache->active() || j->rooted ||
                                j->lmcache_attempted || rk.staging_count() < kMaxStagedPerRank;
        if (dep_try_stage_lmcache_at(args.lmcache, args.rank, rk, it, match.prefix, true)) {
            ++seen;
            it = next_it;
            continue;
        }
        j->preprobe_match = match;
        j->preprobe_tail_gen = rk.cache.page_generation(match.prefix.tail);
        j->preprobe_epoch = st.epoch;
        j->preprobe_stores = st.stores;
        j->preprobe_evictions = st.evictions;
        j->preprobe_lmcache_checked = lm_checked;
        j->preprobed = true;
        probed_any = true;
        ++seen;
        it = next_it;
    }
    return probed_any;
}
void dep_fill_metrics_locked(EngineMetrics& out, DepMetricsArgs args, int& staging_active) {
    const auto& opt = *args.opt;
    out = *args.cnt;
    out.dep = DepMetrics{
        args.dp_ranks,
        opt.dep.max_lanes,
        opt.dep.max_target_rows,
        opt.dep_prefix_rewind,
        kDepPageToks,
        cache::dep_page_bytes,
        args.ranks.empty() ? 0 : args.ranks.front().cache.stats().capacity,
        opt.dep_max_waiting,
        args.epoch,
        args.waves,
        {},
    };
    out.dep_all_ranks_active_waves = args.all_waves;
    for (int i = 0; i < args.dp_ranks && i < static_cast<int>(args.ranks.size()); ++i) {
        const auto& r = args.ranks[static_cast<std::size_t>(i)];
        const auto pg = r.cache.stats();
        auto& rs = out.dep->ranks[static_cast<std::size_t>(i)];
        staging_active += r.staging_count();
        rs = r.cnt, rs.active = r.active(),
        rs.waiting = static_cast<int>(r.q.size()) + r.staging_count(),
        rs.resident_pages = pg.resident_pages, rs.pinned_pages = pg.pinned_pages,
        rs.evictions = pg.evictions,
        out.cache.device_bytes += static_cast<std::size_t>(pg.capacity) * cache::dep_page_bytes,
        out.cache.entries += pg.resident_pages, out.cache.pages += pg.resident_pages,
        out.cache.stores += pg.stores, out.cache.evictions += pg.evictions;
    }
}
void dep_drain_ticket(const DepTicket& t) {
    if (t.empty())
        return;
    auto& sig = *t.front()->sig;
    ULock lk(sig.mu);
    sig.cv.wait(lk,
                [&] { return std::ranges::all_of(t, [](const auto& j) { return j->retired; }); });
}
}
