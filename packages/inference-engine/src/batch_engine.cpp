#include "sglang/inference_engine/detail/engine.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>
namespace sglang::engine {
namespace {
using namespace std::chrono_literals;
using Clock = EngineService::Clock;
using TP = Clock::time_point;
using Sel = ModelSession::Selection;
using Steps = ModelSession::Steps;
using U32 = std::uint32_t;
using U64 = std::uint64_t;
using Sz = std::size_t;
using Lock = std::scoped_lock<std::mutex>;
using ULock = std::unique_lock<std::mutex>;
constexpr int kMinLanes = 16;
constexpr int kWideReady = 25;
constexpr auto bit = [](int s) noexcept { return U32{1} << static_cast<unsigned>(s); };
struct Order {
    std::array<int, kMaxLanes> a{};
    int n = 0;
    explicit Order(int lanes) : n(lanes) {
        for (int i = 0; i < n; ++i)
            a[i] = i;
    }
    void push(int s) {
        if (auto *e = a.data() + n, *f = std::find(a.data(), e, s); f != e)
            std::rotate(f, f + 1, e);
    }
    std::span<const int> view() const noexcept {
        return {a.data(), static_cast<Sz>(n)};
    }
};
struct Waiter {
    U64 ticket = 0;
    U32 slots = 0;
    TP until = TP::max();
};
struct Job {
    std::vector<int> prompt;
    Sz prompt_tokens = 0;
    RequestOptions opt;
    const SglangConstraintHandleV2* constraint = nullptr;
    const SglangModelMediaV2* media = nullptr;
    std::array<EngineStep, 2> mb{};
    Sz head = 0;
    Sz size = 0;
    std::optional<FinishReason> fin;
    std::exception_ptr err;
    std::function<int32_t(int32_t)> abort_ctl;
    int cached = 0;
    bool admitted = false;
    bool cancelled = false;
    bool claimed = false;
    bool prefill_done = false;
    bool buf_decode = false;
    bool started = false;
    bool overlapped = false;
    bool grace_exp = false;
    bool health = false;
    TP retry_at;
    bool aborted() const {
        return abort_ctl && abort_ctl(SGLANG_ENGINE_ABORT_QUERY) != 0;
    }
    bool active_cap() const {
        return retry_at != TP{} && !cancelled && !aborted();
    }
    bool ready(bool buf = false, bool cap = false) const {
        return cancelled || aborted() ||
               ((!cap || admitted) && (retry_at == TP{} || Clock::now() >= retry_at) &&
                (buf || (opt.mtp_steps > 0 && buf_decode && started) ? size < 2 : size == 0));
    }
    bool has_out() const {
        return size != 0 && !(overlapped && aborted());
    }
};
using JobPtr = std::shared_ptr<Job>;
using Jobs = std::array<JobPtr, kMaxLanes>;
struct Probe {
    JobPtr job;
    TP deadline;
    bool ok = false;
};
struct Work {
    Jobs jobs;
    Order order;
    bool buf = false;
};
struct BJob {
    JobPtr job;
    Sz idx = 0;
};
using BJobs = std::array<BJob, kMaxLanes>;
constexpr auto any_job = [](const Jobs& js) {
    return std::ranges::any_of(js, [](const auto& j) { return bool(j); });
};
std::string exception_message(const std::exception_ptr& e) {
    if (!e)
        return {};
    try {
        std::rethrow_exception(e);
    } catch (const std::exception& ex) {
        return ex.what();
    } catch (...) {
        return "Unknown engine error";
    }
}
struct BatchEngine final : EngineService {
    const ModelProvider prov;
    const int tp_size;
    const ModelSessionOptions sopt;
    const bool trace;
    const bool graphs;
    const int mtp;
    const int max_act;
    const int max_tok;
    const bool caching;
    mutable std::mutex mu;
    std::condition_variable cv;
    Jobs jobs{};
    std::array<bool, kMaxLanes> gen{}, res{};
    Order adm;
    Order step_ord;
    std::array<Waiter, kMaxLanes> waiters{};
    U64 wseq = 0;
    EngineMetrics cnt;
    std::optional<EngineProfile> prof;
    Sz prof_lim = 0;
    U64 prof_ep = 0;
    std::optional<Probe> probe;
    TP last_gen;
    std::shared_ptr<std::promise<void>> reset_req;
    bool closing = false;
    std::exception_ptr fail;
    std::atomic<bool> failed{false};
    std::jthread worker;
    BatchEngine(ModelProvider p, int tp, ModelSessionOptions o, bool tr, int m)
        : prov(p), tp_size(tp), sopt(o), trace(tr), graphs(o.cuda_graphs), mtp(m),
          max_act(o.max_active), max_tok(o.max_num_batched_tokens),
          caching(o.resident_prefix_cache), adm(max_act), step_ord(max_act) {
        if (max_act < 1 || max_act > kMaxLanes)
            throw std::invalid_argument("Invalid decoder batch service capacity");
    }
    ~BatchEngine() override {
        {
            const Lock lk(mu);
            closing = true;
            if (auto const r = std::exchange(reset_req, nullptr))
                r->set_exception(std::make_exception_ptr(
                    CacheResetUnavailable("Prefix cache service is closing")));
        }
        cv.notify_all();
        if (worker.joinable())
            worker.join();
    }
    BatchEngine(const BatchEngine&) = delete;
    BatchEngine& operator=(const BatchEngine&) = delete;
    BatchEngine(BatchEngine&&) = delete;
    BatchEngine& operator=(BatchEngine&&) = delete;
    void start() {
        std::promise<void> prom;
        auto fut = prom.get_future();
        worker = std::jthread(
            [this](std::promise<void> go) {
                auto const guard = [&](auto&& fn) {
                    try {
                        fn();
                    } catch (...) {
                        fail_jobs(std::current_exception(), true);
                    }
                };
                try {
                    ModelSession b(prov, sopt);
                    {
                        const Lock lk(mu);
                        cnt.cache = b.prefix_cache_stats();
                    }
                    go.set_value();
                    guard([&] { process(b); });
                    guard([&] { b.release_retired_allocations(); });
                    const Lock lk(mu);
                    cnt.cache = b.prefix_cache_stats();
                } catch (...) {
                    try {
                        go.set_exception(std::current_exception());
                    } catch (const std::future_error&) {
                        std::terminate();
                    }
                }
            },
            std::move(prom));
        fut.get();
    }
    void fail_jobs(const std::exception_ptr& e, bool perm) {
        const Lock lk(mu);
        if (perm) {
            fail = e;
            failed.store(true);
            if (auto const r = std::exchange(reset_req, nullptr))
                r->set_exception(e);
        }
        for (auto& j : jobs)
            if (j) {
                if (j->abort_ctl && j->abort_ctl(SGLANG_ENGINE_ABORT_FINISH) == 0 &&
                    !j->cancelled && j->opt.mtp_steps > 0 && j->buf_decode && j->started)
                    j->abort_ctl(SGLANG_ENGINE_ABORT_FINISH_ABORT), j->fin = FinishReason::aborted;
                else
                    j->err = e;
                j.reset();
            }
        cv.notify_all();
    }
    bool idle_probe() const {
        return probe && !reset_req && Clock::now() < probe->deadline && !probe->ok &&
               !probe->job->fin && !probe->job->err && !any_job(jobs) &&
               std::ranges::none_of(gen, std::identity{});
    }
    bool has_run(TP& retry) const {
        retry = TP::max();
        bool cap = false;
        for (const int s : adm.view())
            if (const auto& j = jobs[s]) {
                if (j->ready(false, cap))
                    return true;
                if (!cap && j->active_cap())
                    cap = true, retry = std::min(retry, j->retry_at);
            }
        return false;
    }
    bool cohort(bool buf, bool all = false) const {
        if (!graphs || mtp != 0 || max_act < kMinLanes)
            return false;
        int live = 0;
        int rdy = 0;
        for (const auto& j : jobs)
            if (j) {
                if (j->cancelled || j->aborted() || !j->prefill_done ||
                    (buf && (!j->buf_decode || !j->started)))
                    return false;
                ++live, rdy += static_cast<int>(j->ready(buf));
            }
        return live == kMaxLanes ? rdy >= kWideReady
                                 : buf && live >= kMinLanes && rdy >= (all ? live : 1);
    }
    bool has_admitting() const {
        for (const int s : adm.view())
            if (const auto& j = jobs[s]) {
                if (j->active_cap())
                    return false;
                if (!j->admitted && !j->cancelled && !j->aborted() && j->ready())
                    return true;
            }
        return false;
    }
    void wait_grace(ULock& lk, const JobPtr* end) {
        const bool live_decode = std::any_of(jobs.cbegin(), end, [](const auto& j) {
            return j && j->admitted && j->prefill_done && !j->cancelled && !j->aborted() &&
                   j->ready();
        });
        if (live_decode)
            return;
        const bool admitting = has_admitting();
        if (cv.wait_for(lk, 1ms, [&] {
                return closing || reset_req || cohort(true, true) || cohort(false) ||
                       std::all_of(jobs.cbegin(), end, [admitting](const auto& j) {
                           return j ? j->size == 0 || j->grace_exp || j->ready() : !admitting;
                       });
            }))
            return;
        for (const auto& j : jobs)
            if (j && j->size != 0 && !j->ready())
                j->grace_exp = true;
        ++cnt.mailbox_grace_timeouts;
    }
    std::optional<Work> wait_jobs(ModelSession& b) {
        ULock lk(mu);
        const auto* end = jobs.data() + max_act;
        TP retry;
        const auto rdy = [&] {
            return closing || reset_req || cohort(true) || idle_probe() || has_run(retry);
        };
        if (!any_job(jobs) && !cv.wait_for(lk, 5s, rdy))
            lk.unlock(), b.release_retired_allocations(), lk.lock(),
                cnt.cache = b.prefix_cache_stats();
        while (!rdy())
            if (retry == TP::max())
                cv.wait(lk);
            else if (cv.wait_until(lk, retry) == std::cv_status::timeout)
                lk.unlock(), b.release_retired_allocations(), lk.lock();
        wait_grace(lk, end);
        if (closing)
            return std::nullopt;
        if (probe && idle_probe())
            jobs.front() = probe->job;
        return Work{jobs, adm, cohort(true)};
    }
    std::optional<U64> begin_iter(ModelSession& b) {
        ULock lk(mu);
        if (const auto req = reset_req) {
            lk.unlock();
            std::exception_ptr e;
            try {
                b.reset_prefix_cache();
            } catch (...) {
                e = std::current_exception();
            }
            const auto st = b.prefix_cache_stats();
            lk.lock(), cnt.cache = st;
            if (reset_req == req)
                e ? req->set_exception(e) : req->set_value(), reset_req.reset();
            return cv.notify_all(), std::nullopt;
        }
        return prof && prof->steps.size() < prof_lim ? prof_ep : 0;
    }
    bool defer_cap(Job& j, std::exception_ptr e) {
        if (!caching)
            return false;
        try {
            std::rethrow_exception(std::move(e));
        } catch (const CapacityError& c) {
            if (!c.retryable())
                return false;
        } catch (...) {
            return false;
        }
        const Lock lk(mu);
        if (j.retry_at != TP{} &&
            std::ranges::none_of(jobs, [](const auto& c) { return c && c->admitted; }))
            return false;
        j.retry_at = Clock::now() + 10ms, ++cnt.resident_admission_retries;
        return true;
    }
    bool admit(ModelSession& b, int s, Job& j) {
        try {
            if (caching) {
                j.opt.claim_completion = [this, cur = &j] {
                    const Lock lk(mu);
                    if (cur->cancelled || closing)
                        return false;
                    cur->claimed = !cur->abort_ctl ||
                                   cur->abort_ctl(SGLANG_ENGINE_ABORT_CLAIM_COMPLETION) != 0;
                    return cur->claimed;
                };
            }
            j.cached = b.admit(s, std::move(j.prompt), j.opt, j.constraint, j.media);
            step_ord.push(s);
            const Lock lk(mu);
            return j.retry_at = {}, j.admitted = true, cv.notify_all(), true;
        } catch (...) {
            if (!b.available())
                throw;
            const auto e = std::current_exception();
            if (defer_cap(j, e))
                return false;
            const Lock lk(mu);
            j.retry_at = {};
            if (!j.abort_ctl || j.abort_ctl(SGLANG_ENGINE_ABORT_FINISH) != 0)
                j.err = e;
            else
                j.abort_ctl(SGLANG_ENGINE_ABORT_FINISH_ABORT), j.fin = FinishReason::aborted;
            return jobs[s].reset(), cv.notify_all(), false;
        }
    }
    bool prepare(ModelSession& b, int s, const JobPtr& j, bool buf, bool cap) {
        bool cancel = false;
        {
            const Lock lk(mu);
            if (!j || !j->ready(buf, cap))
                return false;
            cancel = j->cancelled || j->aborted();
        }
        if (cancel) {
            if (j->admitted)
                b.cancel(s);
            const Lock lk(mu);
            return j->retry_at = {}, publish(s, *j, {std::nullopt, FinishReason::cancelled}),
                   cv.notify_all(), false;
        }
        return j->admitted || admit(b, s, *j);
    }
    bool publish(int s, Job& j, const EngineStep& st) {
        if ((st.finish_reason || st.sampling_failed || st.constraint_failed) && j.abort_ctl &&
            j.abort_ctl(SGLANG_ENGINE_ABORT_FINISH) == 0 && !j.cancelled)
            return j.abort_ctl(SGLANG_ENGINE_ABORT_FINISH_ABORT), j.fin = FinishReason::aborted,
                                                                  jobs[s].reset(), false;
        const bool pub = (st.token || st.prompt_logprobs || st.label_logprobs) &&
                         !st.sampling_failed && !j.cancelled && !j.aborted();
        if (pub) {
            if (const bool first = !std::exchange(j.prefill_done, true); !j.health)
                cnt.prompt_tokens += first ? j.prompt_tokens : 0,
                    cnt.prefill_requests += static_cast<U64>(first),
                    cnt.generation_tokens +=
                    static_cast<int>(st.token.has_value()) + st.extra_token_count;
            j.overlapped |= j.size != 0, j.mb[(j.head + j.size++) % 2] = st;
        }
        if (st.sampling_failed || st.constraint_failed)
            return j.err = st.constraint_failed ? std::make_exception_ptr(ConstraintError())
                                                : std::make_exception_ptr(SamplingError()),
                   jobs[s].reset(), false;
        if (st.finish_reason)
            j.fin = st.finish_reason, jobs[s].reset();
        return pub;
    }
    int select_work(ModelSession& b, Work& w, Sel& sel) {
        bool cold = true;
        bool has_empty = false;
        bool long_pre = false;
        bool cap_blk = false;
        for (const int s : w.order.view())
            if (const auto& j = w.jobs[s])
                cold &= !j->admitted,
                    sel[s] = prepare(b, s, j, w.buf, cap_blk), cap_blk |= j->retry_at != TP{},
                    long_pre |= cold && sel[s] && !j->health &&
                                j->prompt_tokens >= static_cast<Sz>(j->cached) + max_tok;
            else
                has_empty = true;
        int width = static_cast<int>(std::ranges::count(sel, true));
        int cap = std::min(max_act, max_tok) - width;
        if (!cold || !long_pre || !has_empty || cap_blk || cap <= 0)
            return width;
        U32 added = 0;
        if (const ULock lk(mu, std::try_to_lock); lk && !closing && !reset_req) {
            for (const int s : adm.view())
                if (const auto& j = jobs[s]; cap > 0 && j && j != w.jobs[s] && !j->health &&
                                             !j->admitted && !j->cancelled && !j->aborted())
                    w.jobs[s] = j, added |= bit(s), --cap;
            w.order = adm;
        }
        for (const int s : w.order.view())
            if ((added & bit(s)) != 0)
                sel[s] = prepare(b, s, w.jobs[s], w.buf, cap_blk),
                cap_blk |= w.jobs[s]->retry_at != TP{}, width += static_cast<int>(sel[s]);
        return width;
    }
    void finish_step(U64 ep, const Work& snap, U64 ns, int w, const Sel& sel, const Steps& steps,
                     const EngineStepStats& stats, const PrefixCacheStats& cache) {
        const Lock lk(mu);
        cnt.cache = cache;
        if (ep != 0 && prof && ep == prof_ep && prof->steps.size() != prof_lim && w != 0)
            prof->steps.push_back(make_profile_step(ns, w, steps, stats));
        bool g = false;
        for (int s = 0; s < max_act; ++s)
            g |= sel[s] && publish(s, *snap.jobs[s], steps[s]);
        if (g) {
            last_gen = Clock::now();
            if (probe && last_gen <= probe->deadline)
                probe->ok = true;
        }
    }
    bool run_step(ModelSession& b, U64 ep, const Sel& sel, int w, Steps& steps,
                  EngineStepStats& stats, U64& ns, BatchTrace& tr) {
        if (w == 0)
            return true;
        try {
            const auto t0 = ep != 0 ? Clock::now() : TP{};
            steps = b.advance_chunked(sel, step_ord.view(), trace || ep != 0 ? &stats : nullptr);
            ns = ep != 0 ? std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0)
                               .count()
                         : 0;
            return true;
        } catch (...) {
            if (!b.available())
                throw;
            fail_jobs(std::current_exception(), false);
            if (trace)
                tr.failed(b.request_device_allocation_bytes());
            return false;
        }
    }
    static bool has_unadmitted(const Work& snap) noexcept {
        return std::ranges::any_of(snap.order.view(),
                                   [&](int s) { return snap.jobs[s] && !snap.jobs[s]->admitted; });
    }
    bool has_finished(const Sel& sel, const Steps& steps) const noexcept {
        for (int s = 0; s < max_act; ++s)
            if (sel[s] &&
                (steps[s].finish_reason || steps[s].sampling_failed || steps[s].constraint_failed))
                return true;
        return false;
    }
    void process(ModelSession& b) {
        auto cached_st = caching ? b.prefix_cache_stats() : PrefixCacheStats{};
        auto last_cache_ts = Clock::now();
        bool cache_dirty = false;
        BatchTrace tr(trace && caching, cached_st);
        while (auto snap = wait_jobs(b)) {
            const auto iter = begin_iter(b);
            if (!iter) {
                cache_dirty = true;
                continue;
            }
            const auto ep = *iter;
            Sel sel{};
            const bool had_unadmitted = has_unadmitted(*snap);
            const int w = select_work(b, *snap, sel);
            Steps steps{};
            EngineStepStats stats;
            U64 ns = 0;
            if (!run_step(b, ep, sel, w, steps, stats, ns, tr)) {
                cache_dirty = true;
                continue;
            }
            if (trace)
                tr.step(w, steps, stats, b.request_device_allocation_bytes(),
                        {max_act, max_tok, mtp});
            const auto now = Clock::now();
            const bool need_cache = trace || cache_dirty || had_unadmitted ||
                                    has_finished(sel, steps) || (now - last_cache_ts) >= 100ms;
            if (caching && need_cache) {
                cached_st = b.prefix_cache_stats();
                last_cache_ts = now;
                cache_dirty = false;
            }
            tr.cache(cached_st, steps);
            finish_step(ep, *snap, ns, w, sel, steps, stats, cached_st);
            cv.notify_all();
        }
    }
    JobPtr make_job(const EnginePrompt& item, bool buf, bool per_tok) const {
        auto j = std::make_shared<Job>();
        j->prompt = item.prompt;
        j->prompt_tokens = item.prompt_tokens();
        j->opt = item.options;
        j->opt.mtp_steps = mtp;
        j->abort_ctl = item.abort_ctl;
        j->constraint = item.constraint;
        j->media = item.media;
        const bool ok = mtp > 0 ? per_tok && !j->opt.requires_target_only() &&
                                      !j->opt.label_token_ids && !j->opt.score_prompt &&
                                      j->opt.generated_top_logprobs < 0
                                : j->prompt.size() >= kMaxStepTokens && !j->opt.samples();
        j->buf_decode = buf && ok && j->media == nullptr && j->constraint == nullptr &&
                        !j->opt.eager && j->opt.top_logits == 0;
        return j;
    }
    void register_waiter(int o, const BJobs& act) {
        U32 mask = 0;
        for (int s = 0; s < max_act; ++s)
            mask |= act[s].job ? 0 : bit(s);
        auto& e = waiters[o];
        e.ticket = e.ticket == 0 ? ++wseq : e.ticket;
        e.slots = mask;
        e.until = TP::max();
    }
    bool slot_free(int o, int s, bool multi, TP now, const BJobs& act) const {
        const U32 b = bit(s);
        if (jobs[s] || act[s].job || (s != o && res[s]))
            return false;
        return !multi || std::ranges::none_of(waiters, [&](const Waiter& e) {
            return (e.slots & b) != 0 && e.ticket < waiters[o].ticket && now < e.until;
        });
    }
    void enqueue_batch(int o, const std::vector<EnginePrompt>& prompts, BJobs& act, Sz& next,
                       bool buf, bool per_tok) {
        if (reset_req)
            return;
        const bool multi = prompts.size() > 1;
        if (multi && next < prompts.size())
            register_waiter(o, act);
        const int lim = multi ? max_act : 1;
        const auto now = multi ? Clock::now() : TP{};
        for (int off = 0; off < lim && next < prompts.size(); ++off) {
            while (next < prompts.size() && prompts[next].abort_ctl &&
                   prompts[next].abort_ctl(SGLANG_ENGINE_ABORT_QUERY_WAITING) != 0)
                ++next;
            if (next == prompts.size())
                break;
            const int s = multi ? off : o;
            if (!slot_free(o, s, multi, now, act))
                continue;
            auto j = make_job(prompts[next], buf, per_tok);
            if (j->abort_ctl && j->abort_ctl(SGLANG_ENGINE_ABORT_DISPATCH) == 0)
                break;
            act[s] = {j, next++}, adm.push(s), jobs[s] = std::move(j);
            if (multi)
                waiters[o].slots &= ~bit(s), waiters[o].ticket = ++wseq;
        }
        if (next == prompts.size())
            waiters[o].slots = 0;
    }
    bool emit_output(ULock& lk, int o, const EngineCallbacks& cb, Sz i, const EngineResult& r,
                     bool term) {
        if (!cb.on_output)
            return true;
        waiters[o].slots = 0, lk.unlock();
        const bool ok = cb.on_output(i, r, term);
        return lk.lock(), ok;
    }
    bool drain_one(ULock& lk, int o, BJob& it, const EngineCallbacks& cb,
                   std::vector<EngineResult>& out, Sz& done) {
        if (!it.job)
            return true;
        auto& j = *it.job;
        if (j.err)
            std::rethrow_exception(j.err);
        if (j.fin == FinishReason::cancelled)
            return false;
        const bool has = j.has_out();
        const auto fin = has && j.size > 1 ? std::nullopt : j.fin;
        if (!has && !fin)
            return true;
        auto& r = out[it.idx];
        if (has)
            emit_step(j.mb[j.head], r);
        r.cached_prompt_tokens = j.cached;
        r.finish_reason = fin.value_or(r.finish_reason);
        if (!emit_output(lk, o, cb, it.idx, r, fin.has_value()))
            return false;
        if (has)
            j.head = (j.head + 1) % 2, --j.size, j.started = true, j.grace_exp = false,
            cv.notify_all();
        if (fin)
            it.job.reset(), ++done;
        return true;
    }
    bool drain_batch(ULock& lk, int o, const std::vector<EnginePrompt>& prompts, BJobs& act,
                     const EngineCallbacks& cb, std::vector<EngineResult>& out, Sz& done) {
        for (auto& it : act)
            if (!drain_one(lk, o, it, cb, out, done))
                return false;
        for (Sz i = 0; i < prompts.size(); ++i)
            if (prompts[i].abort_ctl &&
                prompts[i].abort_ctl(SGLANG_ENGINE_ABORT_QUERY_WAITING) != 0 &&
                out[i].finish_reason != FinishReason::aborted) {
                prompts[i].abort_ctl(SGLANG_ENGINE_ABORT_FINISH_ABORT);
                out[i].finish_reason = FinishReason::aborted;
                if (!emit_output(lk, o, cb, i, out[i], true))
                    return false;
                ++done;
            }
        return true;
    }
    bool check_admitted(ULock& lk, int o, const std::vector<EnginePrompt>& prompts,
                        const EngineCallbacks& cb, const BJobs& act, bool& ann) {
        if (ann)
            return true;
        bool a = false;
        Sz cached = 0;
        for (const auto& it : act)
            if (it.job) {
                if (it.job->err)
                    std::rethrow_exception(it.job->err);
                if (it.job->admitted)
                    a = true, cached = static_cast<Sz>(it.job->cached);
            }
        const bool all_ab = cb.indexed && std::ranges::all_of(prompts, [](const auto& p) {
                                return p.abort_ctl && p.abort_ctl(SGLANG_ENGINE_ABORT_QUERY) != 0;
                            });
        if (!a && !all_ab)
            return true;
        waiters[o].slots = 0, lk.unlock(), ann = cb.on_admitted(cb.indexed ? 0 : cached), lk.lock();
        return ann;
    }
    bool consume_batch(ULock& lk, int o, const std::vector<EnginePrompt>& prompts,
                       const EngineCallbacks& cb, BJobs& act, std::vector<EngineResult>& out) {
        Sz next = 0;
        Sz done = 0;
        bool ann = !cb.on_admitted;
        const bool buf = prompts.size() == 1 && cb.buffer_decode;
        while (done < prompts.size()) {
            if (cb.is_cancelled) {
                waiters[o].until = Clock::now() + 10ms, lk.unlock();
                const bool ok = !cb.is_cancelled();
                if (lk.lock(); !ok)
                    return false;
            }
            if (fail)
                std::rethrow_exception(fail);
            if (!check_admitted(lk, o, prompts, cb, act, ann))
                return false;
            if ((ann || (!cb.indexed && (!act[o].job || !act[o].job->admitted))) &&
                !drain_batch(lk, o, prompts, act, cb, out, done))
                return false;
            if (const auto prev = next;
                enqueue_batch(o, prompts, act, next, buf, cb.per_token), next != prev)
                cv.notify_all();
            if (done < prompts.size() &&
                (!buf || std::ranges::none_of(
                             act, [](const auto& it) { return it.job && it.job->has_out(); })))
                cv.wait_for(lk, 10ms);
        }
        return true;
    }
    void quiesce_engine() override {
        ULock lk(mu);
        cv.wait(lk, [&] {
            return fail || (!reset_req && !probe && std::ranges::none_of(gen, std::identity{}) &&
                            !any_job(jobs));
        });
    }
    bool ready() const override {
        return !failed.load();
    }
    void rethrow_failure() const override {
        if (!ready()) {
            const Lock lk(mu);
            std::rethrow_exception(fail);
        }
    }
    void notify_abort() noexcept override {
        const Lock lk(mu);
        cv.notify_all();
    }
    bool wait_for_generation(int dp_rank, TP started, TP deadline,
                             const std::function<bool()>& cancelled) override {
        (void)dp_rank;
        ULock lk(mu);
        if (closing || fail || probe || cancelled())
            return false;
        if (last_gen > started && last_gen <= deadline)
            return true;
        if (Clock::now() >= deadline)
            return false;
        const auto j = std::make_shared<Job>();
        j->prompt = {0}, j->health = true, j->opt.publish_prefix_checkpoints = false,
        probe.emplace(Probe{j, deadline, false}), cv.notify_all();
        auto const done = [&] { j->cancelled = true, probe.reset(), cv.notify_all(); };
        bool ok = false;
        try {
            while (!closing && !fail && !cancelled() && !(ok = probe->ok) && !j->err && !j->fin) {
                const auto now = Clock::now();
                if (now >= deadline)
                    break;
                cv.wait_until(lk, std::min(deadline, now + 10ms));
            }
        } catch (...) {
            done();
            throw;
        }
        return done(), ok;
    }
    EngineMetrics metrics() const override {
        const Lock lk(mu);
        auto m = cnt;
        for (const auto& j : jobs)
            m.admission_waiting_for_capacity +=
                static_cast<int>(j && !j->admitted && j->active_cap());
        m.tp_ar_json = read_model_tp_ar_json(prov, tp_size);
        return m;
    }
    EngineRuntimeState runtime_state() const override {
        const Lock lk(mu);
        return {
            ready(),
            static_cast<int>(std::ranges::count_if(
                jobs, [](const auto& j) { return j && j->admitted && !j->health; })),
            cnt.generation_tokens,
            exception_message(fail),
        };
    }
    bool reset_prefix_cache() override {
        ULock lk(mu);
        if (fail)
            std::rethrow_exception(fail);
        if (closing || reset_req || any_job(jobs) || std::ranges::any_of(gen, std::identity{}))
            return false;
        reset_req = std::make_shared<std::promise<void>>();
        auto fut = reset_req->get_future();
        return cv.notify_all(), lk.unlock(), fut.get(), true;
    }
    bool start_profile(std::string name, Sz iterations) override {
        if (iterations == 0 || iterations > 64)
            throw std::invalid_argument("Native profile iteration limit must be in [1, 64]");
        const Lock lk(mu);
        if (prof)
            return false;
        return prof.emplace(EngineProfile{std::move(name), {}}), prof->steps.reserve(iterations),
               prof_lim = iterations, ++prof_ep, true;
    }
    std::optional<EngineProfile> stop_profile() override {
        const Lock lk(mu);
        return std::exchange(prof, std::nullopt);
    }
    bool run_engine(int slot, std::vector<EnginePrompt>& prompts, const Ticket& ticket,
                    const EngineCallbacks& cb) override {
        (void)ticket;
        if (slot < 0 || slot >= max_act)
            throw std::out_of_range("Invalid decoder batch service slot");
        std::vector<EngineResult> out(prompts.size());
        BJobs act;
        ULock lk(mu);
        cv.wait(lk, [&] { return !reset_req; });
        if (gen[slot])
            throw std::logic_error("Connection already has an active decoder job");
        gen[slot] = true, res[slot] = prompts.size() == 1;
        auto const cancel = [&] {
            for (int i = 0; i < max_act; ++i)
                if (act[i].job && jobs[i] == act[i].job)
                    jobs[i]->cancelled = !jobs[i]->claimed;
            cv.notify_all();
            cv.wait(lk, [&] {
                for (int i = 0; i < max_act; ++i)
                    if (act[i].job && jobs[i] == act[i].job)
                        return false;
                return true;
            });
        };
        bool ok = false;
        try {
            ok = consume_batch(lk, slot, prompts, cb, act, out);
        } catch (...) {
            if (!lk.owns_lock())
                lk.lock();
            waiters[slot] = {};
            cancel(), gen[slot] = res[slot] = false, cv.notify_all();
            throw;
        }
        if (waiters[slot] = {}; !ok)
            cancel();
        return gen[slot] = res[slot] = false, cv.notify_all(), ok;
    }
};
}
std::unique_ptr<EngineService> make_batch_engine(ModelProvider prov, EngineConfig& cfg) {
    const auto b = read_model_backend(prov);
    cfg.dp_size = b.dp_size, cfg.tp_size = b.tp_size, cfg.pp_size = b.pp_size,
    cfg.ep_size = b.ep_size;
    const ModelSessionOptions o{
        cfg.eager == 0,
        cfg.max_active,
        cfg.max_num_batched_tokens,
        cfg.eager == 0,
        cfg.prefix_cache_enabled != 0,
        cfg.prefix_gqa_pages,
        cfg.prefix_gdn_slots,
    };
    auto e =
        std::make_unique<BatchEngine>(prov, b.tp_size, o, cfg.trace_batches != 0, cfg.mtp_steps);
    e->start();
    return e;
}
}
