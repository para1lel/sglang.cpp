#include "sglang/generation_scheduler/detail/engine.h"
#include "sglang/dep_page_cache.h"
#include <algorithm>
#include <array>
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
namespace sglang::server {
namespace {
using namespace std::chrono_literals;
using Clock = BatchService::Clock;
using U64 = std::uint64_t;
using Sz = std::size_t;
using Lock = std::scoped_lock<std::mutex>;
using ULock = std::unique_lock<std::mutex>;
constexpr int kR = SGLANG_MODEL_DEP_RANKS;
constexpr int kPT = cache::dep_page_tokens;
constexpr int kCtx = 1048576;
constexpr auto pages_for = [](int tok) { return (tok + kPT - 1) / kPT; };
constexpr auto step_toks = [](const DecoderBatchStep& s) {
    return static_cast<int>(s.token.has_value()) + s.extra_token_count;
};
constexpr auto push_hist = [](std::vector<int>& dst, const DecoderBatchStep& s) {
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
struct MediaCtx {
    int end;
    std::vector<cache::DepMediaSpan> spans;
    std::exception_ptr err;
};
int add_span(void* ctx, const SglangModelDepMediaSpanV1* sp) noexcept {
    auto& o = *static_cast<MediaCtx*>(ctx);
    const int prev = o.spans.empty() ? 0 : o.spans.back().offset + o.spans.back().length;
    try {
        chk_arg((sp != nullptr) && sp->offset >= prev && sp->offset < o.end && sp->length > 0 &&
                    sp->length <= o.end - sp->offset,
                "Invalid DEP prepared media span");
        auto& item = o.spans.emplace_back(sp->offset, sp->length);
        return std::ranges::copy(sp->digest, item.digest.begin()), SGLANG_MODEL_OK;
    } catch (...) {
        return o.err = std::current_exception(), SGLANG_MODEL_ERROR;
    }
}
void read_media(SchedulerProviders prov, const BatchPrompt& p, int end,
                std::vector<cache::DepMediaSpan>& spans, bool& rooted) {
    chk_arg(!p.legacy_media, "Expected opaque model media for DEP generation");
    if (!p.model_media)
        return;
    const auto& api = *static_cast<const SglangModelDepBatchV1*>(prov.model.api);
    constexpr auto kME =
        offsetof(SglangModelDepBatchV1, media_spans) + sizeof(SglangModelDepBatchV1::media_spans);
    constexpr auto kRE = offsetof(SglangModelDepBatchV1, admit_media_rank) +
                         sizeof(SglangModelDepBatchV1::admit_media_rank);
    chk_arg(api.base.struct_size >= kME && (api.media_spans != nullptr),
            "Model DEP batch provider does not accept prepared media");
    chk_arg(p.expanded_tokens == 0 || p.expanded_tokens == p.prompt.size(),
            "Expected expanded DEP prompt tokens with prepared media");
    SglangErrorV1 err{};
    MediaCtx out{end, {}, {}};
    const int st = api.media_spans(prov.model.context, p.model_media.get(),
                                   {p.prompt.data(), p.prompt.size()}, add_span, &out, &err);
    if (out.err)
        std::rethrow_exception(out.err);
    check_model_status(st, err);
    chk_arg(!out.spans.empty(), "Model DEP batch provider returned no prepared media spans");
    spans = std::move(out.spans),
    rooted = api.base.struct_size >= kRE && (api.admit_media_rank != nullptr);
}
struct DepJob {
    DepJob(U64 id, BatchPrompt p, int draft, bool h)
        : in(std::move(p)), pend(static_cast<int>(in.prompt.size())), seq(id), health(h),
          queued(Clock::now()) {
        in.options.mtp_steps = draft;
        if (in.native_text_stop)
            tstop = in.native_text_stop(),
            in.options.text_stop = [this](const int* ids, int n, bool term) {
                return tstop(ids, n, term, mstop);
            };
    }
    bool aborted() const {
        return (in.request_id != nullptr) && in.request_id->aborted();
    }
    int rewind(const SchedulerOptions& o) const {
        return rooted ? std::max(128, o.dep_prefix_rewind) : o.dep_prefix_rewind;
    }
    int pre_rows(int m, const SchedulerOptions& o) const {
        return pend - m + std::min(m, rewind(o));
    }
    BatchPrompt in;
    int pend;
    U64 seq;
    bool health;
    Clock::time_point queued;
    std::vector<cache::DepMediaSpan> spans;
    cache::DepPageLease lease;
    SglangModelDepMediaReplayV1 mreplay{-1, {{-1, 0}, {-1, 0}}};
    std::array<int, SGLANG_MODEL_DEP_MEDIA_CAPTURES> mends{};
    TextStopMatch tstop;
    std::vector<int> hist;
    std::optional<Sz> mstop;
    std::deque<DepStep> pending;
    std::optional<DecoderFinishReason> fin;
    std::exception_ptr err;
    int anc_slot = -1, anc_end = 0, rank = -1, lane = -1, hit = 0, rbegin = 0, pos = 0, emitted = 0;
    U64 est = 0;
    bool rooted = false, admitted = false, cancelled = false, blocked = false, claimed = false;
};
using DepTicket = std::vector<std::shared_ptr<DepJob>>;
struct DepRank {
    static constexpr int kPart = SGLANG_MODEL_DEP_MEDIA_ROOTS / SGLANG_MODEL_DEP_MEDIA_CAPTURES;
    static constexpr int kRoots = SGLANG_MODEL_DEP_MEDIA_ROOTS + kPart;
    DepRank() : cache(0) {
    }
    explicit DepRank(int cap) : cache(cap) {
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
            if (rpend[s] || s == j.mreplay.restore_slot)
                continue;
            if (!cache.live(roots[s])) {
                pick = s;
                break;
            }
            if (pick < 0 || ruses[s] < ruses[pick])
                pick = s;
        }
        if (pick >= 0)
            roots[pick] = {};
        rpend[pick] = true;
        return pick;
    }
    void reserve_media(DepJob& j, int rw) {
        const int first = j.spans.front().offset;
        const std::array ends{first / kPT * kPT, (j.pend - 1) / kPT * kPT};
        for (int t = 0; t < SGLANG_MODEL_DEP_MEDIA_CAPTURES; ++t) {
            if (const int end = ends[t]; end > j.hit && (t == 0 || end != ends.front()))
                if (const int s = reserve_root(j, end, t); s >= 0)
                    j.mends[t] = end, j.mreplay.capture[t] = {s, end - std::min(end, rw)};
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
        for (const auto& c : j.mreplay.capture)
            if (c.slot >= 0)
                rpend[c.slot] = false;
    }
    std::list<std::shared_ptr<DepJob>> q;
    std::array<std::shared_ptr<DepJob>, decoder_batch_max_lanes> lanes;
    cache::DepPageCache cache;
    std::array<cache::DepMediaRoot, kRoots> roots{};
    std::array<U64, kRoots> ruses{};
    std::array<bool, kRoots> rpend{};
    SglangSchedulerDepRankV1 cnt{};
    U64 qrows = 0;
    int next = 0;
};
struct DepWave {
    DepWave() {
        for (int r = 0; r < kR; ++r)
            plans[r] = {r, lanes[r].data(), 0};
    }
    void add(int r, const DepJob& j, int ph, int end) {
        const auto& pg = j.lease.pages;
        lanes[r][plans[r].lane_count++] =
            SglangModelDepLanePlanV1(j.lane, ph, j.pos, end, j.hit, j.rbegin, pg.data(), pg.size());
        ++width, rows[r] += end - j.pos,
            ph == SGLANG_MODEL_DEP_PREFILL ? (pre += end - j.pos) : ++dec;
    }
    std::array<std::array<SglangModelDepLanePlanV1, decoder_batch_max_lanes>, kR> lanes{};
    DepPlans plans{};
    std::array<int, kR> rows{};
    int width = 0, pre = 0, dec = 0;
};
struct DepEngine final : BatchService {
    SchedulerProviders prov;
    const SchedulerOptions opt;
    std::array<DepRank, kR> ranks{};
    mutable std::mutex mu;
    mutable std::condition_variable cv;
    std::exception_ptr fail_err;
    bool closing = false, resetting = false, started = false;
    U64 waves = 0, all_waves = 0, epoch = 0, prof_ep = 0, seq = 0;
    BatchMetrics cnt;
    Clock::time_point last_gen;
    std::optional<BatchProfile> prof;
    Sz prof_lim = 0;
    std::jthread worker;
    DepEngine(SchedulerProviders p, const SchedulerOptions& o)
        : prov(p), opt(o), worker([this] { run(); }) {
    }
    ~DepEngine() override {
        const Lock lk(mu);
        closing = true, cv.notify_all();
    }
    DepEngine(const DepEngine&) = delete;
    DepEngine& operator=(const DepEngine&) = delete;
    DepEngine(DepEngine&&) = delete;
    DepEngine& operator=(DepEngine&&) = delete;
    void fail(const std::exception_ptr& e) {
        fail_err = e;
        for (auto& r : ranks) {
            for (const auto& j : r.q)
                j->aborted() ? (j->in.request_id->finish_abort(), void()) : void(), j->err = e;
            r.q.clear(), r.qrows = 0;
            for (auto& j : r.lanes)
                if (j) {
                    if ((j->in.request_id != nullptr) && !j->in.request_id->finish())
                        j->in.request_id->finish_abort();
                    j->err = e, j->pending.clear(), r.rel_media(*j), r.cache.release(j->lease),
                    j->lane = -1, j.reset();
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
                if (!j.cancelled && !ab)
                    ++it;
                else
                    ab ? (j.in.request_id->finish_abort(), void()) : void(),
                        j.fin = ab ? DecoderFinishReason::aborted : DecoderFinishReason::cancelled,
                        r.qrows -= j.est, ++r.cnt.cancelled_waiters, it = r.q.erase(it);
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
    int choose_rank(const DepJob& j) {
        const auto& sid = j.in.session_id;
        if (!sid.empty())
            for (int r = 0; r < kR; ++r) {
                const auto hit = [&](const auto& c) {
                    return c && !c->cancelled && c->in.session_id == sid;
                };
                if (std::ranges::any_of(ranks[r].lanes, hit) ||
                    std::ranges::any_of(ranks[r].q, hit))
                    return r;
            }
        if (j.in.data_parallel_rank >= 0)
            return j.in.data_parallel_rank;
        int aff = 0;
        if (!sid.empty()) {
            U64 h = 14695981039346656037ULL;
            for (const unsigned char b : sid)
                h = (h ^ b) * 1099511628211ULL;
            aff = static_cast<int>(h % kR);
        }
        const int ipg = pages_for(j.pend + static_cast<int>(j.in.options.max_new_tokens > 0));
        using Sc = std::tuple<bool, bool, U64, Sz, U64, int, int>;
        std::optional<Sc> best;
        int pick = 0;
        for (int r = 0; r < kR; ++r) {
            const auto& cur = ranks[r];
            const auto pg = cur.cache.stats();
            const auto h = cur.probe(j, opt.config.prefix_cache_enabled != 0).prefix;
            const Sz load = static_cast<Sz>(cur.active()) + cur.q.size();
            U64 out = cur.qrows;
            for (const auto& c : cur.lanes)
                if (c)
                    out += std::max(0, c->pend - c->pos) + opt.dep.mtp_steps + 1;
            const U64 pre = j.pre_rows(h.pages * kPT, opt);
            const U64 score = out + pre + (U64{8192} * load);
            const Sc sc{
                cur.q.size() >= static_cast<Sz>(opt.dep_max_waiting),
                ipg - h.pages + h.unpinned > pg.capacity - pg.pinned_pages,
                score,
                load,
                out,
                (r + kR - aff) % kR,
                r,
            };
            if (!best || sc < *best)
                best = sc, pick = r;
        }
        return pick;
    }
    void enqueue(const std::shared_ptr<DepJob>& j) {
        const auto& in = j->in;
        chk_arg(in.data_parallel_rank >= -1 && in.data_parallel_rank < kR,
                "Invalid DEP data parallel rank");
        chk_arg(in.options.max_new_tokens >= 0 && j->pend > 0, "Invalid DEP target token count");
        read_media(prov, in, j->pend, j->spans, j->rooted);
        const int r = choose_rank(*j);
        auto& o = ranks[r];
        if (j->pend > kCtx || in.options.max_new_tokens > kCtx - j->pend ||
            pages_for(j->pend + in.options.max_new_tokens) > o.cache.stats().capacity) {
            ++o.cnt.capacity_rejections;
            throw DecoderCapacityError("DEP request exceeds context or empty-rank page capacity",
                                       false);
        }
        if (o.q.size() >= static_cast<Sz>(opt.dep_max_waiting)) {
            ++o.cnt.queue_rejections;
            throw DecoderCapacityError("DEP rank admission queue is full", true);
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
            cur->claimed = !cur->in.request_id || cur->in.request_id->claim_completion();
            return cur->claimed;
        };
        const int rw = j->rewind(opt);
        j->rbegin = j->hit - std::min(j->hit, rw), j->pos = j->rbegin, j->lane = lane;
        if (match.slot >= 0) {
            rk.ruses[match.slot] = std::max(rk.ruses[match.slot], j->seq);
            if (match.slot < SGLANG_MODEL_DEP_MEDIA_ROOTS && j->hit <= j->spans.front().offset)
                j->mreplay.restore_slot = match.slot;
        }
        if (c && j->rooted && p.options.publish_prefix_checkpoints)
            rk.reserve_media(*j, rw);
        try {
            m.admit(r, j->lane, p, j->hit, j->rbegin, j->rooted ? &j->mreplay : nullptr);
            return true;
        } catch (...) {
            rk.rel_media(*j), rk.cache.release(j->lease), j->lane = -1;
            if ((p.request_id != nullptr) && !p.request_id->finish())
                p.request_id->finish_abort(), j->fin = DecoderFinishReason::aborted;
            else
                j->err = std::current_exception();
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
            if ((p.request_id != nullptr) && !p.request_id->dispatch()) {
                rk.cache.release(j->lease), p.request_id->finish_abort(),
                    j->fin = DecoderFinishReason::aborted, ++rk.cnt.cancelled_waiters;
                continue;
            }
            if (!admit_job(m, r, rk, j, match, c, static_cast<int>(slot - rk.lanes.begin())))
                continue;
            j->admitted = true, *slot = j, slot = std::find(std::next(slot), end, nullptr);
            if (!j->health)
                ++rk.cnt.admitted, rk.cnt.queue_wait_ns += ns_since(j->queued),
                    rk.cnt.cache_hits += static_cast<U64>(j->hit != 0),
                    rk.cnt.cache_misses += static_cast<U64>(j->hit == 0),
                    rk.cnt.matched_rows += j->hit, cnt.cache.hits += static_cast<U64>(j->hit != 0),
                    cnt.cache.cached_tokens += j->hit,
                    rk.cnt.max_active_observed = std::max(rk.cnt.max_active_observed, rk.active());
        }
    }
    int prefill_cap(bool any_decode) const noexcept {
        return std::min(opt.dep.max_target_rows, any_decode ? 2048 : 8192);
    }
    void plan_prefill(int r, DepWave& w, int pre_cap) {
        if (w.rows[r] >= pre_cap)
            return;
        std::array<const DepJob*, decoder_batch_max_lanes> pre{};
        auto* e = pre.begin();
        for (const auto& j : ranks[r].lanes)
            if (j && j->pending.size() < 2 && j->pos < j->pend)
                *e++ = j.get();
        std::sort(pre.begin(), e, [pre_cap](const DepJob* x, const DepJob* y) {
            const int rx = x->pend - x->pos;
            const int ry = y->pend - y->pos;
            const bool sx = rx <= pre_cap;
            const bool sy = ry <= pre_cap;
            if (sx != sy)
                return sx;
            if (sx && rx != ry)
                return rx < ry;
            return x->seq < y->seq;
        });
        for (const auto* it = pre.cbegin(); it != e && w.rows[r] < pre_cap; ++it)
            w.add(r, **it, SGLANG_MODEL_DEP_PREFILL,
                  std::min((*it)->pend, (*it)->pos + pre_cap - w.rows[r]));
    }
    struct PlanMode {
        bool any_decode;
        bool skip_prefill;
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
                j && j->pending.size() < 2 && j->pos >= j->pend) {
                if (rk.cache.reserve(j->lease, pages_for(j->pos + 1)))
                    w.add(r, *j, SGLANG_MODEL_DEP_DECODE, j->pos + 1);
                else
                    j->blocked = true;
            }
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
            plan_prefill(r, w, prefill_cap(mode.any_decode));
    }
    void publish_commit(DepRank& rk, DepJob& j, const DepStep& res) const {
        if (j.rooted)
            rk.pub_root(j, j.mreplay.capture[0].slot, j.mends[0]),
                rk.pub_root(j, j.anc_slot, j.anc_end),
                rk.pub_root(j, j.mreplay.capture[1].slot, j.mends[1]);
        else if (opt.config.prefix_cache_enabled != 0 && j.in.options.publish_prefix_checkpoints &&
                 !j.health)
            push_hist(j.hist, res.output), push_hist(j.hist, res.overflow),
                rk.cache.publish(j.lease, j.in.prompt, j.hist, j.in.options.prefix_cache_salt,
                                 std::min(j.pos, j.pend + j.emitted), j.spans);
    }
    void commit(DepModel& m, int r, const SglangModelDepLanePlanV1& ln, DepStep& res) {
        auto& rk = ranks[r];
        const auto j = rk.lanes[ln.lane];
        if (res.committed_end < ln.begin || res.committed_end > ln.end || res.draft_rows < 0 ||
            res.draft_rows >= ln.end - ln.begin + 1 ||
            (ln.phase == SGLANG_MODEL_DEP_DECODE && res.draft_rows + 1 > ln.end - ln.begin))
            throw std::runtime_error("Invalid model DEP wave result");
        auto& c = rk.cnt;
        if (ln.phase == SGLANG_MODEL_DEP_PREFILL && !j->health) {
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
            j->err = res.output.sampling_failed ? std::make_exception_ptr(DecoderSamplingError{})
                                                : std::make_exception_ptr(DecoderConstraintError{});
            if (in.request_id != nullptr)
                in.request_id->finish();
            retire(m, rk, *j);
            return;
        }
        if (res.committed_end == ln.begin && !fin)
            throw std::runtime_error("Model DEP wave made no progress");
        j->pos = res.committed_end, j->emitted += em, publish_commit(rk, *j, res);
        if (em != 0)
            last_gen = Clock::now(), cnt.generation_tokens += j->health ? 0 : em;
        if (res.output.token || res.output.prompt_logprobs || res.output.label_logprobs)
            j->pending.push_back(std::move(res));
        if (fin) {
            if (in.request_id != nullptr)
                in.request_id->finish();
            j->fin = fin, retire(m, rk, *j);
        } else if (ln.phase == SGLANG_MODEL_DEP_DECODE) {
            rk.cache.trim(j->lease, pages_for(j->pos + 1));
        }
    }
    void run_wave(ULock& lk, DepModel& m, DepWave& w, DepSteps& res) {
        const auto t0 = Clock::now();
        const auto ep = prof_ep;
        lk.unlock(), m.advance(waves + 1, w.plans, res), lk.lock();
        const auto ns = ns_since(t0);
        if (++waves; prof && prof_ep == ep && prof->steps.size() < prof_lim)
            prof->steps.push_back({ns, w.width, w.pre, w.dec});
        const bool tr = opt.config.trace_batches != 0;
        for (const auto& p : w.plans) {
            auto& c = ranks[p.rank].cnt;
            const auto before = tr ? c.accepted_draft_rows : 0;
            if (p.lane_count == 0)
                ++c.dummy_waves, c.dummy_wave_ns += ns;
            int rows = 0;
            for (const auto& ln : std::span(p.lanes, p.lane_count)) {
                auto& r = res[p.rank][ln.lane];
                commit(m, p.rank, ln, r), rows += ln.phase == SGLANG_MODEL_DEP_PREFILL
                                                      ? ln.end - ln.begin
                                                      : 1 + r.draft_rows;
            }
            c.max_target_rows_observed = std::max(c.max_target_rows_observed, rows);
            if (tr)
                std::cerr << ("verification result wave=" + std::to_string(waves) +
                              " rank=" + std::to_string(p.rank) + " accepted_draft_tokens=" +
                              std::to_string(c.accepted_draft_rows - before) + '\n');
        }
        all_waves += static_cast<U64>(std::ranges::all_of(w.rows, [](int n) { return n > 0; })),
            cv.notify_all();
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
                    const bool ab = j->aborted();
                    if (ab)
                        j->in.request_id->finish_abort();
                    j->pending.clear(),
                        j->fin = ab ? DecoderFinishReason::aborted : DecoderFinishReason::cancelled,
                        ++r.cnt.cancelled_active, retire(m, r, *j);
                }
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
            if (y->in.request_id != nullptr)
                y->in.request_id->finish();
            y->err = std::make_exception_ptr(
                DecoderCapacityError("DEP rank cannot grow its active page leases", true)),
            ++ranks[r].cnt.capacity_rejections, retire(m, ranks[r], *y), plan(r, w, mode);
        }
        ranks[r].next = (ranks[r].next + 1) % opt.dep.max_lanes;
    }
    int ready_decode_lanes() const noexcept {
        int n = 0;
        for (const auto& rk : ranks)
            for (const auto& j : rk.lanes)
                if (j && j->pending.size() < 2 && j->pos >= j->pend)
                    ++n;
        return n;
    }
    bool has_short_prefill() const noexcept {
        for (const auto& rk : ranks)
            for (const auto& j : rk.lanes)
                if (j && j->pending.size() < 2 && j->pos < j->pend && j->pend - j->pos <= 2048)
                    return true;
        return false;
    }
    int ready_prefill_ranks() const noexcept {
        int n = 0;
        for (const auto& rk : ranks)
            for (const auto& j : rk.lanes)
                if (j && j->pending.size() < 2 && j->pos < j->pend) {
                    ++n;
                    break;
                }
        return n;
    }
    static int planned_prefill_ranks(const DepWave& w) noexcept {
        int n = 0;
        for (int r = 0; r < kR; ++r)
            for (Sz i = 0; i < w.plans[r].lane_count; ++i)
                if (w.lanes[r][i].phase == SGLANG_MODEL_DEP_PREFILL) {
                    ++n;
                    break;
                }
        return n;
    }
    struct DebtInput {
        int debt;
        int dec_lanes;
        int pre_ranks;
    };
    static int next_decode_debt(DebtInput d) noexcept {
        if (d.dec_lanes == 0)
            return 0;
        if (d.pre_ranks == 1)
            return d.dec_lanes >= 24 ? 2 : 1;
        if (d.pre_ranks == 2)
            return 1;
        if (d.pre_ranks >= 3)
            return 0;
        return d.debt > 0 ? d.debt - 1 : 0;
    }
    void run() {
        try {
            auto dopt = opt.dep;
            DepModel m(prov, dopt);
            ULock lk(mu);
            const int cap = dopt.page_capacity;
            ranks = {DepRank(cap), DepRank(cap), DepRank(cap), DepRank(cap)}, started = true,
            cv.notify_all();
            int decode_debt = 0;
            for (;;) {
                sweep_cancelled(m);
                if (cv.notify_all(); closing)
                    return;
                for (int r = 0; r < kR; ++r)
                    admit(m, r);
                DepWave w;
                const int dec_lanes = ready_decode_lanes();
                const bool any_decode = dec_lanes > 0;
                if (ready_prefill_ranks() >= 3)
                    decode_debt = 0;
                else if (decode_debt > 1 && has_short_prefill())
                    decode_debt = 1;
                const bool skip_prefill = any_decode && decode_debt > 0;
                for (int r = 0; r < kR; ++r)
                    plan_rank(m, r, w, {any_decode, skip_prefill});
                if (w.width == 0 && skip_prefill)
                    for (int r = 0; r < kR; ++r)
                        plan_rank(m, r, w, {any_decode, false});
                decode_debt = next_decode_debt({decode_debt, dec_lanes, planned_prefill_ranks(w)});
                if (cv.notify_all(); w.width != 0) {
                    DepSteps res;
                    run_wave(lk, m, w, res);
                } else if (std::ranges::none_of(
                               ranks, [](const auto& r) { return !r.q.empty() && !r.active(); })) {
                    cv.wait(lk);
                }
            }
        } catch (...) {
            const Lock lk(mu);
            fail(std::current_exception());
        }
    }
    Ticket submit(std::vector<BatchPrompt>& prompts) override {
        const Lock lk(mu);
        if (fail_err)
            std::rethrow_exception(fail_err);
        if (closing || resetting)
            throw CacheResetUnavailable("DEP scheduler is quiescing");
        remove_waiters();
        auto const t = std::make_shared<DepTicket>();
        t->reserve(prompts.size());
        try {
            for (auto& p : prompts) {
                auto j = std::make_shared<DepJob>(++seq, std::move(p), opt.dep.mtp_steps, false);
                enqueue(j), t->push_back(std::move(j));
            }
        } catch (...) {
            for (const auto& j : *t)
                ranks[j->rank].q.remove(j), ranks[j->rank].qrows -= j->est,
                    --ranks[j->rank].cnt.routed;
            throw;
        }
        return cv.notify_all(), t;
    }
    void cancel_ticket(const Ticket& tk) noexcept override {
        const Lock lk(mu);
        cancel_jobs(*static_cast<const DepTicket*>(tk.get())), cv.notify_all();
    }
    void drain_ticket(const Ticket& tk) noexcept override {
        const auto& t = *static_cast<const DepTicket*>(tk.get());
        ULock lk(mu);
        cv.wait(lk, [&] {
            return std::ranges::all_of(
                t, [](const auto& j) { return j->lane < 0 && (j->fin || j->err); });
        });
    }
    bool drain_dep_item(ULock& lk, Sz i, DepJob& j, Sz& comp, const EngineCallbacks& cb, bool shown,
                        bool& done, DecoderResult& out, bool& prog) {
        if (!shown && (cb.indexed || j.admitted))
            return true;
        if (j.err)
            std::rethrow_exception(j.err);
        if (j.fin == DecoderFinishReason::cancelled)
            return false;
        if (done || (j.pending.empty() && !j.fin))
            return true;
        std::optional<DepStep> st;
        if (!j.pending.empty())
            st = std::move(j.pending.front()), j.pending.pop_front();
        const auto fin = j.pending.empty() ? j.fin : std::nullopt;
        out.cached_prompt_tokens = j.hit;
        if (fin) {
            out.finish_reason = *fin;
            if (*fin == DecoderFinishReason::stop)
                out.matched_text_stop = j.mstop;
        }
        cv.notify_all(), lk.unlock();
        const DecoderCallbacks none;
        if (st)
            emit_step(st->output, none, out), emit_step(st->overflow, none, out);
        const bool keep = !cb.on_output || cb.on_output(i, out, fin.has_value());
        if (lk.lock(); !keep)
            return false;
        prog = true;
        if (fin)
            done = true, ++comp;
        return true;
    }
    bool run_engine(int slot, std::vector<BatchPrompt>& prompts, const Ticket& tk,
                    const EngineCallbacks& cb) override {
        (void)slot;
        (void)prompts;
        const auto& t = *static_cast<const DepTicket*>(tk.get());
        std::vector<DecoderResult> res(t.size());
        std::vector<bool> done(t.size());
        Sz comp = 0;
        bool shown = !cb.on_admitted;
        ULock lk(mu);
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
            lk.unlock();
            if ((cb.is_cancelled && cb.is_cancelled()) || (show && !cb.on_admitted(cached)))
                return false;
            shown |= show, lk.lock();
            bool prog = false;
            for (Sz i = 0; i < t.size(); ++i) {
                bool d = done[i];
                if (!drain_dep_item(lk, i, *t[i], comp, cb, shown, d, res[i], prog))
                    return false;
                done[i] = d;
            }
            if (!prog)
                cv.wait_for(lk, 10ms);
        }
        return true;
    }
    void notify_abort() noexcept override {
        const Lock lk(mu);
        remove_waiters(), cv.notify_all();
    }
    void quiesce_engine() override {
        ULock lk(mu);
        cv.wait(lk, [&] { return fail_err || idle(); });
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
    BatchRuntimeState runtime_state() const override {
        const Lock lk(mu);
        int n = 0;
        for (const auto& r : ranks)
            n += static_cast<int>(
                std::ranges::count_if(r.lanes, [](const auto& j) { return j && !j->health; }));
        return {ready_locked(), n, cnt.generation_tokens};
    }
    BatchMetrics metrics() const override {
        const Lock lk(mu);
        auto out = cnt;
        out.dep = SglangSchedulerDepMetricsV1(kR, opt.dep.max_lanes, opt.dep.max_target_rows,
                                              opt.dep_prefix_rewind, kPT, cache::dep_page_bytes,
                                              ranks.front().cache.stats().capacity,
                                              opt.dep_max_waiting, epoch, waves, {});
        out.dep_all_ranks_active_waves = all_waves;
        for (int i = 0; i < kR; ++i) {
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
        return out;
    }
    bool reset_prefix_cache() override {
        ULock lk(mu);
        if (closing || resetting)
            return false;
        resetting = true, cv.wait(lk, [&] { return fail_err || idle(); }), resetting = false;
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
        BatchPrompt p;
        p.prompt = {0};
        const auto probe = std::make_shared<DepJob>(++seq, std::move(p), 0, true);
        try {
            enqueue(probe);
        } catch (const DecoderCapacityError&) {
            return false;
        }
        cv.notify_all();
        while (ready_locked() && !cancelled() && !probe->fin && !probe->err &&
               Clock::now() < deadline && last_gen <= since)
            cv.wait_until(lk, std::min(deadline, Clock::now() + 10ms));
        return cancel_jobs({probe}), cv.notify_all(), last_gen > since && last_gen <= deadline;
    }
    bool start_profile(std::string name, Sz iterations) override {
        const Lock lk(mu);
        return iterations != 0 && !prof &&
               (prof.emplace(std::move(name), std::vector<BatchProfileStep>{}),
                prof_lim = iterations, ++prof_ep, true);
    }
    std::optional<BatchProfile> stop_profile() override {
        const Lock lk(mu);
        return ++prof_ep, std::exchange(prof, std::nullopt);
    }
};
}
std::unique_ptr<BatchService> make_dep_engine(SchedulerProviders p, const SchedulerOptions& o) {
    auto e = std::make_unique<DepEngine>(p, o);
    return e->rethrow_failure(), std::move(e);
}
}
