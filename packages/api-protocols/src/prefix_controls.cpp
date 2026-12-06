#include "sglang/server/endpoints.h"
#include <climits>
#include <list>

namespace sglang::server {
namespace {
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;
using SysClock = std::chrono::system_clock;
using Sec = std::chrono::duration<double>;
constexpr auto R = [](Sv s) { return RawJson{s}; };
constexpr auto jk = [](auto&&... a) { return j_kv({JVal(std::forward<decltype(a)>(a))...}); };
constexpr auto defer = [](auto f) {
    return std::shared_ptr<void>(nullptr, [fn = std::move(f)](void*) { fn(); });
};
constexpr auto is_mget = [](Sv p) {
    return p.starts_with("/v1/models/") && p.size() > 11 && p.find('/', 11) == Sv::npos;
};
constexpr auto is_sess = [](Sv p) { return p == "/open_session" || p == "/close_session"; };
constexpr auto trim_ws = [](Sv in) -> Sv {
    const auto f = in.find_first_not_of(" \t\r\n");
    return f == Sv::npos ? Sv{} : in.substr(f, in.find_last_not_of(" \t\r\n") - f + 1);
};
Str fmt_f(double x) {
    std::array<char, 64> b{};
    const auto [p, ec] = std::to_chars(b.data(), b.data() + b.size(), x);
    return ec == std::errc{} ? Str(b.data(), p) : "0";
}
template <class... A> void cat(Str& s, const A&... a) {
    const auto add = [&](const auto& x) {
        using T = std::decay_t<decltype(x)>;
        if constexpr (std::is_same_v<T, char>)
            s += x;
        else if constexpr (std::is_convertible_v<decltype(x), Sv>)
            s += Sv(x);
        else if constexpr (std::is_floating_point_v<T>)
            s += fmt_f(x);
        else
            s += std::to_string(x);
    };
    (add(a), ...);
}
struct LoadSnap {
    int running = 0, capacity = 0;
    Sz waiting = 0;
    Str accelerator;
};
struct CompWork {
    Socket conn;
    HttpRequest req;
    QueuedGenerate gen;
};
struct RouteMatch {
    Sv allow;
    bool full = false, after_disc = false;
};
struct QParam {
    Sv k, v;
};
struct LoadCtx {
    const LoadSnap* snap = nullptr;
    const SglangSchedulerDepMetricsV1* dep = nullptr;
    Sz first = 0, count = 0;
    int ranks = 1, cap = 0;
    I64 ep = 0;
    bool queues = false;
};
constexpr auto model_card = [](const Tokenizer& m) {
    return jk("id", m.model_name(), "object", "model", "created", std::time(nullptr), "owned_by",
              "sglang", "root", m.model_name(), "parent", nullptr, "max_model_len",
              m.context_limit());
};
template <class... A> void ep_s(Str& t, Sv pfx, Sv sfx, Sv sep, const A&... a) {
    const std::array<Str, sizeof...(A)> v{[](const auto& x) {
        Str s;
        return cat(s, x), s;
    }(a)...};
    for (Sz i = 0; i < v.size(); i += 2)
        cat(t, pfx, v[i], sfx, sep, v[i + 1], '\n');
}
constexpr auto ep = [](Str& t, Sv p, Sv s, const auto&... a) { ep_s(t, p, "", s, a...); };
constexpr auto ept = [](Str& t, Sv p, Sv s, const auto&... a) { ep_s(t, p, "_total", s, a...); };
constexpr auto write_overload = [](const Socket& c, bool ant) {
    return ant ? want(c, "529 Overloaded", "overloaded_error", "Native completion queue is full")
               : wtok(c, {kUnavail, "Service Unavailable", "Native completion queue is full"});
};
constexpr auto each_q = [](Sv q, auto fn) {
    for (Sz p = 0, amp = 0; p < q.size(); p = amp == Sv::npos ? q.size() : amp + 1) {
        amp = q.find('&', p);
        if (const auto seg = q.substr(p, amp == Sv::npos ? Sv::npos : amp - p); !seg.empty()) {
            const Sz eq = seg.find('=');
            fn(QParam(eq == Sv::npos ? seg : seg.substr(0, eq),
                      eq == Sv::npos ? Sv{} : seg.substr(eq + 1)));
        }
    }
};
Opt<double> parse_timeout(Sv in) {
    const auto s = trim_ws(in);
    double v = 0;
    const auto [p, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
    const auto d = s.find('.');
    return s.empty() || ec != std::errc{} || p != s.data() + s.size() || !std::isfinite(v) ||
                   v < 0.0 || (d != Sv::npos && d + 1 == s.size())
               ? kNo
               : Opt<double>(v);
}
Opt<int> read_rank(Sv in, int ranks) {
    auto s = trim_ws(in);
    if (s.starts_with('+'))
        s.remove_prefix(1);
    I64 v = 0;
    const auto [p, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
    if (s.empty() || ec != std::errc{} || p != s.data() + s.size() || v < INT_MIN || v > INT_MAX)
        return kNo;
    return v == -1 && ranks == 1 ? 0 : static_cast<int>(v);
}
Opt<bool> inc_queues(Sv inc) {
    if (inc.empty())
        return false;
    bool q = false;
    bool ok = true;
    for (Sz p = 0;;) {
        const Sz e = inc.find(',', p);
        const auto s = trim_ws(inc.substr(p, e == Sv::npos ? Sv::npos : e - p));
        q = q || s == "queues",
        ok = ok && (s == "queues" || has_w("core memory spec lora disagg", s));
        if (e == Sv::npos)
            return ok ? Opt<bool>(q) : kNo;
        p = e + 1;
    }
}
constexpr std::array<Sv, 4> kLoadN{
    "timestamp",
    "num_running_reqs",
    "num_waiting_reqs",
    "max_running_requests",
};
constexpr auto lrow = [](const LoadCtx& x, Sz i) -> std::array<I64, 4> {
    const auto* d = x.dep;
    return {
        x.ep,
        d != nullptr ? d->ranks[i].active : x.snap->running,
        d != nullptr ? d->ranks[i].waiting : static_cast<I64>(x.snap->waiting),
        x.cap,
    };
};
bool write_loads(const Socket& c, const LoadCtx& x, SysClock::time_point now, bool prom) {
    if (prom) {
        Str out = x.count == 0 ? "\n" : "";
        const auto g = [&](Sv sec, Sv n, Sz idx, I64 v, bool h) {
            if (h)
                cat(out, "# TYPE sglang_", sec, n, " gauge\n");
            cat(out, "sglang_", sec, n, "{dp_rank=\"", idx, "\"} ", v, '\n');
        };
        for (Sz k = 0; x.count > 0 && k < 4; ++k)
            for (Sz i = 0; i < x.count; ++i)
                g("", kLoadN[k], x.first + i, lrow(x, x.first + i)[k], i == 0);
        for (Sz i = 0; x.queues && i < x.count; ++i)
            g("queues_", "waiting", x.first + i, lrow(x, x.first + i)[2], i == 0);
        return wraw(c, kOk, out, "text/plain; version=0.0.4; charset=utf-8");
    }
    const auto sec = SysClock::to_time_t(now);
    std::tm utc{};
    std::array<char, 26> tb{};
    if (gmtime_r(&sec, &utc) == nullptr ||
        std::strftime(tb.data(), tb.size(), "%Y-%m-%dT%H:%M:%S+00:00", &utc) == 0U)
        throw Run("Cannot format load snapshot time");
    Str loads = "[";
    for (Sz i = 0; i < x.count; ++i) {
        const auto row = lrow(x, x.first + i);
        cat(loads, i != 0 ? ",{\"dp_rank\":" : "{\"dp_rank\":", x.first + i);
        for (Sz k = 0; k < 4; ++k)
            cat(loads, ",\"", kLoadN[k], "\":", row[k]);
        if (x.queues)
            cat(loads, R"(,"queues":{"waiting":)", row[2], '}');
        loads += '}';
    }
    return wjson(c, kOk,
                 jk("timestamp", tb.data(), "version", nullptr, "accelerator",
                    x.snap->accelerator.empty() ? JVal(nullptr) : JVal(x.snap->accelerator),
                    "num_accelerators", x.ranks, "loads", R(loads + ']'))),
           true;
}
bool serve_loads(const Socket& c, const HttpRequest& r, const LoadSnap& snap,
                 const SglangSchedulerDepMetricsV1* dep) {
    if (r.method != "GET")
        return wmna(c, "GET", r.method == "HEAD");
    Opt<Str> rank_s;
    Str inc;
    bool prom = false;
    each_q(r.query, [&](QParam x) {
        if (x.k == "dp_rank")
            rank_s = decode_url(x.v, true);
        else if (x.k == "include")
            inc = decode_url(x.v, true);
        else if (x.k == "format")
            prom = decode_url(x.v, true) == "prometheus";
    });
    const int ranks = dep != nullptr ? dep->rank_count : 1;
    const auto rank = rank_s ? read_rank(*rank_s, ranks) : Opt<int>(0);
    if (!rank) {
        Str m = "query.dp_rank: Input should be a valid integer, unable to parse string as an "
                "integer (input: ";
        return json::append_quoted(m, *rank_s), wtok(c, {kBad, "Bad Request", m + ')'});
    }
    const bool ok = *rank >= 0 && *rank < ranks;
    const auto q = ok ? inc_queues(inc) : Opt<bool>(false);
    if (!q)
        return wraw(c, kErr, "Internal Server Error");
    const auto now = SysClock::now();
    Sz cnt = 0;
    if (ok)
        cnt = rank_s ? 1U : static_cast<Sz>(ranks);
    return write_loads(c,
                       LoadCtx(&snap, dep, ok ? static_cast<Sz>(*rank) : 0U, cnt, ranks,
                               dep != nullptr ? dep->max_active_per_rank : snap.capacity,
                               static_cast<I64>(Sec(now.time_since_epoch()).count()), *q),
                       now, prom);
}
void emit_tp_dep(Str& t, const BatchMetrics& m) {
    if (m.tp_ar_present) {
        for (Sz r = 0; r < m.tp_ar.per_rank.size(); ++r) {
            const auto& p = m.tp_ar.per_rank[r];
            Str s;
            cat(s, R"({engine="0",rank=")", r, "\"} ");
            ept(t, "tp2_ar_", s, "calls", p.ar_calls_total, "mnnvl_oneshot",
                p.ar_mnnvl_oneshot_total, "mnnvl_twoshot", p.ar_mnnvl_twoshot_total, "nccl",
                p.ar_nccl_total, "vendor_failed", p.ar_vendor_failed_total, "bytes_payload",
                p.ar_bytes_payload_total, "bytes_aggregated", p.ar_bytes_aggregated_total);
            ept(t, "tp2_ar_fallback_", s, "disabled", p.ar_fallback_disabled_total,
                "setup_unavailable", p.ar_fallback_setup_unavailable_total, "oversize",
                p.ar_fallback_oversize_total, "capture_mismatch",
                p.ar_fallback_capture_mismatch_total, "unaligned", p.ar_fallback_unaligned_total,
                "after_error", p.ar_fallback_after_error_total);
        }
        const auto ew = [&](Sv n, Sz r, U64 w, Sv tr, auto v) {
            cat(t, "tp2_ar_width_", n, R"({engine="0",rank=")", r, "\",width=\"", w,
                tr.empty() ? "" : "\",transport=\"", tr, "\"} ", v, '\n');
        };
        for (const auto& w : m.tp_ar.widths)
            for (Sz r = 0; r < w.mnnvl_calls_total.size(); ++r)
                ew("calls_total", r, w.width, "mnnvl", w.mnnvl_calls_total[r]),
                    ew("calls_total", r, w.width, "nccl", w.nccl_calls_total[r]),
                    ew("payload_bytes_total", r, w.width, "", w.bytes_payload_total[r]);
    }
    if (m.dep) {
        const auto& d = *m.dep;
        ep(t, "sglang_cpp:dep_", " ", "rank_count", d.rank_count, "max_active_per_rank",
           d.max_active_per_rank, "max_target_rows_per_rank", d.max_target_rows_per_rank,
           "max_waiting_per_rank", d.max_waiting_per_rank, "prefix_rewind_rows", d.rewind_rows,
           "page_tokens", d.page_tokens, "page_bytes", d.page_bytes, "page_capacity_per_rank",
           d.page_capacity_per_rank, "cache_epoch", d.cache_epoch, "waves_total", d.waves);
        for (int r = 0; r < d.rank_count; ++r) {
            const auto& v = d.ranks[r];
            Str s;
            cat(s, "{dp_rank=\"", r, "\"} ");
            ept(t, "sglang_cpp:dep_", s, "routed", v.routed, "admitted", v.admitted,
                "queue_wait_ns", v.queue_wait_ns, "cache_hits", v.cache_hits, "cache_misses",
                v.cache_misses, "matched_rows", v.matched_rows, "replay_rows", v.replay_rows,
                "fresh_rows", v.fresh_rows, "verify_rows", v.verify_rows, "draft_rows",
                v.draft_rows, "accepted_draft_rows", v.accepted_draft_rows, "evictions",
                v.evictions, "dummy_waves", v.dummy_waves, "dummy_wave_ns", v.dummy_wave_ns,
                "cancelled_waiters", v.cancelled_waiters, "cancelled_active", v.cancelled_active,
                "queue_rejections", v.queue_rejections, "capacity_rejections",
                v.capacity_rejections);
            ep(t, "sglang_cpp:dep_", s, "active", v.active, "waiting", v.waiting, "resident_pages",
               v.resident_pages, "pinned_pages", v.pinned_pages, "max_active_observed",
               v.max_active_observed, "max_target_rows_observed", v.max_target_rows_observed);
        }
    }
    if (m.dep_all_ranks_active_waves)
        ep(t, "", " ", "sglang_dep_all_ranks_active_waves_total", *m.dep_all_ranks_active_waves);
}
Str fmt_metrics(const BatchMetrics& m, const LoadSnap& snap) {
    Str t = "# Native sglang.cpp metrics\n";
    const auto& c = m.cache;
    const double kv =
        c.gqa_page_capacity > 0 ? static_cast<double>(c.pages) / c.gqa_page_capacity : 0.0;
    constexpr Sv kE = "{engine=\"0\"} ";
    ep(t, "vllm:", kE, "num_requests_running", snap.running, "num_requests_waiting", snap.waiting,
       "kv_cache_usage_perc", kv, "prompt_tokens_total", m.prompt_tokens, "generation_tokens_total",
       m.generation_tokens, "prefix_cache_hits_total", c.cached_tokens,
       "request_prefill_kv_computed_tokens_count", m.prefill_requests,
       "request_prefill_kv_computed_tokens_sum", c.prefill_tokens);
    ep(t, "sglang_cpp:prefix_", kE, "cache_entries", c.entries, "cache_pages", c.pages,
       "cache_device_bytes", c.device_bytes, "cache_draft_device_bytes", c.draft_device_bytes,
       "gqa_page_capacity", c.gqa_page_capacity, "gdn_slot_capacity", c.gdn_slot_capacity);
    ept(t, "sglang_cpp:prefix_", kE, "cache_hits", c.hits, "cache_stores", c.stores,
        "cache_evictions", c.evictions, "cache_draft_cached_rows", c.draft_cached_rows,
        "cache_draft_prefill_rows", c.draft_prefill_rows, "cache_draft_misses", c.draft_misses,
        "gqa_resident_hits", c.gqa_resident_hits, "gqa_resident_tokens", c.gqa_resident_tokens,
        "gdn_resident_hits", c.gdn_resident_hits, "gdn_resident_tokens", c.gdn_resident_tokens,
        "prefill_checkpoints_planned", c.prefill_checkpoints_planned,
        "prefill_checkpoints_resident", c.prefill_checkpoints_resident,
        "prefill_checkpoints_published", c.prefill_checkpoints_published,
        "prefill_checkpoints_declined", c.prefill_checkpoints_declined, "gqa_computed_tokens",
        c.gqa_computed_tokens);
    ep(t, "sglang_cpp:", kE, "resident_admission_retries_total", m.resident_admission_retries,
       "mailbox_grace_timeouts_total", m.mailbox_grace_timeouts, "admission_waiting_for_capacity",
       m.admission_waiting_for_capacity, "decoder_pending_release_bytes", c.pending_release_bytes,
       "decoder_failed_release_bytes", c.failed_release_bytes);
    return emit_tp_dep(t, m), t;
}
Val parse_ctrl(const HttpRequest& r, bool empty_only = false) {
    Val b;
    try {
        b = json::parse(r.body);
    } catch (const json::ParseError&) {
        bad("Expected a JSON control object");
    }
    if (empty_only)
        req(b.object() != nullptr && b.object()->empty(), "Expected an empty JSON control object");
    return b;
}
bool serve_profile(const Socket& c, const BatchService& svc, const HttpRequest& r, bool start) {
    if (start) {
        const auto b = parse_ctrl(r);
        const auto* o = b.object();
        const auto* lim = o != nullptr ? json::get(*o, "max_iterations") : nullptr;
        const auto* opt = o != nullptr ? json::get(*o, "profiler_kwargs") : nullptr;
        const auto iters = lim != nullptr ? lim->unsigned_integer() : kNo;
        const auto name = o != nullptr ? json::get_string(*o, "profile_prefix") : kNo;
        const auto* kw = opt != nullptr ? opt->object() : nullptr;
        const auto ws = kw != nullptr ? json::get_boolean(*kw, "with_stack") : kNo;
        if (o == nullptr || o->size() != 3 || !iters || *iters < 1 || *iters > 64 || !name ||
            name->empty() || name->size() > 64 || kw == nullptr || kw->size() != 1 || !ws || *ws)
            bad("Expected a bounded native profile without stacks");
        chk(svc.start_profile(Str(*name), *iters), kConf, "A native profile is already active");
        return wjson(c, kOk, R"({"success":true,"profiler":"native-batch-steps"})"), true;
    }
    parse_ctrl(r, true);
    const auto p = svc.stop_profile();
    if (!p)
        fail(kConf, "No native profile is active");
    Vec<Str> steps;
    for (const auto& s : p->steps)
        steps.push_back(jk("elapsed_ns", s.elapsed_ns, "width", s.width, "prefill_rows",
                           s.prefill_rows, "decode_lanes", s.decode_lanes, "graph_slots",
                           s.graph_slots, "verification_graph_slots", s.verification_graph_slots));
    return wjson(c, kOk,
                 jk("success", true, "profiler", "native-batch-steps", "profile_prefix", p->name,
                    "steps", R(join_raw(steps)))),
           true;
}
template <class F> void handle_err(const Socket& c, const F& fn) {
    try {
        fn();
    } catch (const HttpError& e) {
        werr(c, e.status, e.what());
    } catch (const CacheResetUnavailable& e) {
        werr(c, kUnavail, e.what());
    } catch (const DecoderCapacityError& e) {
        werr(c, e.retryable() ? kUnavail : "413 Content Too Large", e.what());
    } catch (const Inv& e) {
        werr(c, kBad, e.what());
    } catch (const std::exception& e) {
        std::cerr << "Request failed: " << e.what() << '\n', werr(c, kErr, "Native request failed");
    }
}
RouteMatch match_route(const HttpRequest& r, Sv p, const ServingConfig& cfg) {
    const auto m = r.method;
    if (const auto a = cfg.response_store != nullptr ? responses_method(p) : Sv{}; !a.empty())
        return {a, m == a, false};
    if (p == "/flush_cache" || (cfg.ng != nullptr && is_sess(p)))
        return {"GET, POST", m == "GET" || m == "POST", false};
    if (cfg.ng != nullptr && p == "/generate")
        return {"POST, PUT", m == "POST" || m == "PUT", false};
    if (p == "/v1/messages" || p == "/v1/systemone" ||
        (cfg.tokenize && p == "/v1/messages/count_tokens"))
        return {"POST", m == "POST", true};
    if (is_mget(p) || has_w("/health /health_generate /ready /v1/models /v1/loads", p) ||
        ((cfg.prefix_controls || cfg.service->config().dp_size > 1) && p == "/metrics") ||
        (cfg.server_info && has_w("/server_info /get_server_info", p)) ||
        (!cfg.model_info.empty() && has_w("/model_info /get_model_info", p)))
        return {"GET", m == "GET", false};
    const bool post =
        has_w("/v1/completions /v1/chat/completions /separate_reasoning /parse_function_call "
              "/v1/score /v1/decisions",
              p) ||
        (cfg.ng != nullptr && p == "/abort_request") ||
        (cfg.tokenize && has_w("/tokenize /v1/tokenize /detokenize /v1/detokenize", p)) ||
        (cfg.prefix_controls && has_w("/reset_prefix_cache /start_profile /stop_profile", p));
    return post ? RouteMatch{"POST", m == "POST", false} : RouteMatch{};
}
}
struct ServingConnections {
    explicit ServingConnections(ServingConfig c)
        : cfg(std::move(c)), cap(std::max(1, cfg.max_active)) {
        workers.reserve(static_cast<Sz>(cap) + 4);
        for (int i = 0; i < cap; ++i)
            workers.emplace_back(&ServingConnections::run_worker, this, i);
        workers.emplace_back([this] {
            loop_q(aux, aux_cv, [&](const Socket& cn, const HttpRequest& r) {
                const auto p = r.route_path();
                if (p == "/separate_reasoning")
                    separate_reasoning(cn, r.body, cfg.tok->get());
                else if (p == "/parse_function_call")
                    parse_function_call(cn, r.body, cfg.tok->get());
                else
                    cfg.tokenize(cn, tokenization_route({r.method, p}), r.body);
            });
        });
        workers.emplace_back(&ServingConnections::run_aborted, this);
        workers.emplace_back([this] {
            loop_q(healths, health_cv, [&](const Socket& cn, Clock::time_point t0) {
                wgh(cn, cfg.service->wait_for_generation(t0, t0 + 20s, [&] {
                    return disconnected(cn);
                }) && cfg.service->ready());
            });
        });
        workers.emplace_back([this] {
            loop_q(flushes, cache_cv, [&](const Socket& cn, double timeout) {
                const int st = wait_flush(cn, timeout);
                if (!disconnected(cn))
                    st == 0 ? wraw(cn, kOk,
                                   "Cache flushed.\nPlease check backend logs for more details. "
                                   "(When there are running or waiting requests, the operation "
                                   "will not be performed.)\n")
                            : wraw(cn, kBad,
                                   st == 1 ? "Flush cache failed.\n"
                                           : "Timed out waiting for idle state.");
            });
        });
    }
    ServingConnections(const ServingConnections&) = delete;
    ServingConnections(ServingConnections&&) = delete;
    ServingConnections& operator=(const ServingConnections&) = delete;
    ServingConnections& operator=(ServingConnections&&) = delete;
    ~ServingConnections() {
        shutdown(), join();
    }
    template <class F> auto locked(F fn) {
        const std::scoped_lock lk(mu);
        return fn();
    }
    LoadSnap snapshot() {
        return locked([&] { return disc(), LoadSnap{running, cap, pend.size(), cfg.accelerator}; });
    }
    void rel(int* cnt, bool* flag, std::condition_variable* cv) {
        locked([&] {
            if (cnt != nullptr)
                --*cnt;
            if (flag != nullptr)
                *flag = false;
            changed.notify_all(), cache_cv.notify_one();
            if (cv != nullptr)
                cv->notify_all();
        });
    }
    void shutdown() {
        if (cancelled.exchange(true))
            return;
        locked([&] {
            closing = true, pend.clear(), aux.clear(), flushes.clear(), reset_sock.reset();
        });
        for (auto* cv : {&changed, &aux_cv, &abort_cv, &health_cv, &cache_cv})
            cv->notify_all();
    }
    void join() {
        for (auto& w : workers)
            if (w.joinable())
                w.join();
        workers.clear();
    }
    void disc() {
        const bool had = !pend.empty();
        pend.remove_if([](const CompWork& w) { return disconnected(w.conn); });
        if (had && pend.empty())
            cache_cv.notify_one();
    }
    bool idle_reset() {
        return disc(), running == 0 && !preparing && !resetting && pend.empty();
    }
    template <class T>
    bool push_q(std::list<std::pair<Socket, T>>& q, std::condition_variable& cv, Socket& c, T v) {
        return locked([&] {
            if (closing || disconnected(c))
                return false;
            q.remove_if([](const auto& w) { return disconnected(w.first); });
            return q.size() < static_cast<Sz>(cap)
                       ? (q.emplace_back(std::move(c), std::move(v)), cv.notify_one(), true)
                       : false;
        });
    }
    template <class T, class F>
    void loop_q(std::list<std::pair<Socket, T>>& q, std::condition_variable& cv, const F& fn) {
        for (;;) {
            std::unique_lock lk(mu);
            cv.wait(lk, [&] { return closing || !q.empty(); });
            if (closing)
                return;
            auto it = std::move(q.front());
            q.pop_front(), ++workers_active, lk.unlock();
            const auto done = defer([&] { rel(&workers_active, nullptr, &idle_cv); });
            if (!disconnected(it.first))
                handle_err(it.first, [&] { fn(it.first, it.second); });
        }
    }
    void run_worker(int slot) {
        for (;;) {
            Opt<Socket> rst;
            Opt<CompWork> work;
            {
                std::unique_lock lk(mu);
                changed.wait(lk, [&] {
                    return closing || (disc(), (reset_sock && running == 0 && !preparing) ||
                                                   (!resetting && !pend.empty()));
                });
                if (closing)
                    return;
                if (reset_sock && running == 0 && !preparing) {
                    rst.emplace(std::move(*reset_sock)), reset_sock.reset(), ++workers_active;
                } else {
                    work.emplace(std::move(pend.front())), pend.pop_front(), ++running,
                        ++workers_active;
                    if (pend.empty())
                        cache_cv.notify_one();
                }
            }
            if (rst) {
                const auto done = defer([&] { rel(&workers_active, &resetting, &idle_cv); });
                if (!disconnected(*rst))
                    handle_err(*rst, [&] {
                        chk(cfg.service->reset_prefix_cache(), kConf,
                            "Cannot reset prefix cache with active requests");
                        wjson(*rst, kOk, R"({"reset":true})");
                    });
                continue;
            }
            const auto done = defer(
                [&] { rel(&running, nullptr, nullptr), rel(&workers_active, nullptr, &idle_cv); });
            if (!work || disconnected(work->conn))
                continue;
            auto req = std::move(work->req);
            handle_err(work->conn, [&] { dispatch_work(*work, req, slot); });
        }
    }
    void dispatch_work(CompWork& w, const HttpRequest& req, int slot) const {
        if (w.gen.complete) {
            std::move(w.gen).complete(w.conn, slot);
            return;
        }
        const auto p = req.route_path();
        const auto& svc = *cfg.service;
        const Sv bd = req.body;
        if (p == "/v1/score")
            serve_score(w.conn, svc, slot, cfg.tok->get(), bd);
        else if (p == "/v1/messages")
            complete_messages(w.conn, svc, slot, *cfg.tok, bd);
        else if (p == "/v1/responses" && cfg.response_store != nullptr)
            complete_responses(w.conn, svc, slot, *cfg.tok, bd, *cfg.response_store);
        else if (p == "/v1/decisions")
            serve_decisions(w.conn, svc, slot, *cfg.tok, bd);
        else if (p == "/v1/systemone")
            serve_systemone(w.conn, svc, slot, *cfg.tok, bd, cfg.tok->get().model_name());
        else if (p == "/v1/chat/completions")
            complete_chat(w.conn, svc, slot, *cfg.tok, bd);
        else
            complete(w.conn, svc, slot, *cfg.tok, bd);
    }
    int wait_flush(const Socket& c, double timeout) {
        const auto t0 = Clock::now();
        std::unique_lock lk(mu);
        while (!closing && !disconnected(c)) {
            const bool idle = idle_reset();
            if (idle) {
                resetting = true, lk.unlock();
                const auto rst = defer([&] { rel(nullptr, &resetting, nullptr); });
                if (cfg.service->reset_prefix_cache())
                    return 0;
                lk.lock();
            }
            if (timeout == 0.0)
                return 1;
            const auto rem = Sec(timeout) - Sec(Clock::now() - t0);
            if (rem <= Sec::zero())
                return 2;
            cache_cv.wait_for(lk, std::min(rem, Sec(idle ? 10ms : 250ms)));
        }
        return 1;
    }
    void run_aborted() {
        for (;;) {
            std::unique_lock lk(mu);
            auto it = pend.end();
            abort_cv.wait(lk, [&] {
                return closing || (it = std::ranges::find_if(pend, [](const CompWork& x) {
                                       return x.gen.aborted && x.gen.aborted();
                                   })) != pend.end();
            });
            if (closing)
                return;
            auto w = std::move(*it);
            pend.erase(it), ++workers_active;
            if (pend.empty())
                cache_cv.notify_one();
            lk.unlock();
            const auto done = defer([&] { rel(&workers_active, nullptr, &idle_cv); });
            if (!disconnected(w.conn))
                handle_err(w.conn, [&] { std::move(w.gen).complete(w.conn, kNo); });
        }
    }
    void enqueue(Socket& c, HttpRequest r, bool gen, bool tok_err, QueuedGenerate prep) {
        if (!tok_err)
            cfg.service->rethrow_failure();
        if (prep.complete)
            r.body.clear();
        std::unique_lock lk(mu);
        if (closing || disconnected(c))
            return;
        disc();
        if (pend.size() >= static_cast<Sz>(resetting ? 0 : cap - running) + static_cast<Sz>(cap)) {
            lk.unlock();
            if (!tok_err)
                fail(kUnavail, "Native completion queue is full");
            write_overload(c, r.route_path() == "/v1/messages");
            return;
        }
        if (gen) {
            preparing = true, lk.unlock();
            const auto done = defer([&] {
                if (preparing)
                    rel(nullptr, &preparing, nullptr);
            });
            prep = ng_prepare(*cfg.ng, r.body);
            if (prep.complete)
                r.body.clear();
            lk.lock(), preparing = false, changed.notify_all(), cache_cv.notify_one();
            if (closing || disconnected(c))
                return;
        }
        pend.push_back({std::move(c), std::move(r), std::move(prep)}), lk.unlock(),
            changed.notify_one();
    }
    bool route_disc(Socket& c, HttpRequest& r, const RouteMatch& nr) {
        if (cfg.ng != nullptr && (!nr.full || nr.after_disc)) {
            const auto dr =
                ollama_respond_exact(*cfg.ng, c, r, nr.full, nr.after_disc ? Sv{} : nr.allow);
            if (dr == OllamaRoute::responded)
                return true;
            if (dr == OllamaRoute::chat || dr == OllamaRoute::generate) {
                if (auto p = ollama_prepare(*cfg.ng, c, r, dr); p.complete)
                    enqueue(c, std::move(r), false, false, std::move(p));
                return true;
            }
        }
        if (nr.allow.empty()) {
            if (const Sv p = r.path; !p.empty() && p.back() == '/')
                if (const auto can = p.substr(0, p.find_last_not_of('/') + 1);
                    !match_route(r, matchable_route_path(can), cfg).allow.empty())
                    return wred(c, r, can);
            if (cfg.ng != nullptr && ollama_respond_unmatched(*cfg.ng, c, r))
                return true;
        }
        return false;
    }
    bool route_pre(Socket& c, HttpRequest& r, const RouteMatch& nr) {
        const auto p = r.route_path();
        if (cfg.ng != nullptr && is_sess(p))
            return ng_session(*cfg.ng, c, r), true;
        if (p == "/v1/loads") {
            const auto dep = cfg.service->config().dp_size > 1 ? cfg.service->metrics().dep : kNo;
            return serve_loads(c, r, snapshot(), dep ? &*dep : nullptr);
        }
        if (p == "/separate_reasoning" || p == "/parse_function_call")
            return r.method != "POST"
                       ? wmna(c, "POST", r.method == "HEAD")
                       : (push_q(aux, aux_cv, c, std::move(r)) || write_overload(c, false));
        if (cfg.response_store != nullptr && !nr.allow.empty() &&
            serve_responses_state(*cfg.response_store, c, r))
            return true;
        const bool is_dec = p == "/v1/decisions" || p == "/v1/systemone";
        const bool is_msg = p == "/v1/messages";
        const bool is_rsp = cfg.response_store != nullptr && p == "/v1/responses";
        if ((is_dec || is_msg || is_rsp || p == "/v1/score" ||
             (cfg.tokenize && p == "/v1/messages/count_tokens")) &&
            r.method != "POST")
            return wmna(c, "POST", r.method == "HEAD");
        if (r.body_is_application_json || (!is_rsp && !is_msg && !is_dec))
            return false;
        constexpr Sv kM = "Unsupported Media Type: Only 'application/json' is allowed";
        if (is_rsp)
            return responses_error(c, 400, kM), true;
        return is_msg ? want(c, kBad, "invalid_request_error", "header.content-type: " + Str(kM))
                      : wtok(c, {kBad, "Bad Request", kM});
    }
    bool serve_get_strict(Socket& c, const HttpRequest& r, Sv p) {
        const bool mi = !cfg.model_info.empty() && has_w("/model_info /get_model_info", p);
        if (p != "/health_generate" && !mi && !is_mget(p))
            return false;
        if (r.method != "GET")
            return wmna(c, "GET", r.method == "HEAD");
        if (p == "/health_generate")
            return chk(r.body.empty(), kNf, "Expected an empty generation health request"),
                   (!cfg.service->ready() || !push_q(healths, health_cv, c, Clock::now()))
                       ? wgh(c, false)
                       : true;
        if (mi)
            return chk(r.body.empty(), kNf, "Expected an empty model information request"),
                   wjson(c, kOk, cfg.model_info), true;
        const auto name = p.substr(11);
        return name == cfg.tok->get().model_name()
                   ? (wjson(c, kOk, model_card(cfg.tok->get())), true)
                   : (wjson(c, kNf,
                            jk("error",
                               R(jk("message", "The model '" + Str(name) + "' does not exist",
                                    "type", "invalid_request_error", "param", "model", "code",
                                    "model_not_found")))),
                      true);
    }
    bool serve_get_ctrl(Socket& c, const HttpRequest& r, Sv p) {
        if (serve_get_strict(c, r, p))
            return true;
        if (r.method != "GET" || !r.body.empty())
            return false;
        if (p == "/health")
            return wjson(c, kOk, cfg.health), true;
        if (p == "/ready") {
            const bool rd = cfg.service->ready();
            return wjson(c, rd ? kOk : kUnavail,
                         rd ? R"({"ready":true})" : R"({"ready":false,"reason":"worker_failed"})"),
                   true;
        }
        if (p == "/v1/models")
            return wjson(c, kOk,
                         jk("object", "list", "data", R("[" + model_card(cfg.tok->get()) + "]"))),
                   true;
        return ((cfg.prefix_controls || cfg.service->config().dp_size > 1) && p == "/metrics")
                   ? wraw(c, kOk, fmt_metrics(cfg.service->metrics(), snapshot()),
                          "text/plain; version=0.0.4; charset=utf-8")
                   : false;
    }
    bool serve_flush(Socket& c, const HttpRequest& r) {
        if (r.method != "GET" && r.method != "POST")
            return wmna(c, "GET, POST", r.method == "HEAD");
        Opt<Str> ts_s;
        each_q(r.query, [&](QParam x) {
            if (x.k == "timeout")
                ts_s = decode_url(x.v, true);
        });
        double timeout = 0.0;
        if (ts_s) {
            const auto parsed = parse_timeout(*ts_s);
            if (!parsed)
                return wraw(c, kBad, "Invalid timeout.\n");
            timeout = *parsed;
        }
        return push_q(flushes, cache_cv, c, timeout) ||
               wraw(c, kUnavail, "Flush cache queue is full.\n");
    }
    bool serve_ctrl(Socket& c, const HttpRequest& r) {
        const auto p = r.route_path();
        if (p == "/flush_cache")
            return serve_flush(c, r);
        if (cfg.ng != nullptr && r.method == "POST" && p == "/abort_request")
            return locked([&] { disc(); }), ng_abort(*cfg.ng, c, r.body),
                   locked([&] { abort_cv.notify_one(); }), true;
        if (serve_get_ctrl(c, r, p))
            return true;
        if (cfg.prefix_controls && r.method == "POST" && p == "/reset_prefix_cache") {
            parse_ctrl(r, true);
            if (locked([&] {
                    if (closing || disconnected(c))
                        return false;
                    chk(idle_reset(), kConf, "Cannot reset prefix cache with active requests");
                    return reset_sock.emplace(std::move(c)), resetting = true, true;
                }))
                changed.notify_one();
            return true;
        }
        if (cfg.prefix_controls && r.method == "POST" &&
            (p == "/start_profile" || p == "/stop_profile"))
            return serve_profile(c, *cfg.service, r, p == "/start_profile");
        chk(!cfg.prefix_controls, kNf, "Unknown native server route");
        Str routes = "Expected GET /health, /ready, /health_generate, or /v1/models";
        cat(routes, !cfg.model_info.empty() ? " or /model_info or /get_model_info" : "",
            ", or POST /v1/completions or /v1/chat/completions",
            cfg.ng != nullptr ? " or /generate or /abort_request" : "",
            cfg.tokenize ? " or /tokenize or /detokenize" : "");
        fail(kNf, routes.c_str());
    }
    void route(Socket& c, HttpRequest r) {
        const auto p = r.route_path();
        const auto nr = match_route(r, p, cfg);
        if (route_disc(c, r, nr) || route_pre(c, r, nr))
            return;
        if (cfg.server_info && (p == "/server_info" || p == "/get_server_info")) {
            r.method == "GET" ? wjson(c, kOk, cfg.server_info())
                              : wmna(c, "GET", r.method == "HEAD");
        } else if (cfg.ng != nullptr && p == "/generate" && r.method != "POST" &&
                   r.method != "PUT") {
            wmna(c, "POST, PUT", r.method == "HEAD");
        } else if (cfg.tokenize && tokenization_route({r.method, p}) != TokenizationRoute::none) {
            push_q(aux, aux_cv, c, std::move(r)) ||
                write_overload(c, p == "/v1/messages/count_tokens");
        } else {
            const bool is_gen = cfg.ng != nullptr && p == "/generate";
            const bool is_te = has_w("/v1/score /v1/messages /v1/decisions /v1/systemone", p);
            const bool is_rsp = cfg.response_store != nullptr && p == "/v1/responses";
            const bool is_cmp =
                r.method == "POST" && (p == "/v1/completions" || p == "/v1/chat/completions");
            !is_gen && !is_te && !is_rsp && !is_cmp ? (void)serve_ctrl(c, r)
                                                    : enqueue(c, std::move(r), is_gen, is_te, {});
        }
    }
    ServingConfig cfg;
    int cap;
    std::atomic<bool> cancelled{false};
    std::mutex mu;
    std::condition_variable changed, aux_cv, abort_cv, health_cv, cache_cv, idle_cv;
    std::list<CompWork> pend;
    std::list<std::pair<Socket, HttpRequest>> aux;
    std::list<std::pair<Socket, Clock::time_point>> healths;
    std::list<std::pair<Socket, double>> flushes;
    Opt<Socket> reset_sock;
    int running = 0, workers_active = 0;
    bool preparing = false, resetting = false, closing = false;
    Vec<std::thread> workers;
};
std::shared_ptr<ServingConnections> make_serving_connections(ServingConfig cfg) {
    return std::make_shared<ServingConnections>(std::move(cfg));
}
const std::atomic<bool>& serving_cancelled(const ServingConnections& sc) {
    return sc.cancelled;
}
void serving_shutdown(ServingConnections& sc) {
    sc.shutdown();
}
void serving_quiesce(ServingConnections& sc) {
    std::unique_lock lk(sc.mu);
    sc.idle_cv.wait(lk, [&] { return sc.workers_active == 0; });
}
void serving_join(ServingConnections& sc) {
    sc.join();
}
void serving_dispatch(ServingConnections& sc, Socket& c, HttpRequest req) {
    handle_err(c, [&] { sc.route(c, std::move(req)); });
}
}
