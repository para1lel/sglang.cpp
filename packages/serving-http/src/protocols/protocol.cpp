#include "sglang/serving_http/endpoints.h"
#include <array>
#include <charconv>
#include <ctime>
#include <poll.h>
#include <random>
#include <unistd.h>

namespace sglang::serving_http {
namespace {
using Clock = std::chrono::steady_clock;
using Wire = Socket::Wire;
using namespace std::chrono_literals;
using namespace std::string_view_literals;
constexpr auto kEvSse = "text/event-stream; charset=utf-8", kJson = "application/json",
               kNdj = "application/x-ndjson";
constexpr unsigned kTerm = static_cast<unsigned>(POLLERR | POLLHUP | POLLNVAL);
constexpr auto cat = [](Str& s, const auto&... a) { (s.append(a), ...); };
constexpr auto jk = [](auto&&... a) { return j_kv({JVal(std::forward<decltype(a)>(a))...}); };
constexpr auto stopped = [](const Socket& s) { return s.stop_ != nullptr && s.stop_->load(); };
constexpr auto lo = [](char c) { return c >= 'A' && c <= 'Z' ? static_cast<char>(c + 32) : c; };
constexpr auto low_eq = [](Sv a, Sv b) {
    return a.size() == b.size() &&
           std::ranges::equal(a, b, [](char x, char y) { return lo(x) == lo(y); });
};
constexpr auto json_mt = [](Sv ct) {
    const auto m = trim_ws(ct.substr(0, ct.find(';')));
    return low_eq(m, kJson) || (m.size() > 5 && m.ends_with("+json"));
};
bool trailers(const Socket& s) {
    return s.receipt_ && s.receipt_->trailers;
}
bool write_resp(const Socket& s, Sv st, Sv ct, Sv body, Sv extra = "", bool head = false) {
    if (s.wire_ != Wire::idle)
        return false;
    const bool keep = s.receipt_ && s.receipt_->keep_alive && st == kOk;
    head = head || (s.receipt_ && s.receipt_->head);
    s.wire_ = Wire::failed;
    const HttpPayload payload{.ctype = ct, .body = body};
    const bool ok = write_http(s.fd_, st, payload, extra, !keep, head, s.stop_, trailers(s));
    if (ok)
        s.wire_ = keep ? Wire::reusable : Wire::complete;
    return s.record_response(snum(st), !ok), ok;
}
void wframe_err(const Socket& c, const HttpRequestView& in, const NGen* d, Sv st, Sv msg) {
    const auto p = matchable_route_path(in.path);
    const auto tok = tokenization_route(p, in.method == "POST");
    if ((tok == TokenizationRoute::anthropic_count &&
         (d == nullptr || !ollama_overrides_count(*d, p))) ||
        p == "/v1/messages")
        want(c, st, "invalid_request_error", msg);
    else if (tok != TokenizationRoute::none || has_w("/v1/score /v1/decisions /v1/systemone", p))
        wtok(c, {st, snum(st) == 413 ? "RequestEntityTooLarge" : "Bad Request", msg});
    else if (p == "/v1/responses")
        responses_error(c, static_cast<unsigned>(snum(st)), msg);
    else
        werr(c, st, msg);
}
constexpr auto opt_s = [](bool c, const Str& v) { return c ? JVal(Sv(v)) : JVal(nullptr); };
struct BackendInfo {
    int device = 0;
    int tp_size = 1;
    int dp_size = 1;
    int pp_size = 1;
    int ep_size = 1;
    double gpu_memory_utilization = 0.0;
    bool has_int8_draft_head = false;
    bool has_certified_vocab = false;
    bool tensor_core_prefill = false;
    bool grouped_target_attention = false;
    bool paired_prefill = false;
    int paired_prefill_threshold = 0;
    bool draft_online_attention = false;
    bool draft_wmma_seed_fc = false;
    int draft_seed_min_prompt_tokens = 0;
    int draft_seed_min_rows = 0;
    int draft_seed_max_rows = 0;
    U64 startup_monotonic_ns = 0;
    Str engram_offload;
};
int j_int(const JObj& o, Sv k, int def = 0) {
    const auto* v = json::get(o, k);
    if (v == nullptr || v->is_null())
        return def;
    if (const auto i = v->signed_integer())
        return static_cast<int>(*i);
    if (const auto u = v->unsigned_integer())
        return static_cast<int>(*u);
    return def;
}
U64 j_u64(const JObj& o, Sv k, U64 def = 0) {
    const auto* v = json::get(o, k);
    if (v == nullptr || v->is_null())
        return def;
    if (const auto u = v->unsigned_integer())
        return *u;
    if (const auto i = v->signed_integer(); i && *i >= 0)
        return static_cast<U64>(*i);
    return def;
}
double j_num(const JObj& o, Sv k, double def = 0.0) {
    const auto* v = json::get(o, k);
    if (v == nullptr || v->is_null())
        return def;
    if (const auto n = v->number())
        return *n;
    return def;
}
bool j_bool(const JObj& o, Sv k, bool def = false) {
    const auto* v = json::get(o, k);
    if (v == nullptr || v->is_null())
        return def;
    if (const auto b = v->boolean())
        return *b;
    if (const auto i = v->signed_integer())
        return *i != 0;
    if (const auto u = v->unsigned_integer())
        return *u != 0;
    return def;
}
BackendInfo read_backend(const Tokenizer& tok) {
    constexpr json::OrderedMember members[]{{"engram_offload", true}};
    const auto raw = tok.query_json("backend");
    const auto parsed = json::parse(raw, {.ordered_members = members});
    const auto* o = parsed.object();
    if (o == nullptr)
        throw Run("Model returned invalid backend JSON");
    BackendInfo b{};
    b.device = j_int(*o, "device", 0);
    b.tp_size = j_int(*o, "tp_size", 1);
    b.dp_size = j_int(*o, "dp_size", 1);
    b.pp_size = j_int(*o, "pp_size", 1);
    b.ep_size = j_int(*o, "ep_size", 1);
    b.gpu_memory_utilization = j_num(*o, "gpu_memory_utilization", 0.0);
    b.has_int8_draft_head = j_bool(*o, "has_int8_draft_head");
    b.has_certified_vocab = j_bool(*o, "has_certified_vocab");
    b.tensor_core_prefill = j_bool(*o, "tensor_core_prefill");
    b.grouped_target_attention = j_bool(*o, "grouped_target_attention");
    b.paired_prefill = j_bool(*o, "paired_prefill");
    b.paired_prefill_threshold = j_int(*o, "paired_prefill_threshold", 0);
    b.draft_online_attention = j_bool(*o, "draft_online_attention");
    b.draft_wmma_seed_fc = j_bool(*o, "draft_wmma_seed_fc");
    b.draft_seed_min_prompt_tokens = j_int(*o, "draft_seed_min_prompt_tokens", 0);
    b.draft_seed_min_rows = j_int(*o, "draft_seed_min_rows", 0);
    b.draft_seed_max_rows = j_int(*o, "draft_seed_max_rows", 0);
    b.startup_monotonic_ns = j_u64(*o, "startup_monotonic_ns", 0);
    if (const auto* v = json::get(*o, "engram_offload");
        v != nullptr && v->ordered_object() != nullptr)
        b.engram_offload = model_json(*v);
    return b;
}
double startup_seconds(const Tokenizer& tok, Clock::time_point started_at) {
    try {
        const auto b = read_backend(tok);
        const auto now_ns = static_cast<U64>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch())
                .count());
        if (b.startup_monotonic_ns != 0 && now_ns >= b.startup_monotonic_ns)
            return static_cast<double>(now_ns - b.startup_monotonic_ns) / 1e9;
    } catch (...) {
        return std::chrono::duration<double>(Clock::now() - started_at).count();
    }
    return std::chrono::duration<double>(Clock::now() - started_at).count();
}
Str model_info(const Tokenizer& tok) {
    const auto& p = tok.profile();
    const bool re = tok.text_chat_reasoning().value_or(p.reasoning_enabled());
    return jk("model_path", p.checkpoint, "served_model_name", p.served_name, "tokenizer_path",
              p.checkpoint, "is_generation", true, "preferred_sampling_params", nullptr,
              "weight_version", p.weight_version, "load_format", p.load_format, "reasoning_parser",
              opt_s(re, p.reasoning_parser), "tool_call_parser",
              opt_s(p.tool_calls_enabled(), p.tool_call_parser), "disaggregation_mode", "null",
              "has_image_understanding", p.has_image_understanding(), "has_audio_understanding",
              p.has_audio_understanding(), "model_type", p.model_type, "architectures",
              R("[" + qstr(p.architecture) + "]"));
}
Str server_info(const ServingAppOptions& a, double up, const Bsvc& svc, const Tokenizer& tok) {
    const auto& p = tok.profile();
    const auto& c = svc.config();
    const auto bm = svc.metrics();
    const auto& dep = bm.dep;
    const auto& lmc = bm.lmcache;
    const auto b = read_backend(tok);
    const Str pools = tok.query_json("devices");
    if (json::parse(pools, json::ParseOptions{}).array() == nullptr)
        throw Run("Model returned invalid devices JSON");
    const bool de = c.mtp_steps != 0;
    const bool hd = dep.has_value();
    const bool re = tok.text_chat_reasoning().value_or(p.reasoning_enabled());
    const auto dm = dep.value_or(DepMetrics{});
    Vec<Str> ist;
    const auto st = svc.runtime_state();
    for (int r = 0, n = hd ? std::clamp(dm.rank_count, 1, SGLANG_MODEL_DEP_RANKS_V2) : 1; r < n;
         ++r)
        ist.push_back(jk("dp_rank", r, "world_size", n, "effective_max_running_requests_per_dp",
                         hd ? dm.max_active_per_rank : c.max_active, "ready", st.ready,
                         "num_running_reqs", hd ? dm.ranks[r].active : st.running_requests,
                         "generation_tokens_total", j_if(!hd, st.generation_tokens),
                         "num_waiting_reqs", j_if(hd, dm.ranks[r].waiting), "resident_pages",
                         j_if(hd, dm.ranks[r].resident_pages)));
    Str seed = "null";
    if (de)
        seed = !b.tensor_core_prefill || !b.draft_wmma_seed_fc
                   ? jk("preferred", "simt_bf16_fp32")
                   : jk("preferred", "tma_tcgen05_bf16_fp32", "fallback", "wmma_bf16_fp32",
                        "outside_shape_limits", "simt_bf16_fp32", "min_prompt_tokens",
                        b.draft_seed_min_prompt_tokens, "min_rows", b.draft_seed_min_rows,
                        "max_rows", b.draft_seed_max_rows);
    const auto J = [](bool ok, auto v) { return j_if(ok, v); };
    return jk(
        "frontend", "cpp", "version", nullptr, "supports_inline_system", p.supports_inline_system(),
        "enable_multimodal", p.has_image_understanding(), "host", "127.0.0.1", "dp_size", c.dp_size,
        "tp_size", c.tp_size, "pp_size", c.pp_size, "launch_command", a.launch_command,
        "model_path", p.checkpoint, "tokenizer_path", p.checkpoint, "served_model_name",
        p.served_name, "port", a.port, "device", b.device, "tensor_parallel", b.tp_size,
        "gpu_memory_utilization", R(std::to_string(b.gpu_memory_utilization)), "prefix_gqa_pages",
        c.prefix_gqa_pages, "prefix_gdn_slots", c.prefix_gdn_slots, "resident_prefix_cache",
        c.prefix_cache_enabled != 0, "device_memory_pools", R(pools), "max_running_requests",
        c.max_active, "max_num_batched_tokens", c.max_num_batched_tokens, "mtp_steps", c.mtp_steps,
        "mtp_int8_head", b.has_int8_draft_head, "mtp_online_gqa",
        b.draft_online_attention && de && c.max_active >= 2, "certified_int8_verify_head",
        b.has_certified_vocab, "prefix_cache_entries", 0, "fp8_prefill",
        b.tensor_core_prefill ? "tensor-core" : "exact", "target_gqa",
        b.grouped_target_attention ? "grouped-split" : "exact", "paired_prefill",
        b.paired_prefill && c.max_active >= 2 &&
            c.max_num_batched_tokens >= b.paired_prefill_threshold,
        "sampling_defaults", p.use_model_sampling_defaults() ? "model" : "openai",
        "reasoning_parser", opt_s(re, p.reasoning_parser), "tool_call_parser",
        opt_s(p.tool_calls_enabled(), p.tool_call_parser), "eager", c.eager != 0, "trace_batches",
        c.trace_batches != 0, "batch_cuda_graphs", c.eager == 0, "startup_time",
        R(jk("server_e2e", R(std::to_string(up)))), "ep_size", b.ep_size, "dep_prefix_rewind_rows",
        J(hd, dm.rewind_rows), "dep_page_tokens", J(hd, dm.page_tokens), "dep_page_bytes",
        J(hd, dm.page_bytes), "dep_cache_pages_per_rank", J(hd, dm.page_capacity_per_rank),
        "dep_max_target_rows_per_rank", J(hd, dm.max_target_rows_per_rank),
        "dep_max_waiting_per_rank", J(hd, dm.max_waiting_per_rank), "internal_states",
        R(join_raw(ist)), "mtp_seed_fc", J(!hd, R(seed)), "lmcache",
        J(lmc.has_value(), R(lmc ? lmc->raw_json : Str{})), "engram_offload",
        J(!b.engram_offload.empty(), R(b.engram_offload)));
}
bool check_req_headers(const HttpRequestView& in, const Socket& c, const NGen* ng) {
    const auto p = matchable_route_path(in.path);
    const auto tr = tokenization_route(p, in.method == "POST");
    try {
        if ((in.method == "POST" && p == "/v1/completions") ||
            (p == "/generate" && (in.method == "POST" || in.method == "PUT")))
            chk(in.content_length.has_value(), "411 Length Required", "Expected Content-Length"),
                chk(in.content_type && low_eq(*in.content_type, kJson),
                    "415 Unsupported Media Type", "Expected application/json");
        if ((tr != TokenizationRoute::none || (in.method == "POST" && p == "/v1/score")) &&
            (!in.content_type ||
             !low_eq(in.content_type->substr(0, in.content_type->find(';')), kJson)))
            bad(tr == TokenizationRoute::anthropic_count
                    ? "header.content-type: Unsupported Media Type: Only "
                      "'application/json' is allowed"
                    : "Unsupported Media Type: Only 'application/json' is allowed");
        if (in.method == "POST" && has_w("/separate_reasoning /parse_function_call", p) &&
            in.content_length.value_or(0) != 0 && (!in.content_type || !json_mt(*in.content_type)))
            bad("Input should be a valid dictionary");
        return true;
    } catch (const HttpError& e) {
        return wframe_err(c, in, ng, e.status, e.what()), false;
    }
}
bool vhost(Sv a) {
    if (a.empty() || a.find_first_of("\r\n\0/\\@?#"sv) != Sv::npos)
        return false;
    auto p = a.rfind(':');
    if (a.front() == '[') {
        const auto cl = a.find(']');
        if (cl == Sv::npos || (cl + 1 < a.size() && a[cl + 1] != ':'))
            return false;
        p = cl + 1 < a.size() ? cl + 1 : Sv::npos;
    }
    if (p == Sv::npos)
        return true;
    unsigned port = 0;
    const auto ps = a.substr(p + 1);
    const auto [e, ec] = std::from_chars(ps.data(), ps.data() + ps.size(), port);
    return !ps.empty() && ec == std::errc{} && e == ps.data() + ps.size() && port <= 65535U;
}
void app_url(Str& o, Sv v, bool q) {
    for (const char c : v)
        if (const auto b = static_cast<unsigned char>(c);
            (b >= 'A' && b <= 'Z') || (b >= 'a' && b <= 'z') || (b >= '0' && b <= '9') ||
            Sv(q ? "-_.~/?&=+$,:;@!*'()%" : "-_.~/").contains(c))
            o += c;
        else
            o += '%', o += "0123456789ABCDEF"[b >> 4U], o += "0123456789ABCDEF"[b & 0x0FU];
}
}
struct ServingApp::State {
    const ServingAppOptions opts;
    const CompletionTokenizer tok;
    std::unique_ptr<BatchService> svc;
    const double up;
    Str health;
    std::shared_ptr<NativeGenerate> ng;
    std::shared_ptr<ResponseStore> rs;
    std::shared_ptr<ServingConnections> conns;
    State(ServingAppOptions a, SglangCapabilityV1 mc, SglangCapabilityV1 ec, Clock::time_point t0)
        : opts(std::move(a)), tok(mc), svc(std::make_unique<BatchService>(ec)),
          up(startup_seconds(tok.get(), t0)), ng(make_native_generate(*svc, tok)),
          rs(make_response_store(opts.enable_response_store)) {
        svc->open();
        const auto& cfg = svc->config();
        health =
            jk("max_active", cfg.max_active, "max_num_batched_tokens", cfg.max_num_batched_tokens);
        conns = make_serving_connections(ServingConfig{
            svc.get(),
            &tok,
            ng.get(),
            rs.get(),
            cfg.max_active,
            cfg.prefix_cache_enabled != 0,
            health,
            model_info(tok.get()),
            tok.get().profile().accelerator,
            [this](const Socket& c, TokenizationRoute r, Sv b) {
                const auto rep = respond_tokenization(tok.get(), r, b);
                if (rep.error_type.empty())
                    wjson(c, rep.status, rep.json);
                else if (r == TokenizationRoute::anthropic_count)
                    want(c, rep.status, rep.error_type, rep.error_message);
                else
                    wtok(c, {rep.status, rep.error_type, rep.error_message});
            },
            [this] { return server_info(opts, up, *svc, tok.get()); },
        });
    }
};
ServingApp::ServingApp(ServingAppOptions opts, SglangCapabilityV1 model_cap,
                       SglangCapabilityV1 engine_cap, std::chrono::steady_clock::time_point started)
    : state_(std::make_unique<State>(std::move(opts), model_cap, engine_cap, started)) {
}
ServingApp::~ServingApp() {
    stop();
}
int ServingApp::dp_size() const noexcept {
    return state_->svc->config().dp_size;
}
bool ServingApp::ready() const noexcept {
    try {
        return state_ && !serving_cancelled(*state_->conns).load() && state_->svc->ready();
    } catch (...) {
        return false;
    }
}
Sv ServingApp::health_json() const noexcept {
    return state_ ? Sv(state_->health) : Sv(R"({"status":"ok"})");
}
void ServingApp::quiesce(std::chrono::milliseconds timeout) {
    if (!state_)
        return;
    serving_ctl_wait(*state_->conns, timeout);
    serving_ctl(*state_->conns, false);
    state_->svc->quiesce();
}
void ServingApp::stop() noexcept {
    if (!state_)
        return;
    try {
        serving_ctl(*state_->conns, true);
    } catch (const std::exception& e) {
        (void)e;
    }
    state_.reset();
}
void ServingApp::handle(const HttpRequestView& request) {
    if (!state_) {
        const bool marked = request.receipt && request.receipt->trailers;
        const HttpPayload payload{.ctype = kJson, .body = R"({"error":"Model unavailable"})"};
        write_http(request.fd, kUnavail, payload, "", true, request.method == "HEAD", nullptr,
                   marked);
        if (request.receipt)
            request.receipt->complete(503, true, false);
        return;
    }
    Socket c(request.fd, request.receipt, serving_cancelled(*state_->conns));
    try {
        if (request.header_too_large || request.bad_header || request.body_too_large) {
            Sv st = "400 Bad Request";
            if (request.header_too_large)
                st = "431 Request Header Fields Too Large";
            else if (request.body_too_large)
                st = "413 Payload Too Large";
            wframe_err(c, request, state_->ng.get(), st,
                       request.header_error.empty() ? "Bad request" : request.header_error);
            return;
        }
        if (!check_req_headers(request, c, state_->ng.get()))
            return;
        HttpRequest r{
            Str(request.method),
            Str(request.path),
            Str(request.body),
            Str(request.host),
            Str(request.query),
            false,
            false,
        };
        if (request.content_type) {
            const auto ct = *request.content_type;
            r.body_is_json = json_mt(ct);
            r.body_is_application_json = low_eq(ct.substr(0, ct.find(';')), kJson);
        }
        serving_dispatch(*state_->conns, c, std::move(r));
    } catch (...) {
        c.record_response(500, true);
    }
}
Str qstr(Sv s) {
    Str o;
    return json::append_quoted(o, s), o;
}
bool has_w(Sv list, Sv w) {
    return !w.empty() && !w.contains(' ') && (" " + Str(list) + " ").contains(" " + Str(w) + " ");
}
int snum(Sv s) {
    int c = 0;
    return std::from_chars(s.data(), s.data() + s.size(), c), c;
}
Sv trim_ws(Sv s) {
    const auto f = s.find_first_not_of(" \t\r\n");
    return f == Sv::npos ? Sv{} : s.substr(f, s.find_last_not_of(" \t\r\n") - f + 1);
}
Str utc_iso(bool ms, Opt<I64> sec) {
    using namespace std::chrono;
    const auto now = system_clock::now();
    const auto fl = floor<seconds>(now);
    const auto ut = sec ? static_cast<std::time_t>(*sec) : system_clock::to_time_t(fl);
    std::tm utc{};
    std::array<char, 26> d{};
    if (gmtime_r(&ut, &utc) == nullptr ||
        std::strftime(d.data(), d.size(), ms ? "%Y-%m-%dT%H:%M:%S" : "%Y-%m-%dT%H:%M:%S+00:00",
                      &utc) == 0U)
        throw Run("Cannot format UTC timestamp");
    if (!ms)
        return d.data();
    auto f = std::to_string(1000 + duration_cast<milliseconds>(now - fl).count());
    return f.front() = '.', Str(d.data()) + f + 'Z';
}
JVal j_if(bool c, JVal v) {
    return c ? std::move(v) : JVal(SkipVal{});
}
Str j_kv(std::initializer_list<JVal> kv) {
    Str o = "{";
    bool sep = false;
    const auto fmt = [&](const JVal& v) {
        std::visit(
            [&](const auto& x) {
                using T = std::decay_t<decltype(x)>;
                if constexpr (std::is_same_v<T, std::nullptr_t>)
                    o += "null";
                else if constexpr (std::is_same_v<T, bool>)
                    o += x ? "true" : "false";
                else if constexpr (std::is_same_v<T, const char*>)
                    x != nullptr ? json::append_quoted(o, x) : (void)(o += "null");
                else if constexpr (std::is_same_v<T, Sv> || std::is_same_v<T, Str>)
                    json::append_quoted(o, x);
                else if constexpr (std::is_same_v<T, R>)
                    o += x.text;
                else if constexpr (std::is_same_v<T, double>)
                    o += chat_template_json(Val(x), true);
                else if constexpr (!std::is_same_v<T, SkipVal>)
                    o += std::to_string(x);
            },
            v);
    };
    for (const auto* it = kv.begin(); it + 1 < kv.end(); it += 2)
        if (!std::holds_alternative<SkipVal>(it[1]))
            o += sep ? "," : "", fmt(it[0]), o += ':', fmt(it[1]), sep = true;
    return o += '}';
}
Obj oo(std::initializer_list<Val> kv) {
    Obj o;
    o.reserve(kv.size() / 2);
    for (const auto* it = kv.begin(); it + 1 < kv.end(); it += 2)
        o.emplace_back(Str(it[0].string().value_or("")), it[1]);
    return o;
}
Str join_raw(const Vec<Str>& items) {
    Str o = "[";
    for (Sz i = 0; i < items.size(); ++i)
        cat(o, i != 0U ? "," : "", items[i]);
    return o += ']';
}
[[noreturn]] void bad(Sv m) {
    throw HttpError(kBad, Str(m));
}
[[noreturn]] void fail(Sv s, const char* m) {
    throw HttpError(s, m);
}
void req(bool ok, Sv m) {
    if (!ok)
        throw Inv(Str(m));
}
void chk(bool ok, Sv m) {
    if (!ok)
        bad(m);
}
void chk(bool ok, Sv s, const char* m) {
    if (!ok)
        fail(s, m);
}
Val pjson(Sv body, const char* msg, const json::ParseOptions& opt) {
    try {
        return json::parse(body, opt);
    } catch (const json::ParseError& e) {
        const Sv m(msg);
        bad(m.ends_with(": ") ? Str(m) + e.what() : Str(m));
    }
}
const Val& fo(const Obj& o, Sv k) {
    static const Val kNull;
    const auto* v = json::get(o, k);
    return v != nullptr ? *v : kNull;
}
const Arr* as_arr(const Val* v) {
    return v != nullptr ? v->array() : nullptr;
}
const JObj* as_obj(const Val* v) {
    return v != nullptr ? v->object() : nullptr;
}
bool has(const Val* v) {
    return v != nullptr && !v->is_null();
}
Sv need_sv(const Val& v, const char* m) {
    const auto s = v.string();
    return chk(s.has_value(), m), s.value_or("");
}
U64 need_u64(const Val& v, const char* m) {
    const auto u = v.unsigned_integer();
    return chk(u.has_value(), m), u.value_or(0);
}
const Arr& need_arr(const Val& v, const char* m) {
    if (const auto* a = v.array())
        return *a;
    bad(m);
}
const JObj& need_obj(const Val& v, const char* m) {
    if (const auto* o = v.object())
        return *o;
    bad(m);
}
Socket::Socket(int fd, std::shared_ptr<HttpReceipt> r, const std::atomic<bool>& s)
    : fd_(fd), receipt_(std::move(r)), stop_(&s) {
}
Socket::~Socket() {
    if (receipt_) {
        const bool reuse = wire_ == Wire::reusable && !failed_;
        receipt_->complete(status_, failed_ || (wire_ != Wire::complete && !reuse), false, reuse);
    } else if (fd_ >= 0) {
        ::close(fd_);
    }
}
Socket::Socket(Socket&& o) noexcept
    : fd_(std::exchange(o.fd_, -1)), receipt_(std::move(o.receipt_)), stop_(o.stop_),
      status_(o.status_), failed_(o.failed_), wire_(o.wire_) {
}
int Socket::dp_rank() const noexcept {
    return static_cast<int>(receipt_->dp_rank);
}
void Socket::check_dp_rank(const Val* pin) const {
    req(!has(pin) || pin->unsigned_integer() == static_cast<U64>(dp_rank()),
        "data_parallel_rank must match the listener rank");
}
void Socket::record_response(int s, bool f) const {
    if (status_ == 0)
        status_ = s;
    failed_ = failed_ || f;
}
Sv HttpRequest::route_path() const {
    return matchable_route_path(path);
}
HttpError::HttpError(Sv s, const Str& m) : Run(m), status(s) {
}
Str random_request_id(Sv pfx) {
    thread_local std::mt19937_64 rng{std::random_device{}()};
    Str o(pfx);
    o.reserve(pfx.size() + 32);
    for (int w = 0; w < 2; ++w)
        for (U64 v = rng(), i = 0; i < 16; ++i, v >>= 4U)
            o.push_back("0123456789abcdef"[v & 0x0FU]);
    return o;
}
Sv matchable_route_path(Sv p) {
    while (p.size() > 1 && p.ends_with('/'))
        p.remove_suffix(1);
    return p;
}
TokenizationRoute tokenization_route(Sv p, bool post) {
    if (!post)
        return TokenizationRoute::none;
    if (p == "/v1/messages/count_tokens")
        return TokenizationRoute::anthropic_count;
    if (has_w("/tokenize /v1/tokenize", p))
        return TokenizationRoute::tokenize;
    return has_w("/detokenize /v1/detokenize", p) ? TokenizationRoute::detokenize
                                                  : TokenizationRoute::none;
}
bool disconnected(const Socket& s) {
    if (s.wire_ == Wire::failed || stopped(s))
        return true;
    pollfd p{s.fd_, 0, 0};
    return ::poll(&p, 1, 0) > 0 && (static_cast<unsigned>(p.revents) & kTerm) != 0U;
}
bool wjson(const Socket& s, Sv st, Sv body, bool head) {
    return write_resp(s, st, kJson, body, "", head);
}
bool wraw(const Socket& s, Sv st, Sv body, Sv ct) {
    return write_resp(s, st, ct, body), true;
}
bool werr(const Socket& s, Sv st, Sv m) {
    return wjson(s, st, jk("error", m)), true;
}
bool wmna(const Socket& s, Sv allow, bool head) {
    return write_resp(s, "405 Method Not Allowed", kJson, R"({"detail":"Method Not Allowed"})",
                      "Allow: " + Str(allow) + "\r\n", head),
           true;
}
bool wred(const Socket& s, const Req& r, Sv target) {
    Str loc;
    if (!r.host.empty() && vhost(r.host))
        cat(loc, "http://", r.host);
    app_url(loc, target, false);
    if (!r.query.empty())
        loc += '?', app_url(loc, r.query, true);
    return write_resp(s, "307 Temporary Redirect", "", "", "Location: " + loc + "\r\n"), true;
}
bool wtok(const Socket& s, ProtocolError e) {
    return wjson(s, e.status,
                 jk("object", "error", "message", e.message, "type", e.type, "param", nullptr,
                    "code", snum(e.status))),
           true;
}
Str ant_err(Sv ty, Sv m) {
    return jk("type", "error", "error", R(jk("type", ty, "message", m)));
}
bool want(const Socket& s, Sv st, Sv ty, Sv m) {
    return wjson(s, st, ant_err(ty, m)), true;
}
EventStream::EventStream(const Socket& c, Format f) : conn_(&c), fmt_(f) {
}
EventStream::~EventStream() {
    if (started() && conn_->wire_ == Wire::streaming)
        fail_wire();
}
bool EventStream::started() const {
    return last_.has_value();
}
bool EventStream::fail_wire() const {
    conn_->wire_ = Wire::failed;
    conn_->record_response(started() ? 200 : 499, true);
    return false;
}
bool EventStream::start() {
    return batch_ != Batch::discarded && open();
}
bool EventStream::open() {
    if (started())
        return conn_->wire_ == Wire::streaming;
    if (conn_->wire_ != Wire::idle)
        return false;
    conn_->wire_ = Wire::failed;
    const Sv ct = fmt_ == Format::sse ? kEvSse : kNdj;
    if (!start_stream(conn_->fd_, ct, trailers(*conn_), conn_->stop_))
        return fail_wire();
    conn_->wire_ = Wire::streaming;
    conn_->record_response(200, false);
    last_ = Clock::now();
    return true;
}
bool EventStream::send(Sv data) {
    if (!send_chunk(conn_->fd_, data, conn_->stop_))
        return fail_wire();
    last_ = Clock::now();
    return true;
}
bool EventStream::poll() {
    if (batch_ == Batch::discarded || (started() && conn_->wire_ != Wire::streaming))
        return false;
    if (disconnected(*conn_))
        return fail_wire();
    return !last_ || fmt_ != Format::sse || Clock::now() - *last_ < 15s || send(": keep-alive\n\n");
}
bool EventStream::write(Sv payload, Opt<Sv> ev) {
    if (!start())
        return false;
    append(payload, ev);
    return batch_ == Batch::pending || flush();
}
void EventStream::append(Sv payload, Opt<Sv> ev) {
    const bool sse = fmt_ == Format::sse;
    const bool named = sse && ev && !ev->empty();
    const auto extra =
        (sse ? "data: \n\n"sv.size() : 1U) + (named ? "event: \n"sv.size() + ev->size() : 0U);
    buf_.reserve(buf_.size() + extra + payload.size());
    if (named)
        cat(buf_, "event: ", *ev, "\n");
    if (sse)
        cat(buf_, "data: ", payload, "\n\n");
    else
        cat(buf_, payload, "\n");
}
bool EventStream::begin_batch() {
    if (batch_ != Batch::ready)
        return false;
    batch_ = Batch::pending;
    return true;
}
bool EventStream::flush() {
    if (batch_ == Batch::discarded || conn_->wire_ == Wire::failed)
        return false;
    batch_ = Batch::ready;
    if (buf_.empty())
        return true;
    const bool ok = send(buf_);
    buf_.clear();
    return ok;
}
void EventStream::cancel_batch() noexcept {
    batch_ = Batch::discarded;
    buf_.clear();
    conn_->record_response(0, true);
}
bool EventStream::wave(int op) {
    if (op > 0)
        return begin_batch();
    if (op == 0)
        return flush();
    cancel_batch();
    return true;
}
bool EventStream::end() {
    if (!started() || batch_ != Batch::ready)
        return false;
    if (conn_->wire_ != Wire::streaming)
        return conn_->wire_ == Wire::complete;
    return finish_wire();
}
bool EventStream::end_error(std::initializer_list<Event> events) {
    if (events.size() == 0 || !open())
        return false;
    cancel_batch();
    for (const auto& event : events)
        append(event.payload, event.name);
    return send(buf_) && finish_wire();
}
bool EventStream::finish_wire() {
    if (disconnected(*conn_) || !finish_chunks(conn_->fd_, trailers(*conn_), conn_->stop_))
        return fail_wire();
    conn_->wire_ = Wire::complete;
    return true;
}
std::function<bool(int)> wave_batch(EventStream& st, bool enabled) {
    return [&st, enabled](int op) { return !enabled || st.wave(op); };
}
ModelMedia vision_encode(const Tokenizer& m, const MediaPrompt& pr, const DecoderCallbacks& cb) {
    const MediaViews vs(pr.parts);
    SglangModelMediaV2* md = nullptr;
    SglangModelMediaViewV2 mview{};
    SglangErrorV1 err{};
    const std::function<bool()>* fn = &cb.is_cancelled;
    const auto is_canc = [](void* ctx) noexcept -> int {
        try {
            const auto* f = *static_cast<const std::function<bool()>**>(ctx);
            return *f && (*f)() ? 1 : 0;
        } catch (...) {
            return 1;
        }
    };
    const int st = m.api().media_encode(m.context(), vs.parts().data(), vs.parts().size(), is_canc,
                                        static_cast<void*>(&fn), &md, &mview, &err);
    auto r = md != nullptr ? std::make_shared<OwnedModelMedia>(&m.api(), md, mview) : ModelMedia{};
    if (st == SGLANG_MODEL_V2_CANCELLED)
        return {};
    model_status(st, err);
    if (!r)
        throw Run("Model returned no encoded media receipt");
    return r;
}
Dres vision_generate(const Tokenizer& m, Bsvc& svc, int slot, const MediaPrompt& pr,
                     const Vec<int>& exp, const Dopt& opt, const DecoderCallbacks& cb,
                     const ModelConstraint& con, int dp) {
    Dres canc{};
    canc.finish_reason = DecoderFinishReason::cancelled;
    if (opt.max_new_tokens == 0)
        return cb.is_cancelled && cb.is_cancelled() ? canc : Dres{};
    const auto md = vision_encode(m, pr, cb);
    const auto& ids = m.profile().tool_call_parser == "deepseek_v41" ? exp : pr.template_ids;
    return md ? svc.generate(slot, ids, opt, cb, dp, con, md, pr.expanded_tokens) : canc;
}
}
