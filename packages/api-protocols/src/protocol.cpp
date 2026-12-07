#include "sglang/api_tokenization.h"
#include "sglang/model_batch_api.h"
#include "sglang/server/endpoints.h"
#include "sglang/service_control.h"
#include <array>
#include <cerrno>
#include <charconv>
#include <ctime>
#include <poll.h>
#include <random>
#include <sys/socket.h>
#include <unistd.h>

namespace sglang::server {
namespace {
using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;
using namespace std::string_view_literals;
constexpr auto kEvSse = "text/event-stream; charset=utf-8", kJson = "application/json",
               kNdj = "application/x-ndjson",
               kNoTok = "API tokenization capability must use the serving model instance";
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
bool wait_out(const Socket& s) {
    const auto dl = Clock::now() + 5s;
    for (;;) {
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(dl - Clock::now());
        if (stopped(s) || ms.count() <= 0)
            return false;
        pollfd p(s.fd_, POLLOUT, 0);
        const int r = ::poll(&p, 1, static_cast<int>(std::min<I64>(ms.count(), 100)));
        if (r > 0) {
            const auto ev = static_cast<unsigned>(p.revents);
            return (ev & static_cast<unsigned>(POLLOUT)) != 0U && (ev & kTerm) == 0U;
        }
        if (r < 0 && errno != EINTR)
            return false;
    }
}
bool send_all(const Socket& s, Sv b, bool sd = false) {
    while (!b.empty() && (!stopped(s) || sd))
        if (const auto n = ::send(s.fd_, b.data(), b.size(), MSG_NOSIGNAL); n > 0)
            b.remove_prefix(static_cast<Sz>(n));
        else if (n == 0 || (errno != EINTR && (errno != EAGAIN || !wait_out(s))))
            return false;
    return b.empty();
}
bool write_resp(const Socket& s, Sv st, Sv ct, Sv body, Sv extra = "", bool head = false) {
    Str h;
    cat(h, "HTTP/1.1 ", st, "\r\n", ct.empty() ? "" : "Content-Type: ", ct,
        ct.empty() ? "" : "\r\n", "Content-Length: ", std::to_string(body.size()), "\r\n", extra,
        "Connection: close\r\n\r\n", head ? Sv{} : body);
    const bool ok = send_all(s, h, st == kUnavail);
    return s.record_response(snum(st), !ok), ok;
}
void wframe_err(const Socket& c, const SglangHttpRequestV1& in, const NGen* d, Sv st, Sv msg) {
    const auto p = matchable_route_path(view(in.path));
    const auto tok = tokenization_route(p, view(in.method) == "POST");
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
struct Args {
    int port = 30000;
    bool enable_response_store = false;
    Str launch_command;
};
Args parse_args(const SglangPluginArgsV1& args, bool rec) {
    constexpr Sv kFl = "--trace-batches --enable-response-store --eager --batch-cuda-graphs";
    constexpr Sv kVal =
        "--sampling-defaults --reasoning-parser --tool-call-parser --device --port --max-active "
        "--max-num-batched-tokens --prefix-cache-entries --prefix-gqa-pages --prefix-gdn-slots "
        "--mtp-steps --mtp-k --tp --gpu-memory-utilization --dp --ep --dep-mtp-steps "
        "--dep-max-active --dep-max-waiting --dep-max-target-rows --dep-cache-pages "
        "--dep-prefix-rewind --checkpoint --http-max-body-bytes";
    Args out;
    for (int i = 0; rec && args.argv != nullptr && i < args.argc; ++i)
        cat(out.launch_command, i > 0 ? " " : "", args.argv[i]);
    for (int i = 1; i < args.argc; ++i) {
        const Sv a(args.argv[i]);
        const auto eq = a.find('=');
        const auto k = eq == Sv::npos ? a : a.substr(0, eq);
        if (has_w(kFl, a)) {
            out.enable_response_store |= a == "--enable-response-store";
        } else {
            chk(has_w(kVal, k), "Unknown option: " + Str(a)),
                chk(eq != Sv::npos || i + 1 < args.argc, "Missing value for " + Str(k));
            const Sv v = eq == Sv::npos ? Sv(args.argv[++i]) : a.substr(eq + 1);
            if (k == "--port") {
                int p = 0;
                const auto [e, ec] = std::from_chars(v.data(), v.data() + v.size(), p);
                chk(ec == std::errc{} && e == v.data() + v.size() && p > 0 && p <= 65535,
                    "Expected --port in 1..65535"),
                    out.port = p;
            }
        }
    }
    return out;
}
constexpr auto opt_s = [](bool c, SglangStringV1 v) { return c ? JVal(view(v)) : JVal(nullptr); };
constexpr auto m_err = [](const SglangErrorV1& e) {
    return e.message[0] != '\0' ? e.message : "Model call failed";
};
Str model_info(const Tokenizer& tok) {
    const auto& p = tok.profile();
    const auto cp = view(p.checkpoint);
    const bool re = tok.text_chat_reasoning().value_or(p.reasoning_enabled != 0);
    return jk("model_path", cp, "served_model_name", view(p.served_name), "tokenizer_path", cp,
              "is_generation", true, "preferred_sampling_params", nullptr, "weight_version",
              view(p.weight_version), "load_format", view(p.load_format), "reasoning_parser",
              opt_s(re, p.reasoning_parser), "tool_call_parser",
              opt_s(p.tool_calls_enabled != 0, p.tool_call_parser), "disaggregation_mode", "null",
              "has_image_understanding", p.has_image_understanding != 0, "has_audio_understanding",
              p.has_audio_understanding != 0, "model_type", view(p.model_type), "architectures",
              R("[" + qstr(view(p.architecture)) + "]"));
}
Str server_info(const Args& a, double up, const Bsvc& svc, const SglangModelBatchV1* mapi,
                void* mctx, const Tokenizer& tok) {
    const auto& p = tok.profile();
    const auto& c = svc.config();
    const auto dep = c.dp_size > 1 ? svc.metrics().dep : kNo;
    SglangModelBackendV1 b{};
    SglangErrorV1 e{};
    if (mapi->backend(mctx, &b, &e) != 0)
        throw Run(m_err(e));
    const bool de = c.mtp_steps != 0;
    const bool hd = dep.has_value();
    const bool re = tok.text_chat_reasoning().value_or(p.reasoning_enabled != 0);
    const auto dm = dep.value_or(SglangSchedulerDepMetricsV1{});
    const auto cp = view(p.checkpoint);
    Vec<Str> pools;
    Vec<Str> ist;
    for (int r = 0, n = hd ? dm.rank_count : b.tp_size; r < n; ++r) {
        SglangModelDeviceV1 d{};
        if (const int st = mapi->device(mctx, r, &d, &e); st == 0)
            pools.push_back(jk("device", d.ordinal, "capacity_bytes", d.capacity_bytes,
                               "budget_bytes", d.budget_bytes, "cache_bytes", d.cache_bytes,
                               "available_bytes", d.available_bytes, "cache_available_bytes",
                               d.cache_available_bytes));
        else if (st != SGLANG_MODEL_INVALID)
            throw Run(m_err(e));
    }
    const auto st = svc.runtime_state();
    for (int r = 0, n = hd ? dm.rank_count : 1; r < n; ++r)
        ist.push_back(jk("dp_rank", r, "world_size", n, "effective_max_running_requests_per_dp",
                         hd ? dm.max_active_per_rank : c.max_active, "ready", st.ready,
                         "num_running_reqs", hd ? dm.ranks[r].active : st.running_requests,
                         "generation_tokens_total", j_if(!hd, st.generation_tokens),
                         "num_waiting_reqs", j_if(hd, dm.ranks[r].waiting), "resident_pages",
                         j_if(hd, dm.ranks[r].resident_pages)));
    Str seed = "null";
    if (de)
        seed = b.tensor_core_prefill == 0 || b.draft_wmma_seed_fc == 0
                   ? jk("preferred", "simt_bf16_fp32")
                   : jk("preferred", "tma_tcgen05_bf16_fp32", "fallback", "wmma_bf16_fp32",
                        "outside_shape_limits", "simt_bf16_fp32", "min_prompt_tokens",
                        b.draft_seed_min_prompt_tokens, "min_rows", b.draft_seed_min_rows,
                        "max_rows", b.draft_seed_max_rows);
    const auto J = [](bool ok, auto v) { return j_if(ok, v); };
    return jk("frontend", "cpp", "version", nullptr, "supports_inline_system",
              p.supports_inline_system != 0, "enable_multimodal", p.has_image_understanding != 0,
              "host", "127.0.0.1", "dp_size", c.dp_size, "tp_size", c.tp_size, "pp_size", c.pp_size,
              "launch_command", a.launch_command, "model_path", cp, "tokenizer_path", cp,
              "served_model_name", view(p.served_name), "port", a.port, "device", b.device,
              "tensor_parallel", b.tp_size, "gpu_memory_utilization",
              R(std::to_string(b.gpu_memory_utilization)), "prefix_gqa_pages", c.prefix_gqa_pages,
              "prefix_gdn_slots", c.prefix_gdn_slots, "resident_prefix_cache",
              c.prefix_cache_enabled != 0, "device_memory_pools", R(join_raw(pools)),
              "max_running_requests", c.max_active, "max_num_batched_tokens",
              c.max_num_batched_tokens, "mtp_steps", c.mtp_steps, "mtp_int8_head",
              b.has_int8_draft_head != 0, "mtp_online_gqa",
              b.draft_online_attention != 0 && de && c.max_active >= 2,
              "certified_int8_verify_head", b.has_certified_vocab != 0, "prefix_cache_entries", 0,
              "fp8_prefill", b.tensor_core_prefill != 0 ? "tensor-core" : "exact", "target_gqa",
              b.grouped_target_attention != 0 ? "grouped-split" : "exact", "paired_prefill",
              b.paired_prefill != 0 && c.max_active >= 2 &&
                  c.max_num_batched_tokens >= b.paired_prefill_threshold,
              "sampling_defaults", p.use_model_sampling_defaults != 0 ? "model" : "openai",
              "reasoning_parser", opt_s(re, p.reasoning_parser), "tool_call_parser",
              opt_s(p.tool_calls_enabled != 0, p.tool_call_parser), "eager", c.eager != 0,
              "trace_batches", c.trace_batches != 0, "batch_cuda_graphs", c.eager == 0,
              "startup_time", R(jk("server_e2e", R(std::to_string(up)))), "ep_size",
              J(hd, dm.rank_count), "dep_prefix_rewind_rows", J(hd, dm.rewind_rows),
              "dep_page_tokens", J(hd, dm.page_tokens), "dep_page_bytes", J(hd, dm.page_bytes),
              "dep_cache_pages_per_rank", J(hd, dm.page_capacity_per_rank),
              "dep_max_target_rows_per_rank", J(hd, dm.max_target_rows_per_rank),
              "dep_max_waiting_per_rank", J(hd, dm.max_waiting_per_rank), "internal_states",
              R(join_raw(ist)), "mtp_seed_fc", J(!hd, R(seed)));
}
constexpr char kUsage[] =
    "sglang-server options: [--checkpoint PATH] [--device ORDINAL] [--max-active N] [--mtp-steps "
    "N] [--eager] [--tp N]\n                       [--max-num-batched-tokens N] "
    "[--trace-batches]\n                       [--gpu-memory-utilization FRACTION]\n"
    "                       [--prefix-gqa-pages N] [--prefix-gdn-slots N]\n"
    "                       [--prefix-cache-entries 0]\n                       [--reasoning-parser "
    "qwen3|none]\n                       [--tool-call-parser qwen3_coder]\n"
    "                       [--enable-response-store]\n                       "
    "[--http-max-body-bytes=N]\nDeepSeek V4.1 Flash: [--tp 1 --dp 4 --ep 4] [--dep-mtp-steps "
    "0|5]\n                     [--dep-max-active N] [--dep-max-waiting N]\n                     "
    "[--dep-max-target-rows N] [--dep-cache-pages N]\n                     [--dep-prefix-rewind "
    "N]\n                     [--reasoning-parser deepseek_v41]\n                     "
    "[--tool-call-parser deepseek_v41]\nWaiting completions: up to --max-active. Full queue "
    "returns HTTP 503.\nTarget rows per step: 32768 by default, range 1-32768.\nMTP steps: 4 by "
    "default, range 0-4. --mtp-k is an alias.\nTensor parallel: 1 by default. --tp 2 shards the "
    "model across\nthe device and its successor.\nEligible greedy output logprobs use the "
    "configured MTP depth.\nBatch graphs: enabled by default for eligible decode steps.\nModel "
    "sampling defaults: --sampling-defaults model|openai (default openai).\n";
struct Server {
    const Args args;
    const CompletionTokenizer tok;
    const SglangApiTokenizationV1* tapi;
    const SglangModelBatchV1* mapi;
    const SglangServiceControlV1* ctrl;
    void *tctx, *mctx, *cctx;
    BatchService svc;
    const double up;
    std::shared_ptr<NativeGenerate> ng;
    std::shared_ptr<ResponseStore> rs;
    std::shared_ptr<ServingConnections> conns;
    U64 reg = 0;
    Server(Args a, const std::array<SglangCapabilityV1, 5>& cap, const void* mi,
           Clock::time_point t0)
        : args(std::move(a)), tok(cap[0]),
          tapi(static_cast<const SglangApiTokenizationV1*>(cap[4].api)),
          mapi(static_cast<const SglangModelBatchV1*>(cap[1].api)),
          ctrl(static_cast<const SglangServiceControlV1*>(cap[3].api)), tctx(cap[4].context),
          mctx(cap[1].context), cctx(cap[3].context), svc(cap[2], mi),
          up(std::chrono::duration<double>(Clock::now() - t0).count()),
          ng(make_native_generate(svc, tok)), rs(make_response_store(args.enable_response_store)) {
        req(tapi != nullptr && tapi->struct_size >= sizeof(*tapi) &&
                tapi->model_instance != nullptr && tapi->respond != nullptr && tctx != nullptr,
            "Invalid API tokenization capability"),
            req(mi == nullptr || tapi->model_instance(tctx) == mi, kNoTok),
            req(ctrl != nullptr && ctrl->struct_size >= sizeof(*ctrl) &&
                    ctrl->add_hooks != nullptr && ctrl->remove_hooks != nullptr,
                "Invalid service control capability");
        const auto& cfg = svc.config();
        conns = make_serving_connections(ServingConfig(
            &svc, &tok, ng.get(), rs.get(), cfg.max_active, cfg.prefix_cache_enabled != 0,
            jk("max_active", cfg.max_active, "max_num_batched_tokens", cfg.max_num_batched_tokens),
            model_info(tok.get()), Str(view(tok.get().profile().accelerator)),
            [this](const Socket& c, TokenizationRoute r, Sv b) {
                struct W {
                    const Socket* c;
                    TokenizationRoute r;
                    std::exception_ptr err;
                } w(&c, r, {});
                const auto cb = [](void* ctx, const SglangTokenizationResponseV1* res) noexcept {
                    auto& t = *static_cast<W*>(ctx);
                    try {
                        const auto st = view(res->status);
                        const auto ty = view(res->error_type);
                        if (ty.empty())
                            wjson(*t.c, st, view(res->json));
                        else if (t.r == TokenizationRoute::anthropic_count)
                            want(*t.c, st, ty, view(res->error_message));
                        else
                            wtok(*t.c, {st, ty, view(res->error_message)});
                        return 0;
                    } catch (...) {
                        return t.err = std::current_exception(), 1;
                    }
                };
                if (tapi->respond(tctx, static_cast<std::int32_t>(r), bytes(b), cb, &w) != 0) {
                    if (w.err)
                        std::rethrow_exception(w.err);
                    throw Run("API tokenization response could not be written");
                }
            },
            [this] { return server_info(args, up, svc, mapi, mctx, tok.get()); }));
    }
};
template <class Fn> int guard(SglangErrorV1* e, const char* fb, const Fn& fn) noexcept {
    const auto set = [&](Sv m) noexcept {
        const auto n = std::min(m.size(), sizeof(e->message) - 1);
        std::copy_n(m.begin(), n, e->message), e->message[n] = '\0';
    };
    try {
        return fn();
    } catch (const std::exception& x) {
        return set(x.what()), 1;
    } catch (...) {
        return set(fb), 1;
    }
}
int vhdr(void* x, const SglangHttpRequestV1* in) noexcept {
    const auto& s = *static_cast<Server*>(x);
    try {
        const auto m = view(in->method);
        const auto p = matchable_route_path(view(in->path));
        const auto tok = tokenization_route(p, m == "POST");
        const Opt<Sz> len = in->content_length_present != 0 ? Opt<Sz>{in->content_length} : kNo;
        const Opt<Sv> ct = in->content_type_present != 0 ? Opt<Sv>{view(in->content_type)} : kNo;
        try {
            if ((m == "POST" && p == "/v1/completions") ||
                (p == "/generate" && (m == "POST" || m == "PUT")))
                chk(len.has_value(), "411 Length Required", "Expected Content-Length"),
                    chk(ct && low_eq(*ct, kJson), "415 Unsupported Media Type",
                        "Expected application/json");
            if ((tok != TokenizationRoute::none || (m == "POST" && p == "/v1/score")) &&
                (!ct || !low_eq(ct->substr(0, ct->find(';')), kJson)))
                bad(tok == TokenizationRoute::anthropic_count
                        ? "header.content-type: Unsupported Media Type: Only 'application/json' is "
                          "allowed"
                        : "Unsupported Media Type: Only 'application/json' is allowed");
            if (m == "POST" && has_w("/separate_reasoning /parse_function_call", p) &&
                len.value_or(0) != 0 && (!ct || !json_mt(*ct)))
                bad("Input should be a valid dictionary");
            return 1;
        } catch (const HttpError& e) {
            wframe_err(Socket(in->socket_fd, in->receipt, serving_cancelled(*s.conns)), *in,
                       s.ng.get(), e.status, e.what());
        }
    } catch (...) {
        in->receipt.record_response(in->receipt.context, 500, 1);
    }
    return 0;
}
void sdown(void* x) noexcept {
    try {
        serving_ctl(*static_cast<Server*>(x)->conns, 0);
    } catch (...) {
        std::terminate();
    }
}
void ferr(void* x, const SglangHttpRequestV1* in, const char* st, const char* msg) noexcept {
    const auto& s = *static_cast<Server*>(x);
    const Socket c(in->socket_fd, in->receipt, serving_cancelled(*s.conns));
    try {
        wframe_err(c, *in, s.ng.get(), st, msg);
    } catch (...) {
        c.record_response(500, true);
    }
}
constexpr SglangServiceHooksV1 kHooks(
    sizeof(SglangServiceHooksV1), nullptr,
    [](void* x, int sd) noexcept {
        if (sd != 0)
            sdown(x);
    },
    [](void* x, SglangErrorV1* e) noexcept {
        return guard(e, "Unknown protocol quiesce error", [&] {
            const auto& s = *static_cast<Server*>(x);
            return serving_ctl(*s.conns, 1), s.svc.quiesce(), 0;
        });
    },
    nullptr);
constexpr SglangCapabilitySpecV1 kCaps(SGLANG_HTTP_CAPABILITY, SGLANG_HTTP_VERSION);
constexpr std::array<SglangDependencyV1, 5> kDeps{
    SglangDependencyV1(SGLANG_MODEL_CAPABILITY, "^1.0.0"),
    SglangDependencyV1(SGLANG_MODEL_BATCH_CAPABILITY, "^2.0.0"),
    SglangDependencyV1(SGLANG_GENERATION_SCHEDULER_CAPABILITY, "^2.0.0"),
    SglangDependencyV1(SGLANG_SERVICE_CONTROL_CAPABILITY, "^1.0.0"),
    SglangDependencyV1(SGLANG_API_TOKENIZATION_CAPABILITY, "^1.0.0"),
};
int start(const SglangHostV1* host, const SglangPluginArgsV1* args, void** inst,
          SglangErrorV1* err) noexcept {
    *inst = nullptr;
    return guard(err, "Unknown protocol activation error", [&] {
        const auto t0 = Clock::now();
        std::array<SglangCapabilityV1, 5> cap{};
        for (Sz i = 0; i < 5; ++i)
            if (host->resolve(host->context, kDeps[i].name, &cap[i], err) != 0)
                return 1;
        const auto* m = static_cast<const SglangModelV1*>(cap[0].api);
        const auto* mb = static_cast<const SglangModelBatchV1*>(cap[1].api);
        chk(m != nullptr && m->struct_size >= sizeof(*m) && m->instance_identity != nullptr &&
                cap[0].context != nullptr && mb != nullptr && mb->struct_size >= sizeof(*mb) &&
                mb->instance_identity != nullptr && cap[1].context != nullptr,
            "Invalid model capabilities");
        const void* mi = m->instance_identity(cap[0].context);
        req(mi != nullptr && mi == mb->instance_identity(cap[1].context),
            "Model capabilities must belong to the same model instance");
        auto cand = std::make_unique<Server>(parse_args(*args, true), cap, mi, t0);
        const auto cl = [](void* x, SglangErrorV1* e) noexcept {
            const auto* s = static_cast<Server*>(x);
            if (s->reg != 0 && s->ctrl->remove_hooks(s->cctx, s->reg, e) != 0)
                return 1;
            return delete s, 0;
        };
        if (host->track_cleanup(host->context, cl, cand.get(), err) != 0)
            return 1;
        auto* s = cand.release();
        if (s->ctrl->add_hooks(s->cctx, &kHooks, s, &s->reg, err) != 0)
            return 1;
        return *inst = s, 0;
    });
}
constexpr SglangHttpV1 kHttp(
    sizeof(SglangHttpV1), vhdr,
    [](void* x, const SglangHttpRequestV1* in) noexcept {
        auto& conns = *static_cast<Server*>(x)->conns;
        Socket c(in->socket_fd, in->receipt, serving_cancelled(conns));
        try {
            HttpRequest r(Str(view(in->method)), Str(view(in->path)), Str(view(in->body)),
                          Str(view(in->host)), Str(view(in->query)));
            if (in->content_type_present != 0) {
                const auto ct = view(in->content_type);
                r.body_is_json = json_mt(ct),
                r.body_is_application_json = low_eq(ct.substr(0, ct.find(';')), kJson);
            }
            serving_dispatch(conns, c, std::move(r));
        } catch (...) {
            c.record_response(500, true);
        }
    },
    [](void* x) noexcept {
        try {
            const auto& s = *static_cast<Server*>(x);
            return static_cast<int>(!serving_cancelled(*s.conns).load() && s.svc.ready());
        } catch (...) {
            return 0;
        }
    },
    [](void* x) noexcept { return static_cast<Server*>(x)->svc.config().max_active + 1; }, sdown,
    nullptr, ferr);
constexpr SglangPluginV1 kPlugin(
    SGLANG_PLUGIN_ABI_V1, sizeof(SglangPluginV1), "api-protocols", "2.0.0", &kCaps, 1, kDeps.data(),
    kDeps.size(), start,
    [](void* inst, SglangErrorV1* err) noexcept {
        return inst == nullptr ? 0 : guard(err, "Unknown protocol shutdown error", [&] {
            return serving_ctl(*static_cast<Server*>(inst)->conns, 2), 0;
        });
    },
    [](void* inst, const char* name, SglangCapabilityV1* cap, SglangErrorV1* err) noexcept {
        if (inst != nullptr && name != nullptr && Sv(name) == SGLANG_HTTP_CAPABILITY)
            return *cap = SglangCapabilityV1(&kHttp, static_cast<Server*>(inst)), 0;
        return std::copy_n("Unknown protocol capability", 28, err->message), 1;
    },
    [](const SglangPluginArgsV1* a, SglangErrorV1* e) noexcept {
        return guard(e, "Unknown protocol argument error",
                     [&] { return (void)parse_args(*a, false), 0; });
    },
    kUsage);
constexpr auto es_send = [](EventStream& e, Sv b) {
    const bool ok = send_all(*e.conn_, b);
    return ok ? (void)(e.last_ = Clock::now()) : e.conn_->record_response(200, true), ok;
};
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
Socket::Socket(int fd, SglangHttpReceiptV1 r, const std::atomic<bool>& s)
    : fd_(fd), receipt_(r), stop_(&s) {
}
Socket::~Socket() {
    if (receipt_.release != nullptr) {
        if (status_ != 0 || failed_)
            receipt_.record_response(receipt_.context, status_, static_cast<int>(failed_));
        receipt_.release(receipt_.context);
    } else if (fd_ >= 0) {
        ::close(fd_);
    }
}
Socket::Socket(Socket&& o) noexcept
    : fd_(std::exchange(o.fd_, -1)), receipt_(std::exchange(o.receipt_, {})), stop_(o.stop_),
      status_(o.status_), failed_(o.failed_) {
}
void Socket::record_response(int s, bool f) const {
    status_ = s, failed_ = f;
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
    if (stopped(s))
        return true;
    pollfd p(s.fd_, POLLIN | POLLRDHUP, 0);
    if (::poll(&p, 1, 0) <= 0)
        return false;
    const auto ev = static_cast<unsigned>(p.revents);
    char ch = 0;
    return (ev & (kTerm | static_cast<unsigned>(POLLRDHUP))) != 0U ||
           ((ev & static_cast<unsigned>(POLLIN)) != 0U &&
            ::recv(s.fd_, &ch, 1, MSG_PEEK | MSG_DONTWAIT) == 0);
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
    if (last_ && !ended_)
        conn_->record_response(200, true);
}
bool EventStream::start() {
    if (last_)
        return true;
    Str h;
    cat(h, "HTTP/1.1 200 OK\r\nContent-Type: ", fmt_ == Format::sse ? kEvSse : kNdj,
        "\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
    const bool ok = send_all(*conn_, h);
    if (ok)
        last_ = Clock::now();
    return conn_->record_response(ok ? 200 : 499, !ok), ok;
}
bool EventStream::poll() {
    if (disconnected(*conn_))
        return conn_->record_response(last_ ? 200 : 499, true), false;
    return !last_ || fmt_ != Format::sse || Clock::now() - *last_ < 15s ||
           es_send(*this, ": keep-alive\n\n");
}
bool EventStream::write(Sv payload, Opt<Sv> ev) {
    if (!start())
        return false;
    Str f;
    if (fmt_ != Format::sse)
        cat(f, payload, "\n");
    else if (ev && !ev->empty())
        cat(f, "event: ", *ev, "\ndata: ", payload, "\n\n");
    else
        cat(f, "data: ", payload, "\n\n");
    return es_send(*this, f);
}
bool EventStream::end() {
    if (ended_ || !start())
        return ended_;
    return ended_ = fmt_ == Format::ndjson || es_send(*this, "data: [DONE]\n\n");
}
ModelMedia vision_encode(const Tokenizer& m, const MediaPrompt& pr, const DecoderCallbacks& cb) {
    const MediaViews vs(pr.parts);
    SglangModelMediaV1* md = nullptr;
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
    const int st = m.api().encode_media(m.context(), vs.parts().data(), vs.parts().size(), is_canc,
                                        static_cast<void*>(&fn), &md, &err);
    auto r = md != nullptr ? ModelMedia(md, m.api().media_release) : ModelMedia{};
    if (st == SGLANG_MODEL_CANCELLED)
        return {};
    model_status(st, err);
    if (!r)
        throw Run("Model returned no encoded media receipt");
    return r;
}
Dres vision_generate(const Tokenizer& m, const Bsvc& svc, int slot, const MediaPrompt& pr,
                     const Vec<int>& exp, const Dopt& opt, const DecoderCallbacks& cb,
                     const ModelConstraint& con, int dp) {
    Dres canc{};
    canc.finish_reason = DecoderFinishReason::cancelled;
    if (opt.max_new_tokens == 0)
        return cb.is_cancelled && cb.is_cancelled() ? canc : Dres{};
    const auto md = vision_encode(m, pr, cb);
    const auto& ids = view(m.profile().tool_call_parser) == "deepseek_v41" ? exp : pr.template_ids;
    return md ? svc.generate(slot, ids, opt, cb, md, pr.expanded_tokens, nullptr, con, {}, dp)
              : canc;
}
}
extern "C" const SglangPluginV1* sglang_plugin_v1() {
    return &sglang::server::kPlugin;
}
