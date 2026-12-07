#include "sglang/model_deepseek_v41/runtime.h"
#include "sglang/api_protocols/detail/deepseek_v41_media.h"
#include "sglang/json.h"
#include "sglang/ops/deepseek_v41_api.h"
#include "sglang/server/deepseek_v41_protocol.h"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <type_traits>
#include <utility>
struct SglangModelBatchSessionV1 {
    SglangModelBatchSessionV1(sglang::deepseek_v41::Runtime& o, const SglangModelDepOptionsV1& opt)
        : runtime(o), session(o, opt) {
    }
    sglang::deepseek_v41::Runtime& runtime;
    sglang::deepseek_v41::Session session;
};
namespace sglang::deepseek_v41 {
namespace {
using Sess = SglangModelBatchSessionV1;
using Err = SglangErrorV1;
using Str = SglangStringV1;
using TokSink = SglangModelTokenSinkV1;
using ByteSink = SglangModelByteSinkV1;
using Req = SglangModelRequestV1;
auto& rt_of(void* p) noexcept {
    return *static_cast<Runtime*>(p);
}
std::string_view view(Str v) noexcept {
    return v.size == 0 ? std::string_view{} : std::string_view(v.data, v.size);
}
int deliver(int r, Err* e) noexcept {
    return r == 0 ? SGLANG_MODEL_OK
                  : set_model_error(e, SGLANG_MODEL_ERROR, "DeepSeek output consumer failed");
}
template <class T> T numeric(std::string_view text) {
    T r{};
    const auto p = std::from_chars(text.data(), text.data() + text.size(), r);
    if (p.ec != std::errc{} || p.ptr != text.data() + text.size())
        throw std::invalid_argument("Invalid DeepSeek numeric option: " + std::string(text));
    return r;
}
template <class F> int guarded(Err* err, F&& fn) noexcept {
    try {
        return std::forward<F>(fn)();
    } catch (...) {
        return exception_status(err);
    }
}
template <class F> int guard_ok(Err* err, F&& fn) noexcept {
    return guarded(err, [&] {
        std::forward<F>(fn)();
        return SGLANG_MODEL_OK;
    });
}
void apply_setting(std::string_view k, Settings& s, std::string_view v) {
    if (k == "--checkpoint") {
        if (v.empty())
            throw std::invalid_argument("Empty DeepSeek checkpoint path");
        s.checkpoint = v;
    } else if (k == "--device") {
        s.device = numeric<int>(v);
        if (s.device < 0)
            throw std::invalid_argument("Expected a nonnegative CUDA device ordinal");
    } else if (k == "--tp" || k == "--dp" || k == "--ep") {
        if (numeric<int>(v) != (k == "--tp" ? 1 : dep_ranks))
            throw std::invalid_argument("DeepSeek-V4.1-Flash requires TP1, DP4 and EP4");
    } else if (k == "--mtp-steps" || k == "--mtp-k" || k == "--dep-mtp-steps") {
        s.draft_steps = numeric<int>(v);
        if (s.draft_steps != 0 && s.draft_steps != 5)
            throw std::invalid_argument("DeepSeek DSpark steps must be 0 or 5");
    } else if (k == "--gpu-memory-utilization") {
        s.utilization = numeric<double>(v);
        if (s.utilization <= 0 || s.utilization > 1 || !std::isfinite(s.utilization))
            throw std::invalid_argument("Expected --gpu-memory-utilization in (0, 1]");
    } else if (k == "--sampling-defaults") {
        if (v != "model" && v != "openai")
            throw std::invalid_argument("Expected --sampling-defaults model or openai");
        s.model_sampling = v == "model";
    } else if (v != "deepseek_v41") {
        throw std::invalid_argument("Expected deepseek_v41 for " + std::string(k));
    }
}
bool known_key(std::string_view k) noexcept {
    return k == "--checkpoint" || k == "--device" || k == "--tp" || k == "--dp" || k == "--ep" ||
           k == "--mtp-steps" || k == "--mtp-k" || k == "--dep-mtp-steps" ||
           k == "--gpu-memory-utilization" || k == "--sampling-defaults" ||
           k == "--reasoning-parser" || k == "--tool-call-parser";
}
Settings read_settings(const SglangPluginArgsV1& args) {
    Settings s;
    for (int i = 1; i < args.argc; ++i) {
        const std::string_view k(args.argv[i]);
        if (!known_key(k))
            continue;
        if (++i == args.argc)
            throw std::invalid_argument("Missing value for " + std::string(k));
        apply_setting(k, s, args.argv[i]);
    }
    return s;
}
const SglangDepV1& transport_api(SglangCapabilityV1 transport) {
    const auto* api = static_cast<const SglangDepV1*>(transport.api);
    if (api == nullptr || api->struct_size < sizeof(*api) || api->place == nullptr ||
        api->create == nullptr || api->exchange == nullptr || api->quiesce == nullptr ||
        api->destroy == nullptr)
        throw std::invalid_argument("Incompatible DeepSeek DEP transport capability");
    return *api;
}
std::array<int, dep_ranks> placement(const SglangDepV1& dep, void* ctx, int primary) {
    std::array<int, dep_ranks> devs{};
    Err err{};
    if (dep.place(ctx, primary, devs.data(), &err) != 0)
        throw std::runtime_error(err.message);
    enable_mega_moe_peers(devs);
    return devs;
}
std::string read_gen_defaults(const std::filesystem::path& checkpoint) {
    const auto path = checkpoint / "generation_config.json";
    if (!std::filesystem::exists(path))
        return "{}";
    std::ifstream in(path);
    if (!in)
        throw std::runtime_error("Cannot read " + path.string());
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}
int send_tokens(TokSink sink, void* out, std::span<const TokenId> toks, Err* err) {
    return deliver(sink(out, {reinterpret_cast<const int32_t*>(toks.data()), toks.size()}), err);
}
int rt_encode(void* p, Str t, size_t l, int32_t sp, TokSink s, void* o, Err* e) {
    return guarded(
        e, [&] { return send_tokens(s, o, rt_of(p).tokenizer.encode(view(t), l, sp != 0), e); });
}
int rt_piece(void* p, int32_t tk, int32_t sk, Str* o, Err* e) {
    return guard_ok(e, [&] { *o = bytes(rt_of(p).tokenizer.piece(tk, sk != 0)); });
}
int rt_compile(void* p, int32_t kind, Str src, SglangModelConstraintV1** out, Err* err) {
    return guard_ok(err, [&] {
        const auto& tok = rt_of(p).tokenizer;
        std::shared_ptr<const TokenConstraint> c;
        if (kind == SGLANG_MODEL_EBNF)
            c = TokenConstraint::compile(tok, view(src));
        else if (kind == SGLANG_MODEL_REGEX)
            c = TokenConstraint::compile_regex(tok, view(src));
        else if (kind == SGLANG_MODEL_JSON_SCHEMA)
            c = TokenConstraint::compile_json_schema(tok, json::parse(view(src)));
        else
            throw std::invalid_argument("Invalid DeepSeek output constraint kind");
        *out = &(new NativeConstraint(std::move(c)))->handle;
    });
}
int device_info(void* ctx, int32_t rank, SglangModelDeviceV1* out, Err* err) {
    return guard_ok(err, [&] {
        if (rank < 0 || rank >= dep_ranks)
            throw std::invalid_argument("Invalid DeepSeek model device rank");
        auto& rt = rt_of(ctx);
        const std::scoped_lock lock(rt.session_mutex);
        const int ord = rt.devices[rank];
        const DeviceGuard guard(ord);
        cudaDeviceProp props{};
        check_cuda(cudaGetDeviceProperties(&props, ord));
        size_t fb = 0;
        size_t cap = 0;
        check_cuda(cudaMemGetInfo(&fb, &cap));
        const size_t budget = memory_budget(cap, rt.settings.utilization);
        size_t cache = 0;
        size_t avail = budget - std::min(cap - fb, budget);
        for (const auto* s : rt.sessions)
            cache += size_t{SGLANG_MODEL_DEP_PAGE_BYTES} * static_cast<size_t>(s->page_capacity()),
                avail += s->workspace_available(rank);
        *out = {ord, {}, cap, budget, cache, avail, 0};
        std::memcpy(out->uuid, props.uuid.bytes, sizeof(out->uuid));
    });
}
int create_planned(void* ctx, SglangModelDepOptionsV1* opt, Sess** out, Err* err) {
    *out = nullptr;
    return guard_ok(err, [&] {
        auto& rt = rt_of(ctx);
        const std::scoped_lock lock(rt.session_mutex);
        auto s = std::make_unique<Sess>(rt, *opt);
        rt.sessions.push_back(&s->session);
        opt->page_capacity = s->session.page_capacity();
        *out = s.release();
    });
}
int rt_admit_rank(Sess* s, int32_t r, int32_t l, const Req* q, int32_t h, int32_t rp, Err* e) {
    return guard_ok(e, [&] { s->session.admit(r, l, *q, h, rp); });
}
int rt_cancel_rank(Sess* s, int32_t r, int32_t l, Err* e) {
    return guard_ok(e, [&] { s->session.cancel(r, l); });
}
int rt_admit_media_rank(Sess* s, int32_t r, int32_t l, const Req* q, int32_t h, int32_t rp,
                        const SglangModelDepMediaReplayV1* m, Err* e) {
    return guard_ok(e, [&] { s->session.admit(r, l, *q, h, rp, m); });
}
SglangModelV1 make_serving_api() noexcept {
    SglangModelV1 t{};
    t.struct_size = sizeof(SglangModelV1);
    t.profile = [](void* p) -> const SglangModelProfileV1* { return &rt_of(p).profile; };
    t.generation_config = [](void* p, ByteSink s, void* o, Err* e) {
        return guarded(e, [&] { return deliver(s(o, bytes(rt_of(p).generation_defaults)), e); });
    };
    t.encode = rt_encode, t.piece = rt_piece;
    t.matching_pieces = [](void* p, Str in, TokSink s, void* o, Err* e) {
        return guarded(e, [&] {
            std::vector<TokenId> toks;
            rt_of(p).tokenizer.matching_pieces(view(in), toks);
            return send_tokens(s, o, toks, e);
        });
    };
    t.normalize_chat = normalize_chat, t.is_chat_template_option = is_chat_template_option;
    t.select_chat_tools = select_chat_tools, t.render_chat = render_chat;
    t.prepare_output = prepare_output, t.parser_create = parser_create;
    t.parser_push = parser_push, t.parser_finish = parser_finish;
    t.parser_calls = parser_calls, t.parser_release = parser_release;
    t.separate_reasoning = separate_reasoning, t.parse_tool_calls = parse_tool_calls;
    t.compile_constraint = rt_compile;
    t.constraint_minimum_tokens = [](const SglangModelConstraintV1* c) {
        return static_cast<int32_t>(native_constraint(c).value->minimum_tokens());
    };
    t.constraint_budget_error = [](const SglangModelConstraintV1* c) {
        return bytes(native_constraint(c).value->budget_error());
    };
    t.constraint_release = [](SglangModelConstraintV1* c) {
        delete reinterpret_cast<NativeConstraint*>(c);
    };
    t.prepare_rgb = prepare_rgb, t.expand_media = expand_media, t.encode_media = encode_media;
    t.media_count = [](const SglangModelMediaV1* m) {
        return m != nullptr ? m->count(m) : size_t{0};
    };
    t.media_info = [](const SglangModelMediaV1* m, size_t i) {
        return m != nullptr ? m->info(m, i) : nullptr;
    };
    t.media_release = [](SglangModelMediaV1* m) {
        if (m != nullptr)
            m->release(m);
    };
    t.instance_identity = [](const void* p) noexcept { return p; };
    t.text_chat_reasoning = text_chat_reasoning;
    t.render_chat_with_retention = render_chat_with_retention;
    t.render_chat_with_literals = render_chat_with_literals;
    t.encode_excluding = [](void* p, Str txt, size_t lim, const SglangModelLiteralV1* lit,
                            size_t cnt, TokSink sink, void* out, Err* err) {
        return guarded(err, [&] {
            std::vector<std::pair<size_t, size_t>> ranges;
            ranges.reserve(cnt);
            for (const auto& r : std::span(lit, cnt))
                ranges.emplace_back(r.begin, r.end);
            return send_tokens(sink, out,
                               rt_of(p).tokenizer.encode_excluding(view(txt), lim, ranges), err);
        });
    };
    return t;
}
SglangModelDepBatchV1 make_batch_api() noexcept {
    SglangModelDepBatchV1 t{};
    auto& b = t.base;
    b.struct_size = sizeof(SglangModelDepBatchV1);
    b.backend = [](void* ctx, SglangModelBackendV1* out, Err* err) {
        const auto& rt = rt_of(ctx);
        *out = {};
        out->device = rt.devices.front(), out->tp_size = 1, out->dp_size = dep_ranks;
        out->pp_size = 1, out->gpu_memory_utilization = rt.settings.utilization;
        out->tensor_core_prefill = 1, out->grouped_target_attention = 1;
        out->startup_monotonic_ns = rt.startup;
        return set_model_error(err, SGLANG_MODEL_OK, {});
    };
    b.device = device_info;
    b.cache_identity = [](void* c, ByteSink s, void* o, Err* e) {
        return deliver(s(o, bytes(rt_of(c).checkpoint.identity())), e);
    };
    b.session_release = [](Sess* s) {
        if (s == nullptr)
            return;
        const std::scoped_lock lock(s->runtime.session_mutex);
        std::erase(s->runtime.sessions, &s->session);
        delete s;
    };
    b.request_device_allocation_bytes = [](const Sess* s, size_t* o, Err* e) {
        *o = s->session.device_bytes();
        return set_model_error(e, SGLANG_MODEL_OK, {});
    };
    b.release_retired_allocations = [](Sess* s, Err* e) {
        return guard_ok(e, [&] { s->session.quiesce(); });
    };
    b.available = [](const Sess* s) { return static_cast<int>(s->session.available()); };
    b.instance_identity = [](const void* p) noexcept { return p; };
    t.session_create_dep = [](void* ctx, const SglangModelDepOptionsV1* opt, Sess** out, Err* err) {
        if (opt->page_capacity <= 0) {
            *out = nullptr;
            return set_model_error(err, SGLANG_MODEL_INVALID, "Expected a positive DEP page count");
        }
        auto planned = *opt;
        return create_planned(ctx, &planned, out, err);
    };
    t.admit_rank = rt_admit_rank, t.cancel_rank = rt_cancel_rank;
    t.advance_wave = [](Sess* s, uint64_t id, const SglangModelDepRankPlanV1* pl, size_t cnt,
                        SglangModelDepStepSinkV1 sk, void* o, Err* e) {
        return guarded(e, [&] { return s->session.advance(id, {pl, cnt}, sk, o, e); });
    };
    t.capabilities = SGLANG_MODEL_DEP_DECODE_GRAPHS, t.media_spans = media_spans;
    t.session_create_dep_planned = create_planned, t.admit_media_rank = rt_admit_media_rank;
    return t;
}
constexpr SglangCapabilitySpecV1 capabilities[]{
    {SGLANG_MODEL_CAPABILITY, SGLANG_MODEL_VERSION},
    {SGLANG_MODEL_BATCH_CAPABILITY, SGLANG_MODEL_BATCH_VERSION},
};
constexpr SglangDependencyV1 dependencies[]{
    {SGLANG_DEP_CAPABILITY, "^1.0.0"},
    {SGLANG_OPS_DEEPSEEK_V41_CAPABILITY, "^3.0.0"},
    {SGLANG_CUDA_EXECUTION_CAPABILITY, "^2.0.0"},
};
constexpr char usage[] = "DeepSeek-V4.1-Flash: [--checkpoint PATH] [--device ORDINAL]"
                         " [--tp 1] [--dp 4] [--ep 4] [--dep-mtp-steps 0|5]\n";
int plugin_create(const SglangHostV1* host, const SglangPluginArgsV1* args, void** out, Err* err) {
    *out = nullptr;
    return guarded(err, [&] {
        const auto t = std::chrono::duration_cast<std::chrono::nanoseconds>(
                           std::chrono::steady_clock::now().time_since_epoch())
                           .count();
        auto settings = read_settings(*args);
        std::array<SglangCapabilityV1, 3> caps{};
        for (size_t i = 0; i < 3; ++i)
            if (host->resolve(host->context, dependencies[i].name, &caps[i], err) !=
                SGLANG_RESOLVE_FOUND)
                return SGLANG_MODEL_ERROR;
        *out = new Runtime(std::move(settings), caps[0], static_cast<uint64_t>(t), caps[2]);
        return SGLANG_MODEL_OK;
    });
}
int plugin_destroy(void* p, Err* e) {
    delete static_cast<Runtime*>(p);
    return set_model_error(e, SGLANG_MODEL_OK, {});
}
int plugin_query(void* p, const char* name, SglangCapabilityV1* out, Err* err) {
    static const SglangModelV1 serving = make_serving_api();
    static const SglangModelDepBatchV1 batch = make_batch_api();
    const std::string_view key(name);
    if (key == SGLANG_MODEL_CAPABILITY)
        *out = {&serving, p};
    else if (key == SGLANG_MODEL_BATCH_CAPABILITY)
        *out = {&batch.base, p};
    else
        return set_model_error(err, SGLANG_MODEL_INVALID, "Unknown DeepSeek model capability");
    return SGLANG_MODEL_OK;
}
int plugin_validate(const SglangPluginArgsV1* a, Err* e) {
    return guard_ok(e, [&] { static_cast<void>(read_settings(*a)); });
}
constexpr SglangPluginV1 plugin{
    SGLANG_PLUGIN_ABI_V1,
    sizeof(SglangPluginV1),
    "model-deepseek-v41",
    "1.1.0",
    capabilities,
    std::size(capabilities),
    dependencies,
    std::size(dependencies),
    &plugin_create,
    &plugin_destroy,
    &plugin_query,
    &plugin_validate,
    usage,
};
}
NativeConstraint::NativeConstraint(std::shared_ptr<const TokenConstraint> c) : value(std::move(c)) {
}
static_assert(std::is_standard_layout_v<NativeConstraint>);
const NativeConstraint& native_constraint(const SglangModelConstraintV1* h) noexcept {
    return *reinterpret_cast<const NativeConstraint*>(h);
}
size_t memory_budget(size_t capacity, double utilization) noexcept {
    return static_cast<size_t>(static_cast<double>(capacity) * utilization);
}
Runtime::Runtime(Settings cfg, SglangCapabilityV1 transport, uint64_t startup_time,
                 SglangCapabilityV1 cuda_exec)
    : settings(std::move(cfg)), dep(transport_api(transport)), dep_context(transport.context),
      execution(cuda_exec), devices(placement(dep, dep_context, settings.device)),
      tokenizer(settings.checkpoint / "tokenizer.json", TokenizerProfile::deepseek_v41),
      checkpoint(settings.checkpoint, devices, settings.draft_steps != 0, execution,
                 settings.utilization),
      checkpoint_path(settings.checkpoint.native()),
      generation_defaults(read_gen_defaults(settings.checkpoint)), startup(startup_time) {
    profile = {};
    profile.checkpoint = bytes(checkpoint_path), profile.served_name = bytes("DeepSeek-V4.1-Flash");
    profile.model_type = bytes("deepseek_v41"),
    profile.architecture = bytes("DeepseekV41ForCausalLM");
    profile.reasoning_parser = bytes("deepseek_v41"),
    profile.tool_call_parser = bytes("deepseek_v41");
    profile.load_format = bytes("safetensors"),
    profile.weight_version = bytes(checkpoint.identity());
    profile.accelerator = bytes("cuda"), profile.vocab_size = vocabulary;
    profile.base_vocab_size = vocabulary, profile.context_limit = max_positions;
    profile.eos_tokens = {&eos_id, 1}, profile.vision_start = -1, profile.vision_end = -1;
    profile.image_pad = image_token_id, profile.video_pad = -1, profile.has_image_understanding = 1;
    profile.supports_inline_system = 1, profile.reasoning_enabled = 1,
    profile.tool_calls_enabled = 1;
    profile.use_model_sampling_defaults = static_cast<int32_t>(settings.model_sampling);
}
SglangStringV1 bytes(std::string_view value) noexcept {
    return {value.data(), value.size()};
}
int set_model_error(Err* error, int result, std::string_view message) noexcept {
    if (error != nullptr) {
        const size_t n = std::min(message.size(), sizeof(error->message) - 1);
        if (n != 0)
            std::memcpy(error->message, message.data(), n);
        error->message[n] = '\0';
    }
    return result;
}
int exception_status(Err* error) noexcept {
    try {
        throw;
    } catch (const std::invalid_argument& f) {
        return set_model_error(error, SGLANG_MODEL_INVALID, f.what());
    } catch (const std::exception& f) {
        return set_model_error(error, SGLANG_MODEL_ERROR, f.what());
    } catch (...) {
        return set_model_error(error, SGLANG_MODEL_ERROR, "Unknown DeepSeek model failure");
    }
}
}
extern "C" const SglangPluginV1* sglang_plugin_v1() {
    return &sglang::deepseek_v41::plugin;
}
