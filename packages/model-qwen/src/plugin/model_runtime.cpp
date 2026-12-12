#include "sglang/abi/gpu_runtime.h"
#include "sglang/abi/model.h"
#include "sglang/abi/tokenizer.h"
#include "sglang/decoder.h"
#include "sglang/model_qwen/detail/ops_qwen_client.h"
#include "sglang/model_qwen/detail/plugin/model_state.h"
#include "sglang/model_qwen/detail/plugin/qwen_serving_profile.h"
#include "sglang/model_qwen_decoder/detail/plugin/model_runtime.h"

#include <charconv>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace sglang::model_qwen {
namespace {

struct RuntimeSettings {
    Settings serving;
    int device = 0;
    int ranks = 1;
    int mtp_steps = 4;
    double utilization = decoder_default_gpu_memory_utilization;
    bool help = false;
};

struct ModelPluginState {
    DecoderRuntimeHandle* runtime = nullptr;
    std::unique_ptr<State> serving;
    bool active = false;
};

template <typename T>
T parse_num(std::string_view s, const char* err, T lo, T hi, bool excl = false) {
    T v{};
    const auto r = std::from_chars(s.data(), s.data() + s.size(), v);
    const bool bad =
        excl ? (!std::isfinite(static_cast<double>(v)) || v <= lo || v > hi) : (v < lo || v > hi);
    if (r.ec != std::errc{} || r.ptr != s.data() + s.size() || bad)
        throw std::invalid_argument(err);
    return v;
}

void apply_runtime_option(std::string_view k, RuntimeSettings& r, std::string_view v) {
    if (k == "--checkpoint") {
        r.serving.checkpoint = v;
    } else if (k == "--device") {
        r.device = parse_num(v, "Expected a CUDA device ordinal", 0, INT32_MAX);
    } else if (k == "--tp") {
        r.ranks = parse_num(v, "Expected --tp in [1, 2]", 1, 2);
    } else if (k == "--mtp-steps" || k == "--mtp-k") {
        r.mtp_steps = parse_num(v, "Expected --mtp-steps in [0, 4]", 0, decoder_max_mtp_steps);
    } else if (k == "--gpu-memory-utilization") {
        r.utilization = parse_num(v, "Expected --gpu-memory-utilization in (0, 1]", 0.0, 1.0, true);
    } else if (k == "--sampling-defaults") {
        if (v != "model" && v != "openai")
            throw std::invalid_argument("Expected --sampling-defaults model or openai");
        r.serving.use_model_sampling = v == "model";
    } else if (k == "--reasoning-parser") {
        if (v != qwen_reasoning_parser && v != "none")
            throw std::invalid_argument("Expected --reasoning-parser qwen3 or none");
        r.serving.reasoning = r.serving.text_chat_reasoning = v == qwen_reasoning_parser;
    } else if (k == "--tool-call-parser") {
        if (v != qwen_tool_call_parser)
            throw std::invalid_argument("Expected --tool-call-parser qwen3_coder");
        r.serving.tool_calls = true;
    }
}

RuntimeSettings parse_runtime_settings(const SglangPluginArgsV1& args) {
    RuntimeSettings r;
    r.serving.checkpoint = "/data0/shared/Qwen3.8-27B-FP8";
    for (int i = 1; i < args.argc; ++i) {
        const std::string_view arg(args.argv[i]);
        if (arg == "--help" || arg == "-h") {
            r.help = true;
            return r;
        }
        const auto eq = arg.find('=');
        const auto k = eq == std::string_view::npos ? arg : arg.substr(0, eq);
        if (k == "--checkpoint" || k == "--device" || k == "--tp" || k == "--mtp-steps" ||
            k == "--mtp-k" || k == "--gpu-memory-utilization" || k == "--sampling-defaults" ||
            k == "--reasoning-parser" || k == "--tool-call-parser") {
            if (eq != std::string_view::npos) {
                apply_runtime_option(k, r, arg.substr(eq + 1));
            } else {
                if (++i == args.argc)
                    throw std::invalid_argument("Missing value for " + std::string(k));
                apply_runtime_option(k, r, args.argv[i]);
            }
        }
    }
    return r;
}

SglangCapabilityV1 require(const SglangHostV2& host, const char* name) {
    SglangCapabilityV1 cap{};
    SglangErrorV1 err{};
    if (host.resolve(host.ctx, name, &cap, &err) != SGLANG_RESOLVE_FOUND || cap.api == nullptr)
        throw std::runtime_error(err.message[0] != '\0' ? err.message
                                                        : "Missing required capability");
    return cap;
}

struct OpsBindGuard {
    bool active = true;
    OpsBindGuard() = default;
    ~OpsBindGuard() {
        if (active)
            unbind_ops_qwen();
    }
    OpsBindGuard(const OpsBindGuard&) = delete;
    OpsBindGuard& operator=(const OpsBindGuard&) = delete;
    OpsBindGuard(OpsBindGuard&&) = delete;
    OpsBindGuard& operator=(OpsBindGuard&&) = delete;
};

const SglangModelScalarProfileV2* api_profile(void* ctx) {
    return &static_cast<ModelPluginState*>(ctx)->serving->profile;
}

int32_t api_query_json(void* ctx, const SglangModelSessionV2* session, const char* topic,
                       SglangByteSinkV2 sink, void* sink_ctx, SglangErrorV1* err) {
    if (ctx == nullptr || topic == nullptr || sink == nullptr)
        return status(err, SGLANG_MODEL_V2_INVALID, "Invalid query_json arguments");
    auto* st = static_cast<ModelPluginState*>(ctx);
    const std::string_view t(topic);
    if (t == "profile") {
        try {
            const auto payload = st->serving->profile_json();
            return delivery(sink(sink_ctx, bytes(payload)), err);
        } catch (...) {
            return current_exception(err);
        }
    }
    if (t == "generation_config") {
        try {
            return delivery(sink(sink_ctx, bytes(st->serving->generation_config())), err);
        } catch (...) {
            return current_exception(err);
        }
    }
    return qwen_query_runtime_json(st->runtime, session, topic, sink, sink_ctx, err);
}

int32_t api_tokenize(void* ctx, SglangStringV1 text, size_t max_tokens, uint32_t flags,
                     const SglangTokenLiteralV2* literals, size_t literal_count,
                     SglangTokenSinkV2 sink, void* sink_ctx, SglangErrorV1* err) {
    return qwen_tokenize(*static_cast<ModelPluginState*>(ctx)->serving, text, max_tokens, flags,
                         literals, literal_count, sink, sink_ctx, err);
}

int32_t api_detokenize_piece(void* ctx, int32_t token_id, int32_t skip_special, SglangStringV1* out,
                             SglangErrorV1* err) {
    return qwen_detokenize_piece(*static_cast<ModelPluginState*>(ctx)->serving, token_id,
                                 skip_special, out, err);
}

int32_t api_chat_op(void* ctx, int32_t op, const SglangModelChatOpV2* req,
                    SglangModelChatSinkV2 sink, void* sink_ctx, SglangModelChatResultV2* out,
                    SglangErrorV1* err) {
    return qwen_chat_op(*static_cast<ModelPluginState*>(ctx)->serving, op, req, sink, sink_ctx, out,
                        err);
}

void api_constraint_release(void* ctx, SglangConstraintHandleV2* constraint) {
    if (ctx != nullptr)
        static_cast<void>(static_cast<ModelPluginState*>(ctx)->serving.get());
    qwen_constraint_release(constraint);
}

int32_t api_parser_create(const void* ctx, const SglangModelOutputOptionsV2* options,
                          SglangModelParserV2** out, SglangErrorV1* err) {
    (void)ctx;
    return qwen_parser_create(options, out, err);
}

int32_t api_media_prepare(void* ctx, int32_t op, const SglangModelMediaPrepV2* req,
                          SglangModelMediaPrepSinkV2 sink, void* sink_ctx, SglangErrorV1* err) {
    return qwen_media_prepare(*static_cast<ModelPluginState*>(ctx)->serving, op, req, sink,
                              sink_ctx, err);
}

int32_t api_media_encode(void* ctx, const SglangMediaPartV2* parts, size_t count,
                         int (*cancelled)(void*), void* cancel_ctx, SglangModelMediaV2** out,
                         SglangModelMediaViewV2* view_out, SglangErrorV1* err) {
    return qwen_encode_media(static_cast<ModelPluginState*>(ctx)->runtime, parts, count, cancelled,
                             cancel_ctx, out, view_out, err);
}

int32_t api_session_create(void* ctx, SglangModelSessionOptionsV2* options,
                           SglangModelSessionV2** out, SglangErrorV1* err) {
    return qwen_session_create(static_cast<ModelPluginState*>(ctx)->runtime, options, out, err);
}

int32_t api_admit(SglangModelSessionV2* session, int32_t rank, int32_t lane,
                  const SglangModelRequestV2* request, const SglangModelDepAdmitV2* dep,
                  int32_t* cached_tokens_out, SglangErrorV1* error) {
    return qwen_admit(session, {rank, lane}, request, dep, cached_tokens_out, error);
}

int32_t api_cancel(SglangModelSessionV2* session, int32_t rank, int32_t lane,
                   SglangErrorV1* error) {
    return qwen_cancel(session, {rank, lane}, error);
}

constexpr SglangModelV2 kModelApi{
    sizeof(SglangModelV2),
    api_profile,
    api_query_json,
    api_tokenize,
    api_detokenize_piece,
    api_chat_op,
    api_constraint_release,
    api_parser_create,
    qwen_parser_push,
    qwen_parser_release,
    api_media_prepare,
    api_media_encode,
    qwen_release_media,
    api_session_create,
    qwen_session_destroy,
    qwen_session_control,
    api_admit,
    api_cancel,
    qwen_advance,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
};

int validate_args(const SglangPluginArgsV1* args, SglangErrorV1* error) {
    try {
        if (args != nullptr)
            (void)parse_runtime_settings(*args);
        return 0;
    } catch (...) {
        return current_exception(error);
    }
}

int start(const SglangHostV2* host, const SglangPluginArgsV1* args, void** instance,
          SglangErrorV1* error) {
    try {
        const auto start_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                  std::chrono::steady_clock::now().time_since_epoch())
                                  .count();
        auto cfg = parse_runtime_settings(*args);
        const Providers prov{
            require(*host, SGLANG_GPU_RUNTIME_CAPABILITY),
            require(*host, SGLANG_OPS_QWEN_CAPABILITY),
        };
        bind_ops_qwen(static_cast<const SglangOpsQwenV1*>(prov.ops_qwen.api));
        OpsBindGuard ops_guard{};
        const auto tokenizer_cap = require(*host, SGLANG_TOKENIZER_CAPABILITY);
        auto st = std::make_unique<ModelPluginState>();
        SglangStringV1 accel{};
        const int32_t r = create_decoder_runtime(
            {
                cfg.serving.checkpoint,
                st.get(),
                cfg.device,
                cfg.ranks,
                cfg.mtp_steps,
                cfg.help,
                cfg.utilization,
            },
            prov, static_cast<uint64_t>(start_ns), &st->runtime, &accel, error);
        if (r != SGLANG_MODEL_V2_OK)
            return r;
        if (accel.size != 0)
            cfg.serving.accelerator = view(accel);
        try {
            st->serving = create_model(std::move(cfg.serving), tokenizer_cap, st.get());
        } catch (...) {
            if (st->runtime != nullptr) {
                SglangErrorV1 ignored{};
                (void)destroy_decoder_runtime(st->runtime, &ignored);
            }
            throw;
        }
        *instance = st.release();
        ops_guard.active = false;
        return 0;
    } catch (...) {
        return current_exception(error);
    }
}

int activate(void* inst, SglangErrorV1* err) {
    if (inst == nullptr)
        return status(err, SGLANG_MODEL_V2_INVALID, "Missing model instance");
    static_cast<ModelPluginState*>(inst)->active = true;
    return 0;
}

int quiesce(void* inst, SglangErrorV1* err) {
    auto* st = static_cast<ModelPluginState*>(inst);
    if (st == nullptr)
        return 0;
    st->active = false;
    return quiesce_decoder_runtime(st->runtime, err);
}

int stop(void* inst, SglangErrorV1* err) {
    std::unique_ptr<ModelPluginState> st(static_cast<ModelPluginState*>(inst));
    if (st != nullptr)
        st->serving.reset();
    const int rc =
        st != nullptr && st->runtime != nullptr ? destroy_decoder_runtime(st->runtime, err) : 0;
    st.reset();
    unbind_ops_qwen();
    return rc;
}

int ready(void* inst) {
    return inst != nullptr && static_cast<ModelPluginState*>(inst)->active ? 1 : 0;
}

int capability(void* inst, const char* name, SglangCapabilityV1* out, SglangErrorV1* err) {
    if (std::strcmp(name, SGLANG_MODEL_CAPABILITY_V2) == 0) {
        *out = {&kModelApi, inst};
        return 0;
    }
    return status(err, SGLANG_MODEL_V2_INVALID, "Unknown model capability");
}

constexpr SglangCapabilitySpecV1 kProvides[]{
    {SGLANG_MODEL_CAPABILITY_V2, SGLANG_MODEL_VERSION_V2},
};
constexpr SglangDepV2 kDeps[]{
    {SGLANG_GPU_RUNTIME_CAPABILITY, "^1.0.0", SGLANG_DEP_REQUIRED},
    {SGLANG_OPS_QWEN_CAPABILITY, "^1.0.0", SGLANG_DEP_REQUIRED},
    {SGLANG_TOKENIZER_CAPABILITY, "^1.0.0", SGLANG_DEP_REQUIRED},
};
constexpr char kUsage[] =
    "Qwen3.8-27B-FP8: [--checkpoint PATH] [--device ORDINAL] [--tp 1|2] [--mtp-steps 0..4]\n"
    "                 [--gpu-memory-utilization FRACTION] [--sampling-defaults model|openai]\n"
    "                 [--reasoning-parser qwen3|none] [--tool-call-parser qwen3_coder]\n";
const SglangPluginV2 kPlugin{
    SGLANG_PLUGIN_ABI_V2,
    sizeof(SglangPluginV2),
    "model-qwen",
    SGLANG_MODEL_VERSION_V2,
    SGLANG_PLUGIN_FLAG_NONE,
    kDeps,
    std::size(kDeps),
    kProvides,
    std::size(kProvides),
    kUsage,
    validate_args,
    start,
    activate,
    quiesce,
    stop,
    ready,
    capability,
};
}
}

extern "C" [[gnu::visibility("default")]] const SglangPluginV2* sglang_plugin_v2() {
    return &sglang::model_qwen::kPlugin;
}
