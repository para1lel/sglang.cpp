#include "sglang/abi/gpu_runtime.h"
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
    SglangCapabilityV1 batch{};
    std::unique_ptr<State> serving;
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
        const std::string_view k(args.argv[i]);
        if (k == "--help" || k == "-h") {
            r.help = true;
            return r;
        }
        if (k == "--checkpoint" || k == "--device" || k == "--tp" || k == "--mtp-steps" ||
            k == "--mtp-k" || k == "--gpu-memory-utilization" || k == "--sampling-defaults" ||
            k == "--reasoning-parser" || k == "--tool-call-parser") {
            if (++i == args.argc)
                throw std::invalid_argument("Missing value for " + std::string(k));
            apply_runtime_option(k, r, args.argv[i]);
        }
    }
    return r;
}

SglangCapabilityV1 require(const SglangHostV1& host, const char* name) {
    SglangCapabilityV1 cap{};
    SglangErrorV1 err{};
    if (host.resolve(host.context, name, &cap, &err) != SGLANG_RESOLVE_FOUND || cap.api == nullptr)
        throw std::runtime_error(err.message);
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

int start(const SglangHostV1* host, const SglangPluginArgsV1* args, void** instance,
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
        const int r = create_decoder_runtime(
            {
                cfg.serving.checkpoint,
                st.get(),
                cfg.device,
                cfg.ranks,
                cfg.mtp_steps,
                cfg.help,
                cfg.utilization,
            },
            prov, static_cast<uint64_t>(start_ns), &st->batch, &accel, error);
        if (r != SGLANG_MODEL_OK)
            return r;
        if (accel.size != 0)
            cfg.serving.accelerator = view(accel);
        try {
            st->serving = create_model(std::move(cfg.serving), {
                                                                   st->batch.context,
                                                                   encode_media,
                                                                   nullptr,
                                                                   st.get(),
                                                                   tokenizer_cap,
                                                               });
        } catch (...) {
            if (st->batch.context != nullptr) {
                SglangErrorV1 ignored{};
                (void)destroy_decoder_runtime(st->batch.context, &ignored);
            }
            throw;
        }
        *instance = st.release();
        ops_guard.active = false;
        return SGLANG_MODEL_OK;
    } catch (...) {
        return current_exception(error);
    }
}

int stop(void* inst, SglangErrorV1* err) {
    std::unique_ptr<ModelPluginState> st(static_cast<ModelPluginState*>(inst));
    if (st != nullptr)
        st->serving.reset();
    const int rc = st != nullptr && st->batch.context != nullptr
                       ? destroy_decoder_runtime(st->batch.context, err)
                       : SGLANG_MODEL_OK;
    st.reset();
    unbind_ops_qwen();
    return rc;
}

int capability(void* inst, const char* name, SglangCapabilityV1* out, SglangErrorV1* err) {
    auto const* st = static_cast<ModelPluginState*>(inst);
    if (std::strcmp(name, SGLANG_MODEL_CAPABILITY) == 0) {
        *out = {&model_api(), st->serving.get()};
        return 0;
    }
    if (std::strcmp(name, SGLANG_MODEL_BATCH_CAPABILITY) == 0) {
        *out = st->batch;
        return 0;
    }
    return status(err, SGLANG_MODEL_INVALID, "Unknown model capability");
}

constexpr SglangCapabilitySpecV1 kCaps[]{
    {SGLANG_MODEL_CAPABILITY, SGLANG_MODEL_VERSION},
    {SGLANG_MODEL_BATCH_CAPABILITY, SGLANG_MODEL_BATCH_VERSION},
};
constexpr SglangDependencyV1 kDeps[]{
    {SGLANG_GPU_RUNTIME_CAPABILITY, "^1.0.0"},
    {SGLANG_OPS_QWEN_CAPABILITY, "^1.0.0"},
    {SGLANG_TOKENIZER_CAPABILITY, "^1.0.0"},
};
const SglangPluginV1 kPlugin{
    SGLANG_PLUGIN_ABI_V1,
    sizeof(SglangPluginV1),
    "model-qwen",
    SGLANG_MODEL_BATCH_VERSION,
    kCaps,
    std::size(kCaps),
    kDeps,
    std::size(kDeps),
    start,
    stop,
    capability,
    nullptr,
    nullptr,
};
}
}

extern "C" [[gnu::visibility("default")]] const SglangPluginV1* sglang_plugin_v1() {
    return &sglang::model_qwen::kPlugin;
}
