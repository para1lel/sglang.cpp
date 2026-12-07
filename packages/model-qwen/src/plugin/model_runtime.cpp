#include "sglang/model_qwen/detail/plugin/model_runtime.h"

#include "sglang/execution/cuda_api.h"
#include "sglang/model_qwen_decoder/detail/plugin/model_runtime.h"
#include "sglang/parallel/api.h"
#include "sglang/sequence_cache_api.h"

#include <chrono>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace sglang::model_qwen {
namespace {

struct ModelPluginState {
    SglangCapabilityV1 batch{};
    std::unique_ptr<State> serving;
};

SglangCapabilityV1 require(const SglangHostV1& host, const char* name) {
    SglangCapabilityV1 cap{};
    SglangErrorV1 err{};
    if (host.resolve(host.context, name, &cap, &err) != SGLANG_RESOLVE_FOUND || cap.api == nullptr)
        throw std::runtime_error(err.message);
    return cap;
}

int start(const SglangHostV1* host, const SglangPluginArgsV1* args, void** instance,
          SglangErrorV1* error) {
    try {
        const auto start_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                  std::chrono::steady_clock::now().time_since_epoch())
                                  .count();
        auto cfg = parse_runtime_settings(*args);
        const Providers prov{
            require(*host, SGLANG_CUDA_EXECUTION_CAPABILITY),
            require(*host, SGLANG_PARALLEL_CAPABILITY),
            require(*host, SGLANG_SEQUENCE_CACHE_CAPABILITY),
        };
        auto* st = new ModelPluginState{{}, {}};
        *instance = st;
        SglangStringV1 accel{};
        const int r = create_decoder_runtime(
            {
                cfg.serving.checkpoint,
                st,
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
        st->serving =
            create_model(std::move(cfg.serving), {st->batch.context, encode_media, nullptr, st});
        return SGLANG_MODEL_OK;
    } catch (...) {
        return current_exception(error);
    }
}

int stop(void* inst, SglangErrorV1* err) {
    const std::unique_ptr<ModelPluginState> st(static_cast<ModelPluginState*>(inst));
    if (st != nullptr && st->batch.context != nullptr)
        return destroy_decoder_runtime(st->batch.context, err);
    return SGLANG_MODEL_OK;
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
    {SGLANG_CUDA_EXECUTION_CAPABILITY, "^2.0.0"},
    {SGLANG_PARALLEL_CAPABILITY, "^1.0.0"},
    {SGLANG_SEQUENCE_CACHE_CAPABILITY, "^2.0.0"},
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
