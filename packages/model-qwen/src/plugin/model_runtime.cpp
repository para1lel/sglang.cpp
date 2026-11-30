#include "sglang/model_qwen/detail/plugin/model_runtime.h"

#include <chrono>
#include <cstring>
#include <utility>

namespace sglang::model_qwen {
namespace {

struct Runtime {
    const SglangQwenDecoderV1* decoder = nullptr;
    SglangCapabilityV1 batch{};
    std::unique_ptr<State> serving;
};

int start(const SglangHostV1* host, const SglangPluginArgsV1* args, void** instance,
          SglangErrorV1* error) {
    try {
        const auto now = std::chrono::steady_clock::now().time_since_epoch();
        const auto start_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(now).count();
        auto config = parse_runtime_settings(*args);
        SglangCapabilityV1 provider{};
        if (host->resolve(host->context, SGLANG_QWEN_DECODER_CAPABILITY, &provider, error) !=
            SGLANG_RESOLVE_FOUND) {
            return SGLANG_MODEL_ERROR;
        }
        const auto* api = static_cast<const SglangQwenDecoderV1*>(provider.api);
        if (api == nullptr || api->struct_size < sizeof(*api) || api->create == nullptr ||
            api->destroy == nullptr || api->encode_media == nullptr ||
            api->run_generate == nullptr) {
            return status(error, SGLANG_MODEL_ERROR, "Incompatible Qwen decoder provider");
        }
        auto* state = new Runtime{api, {}, {}};
        *instance = state;
        const SglangQwenDecoderConfigV1 decoder_config{
            bytes(config.serving.checkpoint.native()),
            state,
            config.device,
            config.ranks,
            config.mtp_steps,
            static_cast<int32_t>(config.help),
            config.utilization,
            static_cast<uint64_t>(start_ns),
        };
        SglangStringV1 accelerator{};
        const int result =
            api->create(provider.context, &decoder_config, &state->batch, &accelerator, error);
        if (result != SGLANG_MODEL_OK) {
            return result;
        }
        if (accelerator.size != 0) {
            config.serving.accelerator = view(accelerator);
        }
        state->serving = create_model(std::move(config.serving), {
                                                                     state->batch.context,
                                                                     api->encode_media,
                                                                     api->run_generate,
                                                                     state,
                                                                 });
        return SGLANG_MODEL_OK;
    } catch (...) {
        return current_exception(error);
    }
}

int stop(void* instance, SglangErrorV1* error) {
    const auto* state = static_cast<const Runtime*>(instance);
    if (state != nullptr && state->batch.context != nullptr) {
        const auto result = state->decoder->destroy(state->batch.context, error);
        if (result != SGLANG_MODEL_OK) {
            return result;
        }
    }
    delete state;
    return SGLANG_MODEL_OK;
}

int capability(void* instance, const char* name, SglangCapabilityV1* result, SglangErrorV1* error) {
    const auto& state = *static_cast<const Runtime*>(instance);
    if (std::strcmp(name, SGLANG_MODEL_CAPABILITY) == 0) {
        *result = {&model_api(), state.serving.get()};
        return 0;
    }
    if (std::strcmp(name, SGLANG_MODEL_BATCH_CAPABILITY) == 0) {
        *result = state.batch;
        return 0;
    }
    return status(error, SGLANG_MODEL_INVALID, "Unknown model capability");
}

constexpr SglangCapabilitySpecV1 capabilities[]{
    {SGLANG_MODEL_CAPABILITY, SGLANG_MODEL_VERSION},
    {SGLANG_MODEL_BATCH_CAPABILITY, SGLANG_MODEL_BATCH_VERSION},
};

constexpr SglangDependencyV1 dependencies[]{
    {SGLANG_QWEN_DECODER_CAPABILITY, "^2.0.0"},
};

const SglangPluginV1 plugin{
    SGLANG_PLUGIN_ABI_V1,
    sizeof(SglangPluginV1),
    "model-qwen",
    SGLANG_MODEL_BATCH_VERSION,
    capabilities,
    std::size(capabilities),
    dependencies,
    std::size(dependencies),
    start,
    stop,
    capability,
    nullptr,
    nullptr,
};
}
}

extern "C" [[gnu::visibility("default")]] const SglangPluginV1* sglang_plugin_v1() {
    return &sglang::model_qwen::plugin;
}
