#include "sglang/api_protocols/testing/chat/batch.h"
#include "sglang/model_qwen/detail/plugin/model_state.h"
#include "sglang/sequence_cache_api.h"

#include <array>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <iterator>

namespace {

int fail(SglangErrorV1* error, const char* message) {
    return sglang::model_qwen::status(error, SGLANG_MODEL_ERROR, message);
}

const void* fixture_model_api() noexcept {
    if (std::getenv("SGLANG_TEST_LEGACY_MODEL_ABI") == nullptr) {
        return &sglang::model_qwen::model_api();
    }
    constexpr auto size = offsetof(SglangModelV1, text_chat_reasoning);
    alignas(SglangModelV1) static const auto legacy = [] {
        std::array<std::byte, size> storage{};
        auto api = sglang::model_qwen::model_api();
        api.struct_size = size;
        std::memcpy(storage.data(), &api, size);
        return storage;
    }();
    return legacy.data();
}

sglang::model_qwen::Settings settings(const SglangPluginArgsV1& args) {
    sglang::model_qwen::Settings settings;
    settings.accelerator = "";
    for (int index = 0; index + 1 < args.argc; ++index) {
        const std::string_view flag = args.argv[index];
        const std::string_view value = args.argv[index + 1];
        if (flag == "--checkpoint") {
            settings.checkpoint = value;
        } else if (flag == "--sampling-defaults") {
            settings.use_model_sampling = value == "model";
        } else if (flag == "--reasoning-parser") {
            settings.reasoning = value == "qwen3";
            settings.text_chat_reasoning = value != "none";
        } else if (flag == "--tool-call-parser") {
            settings.tool_calls = value == "qwen3_coder";
        } else {
            continue;
        }
        ++index;
    }
    if (settings.checkpoint.empty()) {
        throw std::invalid_argument("Missing --checkpoint");
    }
    return settings;
}

int start(const SglangHostV1* host, const SglangPluginArgsV1* args, void** instance,
          SglangErrorV1* error) {
    try {
        SglangCapabilityV1 cache{};
        if (host->resolve(host->context, SGLANG_SEQUENCE_CACHE_CAPABILITY, &cache, error) !=
                SGLANG_RESOLVE_FOUND ||
            cache.api == nullptr) {
            return fail(error, "Missing sequence-cache capability for CPU model fixture");
        }
        *instance = new sglang::test::BatchContext{
            sglang::model_qwen::create_model(settings(*args)),
            cache,
        };
        return 0;
    } catch (const std::exception& exception) {
        return fail(error, exception.what());
    }
}

int stop(void* instance, SglangErrorV1* error) {
    if (instance == nullptr) {
        return fail(error, "Missing CPU model instance");
    }
    delete static_cast<sglang::test::BatchContext*>(instance);
    return 0;
}

int get_capability(void* instance, const char* name, SglangCapabilityV1* capability,
                   SglangErrorV1* error) {
    if (std::string_view(name) == SGLANG_MODEL_CAPABILITY) {
        const auto& fixture = *static_cast<const sglang::test::BatchContext*>(instance);
        *capability = {fixture_model_api(), fixture.model.get()};
    } else if (std::string_view(name) == SGLANG_MODEL_BATCH_CAPABILITY) {
        *capability = {&sglang::test::batch_api(), instance};
    } else {
        return fail(error, "Unknown chat fixture capability");
    }
    return 0;
}

constexpr SglangCapabilitySpecV1 capabilities[]{
    {SGLANG_MODEL_CAPABILITY, SGLANG_MODEL_VERSION},
    {SGLANG_MODEL_BATCH_CAPABILITY, SGLANG_MODEL_BATCH_VERSION},
};

constexpr SglangDependencyV1 requirements[]{
    {SGLANG_SEQUENCE_CACHE_CAPABILITY, "^2.0.0"},
};

constexpr SglangPluginV1 plugin{
    SGLANG_PLUGIN_ABI_V1,
    sizeof(SglangPluginV1),
    "chat-model-fixture",
    "1.0.0",
    capabilities,
    std::size(capabilities),
    requirements,
    std::size(requirements),
    start,
    stop,
    get_capability,
    nullptr,
    nullptr,
};

}

extern "C" const SglangPluginV1* sglang_plugin_v1() {
    return &plugin;
}
