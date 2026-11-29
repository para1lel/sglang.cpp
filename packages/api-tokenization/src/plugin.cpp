#include "sglang/api_tokenization/detail/tokenization.h"

#include <algorithm>
#include <cstring>
#include <memory>

namespace sglang::server {
namespace {

int fail(SglangErrorV1* error, std::string_view message) noexcept {
    if (error != nullptr) {
        const auto size = std::min(message.size(), sizeof(error->message) - 1);
        std::memcpy(error->message, message.data(), size);
        error->message[size] = '\0';
    }
    return 1;
}

int start(const SglangHostV1* host, [[maybe_unused]] const SglangPluginArgsV1* args,
          void** instance, SglangErrorV1* error) noexcept {
    *instance = nullptr;
    try {
        SglangCapabilityV1 model{};
        if (host->resolve(host->context, SGLANG_MODEL_CAPABILITY, &model, error) != 0) {
            return 1;
        }
        auto tokenizer = std::make_unique<Tokenizer>(model);
        if (tokenizer_api.model_instance(tokenizer.get()) == nullptr) {
            throw std::invalid_argument("Missing tokenization model instance identity");
        }
        *instance = tokenizer.release();
        return 0;
    } catch (const std::exception& failure) {
        return fail(error, failure.what());
    } catch (...) {
        return fail(error, "Unknown tokenization error");
    }
}

int stop(void* instance, SglangErrorV1* error) noexcept {
    if (instance == nullptr) {
        return fail(error, "Missing tokenization instance");
    }
    delete static_cast<Tokenizer*>(instance);
    return 0;
}

int get_capability(void* instance, const char* name, SglangCapabilityV1* capability,
                   SglangErrorV1* error) noexcept {
    if (std::string_view(name) == SGLANG_API_TOKENIZATION_CAPABILITY) {
        *capability = {&tokenizer_api, instance};
        return 0;
    }
    return fail(error, "Unknown tokenization capability");
}

constexpr SglangCapabilitySpecV1 capabilities[]{
    {SGLANG_API_TOKENIZATION_CAPABILITY, SGLANG_API_TOKENIZATION_VERSION},
};
constexpr SglangDependencyV1 dependencies[]{{SGLANG_MODEL_CAPABILITY, "^1.0.0"}};
constexpr SglangPluginV1 plugin{
    SGLANG_PLUGIN_ABI_V1,
    sizeof(SglangPluginV1),
    "api-tokenization",
    "1.0.0",
    capabilities,
    std::size(capabilities),
    dependencies,
    std::size(dependencies),
    start,
    stop,
    get_capability,
    nullptr,
    nullptr,
};
}
}

extern "C" const SglangPluginV1* sglang_plugin_v1() {
    return &sglang::server::plugin;
}
