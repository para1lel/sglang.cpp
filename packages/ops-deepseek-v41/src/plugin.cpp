#include "sglang/core/plugin_api.h"
#include "sglang/ops/deepseek_v41_api.h"
#include <cstring>
namespace sglang::deepseek_v41 {
namespace {
constexpr SglangOpsDeepSeekV41V1 api{.struct_size = sizeof(api)};
struct Context {
    int token = 0;
};
int start([[maybe_unused]] const SglangHostV1* host,
          [[maybe_unused]] const SglangPluginArgsV1* args, void** instance, SglangErrorV1* error) {
    if (error != nullptr)
        error->message[0] = '\0';
    *instance = new Context{};
    return 0;
}
int stop(void* instance, SglangErrorV1* error) {
    delete static_cast<Context*>(instance);
    if (error != nullptr)
        error->message[0] = '\0';
    return 0;
}
int get_capability(void* instance, const char* name, SglangCapabilityV1* output,
                   SglangErrorV1* error) {
    if (instance != nullptr && std::strcmp(name, SGLANG_OPS_DEEPSEEK_V41_CAPABILITY) == 0) {
        *output = {&api, instance};
        return 0;
    }
    if (error != nullptr) {
        constexpr char message[] = "Unknown DeepSeek CUDA operator capability";
        std::memcpy(error->message, message, sizeof(message));
    }
    return 1;
}
constexpr SglangCapabilitySpecV1 capabilities[]{
    {SGLANG_OPS_DEEPSEEK_V41_CAPABILITY, SGLANG_OPS_DEEPSEEK_V41_VERSION},
};
constexpr SglangPluginV1 descriptor{
    SGLANG_PLUGIN_ABI_V1,
    sizeof(SglangPluginV1),
    "ops-deepseek-v41",
    SGLANG_OPS_DEEPSEEK_V41_VERSION,
    capabilities,
    1,
    nullptr,
    0,
    start,
    stop,
    get_capability,
    nullptr,
    nullptr,
};
}
}
extern "C" const SglangPluginV1* sglang_plugin_v1() {
    return &sglang::deepseek_v41::descriptor;
}
