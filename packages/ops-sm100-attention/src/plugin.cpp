#include "sglang/ops_sm100_attention/detail/api/tables.h"

#include "sglang/ops/sm100_attention_test_provider.h"

#include <cstring>
#include <new>

#ifndef SGLANG_OPS_SM100_ATTENTION_VERSION_TEXT
    #define SGLANG_OPS_SM100_ATTENTION_VERSION_TEXT "1.0.0"
#endif

namespace sglang::ops_sm100_attention {
namespace {

struct Instance {
    SglangOpsSm100AttentionProviderV1 api;
};

int start([[maybe_unused]] const SglangHostV1* host,
          [[maybe_unused]] const SglangPluginArgsV1* args, void** instance, SglangErrorV1* error) {
    *instance = new (std::nothrow) Instance{
        .api =
            {
                .struct_size = sizeof(SglangOpsSm100AttentionProviderV1),
                .gqa = &gqa_table,
                .prefill = &prefill_table,
                .decode = &decode_table,
                .text = &text_table,
                .verify = &verify_table,
            },
    };
    if (*instance == nullptr) {
        constexpr char message[] = "Could not allocate SM100 CUDA attention tables";
        std::memcpy(error->message, message, sizeof(message));
        return 1;
    }
    return 0;
}

int stop(void* instance, SglangErrorV1* error) {
    delete static_cast<Instance*>(instance);
    error->message[0] = '\0';
    return 0;
}

int get_capability(void* instance, const char* name, SglangCapabilityV1* result,
                   SglangErrorV1* error) {
    if (std::strcmp(name, SGLANG_OPS_SM100_ATTENTION_CAPABILITY) != 0) {
        constexpr char message[] = "Unknown SM100 CUDA attention capability";
        std::memcpy(error->message, message, sizeof(message));
        return 1;
    }
    *result = {.api = &static_cast<Instance*>(instance)->api, .context = nullptr};
    return 0;
}

constexpr SglangCapabilitySpecV1 capabilities[] = {
    {SGLANG_OPS_SM100_ATTENTION_CAPABILITY, SGLANG_OPS_SM100_ATTENTION_VERSION},
};

constexpr SglangPluginV1 descriptor{
    .abi_version = SGLANG_PLUGIN_ABI_V1,
    .struct_size = sizeof(SglangPluginV1),
    .name = "ops-sm100-attention",
    .version = SGLANG_OPS_SM100_ATTENTION_VERSION_TEXT,
    .capabilities = capabilities,
    .capability_count = 1,
    .dependencies = nullptr,
    .dependency_count = 0,
    .start = start,
    .stop = stop,
    .get_capability = get_capability,
    .validate_args = nullptr,
    .usage = nullptr,
};

}
}

#ifdef SGLANG_OPS_SM100_ATTENTION_TEST_PROVIDER
extern "C" const SglangPluginV1* sglang_ops_sm100_attention_test_plugin_v1() {
    return &sglang::ops_sm100_attention::descriptor;
}
#else
extern "C" const SglangPluginV1* sglang_plugin_v1() {
    return &sglang::ops_sm100_attention::descriptor;
}
#endif
