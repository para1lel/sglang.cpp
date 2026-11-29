#include "sglang/ops_sm100/detail/api/tables.h"

#include "sglang/core/plugin_api.h"
#include "sglang/ops/sm100_test_provider.h"
#include "sglang/decoder_cuda.cuh"
#include "sglang/text_ops.h"

#include <cstring>
#include <new>

#ifndef SGLANG_OPS_SM100_VERSION_TEXT
    #define SGLANG_OPS_SM100_VERSION_TEXT "1.0.0"
#endif

#ifndef SGLANG_OPS_SM100_IMPLEMENTATION
    #define SGLANG_OPS_SM100_IMPLEMENTATION "embedding.scalar"
#endif

namespace sglang::ops_sm100 {

namespace {

int32_t decode_embedding([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                         const void* weight, int32_t vocabulary, int32_t width,
                         const SglangOpsSm100LogitCandidateV1* previous, void* output,
                         void* stream) {
    return decoder::decode_embedding(static_cast<const __nv_bfloat16*>(weight), vocabulary, width,
                                     previous, static_cast<__nv_bfloat16*>(output),
                                     static_cast<cudaStream_t>(stream));
}

int32_t embedding([[maybe_unused]] const SglangOpsSm100ContextV1* context, const void* weight,
                  int32_t vocabulary, int32_t width, int32_t token, void* output, void* stream) {
    return text_embedding(static_cast<const __nv_bfloat16*>(weight), vocabulary, width, token,
                          static_cast<__nv_bfloat16*>(output), static_cast<cudaStream_t>(stream));
}

int32_t embedding_rows([[maybe_unused]] const SglangOpsSm100ContextV1* context, const void* weight,
                       int32_t vocabulary, int32_t width, const int32_t* tokens, int32_t count,
                       void* output, void* stream) {
    return text_embedding_rows(static_cast<const __nv_bfloat16*>(weight), vocabulary, width, tokens,
                               count, static_cast<__nv_bfloat16*>(output),
                               static_cast<cudaStream_t>(stream));
}

struct Instance {
    explicit Instance(const SglangOpsSm100AttentionProviderV1& provider)
        : decode(compose_decode_table(*provider.decode)),
          attention(compose_attention_table(*provider.text)),
          verify(compose_verify_table(*provider.verify)),
          api{
              .struct_size = sizeof(SglangOpsSm100V1),
              .implementation = SGLANG_OPS_SM100_IMPLEMENTATION,
              .numerical_semantics = "sglang.ops.cuda.sm100.numerical.v1",
              .embedding = embedding,
              .embedding_rows = embedding_rows,
              .decode_embedding = decode_embedding,
              .vision = &vision,
              .decode = &decode,
              .gqa = provider.gqa,
              .fp8 = &fp8_table,
              .attention = &attention,
              .text = &text_table,
              .projection = &projection_table,
              .replay = &replay_table,
              .gdn = &gdn_table,
              .prefill = provider.prefill,
              .draft = &draft_table,
              .vocabulary = &vocabulary_table,
              .verify = &verify,
          } {
    }

    SglangOpsSm100DecodeV1 decode;
    SglangOpsSm100AttentionV1 attention;
    SglangOpsSm100VerifyV1 verify;
    SglangOpsSm100V1 api;
};

template <typename Table> bool complete(const Table* table) {
    return table != nullptr && table->struct_size >= sizeof(Table);
}

int start(const SglangHostV1* host, [[maybe_unused]] const SglangPluginArgsV1* args,
          void** instance, SglangErrorV1* error) {
    *instance = nullptr;
    SglangCapabilityV1 capability{};
    if (host->resolve(host->context, SGLANG_OPS_SM100_ATTENTION_CAPABILITY, &capability, error) !=
        SGLANG_RESOLVE_FOUND) {
        return 1;
    }
    const auto* provider = static_cast<const SglangOpsSm100AttentionProviderV1*>(capability.api);
    if (!complete(provider) || capability.context != nullptr || !complete(provider->gqa) ||
        !complete(provider->prefill) || !complete(provider->decode) || !complete(provider->text) ||
        !complete(provider->verify)) {
        constexpr char message[] = "Invalid SM100 CUDA attention capability";
        std::memcpy(error->message, message, sizeof(message));
        return 1;
    }
    *instance = new (std::nothrow) Instance(*provider);
    if (*instance == nullptr) {
        constexpr char message[] = "Could not allocate SM100 CUDA operator tables";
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
    if (std::strcmp(name, SGLANG_OPS_SM100_CAPABILITY) != 0) {
        constexpr char message[] = "Unknown SM100 CUDA operator capability";
        std::memcpy(error->message, message, sizeof(message));
        return 1;
    }
    *result = {.api = &static_cast<Instance*>(instance)->api, .context = nullptr};
    return 0;
}

constexpr SglangCapabilitySpecV1 capabilities[] = {
    {SGLANG_OPS_SM100_CAPABILITY, SGLANG_OPS_SM100_VERSION},
};

constexpr SglangDependencyV1 dependencies[] = {
    {SGLANG_OPS_SM100_ATTENTION_CAPABILITY, SGLANG_OPS_SM100_ATTENTION_VERSION},
};

constexpr SglangPluginV1 descriptor{
    .abi_version = SGLANG_PLUGIN_ABI_V1,
    .struct_size = sizeof(SglangPluginV1),
    .name = "ops-sm100",
    .version = SGLANG_OPS_SM100_VERSION_TEXT,
    .capabilities = capabilities,
    .capability_count = 1,
    .dependencies = dependencies,
    .dependency_count = 1,
    .start = start,
    .stop = stop,
    .get_capability = get_capability,
    .validate_args = nullptr,
    .usage = nullptr,
};
}
}

#ifdef SGLANG_OPS_SM100_TEST_PROVIDER
extern "C" const SglangPluginV1* sglang_ops_sm100_test_plugin_v1() {
    return &sglang::ops_sm100::descriptor;
}
#else
extern "C" const SglangPluginV1* sglang_plugin_v1() {
    return &sglang::ops_sm100::descriptor;
}
#endif
