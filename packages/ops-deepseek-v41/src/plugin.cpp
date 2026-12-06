#include "sglang/core/plugin_api.h"
#include "sglang/ops/deepseek_v41.h"
#include "sglang/ops/detail/retained_sparse.h"
#include "sglang/ops/detail/sparse_prefill.h"

#include <cstring>
#include <new>

struct SglangDeepSeekV41ContextV1 {
    const SglangOpsDeepSeekV41V1* api;
};

namespace sglang::deepseek_v41 {
namespace {

template <auto Function> struct Operator;

template <class Result, class... Native, Result (*Function)(Native...)> struct Operator<Function> {
    template <class Status, class... Arg>
    static Status call([[maybe_unused]] const SglangDeepSeekV41ContextV1* context,
                       Arg... args) noexcept {
        return static_cast<Status>(Function(static_cast<Native>(args)...));
    }
};

constexpr SglangOpsDeepSeekV41V1 api{
    .struct_size = sizeof(api),
    .linear = Operator<linear>::call,
    .linear_bf16 = Operator<linear_bf16>::call,
    .grouped_linear = Operator<grouped_linear>::call,
    .grouped_linear_compact = Operator<grouped_linear_compact>::call,
    .grouped_linear_mxfp8 = Operator<grouped_linear_mxfp8>::call,
    .linear_mxfp8 = Operator<linear_mxfp8>::call,
    .linear_prefill_mxfp8 = Operator<linear_prefill_mxfp8>::call,
    .linear_prefill_mxfp8_wide = Operator<linear_prefill_mxfp8_wide>::call,
    .linear_pair_mxfp8 = Operator<linear_pair_mxfp8>::call,
    .linear_experts = Operator<linear_experts>::call,
    .linear_expert_mxfp8 = Operator<linear_expert_mxfp8>::call,
    .embedding = Operator<embedding>::call,
    .rms_norm = Operator<rms_norm>::call,
    .rms_norm_fp32 = Operator<rms_norm_fp32>::call,
    .rope = Operator<rope>::call,
    .quantize_mxfp8 = Operator<quantize_mxfp8>::call,
    .add = Operator<add>::call,
    .gather_rows = Operator<gather_rows>::call,
    .pack = Operator<pack>::call,
    .pack_global_nvfp4 = Operator<pack_global_nvfp4>::call,
    .commit_swa = Operator<commit_swa>::call,
    .copy_cache_rows = Operator<copy_cache_rows>::call,
    .compress_pairs = Operator<compress_pairs>::call,
    .sparse_attention = Operator<sparse_attention>::call,
    .sparse_attention_workspace = Operator<sparse_attention_workspace>::call,
    .sparse_attention_mxfp8 = Operator<sparse_attention_mxfp8>::call,
    .attention_rotary_rows = Operator<attention_rotary_rows>::call,
    .index_selection_scratch_bytes = Operator<index_selection_scratch_bytes>::call,
    .index_select = Operator<index_select>::call,
    .index_workspace = Operator<index_workspace>::call,
    .index_select_bounded = Operator<index_select_bounded>::call,
    .mhc_expand = Operator<mhc_expand>::call,
    .mhc_mix = Operator<mhc_mix>::call,
    .mhc_pre = Operator<mhc_pre>::call,
    .mhc_post = Operator<mhc_post>::call,
    .mhc_post_standalone = Operator<mhc_post_standalone>::call,
    .mhc_mean = Operator<mhc_mean>::call,
    .route = Operator<route>::call,
    .swiglu = Operator<swiglu>::call,
    .dspark_tokens = Operator<dspark_tokens>::call,
    .reserved_markov = nullptr,
    .linear_expert_mxfp8_bounded = Operator<linear_expert_mxfp8_bounded>::call,
    .encode_routed_mxfp4_map = Operator<encode_routed_mxfp4_map>::call,
    .linear_expert_mxfp8_tma = Operator<linear_expert_mxfp8_tma>::call,
    .wide_sparse_prefill_initialize = Operator<wide_sparse_prefill_initialize>::call,
    .wide_sparse_prefill = Operator<wide_sparse_prefill>::call,
    .gather_sparse_prefill = Operator<gather_sparse_prefill>::call,
    .fused_sparse_prefill = Operator<fused_sparse_prefill>::call,
    .fused_sparse_prefill_shared_kv_limit = Operator<fused_sparse_prefill_shared_kv_limit>::call,
    .fast_sparse_prefill_workspace = Operator<fast_sparse_prefill_workspace>::call,
    .fast_sparse_prefill = Operator<fast_sparse_prefill>::call,
    .retained_sparse_workspace = Operator<retained_sparse_workspace>::call,
    .retained_sparse_attention = Operator<retained_sparse_attention>::call,
    .dspark_output_mxfp8 = Operator<dspark_output_mxfp8>::call,
    .compact_sparse_prefill_workspace = Operator<compact_sparse_prefill_workspace>::call,
    .compact_sparse_prefill = Operator<compact_sparse_prefill>::call,
};

int start([[maybe_unused]] const SglangHostV1* host,
          [[maybe_unused]] const SglangPluginArgsV1* args, void** instance, SglangErrorV1* error) {
    *instance = new (std::nothrow) SglangDeepSeekV41ContextV1{&api};
    if (*instance == nullptr) {
        if (error != nullptr) {
            constexpr char message[] = "Could not initialize DeepSeek CUDA operator provider";
            std::memcpy(error->message, message, sizeof(message));
        }
        return 1;
    }
    return 0;
}

int stop(void* instance, SglangErrorV1* error) {
    delete static_cast<SglangDeepSeekV41ContextV1*>(instance);
    if (error != nullptr)
        error->message[0] = '\0';
    return 0;
}

int get_capability(void* instance, const char* name, SglangCapabilityV1* output,
                   SglangErrorV1* error) {
    if (instance != nullptr && std::strcmp(name, SGLANG_OPS_DEEPSEEK_V41_CAPABILITY) == 0) {
        const auto* context = static_cast<const SglangDeepSeekV41ContextV1*>(instance);
        *output = {context->api, instance};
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
    .abi_version = SGLANG_PLUGIN_ABI_V1,
    .struct_size = sizeof(SglangPluginV1),
    .name = "ops-deepseek-v41",
    .version = SGLANG_OPS_DEEPSEEK_V41_VERSION,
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

extern "C" const SglangPluginV1* sglang_plugin_v1() {
    return &sglang::deepseek_v41::descriptor;
}
