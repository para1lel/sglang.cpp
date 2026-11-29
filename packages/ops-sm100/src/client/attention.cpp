#include "sglang/ops_sm100/detail/client/binding.h"

#include "sglang/text_attention.h"

#include <exception>

namespace sglang {

std::size_t text_gdn_workspace_bytes(int rows) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        std::terminate();
    }
    return api->attention->text_gdn_workspace_bytes(ops_sm100::context(), rows);
}

cudaError_t text_gdn_forward(int token_count, TextGdnMode mode, const __nv_bfloat16* qkv,
                             const __nv_bfloat16* z, const __nv_bfloat16* b, const __nv_bfloat16* a,
                             TextGdnWeights weights, TextGdnState state, __nv_bfloat16* workspace,
                             std::size_t workspace_bytes, __nv_bfloat16* output,
                             cudaStream_t stream, TextGdnPrefillCheckpoints checkpoints) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    const auto abi_mode = static_cast<SglangOpsSm100TextGdnModeV1>(mode);
    return static_cast<cudaError_t>(api->attention->text_gdn_forward(
        ops_sm100::context(), token_count, &abi_mode, qkv, z, b, a, &weights, &state, workspace,
        workspace_bytes, output, stream, &checkpoints));
}

cudaError_t text_gqa_preprocess(int first_position, int token_count, const __nv_bfloat16* q_gate,
                                const __nv_bfloat16* keys, const __nv_bfloat16* q_norm,
                                const __nv_bfloat16* k_norm, __nv_bfloat16* rope_queries,
                                __nv_bfloat16* rope_keys, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->attention->text_gqa_preprocess(
        ops_sm100::context(), first_position, token_count, q_gate, keys, q_norm, k_norm,
        rope_queries, rope_keys, stream));
}

cudaError_t text_gqa_preprocess_keys(int first_position, int token_count, const __nv_bfloat16* keys,
                                     const __nv_bfloat16* k_norm, __nv_bfloat16* rope_keys,
                                     cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->attention->text_gqa_preprocess_keys(
        ops_sm100::context(), first_position, token_count, keys, k_norm, rope_keys, stream));
}

cudaError_t text_gqa_postgate(int token_count, const __nv_bfloat16* q_gate,
                              const __nv_bfloat16* attention, __nv_bfloat16* output,
                              cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->attention->text_gqa_postgate(
        ops_sm100::context(), token_count, q_gate, attention, output, stream));
}

}

namespace sglang::ops_sm100 {

bool valid_attention(const SglangOpsSm100AttentionV1* table) {
    return table != nullptr && table->struct_size >= sizeof(*table) &&
           table->text_gdn_workspace_bytes != nullptr && table->text_gdn_forward != nullptr &&
           table->text_gqa_preprocess != nullptr && table->text_gqa_preprocess_keys != nullptr &&
           table->text_gqa_postgate != nullptr;
}

}
