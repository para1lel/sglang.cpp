#include "tables.h"

#include "sglang/text_attention.h"

namespace sglang {
namespace {

uint64_t submit_text_gdn_workspace_bytes([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                         int32_t token_count) {
    return text_gdn_workspace_bytes(token_count);
}

int32_t submit_text_gdn_forward([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                int32_t token_count, const SglangOpsSm100TextGdnModeV1* mode,
                                const SglangOpsSm100Bf16* qkv, const SglangOpsSm100Bf16* z,
                                const SglangOpsSm100Bf16* b, const SglangOpsSm100Bf16* a,
                                const SglangOpsSm100TextGdnWeightsV1* weights,
                                const SglangOpsSm100TextGdnStateV1* state,
                                SglangOpsSm100Bf16* workspace, uint64_t workspace_bytes,
                                SglangOpsSm100Bf16* output, void* stream,
                                const SglangOpsSm100TextGdnPrefillCheckpointsV1* checkpoints) {
    return text_gdn_forward(token_count, static_cast<TextGdnMode>(*mode), qkv, z, b, a, *weights,
                            *state, workspace, workspace_bytes, output,
                            static_cast<cudaStream_t>(stream), *checkpoints);
}

int32_t submit_text_gqa_preprocess([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                   int32_t first_position, int32_t token_count,
                                   const SglangOpsSm100Bf16* q_gate, const SglangOpsSm100Bf16* keys,
                                   const SglangOpsSm100Bf16* q_norm,
                                   const SglangOpsSm100Bf16* k_norm,
                                   SglangOpsSm100Bf16* rope_queries, SglangOpsSm100Bf16* rope_keys,
                                   void* stream) {
    return text_gqa_preprocess(first_position, token_count, q_gate, keys, q_norm, k_norm,
                               rope_queries, rope_keys, static_cast<cudaStream_t>(stream));
}

int32_t submit_text_gqa_preprocess_keys([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                        int32_t first_position, int32_t token_count,
                                        const SglangOpsSm100Bf16* keys,
                                        const SglangOpsSm100Bf16* k_norm,
                                        SglangOpsSm100Bf16* rope_keys, void* stream) {
    return text_gqa_preprocess_keys(first_position, token_count, keys, k_norm, rope_keys,
                                    static_cast<cudaStream_t>(stream));
}

int32_t submit_text_gqa_postgate([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                 int32_t token_count, const SglangOpsSm100Bf16* q_gate,
                                 const SglangOpsSm100Bf16* attention, SglangOpsSm100Bf16* output,
                                 void* stream) {
    return text_gqa_postgate(token_count, q_gate, attention, output,
                             static_cast<cudaStream_t>(stream));
}

}
}

namespace sglang::ops_sm100 {

constinit const SglangOpsSm100AttentionV1 attention_table{
    .struct_size = sizeof(SglangOpsSm100AttentionV1),
    .text_gdn_workspace_bytes = sglang::submit_text_gdn_workspace_bytes,
    .text_gdn_forward = sglang::submit_text_gdn_forward,
    .text_gqa_preprocess = sglang::submit_text_gqa_preprocess,
    .text_gqa_preprocess_keys = sglang::submit_text_gqa_preprocess_keys,
    .text_gqa_postgate = sglang::submit_text_gqa_postgate,
};

}
