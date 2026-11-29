#include "sglang/ops_sm100/detail/api/tables.h"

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

}
}

namespace sglang::ops_sm100 {

SglangOpsSm100AttentionV1 compose_attention_table(const SglangOpsSm100AttentionTextV1& attention) {
    return {
        .struct_size = sizeof(SglangOpsSm100AttentionV1),
        .text_gdn_workspace_bytes = sglang::submit_text_gdn_workspace_bytes,
        .text_gdn_forward = sglang::submit_text_gdn_forward,
        .text_gqa_preprocess = attention.text_gqa_preprocess,
        .text_gqa_preprocess_keys = attention.text_gqa_preprocess_keys,
        .text_gqa_postgate = attention.text_gqa_postgate,
    };
}
}
