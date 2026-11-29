#include "sglang/ops_sm100_attention/detail/api/tables.h"

#include "sglang/text_attention.h"

namespace sglang {
namespace {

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

namespace sglang::ops_sm100_attention {

constinit const SglangOpsSm100AttentionTextV1 text_table{
    .struct_size = sizeof(SglangOpsSm100AttentionTextV1),
    .text_gqa_preprocess = sglang::submit_text_gqa_preprocess,
    .text_gqa_preprocess_keys = sglang::submit_text_gqa_preprocess_keys,
    .text_gqa_postgate = sglang::submit_text_gqa_postgate,
};

}
