#pragma once

#include "sglang/ops/sm100/gdn_records.h"

#ifndef __cplusplus
typedef struct SglangOpsSm100AttentionV1 SglangOpsSm100AttentionV1;
#endif

struct SglangOpsSm100AttentionV1 {
    uint32_t struct_size;
    uint64_t (*text_gdn_workspace_bytes)(const SglangOpsSm100ContextV1* context,
                                         int32_t token_count);
    int32_t (*text_gdn_forward)(const SglangOpsSm100ContextV1* context, int32_t token_count,
                                const SglangOpsSm100TextGdnModeV1* mode,
                                const SglangOpsSm100Bf16* qkv, const SglangOpsSm100Bf16* z,
                                const SglangOpsSm100Bf16* b, const SglangOpsSm100Bf16* a,
                                const SglangOpsSm100TextGdnWeightsV1* weights,
                                const SglangOpsSm100TextGdnStateV1* state,
                                SglangOpsSm100Bf16* workspace, uint64_t workspace_bytes,
                                SglangOpsSm100Bf16* output, void* stream,
                                const SglangOpsSm100TextGdnPrefillCheckpointsV1* checkpoints);
    int32_t (*text_gqa_preprocess)(const SglangOpsSm100ContextV1* context, int32_t first_position,
                                   int32_t token_count, const SglangOpsSm100Bf16* q_gate,
                                   const SglangOpsSm100Bf16* keys, const SglangOpsSm100Bf16* q_norm,
                                   const SglangOpsSm100Bf16* k_norm,
                                   SglangOpsSm100Bf16* rope_queries, SglangOpsSm100Bf16* rope_keys,
                                   void* stream);
    int32_t (*text_gqa_preprocess_keys)(const SglangOpsSm100ContextV1* context,
                                        int32_t first_position, int32_t token_count,
                                        const SglangOpsSm100Bf16* keys,
                                        const SglangOpsSm100Bf16* k_norm,
                                        SglangOpsSm100Bf16* rope_keys, void* stream);
    int32_t (*text_gqa_postgate)(const SglangOpsSm100ContextV1* context, int32_t token_count,
                                 const SglangOpsSm100Bf16* q_gate,
                                 const SglangOpsSm100Bf16* attention, SglangOpsSm100Bf16* output,
                                 void* stream);
};
