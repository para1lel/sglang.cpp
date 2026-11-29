#pragma once

#include "sglang/ops/sm100/gdn_records.h"

#ifndef __cplusplus
typedef struct SglangOpsSm100GdnV1 SglangOpsSm100GdnV1;
#endif

struct SglangOpsSm100GdnV1 {
    uint32_t struct_size;
    uint64_t (*text_gdn_local_chunk_scratch_bytes)(const SglangOpsSm100ContextV1* context,
                                                   int32_t rows);
    uint64_t (*text_gdn_local_history_bytes)(const SglangOpsSm100ContextV1* context);
    uint64_t (*text_gdn_local_recurrent_bytes)(const SglangOpsSm100ContextV1* context);
    uint64_t (*text_gdn_local_workspace_bytes)(const SglangOpsSm100ContextV1* context,
                                               int32_t rows);
    int32_t (*text_gdn_forward_local)(const SglangOpsSm100ContextV1* context, int32_t token_count,
                                      const SglangOpsSm100TextGdnModeV1* mode,
                                      const SglangOpsSm100Bf16* qkv, const SglangOpsSm100Bf16* z,
                                      const SglangOpsSm100Bf16* b, const SglangOpsSm100Bf16* a,
                                      const SglangOpsSm100TextGdnWeightsV1* weights,
                                      const SglangOpsSm100TextGdnStateV1* state,
                                      SglangOpsSm100Bf16* workspace, uint64_t workspace_bytes,
                                      SglangOpsSm100Bf16* output, void* stream,
                                      const SglangOpsSm100TextGdnPrefillCheckpointsV1* checkpoints);
    int32_t (*try_prefill_bf16_gdn_gates_sm100_local)(const SglangOpsSm100ContextV1* context,
                                                      const SglangOpsSm100Bf16* weight_b,
                                                      const SglangOpsSm100Bf16* weight_a,
                                                      const SglangOpsSm100Bf16* input, int32_t rows,
                                                      SglangOpsSm100Bf16* output_b,
                                                      SglangOpsSm100Bf16* output_a, void* scratch,
                                                      uint64_t scratch_bytes, void* stream);
    int32_t (*tensor_core_prefill_gdn_local_bf16)(
        const SglangOpsSm100ContextV1* context, int32_t rows, const SglangOpsSm100Bf16* qkv,
        const SglangOpsSm100Bf16* z, const SglangOpsSm100Bf16* b, const SglangOpsSm100Bf16* a,
        const SglangOpsSm100TextGdnWeightsV1* weights, const SglangOpsSm100TextGdnStateV1* state,
        SglangOpsSm100Bf16* workspace, SglangOpsSm100Float2* gates, SglangOpsSm100Bf16* output,
        void* stream, void* chunk_scratch, uint64_t chunk_bytes,
        const SglangOpsSm100TextGdnPrefillCheckpointsV1* checkpoints);
    int32_t (*tensor_core_prefill_gdn_local_fp8)(
        const SglangOpsSm100ContextV1* context, int32_t rows, const SglangOpsSm100Bf16* qkv,
        const SglangOpsSm100Bf16* z, const SglangOpsSm100Bf16* b, const SglangOpsSm100Bf16* a,
        const SglangOpsSm100TextGdnWeightsV1* weights, const SglangOpsSm100TextGdnStateV1* state,
        SglangOpsSm100Bf16* workspace, SglangOpsSm100Float2* gates,
        const SglangOpsSm100TextFp8ActivationV1* output, void* stream, void* chunk_scratch,
        uint64_t chunk_bytes, const SglangOpsSm100TextGdnPrefillCheckpointsV1* checkpoints);
    int32_t (*tensor_core_prefill_gdn_group_local)(
        const SglangOpsSm100ContextV1* context, const SglangOpsSm100GdnPrefillSegmentV1* segments,
        int32_t count, const SglangOpsSm100TextGdnWeightsV1* weights, void* stream);
};
