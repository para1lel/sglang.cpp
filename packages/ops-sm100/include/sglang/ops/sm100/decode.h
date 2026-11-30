#pragma once

#include "sglang/ops/sm100/decode_records.h"
#include "sglang/ops/sm100/gdn_records.h"

#ifndef __cplusplus
typedef struct SglangOpsSm100DecodeV1 SglangOpsSm100DecodeV1;
#endif

struct SglangOpsSm100DecodeV1 {
    uint32_t struct_size;
    int32_t (*set_decode_position)(const SglangOpsSm100ContextV1* context, int32_t* position,
                                   int32_t value, void* stream, int32_t* rotary,
                                   int32_t rotary_value);
    int32_t (*advance_decode_position)(const SglangOpsSm100ContextV1* context, int32_t* position,
                                       int32_t* rotary, void* stream);
    int32_t (*decode_bf16_gdn_gates)(const SglangOpsSm100ContextV1* context,
                                     const SglangOpsSm100Bf16* weight_b,
                                     const SglangOpsSm100Bf16* weight_a,
                                     const SglangOpsSm100Bf16* input, int32_t rows, int32_t width,
                                     SglangOpsSm100Bf16* output_b, SglangOpsSm100Bf16* output_a,
                                     void* stream);
    int32_t (*decode_bf16_gdn_gates_local)(const SglangOpsSm100ContextV1* context,
                                           const SglangOpsSm100Bf16* weight_b,
                                           const SglangOpsSm100Bf16* weight_a,
                                           const SglangOpsSm100Bf16* input, int32_t rows,
                                           int32_t width, SglangOpsSm100Bf16* output_b,
                                           SglangOpsSm100Bf16* output_a, void* stream);
    int32_t (*try_verify_bf16_gdn_gates)(const SglangOpsSm100ContextV1* context,
                                         const SglangOpsSm100Bf16* weight_b,
                                         const SglangOpsSm100Bf16* weight_a,
                                         const SglangOpsSm100VerifyGdnGateRowV1* rows,
                                         int32_t count, void* stream);
    int32_t (*try_verify_bf16_gdn_gates_local)(const SglangOpsSm100ContextV1* context,
                                               const SglangOpsSm100Bf16* weight_b,
                                               const SglangOpsSm100Bf16* weight_a,
                                               const SglangOpsSm100VerifyGdnGateRowV1* rows,
                                               int32_t count, void* stream);
    int32_t (*decode_bf16_lm_head)(const SglangOpsSm100ContextV1* context,
                                   const SglangOpsSm100Bf16* weight,
                                   const SglangOpsSm100Bf16* input, int32_t rows, int32_t width,
                                   SglangOpsSm100Bf16* output, void* stream);
    int32_t (*quantize_draft_head_int8)(const SglangOpsSm100ContextV1* context,
                                        const SglangOpsSm100Bf16* input, int32_t rows,
                                        uint8_t* values, float* maxima, void* stream);
    int32_t (*decode_draft_head_int8)(const SglangOpsSm100ContextV1* context, const uint8_t* weight,
                                      const float* weight_maxima, const SglangOpsSm100Bf16* input,
                                      uint8_t* input_values, float* input_maximum,
                                      SglangOpsSm100Bf16* output, void* stream,
                                      int32_t vocabulary_rows);
    int32_t (*draft_argmax_wave)(const SglangOpsSm100ContextV1* context,
                                 const SglangOpsSm100DraftArgmaxRowsV1* rows, int32_t count,
                                 int32_t width, int32_t finite, void* stream);
    int32_t (*decode_draft_head_int8_batch)(const SglangOpsSm100ContextV1* context,
                                            const uint8_t* weight, const float* weight_maxima,
                                            const SglangOpsSm100DraftInt8ProjectionV1* rows,
                                            int32_t count, void* stream, int32_t vocabulary_rows);
    int32_t (*decode_bf16_lm_head_batch)(const SglangOpsSm100ContextV1* context,
                                         const SglangOpsSm100Bf16* weight, int32_t rows,
                                         int32_t width,
                                         const SglangOpsSm100TextBf16ProjectionV1* projections,
                                         void* stream);
    int32_t (*decode_quantize_fp8)(const SglangOpsSm100ContextV1* context,
                                   const SglangOpsSm100Bf16* input, int32_t width,
                                   const SglangOpsSm100TextFp8ActivationV1* output, void* stream);
    int32_t (*verify_quantize_fp8)(const SglangOpsSm100ContextV1* context,
                                   const SglangOpsSm100VerifyQuantizeRowsV1* rows, int32_t width,
                                   void* stream);
    int32_t (*verify_quantize_partial_fp8)(const SglangOpsSm100ContextV1* context,
                                           const SglangOpsSm100VerifyQuantizeRowsV1* rows,
                                           int32_t count, int32_t width, void* stream);
    int32_t (*verify_quantize_fp8_wide)(const SglangOpsSm100ContextV1* context,
                                        const SglangOpsSm100WideVerifyQuantizeRowsV1* rows,
                                        int32_t count, int32_t width, void* stream);
    int32_t (*verify_rms_quantize)(const SglangOpsSm100ContextV1* context,
                                   const SglangOpsSm100VerifyRmsQuantizeRowsV1* rows,
                                   const SglangOpsSm100Bf16* weight, void* stream);
    int32_t (*verify_rms_quantize_partial)(const SglangOpsSm100ContextV1* context,
                                           const SglangOpsSm100VerifyRmsQuantizeRowsV1* rows,
                                           int32_t count, const SglangOpsSm100Bf16* weight,
                                           void* stream);
    int32_t (*verify_rms_quantize_wide)(const SglangOpsSm100ContextV1* context,
                                        const SglangOpsSm100WideVerifyRmsQuantizeRowsV1* rows,
                                        int32_t count, const SglangOpsSm100Bf16* weight,
                                        void* stream);
    int32_t (*try_prefill_bf16_gdn_gates)(const SglangOpsSm100ContextV1* context,
                                          const SglangOpsSm100Bf16* weight_b,
                                          const SglangOpsSm100Bf16* weight_a,
                                          const SglangOpsSm100Bf16* input, int32_t rows,
                                          SglangOpsSm100Bf16* output_b,
                                          SglangOpsSm100Bf16* output_a, void* stream);
    int32_t (*try_prefill_bf16_gdn_gates_sm100)(const SglangOpsSm100ContextV1* context,
                                                const SglangOpsSm100Bf16* weight_b,
                                                const SglangOpsSm100Bf16* weight_a,
                                                const SglangOpsSm100Bf16* input, int32_t rows,
                                                SglangOpsSm100Bf16* output_b,
                                                SglangOpsSm100Bf16* output_a, void* scratch,
                                                uint64_t scratch_bytes, void* stream);
    int32_t (*try_prefill_bf16_gdn_gates_local)(const SglangOpsSm100ContextV1* context,
                                                const SglangOpsSm100Bf16* weight_b,
                                                const SglangOpsSm100Bf16* weight_a,
                                                const SglangOpsSm100Bf16* input, int32_t rows,
                                                SglangOpsSm100Bf16* output_b,
                                                SglangOpsSm100Bf16* output_a, void* stream);
    int32_t (*tensor_core_prefill_gdn_bf16)(
        const SglangOpsSm100ContextV1* context, int32_t rows, const SglangOpsSm100Bf16* qkv,
        const SglangOpsSm100Bf16* z, const SglangOpsSm100Bf16* b, const SglangOpsSm100Bf16* a,
        const SglangOpsSm100TextGdnWeightsV1* weights, const SglangOpsSm100TextGdnStateV1* state,
        SglangOpsSm100Bf16* workspace, SglangOpsSm100Float2* gates, SglangOpsSm100Bf16* output,
        void* stream, void* chunk_scratch, uint64_t chunk_bytes,
        const SglangOpsSm100TextGdnPrefillCheckpointsV1* checkpoints);
    int32_t (*tensor_core_prefill_gdn_fp8)(
        const SglangOpsSm100ContextV1* context, int32_t rows, const SglangOpsSm100Bf16* qkv,
        const SglangOpsSm100Bf16* z, const SglangOpsSm100Bf16* b, const SglangOpsSm100Bf16* a,
        const SglangOpsSm100TextGdnWeightsV1* weights, const SglangOpsSm100TextGdnStateV1* state,
        SglangOpsSm100Bf16* workspace, SglangOpsSm100Float2* gates,
        const SglangOpsSm100TextFp8ActivationV1* output, void* stream, void* chunk_scratch,
        uint64_t chunk_bytes, const SglangOpsSm100TextGdnPrefillCheckpointsV1* checkpoints);
    int32_t (*tensor_core_prefill_gdn_group)(const SglangOpsSm100ContextV1* context,
                                             const SglangOpsSm100GdnPrefillSegmentV1* segments,
                                             int32_t count,
                                             const SglangOpsSm100TextGdnWeightsV1* weights,
                                             void* stream);
    int32_t (*tensor_core_prefill_gqa)(const SglangOpsSm100ContextV1* context,
                                       const SglangOpsSm100Mxfp8KvCacheV1* cache,
                                       const SglangOpsSm100Mxfp8PageTableV1* pages,
                                       const SglangOpsSm100GqaPrefillRowsV1* rows,
                                       const SglangOpsSm100Bf16* queries,
                                       SglangOpsSm100Bf16* output, void* stream,
                                       const int32_t* device_position);
    int32_t (*try_prefill_gqa_postgate_quantize)(
        const SglangOpsSm100ContextV1* context, int32_t rows, const SglangOpsSm100Bf16* q_gate,
        const SglangOpsSm100Bf16* attention, const SglangOpsSm100TextFp8ActivationV1* activation,
        void* stream);
    int32_t (*tensor_core_prefill_rms_quantize)(const SglangOpsSm100ContextV1* context,
                                                const SglangOpsSm100Bf16* branch,
                                                SglangOpsSm100Bf16* residual,
                                                const SglangOpsSm100Bf16* weight, int32_t width,
                                                int32_t rows, SglangOpsSm100Bf16* normalized,
                                                const SglangOpsSm100TextFp8ActivationV1* activation,
                                                void* stream, int32_t launch);
    int32_t (*try_prefill_rms_quantize_vector)(const SglangOpsSm100ContextV1* context,
                                               const SglangOpsSm100Bf16* branch,
                                               SglangOpsSm100Bf16* residual,
                                               const SglangOpsSm100Bf16* weight,
                                               SglangOpsSm100Bf16* normalized,
                                               const SglangOpsSm100TextFp8ActivationV1* activation,
                                               void* stream);
    int32_t (*aligned_prefill_peer_norm)(const SglangOpsSm100ContextV1* context,
                                         const SglangOpsSm100PrefillPeerNormRowV1* row);
    int32_t (*prefill_peer_rms_quantize)(const SglangOpsSm100ContextV1* context,
                                         const SglangOpsSm100PrefillPeerNormRowV1* row,
                                         const SglangOpsSm100Bf16* peer, void* stream);
    int32_t (*tensor_core_decode_rms_project)(
        const SglangOpsSm100ContextV1* context, const SglangOpsSm100Bf16* branch,
        SglangOpsSm100Bf16* residual, const SglangOpsSm100Bf16* weight, int32_t width, int32_t rows,
        SglangOpsSm100Bf16* normalized, const SglangOpsSm100TextFp8ActivationV1* activation,
        const SglangOpsSm100TextFp8DecodeTargetV1* targets, int32_t count, void* stream);
    int32_t (*tensor_core_prefill_swiglu_quantize)(
        const SglangOpsSm100ContextV1* context, const SglangOpsSm100Bf16* gate,
        const SglangOpsSm100Bf16* up, int32_t width, int32_t rows,
        const SglangOpsSm100TextFp8ActivationV1* activation, void* stream);
    int32_t (*decode_gqa_preprocess)(const SglangOpsSm100ContextV1* context,
                                     const int32_t* position, const SglangOpsSm100Bf16* q_gate,
                                     const SglangOpsSm100Bf16* keys,
                                     const SglangOpsSm100Bf16* q_norm,
                                     const SglangOpsSm100Bf16* k_norm,
                                     SglangOpsSm100Bf16* rope_queries,
                                     SglangOpsSm100Bf16* rope_keys, void* stream);
    int32_t (*mrope_gqa_preprocess)(
        const SglangOpsSm100ContextV1* context, const SglangOpsSm100MropePositionV1* positions,
        int32_t rows, const SglangOpsSm100Bf16* q_gate, const SglangOpsSm100Bf16* keys,
        const SglangOpsSm100Bf16* q_norm, const SglangOpsSm100Bf16* k_norm,
        SglangOpsSm100Bf16* rope_queries, SglangOpsSm100Bf16* rope_keys, void* stream);
    int32_t (*prefill_gqa_queries)(const SglangOpsSm100ContextV1* context, int32_t position,
                                   const SglangOpsSm100MropePositionV1* positions, int32_t rows,
                                   const SglangOpsSm100Bf16* q_gate, const SglangOpsSm100Bf16* norm,
                                   SglangOpsSm100Bf16* queries, void* stream);
    int32_t (*mrope_gqa_preprocess_keys)(const SglangOpsSm100ContextV1* context,
                                         const SglangOpsSm100MropePositionV1* positions,
                                         int32_t rows, const SglangOpsSm100Bf16* keys,
                                         const SglangOpsSm100Bf16* k_norm,
                                         SglangOpsSm100Bf16* rope_keys, void* stream);
    int32_t (*decode_kv_append_device_position)(const SglangOpsSm100ContextV1* context,
                                                const SglangOpsSm100Mxfp8KvCacheV1* cache,
                                                const SglangOpsSm100Mxfp8PageTableV1* pages,
                                                const int32_t* position,
                                                const SglangOpsSm100Bf16* keys,
                                                const SglangOpsSm100Bf16* values, void* stream);
    int32_t (*decode_gqa_attention)(const SglangOpsSm100ContextV1* context,
                                    const SglangOpsSm100Mxfp8KvCacheV1* cache,
                                    const SglangOpsSm100Mxfp8PageTableV1* pages,
                                    const int32_t* position, const SglangOpsSm100Bf16* queries,
                                    SglangOpsSm100Bf16* output, void* stream);
    int32_t (*try_chunked_ordered_gqa)(const SglangOpsSm100ContextV1* context,
                                       const SglangOpsSm100Mxfp8KvCacheV1* cache,
                                       const SglangOpsSm100Mxfp8PageTableV1* pages,
                                       int32_t position, const SglangOpsSm100Bf16* queries,
                                       SglangOpsSm100Bf16* output,
                                       const SglangOpsSm100ExactGqaWorkspaceV1* workspace,
                                       void* stream);
    int32_t (*mtp_gqa_attention_batch)(const SglangOpsSm100ContextV1* context,
                                       const SglangOpsSm100DraftAttentionRowV1* rows, int32_t count,
                                       int32_t b200, void* stream);
    int32_t (*mtp_seed_project_kv)(const SglangOpsSm100ContextV1* context,
                                   const SglangOpsSm100Fp8WeightV1* key,
                                   const SglangOpsSm100Fp8WeightV1* value,
                                   const SglangOpsSm100TextFp8ActivationViewV1* input, int32_t rows,
                                   SglangOpsSm100Bf16* keys, SglangOpsSm100Bf16* values,
                                   void* stream);
    int32_t (*exact_decode_gqa_attention_host_position)(
        const SglangOpsSm100ContextV1* context, const SglangOpsSm100Mxfp8KvCacheV1* cache,
        const SglangOpsSm100Mxfp8PageTableV1* pages, int32_t position,
        const SglangOpsSm100Bf16* queries, SglangOpsSm100Bf16* output,
        const SglangOpsSm100ExactGqaWorkspaceV1* workspace, void* stream, uint64_t workspace_bytes,
        int32_t prefill);
    int32_t (*exact_decode_gqa_attention_device_position)(
        const SglangOpsSm100ContextV1* context, const SglangOpsSm100Mxfp8KvCacheV1* cache,
        const SglangOpsSm100Mxfp8PageTableV1* pages, const int32_t* position,
        const SglangOpsSm100Bf16* queries, SglangOpsSm100Bf16* output,
        const SglangOpsSm100ExactGqaWorkspaceV1* workspace, void* stream, uint64_t workspace_bytes);
    int32_t (*decode_kv_append_bound)(const SglangOpsSm100ContextV1* context,
                                      const SglangOpsSm100Mxfp8KvCacheV1* cache,
                                      const SglangOpsSm100Mxfp8PageTableV1* pages,
                                      const int32_t* position, const SglangOpsSm100Bf16* keys,
                                      const SglangOpsSm100Bf16* values, void* stream);
    int32_t (*exact_decode_gqa_attention_bound_cache)(
        const SglangOpsSm100ContextV1* context, const SglangOpsSm100Mxfp8KvCacheV1* cache,
        const SglangOpsSm100Mxfp8PageTableV1* pages, const int32_t* position,
        const SglangOpsSm100Bf16* queries, SglangOpsSm100Bf16* output,
        const SglangOpsSm100ExactGqaWorkspaceV1* workspace, void* stream);
    int32_t (*exact_decode_gqa_attention_bound)(
        const SglangOpsSm100ContextV1* context, const SglangOpsSm100Mxfp8KvCacheV1* cache,
        const SglangOpsSm100Mxfp8PageTableV1* pages, const int32_t* position,
        const SglangOpsSm100Bf16* queries, SglangOpsSm100Bf16* output,
        const SglangOpsSm100ExactGqaWorkspaceV1* workspace, void* stream, uint64_t workspace_bytes);
    int32_t (*vector_decode_gqa_attention_host_position)(
        const SglangOpsSm100ContextV1* context, const SglangOpsSm100Mxfp8KvCacheV1* cache,
        const SglangOpsSm100Mxfp8PageTableV1* pages, int32_t position,
        const SglangOpsSm100Bf16* queries, SglangOpsSm100Bf16* output,
        const SglangOpsSm100ExactGqaWorkspaceV1* workspace, void* stream);
    int32_t (*vector_decode_gqa_attention_bound)(
        const SglangOpsSm100ContextV1* context, const SglangOpsSm100Mxfp8KvCacheV1* cache,
        const SglangOpsSm100Mxfp8PageTableV1* pages, const int32_t* position,
        const SglangOpsSm100Bf16* queries, SglangOpsSm100Bf16* output,
        const SglangOpsSm100ExactGqaWorkspaceV1* workspace, void* stream);
    int32_t (*read_short_gqa_graph)(const SglangOpsSm100ContextV1* context,
                                    const SglangOpsSm100PagedDecodeLaneV1* reads,
                                    const int32_t* indices, int32_t rows, int32_t query_heads,
                                    void* stream);
    int32_t (*target_split_gqa_lane)(const SglangOpsSm100ContextV1* context,
                                     const SglangOpsSm100PagedDecodeLaneV1* lane, void* stream,
                                     int32_t end);
    int32_t (*target_split_gqa_bound_lane)(const SglangOpsSm100ContextV1* context,
                                           const SglangOpsSm100BoundPagedDecodeLaneV1* lane,
                                           void* stream, int32_t end);
    int32_t (*target_split_gqa_bound_batch)(const SglangOpsSm100ContextV1* context,
                                            const SglangOpsSm100BoundPagedDecodeLaneV1* lanes,
                                            int32_t count, int32_t end, void* stream);
    int32_t (*target_split_gqa_batch)(const SglangOpsSm100ContextV1* context,
                                      const SglangOpsSm100PagedDecodeLaneV1* lanes, int32_t count,
                                      int32_t end, void* stream);
    int32_t (*paged_decode_gqa_batch)(const SglangOpsSm100ContextV1* context,
                                      const SglangOpsSm100PagedDecodeLaneV1* lanes, int32_t count,
                                      void* stream);
    int32_t (*paged_decode_gqa_bound_batch)(const SglangOpsSm100ContextV1* context,
                                            const SglangOpsSm100BoundPagedDecodeLaneV1* lanes,
                                            int32_t count, void* stream);
    int32_t (*decode_fp8_project)(const SglangOpsSm100ContextV1* context,
                                  const SglangOpsSm100TextFp8ActivationViewV1* input,
                                  const SglangOpsSm100DecodeFp8ProjectionV1* projection,
                                  int32_t width, void* stream);
    int32_t (*decode_fp8_qkv)(const SglangOpsSm100ContextV1* context,
                              const SglangOpsSm100TextFp8ActivationViewV1* input,
                              const SglangOpsSm100DecodeFp8ProjectionV1* query,
                              const SglangOpsSm100DecodeFp8ProjectionV1* key,
                              const SglangOpsSm100DecodeFp8ProjectionV1* value, int32_t width,
                              void* stream);
    int32_t (*decode_fp8_gate_up)(const SglangOpsSm100ContextV1* context,
                                  const SglangOpsSm100TextFp8ActivationViewV1* input,
                                  const SglangOpsSm100DecodeFp8ProjectionV1* gate,
                                  const SglangOpsSm100DecodeFp8ProjectionV1* up, int32_t width,
                                  void* stream);
    int32_t (*prefill_peer_rms_quantize_rows)(const SglangOpsSm100ContextV1* context,
                                              const SglangOpsSm100PrefillPeerNormRowV1* row,
                                              const SglangOpsSm100Bf16* peer, int32_t rank,
                                              int32_t rows, int32_t vector, int32_t launch,
                                              void* stream);
};
