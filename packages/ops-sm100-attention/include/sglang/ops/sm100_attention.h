#pragma once

#include "sglang/ops/sm100.h"

#define SGLANG_OPS_SM100_ATTENTION_CAPABILITY "sglang.ops.cuda.sm100.attention"
#define SGLANG_OPS_SM100_ATTENTION_VERSION "1.0.0"

#ifndef __cplusplus
typedef struct SglangOpsSm100AttentionDecodeV1 SglangOpsSm100AttentionDecodeV1;
#endif

struct SglangOpsSm100AttentionDecodeV1 {
    uint32_t struct_size;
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
};

#ifndef __cplusplus
typedef struct SglangOpsSm100AttentionTextV1 SglangOpsSm100AttentionTextV1;
#endif

struct SglangOpsSm100AttentionTextV1 {
    uint32_t struct_size;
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

#ifndef __cplusplus
typedef struct SglangOpsSm100AttentionVerifyV1 SglangOpsSm100AttentionVerifyV1;
#endif

struct SglangOpsSm100AttentionVerifyV1 {
    uint32_t struct_size;
    int32_t (*cache_covers)(const SglangOpsSm100ContextV1* context,
                            const SglangOpsSm100Mxfp8KvCacheV1* cache,
                            const SglangOpsSm100Mxfp8PageTableV1* pages, int64_t token_count);
    int32_t (*gqa_verify_preprocess_eager)(const SglangOpsSm100ContextV1* context,
                                           const SglangOpsSm100GqaVerifyPreprocessEagerV1* batch,
                                           int32_t count, const void* q_norm, const void* k_norm,
                                           void* stream,
                                           const SglangOpsSm100GqaGeometryV1* geometry);
    int32_t (*gqa_verify_preprocess_graph)(const SglangOpsSm100ContextV1* context,
                                           const SglangOpsSm100GqaVerifyPreprocessGraphV1* batch,
                                           int32_t count, const void* q_norm, const void* k_norm,
                                           void* stream,
                                           const SglangOpsSm100GqaGeometryV1* geometry);
    int32_t (*gqa_verify_append_eager)(const SglangOpsSm100ContextV1* context,
                                       const SglangOpsSm100GqaVerifyAppendEagerV1* batch,
                                       int32_t count, void* stream);
    int32_t (*gqa_verify_append_graph)(const SglangOpsSm100ContextV1* context,
                                       const SglangOpsSm100GqaVerifyAppendGraphV1* batch,
                                       int32_t count, void* stream);
    int32_t (*gqa_verify_postgate_eager)(const SglangOpsSm100ContextV1* context,
                                         const SglangOpsSm100GqaVerifyGateEagerV1* batch,
                                         int32_t count, void* stream,
                                         const SglangOpsSm100GqaGeometryV1* geometry);
    int32_t (*gqa_verify_postgate_graph)(const SglangOpsSm100ContextV1* context,
                                         const SglangOpsSm100GqaVerifyGateGraphV1* batch,
                                         int32_t count, void* stream,
                                         const SglangOpsSm100GqaGeometryV1* geometry);
    int32_t (*gqa_verify_preprocess_bound)(const SglangOpsSm100ContextV1* context,
                                           const SglangOpsSm100GqaVerifyPreprocessGraphV1* batch,
                                           int32_t rows, const int32_t* rotary,
                                           const SglangOpsSm100GqaGeometryV1* geometry,
                                           const void* q_norm, const void* k_norm, void* stream);
    int32_t (*gqa_verify_append_bound)(const SglangOpsSm100ContextV1* context,
                                       const SglangOpsSm100GqaVerifyAppendGraphV1* batch,
                                       const SglangOpsSm100PagedDecodeLaneV1* reads, int32_t rows,
                                       int32_t kv_heads, void* stream);
    int32_t (*draft_verify_preprocess_keys)(const SglangOpsSm100ContextV1* context,
                                            const SglangOpsSm100GqaVerifyPreprocessEagerV1* batch,
                                            int32_t count, const void* k_norm, void* stream,
                                            const SglangOpsSm100GqaGeometryV1* geometry);
    int32_t (*target_short_split_gqa)(const SglangOpsSm100ContextV1* context,
                                      const SglangOpsSm100PagedDecodeLaneV1* lanes, int32_t count,
                                      void* stream);
    int32_t (*target_short_split_gqa_bound)(const SglangOpsSm100ContextV1* context,
                                            const SglangOpsSm100BoundPagedDecodeLaneV1* lanes,
                                            int32_t count, int32_t kv_heads, void* stream);
};

#ifndef __cplusplus
typedef struct SglangOpsSm100AttentionProviderV1 SglangOpsSm100AttentionProviderV1;
#endif

struct SglangOpsSm100AttentionProviderV1 {
    uint32_t struct_size;
    const SglangOpsSm100GqaV1* gqa;
    const SglangOpsSm100PrefillV1* prefill;
    const SglangOpsSm100AttentionDecodeV1* decode;
    const SglangOpsSm100AttentionTextV1* text;
    const SglangOpsSm100AttentionVerifyV1* verify;
};
