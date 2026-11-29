#pragma once

#include "sglang/ops/sm100/gqa_long_records.h"
#include "sglang/ops/sm100/text_records.h"

#ifndef __cplusplus
typedef struct SglangOpsSm100LongDecodeShapeV1 SglangOpsSm100LongDecodeShapeV1;
#endif

struct SglangOpsSm100LongDecodeShapeV1 {
    int32_t splits;
};

#ifndef __cplusplus
typedef struct SglangOpsSm100GqaV1 SglangOpsSm100GqaV1;
#endif

struct SglangOpsSm100GqaV1 {
    uint32_t struct_size;
    int32_t (*gqa_geometry_valid)(const SglangOpsSm100ContextV1* context,
                                  const SglangOpsSm100GqaGeometryV1* geometry);
    int32_t (*gqa_geometry_matches)(const SglangOpsSm100ContextV1* context,
                                    const SglangOpsSm100GqaGeometryV1* geometry,
                                    const SglangOpsSm100Mxfp8KvCacheV1* cache);
    int32_t (*gqa_head_pairs)(const SglangOpsSm100ContextV1* context,
                              const SglangOpsSm100Mxfp8KvCacheV1* cache);
    int32_t (*mxfp8_kv_append)(const SglangOpsSm100ContextV1* context,
                               const SglangOpsSm100Mxfp8KvCacheV1* cache,
                               const SglangOpsSm100Mxfp8PageTableV1* pages, int32_t first_position,
                               int32_t token_count, const void* keys, const void* values,
                               void* stream, const SglangOpsSm100GqaGeometryV1* geometry);
    int32_t (*mxfp8_gqa_attention)(const SglangOpsSm100ContextV1* context,
                                   const SglangOpsSm100Mxfp8KvCacheV1* cache,
                                   const SglangOpsSm100Mxfp8PageTableV1* pages,
                                   int32_t valid_tokens, int32_t first_query_position,
                                   int32_t query_count, const void* queries, void* output,
                                   void* stream, const SglangOpsSm100GqaGeometryV1* geometry);
    int32_t (*decode_gqa_preprocess)(const SglangOpsSm100ContextV1* context,
                                     const int32_t* position, const void* q_gate, const void* keys,
                                     const void* q_norm, const void* k_norm, void* rope_queries,
                                     void* rope_keys, void* stream,
                                     const SglangOpsSm100GqaGeometryV1* geometry);
    int32_t (*mrope_gqa_preprocess)(const SglangOpsSm100ContextV1* context,
                                    const SglangOpsSm100MropePositionV1* positions, int32_t rows,
                                    const void* q_gate, const void* keys, const void* q_norm,
                                    const void* k_norm, void* rope_queries, void* rope_keys,
                                    void* stream, const SglangOpsSm100GqaGeometryV1* geometry);
    int32_t (*prefill_gqa_queries)(const SglangOpsSm100ContextV1* context, int32_t position,
                                   const SglangOpsSm100MropePositionV1* positions, int32_t rows,
                                   const void* q_gate, const void* norm, void* queries,
                                   void* stream, const SglangOpsSm100GqaGeometryV1* geometry);
    int32_t (*mrope_gqa_preprocess_keys)(const SglangOpsSm100ContextV1* context,
                                         const SglangOpsSm100MropePositionV1* positions,
                                         int32_t rows, const void* keys, const void* k_norm,
                                         void* rope_keys, void* stream,
                                         const SglangOpsSm100GqaGeometryV1* geometry);
    int32_t (*try_prefill_gqa_postgate_quantize)(
        const SglangOpsSm100ContextV1* context, int32_t rows, const void* q_gate,
        const void* attention, const SglangOpsSm100TextFp8ActivationV1* activation, void* stream,
        const SglangOpsSm100GqaGeometryV1* geometry);
    int32_t (*short_verify_supported)(const SglangOpsSm100ContextV1* context,
                                      const SglangOpsSm100PagedDecodeLaneV1* lanes, int32_t count);
    int32_t (*short_verify_gqa)(const SglangOpsSm100ContextV1* context,
                                const SglangOpsSm100PagedDecodeLaneV1* lanes, int32_t count,
                                void* stream);
    int32_t (*short_verify_gqa_shared_shared)(const SglangOpsSm100ContextV1* context,
                                              const SglangOpsSm100PagedDecodeLaneV1* lanes,
                                              const void* const* requests, int32_t count,
                                              void* stream);
    int32_t (*short_verify_gqa_shared_gathered)(const SglangOpsSm100ContextV1* context,
                                                const SglangOpsSm100PagedDecodeLaneV1* device_lanes,
                                                const int32_t* indices, const void* const* requests,
                                                int32_t count,
                                                const SglangOpsSm100GqaGeometryV1* geometry,
                                                void* stream);
    int32_t (*text_gqa_preprocess)(const SglangOpsSm100ContextV1* context, int32_t first_position,
                                   int32_t token_count, const void* q_gate, const void* keys,
                                   const void* q_norm, const void* k_norm, void* rope_queries,
                                   void* rope_keys, void* stream,
                                   const SglangOpsSm100GqaGeometryV1* geometry);
    int32_t (*text_gqa_preprocess_keys)(const SglangOpsSm100ContextV1* context,
                                        int32_t first_position, int32_t token_count,
                                        const void* keys, const void* k_norm, void* rope_keys,
                                        void* stream, const SglangOpsSm100GqaGeometryV1* geometry);
    int32_t (*text_gqa_postgate)(const SglangOpsSm100ContextV1* context, int32_t token_count,
                                 const void* q_gate, const void* attention, void* output,
                                 void* stream, const SglangOpsSm100GqaGeometryV1* geometry);
    int32_t (*tensor_core_multirow_prefill_gqa)(const SglangOpsSm100ContextV1* context,
                                                const SglangOpsSm100Mxfp8KvCacheV1* cache,
                                                const SglangOpsSm100Mxfp8PageTableV1* pages,
                                                int32_t position, int32_t rows, const void* queries,
                                                void* output, void* stream,
                                                const SglangOpsSm100GqaGeometryV1* geometry);
    int32_t (*mtp_gqa_attention)(const SglangOpsSm100ContextV1* context,
                                 const SglangOpsSm100Mxfp8KvCacheV1* cache,
                                 const SglangOpsSm100Mxfp8PageTableV1* pages, int32_t position,
                                 const void* queries, void* output,
                                 const SglangOpsSm100ExactGqaWorkspaceV1* workspace, void* stream,
                                 const SglangOpsSm100GqaGeometryV1* geometry);
    int32_t (*supports_eager_wide_split)(const SglangOpsSm100ContextV1* context, int32_t position);
    int32_t (*valid_buffers)(const SglangOpsSm100ContextV1* context,
                             const SglangOpsSm100PagedDecodeBuffersV1* buffers);
    int32_t (*split_variant)(const SglangOpsSm100ContextV1* context,
                             const SglangOpsSm100PagedDecodeLaneV1* lanes, int32_t count,
                             int32_t end, int32_t allow_reuse);
    int32_t (*long_decode_status)(const SglangOpsSm100ContextV1* context, int32_t status);
    int32_t (*launch_long_decode_eager)(const SglangOpsSm100ContextV1* context,
                                        SglangOpsSm100LongGqaBatchV1* batch, int32_t requests,
                                        void* stream);
    SglangOpsSm100LongDecodeShapeV1 (*long_decode_shape)(const SglangOpsSm100ContextV1* context,
                                                         const SglangOpsSm100LongGqaBatchV1* batch,
                                                         int32_t requests);
    int32_t (*prepare_long_decode_binding)(const SglangOpsSm100ContextV1* context,
                                           SglangOpsSm100LongGqaGraphBindingV1* binding);
    int32_t (*launch_long_decode_bound)(const SglangOpsSm100ContextV1* context,
                                        SglangOpsSm100BoundLongGqaBatchV1* batch, int32_t requests,
                                        int32_t kv_heads, SglangOpsSm100LongDecodeShapeV1 shape,
                                        void* stream);
    int32_t (*combine_long_decode_eager)(const SglangOpsSm100ContextV1* context,
                                         const SglangOpsSm100LongGqaBatchV1* batch,
                                         int32_t requests, int32_t splits, void* stream);
    int32_t (*combine_long_decode_bound)(const SglangOpsSm100ContextV1* context,
                                         const SglangOpsSm100BoundLongGqaBatchV1* batch,
                                         int32_t requests, int32_t kv_heads, int32_t splits,
                                         void* stream);
    int32_t (*target_split_gqa_graph)(const SglangOpsSm100ContextV1* context,
                                      const SglangOpsSm100BoundPagedDecodeLaneV1* lanes,
                                      int32_t count, int32_t variant, int32_t kv_heads,
                                      void* stream);
};
