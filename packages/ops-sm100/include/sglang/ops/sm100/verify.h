#pragma once

#include "sglang/ops/sm100/verify_records.h"

#ifndef __cplusplus
typedef struct SglangOpsSm100VerifyV1 SglangOpsSm100VerifyV1;
#endif

struct SglangOpsSm100VerifyV1 {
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
    int32_t (*normalize_draft_inputs)(const SglangOpsSm100ContextV1* context,
                                      const SglangOpsSm100DraftRmsInputRowsV1* rows,
                                      const void* embedding_weight, const void* hidden_weight,
                                      int32_t count, void* stream);
    int32_t (*normalize_draft_output)(const SglangOpsSm100ContextV1* context,
                                      const SglangOpsSm100DraftRmsRowsV1* rows, const void* weight,
                                      int32_t count, void* stream);
    int32_t (*draft_verify_preprocess_keys)(const SglangOpsSm100ContextV1* context,
                                            const SglangOpsSm100GqaVerifyPreprocessEagerV1* batch,
                                            int32_t count, const void* k_norm, void* stream,
                                            const SglangOpsSm100GqaGeometryV1* geometry);
    int32_t (*pack_tc_vocab_rms)(const SglangOpsSm100ContextV1* context,
                                 const SglangOpsSm100TcVocabRmsRowsV1* rows, const void* weight,
                                 void* packed, void* stream);
    int32_t (*target_short_split_gqa)(const SglangOpsSm100ContextV1* context,
                                      const SglangOpsSm100PagedDecodeLaneV1* lanes, int32_t count,
                                      void* stream);
    int32_t (*target_short_split_gqa_bound)(const SglangOpsSm100ContextV1* context,
                                            const SglangOpsSm100BoundPagedDecodeLaneV1* lanes,
                                            int32_t count, int32_t kv_heads, void* stream);
};
