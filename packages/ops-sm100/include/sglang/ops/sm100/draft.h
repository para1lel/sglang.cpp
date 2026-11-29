#pragma once

#include "sglang/ops/sm100/draft_records.h"

#ifndef __cplusplus
typedef struct SglangOpsSm100DraftV1 SglangOpsSm100DraftV1;
#endif

struct SglangOpsSm100DraftV1 {
    uint32_t struct_size;
    int32_t (*prepare_draft_depth)(const SglangOpsSm100ContextV1* context,
                                   SglangOpsSm100DraftDepthScratchV1* scratch,
                                   const uint8_t* weights, int32_t tensor_parallel, void* stream,
                                   int32_t vocabulary_rows);
    int32_t (*project_draft_depth)(const SglangOpsSm100ContextV1* context,
                                   const SglangOpsSm100DraftDepthViewV1* scratch,
                                   const float* maxima, const SglangOpsSm100DraftDepthRowsV1* rows,
                                   int32_t count, void* stream, int32_t vocabulary_rows);
    int32_t (*score_draft_depth16)(const SglangOpsSm100ContextV1* context,
                                   const SglangOpsSm100DraftDepthViewV1* scratch,
                                   const float* maxima, const SglangOpsSm100DraftDepthRowsV1* rows,
                                   SglangOpsSm100LogitCandidateV1* const* winners, void* stream);
    int32_t (*try_seed_fc_sm100)(const SglangOpsSm100ContextV1* context,
                                 const SglangOpsSm100Bf16* weight, const SglangOpsSm100Bf16* input,
                                 int32_t height, int32_t width, SglangOpsSm100Bf16* output,
                                 void* stream);
    int32_t (*prepare)(const SglangOpsSm100ContextV1* context);
    int32_t (*project_fc)(const SglangOpsSm100ContextV1* context, const SglangOpsSm100Bf16* weight,
                          const SglangOpsSm100TextBf16ProjectionV1* rows, int32_t count,
                          void* stream);
    int32_t (*project_kv)(const SglangOpsSm100ContextV1* context, const uint8_t* key,
                          const SglangOpsSm100Bf16* key_scales, const uint8_t* value,
                          const SglangOpsSm100Bf16* value_scales,
                          const SglangOpsSm100TextFp8ProjectionV1* rows, int32_t count,
                          void* stream);
};
