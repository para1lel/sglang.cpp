#ifndef SGLANG_MODEL_DEP_BATCH_API_H
#define SGLANG_MODEL_DEP_BATCH_API_H

#include "sglang/model_batch_api.h"

#ifndef __cplusplus
typedef struct SglangModelDepOptionsV1 SglangModelDepOptionsV1;
typedef struct SglangModelDepLanePlanV1 SglangModelDepLanePlanV1;
typedef struct SglangModelDepRankPlanV1 SglangModelDepRankPlanV1;
typedef struct SglangModelDepStepV1 SglangModelDepStepV1;
typedef struct SglangModelDepBatchV1 SglangModelDepBatchV1;
typedef struct SglangModelDepMediaSpanV1 SglangModelDepMediaSpanV1;
#endif

#define SGLANG_MODEL_DEP_RANKS INT32_C(4)
#define SGLANG_MODEL_DEP_PAGE_TOKENS INT32_C(256)
#define SGLANG_MODEL_DEP_MAX_PAGES (INT32_MAX / SGLANG_MODEL_DEP_PAGE_TOKENS)
#define SGLANG_MODEL_DEP_PAGE_BYTES INT32_C(227840)
#define SGLANG_MODEL_DEP_PREFILL INT32_C(0)
#define SGLANG_MODEL_DEP_DECODE INT32_C(1)
#define SGLANG_MODEL_DEP_DECODE_GRAPHS UINT64_C(1)
#define SGLANG_MODEL_DEP_MEDIA_ROOTS INT32_C(32)
#define SGLANG_MODEL_DEP_MEDIA_CAPTURES INT32_C(2)

struct SglangModelDepMediaCaptureV1 {
    int32_t slot;
    int32_t replay_begin;
};

struct SglangModelDepMediaReplayV1 {
    int32_t restore_slot;
    struct SglangModelDepMediaCaptureV1 capture[SGLANG_MODEL_DEP_MEDIA_CAPTURES];
};

struct SglangModelDepOptionsV1 {
    int32_t page_tokens;
    int32_t page_capacity;
    int32_t max_lanes;
    int32_t max_target_rows;
    int32_t mtp_steps;
    int32_t cuda_graphs;
};

struct SglangModelDepLanePlanV1 {
    int32_t lane;
    int32_t phase;
    int32_t begin;
    int32_t end;
    int32_t prefix_hit;
    int32_t replay_begin;
    const int32_t* pages;
    size_t page_count;
};

struct SglangModelDepRankPlanV1 {
    int32_t rank;
    const SglangModelDepLanePlanV1* lanes;
    size_t lane_count;
};

struct SglangModelDepStepV1 {
    int32_t committed_end;
    int32_t draft_rows;
    const SglangModelStepV1* output;
};

#ifdef __cplusplus
using SglangModelDepStepSinkV1 = int (*)(void*, int32_t, int32_t, const SglangModelDepStepV1*);
#else
typedef int (*SglangModelDepStepSinkV1)(void*, int32_t rank, int32_t lane,
                                        const SglangModelDepStepV1*);
#endif

struct SglangModelDepMediaSpanV1 {
    int32_t offset;
    int32_t length;
    uint8_t digest[32];
};

#ifdef __cplusplus
using SglangModelDepMediaSpanSinkV1 = int (*)(void*, const SglangModelDepMediaSpanV1*);
#else
typedef int (*SglangModelDepMediaSpanSinkV1)(void*, const SglangModelDepMediaSpanV1*);
#endif

struct SglangModelDepBatchV1 {
    SglangModelBatchV1 base;
    int (*session_create_dep)(void*, const SglangModelDepOptionsV1*, SglangModelBatchSessionV1**,
                              SglangErrorV1*);
    int (*admit_rank)(SglangModelBatchSessionV1*, int32_t rank, int32_t lane,
                      const SglangModelRequestV1*, int32_t hit, int32_t replay_begin,
                      SglangErrorV1*);
    int (*cancel_rank)(SglangModelBatchSessionV1*, int32_t rank, int32_t lane, SglangErrorV1*);
    int (*advance_wave)(SglangModelBatchSessionV1*, uint64_t, const SglangModelDepRankPlanV1*,
                        size_t, SglangModelDepStepSinkV1, void*, SglangErrorV1*);
    uint64_t capabilities;
    int (*media_spans)(void*, const SglangModelMediaV1*, SglangModelTokensV1,
                       SglangModelDepMediaSpanSinkV1, void*, SglangErrorV1*);
    int (*session_create_dep_planned)(void*, SglangModelDepOptionsV1*, SglangModelBatchSessionV1**,
                                      SglangErrorV1*);
    int (*admit_media_rank)(SglangModelBatchSessionV1*, int32_t rank, int32_t lane,
                            const SglangModelRequestV1*, int32_t hit, int32_t replay_begin,
                            const struct SglangModelDepMediaReplayV1*, SglangErrorV1*);
};
#endif
