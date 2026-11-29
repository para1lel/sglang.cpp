#pragma once

#include "sglang/ops/sm100/gqa_records.h"
#include "sglang/ops/sm100/text_records.h"

#ifndef __cplusplus
typedef struct SglangOpsSm100DraftInt8ProjectionV1 SglangOpsSm100DraftInt8ProjectionV1;
typedef struct SglangOpsSm100DraftArgmaxRowV1 SglangOpsSm100DraftArgmaxRowV1;
typedef struct SglangOpsSm100DraftArgmaxRowsV1 SglangOpsSm100DraftArgmaxRowsV1;
typedef struct SglangOpsSm100VerifyQuantizeRowV1 SglangOpsSm100VerifyQuantizeRowV1;
typedef struct SglangOpsSm100VerifyRmsQuantizeRowV1 SglangOpsSm100VerifyRmsQuantizeRowV1;
typedef struct SglangOpsSm100VerifyQuantizeRowsV1 SglangOpsSm100VerifyQuantizeRowsV1;
typedef struct SglangOpsSm100WideVerifyQuantizeRowsV1 SglangOpsSm100WideVerifyQuantizeRowsV1;
typedef struct SglangOpsSm100VerifyRmsQuantizeRowsV1 SglangOpsSm100VerifyRmsQuantizeRowsV1;
typedef struct SglangOpsSm100WideVerifyRmsQuantizeRowsV1 SglangOpsSm100WideVerifyRmsQuantizeRowsV1;
typedef struct SglangOpsSm100PrefillPeerNormRowV1 SglangOpsSm100PrefillPeerNormRowV1;
typedef struct SglangOpsSm100DraftAttentionRowV1 SglangOpsSm100DraftAttentionRowV1;
typedef struct SglangOpsSm100DecodeFp8ProjectionV1 SglangOpsSm100DecodeFp8ProjectionV1;
#endif

#ifdef __cplusplus
inline constexpr int32_t SGLANG_OPS_SM100_DRAFT_WAVE_ROWS_V1 = 4;
inline constexpr int32_t SGLANG_OPS_SM100_FUSED_VERIFY_ROWS_V1 = 5;
inline constexpr int32_t SGLANG_OPS_SM100_WIDE_VERIFY_ROWS_V1 = 160;
inline constexpr int32_t SGLANG_OPS_SM100_DECODE_HEAD_ROWS_V1 = 4;
inline constexpr int32_t SGLANG_OPS_SM100_RMS_ORDINARY_V1 = 0;
inline constexpr int32_t SGLANG_OPS_SM100_RMS_PACKED_GATE_UP_V1 = 1;
inline constexpr int32_t SGLANG_OPS_SM100_RMS_PREFETCH_DECODE_WEIGHTS_V1 = 2;
inline constexpr int32_t SGLANG_OPS_SM100_RMS_FULL_GROUP_PREFILL_V1 = 3;
#else
enum {
    SGLANG_OPS_SM100_DRAFT_WAVE_ROWS_V1 = 4,
    SGLANG_OPS_SM100_FUSED_VERIFY_ROWS_V1 = 5,
    SGLANG_OPS_SM100_WIDE_VERIFY_ROWS_V1 = 160,
    SGLANG_OPS_SM100_DECODE_HEAD_ROWS_V1 = 4,
};

enum {
    SGLANG_OPS_SM100_RMS_ORDINARY_V1 = 0,
    SGLANG_OPS_SM100_RMS_PACKED_GATE_UP_V1 = 1,
    SGLANG_OPS_SM100_RMS_PREFETCH_DECODE_WEIGHTS_V1 = 2,
    SGLANG_OPS_SM100_RMS_FULL_GROUP_PREFILL_V1 = 3,
};
#endif

struct SglangOpsSm100DraftInt8ProjectionV1 {
    const SglangOpsSm100Bf16* input;
    uint8_t* values;
    float* maximum;
    SglangOpsSm100Bf16* output;
};

struct SglangOpsSm100DraftArgmaxRowV1 {
    const SglangOpsSm100Bf16* logits;
    SglangOpsSm100LogitCandidateV1* scratch;
    SglangOpsSm100LogitCandidateV1* winner;
};

struct SglangOpsSm100DraftArgmaxRowsV1 {
    SglangOpsSm100DraftArgmaxRowV1 rows[SGLANG_OPS_SM100_DRAFT_WAVE_ROWS_V1];
};

struct SglangOpsSm100VerifyQuantizeRowV1 {
    const SglangOpsSm100Bf16* input;
    const SglangOpsSm100Bf16* up;
    SglangOpsSm100TextFp8ActivationV1 output;
};

struct SglangOpsSm100VerifyRmsQuantizeRowV1 {
    const SglangOpsSm100Bf16* branch;
    SglangOpsSm100Bf16* residual;
    SglangOpsSm100Bf16* normalized;
    SglangOpsSm100TextFp8ActivationV1 output;
};

struct SglangOpsSm100VerifyQuantizeRowsV1 {
    SglangOpsSm100VerifyQuantizeRowV1 entries[SGLANG_OPS_SM100_FUSED_VERIFY_ROWS_V1];
};

struct SglangOpsSm100WideVerifyQuantizeRowsV1 {
#ifdef __cplusplus
    static constexpr int32_t capacity = SGLANG_OPS_SM100_WIDE_VERIFY_ROWS_V1;
#endif
    SglangOpsSm100VerifyQuantizeRowV1 entries[SGLANG_OPS_SM100_WIDE_VERIFY_ROWS_V1];
};

struct SglangOpsSm100VerifyRmsQuantizeRowsV1 {
    SglangOpsSm100VerifyRmsQuantizeRowV1 entries[SGLANG_OPS_SM100_FUSED_VERIFY_ROWS_V1];
};

struct SglangOpsSm100WideVerifyRmsQuantizeRowsV1 {
#ifdef __cplusplus
    static constexpr int32_t capacity = SGLANG_OPS_SM100_WIDE_VERIFY_ROWS_V1;
#endif
    SglangOpsSm100VerifyRmsQuantizeRowV1 entries[SGLANG_OPS_SM100_WIDE_VERIFY_ROWS_V1];
};

struct SglangOpsSm100PrefillPeerNormRowV1 {
    const SglangOpsSm100Bf16* branch;
    SglangOpsSm100Bf16* residual;
    const SglangOpsSm100Bf16* gain;
    SglangOpsSm100Bf16* normalized;
    SglangOpsSm100TextFp8ActivationV1 activation;
};

struct SglangOpsSm100DraftAttentionRowV1 {
    SglangOpsSm100Mxfp8KvCacheV1 cache;
#ifdef __cplusplus
    SglangOpsSm100Mxfp8PageTableV1 pages{};
    int32_t position = 0;
    const SglangOpsSm100Bf16* queries = nullptr;
    SglangOpsSm100Bf16* output = nullptr;
    SglangOpsSm100ExactGqaWorkspaceV1 workspace{};
#else
    SglangOpsSm100Mxfp8PageTableV1 pages;
    int32_t position;
    const SglangOpsSm100Bf16* queries;
    SglangOpsSm100Bf16* output;
    SglangOpsSm100ExactGqaWorkspaceV1 workspace;
#endif
};

struct SglangOpsSm100DecodeFp8ProjectionV1 {
    const uint8_t* values;
    const SglangOpsSm100Bf16* scales;
    SglangOpsSm100Bf16* output;
    int32_t rows;
};
