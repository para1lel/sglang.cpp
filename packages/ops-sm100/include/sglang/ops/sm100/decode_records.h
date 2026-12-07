#pragma once

#include "sglang/ops/sm100/gqa_records.h"
#include "sglang/ops/sm100/text_records.h"

inline constexpr int32_t SGLANG_OPS_SM100_DRAFT_WAVE_ROWS_V1 = 4;
inline constexpr int32_t SGLANG_OPS_SM100_FUSED_VERIFY_ROWS_V1 = 5;
inline constexpr int32_t SGLANG_OPS_SM100_WIDE_VERIFY_ROWS_V1 = 160;
inline constexpr int32_t SGLANG_OPS_SM100_DECODE_HEAD_ROWS_V1 = 4;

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
    static constexpr int32_t capacity = SGLANG_OPS_SM100_WIDE_VERIFY_ROWS_V1;
    SglangOpsSm100VerifyQuantizeRowV1 entries[SGLANG_OPS_SM100_WIDE_VERIFY_ROWS_V1];
};

struct SglangOpsSm100VerifyRmsQuantizeRowsV1 {
    SglangOpsSm100VerifyRmsQuantizeRowV1 entries[SGLANG_OPS_SM100_FUSED_VERIFY_ROWS_V1];
};

struct SglangOpsSm100WideVerifyRmsQuantizeRowsV1 {
    static constexpr int32_t capacity = SGLANG_OPS_SM100_WIDE_VERIFY_ROWS_V1;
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
    SglangOpsSm100Mxfp8PageTableV1 pages{};
    int32_t position = 0;
    const SglangOpsSm100Bf16* queries = nullptr;
    SglangOpsSm100Bf16* output = nullptr;
    SglangOpsSm100ExactGqaWorkspaceV1 workspace{};
};

struct SglangOpsSm100DecodeFp8ProjectionV1 {
    const uint8_t* values;
    const SglangOpsSm100Bf16* scales;
    SglangOpsSm100Bf16* output;
    int32_t rows;
};
