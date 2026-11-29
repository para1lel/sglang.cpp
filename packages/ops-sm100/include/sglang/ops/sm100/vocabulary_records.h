#pragma once

#include "sglang/ops/sm100/types.h"

#ifndef __cplusplus
typedef struct SglangOpsSm100VocabularyStatsV1 SglangOpsSm100VocabularyStatsV1;
typedef struct SglangOpsSm100VocabularyWinnerV1 SglangOpsSm100VocabularyWinnerV1;
typedef struct SglangOpsSm100VocabularyInputsV1 SglangOpsSm100VocabularyInputsV1;
typedef struct SglangOpsSm100VocabularyOutputsV1 SglangOpsSm100VocabularyOutputsV1;
typedef struct SglangOpsSm100VocabularyShortCandidatesV1 SglangOpsSm100VocabularyShortCandidatesV1;
#endif

#ifdef __cplusplus
inline constexpr int32_t SGLANG_OPS_SM100_VOCABULARY_ROWS = 40;
inline constexpr int32_t SGLANG_OPS_SM100_VOCABULARY_SHORT_ROWS = 10;
inline constexpr int32_t SGLANG_OPS_SM100_VOCABULARY_SHORT_TILES = 1940;
#else
enum {
    SGLANG_OPS_SM100_VOCABULARY_ROWS = 40,
    SGLANG_OPS_SM100_VOCABULARY_SHORT_ROWS = 10,
    SGLANG_OPS_SM100_VOCABULARY_SHORT_TILES = 1940,
};
#endif

struct SglangOpsSm100VocabularyStatsV1 {
    float scale;
    float approx_norm;
    float error_norm;
    float value_norm;
};

struct SglangOpsSm100VocabularyWinnerV1 {
    float score;
    int32_t token;
};

struct SglangOpsSm100VocabularyInputsV1 {
    const SglangOpsSm100Bf16* rows[SGLANG_OPS_SM100_VOCABULARY_ROWS];
};

struct SglangOpsSm100VocabularyOutputsV1 {
    SglangOpsSm100LogitCandidateV1* rows[SGLANG_OPS_SM100_VOCABULARY_ROWS];
};

struct SglangOpsSm100VocabularyShortCandidatesV1 {
    int32_t tile_count;
    int32_t row_count[SGLANG_OPS_SM100_VOCABULARY_SHORT_ROWS];
    int32_t tiles[SGLANG_OPS_SM100_VOCABULARY_SHORT_TILES];
};
