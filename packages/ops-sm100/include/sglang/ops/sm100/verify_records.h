#pragma once

#include "sglang/ops/sm100/gqa_records.h"

#ifdef __cplusplus
inline constexpr int32_t SGLANG_OPS_SM100_GQA_VERIFY_EAGER_ROWS = 20;
inline constexpr int32_t SGLANG_OPS_SM100_GQA_VERIFY_GRAPH_ROWS = 160;
inline constexpr int32_t SGLANG_OPS_SM100_DRAFT_RMS_ROWS = 16;
inline constexpr int32_t SGLANG_OPS_SM100_TC_VOCAB_RMS_ROWS = 40;
#else
typedef struct SglangOpsSm100GqaVerifyPreprocessRowV1 SglangOpsSm100GqaVerifyPreprocessRowV1;
typedef struct SglangOpsSm100GqaVerifyAppendRowV1 SglangOpsSm100GqaVerifyAppendRowV1;
typedef struct SglangOpsSm100GqaVerifyGateRowV1 SglangOpsSm100GqaVerifyGateRowV1;
typedef struct SglangOpsSm100DraftRmsRowV1 SglangOpsSm100DraftRmsRowV1;
typedef struct SglangOpsSm100DraftRmsRowsV1 SglangOpsSm100DraftRmsRowsV1;
typedef struct SglangOpsSm100DraftRmsInputRowsV1 SglangOpsSm100DraftRmsInputRowsV1;
typedef struct SglangOpsSm100TcVocabRmsRowV1 SglangOpsSm100TcVocabRmsRowV1;
typedef struct SglangOpsSm100TcVocabRmsRowsV1 SglangOpsSm100TcVocabRmsRowsV1;
typedef struct SglangOpsSm100TcVocabRowV1 SglangOpsSm100TcVocabRowV1;
typedef struct SglangOpsSm100GqaVerifyPreprocessEagerV1 SglangOpsSm100GqaVerifyPreprocessEagerV1;
typedef struct SglangOpsSm100GqaVerifyPreprocessGraphV1 SglangOpsSm100GqaVerifyPreprocessGraphV1;
typedef struct SglangOpsSm100GqaVerifyAppendEagerV1 SglangOpsSm100GqaVerifyAppendEagerV1;
typedef struct SglangOpsSm100GqaVerifyAppendGraphV1 SglangOpsSm100GqaVerifyAppendGraphV1;
typedef struct SglangOpsSm100GqaVerifyGateEagerV1 SglangOpsSm100GqaVerifyGateEagerV1;
typedef struct SglangOpsSm100GqaVerifyGateGraphV1 SglangOpsSm100GqaVerifyGateGraphV1;

enum {
    SGLANG_OPS_SM100_GQA_VERIFY_EAGER_ROWS = 20,
    SGLANG_OPS_SM100_GQA_VERIFY_GRAPH_ROWS = 160,
    SGLANG_OPS_SM100_DRAFT_RMS_ROWS = 16,
    SGLANG_OPS_SM100_TC_VOCAB_RMS_ROWS = 40
};
#endif

struct SglangOpsSm100GqaVerifyPreprocessRowV1 {
    const SglangOpsSm100Bf16* q_gate;
    const SglangOpsSm100Bf16* keys;
    SglangOpsSm100Bf16* rope_queries;
    SglangOpsSm100Bf16* rope_keys;
    int32_t position;
};

struct SglangOpsSm100GqaVerifyAppendRowV1 {
    SglangOpsSm100Mxfp8KvCacheV1 cache;
#ifdef __cplusplus
    SglangOpsSm100Mxfp8PageTableV1 pages{};
    const SglangOpsSm100Bf16* keys = nullptr;
    const SglangOpsSm100Bf16* values = nullptr;
    int32_t position = 0;
#else
    SglangOpsSm100Mxfp8PageTableV1 pages;
    const SglangOpsSm100Bf16* keys;
    const SglangOpsSm100Bf16* values;
    int32_t position;
#endif
};

struct SglangOpsSm100GqaVerifyGateRowV1 {
    const SglangOpsSm100Bf16* q_gate;
    SglangOpsSm100Bf16* attention;
};

struct SglangOpsSm100GqaVerifyPreprocessEagerV1 {
#ifdef __cplusplus
    SglangOpsSm100GqaVerifyPreprocessRowV1 rows[SGLANG_OPS_SM100_GQA_VERIFY_EAGER_ROWS]{};
#else
    SglangOpsSm100GqaVerifyPreprocessRowV1 rows[SGLANG_OPS_SM100_GQA_VERIFY_EAGER_ROWS];
#endif
};

struct SglangOpsSm100GqaVerifyPreprocessGraphV1 {
#ifdef __cplusplus
    SglangOpsSm100GqaVerifyPreprocessRowV1 rows[SGLANG_OPS_SM100_GQA_VERIFY_GRAPH_ROWS]{};
#else
    SglangOpsSm100GqaVerifyPreprocessRowV1 rows[SGLANG_OPS_SM100_GQA_VERIFY_GRAPH_ROWS];
#endif
};

struct SglangOpsSm100GqaVerifyAppendEagerV1 {
#ifdef __cplusplus
    SglangOpsSm100GqaVerifyAppendRowV1 rows[SGLANG_OPS_SM100_GQA_VERIFY_EAGER_ROWS]{};
#else
    SglangOpsSm100GqaVerifyAppendRowV1 rows[SGLANG_OPS_SM100_GQA_VERIFY_EAGER_ROWS];
#endif
};

struct SglangOpsSm100GqaVerifyAppendGraphV1 {
#ifdef __cplusplus
    SglangOpsSm100GqaVerifyAppendRowV1 rows[SGLANG_OPS_SM100_GQA_VERIFY_GRAPH_ROWS]{};
#else
    SglangOpsSm100GqaVerifyAppendRowV1 rows[SGLANG_OPS_SM100_GQA_VERIFY_GRAPH_ROWS];
#endif
};

struct SglangOpsSm100GqaVerifyGateEagerV1 {
#ifdef __cplusplus
    SglangOpsSm100GqaVerifyGateRowV1 rows[SGLANG_OPS_SM100_GQA_VERIFY_EAGER_ROWS]{};
#else
    SglangOpsSm100GqaVerifyGateRowV1 rows[SGLANG_OPS_SM100_GQA_VERIFY_EAGER_ROWS];
#endif
};

struct SglangOpsSm100GqaVerifyGateGraphV1 {
#ifdef __cplusplus
    SglangOpsSm100GqaVerifyGateRowV1 rows[SGLANG_OPS_SM100_GQA_VERIFY_GRAPH_ROWS]{};
#else
    SglangOpsSm100GqaVerifyGateRowV1 rows[SGLANG_OPS_SM100_GQA_VERIFY_GRAPH_ROWS];
#endif
};

#ifdef __cplusplus
namespace sglang::decoder {
using GqaVerifyPreprocessRow = SglangOpsSm100GqaVerifyPreprocessRowV1;
using GqaVerifyAppendRow = SglangOpsSm100GqaVerifyAppendRowV1;
using GqaVerifyGateRow = SglangOpsSm100GqaVerifyGateRowV1;

template <typename Row, int Capacity> struct GqaVerifyPacket;

template <> struct GqaVerifyPacket<GqaVerifyPreprocessRow, SGLANG_OPS_SM100_GQA_VERIFY_EAGER_ROWS> {
    using Type = SglangOpsSm100GqaVerifyPreprocessEagerV1;
};

template <> struct GqaVerifyPacket<GqaVerifyPreprocessRow, SGLANG_OPS_SM100_GQA_VERIFY_GRAPH_ROWS> {
    using Type = SglangOpsSm100GqaVerifyPreprocessGraphV1;
};

template <> struct GqaVerifyPacket<GqaVerifyAppendRow, SGLANG_OPS_SM100_GQA_VERIFY_EAGER_ROWS> {
    using Type = SglangOpsSm100GqaVerifyAppendEagerV1;
};

template <> struct GqaVerifyPacket<GqaVerifyAppendRow, SGLANG_OPS_SM100_GQA_VERIFY_GRAPH_ROWS> {
    using Type = SglangOpsSm100GqaVerifyAppendGraphV1;
};

template <> struct GqaVerifyPacket<GqaVerifyGateRow, SGLANG_OPS_SM100_GQA_VERIFY_EAGER_ROWS> {
    using Type = SglangOpsSm100GqaVerifyGateEagerV1;
};

template <> struct GqaVerifyPacket<GqaVerifyGateRow, SGLANG_OPS_SM100_GQA_VERIFY_GRAPH_ROWS> {
    using Type = SglangOpsSm100GqaVerifyGateGraphV1;
};

template <typename Row, int Capacity = SGLANG_OPS_SM100_GQA_VERIFY_EAGER_ROWS>
using GqaVerifyRows = GqaVerifyPacket<Row, Capacity>::Type;
}
#endif

struct SglangOpsSm100DraftRmsRowV1 {
    const SglangOpsSm100Bf16* branch;
    const SglangOpsSm100Bf16* residual;
    SglangOpsSm100Bf16* output;
};

struct SglangOpsSm100DraftRmsRowsV1 {
#ifdef __cplusplus
    SglangOpsSm100DraftRmsRowV1 rows[SGLANG_OPS_SM100_DRAFT_RMS_ROWS]{};
#else
    SglangOpsSm100DraftRmsRowV1 rows[SGLANG_OPS_SM100_DRAFT_RMS_ROWS];
#endif
};

struct SglangOpsSm100DraftRmsInputRowsV1 {
    const SglangOpsSm100DraftRmsRowsV1* embeddings;
    const SglangOpsSm100DraftRmsRowsV1* hidden;
};

struct SglangOpsSm100TcVocabRmsRowV1 {
    const SglangOpsSm100Bf16* branch;
    const SglangOpsSm100Bf16* residual;
    SglangOpsSm100Bf16* normalized;
};

struct SglangOpsSm100TcVocabRmsRowsV1 {
#ifdef __cplusplus
    using Row = SglangOpsSm100TcVocabRmsRowV1;
    SglangOpsSm100TcVocabRmsRowV1 rows[SGLANG_OPS_SM100_TC_VOCAB_RMS_ROWS]{};
#else
    SglangOpsSm100TcVocabRmsRowV1 rows[SGLANG_OPS_SM100_TC_VOCAB_RMS_ROWS];
#endif
};

struct SglangOpsSm100TcVocabRowV1 {
    const SglangOpsSm100Bf16* input;
    SglangOpsSm100LogitCandidateV1* winner;
};
