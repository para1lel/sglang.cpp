#pragma once

#include "sglang/ops/sm100/gqa_records.h"

inline constexpr int32_t SGLANG_OPS_SM100_GQA_VERIFY_EAGER_ROWS = 20;
inline constexpr int32_t SGLANG_OPS_SM100_GQA_VERIFY_GRAPH_ROWS = 160;
inline constexpr int32_t SGLANG_OPS_SM100_DRAFT_RMS_ROWS = 16;
inline constexpr int32_t SGLANG_OPS_SM100_TC_VOCAB_RMS_ROWS = 40;

namespace sglang::decoder {

struct GqaVerifyPreprocessRow {
    const SglangOpsSm100Bf16* q_gate;
    const SglangOpsSm100Bf16* keys;
    SglangOpsSm100Bf16* rope_queries;
    SglangOpsSm100Bf16* rope_keys;
    int32_t position;
};

struct GqaVerifyAppendRow {
    SglangOpsSm100Mxfp8KvCacheV1 cache;
    SglangOpsSm100Mxfp8PageTableV1 pages{};
    const SglangOpsSm100Bf16* keys = nullptr;
    const SglangOpsSm100Bf16* values = nullptr;
    int32_t position = 0;
};

struct GqaVerifyGateRow {
    const SglangOpsSm100Bf16* q_gate;
    SglangOpsSm100Bf16* attention;
};

template <typename Row, int Capacity = SGLANG_OPS_SM100_GQA_VERIFY_EAGER_ROWS>
struct GqaVerifyRows {
    Row rows[Capacity]{};
};

struct DraftRmsRow {
    const SglangOpsSm100Bf16* branch;
    const SglangOpsSm100Bf16* residual;
    SglangOpsSm100Bf16* output;
};

struct DraftRmsRows {
    DraftRmsRow rows[SGLANG_OPS_SM100_DRAFT_RMS_ROWS]{};
};

struct DraftRmsInputRows {
    const DraftRmsRows* embeddings;
    const DraftRmsRows* hidden;
};

struct TcVocabRmsRow {
    const SglangOpsSm100Bf16* branch;
    const SglangOpsSm100Bf16* residual;
    SglangOpsSm100Bf16* normalized;
};

struct TcVocabRmsRows {
    using Row = TcVocabRmsRow;
    TcVocabRmsRow rows[SGLANG_OPS_SM100_TC_VOCAB_RMS_ROWS]{};
};

struct TcVocabRow {
    const SglangOpsSm100Bf16* input;
    SglangOpsSm100LogitCandidateV1* winner;
};

}
