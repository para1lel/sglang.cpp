#pragma once

#include "sglang/decoder_cuda.cuh"
#include "sglang/ops/sm100/verify_records.h"

namespace sglang::decoder {

bool cache_covers(Mxfp8KvCache cache, Mxfp8PageTable pages, std::int64_t token_count);
cudaError_t target_short_split_gqa(const PagedDecodeLane* lanes, int count, cudaStream_t stream);
cudaError_t target_short_split_gqa(const BoundPagedDecodeLane* lanes, int count, int kv_heads,
                                   cudaStream_t stream);

static_assert(target_split_eager_max_rows == SGLANG_OPS_SM100_GQA_VERIFY_EAGER_ROWS);
static_assert(sm100_verify_max_rows == SGLANG_OPS_SM100_GQA_VERIFY_GRAPH_ROWS);
static_assert(sm100_draft_rows == SGLANG_OPS_SM100_DRAFT_RMS_ROWS);
using DraftRmsRow = SglangOpsSm100DraftRmsRowV1;
using DraftRmsRows = SglangOpsSm100DraftRmsRowsV1;
using DraftRmsInputRows = SglangOpsSm100DraftRmsInputRowsV1;
using TcVocabRmsRows = SglangOpsSm100TcVocabRmsRowsV1;
using TcVocabRow = SglangOpsSm100TcVocabRowV1;

cudaError_t gqa_verify_preprocess(const SglangOpsSm100GqaVerifyPreprocessEagerV1& batch, int count,
                                  const Bf16* q_norm, const Bf16* k_norm, cudaStream_t stream,
                                  GqaGeometry geometry = gqa_full_geometry);
cudaError_t gqa_verify_preprocess(const SglangOpsSm100GqaVerifyPreprocessGraphV1& batch, int count,
                                  const Bf16* q_norm, const Bf16* k_norm, cudaStream_t stream,
                                  GqaGeometry geometry = gqa_full_geometry);
cudaError_t gqa_verify_append(const SglangOpsSm100GqaVerifyAppendEagerV1& batch, int count,
                              cudaStream_t stream);
cudaError_t gqa_verify_append(const SglangOpsSm100GqaVerifyAppendGraphV1& batch, int count,
                              cudaStream_t stream);
cudaError_t gqa_verify_postgate(const SglangOpsSm100GqaVerifyGateEagerV1& batch, int count,
                                cudaStream_t stream, GqaGeometry geometry = gqa_full_geometry);
cudaError_t gqa_verify_postgate(const SglangOpsSm100GqaVerifyGateGraphV1& batch, int count,
                                cudaStream_t stream, GqaGeometry geometry = gqa_full_geometry);

cudaError_t gqa_verify_preprocess_bound(
    const GqaVerifyRows<GqaVerifyPreprocessRow, sm100_verify_max_rows>& batch, int rows,
    const int* rotary, GqaGeometry geometry, const Bf16* q_norm, const Bf16* k_norm,
    cudaStream_t stream);
cudaError_t
gqa_verify_append_bound(const GqaVerifyRows<GqaVerifyAppendRow, sm100_verify_max_rows>& batch,
                        const PagedDecodeLane* reads, int rows, int kv_heads, cudaStream_t stream);

cudaError_t normalize_draft_inputs(DraftRmsInputRows rows, const Bf16* embedding_weight,
                                   const Bf16* hidden_weight, int count, cudaStream_t stream);
cudaError_t normalize_draft_output(const DraftRmsRows& rows, const Bf16* weight, int count,
                                   cudaStream_t stream);

cudaError_t draft_verify_preprocess_keys(const GqaVerifyRows<GqaVerifyPreprocessRow>& batch,
                                         int count, const Bf16* k_norm, cudaStream_t stream,
                                         GqaGeometry geometry = gqa_full_geometry);

inline constexpr int tc_vocab_rows = 20;
inline constexpr int tc_vocab_wide_rows = 2 * tc_vocab_rows;
inline constexpr int tc_vocab_narrow_rows = 5;
inline constexpr int tc_vocab_short_rows = 2 * tc_vocab_narrow_rows;

static_assert(tc_vocab_wide_rows == SGLANG_OPS_SM100_TC_VOCAB_RMS_ROWS);

cudaError_t pack_tc_vocab_rms(const TcVocabRmsRows& rows, const __nv_bfloat16* weight,
                              __nv_bfloat16* packed, cudaStream_t stream);

}
