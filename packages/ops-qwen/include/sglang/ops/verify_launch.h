#pragma once
#include "sglang/decoder_cuda.cuh"
namespace sglang::decoder {
inline constexpr int tc_vocab_rows = 20, tc_vocab_wide_rows = 2 * tc_vocab_rows,
                     tc_vocab_narrow_rows = 5, tc_vocab_short_rows = 2 * tc_vocab_narrow_rows;
struct GqaVerifyPreprocessRow {
    const Bf16 *q_gate, *keys;
    Bf16 *rope_queries, *rope_keys;
    int32_t position;
};
struct GqaVerifyAppendRow {
    Mxfp8KvCache cache;
    Mxfp8PageTable pages{};
    const Bf16 *keys = nullptr, *values = nullptr;
    int32_t position = 0;
};
struct GqaVerifyGateRow {
    const Bf16* q_gate;
    Bf16* attention;
};
template <typename Row, int Capacity = target_split_eager_max_rows> struct GqaVerifyRows {
    Row rows[Capacity]{};
};
template <int C = target_split_eager_max_rows>
using GqaPrepR = GqaVerifyRows<GqaVerifyPreprocessRow, C>;
template <int C = target_split_eager_max_rows> using GqaAppR = GqaVerifyRows<GqaVerifyAppendRow, C>;
template <int C = target_split_eager_max_rows> using GqaGateR = GqaVerifyRows<GqaVerifyGateRow, C>;
struct DraftRmsRow {
    const Bf16 *branch, *residual;
    Bf16* output;
};
struct DraftRmsRows {
    DraftRmsRow rows[sm100_draft_rows]{};
};
struct DraftRmsInputRows {
    const DraftRmsRows *embeddings, *hidden;
};
struct TcVocabRmsRow {
    const Bf16 *branch, *residual;
    Bf16* normalized;
};
struct TcVocabRmsRows {
    using Row = TcVocabRmsRow;
    TcVocabRmsRow rows[tc_vocab_wide_rows]{};
};
struct TcVocabRow {
    const Bf16* input;
    TextLogitCandidate* winner;
};
bool cache_covers(Mxfp8KvCache c, Mxfp8PageTable p, std::int64_t tok);
CuErr target_short_split_gqa(const PagedDecodeLane* l, int n, CuSt s);
CuErr target_short_split_gqa(const BoundPagedDecodeLane* l, int n, int kvh, CuSt s);
CuErr gqa_verify_preprocess(const GqaPrepR<>& b, int n, const Bf16* qn, const Bf16* kn, CuSt s,
                            GqaGeometry g = gqa_full_geometry);
CuErr gqa_verify_preprocess(const GqaPrepR<sm100_verify_max_rows>& b, int n, const Bf16* qn,
                            const Bf16* kn, CuSt s, GqaGeometry g = gqa_full_geometry);
CuErr gqa_verify_append(const GqaAppR<>& b, int n, CuSt s);
CuErr gqa_verify_append(const GqaAppR<sm100_verify_max_rows>& b, int n, CuSt s);
CuErr gqa_verify_postgate(const GqaGateR<>& b, int n, CuSt s, GqaGeometry g = gqa_full_geometry);
CuErr gqa_verify_postgate(const GqaGateR<sm100_verify_max_rows>& b, int n, CuSt s,
                          GqaGeometry g = gqa_full_geometry);
CuErr gqa_verify_preprocess_bound(const GqaPrepR<sm100_verify_max_rows>& b, int rows,
                                  const int* rot, GqaGeometry g, const Bf16* qn, const Bf16* kn,
                                  CuSt s);
CuErr gqa_verify_append_bound(const GqaAppR<sm100_verify_max_rows>& b, const PagedDecodeLane* r,
                              int rows, int kvh, CuSt s);
CuErr normalize_draft_inputs(DraftRmsInputRows r, const Bf16* ew, const Bf16* hw, int n, CuSt s);
CuErr normalize_draft_output(const DraftRmsRows& r, const Bf16* w, int n, CuSt s);
CuErr draft_verify_preprocess_keys(const GqaPrepR<>& b, int n, const Bf16* kn, CuSt s,
                                   GqaGeometry g = gqa_full_geometry);
CuErr pack_tc_vocab_rms(const TcVocabRmsRows& r, const Bf16* w, Bf16* pk, CuSt s);
}
