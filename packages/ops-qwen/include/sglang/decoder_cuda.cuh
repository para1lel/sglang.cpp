#pragma once
#include "sglang/text/gqa/geometry.cuh"
#include "sglang/text_attention.h"
#include "sglang/text_ops.h"
#include <array>
namespace sglang::decoder {
inline constexpr int draft_wave_rows = 4, fused_verify_rows = 5, max_gdn_prefill_segments = 4,
                     draft_attention_batch_rows = 16, paged_decode_partitions = 16,
                     target_split_first_position = 2047, target_split_end_position = 4096,
                     target_split_eager_max_rows = 4 * text_gdn_max_verify_rows;
inline constexpr std::size_t paged_decode_scratch_bytes =
    std::size_t{paged_decode_partitions} * mxfp8_query_heads * (mxfp8_head_dim + 4) * sizeof(float);
struct DraftInt8Projection {
    const Bf16* input;
    uint8_t* values;
    float* maximum;
    Bf16* output;
};
struct DraftArgmaxRow {
    const Bf16* logits;
    TextLogitCandidate *scratch, *winner;
};
struct DraftArgmaxRows {
    DraftArgmaxRow rows[draft_wave_rows];
};
using DecodeHeadProjections = std::array<TextBf16Projection, 4>;
struct VerifyQuantizeRow {
    const Bf16 *input, *up;
    TextFp8Activation output;
};
struct VerifyRmsQuantizeRow {
    const Bf16* branch;
    Bf16 *residual, *normalized;
    TextFp8Activation output;
};
struct VerifyQuantizeRows {
    VerifyQuantizeRow entries[fused_verify_rows];
};
struct WideVerifyQuantizeRows {
    static constexpr int32_t capacity = sm100_verify_max_rows;
    VerifyQuantizeRow entries[capacity];
};
struct VerifyRmsQuantizeRows {
    VerifyRmsQuantizeRow entries[fused_verify_rows];
};
struct WideVerifyRmsQuantizeRows {
    static constexpr int32_t capacity = sm100_verify_max_rows;
    VerifyRmsQuantizeRow entries[capacity];
};
struct PrefillPeerNormRow {
    const Bf16* branch;
    Bf16* residual;
    const Bf16* gain;
    Bf16* normalized;
    TextFp8Activation activation;
};
struct DraftAttentionRow {
    Mxfp8KvCache cache;
    Mxfp8PageTable pages{};
    int32_t position = 0;
    const Bf16* queries = nullptr;
    Bf16* output = nullptr;
    ExactGqaWorkspace workspace{};
};
struct DecodeFp8Projection {
    const uint8_t* weight;
    const Bf16* scales;
    Bf16* output;
    int32_t width;
};
CuErr decode_embedding(const Bf16* wts, int vocab, int w, const TextLogitCandidate* prev, Bf16* out,
                       CuSt st);
CuErr set_decode_position(int* p, int v, CuSt s, int* r = nullptr, int rv = 0);
CuErr advance_decode_position(int* p, int* r, CuSt s);
CuErr decode_bf16_gdn_gates(const Bf16* wb, const Bf16* wa, const Bf16* in, int r, int w, Bf16* ob,
                            Bf16* oa, CuSt s);
CuErr decode_bf16_gdn_gates_local(const Bf16* wb, const Bf16* wa, const Bf16* in, int r, int w,
                                  Bf16* ob, Bf16* oa, CuSt s);
OptErr try_verify_bf16_gdn_gates(const Bf16* wb, const Bf16* wa, const VerifyGdnGateRow* r, int n,
                                 CuSt s);
OptErr try_verify_bf16_gdn_gates_local(const Bf16* wb, const Bf16* wa, const VerifyGdnGateRow* r,
                                       int n, CuSt s);
CuErr decode_bf16_lm_head(const Bf16* w, const Bf16* in, int r, int d, Bf16* o, CuSt s);
CuErr quantize_draft_head_int8(const Bf16* in, int r, std::uint8_t* v, float* m, CuSt s);
CuErr decode_draft_head_int8(const std::uint8_t* w, const float* wm, const Bf16* in,
                             std::uint8_t* v, float* mi, Bf16* o, CuSt s,
                             int vr = sm100_vocabulary_rows);
CuErr draft_argmax_wave(DraftArgmaxRows r, int cnt, int w, bool f, CuSt s);
CuErr decode_draft_head_int8_batch(const std::uint8_t* w, const float* wm,
                                   const DraftInt8Projection* r, int n, CuSt s,
                                   int vr = sm100_vocabulary_rows);
CuErr decode_bf16_lm_head_batch(const Bf16* w, int r, int d, const DecodeHeadProjections& p,
                                CuSt s);
CuErr decode_quantize_fp8(const Bf16* in, int w, TextFp8Activation o, CuSt s);
CuErr verify_quantize_fp8(VerifyQuantizeRows r, int w, CuSt s);
CuErr verify_quantize_partial_fp8(VerifyQuantizeRows r, int n, int w, CuSt s);
CuErr verify_quantize_fp8_wide(WideVerifyQuantizeRows r, int n, int w, CuSt s);
CuErr verify_rms_quantize(VerifyRmsQuantizeRows r, const Bf16* w, CuSt s);
CuErr verify_rms_quantize_partial(VerifyRmsQuantizeRows r, int n, const Bf16* w, CuSt s);
CuErr verify_rms_quantize_wide(WideVerifyRmsQuantizeRows r, int n, const Bf16* w, CuSt s);
OptErr try_prefill_bf16_gdn_gates(const Bf16* wb, const Bf16* wa, const Bf16* in, int r, Bf16* ob,
                                  Bf16* oa, CuSt s);
OptErr try_prefill_bf16_gdn_gates_sm100(const Bf16* wb, const Bf16* wa, const Bf16* in, int rows,
                                        Bf16* ob, Bf16* oa, void* sc, std::size_t sb, CuSt s);
OptErr try_prefill_bf16_gdn_gates_local(const Bf16* wb, const Bf16* wa, const Bf16* in, int r,
                                        Bf16* ob, Bf16* oa, CuSt s);
CuErr tensor_core_prefill_gdn(int r, const Bf16* qkv, const Bf16* z, const Bf16* b, const Bf16* a,
                              TextGdnWeights w, TextGdnState st, Bf16* ws, float2* g,
                              TextFp8Activation o, CuSt s, void* sc = nullptr, std::size_t cb = 0,
                              TextGdnPrefillCheckpoints cp = TextGdnPrefillCheckpoints{});
OptErr tensor_core_prefill_gdn_group(const GdnPrefillSegment* in, int n, TextGdnWeights w, CuSt s);
CuErr tensor_core_prefill_gqa(Mxfp8KvCache c, Mxfp8PageTable p, GqaPrefillRows r, const Bf16* q,
                              Bf16* o, CuSt s);
OptErr try_prefill_gqa_postgate_quantize(int rows, const Bf16* qg, const Bf16* a,
                                         TextFp8Activation act, CuSt s,
                                         GqaGeometry g = gqa_full_geometry);
CuErr tensor_core_prefill_rms_quantize(const Bf16* b, Bf16* res, const Bf16* w, int width, int rows,
                                       Bf16* norm, TextFp8Activation act, CuSt s, bool fg = false);
OptErr try_prefill_rms_quantize_vector(const Bf16* b, Bf16* res, const Bf16* w, Bf16* norm,
                                       TextFp8Activation act, CuSt s);
bool aligned_prefill_peer_norm(const PrefillPeerNormRow& r);
CuErr prefill_peer_rms_quantize(PrefillPeerNormRow r, const Bf16* peer, CuSt s);
CuErr prefill_peer_rms_quantize_rows(PrefillPeerNormRow r, const Bf16* peer, int rank, int rows,
                                     bool vec, bool fg, CuSt s);
CuErr tensor_core_prefill_swiglu_quantize(const Bf16* g, const Bf16* u, int w, int rows,
                                          TextFp8Activation act, CuSt s);
CuErr decode_gqa_preprocess(const int* pos, const Bf16* qg, const Bf16* k, const Bf16* qn,
                            const Bf16* kn, Bf16* rq, Bf16* rk, CuSt s,
                            GqaGeometry g = gqa_full_geometry);
CuErr mrope_gqa_preprocess(const MropePosition* ps, int rows, const Bf16* qg, const Bf16* k,
                           const Bf16* qn, const Bf16* kn, Bf16* rq, Bf16* rk, CuSt s,
                           GqaGeometry g = gqa_full_geometry);
CuErr prefill_gqa_queries(int pos, const MropePosition* ps, int rows, const Bf16* qg,
                          const Bf16* nm, Bf16* q, CuSt s, GqaGeometry g = gqa_full_geometry);
CuErr mrope_gqa_preprocess_keys(const MropePosition* ps, int rows, const Bf16* k, const Bf16* kn,
                                Bf16* rk, CuSt s, GqaGeometry g = gqa_full_geometry);
CuErr decode_kv_append(Mxfp8KvCache c, Mxfp8PageTable p, const int* pos, const Bf16* k,
                       const Bf16* v, CuSt s);
OptErr try_chunked_ordered_gqa(Mxfp8KvCache c, Mxfp8PageTable p, int pos, const Bf16* q, Bf16* o,
                               ExactGqaWorkspace ws, CuSt s);
CuErr mtp_gqa_attention_batch(const DraftAttentionRow* r, int n, CuSt s);
CuErr mtp_seed_project_kv(const Fp8Weight& k, const Fp8Weight& v, TextFp8ActivationView in,
                          int rows, Bf16* keys, Bf16* vals, CuSt s);
CuErr decode_kv_append(const Mxfp8KvCache* c, const Mxfp8PageTable* p, const int* pos,
                       const Bf16* k, const Bf16* v, CuSt s);
CuErr vector_decode_gqa_attention(Mxfp8KvCache c, Mxfp8PageTable p, int pos, const Bf16* q, Bf16* o,
                                  ExactGqaWorkspace ws, CuSt s);
CuErr vector_decode_gqa_attention(Mxfp8KvCache c, Mxfp8PageTable p, const int* pos, const Bf16* q,
                                  Bf16* o, ExactGqaWorkspace ws, CuSt s);
CuErr vector_decode_gqa_attention(const Mxfp8KvCache* c, const Mxfp8PageTable* p, const int* pos,
                                  const Bf16* q, Bf16* o, const ExactGqaWorkspace* ws, CuSt s);
CuErr read_short_gqa_graph(const PagedDecodeLane* r, const int* i, int rows, int qh, CuSt s);
SGLANG_GQA_HOST_DEVICE bool target_split_position(int pos, int end = target_split_end_position);
CuErr target_split_gqa(PagedDecodeLane l, CuSt s, int end = target_split_end_position);
CuErr target_split_gqa(BoundPagedDecodeLane l, CuSt s, int end = target_split_end_position);
CuErr target_split_gqa(const BoundPagedDecodeLane* l, int n, int end, CuSt s);
CuErr target_split_gqa(const PagedDecodeLane* l, int n, int end, CuSt s);
}
