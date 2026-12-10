#include "sglang/ops_qwen/abi.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <new>
#include <type_traits>

namespace sglang::ops_qwen {
namespace {

static_assert(std::is_standard_layout_v<SglangOpsQwenV1>);
static_assert(std::is_trivially_copyable_v<SglangOpsQwenV1>);

struct PluginState {
    std::atomic<bool> ready{false};
};

constexpr int32_t opt_rc(OptErr r) noexcept {
    return r ? static_cast<int32_t>(*r) : SGLANG_OPS_QWEN_DECLINED;
}

int32_t w_try_fp8_gemm_sm100(const uint8_t* w, const __nv_bfloat16* ws, TextFp8ActivationView in,
                             int r, int ow, int iw, __nv_bfloat16* o, cudaStream_t s, int32_t large,
                             int32_t grp) {
    return opt_rc(try_text_fp8_gemm_sm100(w, ws, in, r, ow, iw, o, s, large != 0, grp != 0));
}

int32_t w_try_prefill_scaled_sm100(TextFp8ActivationView in, const uint8_t* w,
                                   const __nv_bfloat16* ws, PrefillScaledShape sh, __nv_bfloat16* o,
                                   __nv_bfloat16* gs, __nv_bfloat16* us, cudaStream_t s) {
    return opt_rc(try_prefill_scaled_sm100(in, w, ws, sh, o, gs, us, s));
}

int32_t w_try_prefill_fp8_packed(TextFp8ActivationView in, int r, int iw,
                                 const PrefillFp8Projection* p, size_t cnt, cudaStream_t s,
                                 int32_t grp) {
    return opt_rc(try_prefill_fp8_packed_sm100(in, r, iw, p, cnt, s, grp != 0));
}

int32_t w_try_target_fp8_tc(const TextFp8DecodeTarget* t, int nt, int iw,
                            const TextFp8Projection* r, int n, __nv_bfloat16* sc, cudaStream_t s) {
    return opt_rc(try_target_fp8_tc(t, nt, iw, r, n, sc, s));
}

int32_t w_try_target_fp8_gate_up(const TextFp8DecodeTarget* t, int iw, TargetFp8GateActivations a,
                                 int count, cudaStream_t s) {
    const TextFp8DecodeTarget pair[2]{t[0], t[1]};
    return opt_rc(try_target_fp8_gate_up(pair, iw, a, count, s));
}

int32_t w_try_bf16_decode_sm100(const __nv_bfloat16* w, const __nv_bfloat16* x, int ow, int iw,
                                int rows, __nv_bfloat16* o, cudaStream_t s) {
    return opt_rc(try_text_bf16_decode_sm100(w, x, ow, iw, rows, o, s));
}

cudaError_t w_decode_bf16_lm_head_batch(const __nv_bfloat16* w, int r, int d,
                                        const TextBf16Projection* p, cudaStream_t s) {
    const decoder::DecodeHeadProjections arr{p[0], p[1], p[2], p[3]};
    return decoder::decode_bf16_lm_head_batch(w, r, d, arr, s);
}

int32_t w_project_bf16_head(const __nv_bfloat16* w, int ow, int iw, const Bf16HeadRow* r, int n,
                            __nv_bfloat16* packed, __nv_bfloat16* logits, cudaStream_t s) {
    return opt_rc(project_bf16_head(w, ow, iw, r, n, packed, logits, s));
}

int32_t w_project_bf16_head_wide(const __nv_bfloat16* w, int ow, int iw, const Bf16HeadRow* r,
                                 int n, __nv_bfloat16* packed, cudaStream_t s) {
    return opt_rc(project_bf16_head_wide(w, ow, iw, r, n, packed, s));
}

int32_t w_try_verify_gdn_gates(const __nv_bfloat16* wb, const __nv_bfloat16* wa,
                               const decoder::VerifyGdnGateRow* r, int n, cudaStream_t s) {
    return opt_rc(decoder::try_verify_bf16_gdn_gates(wb, wa, r, n, s));
}

int32_t w_try_verify_gdn_gates_local(const __nv_bfloat16* wb, const __nv_bfloat16* wa,
                                     const decoder::VerifyGdnGateRow* r, int n, cudaStream_t s) {
    return opt_rc(decoder::try_verify_bf16_gdn_gates_local(wb, wa, r, n, s));
}

int32_t w_try_prefill_gdn_gates(const __nv_bfloat16* wb, const __nv_bfloat16* wa,
                                const __nv_bfloat16* in, int r, __nv_bfloat16* ob,
                                __nv_bfloat16* oa, cudaStream_t s) {
    return opt_rc(decoder::try_prefill_bf16_gdn_gates(wb, wa, in, r, ob, oa, s));
}

int32_t w_try_prefill_gdn_gates_local(const __nv_bfloat16* wb, const __nv_bfloat16* wa,
                                      const __nv_bfloat16* in, int r, __nv_bfloat16* ob,
                                      __nv_bfloat16* oa, cudaStream_t s) {
    return opt_rc(decoder::try_prefill_bf16_gdn_gates_local(wb, wa, in, r, ob, oa, s));
}

int32_t w_try_prefill_gdn_gates_sm100(const __nv_bfloat16* wb, const __nv_bfloat16* wa,
                                      const __nv_bfloat16* in, int rows, __nv_bfloat16* ob,
                                      __nv_bfloat16* oa, void* sc, size_t sb, cudaStream_t s) {
    return opt_rc(decoder::try_prefill_bf16_gdn_gates_sm100(wb, wa, in, rows, ob, oa, sc, sb, s));
}

int32_t w_try_prefill_gdn_gates_sm100_local(const __nv_bfloat16* wb, const __nv_bfloat16* wa,
                                            const __nv_bfloat16* in, int rows, __nv_bfloat16* ob,
                                            __nv_bfloat16* oa, void* sc, size_t sb,
                                            cudaStream_t s) {
    return opt_rc(
        decoder::try_prefill_bf16_gdn_gates_sm100_local(wb, wa, in, rows, ob, oa, sc, sb, s));
}

cudaError_t w_mtp_seed_project_kv(const decoder::Fp8Weight* k, const decoder::Fp8Weight* v,
                                  TextFp8ActivationView in, int rows, __nv_bfloat16* keys,
                                  __nv_bfloat16* vals, cudaStream_t s) {
    return decoder::mtp_seed_project_kv(*k, *v, in, rows, keys, vals, s);
}

int32_t w_prepare_launch(cudaStream_t s, decode_proj::LaunchTarget* tgt) {
    return opt_rc(decode_proj::prepare_launch(s, *tgt));
}

int32_t w_prepare_bf16_single_split(const decode_proj::LaunchTarget* tgt, int rbs, int chunks) {
    return opt_rc(decode_proj::prepare_bf16_single_split(*tgt, rbs, chunks));
}

CUresult w_encode_map(const decode_proj::LaunchTarget* tgt, CUtensorMap* m, const void* d,
                      CUtensorMapDataType t, int eb, int rows, int w, int br) {
    return decode_proj::encode_map(*tgt, *m, d, t, eb, rows, w, br);
}

int32_t w_aligned16(const void* p) {
    return static_cast<int32_t>(decode_proj::aligned16(p));
}

int32_t w_gqa_geometry_valid(GqaGeometry g) {
    return static_cast<int32_t>(gqa_geometry_valid(g));
}

int32_t w_gqa_geometry_matches(GqaGeometry g, const Mxfp8KvCache* c) {
    return static_cast<int32_t>(gqa_geometry_matches(g, *c));
}

int32_t w_cache_covers(Mxfp8KvCache c, Mxfp8PageTable p, int64_t tok) {
    return static_cast<int32_t>(decoder::cache_covers(c, p, tok));
}

int32_t w_wants_long_serial(int pos, int rows) {
    return static_cast<int32_t>(decoder::wants_long_serial_staging(pos, rows));
}

int32_t w_target_split_position(int pos, int end) {
    return static_cast<int32_t>(decoder::target_split_position(pos, end));
}

int32_t w_short_verify_supported(const decoder::PagedDecodeLane* l, int n) {
    return static_cast<int32_t>(decoder::short_verify_supported(l, n));
}

gqa_decode::SplitVariant w_split_variant(const decoder::PagedDecodeLane* l, int count, int end,
                                         int32_t reuse) {
    return gqa_decode::split_variant(l, count, end, reuse != 0);
}

gqa_decode::LongDecodeShape w_long_decode_shape(const gqa_decode::LongBatch* b, int reqs) {
    return gqa_decode::long_decode_shape(*b, reqs);
}

decoder::PagedDecodeLane w_long_request_lane(const gqa_decode::LongRequest* r, int row) {
    return gqa_decode::long_request_lane(*r, row);
}

int32_t w_supports_eager_wide(int pos) {
    return static_cast<int32_t>(gqa_decode::supports_eager_wide_split(pos));
}

int32_t w_valid_buffers(const decoder::PagedDecodeBuffers* b) {
    return static_cast<int32_t>(gqa_decode::valid_buffers(*b));
}

int32_t w_readable(const decoder::PagedDecodeLane* l) {
    return static_cast<int32_t>(gqa_decode::readable(*l));
}

int32_t w_tensor_aligned(const decoder::PagedDecodeLane* l) {
    return static_cast<int32_t>(gqa_decode::tensor_aligned(*l));
}

int32_t w_try_prefill_postgate_quant(int rows, const __nv_bfloat16* qg, const __nv_bfloat16* a,
                                     TextFp8Activation act, cudaStream_t s, GqaGeometry g) {
    return opt_rc(decoder::try_prefill_gqa_postgate_quantize(rows, qg, a, act, s, g));
}

int32_t w_try_chunked_ordered(Mxfp8KvCache c, Mxfp8PageTable p, int pos, const __nv_bfloat16* q,
                              __nv_bfloat16* o, decoder::ExactGqaWorkspace ws, cudaStream_t s) {
    return opt_rc(decoder::try_chunked_ordered_gqa(c, p, pos, q, o, ws, s));
}

cudaError_t w_verify_prep_20(const decoder::GqaPrepR<>* b, int n, const __nv_bfloat16* qn,
                             const __nv_bfloat16* kn, cudaStream_t s, GqaGeometry g) {
    return decoder::gqa_verify_preprocess(*b, n, qn, kn, s, g);
}

cudaError_t w_verify_prep_160(const decoder::GqaPrepR<decoder::sm100_verify_max_rows>* b, int n,
                              const __nv_bfloat16* qn, const __nv_bfloat16* kn, cudaStream_t s,
                              GqaGeometry g) {
    return decoder::gqa_verify_preprocess(*b, n, qn, kn, s, g);
}

cudaError_t w_verify_prep_bound(const decoder::GqaPrepR<decoder::sm100_verify_max_rows>* b,
                                int rows, const int* rot, GqaGeometry g, const __nv_bfloat16* qn,
                                const __nv_bfloat16* kn, cudaStream_t s) {
    return decoder::gqa_verify_preprocess_bound(*b, rows, rot, g, qn, kn, s);
}

cudaError_t w_verify_app_20(const decoder::GqaAppR<>* b, int n, cudaStream_t s) {
    return decoder::gqa_verify_append(*b, n, s);
}

cudaError_t w_verify_app_160(const decoder::GqaAppR<decoder::sm100_verify_max_rows>* b, int n,
                             cudaStream_t s) {
    return decoder::gqa_verify_append(*b, n, s);
}

cudaError_t w_verify_app_bound(const decoder::GqaAppR<decoder::sm100_verify_max_rows>* b,
                               const decoder::PagedDecodeLane* r, int rows, int kvh,
                               cudaStream_t s) {
    return decoder::gqa_verify_append_bound(*b, r, rows, kvh, s);
}

cudaError_t w_verify_postgate_20(const decoder::GqaGateR<>* b, int n, cudaStream_t s,
                                 GqaGeometry g) {
    return decoder::gqa_verify_postgate(*b, n, s, g);
}

cudaError_t w_verify_postgate_160(const decoder::GqaGateR<decoder::sm100_verify_max_rows>* b, int n,
                                  cudaStream_t s, GqaGeometry g) {
    return decoder::gqa_verify_postgate(*b, n, s, g);
}

cudaError_t w_draft_verify_prep_keys(const decoder::GqaPrepR<>* b, int n, const __nv_bfloat16* kn,
                                     cudaStream_t s, GqaGeometry g) {
    return decoder::draft_verify_preprocess_keys(*b, n, kn, s, g);
}

int32_t w_launch_long_decode(gqa_decode::LongBatch* b, int reqs, cudaStream_t s) {
    return opt_rc(gqa_decode::launch_long_decode(*b, reqs, s));
}

int32_t w_prepare_long_binding(gqa_decode::LongGraphBinding* b) {
    return opt_rc(gqa_decode::prepare_long_decode_binding(*b));
}

int32_t w_launch_long_decode_bound(gqa_decode::BoundLongBatch* b, int reqs, int kv_heads,
                                   gqa_decode::LongDecodeShape sh, cudaStream_t s) {
    return opt_rc(gqa_decode::launch_long_decode(*b, reqs, kv_heads, sh, s));
}

int32_t w_try_pair_raw(const decoder::PagedPrefillSequence* seqs, cudaStream_t s) {
    return opt_rc(decoder::try_pair_raw_paged_prefill(seqs, s));
}

int32_t w_try_batched_prefill(const decoder::PagedPrefillSequence* seqs, int n, cudaStream_t s) {
    return opt_rc(decoder::try_batched_paged_prefill(seqs, n, s));
}

int32_t w_try_batched_partial(const decoder::PagedPrefillSequence* seqs, int n, cudaStream_t s) {
    return opt_rc(decoder::try_batched_partial_paged_prefill(seqs, n, s));
}

int32_t w_try_long_serial(const decoder::PagedPrefillSequence* sq, cudaStream_t s,
                          decoder::PairedPrefillScratch sc) {
    return opt_rc(decoder::try_long_serial_staged_paged_prefill(*sq, s, sc));
}

int32_t w_try_resident_staged(const decoder::PagedPrefillSequence* sq, cudaStream_t s,
                              decoder::PairedPrefillScratch sc) {
    return opt_rc(decoder::try_resident_staged_paged_prefill(*sq, s, sc));
}

int32_t w_try_batched_staged(const decoder::PagedPrefillSequence* seqs, int n, cudaStream_t s,
                             decoder::PairedPrefillScratch sc) {
    return opt_rc(decoder::try_batched_staged_paged_prefill(seqs, n, s, sc));
}

int32_t w_try_long_staged(const decoder::PagedPrefillSequence* seqs, int n, cudaStream_t s,
                          decoder::PairedPrefillScratch sc) {
    return opt_rc(decoder::try_long_staged_paged_prefill(seqs, n, s, sc));
}

int32_t w_launch_partial_tmem(const decoder::PagedPrefillSequence* seqs, int n, cudaStream_t s,
                              decoder::PairedPrefillScratch sc) {
    return opt_rc(launch_partial_staged_tmem_prefill(seqs, n, s, sc));
}

int32_t w_launch_causal_tmem(const decoder::PagedPrefillSequence* sq, cudaStream_t s,
                             decoder::PairedPrefillScratch sc) {
    return opt_rc(launch_causal_group_staged_tmem_prefill(*sq, s, sc));
}

int32_t w_prefill_gdn_group(const decoder::GdnPrefillSegment* in, int n, TextGdnWeights w,
                            cudaStream_t s) {
    return opt_rc(decoder::tensor_core_prefill_gdn_group(in, n, w, s));
}

int32_t w_prefill_gdn_group_local(const decoder::GdnPrefillSegment* in, int n, TextGdnWeights w,
                                  cudaStream_t s) {
    return opt_rc(decoder::tensor_core_prefill_gdn_group_local(in, n, w, s));
}

cudaError_t w_replay_one(int32_t loc, gdn_replay_ssm::Lane l, TextGdnWeights w, cudaStream_t s,
                         const gdn_replay_ssm::State* dev) {
    return gdn_replay_ssm::launch(loc != 0, l, w, s, dev);
}

cudaError_t w_replay_packed(int32_t loc, const gdn_replay_ssm::Lanes* l, int cnt, int mr,
                            TextGdnWeights w, cudaStream_t s) {
    return gdn_replay_ssm::launch(loc != 0, *l, cnt, mr, w, s);
}

cudaError_t w_replay_ptr(int32_t loc, const gdn_replay_ssm::Lane* lanes, int cnt, int mr,
                         TextGdnWeights w, cudaStream_t s) {
    return gdn_replay_ssm::launch(loc != 0, lanes, cnt, mr, w, s);
}

cudaError_t w_replay_mat(int32_t loc, gdn_replay_ssm::State st, TextGdnState dst, cudaStream_t s,
                         int bnd) {
    return gdn_replay_ssm::materialize(loc != 0, st, dst, s, bnd);
}

int32_t w_aligned_peer_norm(const decoder::PrefillPeerNormRow* r) {
    return static_cast<int32_t>(decoder::aligned_prefill_peer_norm(*r));
}

cudaError_t w_verify_quant_wide(const decoder::WideVerifyQuantizeRows* r, int n, int w,
                                cudaStream_t s) {
    return decoder::verify_quantize_fp8_wide(*r, n, w, s);
}

cudaError_t w_verify_rms_wide(const decoder::WideVerifyRmsQuantizeRows* r, int n,
                              const __nv_bfloat16* w, cudaStream_t s) {
    return decoder::verify_rms_quantize_wide(*r, n, w, s);
}

cudaError_t w_prefill_rms_quant(const __nv_bfloat16* b, __nv_bfloat16* res, const __nv_bfloat16* w,
                                int width, int rows, __nv_bfloat16* norm, TextFp8Activation act,
                                cudaStream_t s, int32_t fg) {
    return decoder::tensor_core_prefill_rms_quantize(b, res, w, width, rows, norm, act, s, fg != 0);
}

int32_t w_try_prefill_rms_vec(const __nv_bfloat16* b, __nv_bfloat16* res, const __nv_bfloat16* w,
                              __nv_bfloat16* norm, TextFp8Activation act, cudaStream_t s) {
    return opt_rc(decoder::try_prefill_rms_quantize_vector(b, res, w, norm, act, s));
}

cudaError_t w_prefill_peer_rows(decoder::PrefillPeerNormRow r, const __nv_bfloat16* peer, int rank,
                                int rows, int32_t vec, int32_t fg, cudaStream_t s) {
    return decoder::prefill_peer_rms_quantize_rows(r, peer, rank, rows, vec != 0, fg != 0, s);
}

cudaError_t w_norm_draft_out(const decoder::DraftRmsRows* r, const __nv_bfloat16* w, int n,
                             cudaStream_t s) {
    return decoder::normalize_draft_output(*r, w, n, s);
}

cudaError_t w_pack_tc_vocab_rms(const decoder::TcVocabRmsRows* r, const __nv_bfloat16* w,
                                __nv_bfloat16* pk, cudaStream_t s) {
    return decoder::pack_tc_vocab_rms(*r, w, pk, s);
}

cudaError_t w_draft_argmax_wave(decoder::DraftArgmaxRows r, int cnt, int w, int32_t f,
                                cudaStream_t s) {
    return decoder::draft_argmax_wave(r, cnt, w, f != 0, s);
}

int32_t w_prepare_draft_depth(decoder::DraftDepthScratch* sc, const uint8_t* w, int32_t tp,
                              cudaStream_t s, int vr) {
    return opt_rc(decoder::prepare_draft_depth(*sc, w, tp != 0, s, vr));
}

cudaError_t w_project_draft_depth(const decoder::DraftDepthScratch* sc, const float* m,
                                  const decoder::DraftDepthRows* r, int cnt, cudaStream_t s,
                                  int vr) {
    return decoder::project_draft_depth(*sc, m, *r, cnt, s, vr);
}

cudaError_t w_score_draft_depth_fused(const decoder::DraftDepthScratch* sc, const float* m,
                                      const decoder::DraftDepthRows* r, int cnt,
                                      TextLogitCandidate* const* w, cudaStream_t s, int vr) {
    return decoder::score_draft_depth_fused(*sc, m, *r, cnt, w, s, vr);
}

cudaError_t w_tc_pack_inputs(int count, const decoder::tc_vocab::Inputs* in, __nv_bfloat16* o,
                             cudaStream_t s) {
    return decoder::tc_vocab::launch_pack_inputs(count, *in, o, s);
}

cudaError_t w_tc_vocab_scores(const CUtensorMap* w, const CUtensorMap* in, int* sc, int count,
                              cudaStream_t s) {
    return decoder::tc_vocab::launch_vocabulary_scores(*w, *in, sc, count, s);
}

cudaError_t w_tc_paired_scores(const CUtensorMap* w, const CUtensorMap* in, int* sc,
                               cudaStream_t s) {
    return decoder::tc_vocab::launch_paired_scores(*w, *in, sc, s);
}

cudaError_t w_tc_thresholds(int count, const decoder::tc_vocab::Winner* seeds,
                            const __nv_bfloat16* w, const decoder::tc_vocab::Inputs* in, float* th,
                            cudaStream_t s) {
    return decoder::tc_vocab::launch_thresholds(count, seeds, w, *in, th, s);
}

cudaError_t w_tc_refine(int count, const __nv_bfloat16* w, const decoder::tc_vocab::Inputs* in,
                        const int* c, const int* id, decoder::tc_vocab::Winner* p, cudaStream_t s) {
    return decoder::tc_vocab::launch_refine(count, w, *in, c, id, p, s);
}

cudaError_t w_tc_finish(int count, const decoder::tc_vocab::Winner* p,
                        const decoder::tc_vocab::Outputs* o, cudaStream_t s) {
    return decoder::tc_vocab::launch_finish(count, p, *o, s);
}

cudaError_t w_tc_screen_short(const CUtensorMap* w, const CUtensorMap* in,
                              const decoder::tc_vocab::Stats* ws,
                              const decoder::tc_vocab::Stats* is, int* up, float* lo,
                              cudaStream_t s) {
    return decoder::tc_vocab::launch_screen_short(*w, *in, ws, is, up, lo, s);
}

cudaError_t w_tc_improve_short(const CUtensorMap* w, const CUtensorMap* in, const int* seeds,
                               float* th, cudaStream_t s) {
    return decoder::tc_vocab::launch_improve_short(*w, *in, seeds, th, s);
}

cudaError_t w_tc_replay_short(const CUtensorMap* w, const CUtensorMap* in, const int* up,
                              const float* th, const decoder::tc_vocab::ShortCandidates* c,
                              decoder::tc_vocab::Winner* p, cudaStream_t s) {
    return decoder::tc_vocab::launch_replay_short(*w, *in, up, th, c, p, s);
}

cudaError_t w_tc_finish_short(const decoder::tc_vocab::ShortCandidates* c,
                              const decoder::tc_vocab::Winner* p,
                              const decoder::tc_vocab::Outputs* o, cudaStream_t s) {
    return decoder::tc_vocab::launch_finish_short(c, p, *o, s);
}

size_t w_rep_workspace(int vocabulary, int32_t ranked) {
    return decoder::repetition_workspace_bytes(vocabulary, ranked != 0);
}

cudaError_t w_vision_gelu(__nv_bfloat16* d, int n, int32_t approx, cudaStream_t s) {
    return vision_detail::gelu(d, n, approx != 0, s);
}

cudaError_t w_row_paired(const decoder::RowCopyPair* src, const decoder::RowCopyPair* dst,
                         int32_t n, size_t b, int32_t first, cudaStream_t s) {
    return decoder::row_copy_paired_device(src, dst, n, b, first != 0, s);
}

constexpr SglangOpsQwenV1 kOpsApi{
    .abi_version = SGLANG_OPS_QWEN_ABI_V1,
    .struct_size = sizeof(SglangOpsQwenV1),
    .gemm =
        {
            .fp8_gemv = text_fp8_gemv,
            .fp8_gemm = text_fp8_gemm,
            .fp8_gemv_rows = text_fp8_gemv_rows,
            .try_fp8_gemm_sm100 = w_try_fp8_gemm_sm100,
            .try_prefill_scaled_sm100 = w_try_prefill_scaled_sm100,
            .try_prefill_fp8_packed_sm100 = w_try_prefill_fp8_packed,
            .try_target_fp8_tc = w_try_target_fp8_tc,
            .try_target_fp8_gate_up = w_try_target_fp8_gate_up,
            .bf16_gemv = text_bf16_gemv,
            .bf16_gemv_rows = text_bf16_gemv_rows,
            .bf16_seed_fc = text_bf16_seed_fc,
            .bf16_gemm = text_bf16_gemm,
            .try_bf16_decode_sm100 = w_try_bf16_decode_sm100,
            .decode_bf16_lm_head = decoder::decode_bf16_lm_head,
            .decode_bf16_lm_head_batch = w_decode_bf16_lm_head_batch,
            .project_bf16_head = w_project_bf16_head,
            .project_bf16_head_wide = w_project_bf16_head_wide,
            .decode_bf16_gdn_gates = decoder::decode_bf16_gdn_gates,
            .decode_bf16_gdn_gates_local = decoder::decode_bf16_gdn_gates_local,
            .try_verify_bf16_gdn_gates = w_try_verify_gdn_gates,
            .try_verify_bf16_gdn_gates_local = w_try_verify_gdn_gates_local,
            .try_prefill_bf16_gdn_gates = w_try_prefill_gdn_gates,
            .try_prefill_bf16_gdn_gates_local = w_try_prefill_gdn_gates_local,
            .try_prefill_bf16_gdn_gates_sm100 = w_try_prefill_gdn_gates_sm100,
            .try_prefill_bf16_gdn_gates_sm100_local = w_try_prefill_gdn_gates_sm100_local,
            .mtp_seed_project_kv = w_mtp_seed_project_kv,
            .draft_stream_prepare = decoder::draft_stream::prepare,
            .draft_stream_project_fc = decoder::draft_stream::project_fc,
            .draft_stream_project_kv = decoder::draft_stream::project_kv,
            .prepare_launch = w_prepare_launch,
            .prepare_bf16_single_split = w_prepare_bf16_single_split,
            .encode_map = w_encode_map,
            .aligned16 = w_aligned16,
        },
    .gqa =
        {
            .geometry_valid = w_gqa_geometry_valid,
            .geometry_matches = w_gqa_geometry_matches,
            .query_heads = gqa_query_heads,
            .payload_bytes_per_page = gqa_payload_bytes_per_page,
            .scale_bytes_per_page = gqa_scale_bytes_per_page,
            .cache_covers = w_cache_covers,
            .wants_long_serial_staging = w_wants_long_serial,
            .target_split_position = w_target_split_position,
            .short_verify_supported = w_short_verify_supported,
            .split_variant = w_split_variant,
            .long_decode_shape = w_long_decode_shape,
            .long_decode_status = gqa_decode::long_decode_status,
            .long_request_lane = w_long_request_lane,
            .supports_eager_wide_split = w_supports_eager_wide,
            .valid_buffers = w_valid_buffers,
            .readable = w_readable,
            .tensor_aligned = w_tensor_aligned,
            .split_count = gqa_decode::split_count,
            .preprocess = text_gqa_preprocess,
            .preprocess_keys = text_gqa_preprocess_keys,
            .postgate = text_gqa_postgate,
            .decode_preprocess = decoder::decode_gqa_preprocess,
            .mrope_preprocess = decoder::mrope_gqa_preprocess,
            .mrope_preprocess_keys = decoder::mrope_gqa_preprocess_keys,
            .prefill_queries = decoder::prefill_gqa_queries,
            .try_prefill_postgate_quantize = w_try_prefill_postgate_quant,
            .kv_append = mxfp8_kv_append,
            .decode_kv_append = static_cast<cudaError_t (*)(
                Mxfp8KvCache, Mxfp8PageTable, const int*, const __nv_bfloat16*,
                const __nv_bfloat16*, cudaStream_t)>(decoder::decode_kv_append),
            .decode_kv_append_bound = static_cast<cudaError_t (*)(
                const Mxfp8KvCache*, const Mxfp8PageTable*, const int*, const __nv_bfloat16*,
                const __nv_bfloat16*, cudaStream_t)>(decoder::decode_kv_append),
            .attention = mxfp8_gqa_attention,
            .try_chunked_ordered = w_try_chunked_ordered,
            .vector_decode = static_cast<cudaError_t (*)(
                Mxfp8KvCache, Mxfp8PageTable, int, const __nv_bfloat16*, __nv_bfloat16*,
                decoder::ExactGqaWorkspace, cudaStream_t)>(decoder::vector_decode_gqa_attention),
            .vector_decode_ptr = static_cast<cudaError_t (*)(
                Mxfp8KvCache, Mxfp8PageTable, const int*, const __nv_bfloat16*, __nv_bfloat16*,
                decoder::ExactGqaWorkspace, cudaStream_t)>(decoder::vector_decode_gqa_attention),
            .vector_decode_bound = static_cast<cudaError_t (*)(
                const Mxfp8KvCache*, const Mxfp8PageTable*, const int*, const __nv_bfloat16*,
                __nv_bfloat16*, const decoder::ExactGqaWorkspace*, cudaStream_t)>(
                decoder::vector_decode_gqa_attention),
            .mtp_attention_batch = decoder::mtp_gqa_attention_batch,
            .read_short_graph = decoder::read_short_gqa_graph,
            .short_verify = decoder::short_verify_gqa,
            .short_verify_shared =
                static_cast<cudaError_t (*)(const decoder::PagedDecodeLane*, const void* const*,
                                            int, cudaStream_t)>(decoder::short_verify_gqa_shared),
            .short_verify_shared_indexed =
                static_cast<cudaError_t (*)(const decoder::PagedDecodeLane*, const int*,
                                            const void* const*, int, GqaGeometry, cudaStream_t)>(
                    decoder::short_verify_gqa_shared),
            .target_short_split =
                static_cast<cudaError_t (*)(const decoder::PagedDecodeLane*, int, cudaStream_t)>(
                    decoder::target_short_split_gqa),
            .target_short_split_bound =
                static_cast<cudaError_t (*)(const decoder::BoundPagedDecodeLane*, int, int,
                                            cudaStream_t)>(decoder::target_short_split_gqa),
            .target_split_lane =
                static_cast<cudaError_t (*)(decoder::PagedDecodeLane, cudaStream_t, int)>(
                    decoder::target_split_gqa),
            .target_split_bound_lane =
                static_cast<cudaError_t (*)(decoder::BoundPagedDecodeLane, cudaStream_t, int)>(
                    decoder::target_split_gqa),
            .target_split_lanes =
                static_cast<cudaError_t (*)(const decoder::PagedDecodeLane*, int, int,
                                            cudaStream_t)>(decoder::target_split_gqa),
            .target_split_bound_lanes =
                static_cast<cudaError_t (*)(const decoder::BoundPagedDecodeLane*, int, int,
                                            cudaStream_t)>(decoder::target_split_gqa),
            .target_split_graph = decoder::target_split_gqa_graph,
            .verify_preprocess_20 = w_verify_prep_20,
            .verify_preprocess_160 = w_verify_prep_160,
            .verify_preprocess_bound = w_verify_prep_bound,
            .verify_append_20 = w_verify_app_20,
            .verify_append_160 = w_verify_app_160,
            .verify_append_bound = w_verify_app_bound,
            .verify_postgate_20 = w_verify_postgate_20,
            .verify_postgate_160 = w_verify_postgate_160,
            .draft_verify_preprocess_keys = w_draft_verify_prep_keys,
            .launch_long_decode = w_launch_long_decode,
            .prepare_long_decode_binding = w_prepare_long_binding,
            .launch_long_decode_bound = w_launch_long_decode_bound,
            .try_pair_raw_prefill = w_try_pair_raw,
            .try_batched_prefill = w_try_batched_prefill,
            .try_batched_partial_prefill = w_try_batched_partial,
            .try_long_serial_staged_prefill = w_try_long_serial,
            .try_resident_staged_prefill = w_try_resident_staged,
            .try_batched_staged_prefill = w_try_batched_staged,
            .try_long_staged_prefill = w_try_long_staged,
            .tensor_core_multirow_prefill = decoder::tensor_core_multirow_prefill_gqa,
            .launch_partial_staged_tmem_prefill = w_launch_partial_tmem,
            .launch_causal_group_staged_tmem_prefill = w_launch_causal_tmem,
        },
    .gdn =
        {
            .workspace_bytes = text_gdn_workspace_bytes,
            .local_workspace_bytes = text_gdn_local_workspace_bytes,
            .forward = text_gdn_forward,
            .forward_local = text_gdn_forward_local,
            .prefill = decoder::tensor_core_prefill_gdn,
            .prefill_local = decoder::tensor_core_prefill_gdn_local,
            .prefill_group = w_prefill_gdn_group,
            .prefill_group_local = w_prefill_gdn_group_local,
            .replay_launch_one = w_replay_one,
            .replay_launch_packed = w_replay_packed,
            .replay_launch_ptr = w_replay_ptr,
            .replay_commit_cursors =
                static_cast<cudaError_t (*)(gdn_replay_ssm::Cursor*, int, int, cudaStream_t)>(
                    gdn_replay_ssm::commit),
            .replay_commit_lanes =
                static_cast<cudaError_t (*)(const gdn_replay_ssm::Lane*, const int*, int,
                                            cudaStream_t)>(gdn_replay_ssm::commit),
            .replay_materialize = w_replay_mat,
        },
    .norm_quant =
        {
            .fp8_group_count = text_fp8_group_count,
            .aligned_prefill_peer_norm = w_aligned_peer_norm,
            .quantize_fp8_one = static_cast<cudaError_t (*)(
                const __nv_bfloat16*, int, TextFp8Activation, cudaStream_t)>(text_quantize_fp8),
            .quantize_fp8_batch =
                static_cast<cudaError_t (*)(const TextFp8QuantizeRow*, int, int, cudaStream_t)>(
                    text_quantize_fp8),
            .quantize_fp8_rows = text_quantize_fp8_rows,
            .decode_quantize_fp8 = decoder::decode_quantize_fp8,
            .verify_quantize_fp8 = decoder::verify_quantize_fp8,
            .verify_quantize_partial_fp8 = decoder::verify_quantize_partial_fp8,
            .verify_quantize_fp8_wide = w_verify_quant_wide,
            .verify_rms_quantize = decoder::verify_rms_quantize,
            .verify_rms_quantize_partial = decoder::verify_rms_quantize_partial,
            .verify_rms_quantize_wide = w_verify_rms_wide,
            .prefill_rms_quantize = w_prefill_rms_quant,
            .try_prefill_rms_quantize_vector = w_try_prefill_rms_vec,
            .prefill_peer_rms_quantize = decoder::prefill_peer_rms_quantize,
            .prefill_peer_rms_quantize_rows = w_prefill_peer_rows,
            .prefill_swiglu_quantize = decoder::tensor_core_prefill_swiglu_quantize,
            .rms_norm = text_rms_norm,
            .final_rms_bound = text_final_rms_bound,
            .final_rms_batch = text_final_rms_batch,
            .rms_norm_rows = text_rms_norm_rows,
            .rms_norm_pair_rows = text_rms_norm_pair_rows,
            .swiglu = text_swiglu,
            .normalize_draft_inputs = decoder::normalize_draft_inputs,
            .normalize_draft_output = w_norm_draft_out,
            .pack_tc_vocab_rms = w_pack_tc_vocab_rms,
        },
    .mtp_vocab =
        {
            .argmax_scratch_count = text_argmax_scratch_count,
            .argmax_bf16 =
                static_cast<cudaError_t (*)(const __nv_bfloat16*, int, TextLogitCandidate*,
                                            TextLogitCandidate*, cudaStream_t)>(text_argmax),
            .argmax_f32 =
                static_cast<cudaError_t (*)(const float*, int, TextLogitCandidate*,
                                            TextLogitCandidate*, cudaStream_t)>(text_argmax),
            .argmax_finite = text_argmax_finite,
            .draft_argmax_wave = w_draft_argmax_wave,
            .quantize_draft_head_int8 = decoder::quantize_draft_head_int8,
            .decode_draft_head_int8 = decoder::decode_draft_head_int8,
            .decode_draft_head_int8_batch = decoder::decode_draft_head_int8_batch,
            .prepare_draft_depth = w_prepare_draft_depth,
            .project_draft_depth = w_project_draft_depth,
            .score_draft_depth_fused = w_score_draft_depth_fused,
            .configure_packet_scores = decoder::tc_vocab::configure_packet_scores,
            .configure_paired_scores = decoder::tc_vocab::configure_paired_scores,
            .configure_short_screen = decoder::tc_vocab::configure_short_screen,
            .configure_short_seeds = decoder::tc_vocab::configure_short_seeds,
            .configure_short_replay = decoder::tc_vocab::configure_short_replay,
            .launch_pack_inputs = w_tc_pack_inputs,
            .launch_shared_stats = decoder::tc_vocab::launch_shared_stats,
            .launch_vocabulary_scores = w_tc_vocab_scores,
            .launch_paired_scores = w_tc_paired_scores,
            .launch_lower_bounds = decoder::tc_vocab::launch_lower_bounds,
            .launch_thresholds = w_tc_thresholds,
            .launch_candidates = decoder::tc_vocab::launch_candidates,
            .launch_refine = w_tc_refine,
            .launch_finish = w_tc_finish,
            .launch_screen_short = w_tc_screen_short,
            .launch_select_short = decoder::tc_vocab::launch_select_short,
            .launch_improve_short = w_tc_improve_short,
            .launch_collect_short = decoder::tc_vocab::launch_collect_short,
            .launch_replay_short = w_tc_replay_short,
            .launch_finish_short = w_tc_finish_short,
        },
    .sampling =
        {
            .workspace_bytes = decoder::sampling_workspace_bytes,
            .biased_workspace_bytes = decoder::biased_sampling_workspace_bytes,
            .repetition_workspace_bytes = w_rep_workspace,
            .generated_logprob_workspace_bytes = decoder::generated_logprob_workspace_bytes,
            .sample_bf16 =
                static_cast<cudaError_t (*)(const __nv_bfloat16*, int, int*,
                                            decoder::SamplingParameters, int, void*, cudaStream_t)>(
                    decoder::sample_logits),
            .sample_f32 =
                static_cast<cudaError_t (*)(const float*, int, int*, decoder::SamplingParameters,
                                            int, void*, size_t, cudaStream_t)>(
                    decoder::sample_logits),
            .sample_rows = decoder::sample_logits_rows,
            .adjust_logits = decoder::adjust_logits,
            .select_repetition_logits = decoder::select_repetition_logits,
            .check_allowed_logit = decoder::check_allowed_logit,
            .enqueue_generated_logprobs = decoder::enqueue_generated_logprobs,
            .enqueue_prompt_logprobs = decoder::enqueue_prompt_logprobs,
            .mask_constrained_logits = decoder::mask_constrained_logits,
            .remap_constrained_token = decoder::remap_constrained_token,
            .gather_constrained_logits = decoder::gather_constrained_logits,
        },
    .vision =
        {
            .cast_patches = vision_detail::cast_patches,
            .linear = vision_detail::linear,
            .positions = vision_detail::positions,
            .add = vision_detail::add,
            .normalize = vision_detail::normalize,
            .gelu = w_vision_gelu,
            .make_rotary = vision_detail::make_rotary,
            .rotate = vision_detail::rotate,
            .attend = vision_detail::attend,
        },
    .rows =
        {
            .embedding = text_embedding,
            .embedding_rows = text_embedding_rows,
            .gather = decoder::row_copy_gather,
            .gather_device = decoder::row_copy_gather_device,
            .scatter = decoder::row_copy_scatter,
            .paired_device = w_row_paired,
        },
};

int fail(SglangErrorV1* e, const char* msg) noexcept {
    if (e != nullptr) {
        const auto n = std::min(std::strlen(msg), sizeof(e->message) - 1);
        std::memcpy(e->message, msg, n);
        e->message[n] = '\0';
    }
    return -1;
}

int plugin_start(const SglangHostV2* host, const SglangPluginArgsV1* args, void** out,
                 SglangErrorV1* e) noexcept {
    static_cast<void>(host);
    static_cast<void>(args);
    if (out == nullptr)
        return fail(e, "Missing ops-qwen instance output");
    *out = nullptr;
    auto* st = new (std::nothrow) PluginState();
    if (st == nullptr)
        return fail(e, "Allocate ops-qwen state");
    *out = st;
    return 0;
}

int plugin_activate(void* inst, SglangErrorV1* e) noexcept {
    if (inst == nullptr)
        return fail(e, "Missing ops-qwen instance");
    static_cast<PluginState*>(inst)->ready.store(true);
    return 0;
}

int plugin_quiesce(void* inst, SglangErrorV1* e) noexcept {
    if (e != nullptr)
        *e = {};
    if (inst != nullptr)
        static_cast<PluginState*>(inst)->ready.store(false);
    return 0;
}

int plugin_stop(void* inst, SglangErrorV1* e) noexcept {
    if (e != nullptr)
        *e = {};
    auto* st = static_cast<PluginState*>(inst);
    if (st != nullptr) {
        st->ready.store(false);
        delete st;
    }
    return 0;
}

int plugin_ready(void* inst) noexcept {
    return inst != nullptr && static_cast<PluginState*>(inst)->ready.load() ? 1 : 0;
}

int plugin_get_capability(void* inst, const char* name, SglangCapabilityV1* cap,
                          SglangErrorV1* e) noexcept {
    if (inst == nullptr || name == nullptr || cap == nullptr ||
        std::strcmp(name, SGLANG_OPS_QWEN_CAPABILITY) != 0)
        return fail(e, "Unknown ops-qwen capability");
    *cap = {&kOpsApi, inst};
    return 0;
}

constexpr SglangCapabilitySpecV1 kProvides[]{
    {SGLANG_OPS_QWEN_CAPABILITY, SGLANG_OPS_QWEN_VERSION},
};

constexpr SglangPluginV2 kPlugin{
    SGLANG_PLUGIN_ABI_V2,
    sizeof(SglangPluginV2),
    "ops-qwen",
    SGLANG_OPS_QWEN_VERSION,
    SGLANG_PLUGIN_FLAG_PIN_CUDA,
    nullptr,
    0,
    kProvides,
    1,
    nullptr,
    nullptr,
    plugin_start,
    plugin_activate,
    plugin_quiesce,
    plugin_stop,
    plugin_ready,
    plugin_get_capability,
};

}
}

extern "C" [[gnu::visibility("default")]] const SglangPluginV2* sglang_plugin_v2() {
    return &sglang::ops_qwen::kPlugin;
}
