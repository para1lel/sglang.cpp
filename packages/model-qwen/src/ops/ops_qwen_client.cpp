#include "sglang/model_qwen/detail/ops_qwen_client.h"

#include <atomic>
#include <stdexcept>

namespace sglang::model_qwen {
namespace {

std::atomic<const SglangOpsQwenV1*>& slot() noexcept {
    static std::atomic<const SglangOpsQwenV1*> ptr{nullptr};
    return ptr;
}

}

void bind_ops_qwen(const SglangOpsQwenV1* api) {
    if (api == nullptr || api->abi_version != SGLANG_OPS_QWEN_ABI_V1 ||
        api->struct_size < sizeof(SglangOpsQwenV1))
        throw std::invalid_argument("Incompatible sglang.ops.qwen capability");
    slot().store(api, std::memory_order_release);
}

void unbind_ops_qwen() noexcept {
    slot().store(nullptr, std::memory_order_release);
}

const SglangOpsQwenV1& ops_qwen() noexcept {
    return *slot().load(std::memory_order_acquire);
}

}

namespace sglang {
namespace {

constexpr OptErr from_opt(int32_t rc) noexcept {
    return rc == SGLANG_OPS_QWEN_DECLINED ? OptErr{} : OptErr{static_cast<cudaError_t>(rc)};
}

const SglangOpsQwenV1& ops() noexcept {
    return model_qwen::ops_qwen();
}

}

int text_fp8_group_count(int w) {
    return ops().norm_quant.fp8_group_count(w);
}

int text_argmax_scratch_count(int v) {
    return ops().mtp_vocab.argmax_scratch_count(v);
}

CuErr text_embedding(const CuBf16* wts, int vocab, int w, int tok, CuBf16* out, CuSt st) {
    return ops().rows.embedding(wts, vocab, w, tok, out, st);
}

CuErr text_embedding_rows(const CuBf16* wts, int vocab, int w, const int* toks, int cnt,
                          CuBf16* out, CuSt st) {
    return ops().rows.embedding_rows(wts, vocab, w, toks, cnt, out, st);
}

CuErr text_bf16_gemv(const CuBf16* w, const CuBf16* in, int ow, int iw, CuBf16* o, CuSt s) {
    return ops().gemm.bf16_gemv(w, in, ow, iw, o, s);
}

CuErr text_bf16_gemv_rows(const CuBf16* w, const CuBf16* in, int ow, int iw, int r, CuBf16* o,
                          CuSt s) {
    return ops().gemm.bf16_gemv_rows(w, in, ow, iw, r, o, s);
}

CuErr text_bf16_seed_fc(const CuBf16* w, const CuBf16* in, int ow, int iw, int r, CuBf16* o,
                        CuSt s) {
    return ops().gemm.bf16_seed_fc(w, in, ow, iw, r, o, s);
}

CuErr text_bf16_gemm(const CuBf16* w, int ow, int iw, const TextBf16Projection* p, int cnt,
                     CuSt s) {
    return ops().gemm.bf16_gemm(w, ow, iw, p, cnt, s);
}

CuErr text_quantize_fp8(const CuBf16* in, int w, TextFp8Activation o, CuSt s) {
    return ops().norm_quant.quantize_fp8_one(in, w, o, s);
}

CuErr text_quantize_fp8(const TextFp8QuantizeRow* r, int cnt, int w, CuSt s) {
    return ops().norm_quant.quantize_fp8_batch(r, cnt, w, s);
}

CuErr text_quantize_fp8_rows(const CuBf16* in, int w, int r, TextFp8Activation o, CuSt s) {
    return ops().norm_quant.quantize_fp8_rows(in, w, r, o, s);
}

CuErr text_fp8_gemv(const std::uint8_t* w, const CuBf16* ws, TextFp8ActivationView in, int ow,
                    int iw, CuBf16* o, CuSt s) {
    return ops().gemm.fp8_gemv(w, ws, in, ow, iw, o, s);
}

CuErr text_fp8_gemm(const std::uint8_t* w, const CuBf16* ws, int ow, int iw,
                    const TextFp8Projection* p, int n, CuSt s) {
    return ops().gemm.fp8_gemm(w, ws, ow, iw, p, n, s);
}

CuErr text_fp8_gemv_rows(const std::uint8_t* w, const CuBf16* ws, TextFp8ActivationView in, int ow,
                         int iw, int r, CuBf16* o, CuSt s) {
    return ops().gemm.fp8_gemv_rows(w, ws, in, ow, iw, r, o, s);
}

CuErr text_rms_norm(const CuBf16* b, const CuBf16* res, const CuBf16* w, int width, CuBf16* o,
                    CuBf16* ro, CuSt s) {
    return ops().norm_quant.rms_norm(b, res, w, width, o, ro, s);
}

CuErr text_final_rms_bound(const CuBf16* b, const CuBf16* res, const CuBf16* w, CuBf16* o,
                           const TextModelStateRow* dst, CuSt s) {
    return ops().norm_quant.final_rms_bound(b, res, w, o, dst, s);
}

CuErr text_final_rms_batch(const TextFinalRmsRow* r, int cnt, const CuBf16* w, CuBf16* packed,
                           CuSt s) {
    return ops().norm_quant.final_rms_batch(r, cnt, w, packed, s);
}

CuErr text_rms_norm_rows(const CuBf16* b, const CuBf16* res, const CuBf16* w, int width, int r,
                         CuBf16* o, CuBf16* ro, CuSt s) {
    return ops().norm_quant.rms_norm_rows(b, res, w, width, r, o, ro, s);
}

CuErr text_rms_norm_pair_rows(const CuBf16* f, const CuBf16* sc, const CuBf16* fw, const CuBf16* sw,
                              int width, int r, CuBf16* o, CuSt s) {
    return ops().norm_quant.rms_norm_pair_rows(f, sc, fw, sw, width, r, o, s);
}

CuErr text_swiglu(const CuBf16* g, const CuBf16* u, int w, CuBf16* o, CuSt s) {
    return ops().norm_quant.swiglu(g, u, w, o, s);
}

CuErr text_argmax(const CuBf16* l, int v, TextLogitCandidate* sc, TextLogitCandidate* o, CuSt s) {
    return ops().mtp_vocab.argmax_bf16(l, v, sc, o, s);
}

CuErr text_argmax(const float* l, int v, TextLogitCandidate* sc, TextLogitCandidate* o, CuSt s) {
    return ops().mtp_vocab.argmax_f32(l, v, sc, o, s);
}

CuErr text_argmax_finite(const CuBf16* l, int v, TextLogitCandidate* sc, TextLogitCandidate* o,
                         CuSt s) {
    return ops().mtp_vocab.argmax_finite(l, v, sc, o, s);
}

OptErr try_text_fp8_gemm_sm100(const std::uint8_t* w, const CuBf16* ws, TextFp8ActivationView in,
                               int r, int out_w, int in_w, CuBf16* o, CuSt s) {
    return from_opt(ops().gemm.try_fp8_gemm_sm100(w, ws, in, r, out_w, in_w, o, s, 0, 0));
}

OptErr try_text_fp8_gemm_sm100(const std::uint8_t* w, const CuBf16* ws, TextFp8ActivationView in,
                               int r, int out_w, int in_w, CuBf16* o, CuSt s, bool large,
                               bool grp) {
    return from_opt(ops().gemm.try_fp8_gemm_sm100(
        w, ws, in, r, out_w, in_w, o, s, static_cast<int32_t>(large), static_cast<int32_t>(grp)));
}

OptErr try_prefill_scaled_sm100(TextFp8ActivationView in, const std::uint8_t* w, const CuBf16* ws,
                                PrefillScaledShape sh, CuBf16* o, CuBf16* gs, CuBf16* us, CuSt s) {
    return from_opt(ops().gemm.try_prefill_scaled_sm100(in, w, ws, sh, o, gs, us, s));
}

OptErr try_prefill_fp8_packed_sm100(TextFp8ActivationView in, int r, int in_w,
                                    std::initializer_list<PrefillFp8Projection> p, CuSt s,
                                    bool grp) {
    return from_opt(ops().gemm.try_prefill_fp8_packed_sm100(in, r, in_w, p.begin(), p.size(), s,
                                                            static_cast<int32_t>(grp)));
}

OptErr try_prefill_fp8_packed_sm100(TextFp8ActivationView in, int r, int in_w,
                                    const PrefillFp8Projection* p, std::size_t cnt, CuSt s,
                                    bool grp) {
    return from_opt(
        ops().gemm.try_prefill_fp8_packed_sm100(in, r, in_w, p, cnt, s, static_cast<int32_t>(grp)));
}

OptErr try_target_fp8_tc(const TextFp8DecodeTarget* t, int nt, int iw, const TextFp8Projection* r,
                         int n, CuBf16* sc, CuSt s) {
    return from_opt(ops().gemm.try_target_fp8_tc(t, nt, iw, r, n, sc, s));
}

OptErr try_target_fp8_gate_up(const TextFp8DecodeTarget (&t)[2], int iw, TargetFp8GateActivations a,
                              int count, CuSt s) {
    return from_opt(ops().gemm.try_target_fp8_gate_up(t, iw, a, count, s));
}

OptErr try_text_bf16_decode_sm100(const CuBf16* w, const CuBf16* x, int ow, int iw, int rows,
                                  CuBf16* o, CuSt s) {
    return from_opt(ops().gemm.try_bf16_decode_sm100(w, x, ow, iw, rows, o, s));
}

OptErr project_bf16_head_wide(const CuBf16* w, int ow, int iw, const Bf16HeadRow* r, int n,
                              CuBf16* packed, CuSt s) {
    return from_opt(ops().gemm.project_bf16_head_wide(w, ow, iw, r, n, packed, s));
}

OptErr project_bf16_head(const CuBf16* w, int ow, int iw, const Bf16HeadRow* r, int n,
                         CuBf16* packed, CuBf16* logits, CuSt s) {
    return from_opt(ops().gemm.project_bf16_head(w, ow, iw, r, n, packed, logits, s));
}

std::size_t text_gdn_workspace_bytes(int rows) {
    return ops().gdn.workspace_bytes(rows);
}

std::size_t text_gdn_local_workspace_bytes(int rows) {
    return ops().gdn.local_workspace_bytes(rows);
}

CuErr text_gdn_forward(int n, TextGdnMode mode, const CuBf16* qkv, const CuBf16* z, const CuBf16* b,
                       const CuBf16* a, TextGdnWeights w, TextGdnState st, CuBf16* ws,
                       std::size_t cb, CuBf16* o, CuSt s, TextGdnPrefillCheckpoints cp) {
    return ops().gdn.forward(n, mode, qkv, z, b, a, w, st, ws, cb, o, s, cp);
}

CuErr text_gdn_forward_local(int n, TextGdnMode m, const CuBf16* qkv, const CuBf16* z,
                             const CuBf16* b, const CuBf16* a, TextGdnWeights w, TextGdnState st,
                             CuBf16* ws, std::size_t cb, CuBf16* o, CuSt s,
                             TextGdnPrefillCheckpoints cp) {
    return ops().gdn.forward_local(n, m, qkv, z, b, a, w, st, ws, cb, o, s, cp);
}

namespace decode_proj {

OptErr prepare_launch(CuSt s, LaunchTarget& tgt) {
    return from_opt(ops().gemm.prepare_launch(s, &tgt));
}

bool aligned16(const void* p) {
    return ops().gemm.aligned16(p) != 0;
}

OptErr prepare_bf16_single_split(const LaunchTarget& tgt, int rbs, int chunks) {
    return from_opt(ops().gemm.prepare_bf16_single_split(&tgt, rbs, chunks));
}

CUresult encode_map(const LaunchTarget& tgt, CUtensorMap& m, const void* d, CUtensorMapDataType t,
                    int eb, int rows, int w, int br) {
    return ops().gemm.encode_map(&tgt, &m, d, t, eb, rows, w, br);
}

}

namespace gdn_replay_ssm {

CuErr launch(bool loc, Lane l, TextGdnWeights w, CuSt s, const State* dev) {
    return ops().gdn.replay_launch_one(static_cast<int32_t>(loc), l, w, s, dev);
}

CuErr launch(bool loc, const Lanes& l, int cnt, int mr, TextGdnWeights w, CuSt s) {
    return ops().gdn.replay_launch_packed(static_cast<int32_t>(loc), &l, cnt, mr, w, s);
}

CuErr launch(bool loc, const Lane* lanes, int cnt, int mr, TextGdnWeights w, CuSt s) {
    return ops().gdn.replay_launch_ptr(static_cast<int32_t>(loc), lanes, cnt, mr, w, s);
}

CuErr commit(Cursor* cursors, int layers, int acc, CuSt s) {
    return ops().gdn.replay_commit_cursors(cursors, layers, acc, s);
}

CuErr commit(const Lane* lanes, const int* acc, int cnt, CuSt s) {
    return ops().gdn.replay_commit_lanes(lanes, acc, cnt, s);
}

CuErr materialize(bool loc, State st, TextGdnState dst, CuSt s, int bnd) {
    return ops().gdn.replay_materialize(static_cast<int32_t>(loc), st, dst, s, bnd);
}

}

namespace vision_detail {

CuErr cast_patches(const float* in, Bf16* o, int n, CuSt s) {
    return ops().vision.cast_patches(in, o, n, s);
}

CuErr linear(const Bf16* in, Affine w, Bf16* o, int r, LinearWidths ws, CuSt s) {
    return ops().vision.linear(in, w, o, r, ws, s);
}

CuErr positions(const Bf16* tbl, Bf16* o, Grid g, CuSt s) {
    return ops().vision.positions(tbl, o, g, s);
}

CuErr add(Bf16* dst, const Bf16* v, int n, CuSt s) {
    return ops().vision.add(dst, v, n, s);
}

CuErr normalize(const Bf16* in, Affine w, Bf16* o, int r, CuSt s) {
    return ops().vision.normalize(in, w, o, r, s);
}

CuErr gelu(Bf16* d, int n, bool approx, CuSt s) {
    return ops().vision.gelu(d, n, static_cast<int32_t>(approx), s);
}

CuErr make_rotary(float2* tbl, Grid g, CuSt s) {
    return ops().vision.make_rotary(tbl, g, s);
}

CuErr rotate(const Bf16* qkv, const float2* tbl, Bf16* qk, Grid g, CuSt s) {
    return ops().vision.rotate(qkv, tbl, qk, g, s);
}

CuErr attend(const Bf16* qk, const Bf16* qkv, Bf16* ctx, Grid g, CuSt s) {
    return ops().vision.attend(qk, qkv, ctx, g, s);
}

}

namespace decoder {

CuErr decode_bf16_gdn_gates(const Bf16* wb, const Bf16* wa, const Bf16* in, int r, int w, Bf16* ob,
                            Bf16* oa, CuSt s) {
    return ops().gemm.decode_bf16_gdn_gates(wb, wa, in, r, w, ob, oa, s);
}

CuErr decode_bf16_gdn_gates_local(const Bf16* wb, const Bf16* wa, const Bf16* in, int r, int w,
                                  Bf16* ob, Bf16* oa, CuSt s) {
    return ops().gemm.decode_bf16_gdn_gates_local(wb, wa, in, r, w, ob, oa, s);
}

OptErr try_verify_bf16_gdn_gates(const Bf16* wb, const Bf16* wa, const VerifyGdnGateRow* r, int n,
                                 CuSt s) {
    return from_opt(ops().gemm.try_verify_bf16_gdn_gates(wb, wa, r, n, s));
}

OptErr try_verify_bf16_gdn_gates_local(const Bf16* wb, const Bf16* wa, const VerifyGdnGateRow* r,
                                       int n, CuSt s) {
    return from_opt(ops().gemm.try_verify_bf16_gdn_gates_local(wb, wa, r, n, s));
}

CuErr decode_bf16_lm_head(const Bf16* w, const Bf16* in, int r, int d, Bf16* o, CuSt s) {
    return ops().gemm.decode_bf16_lm_head(w, in, r, d, o, s);
}

CuErr quantize_draft_head_int8(const Bf16* in, int r, std::uint8_t* v, float* m, CuSt s) {
    return ops().mtp_vocab.quantize_draft_head_int8(in, r, v, m, s);
}

CuErr decode_draft_head_int8(const std::uint8_t* w, const float* wm, const Bf16* in,
                             std::uint8_t* v, float* mi, Bf16* o, CuSt s, int vr) {
    return ops().mtp_vocab.decode_draft_head_int8(w, wm, in, v, mi, o, s, vr);
}

CuErr draft_argmax_wave(DraftArgmaxRows r, int cnt, int w, bool f, CuSt s) {
    return ops().mtp_vocab.draft_argmax_wave(r, cnt, w, static_cast<int32_t>(f), s);
}

CuErr decode_draft_head_int8_batch(const std::uint8_t* w, const float* wm,
                                   const DraftInt8Projection* r, int n, CuSt s, int vr) {
    return ops().mtp_vocab.decode_draft_head_int8_batch(w, wm, r, n, s, vr);
}

CuErr decode_bf16_lm_head_batch(const Bf16* w, int r, int d, const DecodeHeadProjections& p,
                                CuSt s) {
    return ops().gemm.decode_bf16_lm_head_batch(w, r, d, p.data(), s);
}

CuErr decode_quantize_fp8(const Bf16* in, int w, TextFp8Activation o, CuSt s) {
    return ops().norm_quant.decode_quantize_fp8(in, w, o, s);
}

CuErr verify_quantize_fp8(VerifyQuantizeRows r, int w, CuSt s) {
    return ops().norm_quant.verify_quantize_fp8(r, w, s);
}

CuErr verify_quantize_partial_fp8(VerifyQuantizeRows r, int n, int w, CuSt s) {
    return ops().norm_quant.verify_quantize_partial_fp8(r, n, w, s);
}

CuErr verify_quantize_fp8_wide(WideVerifyQuantizeRows r, int n, int w, CuSt s) {
    return ops().norm_quant.verify_quantize_fp8_wide(&r, n, w, s);
}

CuErr verify_rms_quantize(VerifyRmsQuantizeRows r, const Bf16* w, CuSt s) {
    return ops().norm_quant.verify_rms_quantize(r, w, s);
}

CuErr verify_rms_quantize_partial(VerifyRmsQuantizeRows r, int n, const Bf16* w, CuSt s) {
    return ops().norm_quant.verify_rms_quantize_partial(r, n, w, s);
}

CuErr verify_rms_quantize_wide(WideVerifyRmsQuantizeRows r, int n, const Bf16* w, CuSt s) {
    return ops().norm_quant.verify_rms_quantize_wide(&r, n, w, s);
}

OptErr try_prefill_bf16_gdn_gates(const Bf16* wb, const Bf16* wa, const Bf16* in, int r, Bf16* ob,
                                  Bf16* oa, CuSt s) {
    return from_opt(ops().gemm.try_prefill_bf16_gdn_gates(wb, wa, in, r, ob, oa, s));
}

OptErr try_prefill_bf16_gdn_gates_sm100(const Bf16* wb, const Bf16* wa, const Bf16* in, int rows,
                                        Bf16* ob, Bf16* oa, void* sc, std::size_t sb, CuSt s) {
    return from_opt(
        ops().gemm.try_prefill_bf16_gdn_gates_sm100(wb, wa, in, rows, ob, oa, sc, sb, s));
}

OptErr try_prefill_bf16_gdn_gates_local(const Bf16* wb, const Bf16* wa, const Bf16* in, int r,
                                        Bf16* ob, Bf16* oa, CuSt s) {
    return from_opt(ops().gemm.try_prefill_bf16_gdn_gates_local(wb, wa, in, r, ob, oa, s));
}

OptErr try_prefill_bf16_gdn_gates_sm100_local(const Bf16* wb, const Bf16* wa, const Bf16* in,
                                              int rows, Bf16* ob, Bf16* oa, void* sc,
                                              std::size_t sb, CuSt s) {
    return from_opt(
        ops().gemm.try_prefill_bf16_gdn_gates_sm100_local(wb, wa, in, rows, ob, oa, sc, sb, s));
}

CuErr tensor_core_prefill_gdn(int r, const Bf16* qkv, const Bf16* z, const Bf16* b, const Bf16* a,
                              TextGdnWeights w, TextGdnState st, Bf16* ws, float2* g,
                              TextFp8Activation o, CuSt s, void* sc, std::size_t cb,
                              TextGdnPrefillCheckpoints cp) {
    return ops().gdn.prefill(r, qkv, z, b, a, w, st, ws, g, o, s, sc, cb, cp);
}

CuErr tensor_core_prefill_gdn_local(int r, const Bf16* qkv, const Bf16* z, const Bf16* b,
                                    const Bf16* a, TextGdnWeights w, TextGdnState st, Bf16* ws,
                                    float2* g, TextFp8Activation o, CuSt s, void* sc,
                                    std::size_t cb, TextGdnPrefillCheckpoints cp) {
    return ops().gdn.prefill_local(r, qkv, z, b, a, w, st, ws, g, o, s, sc, cb, cp);
}

OptErr tensor_core_prefill_gdn_group(const GdnPrefillSegment* in, int n, TextGdnWeights w, CuSt s) {
    return from_opt(ops().gdn.prefill_group(in, n, w, s));
}

OptErr tensor_core_prefill_gdn_group_local(const GdnPrefillSegment* in, int n, TextGdnWeights w,
                                           CuSt s) {
    return from_opt(ops().gdn.prefill_group_local(in, n, w, s));
}

CuErr tensor_core_prefill_rms_quantize(const Bf16* b, Bf16* res, const Bf16* w, int width, int rows,
                                       Bf16* norm, TextFp8Activation act, CuSt s, bool fg) {
    return ops().norm_quant.prefill_rms_quantize(b, res, w, width, rows, norm, act, s,
                                                 static_cast<int32_t>(fg));
}

OptErr try_prefill_rms_quantize_vector(const Bf16* b, Bf16* res, const Bf16* w, Bf16* norm,
                                       TextFp8Activation act, CuSt s) {
    return from_opt(ops().norm_quant.try_prefill_rms_quantize_vector(b, res, w, norm, act, s));
}

bool aligned_prefill_peer_norm(const PrefillPeerNormRow& r) {
    return ops().norm_quant.aligned_prefill_peer_norm(&r) != 0;
}

CuErr prefill_peer_rms_quantize(PrefillPeerNormRow r, const Bf16* peer, CuSt s) {
    return ops().norm_quant.prefill_peer_rms_quantize(r, peer, s);
}

CuErr prefill_peer_rms_quantize_rows(PrefillPeerNormRow r, const Bf16* peer, int rank, int rows,
                                     bool vec, bool fg, CuSt s) {
    return ops().norm_quant.prefill_peer_rms_quantize_rows(
        r, peer, rank, rows, static_cast<int32_t>(vec), static_cast<int32_t>(fg), s);
}

CuErr tensor_core_prefill_swiglu_quantize(const Bf16* g, const Bf16* u, int w, int rows,
                                          TextFp8Activation act, CuSt s) {
    return ops().norm_quant.prefill_swiglu_quantize(g, u, w, rows, act, s);
}

CuErr mtp_seed_project_kv(const Fp8Weight& k, const Fp8Weight& v, TextFp8ActivationView in,
                          int rows, Bf16* keys, Bf16* vals, CuSt s) {
    return ops().gemm.mtp_seed_project_kv(&k, &v, in, rows, keys, vals, s);
}

CuErr normalize_draft_inputs(DraftRmsInputRows r, const Bf16* ew, const Bf16* hw, int n, CuSt s) {
    return ops().norm_quant.normalize_draft_inputs(r, ew, hw, n, s);
}

CuErr normalize_draft_output(const DraftRmsRows& r, const Bf16* w, int n, CuSt s) {
    return ops().norm_quant.normalize_draft_output(&r, w, n, s);
}

CuErr pack_tc_vocab_rms(const TcVocabRmsRows& r, const Bf16* w, Bf16* pk, CuSt s) {
    return ops().norm_quant.pack_tc_vocab_rms(&r, w, pk, s);
}

OptErr prepare_draft_depth(DraftDepthScratch& sc, const std::uint8_t* w, bool tp, CuSt s, int vr) {
    return from_opt(ops().mtp_vocab.prepare_draft_depth(&sc, w, static_cast<int32_t>(tp), s, vr));
}

CuErr project_draft_depth(const DraftDepthScratch& sc, const float* m, const DraftDepthRows& r,
                          int cnt, CuSt s, int vr) {
    return ops().mtp_vocab.project_draft_depth(&sc, m, &r, cnt, s, vr);
}

CuErr score_draft_depth_fused(const DraftDepthScratch& sc, const float* m, const DraftDepthRows& r,
                              int cnt, TextLogitCandidate* const* w, CuSt s, int vr) {
    return ops().mtp_vocab.score_draft_depth_fused(&sc, m, &r, cnt, w, s, vr);
}

cudaError_t row_copy_gather(const void* w, std::int32_t v, const std::int32_t* t, void* const* d,
                            std::int32_t n, std::size_t b, cudaStream_t s) {
    return ops().rows.gather(w, v, t, d, n, b, s);
}

cudaError_t row_copy_gather_device(const void* w, const std::int32_t* t, void* const* d,
                                   std::int32_t n, std::size_t b, cudaStream_t s) {
    return ops().rows.gather_device(w, t, d, n, b, s);
}

cudaError_t row_copy_scatter(const void* src, void* const* d, std::int32_t n, std::size_t b,
                             cudaStream_t s) {
    return ops().rows.scatter(src, d, n, b, s);
}

cudaError_t row_copy_paired_device(const RowCopyPair* src, const RowCopyPair* dst, std::int32_t n,
                                   std::size_t b, bool first, cudaStream_t s) {
    return ops().rows.paired_device(src, dst, n, b, static_cast<int32_t>(first), s);
}

size_t sampling_workspace_bytes() {
    return ops().sampling.workspace_bytes();
}

cudaError_t sample_logits(const __nv_bfloat16* scores, int vocabulary, int* token,
                          SamplingParameters parameters, int position, void* workspace,
                          cudaStream_t stream) {
    return ops().sampling.sample_bf16(scores, vocabulary, token, parameters, position, workspace,
                                      stream);
}

cudaError_t sample_logits_rows(const SamplingRow* rows, int count, int vocabulary, void* single_ws,
                               size_t batch_bytes, void* batch_ws, cudaStream_t stream) {
    return ops().sampling.sample_rows(rows, count, vocabulary, single_ws, batch_bytes, batch_ws,
                                      stream);
}

size_t biased_sampling_workspace_bytes(int vocabulary) {
    return ops().sampling.biased_workspace_bytes(vocabulary);
}

cudaError_t sample_logits(const float* scores, int vocabulary, int* token,
                          SamplingParameters parameters, int position, void* workspace,
                          size_t workspace_bytes, cudaStream_t stream) {
    return ops().sampling.sample_f32(scores, vocabulary, token, parameters, position, workspace,
                                     workspace_bytes, stream);
}

cudaError_t adjust_logits(const __nv_bfloat16* source, float* scores, int vocabulary,
                          const DecoderLogitBias* bias, int count, LogitMasks masks,
                          OutputPenalties penalties, int previous_token, cudaStream_t stream) {
    return ops().sampling.adjust_logits(source, scores, vocabulary, bias, count, masks, penalties,
                                        previous_token, stream);
}

size_t repetition_workspace_bytes(int vocabulary, bool ranked) {
    return ops().sampling.repetition_workspace_bytes(vocabulary, static_cast<int32_t>(ranked));
}

cudaError_t select_repetition_logits(const __nv_bfloat16* source, int vocabulary,
                                     const DecoderLogitBias* bias, int bias_count, LogitMasks masks,
                                     OutputPenalties penalties, int previous_token,
                                     RepetitionSelection selection, void* workspace, size_t bytes,
                                     cudaStream_t stream) {
    return ops().sampling.select_repetition_logits(source, vocabulary, bias, bias_count, masks,
                                                   penalties, previous_token, selection, workspace,
                                                   bytes, stream);
}

cudaError_t check_allowed_logit(const float* scores, int* token, cudaStream_t stream) {
    return ops().sampling.check_allowed_logit(scores, token, stream);
}

size_t generated_logprob_workspace_bytes() {
    return ops().sampling.generated_logprob_workspace_bytes();
}

cudaError_t enqueue_generated_logprobs(const __nv_bfloat16* logits, int vocabulary,
                                       const TextLogitCandidate* winner, int top, void* workspace,
                                       GeneratedLogprobReadback* host, cudaStream_t stream,
                                       const float* biased_logits) {
    return ops().sampling.enqueue_generated_logprobs(logits, vocabulary, winner, top, workspace,
                                                     host, stream, biased_logits);
}

cudaError_t enqueue_prompt_logprobs(const __nv_bfloat16* logits, int vocabulary, int token, int top,
                                    void* workspace, GeneratedLogprobReadback* host,
                                    cudaStream_t stream) {
    return ops().sampling.enqueue_prompt_logprobs(logits, vocabulary, token, top, workspace, host,
                                                  stream);
}

cudaError_t mask_constrained_logits(const __nv_bfloat16* src, const uint32_t* mask,
                                    __nv_bfloat16* dst, int n, cudaStream_t stream) {
    return ops().sampling.mask_constrained_logits(src, mask, dst, n, stream);
}

cudaError_t remap_constrained_token(const __nv_bfloat16* logits, const int* ids, int n, int* token,
                                    cudaStream_t stream) {
    return ops().sampling.remap_constrained_token(logits, ids, n, token, stream);
}

cudaError_t gather_constrained_logits(const __nv_bfloat16* src, const int* ids, __nv_bfloat16* dst,
                                      int n, cudaStream_t stream) {
    return ops().sampling.gather_constrained_logits(src, ids, dst, n, stream);
}

namespace draft_stream {

cudaError_t prepare() {
    return ops().gemm.draft_stream_prepare();
}

cudaError_t project_fc(const __nv_bfloat16* weight, const TextBf16Projection* rows, int n,
                       cudaStream_t stream) {
    return ops().gemm.draft_stream_project_fc(weight, rows, n, stream);
}

cudaError_t project_kv(const std::uint8_t* key, const __nv_bfloat16* ks, const std::uint8_t* value,
                       const __nv_bfloat16* vs, const TextFp8Projection* rows, int n,
                       cudaStream_t stream) {
    return ops().gemm.draft_stream_project_kv(key, ks, value, vs, rows, n, stream);
}

}

namespace tc_vocab {

CuErr configure_packet_scores(int count) {
    return ops().mtp_vocab.configure_packet_scores(count);
}

CuErr configure_paired_scores() {
    return ops().mtp_vocab.configure_paired_scores();
}

CuErr configure_short_screen() {
    return ops().mtp_vocab.configure_short_screen();
}

CuErr configure_short_seeds() {
    return ops().mtp_vocab.configure_short_seeds();
}

CuErr configure_short_replay() {
    return ops().mtp_vocab.configure_short_replay();
}

CuErr launch_pack_inputs(int count, const Inputs& in, Bf16* o, CuSt s) {
    return ops().mtp_vocab.launch_pack_inputs(count, &in, o, s);
}

CuErr launch_shared_stats(int count, const Bf16* orig, const std::uint8_t* q, const float* mx,
                          Stats* o, CuSt s) {
    return ops().mtp_vocab.launch_shared_stats(count, orig, q, mx, o, s);
}

CuErr launch_vocabulary_scores(const CUtensorMap& w, const CUtensorMap& in, int* sc, int count,
                               CuSt s) {
    return ops().mtp_vocab.launch_vocabulary_scores(&w, &in, sc, count, s);
}

CuErr launch_paired_scores(const CUtensorMap& w, const CUtensorMap& in, int* sc, CuSt s) {
    return ops().mtp_vocab.launch_paired_scores(&w, &in, sc, s);
}

CuErr launch_lower_bounds(int count, int* sc, const Stats* w, const Stats* in, Winner* seeds,
                          CuSt s) {
    return ops().mtp_vocab.launch_lower_bounds(count, sc, w, in, seeds, s);
}

CuErr launch_thresholds(int count, const Winner* seeds, const Bf16* w, const Inputs& in, float* th,
                        CuSt s) {
    return ops().mtp_vocab.launch_thresholds(count, seeds, w, &in, th, s);
}

CuErr launch_candidates(int count, const int* b, const float* th, int* c, int* id, CuSt s) {
    return ops().mtp_vocab.launch_candidates(count, b, th, c, id, s);
}

CuErr launch_refine(int count, const Bf16* w, const Inputs& in, const int* c, const int* id,
                    Winner* p, CuSt s) {
    return ops().mtp_vocab.launch_refine(count, w, &in, c, id, p, s);
}

CuErr launch_finish(int count, const Winner* p, const Outputs& o, CuSt s) {
    return ops().mtp_vocab.launch_finish(count, p, &o, s);
}

CuErr launch_screen_short(const CUtensorMap& w, const CUtensorMap& in, const Stats* ws,
                          const Stats* is, int* up, float* lo, CuSt s) {
    return ops().mtp_vocab.launch_screen_short(&w, &in, ws, is, up, lo, s);
}

CuErr launch_select_short(const float* lo, float* th, int* seeds, CuSt s) {
    return ops().mtp_vocab.launch_select_short(lo, th, seeds, s);
}

CuErr launch_improve_short(const CUtensorMap& w, const CUtensorMap& in, const int* seeds, float* th,
                           CuSt s) {
    return ops().mtp_vocab.launch_improve_short(&w, &in, seeds, th, s);
}

CuErr launch_collect_short(const int* up, const float* th, ShortCandidates* c, CuSt s) {
    return ops().mtp_vocab.launch_collect_short(up, th, c, s);
}

CuErr launch_replay_short(const CUtensorMap& w, const CUtensorMap& in, const int* up,
                          const float* th, const ShortCandidates* c, Winner* p, CuSt s) {
    return ops().mtp_vocab.launch_replay_short(&w, &in, up, th, c, p, s);
}

CuErr launch_finish_short(const ShortCandidates* c, const Winner* p, const Outputs& o, CuSt s) {
    return ops().mtp_vocab.launch_finish_short(c, p, &o, s);
}

}
}
}
