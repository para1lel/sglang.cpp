#include "sglang/model_deepseek_v41/detail/ops_client.h"
#include "sglang/model_deepseek_v41/core.h"
#include "sglang/model_deepseek_v41/megamoe_gemm.h"
#include <atomic>
#include <cstddef>
#include <stdexcept>
namespace sglang::deepseek_v41 {
namespace {
std::atomic<const SglangOpsDeepSeekV41V1*>& slot() noexcept {
    static std::atomic<const SglangOpsDeepSeekV41V1*> ptr{nullptr};
    return ptr;
}
const SglangOpsDeepSeekV41V1& ops() noexcept {
    return ops_deepseek_v41();
}
[[noreturn]] void throw_abi_err(const SglangErrorV1& err, const char* fallback) {
    throw std::runtime_error(err.message[0] != '\0' ? err.message : fallback);
}
static_assert(sizeof(QuerySpan) == sizeof(SglangOpsDeepSeekQuerySpanV1));
static_assert(alignof(QuerySpan) == alignof(SglangOpsDeepSeekQuerySpanV1));
static_assert(sizeof(PairEmission) == sizeof(SglangOpsDeepSeekPairEmissionV1));
static_assert(alignof(PairEmission) == alignof(SglangOpsDeepSeekPairEmissionV1));
static_assert(sizeof(OrdinarySample) == sizeof(SglangOpsDeepSeekOrdinarySampleV1));
static_assert(alignof(OrdinarySample) == alignof(SglangOpsDeepSeekOrdinarySampleV1));
static_assert(offsetof(OrdinarySample, greedy) ==
              offsetof(SglangOpsDeepSeekOrdinarySampleV1, greedy));
static_assert(sizeof(EngramPackedRow) == sizeof(SglangOpsDeepSeekEngramPackedRowV1));
static_assert(alignof(EngramPackedRow) == alignof(SglangOpsDeepSeekEngramPackedRowV1));
static_assert(sizeof(megamoe_detail::SlotMeta) == sizeof(SglangOpsDeepSeekSlotMetaV1));
static_assert(alignof(megamoe_detail::SlotMeta) == alignof(SglangOpsDeepSeekSlotMetaV1));
static_assert(sizeof(DraftDraws) == sizeof(SglangOpsDeepSeekDraftDrawsV1));
static_assert(sizeof(DraftRandom) == sizeof(SglangOpsDeepSeekDraftRandomV1));
static_assert(sizeof(DraftCommit) == sizeof(SglangOpsDeepSeekDraftCommitV1));
static_assert(sizeof(DraftVerification) == sizeof(SglangOpsDeepSeekDraftVerificationV1));
static_assert(sizeof(DraftVerificationResult) ==
              sizeof(SglangOpsDeepSeekDraftVerificationResultV1));
static_assert(sizeof(VerificationDraws) == sizeof(SglangOpsDeepSeekVerificationDrawsV1));
static_assert(offsetof(VerificationDraws, greedy) ==
              offsetof(SglangOpsDeepSeekVerificationDrawsV1, greedy));
static_assert(sizeof(VerificationRow) == sizeof(SglangOpsDeepSeekVerificationRowV1));
static_assert(offsetof(VerificationRow, accepted) ==
              offsetof(SglangOpsDeepSeekVerificationRowV1, accepted));
static_assert(offsetof(VerificationRow, greedy_token) ==
              offsetof(SglangOpsDeepSeekVerificationRowV1, greedy_token));
static_assert(sizeof(DraftContextBatch) == sizeof(SglangOpsDeepSeekDraftContextBatchV1));
static_assert(alignof(DraftContextBatch) == alignof(SglangOpsDeepSeekDraftContextBatchV1));
static_assert(sizeof(VerificationGeometry) == sizeof(SglangOpsDeepSeekVerificationGeometryV1));
SglangOpsDeepSeekMatrixV1 to_abi(Matrix m) noexcept {
    return {m.data, m.scales, m.rows, m.cols, static_cast<uint8_t>(m.format)};
}
SglangOpsDeepSeekQuerySpanV1 to_abi(QuerySpan s) noexcept {
    return {
        s.swa_ring_base,   s.swa_chunk_base, s.swa_ring_rows,  s.swa_first,       s.swa_end,
        s.swa_chunk_first, s.page_offset,    s.global_visible, s.attention_phase,
    };
}
const SglangOpsDeepSeekQuerySpanV1* to_abi(const QuerySpan* p) noexcept {
    return reinterpret_cast<const SglangOpsDeepSeekQuerySpanV1*>(p);
}
SglangOpsDeepSeekCacheViewV1 to_abi(CacheView c) noexcept {
    return {c.swa_ring, c.swa_chunk, c.global, c.pages, c.page_rows};
}
SglangOpsDeepSeekSparseAttentionPlanV1 to_abi(SparseAttentionPlan p) noexcept {
    return {to_abi(p.cache), p.rows, p.top_k, p.heads, p.scale};
}
SglangOpsDeepSeekSparseAttentionOutputV1 to_abi(SparseAttentionOutput o) noexcept {
    return {o.values, o.scales};
}
SglangOpsDeepSeekRetainedBatchV1 to_abi(RetainedBatch b) noexcept {
    return {
        b.query,          b.sink,         to_abi(b.spans),  b.selected,  b.rotary,
        to_abi(b.output), to_abi(b.plan), b.physical_pages, b.workspace,
    };
}
SglangOpsDeepSeekPrefillCacheV1 to_abi(PrefillCache c) noexcept {
    return {
        to_abi(c.source), to_abi(c.first),   c.physical_pages, c.global_rows,
        c.window_end,     c.page_table_rows, c.ring_rows,      c.chunk_rows,
    };
}
SglangOpsDeepSeekPrefillBatchV1 to_abi(PrefillBatch b) noexcept {
    return {
        b.query,        b.sink,           to_abi(b.spans),  b.selected,       b.rotary,
        b.kv,           to_abi(b.output), b.rows,           b.top_k,          b.global_rows,
        b.window_first, b.kv_rows,        to_abi(b.source), b.physical_pages, b.heads,
        b.scale,
    };
}
SglangOpsDeepSeekIndexPlanV1 to_abi(IndexPlan p) noexcept {
    return {
        p.keys,
        p.pages,
        to_abi(p.spans),
        p.candidates,
        p.candidate_output,
        p.selected,
        p.scores,
        p.page_rows,
        p.rows,
        p.heads,
        p.top_k,
        p.candidate_count,
        p.score_stride,
        p.selection_scratch,
        p.paged64_keys,
        p.physical_page_count,
        p.physical_map_offset,
        p.max_visible,
    };
}
SglangOpsDeepSeekBf16ProjectionV1 to_abi(Bf16Projection p) noexcept {
    return {to_abi(p.weight), p.output};
}
SglangOpsDeepSeekEngramHashLayoutV1 to_abi(const EngramHashLayout& l) noexcept {
    SglangOpsDeepSeekEngramHashLayoutV1 out{};
    for (int i = 0; i < engram_lookbacks; ++i)
        out.multipliers[i] = l.multipliers[i];
    for (int i = 0; i < engram_columns; ++i)
        out.columns[i] = {l.columns[i].reciprocal, l.columns[i].prime, l.columns[i].offset};
    for (int i = 0; i < max_ranks; ++i)
        out.shard_end[i] = l.shard_end[i];
    out.num_shards = l.num_shards;
    return out;
}
SglangOpsDeepSeekEngramOffsetsV1 to_abi(EngramOffsets o) noexcept {
    SglangOpsDeepSeekEngramOffsetsV1 out{};
    for (int i = 0; i < max_ranks; ++i)
        out.start[i] = o.start[i];
    return out;
}
SglangOpsDeepSeekEngramPeerTablesV1 to_abi(EngramPeerTables p) noexcept {
    SglangOpsDeepSeekEngramPeerTablesV1 out{};
    for (int i = 0; i < max_ranks; ++i)
        out.values[i] = p.values[i], out.scales[i] = p.scales[i];
    return out;
}
SglangOpsDeepSeekRankArenaV1 to_abi(const megamoe_detail::RankArena& a) noexcept {
    return {
        a.peer_x_fp8,
        a.peer_x_sf,
        a.peer_topk_idx,
        a.peer_topk_w,
        a.peer_combine_buf,
        a.barrier_flags,
        a.local_epoch,
        a.req_rows,
        a.staged_rows,
        a.shared_x_sf,
        a.shared_l1_out,
        a.shared_act_fp8,
        a.shared_act_sf,
        a.shared_l2_out,
        a.grouped_x_fp8,
        a.grouped_l1_out,
        a.grouped_l2_out,
        a.grouped_x_sf,
        a.grouped_x_sf_bytes,
        a.grouped_act_fp8,
        a.grouped_act_sf,
        a.grouped_act_sf_bytes,
        a.tokens_per_expert,
        a.expert_sf_off,
        a.total_assigned,
        reinterpret_cast<SglangOpsDeepSeekSlotMetaV1*>(a.slot_meta),
        a.ptr_b_l1,
        a.ptr_sfb_l1,
        reinterpret_cast<void**>(a.ptr_d_l1),
        a.ptr_b_l2,
        a.ptr_sfb_l2,
        reinterpret_cast<void**>(a.ptr_d_l2),
        a.cutlass_ws,
        a.cutlass_ws_bytes,
        a.total_bytes,
        a.unique_toks,
        a.total_unique,
    };
}
SglangOpsDeepSeekPeerTableV1 to_abi(const megamoe_detail::PeerTable& p) noexcept {
    SglangOpsDeepSeekPeerTableV1 out{};
    for (int i = 0; i < max_ranks; ++i) {
        out.x_fp8[i] = p.x_fp8[i];
        out.x_sf[i] = p.x_sf[i];
        out.topk_idx[i] = p.topk_idx[i];
        out.topk_w[i] = p.topk_w[i];
        out.combine_buf[i] = p.combine_buf[i];
        out.barrier_flags[i] = p.barrier_flags[i];
        out.staged_rows[i] = p.staged_rows[i];
    }
    out.ep_ranks = p.ep_ranks;
    return out;
}
SglangOpsDeepSeekRoutedGemmOpV1 to_abi(const megamoe_detail::RoutedGemmOp& op) noexcept {
    return {
        op.m,
        op.max_n,
        op.k,
        op.experts,
        op.global_experts,
        op.top_k,
        op.device,
        op.sm_count,
        op.use_2sm ? 1 : 0,
        op.tokens_per_expert,
        op.weight,
        op.weight_scales,
        op.act_ptrs,
        op.act_scale_ptrs,
        reinterpret_cast<void**>(op.out_ptrs),
        op.workspace,
        op.workspace_bytes,
    };
}
SglangOpsDeepSeekSharedGemmOpV1 to_abi(const megamoe_detail::SharedGemmOp& op) noexcept {
    return {
        op.rows, op.n,          op.k,      op.device,        op.sm_count,
        op.act,  op.act_scales, op.weight, op.weight_scales, op.output,
    };
}
}
void bind_ops_deepseek_v41(const SglangOpsDeepSeekV41V1* api) {
    if (api == nullptr || api->abi_version != SGLANG_OPS_DEEPSEEK_V41_ABI_V6 ||
        api->struct_size != sizeof(SglangOpsDeepSeekV41V1) ||
        api->sampling_engram.engram_gather_host == nullptr ||
        api->mhc.mhc_launch_shifted_fp8 == nullptr)
        throw std::invalid_argument("Incompatible sglang.ops.deepseek_v41 capability");
    const SglangOpsDeepSeekV41V1* expected = nullptr;
    if (!slot().compare_exchange_strong(expected, api, std::memory_order_release))
        throw std::runtime_error("sglang.ops.deepseek_v41 capability already bound");
}
void unbind_ops_deepseek_v41() noexcept {
    slot().store(nullptr, std::memory_order_release);
}
const SglangOpsDeepSeekV41V1& ops_deepseek_v41() noexcept {
    return *slot().load(std::memory_order_acquire);
}
cudaError_t linear(const void* in, Matrix w, void* out, int32_t n, Scalar in_t, Scalar out_t,
                   cudaStream_t s) {
    return ops().linear.linear(in, to_abi(w), out, n, static_cast<uint8_t>(in_t),
                               static_cast<uint8_t>(out_t), s);
}
cudaError_t linear_bf16(const void* in, Matrix w, void* out, int32_t n, Scalar out_t,
                        cudaStream_t s) {
    return ops().linear.linear_bf16(in, to_abi(w), out, n, static_cast<uint8_t>(out_t), s);
}
cudaError_t grouped_linear_mxfp8(const uint8_t* in, const uint8_t* in_sc, Matrix w, uint8_t* out,
                                 uint8_t* out_sc, int32_t n, int32_t g, cudaStream_t s) {
    return ops().linear.grouped_linear_mxfp8(in, in_sc, to_abi(w), out, out_sc, n, g, s);
}
cudaError_t linear_mxfp8(const uint8_t* in, const uint8_t* in_sc, Matrix w, void* out, int32_t n,
                         cudaStream_t s) {
    return ops().linear.linear_mxfp8(in, in_sc, to_abi(w), out, n, s);
}
cudaError_t quantize_prefill_mxfp8(const void* in, uint8_t* pk, uint8_t* sc, int64_t vals,
                                   cudaStream_t s) {
    return ops().linear.quantize_prefill_mxfp8(in, pk, sc, vals, s);
}
cudaError_t linear_prefill_mxfp8(const void* in, Matrix w, void* out, int32_t n, uint8_t* pk,
                                 uint8_t* sc, cudaStream_t s, int32_t g, int32_t max_rows) {
    return ops().linear.linear_prefill_mxfp8(in, to_abi(w), out, n, pk, sc, s, g, max_rows);
}
cudaError_t linear_pair_mxfp8(const void* in, Bf16Projection f, Bf16Projection g, int32_t n,
                              uint8_t* pk, uint8_t* sc, cudaStream_t s) {
    return ops().linear.linear_pair_mxfp8(in, to_abi(f), to_abi(g), n, pk, sc, s);
}
cudaError_t dspark_output_mxfp8(const void* in, Matrix w, void* out, int32_t n, void* ws,
                                size_t bytes, cudaStream_t s) {
    return ops().linear.dspark_output_mxfp8(in, to_abi(w), out, n, ws, bytes, s);
}
cudaError_t embedding(const void* t, int32_t v, int32_t w, const int32_t* tok, void* out, int32_t n,
                      cudaStream_t s) {
    return ops().elementwise.embedding(t, v, w, tok, out, n, s);
}
cudaError_t rms_norm(const void* in, const void* wt, void* out, int32_t n, int32_t w, float eps,
                     cudaStream_t s) {
    return ops().elementwise.rms_norm(in, wt, out, n, w, eps, s);
}
cudaError_t rms_norm_fp32(const float* in, const void* wt, void* out, int32_t n, int32_t w,
                          float eps, cudaStream_t s) {
    return ops().elementwise.rms_norm_fp32(in, wt, out, n, w, eps, s);
}
cudaError_t rope(void* in, const float* fq, const int32_t* pos, int32_t r, int32_t h, int32_t w,
                 int32_t rw, bool inv, cudaStream_t s) {
    return ops().elementwise.rope(in, fq, pos, r, h, w, rw, inv ? 1 : 0, s);
}
cudaError_t gather_rows(const void* in, const int32_t* idx, void* out, int32_t n, int32_t w,
                        cudaStream_t s) {
    return ops().elementwise.gather_rows(in, idx, out, n, w, s);
}
cudaError_t dspark_tokens(const int32_t* a, int32_t noise, int32_t* out, int32_t r, int32_t bs,
                          cudaStream_t s) {
    return ops().elementwise.dspark_tokens(a, noise, out, r, bs, s);
}
cudaError_t pack(const void* in, const int64_t* sl, uint8_t* out, int32_t n, CacheFormat f,
                 cudaStream_t s) {
    return ops().elementwise.pack(in, sl, out, n, static_cast<uint8_t>(f), s);
}
cudaError_t pack_global_nvfp4(const void* in, const float* fq, const int32_t* pos,
                              const int64_t* sl, uint8_t* out, int32_t n, cudaStream_t s) {
    return ops().elementwise.pack_global_nvfp4(in, fq, pos, sl, out, n, s);
}
cudaError_t copy_cache_rows(const void* src, const int32_t* sr, const int64_t* dr, void* dst,
                            int32_t n, int32_t rb, cudaStream_t s) {
    return ops().elementwise.copy_cache_rows(src, sr, dr, dst, n, rb, s);
}
cudaError_t copy_cache_rows_layers(const void* src, const int32_t* sr, const int64_t* dr, void* dst,
                                   int32_t n, int32_t rb, int32_t layers, int64_t src_layer_bytes,
                                   int64_t dst_layer_bytes, cudaStream_t s) {
    return ops().elementwise.copy_cache_rows_layers(src, sr, dr, dst, n, rb, layers,
                                                    src_layer_bytes, dst_layer_bytes, s);
}
cudaError_t compress_pairs(const float* p, const float* g, const float* sv, const float* svg,
                           const PairEmission* e, const void* nm, void* lat, int32_t n, float eps,
                           cudaStream_t s) {
    return ops().elementwise.compress_pairs(
        p, g, sv, svg, reinterpret_cast<const SglangOpsDeepSeekPairEmissionV1*>(e), nm, lat, n, eps,
        s);
}
cudaError_t attention_rotary_rows(const int32_t* p, const float* f, float* rot, int32_t n,
                                  cudaStream_t s) {
    return ops().elementwise.attention_rotary_rows(p, f, rot, n, s);
}
cudaError_t gather_vocab_shards(VocabShards shards, void* out, int32_t rows, int32_t shard_bytes,
                                cudaStream_t s) {
    SglangOpsDeepSeekVocabShardsV1 sh{};
    for (int i = 0; i < max_ranks; ++i)
        sh.ptr[i] = shards.ptr[i];
    sh.num_shards = shards.num_shards;
    return ops().elementwise.gather_vocab_shards(sh, out, rows, shard_bytes, s);
}
uint64_t retained_sparse_workspace(int32_t n) {
    return ops().attention.retained_sparse_workspace(n);
}
cudaError_t retained_sparse_attention(RetainedBatch b, cudaStream_t s) {
    return ops().attention.retained_sparse_attention(to_abi(b), s);
}
cudaError_t sparse_attention(const void* q, const float* sk, const QuerySpan* sp, CacheView c,
                             const int32_t* sel, void* out, int32_t n, int32_t h, int32_t k,
                             float sc, cudaStream_t s) {
    return ops().attention.sparse_attention(q, sk, to_abi(sp), to_abi(c), sel, out, n, h, k, sc, s);
}
size_t sparse_attention_workspace(int32_t n, int32_t k) {
    return ops().attention.sparse_attention_workspace(n, k);
}
cudaError_t sparse_attention_mxfp8(const void* q, const float* sk, const QuerySpan* sp,
                                   const int32_t* sel, const float* rot, SparseAttentionOutput out,
                                   SparseAttentionPlan pl, void* ws, cudaStream_t s) {
    return ops().attention.sparse_attention_mxfp8(q, sk, to_abi(sp), sel, rot, to_abi(out),
                                                  to_abi(pl), ws, s);
}
int32_t fused_sparse_prefill_shared_kv_limit() {
    return ops().attention.fused_sparse_prefill_shared_kv_limit();
}
cudaError_t gather_sparse_prefill(PrefillCache c, void* kv, cudaStream_t s) {
    return ops().attention.gather_sparse_prefill(to_abi(c), kv, s);
}
size_t fast_sparse_prefill_workspace(int32_t n) {
    return ops().attention.fast_sparse_prefill_workspace(n);
}
cudaError_t fast_sparse_prefill(PrefillBatch b, void* ws, cudaStream_t s) {
    return ops().attention.fast_sparse_prefill(to_abi(b), ws, s);
}
size_t compact_sparse_prefill_workspace(int32_t n) {
    return ops().attention.compact_sparse_prefill_workspace(n);
}
cudaError_t compact_sparse_prefill(PrefillBatch b, PrefillCache c, void* ws, cudaStream_t s) {
    return ops().attention.compact_sparse_prefill(to_abi(b), to_abi(c), ws, s);
}
size_t index_workspace(int32_t r, int32_t max_visible, bool res) {
    return ops().attention.index_workspace(r, max_visible, res ? 1 : 0);
}
cudaError_t index_select_bounded(const uint8_t* q, const void* w, IndexPlan pl, float weight_scale,
                                 void* workspace, cudaStream_t s) {
    return ops().attention.index_select_bounded(q, w, to_abi(pl), weight_scale, workspace, s);
}
cudaError_t mhc_expand(const void* in, void* res, float* pre, int32_t n, int32_t w,
                       cudaStream_t s) {
    return ops().mhc.mhc_expand(in, res, pre, n, w, s);
}
cudaError_t mhc_mix(const void* res, const float* pr, const float* sc, const float* bs, float* c,
                    int32_t n, int32_t w, float ne, float me, int32_t it, cudaStream_t s,
                    MhcPrecision m) {
    return ops().mhc.mhc_mix(res, pr, sc, bs, c, n, w, ne, me, it, s, static_cast<int32_t>(m));
}
cudaError_t mhc_pre(const void* res, const float* c, void* out, int32_t n, int32_t w,
                    cudaStream_t s) {
    return ops().mhc.mhc_pre(res, c, out, n, w, s);
}
cudaError_t mhc_pre_rms_norm(const void* res, const float* c, const void* wt, void* out, int32_t n,
                             int32_t w, float eps, cudaStream_t s) {
    return ops().mhc.mhc_pre_rms_norm(res, c, wt, out, n, w, eps, s);
}
cudaError_t mhc_post(const void* in, const void* res, const float* c, void* out, int32_t n,
                     int32_t w, cudaStream_t s, bool solo) {
    return ops().mhc.mhc_post(in, res, c, out, n, w, s, solo ? 1 : 0);
}
cudaError_t mhc_mean(const void* res, void* out, int32_t n, int32_t w, int32_t st, cudaStream_t s) {
    return ops().mhc.mhc_mean(res, out, n, w, st, s);
}
cudaError_t widen_target_scores(const void* in, float* out, int32_t rows, cudaStream_t s) {
    return ops().sampling_engram.widen_target_scores(in, out, rows, s);
}
size_t ordinary_sampling_tile_bytes(int32_t rows) noexcept {
    return ops().sampling_engram.ordinary_sampling_tile_bytes(rows);
}
cudaError_t sample_ordinary(const OrdinarySampling& b, int32_t rows, cudaStream_t s) {
    const SglangOpsDeepSeekOrdinarySamplingV1 req{
        b.logits,  reinterpret_cast<const SglangOpsDeepSeekOrdinarySampleV1*>(b.inputs),
        b.tokens,  b.tiles,
        b.weights,
    };
    return ops().sampling_engram.sample_ordinary(&req, rows, s);
}
cudaError_t engram_pack_requests(const int32_t* h, const uint32_t* m, EngramHashLayout l, int n,
                                 int r, EngramRoutes rt, cudaStream_t s) {
    return ops().sampling_engram.engram_pack_requests(h, m, to_abi(l), n, r,
                                                      {rt.requests, rt.rows, rt.counts}, s);
}
cudaError_t engram_pack_responses(const uint32_t* q, Matrix sh, EngramPackedRow* res, int n,
                                  cudaStream_t s) {
    return ops().sampling_engram.engram_pack_responses(
        q, to_abi(sh), reinterpret_cast<SglangOpsDeepSeekEngramPackedRowV1*>(res), n, s);
}
cudaError_t engram_unpack(const uint32_t* rt, int st, EngramOffsets off, Matrix sh,
                          const EngramPackedRow* res, void* out, int rows, cudaStream_t s) {
    return ops().sampling_engram.engram_unpack(
        rt, st, to_abi(off), to_abi(sh),
        reinterpret_cast<const SglangOpsDeepSeekEngramPackedRowV1*>(res), out, rows, s);
}
cudaError_t engram_gather_p2p(const int32_t* h, const uint32_t* m, EngramHashLayout l,
                              EngramPeerTables peers, void* out, int rows, cudaStream_t s) {
    return ops().sampling_engram.engram_gather_p2p(h, m, to_abi(l), to_abi(peers), out, rows, s);
}
cudaError_t engram_gather_host(const int32_t* h, const uint32_t* tm, EngramHashLayout l,
                               EngramHostTableView table, void* out, int32_t rows, int32_t max_ctas,
                               cudaStream_t s) {
    const SglangOpsDeepSeekEngramHostTableV1 t{
        table.packed_rows,
        table.total_rows,
        table.row_stride_bytes,
    };
    return ops().sampling_engram.engram_gather_host(h, tm, to_abi(l), t, out, rows, max_ctas, s);
}
cudaError_t engram_gate(void* res, const Matrix& q, const void* pr, const Matrix& k,
                        const uint16_t* imask, int rows, cudaStream_t s) {
    return ops().sampling_engram.engram_gate(res, q.data, pr, k.data, imask, rows, s);
}
cudaError_t draft_sample_bucket(const DraftSamplingBatch& b, int32_t bucket, cudaStream_t s) {
    const SglangOpsDeepSeekDraftSamplingBatchV1 req{
        b.logits,
        b.anchors,
        reinterpret_cast<const SglangOpsDeepSeekDraftDrawsV1*>(b.draws),
        b.tokens,
        b.scratch,
        b.active,
        {b.weights.embed, b.weights.head},
    };
    return ops().dspark.draft_sample_bucket(&req, bucket, s);
}
cudaError_t draft_context_inputs(const DraftContext& c, void* context, int32_t* pos, int64_t* sl,
                                 cudaStream_t s) {
    const SglangOpsDeepSeekDraftContextV1 req{
        {c.taps[0], c.taps[1], c.taps[2]},
        c.lane,
        c.first,
        c.count,
    };
    return ops().dspark.draft_context_inputs(&req, context, pos, sl, s);
}
cudaError_t draft_context_inputs_batch(const DraftContextBatch& b, void* context, int32_t* pos,
                                       int64_t* sl, cudaStream_t s) {
    SglangOpsDeepSeekDraftContextBatchV1 req{};
    req.lanes = b.lanes;
    req.total_rows = b.total_rows;
    for (int32_t i = 0; i < b.lanes && i < SGLANG_OPS_DEEPSEEK_DRAFT_CTX_MAX_LANES; ++i)
        req.items[i] = {
            {b.items[i].taps[0], b.items[i].taps[1], b.items[i].taps[2]},
            b.items[i].lane,
            b.items[i].first,
            b.items[i].count,
            b.items[i].offset,
        };
    return ops().dspark.draft_context_inputs_batch(&req, context, pos, sl, s);
}
cudaError_t draft_context_inputs_batch_dev(const DraftContextBatch* b_dev, int32_t bucket,
                                           void* context, int32_t* pos, int64_t* sl,
                                           cudaStream_t s) {
    return ops().dspark.draft_context_inputs_batch_dev(
        reinterpret_cast<const SglangOpsDeepSeekDraftContextBatchV1*>(b_dev), bucket, context, pos,
        sl, s);
}
cudaError_t draft_verify_device(const DeviceVerification& w, int32_t count, cudaStream_t s) {
    const SglangOpsDeepSeekDeviceVerificationV1 req{
        w.target_logits,
        w.proposal_weights,
        w.tokens,
        reinterpret_cast<const SglangOpsDeepSeekVerificationDrawsV1*>(w.items),
        reinterpret_cast<SglangOpsDeepSeekVerificationRowV1*>(w.rows),
        reinterpret_cast<SglangOpsDeepSeekDraftVerificationResultV1*>(w.results),
        w.proposal_count,
        reinterpret_cast<const SglangOpsDeepSeekVerificationGeometryV1*>(w.geometry),
    };
    return ops().dspark.draft_verify_device(&req, count, s);
}
cudaError_t draft_handoff_tokens(const DraftHandoff& h, cudaStream_t s) {
    SglangOpsDeepSeekDraftHandoffV1 req{};
    req.anchors4 = h.anchors4;
    req.draft_tokens = h.draft_tokens;
    for (int i = 0; i < max_ranks; ++i)
        req.dst_tok_hist[i] = h.dst_tok_hist[i];
    req.hist_off = h.hist_off;
    req.lanes = h.lanes;
    req.padded_rows = h.padded_rows;
    req.num_dsts = h.num_dsts;
    return ops().dspark.draft_handoff_tokens(&req, s);
}
namespace megamoe_detail {
GemmCache* create_gemm_cache() {
    auto* c = ops().megamoe.create_gemm_cache();
    if (c == nullptr)
        throw std::bad_alloc();
    return reinterpret_cast<GemmCache*>(c);
}
void destroy_gemm_cache(GemmCache* cache) noexcept {
    if (cache != nullptr)
        ops().megamoe.destroy_gemm_cache(reinterpret_cast<SglangOpsDeepSeekGemmCacheV1*>(cache));
}
size_t routed_gemm_workspace_bytes(const RoutedWorkspaceSpec& spec) {
    const SglangOpsDeepSeekRoutedWorkspaceSpecV1 abi{
        spec.max_experts,
        spec.max_n,
        spec.device,
        spec.sm_count,
    };
    return ops().megamoe.routed_gemm_workspace_bytes(&abi);
}
void prepare_routed_grouped_gemm(GemmCache& cache, const RoutedGemmOp& op) {
    const auto abi = to_abi(op);
    SglangErrorV1 err{};
    if (ops().megamoe.prepare_routed_grouped_gemm(
            reinterpret_cast<SglangOpsDeepSeekGemmCacheV1*>(&cache), &abi, &err) != 0)
        throw_abi_err(err, "MegaMoE routed GEMM prepare failed");
}
void launch_routed_grouped_gemm(GemmCache& cache, const RoutedGemmOp& op, cudaStream_t stream) {
    const auto abi = to_abi(op);
    SglangErrorV1 err{};
    if (ops().megamoe.launch_routed_grouped_gemm(
            reinterpret_cast<SglangOpsDeepSeekGemmCacheV1*>(&cache), &abi, stream, &err) != 0)
        throw_abi_err(err, "MegaMoE routed GEMM failed");
}
void prepare_shared_dense_gemm(GemmCache& cache, const SharedGemmOp& op) {
    const auto abi = to_abi(op);
    SglangErrorV1 err{};
    if (ops().megamoe.prepare_shared_dense_gemm(
            reinterpret_cast<SglangOpsDeepSeekGemmCacheV1*>(&cache), &abi, &err) != 0)
        throw_abi_err(err, "MegaMoE shared GEMM prepare failed");
}
void launch_shared_dense_gemm(GemmCache& cache, const SharedGemmOp& op, cudaStream_t stream) {
    const auto abi = to_abi(op);
    SglangErrorV1 err{};
    if (ops().megamoe.launch_shared_dense_gemm(
            reinterpret_cast<SglangOpsDeepSeekGemmCacheV1*>(&cache), &abi, stream, &err) != 0)
        throw_abi_err(err, "MegaMoE shared GEMM failed");
}
void launch_pack_projection(const uint8_t* in_v, const uint8_t* in_s, uint8_t* out_v,
                            uint8_t* out_s, ExpertProjection proj, bool shared, int inter) {
    check_cuda(ops().megamoe.launch_pack_projection(
        in_v, in_s, out_v, out_s, static_cast<int32_t>(proj), shared ? 1 : 0, inter));
}
void launch_stage_quantize(const void* input, const int32_t* ids, const float* weights,
                           const RankArena& arena, StageSlice slice, cudaStream_t stream) {
    const auto a = to_abi(arena);
    const SglangOpsDeepSeekStageSliceV1 sl{
        slice.rows, slice.start, slice.top_k, slice.dynamic_rows ? 1 : 0, slice.copy_routes ? 1 : 0,
    };
    check_cuda(ops().megamoe.launch_stage_quantize(input, ids, weights, &a, sl, stream));
}
void launch_p2p_barrier(const PeerTable& peers, int self, const RankArena& arena,
                        bool publish_req_rows, int32_t static_rows, cudaStream_t stream) {
    const auto p = to_abi(peers);
    const auto a = to_abi(arena);
    check_cuda(ops().megamoe.launch_p2p_barrier(&p, self, &a, publish_req_rows ? 1 : 0, static_rows,
                                                stream));
}
void launch_barrier_plan_gather(const PeerTable& peers, const RankArena& arena, BarrierSpec bar,
                                DispatchConfig cfg, bool small_batch, cudaStream_t stream) {
    const auto p = to_abi(peers);
    const auto a = to_abi(arena);
    const SglangOpsDeepSeekBarrierSpecV1 b{bar.publish_req_rows ? 1 : 0, bar.static_rows};
    const SglangOpsDeepSeekDispatchConfigV1 c{
        cfg.self,        cfg.local_experts, cfg.top_k,
        cfg.base_expert, cfg.routed_inter,  cfg.local_only ? 1 : 0,
    };
    check_cuda(ops().megamoe.launch_barrier_plan_gather(&p, &a, b, c, small_batch ? 1 : 0, stream));
}
void launch_swiglu_requant_routed(const RankArena& arena, int inter, bool small_batch,
                                  cudaStream_t stream) {
    const auto a = to_abi(arena);
    check_cuda(ops().megamoe.launch_swiglu_requant_routed(&a, inter, small_batch ? 1 : 0, stream));
}
void launch_swiglu_requant_shared(const RankArena& arena, int rows, int inter, bool dynamic_rows,
                                  cudaStream_t stream) {
    const auto a = to_abi(arena);
    check_cuda(
        ops().megamoe.launch_swiglu_requant_shared(&a, rows, inter, dynamic_rows ? 1 : 0, stream));
}
void launch_scatter_routed(const PeerTable& peers, const RankArena& arena, ScatterConfig cfg,
                           cudaStream_t stream) {
    const auto p = to_abi(peers);
    const auto a = to_abi(arena);
    const SglangOpsDeepSeekScatterConfigV1 c{
        cfg.top_k,
        cfg.small_batch ? 1 : 0,
        cfg.dedup_ep_ranks,
        cfg.self,
    };
    check_cuda(ops().megamoe.launch_scatter_routed(&p, &a, c, stream));
}
void launch_combine_reduce(const RankArena& arena, void* out, int rows, CombineConfig cfg,
                           cudaStream_t stream) {
    const auto a = to_abi(arena);
    const SglangOpsDeepSeekCombineConfigV1 c{
        cfg.out_offset,           cfg.top_k,          cfg.expert_begin, cfg.expert_end,
        cfg.dynamic_rows ? 1 : 0, cfg.dedup_ep_ranks,
    };
    check_cuda(ops().megamoe.launch_combine_reduce(&a, out, rows, c, stream));
}
}
}
