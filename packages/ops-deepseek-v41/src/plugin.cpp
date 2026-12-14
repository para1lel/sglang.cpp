#include "sglang/ops_deepseek_v41/abi.h"
#include "sglang/ops_deepseek_v41/detail/internal.h"
#include "sglang/ops_deepseek_v41/detail/kernels.h"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <new>
#include <type_traits>
namespace sglang::ops_deepseek_v41 {
namespace {
namespace ds = sglang::deepseek_v41;
static_assert(std::is_standard_layout_v<SglangOpsDeepSeekMhcFp8OutV1>);
static_assert(std::is_trivially_copyable_v<SglangOpsDeepSeekMhcFp8OutV1>);
static_assert(std::is_standard_layout_v<SglangOpsDeepSeekV41V1>);
static_assert(std::is_trivially_copyable_v<SglangOpsDeepSeekV41V1>);
static_assert(std::is_standard_layout_v<SglangOpsDeepSeekEngramHostTableV1>);
static_assert(std::is_trivially_copyable_v<SglangOpsDeepSeekEngramHostTableV1>);
static_assert(std::is_standard_layout_v<SglangOpsDeepSeekKvPageIds>);
static_assert(std::is_trivially_copyable_v<SglangOpsDeepSeekKvPageIds>);
static_assert(std::is_standard_layout_v<SglangOpsDeepSeekKvGatherV1>);
static_assert(std::is_trivially_copyable_v<SglangOpsDeepSeekKvGatherV1>);
static_assert(std::is_standard_layout_v<SglangOpsDeepSeekKvScatterV1>);
static_assert(std::is_trivially_copyable_v<SglangOpsDeepSeekKvScatterV1>);
static_assert(sizeof(SglangOpsDeepSeekQuerySpanV1) == sizeof(ds::QuerySpan));
static_assert(alignof(SglangOpsDeepSeekQuerySpanV1) == alignof(ds::QuerySpan));
static_assert(sizeof(SglangOpsDeepSeekPairEmissionV1) == sizeof(ds::PairEmission));
static_assert(alignof(SglangOpsDeepSeekPairEmissionV1) == alignof(ds::PairEmission));
static_assert(sizeof(SglangOpsDeepSeekSlotMetaV1) == 16);
static_assert(alignof(SglangOpsDeepSeekSlotMetaV1) == 16);
static_assert(sizeof(SglangOpsDeepSeekEngramPackedRowV1) ==
              ds::engram_row_width + ds::engram_scale_width);
struct PluginState {
    std::atomic<bool> ready{false};
};
ds::Matrix to_matrix(SglangOpsDeepSeekMatrixV1 m) noexcept {
    return {m.data, m.scales, m.rows, m.cols, static_cast<ds::WeightFormat>(m.format)};
}
ds::QuerySpan to_span(SglangOpsDeepSeekQuerySpanV1 s) noexcept {
    return {
        s.swa_ring_base,   s.swa_chunk_base, s.swa_ring_rows,  s.swa_first,       s.swa_end,
        s.swa_chunk_first, s.page_offset,    s.global_visible, s.attention_phase,
    };
}
const ds::QuerySpan* to_spans(const SglangOpsDeepSeekQuerySpanV1* p) noexcept {
    return reinterpret_cast<const ds::QuerySpan*>(p);
}
ds::CacheView to_cache(SglangOpsDeepSeekCacheViewV1 c) noexcept {
    return {c.swa_ring, c.swa_chunk, c.global, c.pages, c.page_rows};
}
ds::SparseAttentionPlan to_plan(SglangOpsDeepSeekSparseAttentionPlanV1 p) noexcept {
    return {to_cache(p.cache), p.rows, p.top_k, p.heads, p.scale};
}
ds::SparseAttentionOutput to_out(SglangOpsDeepSeekSparseAttentionOutputV1 o) noexcept {
    return {o.values, o.scales};
}
ds::RetainedBatch to_retained(SglangOpsDeepSeekRetainedBatchV1 b) noexcept {
    return {
        b.query,          b.sink,          to_spans(b.spans), b.selected,  b.rotary,
        to_out(b.output), to_plan(b.plan), b.physical_pages,  b.workspace,
    };
}
ds::PrefillCache to_prefill_cache(SglangOpsDeepSeekPrefillCacheV1 c) noexcept {
    return {
        to_cache(c.source), to_span(c.first),  c.physical_pages, c.global_rows,
        c.window_end,       c.page_table_rows, c.ring_rows,      c.chunk_rows,
    };
}
ds::PrefillBatch to_prefill_batch(SglangOpsDeepSeekPrefillBatchV1 b) noexcept {
    return {
        b.query,
        b.sink,
        to_spans(b.spans),
        b.selected,
        b.rotary,
        b.kv,
        to_out(b.output),
        b.rows,
        b.top_k,
        b.global_rows,
        b.window_first,
        b.kv_rows,
        to_cache(b.source),
        b.physical_pages,
        b.heads,
        b.scale,
    };
}
ds::IndexPlan to_index_plan(SglangOpsDeepSeekIndexPlanV1 p) noexcept {
    return {
        p.keys,
        p.pages,
        to_spans(p.spans),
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
ds::Bf16Projection to_bf16_proj(SglangOpsDeepSeekBf16ProjectionV1 p) noexcept {
    return {to_matrix(p.weight), p.output};
}
cudaError_t w_linear(const void* in, SglangOpsDeepSeekMatrixV1 w, void* out, int32_t n,
                     uint8_t in_t, uint8_t out_t, cudaStream_t s) {
    return ds::linear(in, to_matrix(w), out, n, static_cast<ds::Scalar>(in_t),
                      static_cast<ds::Scalar>(out_t), s);
}
cudaError_t w_linear_bf16(const void* in, SglangOpsDeepSeekMatrixV1 w, void* out, int32_t n,
                          uint8_t out_t, cudaStream_t s) {
    return ds::linear_bf16(in, to_matrix(w), out, n, static_cast<ds::Scalar>(out_t), s);
}
cudaError_t w_grouped_linear_mxfp8(const uint8_t* in, const uint8_t* in_sc,
                                   SglangOpsDeepSeekMatrixV1 w, uint8_t* out, uint8_t* out_sc,
                                   int32_t n, int32_t g, cudaStream_t s) {
    return ds::grouped_linear_mxfp8(in, in_sc, to_matrix(w), out, out_sc, n, g, s);
}
cudaError_t w_linear_mxfp8(const uint8_t* in, const uint8_t* in_sc, SglangOpsDeepSeekMatrixV1 w,
                           void* out, int32_t n, cudaStream_t s) {
    return ds::linear_mxfp8(in, in_sc, to_matrix(w), out, n, s);
}
cudaError_t w_linear_prefill_mxfp8(const void* in, SglangOpsDeepSeekMatrixV1 w, void* out,
                                   int32_t n, uint8_t* pk, uint8_t* sc, cudaStream_t s, int32_t g,
                                   int32_t max_rows) {
    return ds::linear_prefill_mxfp8(in, to_matrix(w), out, n, pk, sc, s, g, max_rows);
}
cudaError_t w_linear_pair_mxfp8(const void* in, SglangOpsDeepSeekBf16ProjectionV1 f,
                                SglangOpsDeepSeekBf16ProjectionV1 g, int32_t n, uint8_t* pk,
                                uint8_t* sc, cudaStream_t s) {
    return ds::linear_pair_mxfp8(in, to_bf16_proj(f), to_bf16_proj(g), n, pk, sc, s);
}
cudaError_t w_dspark_output_mxfp8(const void* in, SglangOpsDeepSeekMatrixV1 w, void* out, int32_t n,
                                  void* ws, size_t bytes, cudaStream_t s) {
    return ds::dspark_output_mxfp8(in, to_matrix(w), out, n, ws, bytes, s);
}
cudaError_t w_rope(void* in, const float* fq, const int32_t* pos, int32_t r, int32_t h, int32_t w,
                   int32_t rw, int32_t inv, cudaStream_t s) {
    return ds::rope(in, fq, pos, r, h, w, rw, inv != 0, s);
}
cudaError_t w_pack(const void* in, const int64_t* sl, uint8_t* out, int32_t n, uint8_t fmt,
                   cudaStream_t s) {
    return ds::pack(in, sl, out, n, static_cast<ds::CacheFormat>(fmt), s);
}
cudaError_t w_compress_pairs(const float* p, const float* g, const float* sv, const float* svg,
                             const SglangOpsDeepSeekPairEmissionV1* e, const void* nm, void* lat,
                             int32_t n, float eps, cudaStream_t s) {
    return ds::compress_pairs(p, g, sv, svg, reinterpret_cast<const ds::PairEmission*>(e), nm, lat,
                              n, eps, s);
}
cudaError_t w_retained_sparse_attention(SglangOpsDeepSeekRetainedBatchV1 b, cudaStream_t s) {
    return ds::retained_sparse_attention(to_retained(b), s);
}
cudaError_t w_sparse_attention(const void* q, const float* sk,
                               const SglangOpsDeepSeekQuerySpanV1* sp,
                               SglangOpsDeepSeekCacheViewV1 c, const int32_t* sel, void* out,
                               int32_t n, int32_t h, int32_t k, float sc, cudaStream_t s) {
    return ds::sparse_attention(q, sk, to_spans(sp), to_cache(c), sel, out, n, h, k, sc, s);
}
cudaError_t w_sparse_attention_mxfp8(const void* q, const float* sk,
                                     const SglangOpsDeepSeekQuerySpanV1* sp, const int32_t* sel,
                                     const float* rot, SglangOpsDeepSeekSparseAttentionOutputV1 out,
                                     SglangOpsDeepSeekSparseAttentionPlanV1 pl, void* ws,
                                     cudaStream_t s) {
    return ds::sparse_attention_mxfp8(q, sk, to_spans(sp), sel, rot, to_out(out), to_plan(pl), ws,
                                      s);
}
cudaError_t w_gather_sparse_prefill(SglangOpsDeepSeekPrefillCacheV1 c, void* kv, cudaStream_t s) {
    return ds::gather_sparse_prefill(to_prefill_cache(c), kv, s);
}
cudaError_t w_fast_sparse_prefill(SglangOpsDeepSeekPrefillBatchV1 b, void* ws, cudaStream_t s) {
    return ds::fast_sparse_prefill(to_prefill_batch(b), ws, s);
}
cudaError_t w_compact_sparse_prefill(SglangOpsDeepSeekPrefillBatchV1 b,
                                     SglangOpsDeepSeekPrefillCacheV1 c, void* ws, cudaStream_t s) {
    return ds::compact_sparse_prefill(to_prefill_batch(b), to_prefill_cache(c), ws, s);
}
size_t w_index_workspace(int32_t r, int32_t max_visible, int32_t res) {
    return ds::index_workspace(r, max_visible, res != 0);
}
cudaError_t w_index_select_bounded(const uint8_t* q, const void* w, SglangOpsDeepSeekIndexPlanV1 pl,
                                   float weight_scale, void* workspace, cudaStream_t s) {
    return ds::index_select_bounded(q, w, to_index_plan(pl), weight_scale, workspace, s);
}
cudaError_t w_gather_vocab_shards(SglangOpsDeepSeekVocabShardsV1 shards, void* out, int32_t rows,
                                  int32_t shard_bytes, cudaStream_t s) {
    ds::VocabShards sh{};
    sh.num_shards = shards.num_shards;
    for (int i = 0; i < SGLANG_OPS_DEEPSEEK_DEP_RANKS; ++i)
        sh.ptr[i] = shards.ptr[i];
    return ds::gather_vocab_shards(sh, out, rows, shard_bytes, s);
}
cudaError_t w_mhc_mix(const void* res, const float* pr, const float* sc, const float* bs, float* c,
                      int32_t n, int32_t w, float ne, float me, int32_t it, cudaStream_t s,
                      int32_t prec) {
    return ds::mhc_mix(res, pr, sc, bs, c, n, w, ne, me, it, s,
                       static_cast<ds::MhcPrecision>(prec));
}
cudaError_t w_mhc_post(const void* in, const void* res, const float* c, void* out, int32_t n,
                       int32_t w, cudaStream_t s, int32_t solo) {
    return ds::mhc_post(in, res, c, out, n, w, s, solo != 0);
}
cudaError_t w_launch_swiglu_requant_routed(const SglangOpsDeepSeekRankArenaV1* arena, int32_t inter,
                                           int32_t small_batch, cudaStream_t s) {
    return launch_swiglu_requant_routed(arena, inter, s, small_batch);
}
constexpr SglangOpsDeepSeekV41V1 kOpsApi{
    .abi_version = SGLANG_OPS_DEEPSEEK_V41_ABI_V5,
    .struct_size = sizeof(SglangOpsDeepSeekV41V1),
    .linear =
        {
            .linear = w_linear,
            .linear_bf16 = w_linear_bf16,
            .grouped_linear_mxfp8 = w_grouped_linear_mxfp8,
            .linear_mxfp8 = w_linear_mxfp8,
            .quantize_prefill_mxfp8 = ds::quantize_prefill_mxfp8,
            .linear_prefill_mxfp8 = w_linear_prefill_mxfp8,
            .linear_pair_mxfp8 = w_linear_pair_mxfp8,
            .dspark_output_mxfp8 = w_dspark_output_mxfp8,
            .wide_swizzle_scales = wide_swizzle_scales,
            .wide_pack_bf16 = wide_pack_bf16,
            .wide_gemm = wide_gemm,
        },
    .elementwise =
        {
            .embedding = ds::embedding,
            .rms_norm = ds::rms_norm,
            .rms_norm_fp32 = ds::rms_norm_fp32,
            .rope = w_rope,
            .gather_rows = ds::gather_rows,
            .dspark_tokens = ds::dspark_tokens,
            .pack = w_pack,
            .pack_global_nvfp4 = ds::pack_global_nvfp4,
            .copy_cache_rows = ds::copy_cache_rows,
            .copy_cache_rows_layers = ds::copy_cache_rows_layers,
            .compress_pairs = w_compress_pairs,
            .attention_rotary_rows = ds::attention_rotary_rows,
            .gather_vocab_shards = w_gather_vocab_shards,
        },
    .attention =
        {
            .retained_sparse_workspace = ds::retained_sparse_workspace,
            .retained_sparse_attention = w_retained_sparse_attention,
            .sparse_attention = w_sparse_attention,
            .sparse_attention_workspace = ds::sparse_attention_workspace,
            .sparse_attention_mxfp8 = w_sparse_attention_mxfp8,
            .fused_sparse_prefill_shared_kv_limit = ds::fused_sparse_prefill_shared_kv_limit,
            .gather_sparse_prefill = w_gather_sparse_prefill,
            .fast_sparse_prefill_workspace = ds::fast_sparse_prefill_workspace,
            .fast_sparse_prefill = w_fast_sparse_prefill,
            .compact_sparse_prefill_workspace = ds::compact_sparse_prefill_workspace,
            .compact_sparse_prefill = w_compact_sparse_prefill,
            .index_workspace = w_index_workspace,
            .index_select_bounded = w_index_select_bounded,
        },
    .mhc =
        {
            .mhc_expand = ds::mhc_expand,
            .mhc_mix = w_mhc_mix,
            .mhc_pre = ds::mhc_pre,
            .mhc_pre_rms_norm = ds::mhc_pre_rms_norm,
            .mhc_post = w_mhc_post,
            .mhc_mean = ds::mhc_mean,
            .mhc_tf32_scratch_bytes = mhc_tf32_scratch_bytes,
            .mhc_mix_tf32 = mhc_mix_tf32,
            .mhc_packed_proj_bytes = mhc_packed_proj_bytes,
            .mhc_prepare_shifted = mhc_prepare_shifted,
            .mhc_pack_proj = mhc_pack_proj,
            .mhc_shifted_supported = mhc_shifted_supported,
            .mhc_launch_shifted = mhc_launch_shifted,
            .mhc_launch_shifted_fp8 = mhc_launch_shifted_fp8,
            .mhc_ar_shifted_supported = mhc_ar_shifted_supported,
            .mhc_launch_ar_shifted = mhc_launch_ar_shifted,
        },
    .sampling_engram =
        {
            .widen_target_scores = widen_target_scores,
            .ordinary_sampling_tile_bytes = ordinary_sampling_tile_bytes,
            .sample_ordinary = sample_ordinary,
            .engram_pack_requests = engram_pack_requests,
            .engram_pack_responses = engram_pack_responses,
            .engram_unpack = engram_unpack,
            .engram_gather_p2p = engram_gather_p2p,
            .engram_gate = engram_gate,
            .engram_gather_host = engram_gather_host,
        },
    .megamoe =
        {
            .create_gemm_cache = create_gemm_cache,
            .destroy_gemm_cache = destroy_gemm_cache,
            .routed_gemm_workspace_bytes = routed_gemm_workspace_bytes,
            .prepare_routed_grouped_gemm = prepare_routed_grouped_gemm,
            .launch_routed_grouped_gemm = launch_routed_grouped_gemm,
            .prepare_shared_dense_gemm = prepare_shared_dense_gemm,
            .launch_shared_dense_gemm = launch_shared_dense_gemm,
            .launch_pack_projection = launch_pack_projection,
            .launch_stage_quantize = launch_stage_quantize,
            .launch_p2p_barrier = launch_p2p_barrier,
            .launch_barrier_plan_gather = launch_barrier_plan_gather,
            .launch_swiglu_requant_routed = w_launch_swiglu_requant_routed,
            .launch_swiglu_requant_shared = launch_swiglu_requant_shared,
            .launch_scatter_routed = launch_scatter_routed,
            .launch_combine_reduce = launch_combine_reduce,
            .gate_split_count = gate_split_count,
            .gate_launch = gate_launch,
        },
    .dspark =
        {
            .add_graph_switch_branch = add_graph_switch_branch,
            .draft_sample_bucket = draft_sample_bucket,
            .draft_context_inputs = draft_context_inputs,
            .draft_context_inputs_batch = draft_context_inputs_batch,
            .draft_context_inputs_batch_dev = draft_context_inputs_batch_dev,
            .draft_verify_device = draft_verify_device,
            .draft_handoff_tokens = draft_handoff_tokens,
        },
    .vision =
        {
            .cast_patches = vision_cast_patches,
            .project = vision_project,
            .rms_norm = vision_rms_norm,
            .make_rotary = vision_make_rotary,
            .rotate = vision_rotate,
            .attend = vision_attend,
            .add = vision_add,
            .gate = vision_gate,
            .merge = vision_merge,
            .gelu = vision_gelu,
            .pack = vision_pack,
        },
    .gather_kv_pages_256 = gather_kv_pages_256,
    .scatter_kv_pages_256 = scatter_kv_pages_256,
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
        return fail(e, "Missing ops-deepseek-v41 instance output");
    *out = nullptr;
    auto* st = new (std::nothrow) PluginState();
    if (st == nullptr)
        return fail(e, "Allocate ops-deepseek-v41 state");
    *out = st;
    return 0;
}
int plugin_activate(void* inst, SglangErrorV1* e) noexcept {
    if (inst == nullptr)
        return fail(e, "Missing ops-deepseek-v41 instance");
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
        std::strcmp(name, SGLANG_OPS_DEEPSEEK_V41_CAPABILITY) != 0)
        return fail(e, "Unknown ops-deepseek-v41 capability");
    *cap = {&kOpsApi, inst};
    return 0;
}
constexpr SglangCapabilitySpecV1 kProvides[]{
    {SGLANG_OPS_DEEPSEEK_V41_CAPABILITY, SGLANG_OPS_DEEPSEEK_V41_VERSION},
};
constexpr SglangPluginV2 kPlugin{
    SGLANG_PLUGIN_ABI_V2,
    sizeof(SglangPluginV2),
    "ops-deepseek-v41",
    SGLANG_OPS_DEEPSEEK_V41_VERSION,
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
    return &sglang::ops_deepseek_v41::kPlugin;
}
