#pragma once
#include "sglang/ops_deepseek_v41/abi.h"
#include "sglang/ops_deepseek_v41/detail/ops.h"
namespace sglang::ops_deepseek_v41 {
cudaError_t wide_swizzle_scales(const uint8_t* in, uint8_t* out, int32_t rows, int32_t cols,
                                int32_t groups, int32_t weight, cudaStream_t s);
cudaError_t wide_pack_bf16(const void* in, uint8_t* out, uint8_t* sc, int32_t rows, int32_t cols,
                           cudaStream_t s);
int32_t wide_gemm(const SglangOpsDeepSeekWideProjV1* op, int32_t use_1sm, cudaStream_t s,
                  SglangErrorV1* err);
size_t mhc_tf32_scratch_bytes(int32_t rows) noexcept;
cudaError_t mhc_mix_tf32(const float* proj, const float* scale, const float* base, const void* res,
                         float* cur, float* dots, int32_t rows, cudaStream_t s);
size_t mhc_packed_proj_bytes() noexcept;
cudaError_t mhc_prepare_shifted(int32_t dev);
cudaError_t mhc_pack_proj(const float* proj, void* packed, cudaStream_t s);
int32_t mhc_shifted_supported(int32_t rows) noexcept;
cudaError_t mhc_launch_shifted(const SglangOpsDeepSeekMhcShiftedV1* req, int32_t with_post,
                               cudaStream_t s);
cudaError_t mhc_launch_shifted_fp8(const SglangOpsDeepSeekMhcShiftedV1* req,
                                   const SglangOpsDeepSeekMhcFp8OutV1* fp8, int32_t with_post,
                                   cudaStream_t s);
cudaError_t mhc_launch_shifted_large(const SglangOpsDeepSeekMhcShiftedV1* req,
                                     const SglangOpsDeepSeekMhcFp8OutV1* fp8, int32_t with_post,
                                     cudaStream_t s);
int32_t mhc_ar_shifted_supported(int32_t rows) noexcept;
cudaError_t mhc_launch_ar_shifted(const SglangOpsDeepSeekMhcShiftedV1* req,
                                  const SglangOpsDeepSeekArPeersV1* ar, cudaStream_t s);
cudaError_t widen_target_scores(const void* in, float* out, int32_t rows, cudaStream_t s);
size_t ordinary_sampling_tile_bytes(int32_t rows) noexcept;
cudaError_t sample_ordinary(const SglangOpsDeepSeekOrdinarySamplingV1* b, int32_t rows,
                            cudaStream_t s);
cudaError_t engram_pack_requests(const int32_t* h, const uint32_t* tm,
                                 SglangOpsDeepSeekEngramHashLayoutV1 l, int32_t n, int32_t rank,
                                 SglangOpsDeepSeekEngramRoutesV1 r, cudaStream_t s);
cudaError_t engram_pack_responses(const uint32_t* req, SglangOpsDeepSeekMatrixV1 sh,
                                  SglangOpsDeepSeekEngramPackedRowV1* res, int32_t n,
                                  cudaStream_t s);
cudaError_t engram_unpack(const uint32_t* r, int32_t stride, SglangOpsDeepSeekEngramOffsetsV1 offs,
                          SglangOpsDeepSeekMatrixV1 sh,
                          const SglangOpsDeepSeekEngramPackedRowV1* res, void* out, int32_t rows,
                          cudaStream_t s);
cudaError_t engram_gather_p2p(const int32_t* h, const uint32_t* tm,
                              SglangOpsDeepSeekEngramHashLayoutV1 l,
                              SglangOpsDeepSeekEngramPeerTablesV1 peers, void* out, int32_t rows,
                              cudaStream_t s);
cudaError_t engram_gate(void* res, const void* qw, const void* proj, const void* kw,
                        const uint16_t* imask, int32_t rows, cudaStream_t s);
cudaError_t engram_gather_host(const int32_t* h, const uint32_t* tm,
                               SglangOpsDeepSeekEngramHashLayoutV1 l,
                               SglangOpsDeepSeekEngramHostTableV1 table, void* out, int32_t rows,
                               int32_t max_ctas, cudaStream_t s);
SglangOpsDeepSeekGemmCacheV1* create_gemm_cache();
void destroy_gemm_cache(SglangOpsDeepSeekGemmCacheV1* cache) noexcept;
size_t routed_gemm_workspace_bytes(const SglangOpsDeepSeekRoutedWorkspaceSpecV1* spec);
int32_t prepare_routed_grouped_gemm(SglangOpsDeepSeekGemmCacheV1* cache,
                                    const SglangOpsDeepSeekRoutedGemmOpV1* op, SglangErrorV1* err);
int32_t launch_routed_grouped_gemm(SglangOpsDeepSeekGemmCacheV1* cache,
                                   const SglangOpsDeepSeekRoutedGemmOpV1* op, cudaStream_t s,
                                   SglangErrorV1* err);
bool routed_small_n_eligible(const SglangOpsDeepSeekRoutedGemmOpV1& op) noexcept;
int32_t routed_small_n_mode(const SglangOpsDeepSeekRoutedGemmOpV1& op) noexcept;
int32_t prepare_routed_small_n(const SglangOpsDeepSeekRoutedGemmOpV1& op, SglangErrorV1* err);
int32_t launch_routed_small_n(const SglangOpsDeepSeekRoutedGemmOpV1& op, int32_t mode,
                              cudaStream_t s, SglangErrorV1* err);
int32_t prepare_shared_dense_gemm(SglangOpsDeepSeekGemmCacheV1* cache,
                                  const SglangOpsDeepSeekSharedGemmOpV1* op, SglangErrorV1* err);
int32_t launch_shared_dense_gemm(SglangOpsDeepSeekGemmCacheV1* cache,
                                 const SglangOpsDeepSeekSharedGemmOpV1* op, cudaStream_t s,
                                 SglangErrorV1* err);
cudaError_t launch_pack_projection(const uint8_t* in_v, const uint8_t* in_s, uint8_t* out_v,
                                   uint8_t* out_s, int32_t proj, int32_t shared, int32_t inter);
cudaError_t launch_stage_quantize(const void* input, const int32_t* ids, const float* weights,
                                  const SglangOpsDeepSeekRankArenaV1* arena,
                                  SglangOpsDeepSeekStageSliceV1 slice, cudaStream_t s);
cudaError_t launch_p2p_barrier(const SglangOpsDeepSeekPeerTableV1* peers, int32_t self,
                               const SglangOpsDeepSeekRankArenaV1* arena, int32_t publish_req_rows,
                               int32_t static_rows, cudaStream_t s);
cudaError_t launch_barrier_plan_gather(const SglangOpsDeepSeekPeerTableV1* peers,
                                       const SglangOpsDeepSeekRankArenaV1* arena,
                                       SglangOpsDeepSeekBarrierSpecV1 bar,
                                       SglangOpsDeepSeekDispatchConfigV1 cfg, int32_t small_batch,
                                       cudaStream_t s);
cudaError_t launch_swiglu_requant_routed(const SglangOpsDeepSeekRankArenaV1* arena, int32_t inter,
                                         cudaStream_t s, int32_t small_batch);
cudaError_t launch_swiglu_requant_shared(const SglangOpsDeepSeekRankArenaV1* arena, int32_t rows,
                                         int32_t inter, int32_t dynamic_rows, cudaStream_t s);
cudaError_t launch_scatter_routed(const SglangOpsDeepSeekPeerTableV1* peers,
                                  const SglangOpsDeepSeekRankArenaV1* arena,
                                  SglangOpsDeepSeekScatterConfigV1 cfg, cudaStream_t s);
cudaError_t launch_combine_reduce(const SglangOpsDeepSeekRankArenaV1* arena, void* out,
                                  int32_t rows, SglangOpsDeepSeekCombineConfigV1 cfg,
                                  cudaStream_t s);
cudaError_t launch_barrier_plan_gather_dedup(const SglangOpsDeepSeekPeerTableV1* peers,
                                             const SglangOpsDeepSeekRankArenaV1* arena,
                                             SglangOpsDeepSeekBarrierSpecV1 bar,
                                             SglangOpsDeepSeekDispatchConfigV1 cfg,
                                             int32_t small_batch, cudaStream_t s);
cudaError_t launch_scatter_routed_dedup(const SglangOpsDeepSeekPeerTableV1* peers,
                                        const SglangOpsDeepSeekRankArenaV1* arena,
                                        SglangOpsDeepSeekScatterConfigV1 cfg, cudaStream_t s);
cudaError_t launch_combine_reduce_dedup(const SglangOpsDeepSeekRankArenaV1* arena, void* out,
                                        int32_t rows, SglangOpsDeepSeekCombineConfigV1 cfg,
                                        cudaStream_t s);
int32_t gate_split_count(int32_t rows, int32_t is_target) noexcept;
cudaError_t gate_launch(const SglangOpsDeepSeekGateLaunchV1* req, cudaStream_t s);
cudaError_t add_graph_switch_branch(cudaGraph_t graph, const int32_t* active, int32_t target,
                                    cudaGraph_t* body_graph_out);
cudaError_t draft_sample_bucket(const SglangOpsDeepSeekDraftSamplingBatchV1* b, int32_t bucket,
                                cudaStream_t s);
cudaError_t draft_context_inputs(const SglangOpsDeepSeekDraftContextV1* c, void* context,
                                 int32_t* pos, int64_t* sl, cudaStream_t s);
cudaError_t draft_context_inputs_batch(const SglangOpsDeepSeekDraftContextBatchV1* b, void* context,
                                       int32_t* pos, int64_t* sl, cudaStream_t s);
cudaError_t draft_context_inputs_batch_dev(const SglangOpsDeepSeekDraftContextBatchV1* b_dev,
                                           int32_t bucket, void* context, int32_t* pos, int64_t* sl,
                                           cudaStream_t s);
cudaError_t draft_verify_device(const SglangOpsDeepSeekDeviceVerificationV1* w, int32_t count,
                                cudaStream_t s);
cudaError_t draft_handoff_tokens(const SglangOpsDeepSeekDraftHandoffV1* h, cudaStream_t s);
cudaError_t vision_cast_patches(const float* in, void* out, int32_t n, cudaStream_t s);
int32_t vision_project(const void* in, SglangOpsDeepSeekMatrixV1 w, const void* bias, void* out,
                       int32_t rows, cudaStream_t s, SglangErrorV1* err);
cudaError_t vision_rms_norm(const void* in, const void* w, void* out, int32_t rows, cudaStream_t s);
cudaError_t vision_make_rotary(void* coeff, int32_t height, int32_t width, int32_t n,
                               cudaStream_t s);
cudaError_t vision_rotate(void* qkv, const void* coeff, int32_t n, cudaStream_t s);
cudaError_t vision_attend(const void* qkv, void* out, int32_t rows, cudaStream_t s);
cudaError_t vision_add(void* r, const void* b, int32_t n, cudaStream_t s);
cudaError_t vision_gate(const void* gu, void* out, int32_t n, cudaStream_t s);
cudaError_t vision_merge(const void* in, void* out, int32_t gh, int32_t gw, int32_t mh, int32_t mw,
                         int32_t n, cudaStream_t s);
cudaError_t vision_gelu(void* in, int32_t n, cudaStream_t s);
cudaError_t vision_pack(const void* in, SglangOpsDeepSeekVisionBoundsV1 bounds, int32_t mw,
                        void* out, int32_t n, cudaStream_t s);
cudaError_t gather_kv_pages_256(const SglangOpsDeepSeekKvGatherV1* req, cudaStream_t s);
cudaError_t scatter_kv_pages_256(const SglangOpsDeepSeekKvScatterV1* req, cudaStream_t s);
}
