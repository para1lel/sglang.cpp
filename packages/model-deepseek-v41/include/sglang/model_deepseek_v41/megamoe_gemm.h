#pragma once
#include "sglang/model_deepseek_v41/core.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <array>
#include <cstddef>
#include <cstdint>
namespace sglang::deepseek_v41::megamoe_detail {
struct GemmCache;
struct RoutedGemmOp {
    int m;
    int max_n;
    int k;
    int experts;
    int global_experts;
    int top_k;
    int device;
    int sm_count;
    bool use_2sm;
    int32_t* tokens_per_expert;
    const uint8_t* weight;
    const uint8_t* weight_scales;
    const uint8_t** act_ptrs;
    const uint8_t** act_scale_ptrs;
    __nv_bfloat16** out_ptrs;
    void* workspace;
    size_t workspace_bytes;
};
struct SharedGemmOp {
    int rows;
    int n;
    int k;
    int device;
    int sm_count;
    const uint8_t* act;
    const uint8_t* act_scales;
    const uint8_t* weight;
    const uint8_t* weight_scales;
    __nv_bfloat16* output;
};
struct RoutedWorkspaceSpec {
    int max_experts;
    int max_n;
    int device;
    int sm_count;
};
struct alignas(16) SlotMeta {
    uint16_t src_rank;
    uint16_t src_row;
    uint16_t src_k;
    uint16_t expert;
    uint32_t local_row;
    uint32_t sf_blk_off;
};
struct RankArena {
    uint8_t* peer_x_fp8;
    uint8_t* peer_x_sf;
    int32_t* peer_topk_idx;
    float* peer_topk_w;
    __nv_bfloat16* peer_combine_buf;
    uint64_t* barrier_flags;
    uint64_t* local_epoch;
    int32_t* req_rows;
    int32_t* staged_rows;
    uint8_t* shared_x_sf;
    __nv_bfloat16* shared_l1_out;
    uint8_t* shared_act_fp8;
    uint8_t* shared_act_sf;
    __nv_bfloat16* shared_l2_out;
    uint8_t* grouped_x_fp8;
    __nv_bfloat16* grouped_l1_out;
    __nv_bfloat16* grouped_l2_out;
    uint8_t* grouped_x_sf;
    size_t grouped_x_sf_bytes;
    uint8_t* grouped_act_fp8;
    uint8_t* grouped_act_sf;
    size_t grouped_act_sf_bytes;
    int32_t* tokens_per_expert;
    uint32_t* expert_sf_off;
    uint32_t* total_assigned;
    SlotMeta* slot_meta;
    const uint8_t** ptr_b_l1;
    const uint8_t** ptr_sfb_l1;
    __nv_bfloat16** ptr_d_l1;
    const uint8_t** ptr_b_l2;
    const uint8_t** ptr_sfb_l2;
    __nv_bfloat16** ptr_d_l2;
    void* cutlass_ws;
    size_t cutlass_ws_bytes;
    size_t total_bytes;
    void* unique_toks;
    uint32_t* total_unique;
};
struct PeerTable {
    std::array<const uint8_t*, max_ranks> x_fp8;
    std::array<const uint8_t*, max_ranks> x_sf;
    std::array<const int32_t*, max_ranks> topk_idx;
    std::array<const float*, max_ranks> topk_w;
    std::array<__nv_bfloat16*, max_ranks> combine_buf;
    std::array<uint64_t*, max_ranks> barrier_flags;
    std::array<const int32_t*, max_ranks> staged_rows;
    int ep_ranks;
};
struct StageSlice {
    int rows;
    int start;
    int top_k;
    bool dynamic_rows;
    bool copy_routes;
};
struct BarrierSpec {
    bool publish_req_rows;
    int32_t static_rows;
};
struct DispatchConfig {
    int self;
    int local_experts;
    int top_k;
    int base_expert;
    int routed_inter;
    bool local_only;
};
struct ScatterConfig {
    int top_k;
    bool small_batch;
    int dedup_ep_ranks;
    int self;
};
struct CombineConfig {
    int out_offset;
    int top_k;
    int expert_begin;
    int expert_end;
    bool dynamic_rows;
    int dedup_ep_ranks;
};
GemmCache* create_gemm_cache();
void destroy_gemm_cache(GemmCache* cache) noexcept;
size_t routed_gemm_workspace_bytes(const RoutedWorkspaceSpec& spec);
void prepare_routed_grouped_gemm(GemmCache& cache, const RoutedGemmOp& op);
void launch_routed_grouped_gemm(GemmCache& cache, const RoutedGemmOp& op, cudaStream_t stream);
void prepare_shared_dense_gemm(GemmCache& cache, const SharedGemmOp& op);
void launch_shared_dense_gemm(GemmCache& cache, const SharedGemmOp& op, cudaStream_t stream);
void launch_pack_projection(const uint8_t* in_v, const uint8_t* in_s, uint8_t* out_v,
                            uint8_t* out_s, ExpertProjection proj, bool shared, int inter);
void launch_stage_quantize(const void* input, const int32_t* ids, const float* weights,
                           const RankArena& arena, StageSlice slice, cudaStream_t stream);
void launch_p2p_barrier(const PeerTable& peers, int self, const RankArena& arena,
                        bool publish_req_rows, int32_t static_rows, cudaStream_t stream);
void launch_barrier_plan_gather(const PeerTable& peers, const RankArena& arena, BarrierSpec bar,
                                DispatchConfig cfg, bool small_batch, cudaStream_t stream);
void launch_swiglu_requant_routed(const RankArena& arena, int inter, bool small_batch,
                                  cudaStream_t stream);
void launch_swiglu_requant_shared(const RankArena& arena, int rows, int inter, bool dynamic_rows,
                                  cudaStream_t stream);
void launch_scatter_routed(const PeerTable& peers, const RankArena& arena, ScatterConfig cfg,
                           cudaStream_t stream);
void launch_combine_reduce(const RankArena& arena, void* out, int rows, CombineConfig cfg,
                           cudaStream_t stream);
}
