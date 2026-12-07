#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
namespace sglang::deepseek_v41::megamoe_detail {
struct RoutedGemmOp {
    int m;
    int max_n;
    int k;
    int experts;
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
    int device;
    int sm_count;
};
size_t routed_gemm_workspace_bytes(const RoutedWorkspaceSpec& spec);
void launch_routed_grouped_gemm(const RoutedGemmOp& op, cudaStream_t stream);
void launch_shared_dense_gemm(const SharedGemmOp& op, cudaStream_t stream);
}
