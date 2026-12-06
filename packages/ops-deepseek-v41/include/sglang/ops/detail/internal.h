#pragma once
#include "sglang/ops/deepseek_v41.h"
namespace sglang::deepseek_v41 {
struct MegaPrefill {
    const void *query, *kv;
    const int32_t *indices, *lengths;
    const float *sink, *rotary;
    uint8_t* output;
    uint32_t* scales;
    int32_t rows, kv_rows, top_k;
    cudaStream_t stream;
};
cudaError_t launch_mega_prefill(const MegaPrefill& launch) noexcept;
inline constexpr int32_t fused_sparse_prefill_kv_limit = 65536;
inline constexpr int32_t fused_sparse_prefill_tile_limit = 256;
inline constexpr int32_t compact_sparse_prefill_tile_limit = 80;
int32_t fused_sparse_prefill_shared_kv_limit();
cudaError_t gather_sparse_prefill(SglangDeepSeekV41PrefillCacheV1 cache, void* kv,
                                  cudaStream_t stream);
size_t fast_sparse_prefill_workspace(int32_t rows);
cudaError_t fast_sparse_prefill(SglangDeepSeekV41PrefillBatchV1 batch, void* workspace,
                                cudaStream_t stream);
size_t compact_sparse_prefill_workspace(int32_t rows);
cudaError_t compact_sparse_prefill(SglangDeepSeekV41PrefillBatchV1 batch,
                                   SglangDeepSeekV41PrefillCacheV1 cache, void* workspace,
                                   cudaStream_t stream);
namespace detail {
size_t restricted_index_workspace(int32_t rows);
bool restricted_index_supported();
cudaError_t launch_restricted_index(const uint8_t* queries, const void* weights, IndexPlan plan,
                                    cudaStream_t stream);
size_t paged_index_score_scratch_bytes(int32_t rows, int32_t width);
bool paged_index_score_supported();
cudaError_t launch_paged_index_score(const uint8_t* queries, const void* weights, IndexPlan plan,
                                     float weight_scale, cudaStream_t stream);
}
}
