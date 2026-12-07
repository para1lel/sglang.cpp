#pragma once
#include "sglang/ops/deepseek_v41.h"
namespace sglang::deepseek_v41 {
struct MegaPrefill {
    SglangDeepSeekV41PrefillBatchV1 b;
    const int32_t *indices, *lengths;
    int32_t top_k;
    cudaStream_t stream;
};
cudaError_t launch_mega_prefill(const MegaPrefill& launch) noexcept;
struct RetainedMla {
    SglangDeepSeekV41RetainedBatchV1 b;
    const void* win_rec;
    const int32_t *win_ids, *glob_ids;
    int32_t lane_count, lane_records;
    cudaStream_t stream;
};
cudaError_t launch_retained_mla(const RetainedMla& launch) noexcept;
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
bool paged_index_score_supported();
cudaError_t launch_paged_index_score(const uint8_t* queries, const void* weights, IndexPlan plan,
                                     float weight_scale, cudaStream_t stream);
}
}
