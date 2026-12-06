#pragma once

#include "sglang/ops/deepseek_v41_api.h"

#include <cuda_runtime_api.h>

namespace sglang::deepseek_v41 {

inline constexpr int32_t fused_sparse_prefill_kv_limit = 65536;
inline constexpr int32_t fused_sparse_prefill_tile_limit = 256;
inline constexpr int32_t compact_sparse_prefill_tile_limit = 80;

int32_t fused_sparse_prefill_shared_kv_limit();
cudaError_t gather_sparse_prefill(SglangDeepSeekV41PrefillCacheV1 cache, void* kv,
                                  cudaStream_t stream);
cudaError_t fused_sparse_prefill(SglangDeepSeekV41PrefillBatchV1 batch, cudaStream_t stream);
size_t fast_sparse_prefill_workspace(int32_t rows);
cudaError_t fast_sparse_prefill(SglangDeepSeekV41PrefillBatchV1 batch, void* workspace,
                                cudaStream_t stream);
size_t compact_sparse_prefill_workspace(int32_t rows);
cudaError_t compact_sparse_prefill(SglangDeepSeekV41PrefillBatchV1 batch,
                                   SglangDeepSeekV41PrefillCacheV1 cache, void* workspace,
                                   cudaStream_t stream);
}
