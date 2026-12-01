#pragma once

#include "sglang/ops/deepseek_v41.h"

namespace sglang::deepseek_v41 {

cudaError_t paged_index_initialize();
size_t paged_index_workspace(int32_t rows, int32_t max_visible, bool restricted);
size_t paged_index_workspace_bound(int32_t max_rows, int32_t max_visible, bool restricted);
cudaError_t paged_index_select(const uint8_t* queries, const void* weights, IndexPlan plan,
                               float weight_scale, void* workspace, cudaStream_t stream);

namespace detail {
cudaError_t select_paged_index_scores(IndexPlan plan, cudaStream_t stream);
}

}
