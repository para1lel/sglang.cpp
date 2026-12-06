#pragma once

#include "sglang/ops/deepseek_v41.h"

namespace sglang::deepseek_v41::detail {

size_t paged_index_score_scratch_bytes(int32_t rows, int32_t width);
bool paged_index_score_supported();
cudaError_t launch_paged_index_score(const uint8_t* queries, const void* weights, IndexPlan plan,
                                     float weight_scale, cudaStream_t stream);

}
