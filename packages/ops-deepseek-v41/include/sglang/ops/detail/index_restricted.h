#pragma once

#include "sglang/ops/deepseek_v41.h"

namespace sglang::deepseek_v41::detail {

size_t restricted_index_workspace(int32_t rows);
bool restricted_index_supported();
cudaError_t launch_restricted_index(const uint8_t* queries, const void* weights, IndexPlan plan,
                                    cudaStream_t stream);
cudaError_t schedule_restricted(IndexPlan plan, const uint32_t* lengths, const uint32_t* offsets,
                                uint8_t* metadata, uint8_t* state, cudaStream_t stream);

}
