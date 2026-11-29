#pragma once

#include "sglang/ops/sm100/projection.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <optional>

namespace sglang {

using Bf16HeadRow = SglangOpsSm100Bf16HeadRowV1;

inline constexpr int bf16_head_wide_rows = 80;

std::optional<cudaError_t> project_bf16_head_wide(const __nv_bfloat16* weight, int out_width,
                                                  int in_width, const Bf16HeadRow* rows, int count,
                                                  __nv_bfloat16* packed, cudaStream_t stream);

std::optional<cudaError_t> project_bf16_head(const __nv_bfloat16* weight, int out_width,
                                             int in_width, const Bf16HeadRow* rows, int count,
                                             __nv_bfloat16* packed, __nv_bfloat16* packed_logits,
                                             cudaStream_t stream);

}
