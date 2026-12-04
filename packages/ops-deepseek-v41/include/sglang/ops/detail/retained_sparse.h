#pragma once

#include "sglang/ops/deepseek_v41_api.h"

#include <cuda_runtime_api.h>

namespace sglang::deepseek_v41 {

uint64_t retained_sparse_workspace(int32_t rows);
cudaError_t retained_sparse_attention(SglangDeepSeekV41RetainedBatchV1 batch, cudaStream_t stream);

}
