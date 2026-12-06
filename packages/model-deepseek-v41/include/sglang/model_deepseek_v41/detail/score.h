#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

namespace sglang::deepseek_v41 {

cudaError_t widen_target_scores(const void* input, float* output, int32_t rows,
                                cudaStream_t stream);

}
