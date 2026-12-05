#ifndef SGLANG_OPS_DEEPSEEK_V41_DETAIL_EXPERT_PROJECTION_H
#define SGLANG_OPS_DEEPSEEK_V41_DETAIL_EXPERT_PROJECTION_H

#include "sglang/ops/deepseek_v41.h"
#include "sglang/ops/detail/tensor_map.h"

#include <vector_types.h>

namespace sglang::deepseek_v41::packed_pipeline {

cudaError_t launch(TensorMapEncode encode, const uint8_t* input, const uint8_t* input_scales,
                   Matrix weight, uint8_t* output, uint8_t* output_scales, void* bf16, int rows,
                   int groups, cudaStream_t stream);
cudaError_t launch_fallback(ExpertFp8Input input, Matrix weight, uint8_t* packed, uint8_t* scales,
                            void* output, dim3 grid, int rows, cudaStream_t stream);
cudaError_t launch_expert(ExpertFp8Input input, const Matrix* weights, void* output,
                          ExpertFp8Jobs jobs, int64_t blocks, const int32_t* active_jobs,
                          cudaStream_t stream);
cudaError_t launch_expert_tma(ExpertFp8Input input, RoutedExpertBank bank, void* output,
                              ExpertFp8Jobs jobs, int64_t blocks, const int32_t* active_jobs,
                              cudaStream_t stream);
}

#endif
