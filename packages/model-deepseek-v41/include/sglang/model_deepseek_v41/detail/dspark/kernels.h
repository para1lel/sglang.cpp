#pragma once

#include "sglang/model_deepseek_v41/dspark/verifier.h"

#include <cuda_runtime_api.h>

#include <cstdint>

namespace sglang::deepseek_v41 {

struct Matrix;

inline constexpr int32_t draft_window = 128;

struct DraftDraws {
    double temperature;
    double uniform[draft_block_size];
};

cudaError_t draft_context_inputs(const void* tap0, const void* tap1, const void* tap2,
                                 void* context, int32_t* positions, int64_t* slots, int32_t lane,
                                 int32_t first, int32_t rows, cudaStream_t stream);
cudaError_t draft_project_context(const void* input, Matrix weight, void* output, float* quantized,
                                  int32_t rows, cudaStream_t stream);
cudaError_t draft_sample(float* logits, const DraftDraws* draws, int32_t* tokens, int32_t rows,
                         int32_t step, cudaStream_t stream);

}
