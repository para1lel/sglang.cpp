#pragma once

#include "sglang/model_deepseek_v41/dspark/verifier.h"
#include "sglang/ops/deepseek_v41.h"

#include <cuda_runtime_api.h>

#include <cstdint>

namespace sglang::deepseek_v41 {

inline constexpr int32_t draft_window = 128;

struct DraftDraws {
    double temperature;
    double uniform[draft_block_size];
};

struct DraftMarkovWeights {
    const void* embed;
    const void* head;
};

struct DraftSamplingBatch {
    float* logits;
    const int32_t* anchors;
    const DraftDraws* draws;
    int32_t* tokens;
    void* scratch;
    const int32_t* active;
    DraftMarkovWeights weights;
};

cudaError_t draft_context_inputs(const void* tap0, const void* tap1, const void* tap2,
                                 void* context, int32_t* positions, int64_t* slots, int32_t lane,
                                 int32_t first, int32_t rows, cudaStream_t stream);
cudaError_t draft_project_context(const void* input, Matrix weight, void* output, float* quantized,
                                  int32_t rows, cudaStream_t stream);
cudaError_t draft_quantize_context(const void* input, float* quantized, int32_t rows,
                                   cudaStream_t stream);
cudaError_t draft_project_context_kv(const float* input, Matrix weight, void* output, int32_t rows,
                                     cudaStream_t stream);
cudaError_t draft_project_context_kv_joined(const float* input, const Matrix (&weights)[3],
                                            void* output, int32_t rows, cudaStream_t stream);
cudaError_t draft_project_head(const void* input, const void* weight, float* output, int32_t rows,
                               cudaStream_t stream);
struct DraftHeadProjection {
    const void* input;
    const void* weight;
    float* logits;
    int32_t rows;
    int32_t sm_count;
};
void draft_project_wide_head(const DraftHeadProjection& batch, cudaStream_t stream);
cudaError_t draft_markov(float* logits, const int32_t* previous, DraftMarkovWeights weights,
                         int32_t rows, cudaStream_t stream);
cudaError_t draft_sample(float* logits, const DraftDraws* draws, int32_t* tokens, void* scratch,
                         int32_t rows, int32_t step, cudaStream_t stream);
cudaError_t draft_sample_bucket(const DraftSamplingBatch& batch, int32_t bucket,
                                cudaStream_t stream);
}
