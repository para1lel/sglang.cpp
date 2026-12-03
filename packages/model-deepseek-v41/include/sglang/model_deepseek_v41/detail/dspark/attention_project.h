#pragma once

#include "sglang/ops/deepseek_v41.h"

namespace sglang::deepseek_v41 {

inline constexpr int32_t draft_output_groups = 8;
inline constexpr int32_t draft_output_width = 8192;
inline constexpr int32_t draft_output_reduction = 4096;

struct DraftAttentionWorkspace {
    void* input;
    void* weight;
};

cudaError_t draft_project_attention_groups(const void* input, Matrix weight,
                                           DraftAttentionWorkspace scratch, void* output,
                                           int32_t rows, cudaStream_t stream);

cudaError_t draft_project_attention_output(const void* input, Matrix weight, void* scratch,
                                           void* output, cudaStream_t stream);
}
