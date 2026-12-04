#pragma once

#include "sglang/ops/deepseek_v41.h"

namespace sglang::deepseek_v41 {

class Operators;

inline constexpr int32_t draft_output_groups = 8;
inline constexpr int32_t draft_output_width = 8192;
inline constexpr int32_t draft_output_reduction = 4096;

struct DraftAttentionWorkspace {
    void* input;
    void* weight;
};

struct DraftQkvWeights {
    Matrix wq_a;
    Matrix wq_b;
    Matrix wkv;
    Matrix q_norm;
    Matrix kv_norm;
};

struct DraftQkvWorkspace {
    void* latent;
    void* query;
    void* keys;
    void* attended;
};

cudaError_t draft_project_qkv(const Operators& operators, const void* input,
                              DraftQkvWeights weights, DraftQkvWorkspace work, int32_t rows,
                              cudaStream_t stream);

cudaError_t draft_project_attention_groups(const void* input, Matrix weight,
                                           DraftAttentionWorkspace scratch, void* output,
                                           int32_t rows, cudaStream_t stream);

cudaError_t draft_project_attention_output(const void* input, Matrix weight, void* scratch,
                                           void* output, cudaStream_t stream);

cudaError_t draft_project_query_latent_kv(const void* input, Matrix query, Matrix kv, void* latent,
                                          void* keys, void* scratch, cudaStream_t stream);

cudaError_t draft_project_query_heads(const void* latent, Matrix weight, void* query, void* scratch,
                                      cudaStream_t stream);
}
