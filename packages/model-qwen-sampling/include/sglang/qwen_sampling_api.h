#ifndef SGLANG_QWEN_SAMPLING_API_H
#define SGLANG_QWEN_SAMPLING_API_H

#include "sglang/core/plugin_api.h"
#include "sglang/ops/sm100/text_records.h"
#include "sglang/qwen_logit_records.h"

#include <stdbool.h>

#define SGLANG_QWEN_SAMPLING_CAPABILITY "sglang.model.qwen-sampling"
#define SGLANG_QWEN_SAMPLING_VERSION "1.0.0"

struct __nv_bfloat16;
struct CUstream_st;

#ifdef __cplusplus
using SglangQwenSamplingWorkspaceBytesV1 = size_t (*)();
#else
typedef size_t (*SglangQwenSamplingWorkspaceBytesV1)(void);
typedef struct SglangQwenSamplingParametersV1 SglangQwenSamplingParametersV1;
typedef struct SglangQwenSamplingRowV1 SglangQwenSamplingRowV1;
typedef struct SglangQwenOutputPenaltiesV1 SglangQwenOutputPenaltiesV1;
typedef struct SglangQwenLogitMasksV1 SglangQwenLogitMasksV1;
typedef struct SglangQwenGeneratedLogprobsV1 SglangQwenGeneratedLogprobsV1;
typedef struct SglangQwenRepetitionSelectionV1 SglangQwenRepetitionSelectionV1;
typedef struct SglangQwenSamplingV1 SglangQwenSamplingV1;
#endif

struct SglangQwenSamplingParametersV1 {
#ifdef __cplusplus
    double temperature = 0.0;
    double top_p = 0.0;
    int top_k = 0;
    uint64_t seed = 0;
    double min_p = 0.0;
#else
    double temperature;
    double top_p;
    int top_k;
    uint64_t seed;
    double min_p;
#endif
};

struct SglangQwenSamplingRowV1 {
#ifdef __cplusplus
    const struct __nv_bfloat16* scores = nullptr;
    int* token = nullptr;
    SglangQwenSamplingParametersV1 parameters{};
    int position = 0;
#else
    const struct __nv_bfloat16* scores;
    int* token;
    SglangQwenSamplingParametersV1 parameters;
    int position;
#endif
};

struct SglangQwenOutputPenaltiesV1 {
#ifdef __cplusplus
    float* frequency_totals = nullptr;
    uint8_t* seen = nullptr;
    float frequency = 0.0F;
    float presence = 0.0F;
    double repetition = 1.0;
#else
    float* frequency_totals;
    uint8_t* seen;
    float frequency;
    float presence;
    double repetition;
#endif
};

struct SglangQwenLogitMasksV1 {
#ifdef __cplusplus
    const uint32_t* allowed = nullptr;
    const uint32_t* denied = nullptr;
#else
    const uint32_t* allowed;
    const uint32_t* denied;
#endif
};

struct SglangQwenGeneratedLogprobsV1 {
    SglangQwenLogprobV1 selected;
    SglangQwenLogprobV1 alternatives[SGLANG_QWEN_MAX_TOP_LOGPROBS];
};

struct SglangQwenRepetitionSelectionV1 {
#ifdef __cplusplus
    const SglangQwenSamplingParametersV1* sampling = nullptr;
    int position = 0;
    int* token = nullptr;
    int top = -1;
    SglangQwenGeneratedLogprobsV1* logprobs = nullptr;
    SglangQwenLogitV1* debug = nullptr;
    int debug_count = 0;
#else
    const SglangQwenSamplingParametersV1* sampling;
    int position;
    int* token;
    int top;
    SglangQwenGeneratedLogprobsV1* logprobs;
    SglangQwenLogitV1* debug;
    int debug_count;
#endif
};

struct SglangQwenSamplingV1 {
    uint32_t struct_size;
    SglangQwenSamplingWorkspaceBytesV1 sampling_workspace_bytes;
    double (*sampling_uniform)(uint64_t seed, int position);
    int (*sample_bf16)(const struct __nv_bfloat16* scores, int vocabulary, int* token,
                       SglangQwenSamplingParametersV1 parameters, int position, void* workspace,
                       struct CUstream_st* stream);
    int (*sample_logits_rows)(const SglangQwenSamplingRowV1* rows, int count, int vocabulary,
                              void* single_workspace, size_t batch_bytes, void* batch_workspace,
                              struct CUstream_st* stream);
    size_t (*biased_sampling_workspace_bytes)(int vocabulary);
    int (*sample_f32)(const float* scores, int vocabulary, int* token,
                      SglangQwenSamplingParametersV1 parameters, int position, void* workspace,
                      size_t workspace_bytes, struct CUstream_st* stream);
    int (*adjust_logits)(const struct __nv_bfloat16* source, float* scores, int vocabulary,
                         const SglangQwenLogitBiasV1* bias, int count, SglangQwenLogitMasksV1 masks,
                         SglangQwenOutputPenaltiesV1 penalties, int previous_token,
                         struct CUstream_st* stream);
    size_t (*repetition_workspace_bytes)(int vocabulary, bool ranked);
    int (*select_repetition_logits)(const struct __nv_bfloat16* source, int vocabulary,
                                    const SglangQwenLogitBiasV1* bias, int bias_count,
                                    SglangQwenLogitMasksV1 masks,
                                    SglangQwenOutputPenaltiesV1 penalties, int previous_token,
                                    SglangQwenRepetitionSelectionV1 selection, void* workspace,
                                    size_t bytes, struct CUstream_st* stream);
    int (*check_allowed_logit)(const float* scores, int* token, struct CUstream_st* stream);
    SglangQwenSamplingWorkspaceBytesV1 generated_logprob_workspace_bytes;
    int (*enqueue_generated_logprobs)(const struct __nv_bfloat16* logits, int vocabulary,
                                      const SglangOpsSm100LogitCandidateV1* winner, int top,
                                      void* workspace, SglangQwenGeneratedLogprobsV1* host,
                                      struct CUstream_st* stream, const float* biased_logits);
    int (*enqueue_prompt_logprobs)(const struct __nv_bfloat16* logits, int vocabulary, int token,
                                   int top, void* workspace, SglangQwenGeneratedLogprobsV1* host,
                                   struct CUstream_st* stream);
    int (*mask_constrained_logits)(const struct __nv_bfloat16* source, const uint32_t* mask,
                                   struct __nv_bfloat16* logits, int count,
                                   struct CUstream_st* stream);
    int (*remap_constrained_token)(const struct __nv_bfloat16* logits, const int* ids, int count,
                                   int* token, struct CUstream_st* stream);
    int (*gather_constrained_logits)(const struct __nv_bfloat16* source, const int* ids,
                                     struct __nv_bfloat16* logits, int count,
                                     struct CUstream_st* stream);
};

#ifdef __cplusplus
namespace sglang::decoder {
using SamplingParameters = SglangQwenSamplingParametersV1;
using SamplingRow = SglangQwenSamplingRowV1;
using OutputPenalties = SglangQwenOutputPenaltiesV1;
using LogitMasks = SglangQwenLogitMasksV1;
using GeneratedLogprobReadback = SglangQwenGeneratedLogprobsV1;
using RepetitionSelection = SglangQwenRepetitionSelectionV1;
}
#endif

#endif
