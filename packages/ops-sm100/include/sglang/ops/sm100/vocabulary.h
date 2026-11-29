#pragma once

#include "sglang/ops/sm100/tensor_map.h"
#include "sglang/ops/sm100/vocabulary_records.h"

#ifndef __cplusplus
typedef struct SglangOpsSm100VocabularyV1 SglangOpsSm100VocabularyV1;
#endif

struct SglangOpsSm100VocabularyV1 {
    uint32_t struct_size;
    int32_t (*configure_packet_scores)(const SglangOpsSm100ContextV1* context, int32_t count);
    int32_t (*configure_paired_scores)(const SglangOpsSm100ContextV1* context);
    int32_t (*configure_short_screen)(const SglangOpsSm100ContextV1* context);
    int32_t (*configure_short_seeds)(const SglangOpsSm100ContextV1* context);
    int32_t (*configure_short_replay)(const SglangOpsSm100ContextV1* context);
    int32_t (*launch_pack_inputs)(const SglangOpsSm100ContextV1* context, int32_t count,
                                  const SglangOpsSm100VocabularyInputsV1* inputs,
                                  SglangOpsSm100Bf16* output, void* stream);
    int32_t (*launch_shared_stats)(const SglangOpsSm100ContextV1* context, int32_t count,
                                   const SglangOpsSm100Bf16* original, const uint8_t* quantized,
                                   const float* maxima, SglangOpsSm100VocabularyStatsV1* output,
                                   void* stream);
    int32_t (*launch_vocabulary_scores)(const SglangOpsSm100ContextV1* context,
                                        const SglangOpsSm100TensorMap* weight,
                                        const SglangOpsSm100TensorMap* input, int32_t* scores,
                                        int32_t count, void* stream);
    int32_t (*launch_paired_scores)(const SglangOpsSm100ContextV1* context,
                                    const SglangOpsSm100TensorMap* weight,
                                    const SglangOpsSm100TensorMap* input, int32_t* scores,
                                    void* stream);
    int32_t (*launch_lower_bounds)(const SglangOpsSm100ContextV1* context, int32_t count,
                                   int32_t* scores, const SglangOpsSm100VocabularyStatsV1* weight,
                                   const SglangOpsSm100VocabularyStatsV1* inputs,
                                   SglangOpsSm100VocabularyWinnerV1* seeds, void* stream);
    int32_t (*launch_thresholds)(const SglangOpsSm100ContextV1* context, int32_t count,
                                 const SglangOpsSm100VocabularyWinnerV1* seeds,
                                 const SglangOpsSm100Bf16* weight,
                                 const SglangOpsSm100VocabularyInputsV1* inputs, float* threshold,
                                 void* stream);
    int32_t (*launch_candidates)(const SglangOpsSm100ContextV1* context, int32_t count,
                                 const int32_t* bounds, const float* threshold,
                                 int32_t* count_per_row, int32_t* ids, void* stream);
    int32_t (*launch_refine)(const SglangOpsSm100ContextV1* context, int32_t count,
                             const SglangOpsSm100Bf16* weight,
                             const SglangOpsSm100VocabularyInputsV1* inputs,
                             const int32_t* count_per_row, const int32_t* ids,
                             SglangOpsSm100VocabularyWinnerV1* partial, void* stream);
    int32_t (*launch_finish)(const SglangOpsSm100ContextV1* context, int32_t count,
                             const SglangOpsSm100VocabularyWinnerV1* partial,
                             const SglangOpsSm100VocabularyOutputsV1* outputs, void* stream);
    int32_t (*launch_screen_short)(const SglangOpsSm100ContextV1* context,
                                   const SglangOpsSm100TensorMap* weight,
                                   const SglangOpsSm100TensorMap* input,
                                   const SglangOpsSm100VocabularyStatsV1* weight_stats,
                                   const SglangOpsSm100VocabularyStatsV1* input_stats,
                                   int32_t* upper, float* lower, void* stream);
    int32_t (*launch_select_short)(const SglangOpsSm100ContextV1* context, const float* lower,
                                   float* threshold, int32_t* seeds, void* stream);
    int32_t (*launch_improve_short)(const SglangOpsSm100ContextV1* context,
                                    const SglangOpsSm100TensorMap* weight,
                                    const SglangOpsSm100TensorMap* input, const int32_t* seeds,
                                    float* threshold, void* stream);
    int32_t (*launch_collect_short)(const SglangOpsSm100ContextV1* context, const int32_t* upper,
                                    const float* threshold,
                                    SglangOpsSm100VocabularyShortCandidatesV1* candidates,
                                    void* stream);
    int32_t (*launch_replay_short)(const SglangOpsSm100ContextV1* context,
                                   const SglangOpsSm100TensorMap* weight,
                                   const SglangOpsSm100TensorMap* input, const int32_t* upper,
                                   const float* threshold,
                                   const SglangOpsSm100VocabularyShortCandidatesV1* candidates,
                                   SglangOpsSm100VocabularyWinnerV1* partial, void* stream);
    int32_t (*launch_finish_short)(const SglangOpsSm100ContextV1* context,
                                   const SglangOpsSm100VocabularyShortCandidatesV1* candidates,
                                   const SglangOpsSm100VocabularyWinnerV1* partial,
                                   const SglangOpsSm100VocabularyOutputsV1* outputs, void* stream);
};
