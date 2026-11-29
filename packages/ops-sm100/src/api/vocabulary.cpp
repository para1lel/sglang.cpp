#include "sglang/ops_sm100/detail/api/tables.h"

#include "sglang/text/mtp/tc_vocab_launch.h"

namespace sglang::decoder::tc_vocab {
namespace {

int32_t submit_configure_packet_scores([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                       int32_t count) {
    return configure_packet_scores(count);
}

int32_t submit_configure_paired_scores([[maybe_unused]] const SglangOpsSm100ContextV1* context) {
    return configure_paired_scores();
}

int32_t submit_configure_short_screen([[maybe_unused]] const SglangOpsSm100ContextV1* context) {
    return configure_short_screen();
}

int32_t submit_configure_short_seeds([[maybe_unused]] const SglangOpsSm100ContextV1* context) {
    return configure_short_seeds();
}

int32_t submit_configure_short_replay([[maybe_unused]] const SglangOpsSm100ContextV1* context) {
    return configure_short_replay();
}

int32_t submit_launch_pack_inputs([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                  int32_t count, const SglangOpsSm100VocabularyInputsV1* inputs,
                                  SglangOpsSm100Bf16* output, void* stream) {
    return launch_pack_inputs(count, *inputs, output, static_cast<cudaStream_t>(stream));
}

int32_t submit_launch_shared_stats([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                   int32_t count, const SglangOpsSm100Bf16* original,
                                   const uint8_t* quantized, const float* maxima,
                                   SglangOpsSm100VocabularyStatsV1* output, void* stream) {
    return launch_shared_stats(count, original, quantized, maxima, output,
                               static_cast<cudaStream_t>(stream));
}

int32_t submit_launch_vocabulary_scores([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                        const SglangOpsSm100TensorMap* weight,
                                        const SglangOpsSm100TensorMap* input, int32_t* scores,
                                        int32_t count, void* stream) {
    return launch_vocabulary_scores(*weight, *input, scores, count,
                                    static_cast<cudaStream_t>(stream));
}

int32_t submit_launch_paired_scores([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                    const SglangOpsSm100TensorMap* weight,
                                    const SglangOpsSm100TensorMap* input, int32_t* scores,
                                    void* stream) {
    return launch_paired_scores(*weight, *input, scores, static_cast<cudaStream_t>(stream));
}

int32_t submit_launch_lower_bounds([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                   int32_t count, int32_t* scores,
                                   const SglangOpsSm100VocabularyStatsV1* weight,
                                   const SglangOpsSm100VocabularyStatsV1* inputs,
                                   SglangOpsSm100VocabularyWinnerV1* seeds, void* stream) {
    return launch_lower_bounds(count, scores, weight, inputs, seeds,
                               static_cast<cudaStream_t>(stream));
}

int32_t submit_launch_thresholds([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                 int32_t count, const SglangOpsSm100VocabularyWinnerV1* seeds,
                                 const SglangOpsSm100Bf16* weight,
                                 const SglangOpsSm100VocabularyInputsV1* inputs, float* threshold,
                                 void* stream) {
    return launch_thresholds(count, seeds, weight, *inputs, threshold,
                             static_cast<cudaStream_t>(stream));
}

int32_t submit_launch_candidates([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                 int32_t count, const int32_t* bounds, const float* threshold,
                                 int32_t* count_per_row, int32_t* ids, void* stream) {
    return launch_candidates(count, bounds, threshold, count_per_row, ids,
                             static_cast<cudaStream_t>(stream));
}

int32_t submit_launch_refine([[maybe_unused]] const SglangOpsSm100ContextV1* context, int32_t count,
                             const SglangOpsSm100Bf16* weight,
                             const SglangOpsSm100VocabularyInputsV1* inputs,
                             const int32_t* count_per_row, const int32_t* ids,
                             SglangOpsSm100VocabularyWinnerV1* partial, void* stream) {
    return launch_refine(count, weight, *inputs, count_per_row, ids, partial,
                         static_cast<cudaStream_t>(stream));
}

int32_t submit_launch_finish([[maybe_unused]] const SglangOpsSm100ContextV1* context, int32_t count,
                             const SglangOpsSm100VocabularyWinnerV1* partial,
                             const SglangOpsSm100VocabularyOutputsV1* outputs, void* stream) {
    return launch_finish(count, partial, *outputs, static_cast<cudaStream_t>(stream));
}

int32_t submit_launch_screen_short([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                   const SglangOpsSm100TensorMap* weight,
                                   const SglangOpsSm100TensorMap* input,
                                   const SglangOpsSm100VocabularyStatsV1* weight_stats,
                                   const SglangOpsSm100VocabularyStatsV1* input_stats,
                                   int32_t* upper, float* lower, void* stream) {
    return launch_screen_short(*weight, *input, weight_stats, input_stats, upper, lower,
                               static_cast<cudaStream_t>(stream));
}

int32_t submit_launch_select_short([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                   const float* lower, float* threshold, int32_t* seeds,
                                   void* stream) {
    return launch_select_short(lower, threshold, seeds, static_cast<cudaStream_t>(stream));
}

int32_t submit_launch_improve_short([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                    const SglangOpsSm100TensorMap* weight,
                                    const SglangOpsSm100TensorMap* input, const int32_t* seeds,
                                    float* threshold, void* stream) {
    return launch_improve_short(*weight, *input, seeds, threshold,
                                static_cast<cudaStream_t>(stream));
}

int32_t submit_launch_collect_short([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                    const int32_t* upper, const float* threshold,
                                    SglangOpsSm100VocabularyShortCandidatesV1* candidates,
                                    void* stream) {
    return launch_collect_short(upper, threshold, candidates, static_cast<cudaStream_t>(stream));
}

int32_t submit_launch_replay_short([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                   const SglangOpsSm100TensorMap* weight,
                                   const SglangOpsSm100TensorMap* input, const int32_t* upper,
                                   const float* threshold,
                                   const SglangOpsSm100VocabularyShortCandidatesV1* candidates,
                                   SglangOpsSm100VocabularyWinnerV1* partial, void* stream) {
    return launch_replay_short(*weight, *input, upper, threshold, candidates, partial,
                               static_cast<cudaStream_t>(stream));
}

int32_t submit_launch_finish_short([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                   const SglangOpsSm100VocabularyShortCandidatesV1* candidates,
                                   const SglangOpsSm100VocabularyWinnerV1* partial,
                                   const SglangOpsSm100VocabularyOutputsV1* outputs, void* stream) {
    return launch_finish_short(candidates, partial, *outputs, static_cast<cudaStream_t>(stream));
}

}
}

namespace sglang::ops_sm100 {

constinit const SglangOpsSm100VocabularyV1 vocabulary_table{
    .struct_size = sizeof(SglangOpsSm100VocabularyV1),
    .configure_packet_scores = sglang::decoder::tc_vocab::submit_configure_packet_scores,
    .configure_paired_scores = sglang::decoder::tc_vocab::submit_configure_paired_scores,
    .configure_short_screen = sglang::decoder::tc_vocab::submit_configure_short_screen,
    .configure_short_seeds = sglang::decoder::tc_vocab::submit_configure_short_seeds,
    .configure_short_replay = sglang::decoder::tc_vocab::submit_configure_short_replay,
    .launch_pack_inputs = sglang::decoder::tc_vocab::submit_launch_pack_inputs,
    .launch_shared_stats = sglang::decoder::tc_vocab::submit_launch_shared_stats,
    .launch_vocabulary_scores = sglang::decoder::tc_vocab::submit_launch_vocabulary_scores,
    .launch_paired_scores = sglang::decoder::tc_vocab::submit_launch_paired_scores,
    .launch_lower_bounds = sglang::decoder::tc_vocab::submit_launch_lower_bounds,
    .launch_thresholds = sglang::decoder::tc_vocab::submit_launch_thresholds,
    .launch_candidates = sglang::decoder::tc_vocab::submit_launch_candidates,
    .launch_refine = sglang::decoder::tc_vocab::submit_launch_refine,
    .launch_finish = sglang::decoder::tc_vocab::submit_launch_finish,
    .launch_screen_short = sglang::decoder::tc_vocab::submit_launch_screen_short,
    .launch_select_short = sglang::decoder::tc_vocab::submit_launch_select_short,
    .launch_improve_short = sglang::decoder::tc_vocab::submit_launch_improve_short,
    .launch_collect_short = sglang::decoder::tc_vocab::submit_launch_collect_short,
    .launch_replay_short = sglang::decoder::tc_vocab::submit_launch_replay_short,
    .launch_finish_short = sglang::decoder::tc_vocab::submit_launch_finish_short,
};

}
