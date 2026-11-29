#include "sglang/ops_sm100/detail/client/binding.h"

#include "sglang/text/mtp/tc_vocab_launch.h"

#include <exception>

namespace sglang::decoder::tc_vocab {

cudaError_t configure_packet_scores(int count) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(
        api->vocabulary->configure_packet_scores(ops_sm100::context(), count));
}

cudaError_t configure_paired_scores() {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->vocabulary->configure_paired_scores(ops_sm100::context()));
}

cudaError_t configure_short_screen() {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->vocabulary->configure_short_screen(ops_sm100::context()));
}

cudaError_t configure_short_seeds() {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->vocabulary->configure_short_seeds(ops_sm100::context()));
}

cudaError_t configure_short_replay() {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->vocabulary->configure_short_replay(ops_sm100::context()));
}

cudaError_t launch_pack_inputs(int count, const Inputs& inputs, Bf16* output, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(
        api->vocabulary->launch_pack_inputs(ops_sm100::context(), count, &inputs, output, stream));
}

cudaError_t launch_shared_stats(int count, const Bf16* original, const std::uint8_t* quantized,
                                const float* maxima, Stats* output, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->vocabulary->launch_shared_stats(
        ops_sm100::context(), count, original, quantized, maxima, output, stream));
}

cudaError_t launch_vocabulary_scores(const CUtensorMap& weight, const CUtensorMap& input,
                                     int* scores, int count, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->vocabulary->launch_vocabulary_scores(
        ops_sm100::context(), &weight, &input, scores, count, stream));
}

cudaError_t launch_paired_scores(const CUtensorMap& weight, const CUtensorMap& input, int* scores,
                                 cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->vocabulary->launch_paired_scores(
        ops_sm100::context(), &weight, &input, scores, stream));
}

cudaError_t launch_lower_bounds(int count, int* scores, const Stats* weight, const Stats* inputs,
                                Winner* seeds, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->vocabulary->launch_lower_bounds(
        ops_sm100::context(), count, scores, weight, inputs, seeds, stream));
}

cudaError_t launch_thresholds(int count, const Winner* seeds, const Bf16* weight,
                              const Inputs& inputs, float* threshold, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->vocabulary->launch_thresholds(
        ops_sm100::context(), count, seeds, weight, &inputs, threshold, stream));
}

cudaError_t launch_candidates(int count, const int* bounds, const float* threshold,
                              int* count_per_row, int* ids, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->vocabulary->launch_candidates(
        ops_sm100::context(), count, bounds, threshold, count_per_row, ids, stream));
}

cudaError_t launch_refine(int count, const Bf16* weight, const Inputs& inputs,
                          const int* count_per_row, const int* ids, Winner* partial,
                          cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->vocabulary->launch_refine(
        ops_sm100::context(), count, weight, &inputs, count_per_row, ids, partial, stream));
}

cudaError_t launch_finish(int count, const Winner* partial, const Outputs& outputs,
                          cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(
        api->vocabulary->launch_finish(ops_sm100::context(), count, partial, &outputs, stream));
}

cudaError_t launch_screen_short(const CUtensorMap& weight, const CUtensorMap& input,
                                const Stats* weight_stats, const Stats* input_stats, int* upper,
                                float* lower, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->vocabulary->launch_screen_short(
        ops_sm100::context(), &weight, &input, weight_stats, input_stats, upper, lower, stream));
}

cudaError_t launch_select_short(const float* lower, float* threshold, int* seeds,
                                cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->vocabulary->launch_select_short(
        ops_sm100::context(), lower, threshold, seeds, stream));
}

cudaError_t launch_improve_short(const CUtensorMap& weight, const CUtensorMap& input,
                                 const int* seeds, float* threshold, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->vocabulary->launch_improve_short(
        ops_sm100::context(), &weight, &input, seeds, threshold, stream));
}

cudaError_t launch_collect_short(const int* upper, const float* threshold,
                                 ShortCandidates* candidates, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->vocabulary->launch_collect_short(
        ops_sm100::context(), upper, threshold, candidates, stream));
}

cudaError_t launch_replay_short(const CUtensorMap& weight, const CUtensorMap& input,
                                const int* upper, const float* threshold,
                                const ShortCandidates* candidates, Winner* partial,
                                cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->vocabulary->launch_replay_short(
        ops_sm100::context(), &weight, &input, upper, threshold, candidates, partial, stream));
}

cudaError_t launch_finish_short(const ShortCandidates* candidates, const Winner* partial,
                                const Outputs& outputs, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->vocabulary->launch_finish_short(
        ops_sm100::context(), candidates, partial, &outputs, stream));
}

}

namespace sglang::ops_sm100 {

bool valid_vocabulary(const SglangOpsSm100VocabularyV1* table) {
    return table != nullptr && table->struct_size >= sizeof(*table) &&
           table->configure_packet_scores != nullptr && table->configure_paired_scores != nullptr &&
           table->configure_short_screen != nullptr && table->configure_short_seeds != nullptr &&
           table->configure_short_replay != nullptr && table->launch_pack_inputs != nullptr &&
           table->launch_shared_stats != nullptr && table->launch_vocabulary_scores != nullptr &&
           table->launch_paired_scores != nullptr && table->launch_lower_bounds != nullptr &&
           table->launch_thresholds != nullptr && table->launch_candidates != nullptr &&
           table->launch_refine != nullptr && table->launch_finish != nullptr &&
           table->launch_screen_short != nullptr && table->launch_select_short != nullptr &&
           table->launch_improve_short != nullptr && table->launch_collect_short != nullptr &&
           table->launch_replay_short != nullptr && table->launch_finish_short != nullptr;
}

}
