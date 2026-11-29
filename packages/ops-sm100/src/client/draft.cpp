#include "sglang/ops_sm100/detail/client/binding.h"

#include "sglang/text/mtp/draft_depth.h"
#include "sglang/text/mtp/draft_stream.h"

#include <exception>

namespace sglang::decoder {

std::optional<cudaError_t> prepare_draft_depth(DraftDepthScratch& scratch,
                                               const std::uint8_t* weights, bool tensor_parallel,
                                               cudaStream_t stream, int vocabulary_rows) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    SglangOpsSm100DraftDepthScratchV1 storage{
        &scratch.weights,   &scratch.activation16, &scratch.activation32,
        scratch.activation, scratch.maxima,        static_cast<int32_t>(scratch.fused_winner),
    };
    const auto status = api->draft->prepare_draft_depth(ops_sm100::context(), &storage, weights,
                                                        static_cast<int32_t>(tensor_parallel),
                                                        stream, vocabulary_rows);
    scratch.fused_winner = storage.fused_winner != 0;
    if (status == SGLANG_OPS_SM100_UNSUPPORTED) {
        return std::nullopt;
    }
    return static_cast<cudaError_t>(status);
}

cudaError_t project_draft_depth(const DraftDepthScratch& scratch, const float* maxima,
                                const DraftDepthRows& rows, int count, cudaStream_t stream,
                                int vocabulary_rows) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    const SglangOpsSm100DraftDepthViewV1 view{
        &scratch.weights,   &scratch.activation16, &scratch.activation32,
        scratch.activation, scratch.maxima,
    };
    return static_cast<cudaError_t>(api->draft->project_draft_depth(
        ops_sm100::context(), &view, maxima, &rows, count, stream, vocabulary_rows));
}

cudaError_t score_draft_depth16(const DraftDepthScratch& scratch, const float* maxima,
                                const DraftDepthRows& rows, TextLogitCandidate* const* winners,
                                cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    const SglangOpsSm100DraftDepthViewV1 view{
        &scratch.weights,   &scratch.activation16, &scratch.activation32,
        scratch.activation, scratch.maxima,
    };
    return static_cast<cudaError_t>(api->draft->score_draft_depth16(
        ops_sm100::context(), &view, maxima, &rows, winners, stream));
}

std::optional<cudaError_t> try_seed_fc_sm100(const __nv_bfloat16* weight,
                                             const __nv_bfloat16* input, int height, int width,
                                             __nv_bfloat16* output, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    const auto status = api->draft->try_seed_fc_sm100(ops_sm100::context(), weight, input, height,
                                                      width, output, stream);
    if (status == SGLANG_OPS_SM100_UNSUPPORTED) {
        return std::nullopt;
    }
    return static_cast<cudaError_t>(status);
}

}

namespace sglang::decoder::draft_stream {

cudaError_t prepare() {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->draft->prepare(ops_sm100::context()));
}

cudaError_t project_fc(const __nv_bfloat16* weight, const TextBf16Projection* rows, int count,
                       cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(
        api->draft->project_fc(ops_sm100::context(), weight, rows, count, stream));
}

cudaError_t project_kv(const std::uint8_t* key, const __nv_bfloat16* key_scales,
                       const std::uint8_t* value, const __nv_bfloat16* value_scales,
                       const TextFp8Projection* rows, int count, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->draft->project_kv(
        ops_sm100::context(), key, key_scales, value, value_scales, rows, count, stream));
}

}

namespace sglang::ops_sm100 {

bool valid_draft(const SglangOpsSm100DraftV1* table) {
    return table != nullptr && table->struct_size >= sizeof(*table) &&
           table->prepare_draft_depth != nullptr && table->project_draft_depth != nullptr &&
           table->score_draft_depth16 != nullptr && table->try_seed_fc_sm100 != nullptr &&
           table->prepare != nullptr && table->project_fc != nullptr &&
           table->project_kv != nullptr;
}

}
