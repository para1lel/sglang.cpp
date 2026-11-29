#include "sglang/ops_sm100/detail/api/tables.h"

#include "sglang/text/mtp/draft_depth.h"
#include "sglang/text/mtp/draft_stream.h"

namespace sglang::decoder {
namespace {

int32_t submit_prepare_draft_depth([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                   SglangOpsSm100DraftDepthScratchV1* scratch,
                                   const uint8_t* weights, int32_t tensor_parallel, void* stream,
                                   int32_t vocabulary_rows) {
    const auto result = draft_depth::prepare(*scratch, weights, tensor_parallel != 0,
                                             static_cast<cudaStream_t>(stream), vocabulary_rows);
    return result ? static_cast<int32_t>(*result) : SGLANG_OPS_SM100_UNSUPPORTED;
}

int32_t submit_project_draft_depth([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                   const SglangOpsSm100DraftDepthViewV1* scratch,
                                   const float* maxima, const SglangOpsSm100DraftDepthRowsV1* rows,
                                   int32_t count, void* stream, int32_t vocabulary_rows) {
    return draft_depth::project(*scratch, maxima, *rows, count, static_cast<cudaStream_t>(stream),
                                vocabulary_rows);
}

int32_t submit_score_draft_depth16([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                   const SglangOpsSm100DraftDepthViewV1* scratch,
                                   const float* maxima, const SglangOpsSm100DraftDepthRowsV1* rows,
                                   SglangOpsSm100LogitCandidateV1* const* winners, void* stream) {
    return draft_depth::score16(*scratch, maxima, *rows, winners,
                                static_cast<cudaStream_t>(stream));
}

int32_t submit_try_seed_fc_sm100([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                 const SglangOpsSm100Bf16* weight, const SglangOpsSm100Bf16* input,
                                 int32_t height, int32_t width, SglangOpsSm100Bf16* output,
                                 void* stream) {
    const auto result =
        try_seed_fc_sm100(weight, input, height, width, output, static_cast<cudaStream_t>(stream));
    return result ? static_cast<int32_t>(*result) : SGLANG_OPS_SM100_UNSUPPORTED;
}

}
}

namespace sglang::decoder::draft_stream {
namespace {

int32_t submit_prepare([[maybe_unused]] const SglangOpsSm100ContextV1* context) {
    return prepare();
}

int32_t submit_project_fc([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                          const SglangOpsSm100Bf16* weight,
                          const SglangOpsSm100TextBf16ProjectionV1* rows, int32_t count,
                          void* stream) {
    return project_fc(weight, rows, count, static_cast<cudaStream_t>(stream));
}

int32_t submit_project_kv([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                          const uint8_t* key, const SglangOpsSm100Bf16* key_scales,
                          const uint8_t* value, const SglangOpsSm100Bf16* value_scales,
                          const SglangOpsSm100TextFp8ProjectionV1* rows, int32_t count,
                          void* stream) {
    return project_kv(key, key_scales, value, value_scales, rows, count,
                      static_cast<cudaStream_t>(stream));
}

}
}

namespace sglang::ops_sm100 {

constinit const SglangOpsSm100DraftV1 draft_table{
    .struct_size = sizeof(SglangOpsSm100DraftV1),
    .prepare_draft_depth = sglang::decoder::submit_prepare_draft_depth,
    .project_draft_depth = sglang::decoder::submit_project_draft_depth,
    .score_draft_depth16 = sglang::decoder::submit_score_draft_depth16,
    .try_seed_fc_sm100 = sglang::decoder::submit_try_seed_fc_sm100,
    .prepare = sglang::decoder::draft_stream::submit_prepare,
    .project_fc = sglang::decoder::draft_stream::submit_project_fc,
    .project_kv = sglang::decoder::draft_stream::submit_project_kv,
};

}
