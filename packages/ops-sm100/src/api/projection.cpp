#include "sglang/ops_sm100/detail/api/tables.h"

#include "sglang/text/target_fp8.h"
#include "sglang/text/bf16_head_projection.h"
#include "sglang/text/decode_proj.h"

namespace sglang {
namespace {

int32_t submit_target_fp8_wide_rows([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                    int32_t count) {
    return static_cast<int32_t>(target_fp8_wide_rows(count));
}

int32_t submit_try_target_fp8_tc([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                 const SglangOpsSm100TextFp8DecodeTargetV1* targets,
                                 int32_t target_count, int32_t in_width,
                                 const SglangOpsSm100TextFp8ProjectionV1* rows, int32_t count,
                                 __nv_bfloat16* scratch, void* stream) {
    const auto result = try_target_fp8_tc(targets, target_count, in_width, rows, count, scratch,
                                          static_cast<cudaStream_t>(stream));
    return result ? static_cast<int32_t>(*result) : SGLANG_OPS_SM100_UNSUPPORTED;
}

int32_t submit_try_target_fp8_gate_up([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                      const TextFp8DecodeTarget (*targets)[2], int32_t in_width,
                                      const SglangOpsSm100TargetFp8GateActivationsV1* activations,
                                      void* stream) {
    const auto result =
        try_target_fp8_gate_up(*targets, in_width, *activations, static_cast<cudaStream_t>(stream));
    return result ? static_cast<int32_t>(*result) : SGLANG_OPS_SM100_UNSUPPORTED;
}

int32_t submit_project_bf16_head_wide([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                      const __nv_bfloat16* weight, int32_t out_width,
                                      int32_t in_width, const SglangOpsSm100Bf16HeadRowV1* rows,
                                      int32_t count, __nv_bfloat16* packed, void* stream) {
    const auto result = project_bf16_head_wide(weight, out_width, in_width, rows, count, packed,
                                               static_cast<cudaStream_t>(stream));
    return result ? static_cast<int32_t>(*result) : SGLANG_OPS_SM100_UNSUPPORTED;
}

int32_t submit_project_bf16_head([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                 const __nv_bfloat16* weight, int32_t out_width, int32_t in_width,
                                 const SglangOpsSm100Bf16HeadRowV1* rows, int32_t count,
                                 __nv_bfloat16* packed, __nv_bfloat16* packed_logits,
                                 void* stream) {
    const auto result = project_bf16_head(weight, out_width, in_width, rows, count, packed,
                                          packed_logits, static_cast<cudaStream_t>(stream));
    return result ? static_cast<int32_t>(*result) : SGLANG_OPS_SM100_UNSUPPORTED;
}

int32_t submit_try_text_fp8_decode_sm100([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                         const SglangOpsSm100TextFp8DecodeTargetV1* targets,
                                         int32_t count,
                                         const SglangOpsSm100TextFp8ActivationViewV1* input,
                                         int32_t in_width, int32_t rows, void* stream,
                                         const SglangOpsSm100Fp8DecodeInputProducerV1* producer) {
    const auto result = try_text_fp8_decode_sm100(targets, count, *input, in_width, rows,
                                                  static_cast<cudaStream_t>(stream), producer);
    return result ? static_cast<int32_t>(*result) : SGLANG_OPS_SM100_UNSUPPORTED;
}

int32_t submit_try_text_fp8_decode_sm100_rows(
    [[maybe_unused]] const SglangOpsSm100ContextV1* context,
    const SglangOpsSm100TextFp8DecodeTargetV1* targets, int32_t target_count,
    const uint8_t* packed_values, int32_t in_width, const SglangOpsSm100TextFp8ProjectionV1* rows,
    int32_t count, void* stream) {
    const auto result =
        try_text_fp8_decode_sm100_rows(targets, target_count, packed_values, in_width, rows, count,
                                       static_cast<cudaStream_t>(stream));
    return result ? static_cast<int32_t>(*result) : SGLANG_OPS_SM100_UNSUPPORTED;
}

int32_t submit_try_text_bf16_decode_sm100([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                          const __nv_bfloat16* weight, const __nv_bfloat16* input,
                                          int32_t out_width, int32_t in_width, int32_t rows,
                                          __nv_bfloat16* output, void* stream) {
    const auto result = try_text_bf16_decode_sm100(weight, input, out_width, in_width, rows, output,
                                                   static_cast<cudaStream_t>(stream));
    return result ? static_cast<int32_t>(*result) : SGLANG_OPS_SM100_UNSUPPORTED;
}

int32_t submit_try_text_bf16_decode_gates([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                          const __nv_bfloat16* weight_b,
                                          const __nv_bfloat16* weight_a, const __nv_bfloat16* input,
                                          int32_t rows, __nv_bfloat16* output_b,
                                          __nv_bfloat16* output_a, int32_t channels, void* stream) {
    const auto result =
        try_text_bf16_decode_gates(weight_b, weight_a, input, rows, output_b, output_a, channels,
                                   static_cast<cudaStream_t>(stream));
    return result ? static_cast<int32_t>(*result) : SGLANG_OPS_SM100_UNSUPPORTED;
}

}
}

namespace sglang::decode_proj {
namespace {

int32_t submit_prepare_launch([[maybe_unused]] const SglangOpsSm100ContextV1* context, void* stream,
                              LaunchTarget* target) {
    const auto result = prepare_launch(static_cast<cudaStream_t>(stream), *target);
    return result ? static_cast<int32_t>(*result) : SGLANG_OPS_SM100_UNSUPPORTED;
}

int32_t submit_aligned16([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                         const void* pointer) {
    return static_cast<int32_t>(aligned16(pointer));
}

int32_t submit_prepare_bf16_single_split([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                         const LaunchTarget* target, int32_t row_blocks,
                                         int32_t chunks) {
    const auto result = prepare_bf16_single_split(*target, row_blocks, chunks);
    return result ? static_cast<int32_t>(*result) : SGLANG_OPS_SM100_UNSUPPORTED;
}

int32_t submit_encode_map([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                          const LaunchTarget* target, CUtensorMap* map, const void* data,
                          SglangOpsSm100TensorMapShapeV1 shape) {
    return static_cast<int32_t>(
        encode_map(*target, *map, data, static_cast<CUtensorMapDataType>(shape.element_type),
                   shape.element_bytes, shape.rows, shape.width, shape.box_rows));
}

}
}

namespace sglang::ops_sm100 {

constinit const SglangOpsSm100ProjectionV1 projection_table{
    .struct_size = sizeof(SglangOpsSm100ProjectionV1),
    .target_fp8_wide_rows = sglang::submit_target_fp8_wide_rows,
    .try_target_fp8_tc = sglang::submit_try_target_fp8_tc,
    .try_target_fp8_gate_up = sglang::submit_try_target_fp8_gate_up,
    .project_bf16_head_wide = sglang::submit_project_bf16_head_wide,
    .project_bf16_head = sglang::submit_project_bf16_head,
    .try_text_fp8_decode_sm100 = sglang::submit_try_text_fp8_decode_sm100,
    .try_text_fp8_decode_sm100_rows = sglang::submit_try_text_fp8_decode_sm100_rows,
    .try_text_bf16_decode_sm100 = sglang::submit_try_text_bf16_decode_sm100,
    .try_text_bf16_decode_gates = sglang::submit_try_text_bf16_decode_gates,
    .prepare_launch = sglang::decode_proj::submit_prepare_launch,
    .aligned16 = sglang::decode_proj::submit_aligned16,
    .prepare_bf16_single_split = sglang::decode_proj::submit_prepare_bf16_single_split,
    .encode_map = sglang::decode_proj::submit_encode_map,
};

}
