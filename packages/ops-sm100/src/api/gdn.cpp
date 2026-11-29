#include "sglang/ops_sm100/detail/api/tables.h"

#include "sglang/text/gdn_local.h"

namespace sglang {
namespace {

uint64_t
submit_text_gdn_local_chunk_scratch_bytes([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                          int32_t rows) {
    return text_gdn_local_chunk_scratch_bytes(rows);
}

uint64_t
submit_text_gdn_local_history_bytes([[maybe_unused]] const SglangOpsSm100ContextV1* context) {
    return text_gdn_local_history_bytes();
}

uint64_t
submit_text_gdn_local_recurrent_bytes([[maybe_unused]] const SglangOpsSm100ContextV1* context) {
    return text_gdn_local_recurrent_bytes();
}

uint64_t
submit_text_gdn_local_workspace_bytes([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                      int32_t rows) {
    return text_gdn_local_workspace_bytes(rows);
}

int32_t submit_text_gdn_forward_local(
    [[maybe_unused]] const SglangOpsSm100ContextV1* context, int32_t token_count,
    const SglangOpsSm100TextGdnModeV1* mode, const SglangOpsSm100Bf16* qkv,
    const SglangOpsSm100Bf16* z, const SglangOpsSm100Bf16* b, const SglangOpsSm100Bf16* a,
    const SglangOpsSm100TextGdnWeightsV1* weights, const SglangOpsSm100TextGdnStateV1* state,
    SglangOpsSm100Bf16* workspace, uint64_t workspace_bytes, SglangOpsSm100Bf16* output,
    void* stream, const SglangOpsSm100TextGdnPrefillCheckpointsV1* checkpoints) {
    return text_gdn_forward_local(token_count, static_cast<TextGdnMode>(*mode), qkv, z, b, a,
                                  *weights, *state, workspace, workspace_bytes, output,
                                  static_cast<cudaStream_t>(stream), *checkpoints);
}

}
}

namespace sglang::decoder {
namespace {

int32_t submit_try_prefill_bf16_gdn_gates_sm100_local(
    [[maybe_unused]] const SglangOpsSm100ContextV1* context, const SglangOpsSm100Bf16* weight_b,
    const SglangOpsSm100Bf16* weight_a, const SglangOpsSm100Bf16* input, int32_t rows,
    SglangOpsSm100Bf16* output_b, SglangOpsSm100Bf16* output_a, void* scratch,
    uint64_t scratch_bytes, void* stream) {
    const auto result = try_prefill_bf16_gdn_gates_sm100_local(
        weight_b, weight_a, input, rows, output_b, output_a, scratch, scratch_bytes,
        static_cast<cudaStream_t>(stream));
    return result ? static_cast<int32_t>(*result) : SGLANG_OPS_SM100_UNSUPPORTED;
}

int32_t submit_tensor_core_prefill_gdn_local_bf16(
    [[maybe_unused]] const SglangOpsSm100ContextV1* context, int32_t rows,
    const SglangOpsSm100Bf16* qkv, const SglangOpsSm100Bf16* z, const SglangOpsSm100Bf16* b,
    const SglangOpsSm100Bf16* a, const SglangOpsSm100TextGdnWeightsV1* weights,
    const SglangOpsSm100TextGdnStateV1* state, SglangOpsSm100Bf16* workspace,
    SglangOpsSm100Float2* gates, SglangOpsSm100Bf16* output, void* stream, void* chunk_scratch,
    uint64_t chunk_bytes, const SglangOpsSm100TextGdnPrefillCheckpointsV1* checkpoints) {
    return tensor_core_prefill_gdn_local(rows, qkv, z, b, a, *weights, *state, workspace, gates,
                                         output, static_cast<cudaStream_t>(stream), chunk_scratch,
                                         chunk_bytes, *checkpoints);
}

int32_t submit_tensor_core_prefill_gdn_local_fp8(
    [[maybe_unused]] const SglangOpsSm100ContextV1* context, int32_t rows,
    const SglangOpsSm100Bf16* qkv, const SglangOpsSm100Bf16* z, const SglangOpsSm100Bf16* b,
    const SglangOpsSm100Bf16* a, const SglangOpsSm100TextGdnWeightsV1* weights,
    const SglangOpsSm100TextGdnStateV1* state, SglangOpsSm100Bf16* workspace,
    SglangOpsSm100Float2* gates, const SglangOpsSm100TextFp8ActivationV1* output, void* stream,
    void* chunk_scratch, uint64_t chunk_bytes,
    const SglangOpsSm100TextGdnPrefillCheckpointsV1* checkpoints) {
    return tensor_core_prefill_gdn_local(rows, qkv, z, b, a, *weights, *state, workspace, gates,
                                         *output, static_cast<cudaStream_t>(stream), chunk_scratch,
                                         chunk_bytes, *checkpoints);
}

int32_t submit_tensor_core_prefill_gdn_group_local(
    [[maybe_unused]] const SglangOpsSm100ContextV1* context,
    const SglangOpsSm100GdnPrefillSegmentV1* segments, int32_t count,
    const SglangOpsSm100TextGdnWeightsV1* weights, void* stream) {
    const auto result = tensor_core_prefill_gdn_group_local(segments, count, *weights,
                                                            static_cast<cudaStream_t>(stream));
    return result ? static_cast<int32_t>(*result) : SGLANG_OPS_SM100_UNSUPPORTED;
}

}
}

namespace sglang::ops_sm100 {

constinit const SglangOpsSm100GdnV1 gdn_table{
    .struct_size = sizeof(SglangOpsSm100GdnV1),
    .text_gdn_local_chunk_scratch_bytes = sglang::submit_text_gdn_local_chunk_scratch_bytes,
    .text_gdn_local_history_bytes = sglang::submit_text_gdn_local_history_bytes,
    .text_gdn_local_recurrent_bytes = sglang::submit_text_gdn_local_recurrent_bytes,
    .text_gdn_local_workspace_bytes = sglang::submit_text_gdn_local_workspace_bytes,
    .text_gdn_forward_local = sglang::submit_text_gdn_forward_local,
    .try_prefill_bf16_gdn_gates_sm100_local =
        sglang::decoder::submit_try_prefill_bf16_gdn_gates_sm100_local,
    .tensor_core_prefill_gdn_local_bf16 =
        sglang::decoder::submit_tensor_core_prefill_gdn_local_bf16,
    .tensor_core_prefill_gdn_local_fp8 = sglang::decoder::submit_tensor_core_prefill_gdn_local_fp8,
    .tensor_core_prefill_gdn_group_local =
        sglang::decoder::submit_tensor_core_prefill_gdn_group_local,
};

}
