#include "sglang/ops_sm100/detail/client/binding.h"

#include "sglang/text/gdn_local.h"

#include <exception>

namespace sglang {

std::size_t text_gdn_local_chunk_scratch_bytes(int rows) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        std::terminate();
    }
    return api->gdn->text_gdn_local_chunk_scratch_bytes(ops_sm100::context(), rows);
}

std::size_t text_gdn_local_history_bytes() {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        std::terminate();
    }
    return api->gdn->text_gdn_local_history_bytes(ops_sm100::context());
}

std::size_t text_gdn_local_recurrent_bytes() {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        std::terminate();
    }
    return api->gdn->text_gdn_local_recurrent_bytes(ops_sm100::context());
}

std::size_t text_gdn_local_workspace_bytes(int rows) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        std::terminate();
    }
    return api->gdn->text_gdn_local_workspace_bytes(ops_sm100::context(), rows);
}

cudaError_t text_gdn_forward_local(int token_count, TextGdnMode mode, const __nv_bfloat16* qkv,
                                   const __nv_bfloat16* z, const __nv_bfloat16* b,
                                   const __nv_bfloat16* a, TextGdnWeights weights,
                                   TextGdnState state, __nv_bfloat16* workspace,
                                   std::size_t workspace_bytes, __nv_bfloat16* output,
                                   cudaStream_t stream, TextGdnPrefillCheckpoints checkpoints) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    const auto abi_mode = static_cast<SglangOpsSm100TextGdnModeV1>(mode);
    return static_cast<cudaError_t>(api->gdn->text_gdn_forward_local(
        ops_sm100::context(), token_count, &abi_mode, qkv, z, b, a, &weights, &state, workspace,
        workspace_bytes, output, stream, &checkpoints));
}

}

namespace sglang::decoder {

std::optional<cudaError_t> try_prefill_bf16_gdn_gates_sm100_local(
    const __nv_bfloat16* weight_b, const __nv_bfloat16* weight_a, const __nv_bfloat16* input,
    int rows, __nv_bfloat16* output_b, __nv_bfloat16* output_a, void* scratch,
    std::size_t scratch_bytes, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    const auto status = api->gdn->try_prefill_bf16_gdn_gates_sm100_local(
        ops_sm100::context(), weight_b, weight_a, input, rows, output_b, output_a, scratch,
        scratch_bytes, stream);
    if (status == SGLANG_OPS_SM100_UNSUPPORTED) {
        return std::nullopt;
    }
    return static_cast<cudaError_t>(status);
}

cudaError_t tensor_core_prefill_gdn_local(int rows, const __nv_bfloat16* qkv,
                                          const __nv_bfloat16* z, const __nv_bfloat16* b,
                                          const __nv_bfloat16* a, TextGdnWeights weights,
                                          TextGdnState state, __nv_bfloat16* workspace,
                                          float2* gates, __nv_bfloat16* output, cudaStream_t stream,
                                          void* chunk_scratch, std::size_t chunk_bytes,
                                          TextGdnPrefillCheckpoints checkpoints) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->gdn->tensor_core_prefill_gdn_local_bf16(
        ops_sm100::context(), rows, qkv, z, b, a, &weights, &state, workspace, gates, output,
        stream, chunk_scratch, chunk_bytes, &checkpoints));
}

cudaError_t tensor_core_prefill_gdn_local(
    int rows, const __nv_bfloat16* qkv, const __nv_bfloat16* z, const __nv_bfloat16* b,
    const __nv_bfloat16* a, TextGdnWeights weights, TextGdnState state, __nv_bfloat16* workspace,
    float2* gates, TextFp8Activation output, cudaStream_t stream, void* chunk_scratch,
    std::size_t chunk_bytes, TextGdnPrefillCheckpoints checkpoints) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->gdn->tensor_core_prefill_gdn_local_fp8(
        ops_sm100::context(), rows, qkv, z, b, a, &weights, &state, workspace, gates, &output,
        stream, chunk_scratch, chunk_bytes, &checkpoints));
}

std::optional<cudaError_t> tensor_core_prefill_gdn_group_local(const GdnPrefillSegment* input,
                                                               int count, TextGdnWeights weights,
                                                               cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    const auto status = api->gdn->tensor_core_prefill_gdn_group_local(ops_sm100::context(), input,
                                                                      count, &weights, stream);
    if (status == SGLANG_OPS_SM100_UNSUPPORTED) {
        return std::nullopt;
    }
    return static_cast<cudaError_t>(status);
}
}

namespace sglang::ops_sm100 {

bool valid_gdn(const SglangOpsSm100GdnV1* table) {
    return table != nullptr && table->struct_size >= sizeof(*table) &&
           table->text_gdn_local_chunk_scratch_bytes != nullptr &&
           table->text_gdn_local_history_bytes != nullptr &&
           table->text_gdn_local_recurrent_bytes != nullptr &&
           table->text_gdn_local_workspace_bytes != nullptr &&
           table->text_gdn_forward_local != nullptr &&
           table->try_prefill_bf16_gdn_gates_sm100_local != nullptr &&
           table->tensor_core_prefill_gdn_local_bf16 != nullptr &&
           table->tensor_core_prefill_gdn_local_fp8 != nullptr &&
           table->tensor_core_prefill_gdn_group_local != nullptr;
}

}
