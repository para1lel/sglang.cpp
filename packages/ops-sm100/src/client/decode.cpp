#include "sglang/ops_sm100/detail/client/binding.h"

#include "sglang/decoder_cuda.cuh"

#include <cstddef>
#include <exception>

namespace sglang::decoder {

cudaError_t set_decode_position(int* position, int value, cudaStream_t stream, int* rotary,
                                int rotary_value) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->decode->set_decode_position(
        ops_sm100::context(), position, value, stream, rotary, rotary_value));
}

cudaError_t advance_decode_position(int* position, int* rotary, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(
        api->decode->advance_decode_position(ops_sm100::context(), position, rotary, stream));
}

cudaError_t decode_bf16_gdn_gates(const __nv_bfloat16* weight_b, const __nv_bfloat16* weight_a,
                                  const __nv_bfloat16* input, int rows, int width,
                                  __nv_bfloat16* output_b, __nv_bfloat16* output_a,
                                  cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->decode->decode_bf16_gdn_gates(
        ops_sm100::context(), weight_b, weight_a, input, rows, width, output_b, output_a, stream));
}

cudaError_t decode_bf16_gdn_gates_local(const __nv_bfloat16* weight_b,
                                        const __nv_bfloat16* weight_a, const __nv_bfloat16* input,
                                        int rows, int width, __nv_bfloat16* output_b,
                                        __nv_bfloat16* output_a, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->decode->decode_bf16_gdn_gates_local(
        ops_sm100::context(), weight_b, weight_a, input, rows, width, output_b, output_a, stream));
}

std::optional<cudaError_t> try_verify_bf16_gdn_gates(const __nv_bfloat16* weight_b,
                                                     const __nv_bfloat16* weight_a,
                                                     const VerifyGdnGateRow* rows, int count,
                                                     cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    const auto status = api->decode->try_verify_bf16_gdn_gates(ops_sm100::context(), weight_b,
                                                               weight_a, rows, count, stream);
    if (status == SGLANG_OPS_SM100_UNSUPPORTED) {
        return std::nullopt;
    }
    return static_cast<cudaError_t>(status);
}

std::optional<cudaError_t> try_verify_bf16_gdn_gates_local(const __nv_bfloat16* weight_b,
                                                           const __nv_bfloat16* weight_a,
                                                           const VerifyGdnGateRow* rows, int count,
                                                           cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    const auto status = api->decode->try_verify_bf16_gdn_gates_local(ops_sm100::context(), weight_b,
                                                                     weight_a, rows, count, stream);
    if (status == SGLANG_OPS_SM100_UNSUPPORTED) {
        return std::nullopt;
    }
    return static_cast<cudaError_t>(status);
}

cudaError_t decode_bf16_lm_head(const __nv_bfloat16* weight, const __nv_bfloat16* input, int rows,
                                int width, __nv_bfloat16* output, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->decode->decode_bf16_lm_head(
        ops_sm100::context(), weight, input, rows, width, output, stream));
}

cudaError_t quantize_draft_head_int8(const __nv_bfloat16* input, int rows, std::uint8_t* values,
                                     float* maxima, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->decode->quantize_draft_head_int8(
        ops_sm100::context(), input, rows, values, maxima, stream));
}

cudaError_t decode_draft_head_int8(const std::uint8_t* weight, const float* weight_maxima,
                                   const __nv_bfloat16* input, std::uint8_t* input_values,
                                   float* input_maximum, __nv_bfloat16* output, cudaStream_t stream,
                                   int vocabulary_rows) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->decode->decode_draft_head_int8(
        ops_sm100::context(), weight, weight_maxima, input, input_values, input_maximum, output,
        stream, vocabulary_rows));
}

cudaError_t draft_argmax_wave(DraftArgmaxRows rows, int count, int width, bool finite,
                              cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->decode->draft_argmax_wave(
        ops_sm100::context(), &rows, count, width, static_cast<int32_t>(finite), stream));
}

cudaError_t decode_draft_head_int8_batch(const std::uint8_t* weight, const float* weight_maxima,
                                         const DraftInt8Projection* rows, int count,
                                         cudaStream_t stream, int vocabulary_rows) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->decode->decode_draft_head_int8_batch(
        ops_sm100::context(), weight, weight_maxima, rows, count, stream, vocabulary_rows));
}

cudaError_t decode_bf16_lm_head_batch(const __nv_bfloat16* weight, int rows, int width,
                                      const DecodeHeadProjections& projections,
                                      cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->decode->decode_bf16_lm_head_batch(
        ops_sm100::context(), weight, rows, width, projections.data(), stream));
}

cudaError_t decode_quantize_fp8(const __nv_bfloat16* input, int width, TextFp8Activation output,
                                cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(
        api->decode->decode_quantize_fp8(ops_sm100::context(), input, width, &output, stream));
}

cudaError_t verify_quantize_fp8(VerifyQuantizeRows rows, int width, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(
        api->decode->verify_quantize_fp8(ops_sm100::context(), &rows, width, stream));
}

cudaError_t verify_quantize_partial_fp8(VerifyQuantizeRows rows, int count, int width,
                                        cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->decode->verify_quantize_partial_fp8(
        ops_sm100::context(), &rows, count, width, stream));
}

cudaError_t verify_quantize_fp8_wide(WideVerifyQuantizeRows rows, int count, int width,
                                     cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(
        api->decode->verify_quantize_fp8_wide(ops_sm100::context(), &rows, count, width, stream));
}

cudaError_t verify_rms_quantize(VerifyRmsQuantizeRows rows, const __nv_bfloat16* weight,
                                cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(
        api->decode->verify_rms_quantize(ops_sm100::context(), &rows, weight, stream));
}

cudaError_t verify_rms_quantize_partial(VerifyRmsQuantizeRows rows, int count,
                                        const __nv_bfloat16* weight, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->decode->verify_rms_quantize_partial(
        ops_sm100::context(), &rows, count, weight, stream));
}

cudaError_t verify_rms_quantize_wide(WideVerifyRmsQuantizeRows rows, int count,
                                     const __nv_bfloat16* weight, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(
        api->decode->verify_rms_quantize_wide(ops_sm100::context(), &rows, count, weight, stream));
}

std::optional<cudaError_t>
try_prefill_bf16_gdn_gates(const __nv_bfloat16* weight_b, const __nv_bfloat16* weight_a,
                           const __nv_bfloat16* input, int rows, __nv_bfloat16* output_b,
                           __nv_bfloat16* output_a, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    const auto status = api->decode->try_prefill_bf16_gdn_gates(
        ops_sm100::context(), weight_b, weight_a, input, rows, output_b, output_a, stream);
    if (status == SGLANG_OPS_SM100_UNSUPPORTED) {
        return std::nullopt;
    }
    return static_cast<cudaError_t>(status);
}

std::optional<cudaError_t>
try_prefill_bf16_gdn_gates_sm100(const __nv_bfloat16* weight_b, const __nv_bfloat16* weight_a,
                                 const __nv_bfloat16* input, int rows, __nv_bfloat16* output_b,
                                 __nv_bfloat16* output_a, void* scratch, std::size_t scratch_bytes,
                                 cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    const auto status = api->decode->try_prefill_bf16_gdn_gates_sm100(
        ops_sm100::context(), weight_b, weight_a, input, rows, output_b, output_a, scratch,
        scratch_bytes, stream);
    if (status == SGLANG_OPS_SM100_UNSUPPORTED) {
        return std::nullopt;
    }
    return static_cast<cudaError_t>(status);
}

std::optional<cudaError_t>
try_prefill_bf16_gdn_gates_local(const __nv_bfloat16* weight_b, const __nv_bfloat16* weight_a,
                                 const __nv_bfloat16* input, int rows, __nv_bfloat16* output_b,
                                 __nv_bfloat16* output_a, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    const auto status = api->decode->try_prefill_bf16_gdn_gates_local(
        ops_sm100::context(), weight_b, weight_a, input, rows, output_b, output_a, stream);
    if (status == SGLANG_OPS_SM100_UNSUPPORTED) {
        return std::nullopt;
    }
    return static_cast<cudaError_t>(status);
}

cudaError_t tensor_core_prefill_gdn(int rows, const __nv_bfloat16* qkv, const __nv_bfloat16* z,
                                    const __nv_bfloat16* b, const __nv_bfloat16* a,
                                    TextGdnWeights weights, TextGdnState state,
                                    __nv_bfloat16* workspace, float2* gates, __nv_bfloat16* output,
                                    cudaStream_t stream, void* chunk_scratch,
                                    std::size_t chunk_bytes,
                                    TextGdnPrefillCheckpoints checkpoints) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->decode->tensor_core_prefill_gdn_bf16(
        ops_sm100::context(), rows, qkv, z, b, a, &weights, &state, workspace, gates, output,
        stream, chunk_scratch, chunk_bytes, &checkpoints));
}

cudaError_t tensor_core_prefill_gdn(int rows, const __nv_bfloat16* qkv, const __nv_bfloat16* z,
                                    const __nv_bfloat16* b, const __nv_bfloat16* a,
                                    TextGdnWeights weights, TextGdnState state,
                                    __nv_bfloat16* workspace, float2* gates,
                                    TextFp8Activation output, cudaStream_t stream,
                                    void* chunk_scratch, std::size_t chunk_bytes,
                                    TextGdnPrefillCheckpoints checkpoints) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->decode->tensor_core_prefill_gdn_fp8(
        ops_sm100::context(), rows, qkv, z, b, a, &weights, &state, workspace, gates, &output,
        stream, chunk_scratch, chunk_bytes, &checkpoints));
}

std::optional<cudaError_t> tensor_core_prefill_gdn_group(const GdnPrefillSegment* input, int count,
                                                         TextGdnWeights weights,
                                                         cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    const auto status = api->decode->tensor_core_prefill_gdn_group(ops_sm100::context(), input,
                                                                   count, &weights, stream);
    if (status == SGLANG_OPS_SM100_UNSUPPORTED) {
        return std::nullopt;
    }
    return static_cast<cudaError_t>(status);
}

cudaError_t tensor_core_prefill_gqa(Mxfp8KvCache cache, Mxfp8PageTable pages, GqaPrefillRows rows,
                                    const __nv_bfloat16* queries, __nv_bfloat16* output,
                                    cudaStream_t stream, const int* device_position) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->decode->tensor_core_prefill_gqa(
        ops_sm100::context(), &cache, &pages, &rows, queries, output, stream, device_position));
}

std::optional<cudaError_t> try_prefill_gqa_postgate_quantize(int rows, const __nv_bfloat16* q_gate,
                                                             const __nv_bfloat16* attention,
                                                             TextFp8Activation activation,
                                                             cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    const auto status = api->decode->try_prefill_gqa_postgate_quantize(
        ops_sm100::context(), rows, q_gate, attention, &activation, stream);
    if (status == SGLANG_OPS_SM100_UNSUPPORTED) {
        return std::nullopt;
    }
    return static_cast<cudaError_t>(status);
}

cudaError_t tensor_core_prefill_rms_quantize(const __nv_bfloat16* branch, __nv_bfloat16* residual,
                                             const __nv_bfloat16* weight, int width, int rows,
                                             __nv_bfloat16* normalized,
                                             TextFp8Activation activation, cudaStream_t stream,
                                             RmsQuantizeLaunch launch) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->decode->tensor_core_prefill_rms_quantize(
        ops_sm100::context(), branch, residual, weight, width, rows, normalized, &activation,
        stream, static_cast<int32_t>(launch)));
}

std::optional<cudaError_t>
try_prefill_rms_quantize_vector(const __nv_bfloat16* branch, __nv_bfloat16* residual,
                                const __nv_bfloat16* weight, __nv_bfloat16* normalized,
                                TextFp8Activation activation, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    const auto status = api->decode->try_prefill_rms_quantize_vector(
        ops_sm100::context(), branch, residual, weight, normalized, &activation, stream);
    if (status == SGLANG_OPS_SM100_UNSUPPORTED) {
        return std::nullopt;
    }
    return static_cast<cudaError_t>(status);
}

bool aligned_prefill_peer_norm(const PrefillPeerNormRow& row) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        std::terminate();
    }
    return api->decode->aligned_prefill_peer_norm(ops_sm100::context(), &row) != 0;
}

cudaError_t prefill_peer_rms_quantize(PrefillPeerNormRow row, const __nv_bfloat16* peer,
                                      cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(
        api->decode->prefill_peer_rms_quantize(ops_sm100::context(), &row, peer, stream));
}

bool supports_prefill_peer_rms_quantize_rows() {
    const auto* api = ops_sm100::api();
    return api != nullptr && api->decode->struct_size >= sizeof(SglangOpsSm100DecodeV1) &&
           api->decode->prefill_peer_rms_quantize_rows != nullptr;
}

cudaError_t prefill_peer_rms_quantize_rows(PrefillPeerNormRow row, const __nv_bfloat16* peer,
                                           int rank, int rows, bool vector,
                                           RmsQuantizeLaunch launch, cudaStream_t stream) {
    if (!supports_prefill_peer_rms_quantize_rows())
        return cudaErrorNotSupported;
    return static_cast<cudaError_t>(ops_sm100::api()->decode->prefill_peer_rms_quantize_rows(
        ops_sm100::context(), &row, peer, rank, rows, static_cast<int32_t>(vector),
        static_cast<int>(launch), stream));
}

cudaError_t tensor_core_decode_rms_project(const __nv_bfloat16* branch, __nv_bfloat16* residual,
                                           const __nv_bfloat16* weight, int width, int rows,
                                           __nv_bfloat16* normalized, TextFp8Activation activation,
                                           const TextFp8DecodeTarget* targets, int count,
                                           cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->decode->tensor_core_decode_rms_project(
        ops_sm100::context(), branch, residual, weight, width, rows, normalized, &activation,
        targets, count, stream));
}

cudaError_t tensor_core_prefill_swiglu_quantize(const __nv_bfloat16* gate, const __nv_bfloat16* up,
                                                int width, int rows, TextFp8Activation activation,
                                                cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->decode->tensor_core_prefill_swiglu_quantize(
        ops_sm100::context(), gate, up, width, rows, &activation, stream));
}

cudaError_t decode_gqa_preprocess(const int* position, const __nv_bfloat16* q_gate,
                                  const __nv_bfloat16* keys, const __nv_bfloat16* q_norm,
                                  const __nv_bfloat16* k_norm, __nv_bfloat16* rope_queries,
                                  __nv_bfloat16* rope_keys, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(
        api->decode->decode_gqa_preprocess(ops_sm100::context(), position, q_gate, keys, q_norm,
                                           k_norm, rope_queries, rope_keys, stream));
}

cudaError_t mrope_gqa_preprocess(const MropePosition* positions, int rows,
                                 const __nv_bfloat16* q_gate, const __nv_bfloat16* keys,
                                 const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm,
                                 __nv_bfloat16* rope_queries, __nv_bfloat16* rope_keys,
                                 cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(
        api->decode->mrope_gqa_preprocess(ops_sm100::context(), positions, rows, q_gate, keys,
                                          q_norm, k_norm, rope_queries, rope_keys, stream));
}

cudaError_t prefill_gqa_queries(int position, const MropePosition* positions, int rows,
                                const __nv_bfloat16* q_gate, const __nv_bfloat16* norm,
                                __nv_bfloat16* queries, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->decode->prefill_gqa_queries(
        ops_sm100::context(), position, positions, rows, q_gate, norm, queries, stream));
}

cudaError_t mrope_gqa_preprocess_keys(const MropePosition* positions, int rows,
                                      const __nv_bfloat16* keys, const __nv_bfloat16* k_norm,
                                      __nv_bfloat16* rope_keys, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->decode->mrope_gqa_preprocess_keys(
        ops_sm100::context(), positions, rows, keys, k_norm, rope_keys, stream));
}

cudaError_t decode_kv_append(Mxfp8KvCache cache, Mxfp8PageTable pages, const int* position,
                             const __nv_bfloat16* keys, const __nv_bfloat16* values,
                             cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->decode->decode_kv_append_device_position(
        ops_sm100::context(), &cache, &pages, position, keys, values, stream));
}

cudaError_t decode_gqa_attention(Mxfp8KvCache cache, Mxfp8PageTable pages, const int* position,
                                 const __nv_bfloat16* queries, __nv_bfloat16* output,
                                 cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->decode->decode_gqa_attention(
        ops_sm100::context(), &cache, &pages, position, queries, output, stream));
}

std::optional<cudaError_t> try_chunked_ordered_gqa(Mxfp8KvCache cache, Mxfp8PageTable pages,
                                                   int position, const __nv_bfloat16* queries,
                                                   __nv_bfloat16* output,
                                                   ExactGqaWorkspace workspace,
                                                   cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    const auto status = api->decode->try_chunked_ordered_gqa(
        ops_sm100::context(), &cache, &pages, position, queries, output, &workspace, stream);
    if (status == SGLANG_OPS_SM100_UNSUPPORTED) {
        return std::nullopt;
    }
    return static_cast<cudaError_t>(status);
}

cudaError_t mtp_gqa_attention_batch(const DraftAttentionRow* rows, int count, bool b200,
                                    cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->decode->mtp_gqa_attention_batch(
        ops_sm100::context(), rows, count, static_cast<int32_t>(b200), stream));
}

cudaError_t mtp_seed_project_kv(const Fp8Weight& key, const Fp8Weight& value,
                                TextFp8ActivationView input, int rows, __nv_bfloat16* keys,
                                __nv_bfloat16* values, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->decode->mtp_seed_project_kv(
        ops_sm100::context(), &key, &value, &input, rows, keys, values, stream));
}

cudaError_t exact_decode_gqa_attention(Mxfp8KvCache cache, Mxfp8PageTable pages, int position,
                                       const __nv_bfloat16* queries, __nv_bfloat16* output,
                                       ExactGqaWorkspace workspace, cudaStream_t stream,
                                       std::size_t workspace_bytes, bool prefill) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->decode->exact_decode_gqa_attention_host_position(
        ops_sm100::context(), &cache, &pages, position, queries, output, &workspace, stream,
        workspace_bytes, static_cast<int32_t>(prefill)));
}

cudaError_t exact_decode_gqa_attention(Mxfp8KvCache cache, Mxfp8PageTable pages,
                                       const int* position, const __nv_bfloat16* queries,
                                       __nv_bfloat16* output, ExactGqaWorkspace workspace,
                                       cudaStream_t stream, std::size_t workspace_bytes) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->decode->exact_decode_gqa_attention_device_position(
        ops_sm100::context(), &cache, &pages, position, queries, output, &workspace, stream,
        workspace_bytes));
}

cudaError_t decode_kv_append(const Mxfp8KvCache* cache, const Mxfp8PageTable* pages,
                             const int* position, const __nv_bfloat16* keys,
                             const __nv_bfloat16* values, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->decode->decode_kv_append_bound(
        ops_sm100::context(), cache, pages, position, keys, values, stream));
}

cudaError_t exact_decode_gqa_attention(const Mxfp8KvCache* cache, const Mxfp8PageTable* pages,
                                       const int* position, const __nv_bfloat16* queries,
                                       __nv_bfloat16* output, ExactGqaWorkspace workspace,
                                       cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->decode->exact_decode_gqa_attention_bound_cache(
        ops_sm100::context(), cache, pages, position, queries, output, &workspace, stream));
}

cudaError_t exact_decode_gqa_attention(const Mxfp8KvCache* cache, const Mxfp8PageTable* pages,
                                       const int* position, const __nv_bfloat16* queries,
                                       __nv_bfloat16* output, const ExactGqaWorkspace* workspace,
                                       cudaStream_t stream, std::size_t workspace_bytes) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->decode->exact_decode_gqa_attention_bound(
        ops_sm100::context(), cache, pages, position, queries, output, workspace, stream,
        workspace_bytes));
}

cudaError_t vector_decode_gqa_attention(Mxfp8KvCache cache, Mxfp8PageTable pages, int position,
                                        const __nv_bfloat16* queries, __nv_bfloat16* output,
                                        ExactGqaWorkspace workspace, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->decode->vector_decode_gqa_attention_host_position(
        ops_sm100::context(), &cache, &pages, position, queries, output, &workspace, stream));
}

cudaError_t vector_decode_gqa_attention(const Mxfp8KvCache* cache, const Mxfp8PageTable* pages,
                                        const int* position, const __nv_bfloat16* queries,
                                        __nv_bfloat16* output, const ExactGqaWorkspace* workspace,
                                        cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->decode->vector_decode_gqa_attention_bound(
        ops_sm100::context(), cache, pages, position, queries, output, workspace, stream));
}

cudaError_t read_short_gqa_graph(const PagedDecodeLane* reads, const int* indices, int rows,
                                 int query_heads, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->decode->read_short_gqa_graph(
        ops_sm100::context(), reads, indices, rows, query_heads, stream));
}

cudaError_t target_split_gqa(PagedDecodeLane lane, cudaStream_t stream, int end) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(
        api->decode->target_split_gqa_lane(ops_sm100::context(), &lane, stream, end));
}

cudaError_t target_split_gqa(BoundPagedDecodeLane lane, cudaStream_t stream, int end) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(
        api->decode->target_split_gqa_bound_lane(ops_sm100::context(), &lane, stream, end));
}

cudaError_t target_split_gqa(const BoundPagedDecodeLane* lanes, int count, int end,
                             cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(
        api->decode->target_split_gqa_bound_batch(ops_sm100::context(), lanes, count, end, stream));
}

cudaError_t target_split_gqa(const PagedDecodeLane* lanes, int count, int end,
                             cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(
        api->decode->target_split_gqa_batch(ops_sm100::context(), lanes, count, end, stream));
}

cudaError_t paged_decode_gqa(const PagedDecodeLane* lanes, int count, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(
        api->decode->paged_decode_gqa_batch(ops_sm100::context(), lanes, count, stream));
}

cudaError_t paged_decode_gqa(const BoundPagedDecodeLane* lanes, int count, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(
        api->decode->paged_decode_gqa_bound_batch(ops_sm100::context(), lanes, count, stream));
}

cudaError_t decode_fp8_project(TextFp8ActivationView input, DecodeFp8Projection projection,
                               int width, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(
        api->decode->decode_fp8_project(ops_sm100::context(), &input, &projection, width, stream));
}

cudaError_t decode_fp8_qkv(TextFp8ActivationView input, DecodeFp8Projection query,
                           DecodeFp8Projection key, DecodeFp8Projection value, int width,
                           cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->decode->decode_fp8_qkv(
        ops_sm100::context(), &input, &query, &key, &value, width, stream));
}

cudaError_t decode_fp8_gate_up(TextFp8ActivationView input, DecodeFp8Projection gate,
                               DecodeFp8Projection up, int width, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(
        api->decode->decode_fp8_gate_up(ops_sm100::context(), &input, &gate, &up, width, stream));
}

}

namespace sglang::ops_sm100 {

bool valid_decode(const SglangOpsSm100DecodeV1* table) {
    return table != nullptr &&
           table->struct_size >= offsetof(SglangOpsSm100DecodeV1, prefill_peer_rms_quantize_rows) &&
           table->set_decode_position != nullptr && table->advance_decode_position != nullptr &&
           table->decode_bf16_gdn_gates != nullptr &&
           table->decode_bf16_gdn_gates_local != nullptr &&
           table->try_verify_bf16_gdn_gates != nullptr &&
           table->try_verify_bf16_gdn_gates_local != nullptr &&
           table->decode_bf16_lm_head != nullptr && table->quantize_draft_head_int8 != nullptr &&
           table->decode_draft_head_int8 != nullptr && table->draft_argmax_wave != nullptr &&
           table->decode_draft_head_int8_batch != nullptr &&
           table->decode_bf16_lm_head_batch != nullptr && table->decode_quantize_fp8 != nullptr &&
           table->verify_quantize_fp8 != nullptr && table->verify_quantize_partial_fp8 != nullptr &&
           table->verify_quantize_fp8_wide != nullptr && table->verify_rms_quantize != nullptr &&
           table->verify_rms_quantize_partial != nullptr &&
           table->verify_rms_quantize_wide != nullptr &&
           table->try_prefill_bf16_gdn_gates != nullptr &&
           table->try_prefill_bf16_gdn_gates_sm100 != nullptr &&
           table->try_prefill_bf16_gdn_gates_local != nullptr &&
           table->tensor_core_prefill_gdn_bf16 != nullptr &&
           table->tensor_core_prefill_gdn_fp8 != nullptr &&
           table->tensor_core_prefill_gdn_group != nullptr &&
           table->tensor_core_prefill_gqa != nullptr &&
           table->try_prefill_gqa_postgate_quantize != nullptr &&
           table->tensor_core_prefill_rms_quantize != nullptr &&
           table->try_prefill_rms_quantize_vector != nullptr &&
           table->aligned_prefill_peer_norm != nullptr &&
           table->prefill_peer_rms_quantize != nullptr &&
           table->tensor_core_decode_rms_project != nullptr &&
           table->tensor_core_prefill_swiglu_quantize != nullptr &&
           table->decode_gqa_preprocess != nullptr && table->mrope_gqa_preprocess != nullptr &&
           table->prefill_gqa_queries != nullptr && table->mrope_gqa_preprocess_keys != nullptr &&
           table->decode_kv_append_device_position != nullptr &&
           table->decode_gqa_attention != nullptr && table->try_chunked_ordered_gqa != nullptr &&
           table->mtp_gqa_attention_batch != nullptr && table->mtp_seed_project_kv != nullptr &&
           table->exact_decode_gqa_attention_host_position != nullptr &&
           table->exact_decode_gqa_attention_device_position != nullptr &&
           table->decode_kv_append_bound != nullptr &&
           table->exact_decode_gqa_attention_bound_cache != nullptr &&
           table->exact_decode_gqa_attention_bound != nullptr &&
           table->vector_decode_gqa_attention_host_position != nullptr &&
           table->vector_decode_gqa_attention_bound != nullptr &&
           table->read_short_gqa_graph != nullptr && table->target_split_gqa_lane != nullptr &&
           table->target_split_gqa_bound_lane != nullptr &&
           table->target_split_gqa_bound_batch != nullptr &&
           table->target_split_gqa_batch != nullptr && table->paged_decode_gqa_batch != nullptr &&
           table->paged_decode_gqa_bound_batch != nullptr && table->decode_fp8_project != nullptr &&
           table->decode_fp8_qkv != nullptr && table->decode_fp8_gate_up != nullptr;
}

}
