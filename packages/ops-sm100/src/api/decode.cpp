#include "sglang/ops_sm100/detail/api/tables.h"

#include "sglang/decoder_cuda.cuh"

namespace sglang::decoder {
namespace {

int32_t submit_set_decode_position([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                   int32_t* position, int32_t value, void* stream, int32_t* rotary,
                                   int32_t rotary_value) {
    return set_decode_position(position, value, static_cast<cudaStream_t>(stream), rotary,
                               rotary_value);
}

int32_t submit_advance_decode_position([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                       int32_t* position, int32_t* rotary, void* stream) {
    return advance_decode_position(position, rotary, static_cast<cudaStream_t>(stream));
}

int32_t submit_decode_bf16_gdn_gates([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                     const __nv_bfloat16* weight_b, const __nv_bfloat16* weight_a,
                                     const __nv_bfloat16* input, int32_t rows, int32_t width,
                                     __nv_bfloat16* output_b, __nv_bfloat16* output_a,
                                     void* stream) {
    return decode_bf16_gdn_gates(weight_b, weight_a, input, rows, width, output_b, output_a,
                                 static_cast<cudaStream_t>(stream));
}

int32_t submit_decode_bf16_gdn_gates_local([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                           const __nv_bfloat16* weight_b,
                                           const __nv_bfloat16* weight_a,
                                           const __nv_bfloat16* input, int32_t rows, int32_t width,
                                           __nv_bfloat16* output_b, __nv_bfloat16* output_a,
                                           void* stream) {
    return decode_bf16_gdn_gates_local(weight_b, weight_a, input, rows, width, output_b, output_a,
                                       static_cast<cudaStream_t>(stream));
}

int32_t submit_try_verify_bf16_gdn_gates([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                         const __nv_bfloat16* weight_b,
                                         const __nv_bfloat16* weight_a,
                                         const SglangOpsSm100VerifyGdnGateRowV1* rows,
                                         int32_t count, void* stream) {
    const auto result = try_verify_bf16_gdn_gates(weight_b, weight_a, rows, count,
                                                  static_cast<cudaStream_t>(stream));
    return result ? static_cast<int32_t>(*result) : SGLANG_OPS_SM100_UNSUPPORTED;
}

int32_t
submit_try_verify_bf16_gdn_gates_local([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                       const __nv_bfloat16* weight_b, const __nv_bfloat16* weight_a,
                                       const SglangOpsSm100VerifyGdnGateRowV1* rows, int32_t count,
                                       void* stream) {
    const auto result = try_verify_bf16_gdn_gates_local(weight_b, weight_a, rows, count,
                                                        static_cast<cudaStream_t>(stream));
    return result ? static_cast<int32_t>(*result) : SGLANG_OPS_SM100_UNSUPPORTED;
}

int32_t submit_decode_bf16_lm_head([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                   const __nv_bfloat16* weight, const __nv_bfloat16* input,
                                   int32_t rows, int32_t width, __nv_bfloat16* output,
                                   void* stream) {
    return decode_bf16_lm_head(weight, input, rows, width, output,
                               static_cast<cudaStream_t>(stream));
}

int32_t submit_quantize_draft_head_int8([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                        const __nv_bfloat16* input, int32_t rows, uint8_t* values,
                                        float* maxima, void* stream) {
    return quantize_draft_head_int8(input, rows, values, maxima, static_cast<cudaStream_t>(stream));
}

int32_t submit_decode_draft_head_int8([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                      const uint8_t* weight, const float* weight_maxima,
                                      const __nv_bfloat16* input, uint8_t* input_values,
                                      float* input_maximum, __nv_bfloat16* output, void* stream,
                                      int32_t vocabulary_rows) {
    return decode_draft_head_int8(weight, weight_maxima, input, input_values, input_maximum, output,
                                  static_cast<cudaStream_t>(stream), vocabulary_rows);
}

int32_t submit_draft_argmax_wave([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                 const SglangOpsSm100DraftArgmaxRowsV1* rows, int32_t count,
                                 int32_t width, int32_t finite, void* stream) {
    return draft_argmax_wave(*rows, count, width, finite != 0, static_cast<cudaStream_t>(stream));
}

int32_t submit_decode_draft_head_int8_batch([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                            const uint8_t* weight, const float* weight_maxima,
                                            const SglangOpsSm100DraftInt8ProjectionV1* rows,
                                            int32_t count, void* stream, int32_t vocabulary_rows) {
    return decode_draft_head_int8_batch(weight, weight_maxima, rows, count,
                                        static_cast<cudaStream_t>(stream), vocabulary_rows);
}

int32_t submit_decode_bf16_lm_head_batch([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                         const __nv_bfloat16* weight, int32_t rows, int32_t width,
                                         const SglangOpsSm100TextBf16ProjectionV1* projections,
                                         void* stream) {
    return decode_bf16_lm_head_batch_rows(weight, rows, width, projections,
                                          static_cast<cudaStream_t>(stream));
}

int32_t submit_decode_quantize_fp8([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                   const __nv_bfloat16* input, int32_t width,
                                   const SglangOpsSm100TextFp8ActivationV1* output, void* stream) {
    return decode_quantize_fp8(input, width, *output, static_cast<cudaStream_t>(stream));
}

int32_t submit_verify_quantize_fp8([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                   const SglangOpsSm100VerifyQuantizeRowsV1* rows, int32_t width,
                                   void* stream) {
    return verify_quantize_fp8(*rows, width, static_cast<cudaStream_t>(stream));
}

int32_t submit_verify_quantize_partial_fp8([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                           const SglangOpsSm100VerifyQuantizeRowsV1* rows,
                                           int32_t count, int32_t width, void* stream) {
    return verify_quantize_partial_fp8(*rows, count, width, static_cast<cudaStream_t>(stream));
}

int32_t submit_verify_quantize_fp8_wide([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                        const SglangOpsSm100WideVerifyQuantizeRowsV1* rows,
                                        int32_t count, int32_t width, void* stream) {
    return verify_quantize_fp8_wide(*rows, count, width, static_cast<cudaStream_t>(stream));
}

int32_t submit_verify_rms_quantize([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                   const SglangOpsSm100VerifyRmsQuantizeRowsV1* rows,
                                   const __nv_bfloat16* weight, void* stream) {
    return verify_rms_quantize(*rows, weight, static_cast<cudaStream_t>(stream));
}

int32_t submit_verify_rms_quantize_partial([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                           const SglangOpsSm100VerifyRmsQuantizeRowsV1* rows,
                                           int32_t count, const __nv_bfloat16* weight,
                                           void* stream) {
    return verify_rms_quantize_partial(*rows, count, weight, static_cast<cudaStream_t>(stream));
}

int32_t submit_verify_rms_quantize_wide([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                        const SglangOpsSm100WideVerifyRmsQuantizeRowsV1* rows,
                                        int32_t count, const __nv_bfloat16* weight, void* stream) {
    return verify_rms_quantize_wide(*rows, count, weight, static_cast<cudaStream_t>(stream));
}

int32_t submit_try_prefill_bf16_gdn_gates([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                          const __nv_bfloat16* weight_b,
                                          const __nv_bfloat16* weight_a, const __nv_bfloat16* input,
                                          int32_t rows, __nv_bfloat16* output_b,
                                          __nv_bfloat16* output_a, void* stream) {
    const auto result = try_prefill_bf16_gdn_gates(weight_b, weight_a, input, rows, output_b,
                                                   output_a, static_cast<cudaStream_t>(stream));
    return result ? static_cast<int32_t>(*result) : SGLANG_OPS_SM100_UNSUPPORTED;
}

int32_t submit_try_prefill_bf16_gdn_gates_sm100(
    [[maybe_unused]] const SglangOpsSm100ContextV1* context, const __nv_bfloat16* weight_b,
    const __nv_bfloat16* weight_a, const __nv_bfloat16* input, int32_t rows,
    __nv_bfloat16* output_b, __nv_bfloat16* output_a, void* scratch, uint64_t scratch_bytes,
    void* stream) {
    const auto result =
        try_prefill_bf16_gdn_gates_sm100(weight_b, weight_a, input, rows, output_b, output_a,
                                         scratch, scratch_bytes, static_cast<cudaStream_t>(stream));
    return result ? static_cast<int32_t>(*result) : SGLANG_OPS_SM100_UNSUPPORTED;
}

int32_t submit_try_prefill_bf16_gdn_gates_local(
    [[maybe_unused]] const SglangOpsSm100ContextV1* context, const __nv_bfloat16* weight_b,
    const __nv_bfloat16* weight_a, const __nv_bfloat16* input, int32_t rows,
    __nv_bfloat16* output_b, __nv_bfloat16* output_a, void* stream) {
    const auto result = try_prefill_bf16_gdn_gates_local(
        weight_b, weight_a, input, rows, output_b, output_a, static_cast<cudaStream_t>(stream));
    return result ? static_cast<int32_t>(*result) : SGLANG_OPS_SM100_UNSUPPORTED;
}

int32_t submit_tensor_core_prefill_gdn_bf16(
    [[maybe_unused]] const SglangOpsSm100ContextV1* context, int32_t rows, const __nv_bfloat16* qkv,
    const __nv_bfloat16* z, const __nv_bfloat16* b, const __nv_bfloat16* a,
    const SglangOpsSm100TextGdnWeightsV1* weights, const SglangOpsSm100TextGdnStateV1* state,
    __nv_bfloat16* workspace, float2* gates, __nv_bfloat16* output, void* stream,
    void* chunk_scratch, uint64_t chunk_bytes,
    const SglangOpsSm100TextGdnPrefillCheckpointsV1* checkpoints) {
    return tensor_core_prefill_gdn(rows, qkv, z, b, a, *weights, *state, workspace, gates, output,
                                   static_cast<cudaStream_t>(stream), chunk_scratch, chunk_bytes,
                                   *checkpoints);
}

int32_t submit_tensor_core_prefill_gdn_fp8(
    [[maybe_unused]] const SglangOpsSm100ContextV1* context, int32_t rows, const __nv_bfloat16* qkv,
    const __nv_bfloat16* z, const __nv_bfloat16* b, const __nv_bfloat16* a,
    const SglangOpsSm100TextGdnWeightsV1* weights, const SglangOpsSm100TextGdnStateV1* state,
    __nv_bfloat16* workspace, float2* gates, const SglangOpsSm100TextFp8ActivationV1* output,
    void* stream, void* chunk_scratch, uint64_t chunk_bytes,
    const SglangOpsSm100TextGdnPrefillCheckpointsV1* checkpoints) {
    return tensor_core_prefill_gdn(rows, qkv, z, b, a, *weights, *state, workspace, gates, *output,
                                   static_cast<cudaStream_t>(stream), chunk_scratch, chunk_bytes,
                                   *checkpoints);
}

int32_t
submit_tensor_core_prefill_gdn_group([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                     const SglangOpsSm100GdnPrefillSegmentV1* segments,
                                     int32_t count, const SglangOpsSm100TextGdnWeightsV1* weights,
                                     void* stream) {
    const auto result =
        tensor_core_prefill_gdn_group(segments, count, *weights, static_cast<cudaStream_t>(stream));
    return result ? static_cast<int32_t>(*result) : SGLANG_OPS_SM100_UNSUPPORTED;
}

int32_t submit_tensor_core_prefill_rms_quantize(
    [[maybe_unused]] const SglangOpsSm100ContextV1* context, const __nv_bfloat16* branch,
    __nv_bfloat16* residual, const __nv_bfloat16* weight, int32_t width, int32_t rows,
    __nv_bfloat16* normalized, const SglangOpsSm100TextFp8ActivationV1* activation, void* stream,
    int32_t launch) {
    return tensor_core_prefill_rms_quantize(branch, residual, weight, width, rows, normalized,
                                            *activation, static_cast<cudaStream_t>(stream),
                                            static_cast<RmsQuantizeLaunch>(launch));
}

int32_t submit_try_prefill_rms_quantize_vector(
    [[maybe_unused]] const SglangOpsSm100ContextV1* context, const __nv_bfloat16* branch,
    __nv_bfloat16* residual, const __nv_bfloat16* weight, __nv_bfloat16* normalized,
    const SglangOpsSm100TextFp8ActivationV1* activation, void* stream) {
    const auto result = try_prefill_rms_quantize_vector(
        branch, residual, weight, normalized, *activation, static_cast<cudaStream_t>(stream));
    return result ? static_cast<int32_t>(*result) : SGLANG_OPS_SM100_UNSUPPORTED;
}

int32_t submit_aligned_prefill_peer_norm([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                         const SglangOpsSm100PrefillPeerNormRowV1* row) {
    return static_cast<int32_t>(aligned_prefill_peer_norm(*row));
}

int32_t submit_prefill_peer_rms_quantize([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                         const SglangOpsSm100PrefillPeerNormRowV1* row,
                                         const __nv_bfloat16* peer, void* stream) {
    return prefill_peer_rms_quantize(*row, peer, static_cast<cudaStream_t>(stream));
}

int32_t
submit_prefill_peer_rms_quantize_rows([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                      const SglangOpsSm100PrefillPeerNormRowV1* row,
                                      const __nv_bfloat16* peer, int32_t rank, int32_t rows,
                                      int32_t vector, int32_t launch, void* stream) {
    if (row == nullptr)
        return cudaErrorInvalidValue;
    return prefill_peer_rms_quantize_rows(*row, peer, rank, rows, vector != 0,
                                          static_cast<RmsQuantizeLaunch>(launch),
                                          static_cast<cudaStream_t>(stream));
}

int32_t submit_tensor_core_decode_rms_project(
    [[maybe_unused]] const SglangOpsSm100ContextV1* context, const __nv_bfloat16* branch,
    __nv_bfloat16* residual, const __nv_bfloat16* weight, int32_t width, int32_t rows,
    __nv_bfloat16* normalized, const SglangOpsSm100TextFp8ActivationV1* activation,
    const SglangOpsSm100TextFp8DecodeTargetV1* targets, int32_t count, void* stream) {
    return tensor_core_decode_rms_project(branch, residual, weight, width, rows, normalized,
                                          *activation, targets, count,
                                          static_cast<cudaStream_t>(stream));
}

int32_t submit_tensor_core_prefill_swiglu_quantize(
    [[maybe_unused]] const SglangOpsSm100ContextV1* context, const __nv_bfloat16* gate,
    const __nv_bfloat16* up, int32_t width, int32_t rows,
    const SglangOpsSm100TextFp8ActivationV1* activation, void* stream) {
    return tensor_core_prefill_swiglu_quantize(gate, up, width, rows, *activation,
                                               static_cast<cudaStream_t>(stream));
}

int32_t submit_mtp_seed_project_kv([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                   const SglangOpsSm100Fp8WeightV1* key,
                                   const SglangOpsSm100Fp8WeightV1* value,
                                   const SglangOpsSm100TextFp8ActivationViewV1* input, int32_t rows,
                                   __nv_bfloat16* keys, __nv_bfloat16* values, void* stream) {
    return mtp_seed_project_kv(*key, *value, *input, rows, keys, values,
                               static_cast<cudaStream_t>(stream));
}

int32_t submit_decode_fp8_project([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                  const SglangOpsSm100TextFp8ActivationViewV1* input,
                                  const SglangOpsSm100DecodeFp8ProjectionV1* projection,
                                  int32_t width, void* stream) {
    return decode_fp8_project(*input, *projection, width, static_cast<cudaStream_t>(stream));
}

int32_t submit_decode_fp8_qkv([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                              const SglangOpsSm100TextFp8ActivationViewV1* input,
                              const SglangOpsSm100DecodeFp8ProjectionV1* query,
                              const SglangOpsSm100DecodeFp8ProjectionV1* key,
                              const SglangOpsSm100DecodeFp8ProjectionV1* value, int32_t width,
                              void* stream) {
    return decode_fp8_qkv(*input, *query, *key, *value, width, static_cast<cudaStream_t>(stream));
}

int32_t submit_decode_fp8_gate_up([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                  const SglangOpsSm100TextFp8ActivationViewV1* input,
                                  const SglangOpsSm100DecodeFp8ProjectionV1* gate,
                                  const SglangOpsSm100DecodeFp8ProjectionV1* up, int32_t width,
                                  void* stream) {
    return decode_fp8_gate_up(*input, *gate, *up, width, static_cast<cudaStream_t>(stream));
}

}
}

namespace sglang::ops_sm100 {

SglangOpsSm100DecodeV1 compose_decode_table(const SglangOpsSm100AttentionDecodeV1& attention) {
    return {
        .struct_size = sizeof(SglangOpsSm100DecodeV1),
        .set_decode_position = sglang::decoder::submit_set_decode_position,
        .advance_decode_position = sglang::decoder::submit_advance_decode_position,
        .decode_bf16_gdn_gates = sglang::decoder::submit_decode_bf16_gdn_gates,
        .decode_bf16_gdn_gates_local = sglang::decoder::submit_decode_bf16_gdn_gates_local,
        .try_verify_bf16_gdn_gates = sglang::decoder::submit_try_verify_bf16_gdn_gates,
        .try_verify_bf16_gdn_gates_local = sglang::decoder::submit_try_verify_bf16_gdn_gates_local,
        .decode_bf16_lm_head = sglang::decoder::submit_decode_bf16_lm_head,
        .quantize_draft_head_int8 = sglang::decoder::submit_quantize_draft_head_int8,
        .decode_draft_head_int8 = sglang::decoder::submit_decode_draft_head_int8,
        .draft_argmax_wave = sglang::decoder::submit_draft_argmax_wave,
        .decode_draft_head_int8_batch = sglang::decoder::submit_decode_draft_head_int8_batch,
        .decode_bf16_lm_head_batch = sglang::decoder::submit_decode_bf16_lm_head_batch,
        .decode_quantize_fp8 = sglang::decoder::submit_decode_quantize_fp8,
        .verify_quantize_fp8 = sglang::decoder::submit_verify_quantize_fp8,
        .verify_quantize_partial_fp8 = sglang::decoder::submit_verify_quantize_partial_fp8,
        .verify_quantize_fp8_wide = sglang::decoder::submit_verify_quantize_fp8_wide,
        .verify_rms_quantize = sglang::decoder::submit_verify_rms_quantize,
        .verify_rms_quantize_partial = sglang::decoder::submit_verify_rms_quantize_partial,
        .verify_rms_quantize_wide = sglang::decoder::submit_verify_rms_quantize_wide,
        .try_prefill_bf16_gdn_gates = sglang::decoder::submit_try_prefill_bf16_gdn_gates,
        .try_prefill_bf16_gdn_gates_sm100 =
            sglang::decoder::submit_try_prefill_bf16_gdn_gates_sm100,
        .try_prefill_bf16_gdn_gates_local =
            sglang::decoder::submit_try_prefill_bf16_gdn_gates_local,
        .tensor_core_prefill_gdn_bf16 = sglang::decoder::submit_tensor_core_prefill_gdn_bf16,
        .tensor_core_prefill_gdn_fp8 = sglang::decoder::submit_tensor_core_prefill_gdn_fp8,
        .tensor_core_prefill_gdn_group = sglang::decoder::submit_tensor_core_prefill_gdn_group,
        .tensor_core_prefill_gqa = attention.tensor_core_prefill_gqa,
        .try_prefill_gqa_postgate_quantize = attention.try_prefill_gqa_postgate_quantize,
        .tensor_core_prefill_rms_quantize =
            sglang::decoder::submit_tensor_core_prefill_rms_quantize,
        .try_prefill_rms_quantize_vector = sglang::decoder::submit_try_prefill_rms_quantize_vector,
        .aligned_prefill_peer_norm = sglang::decoder::submit_aligned_prefill_peer_norm,
        .prefill_peer_rms_quantize = sglang::decoder::submit_prefill_peer_rms_quantize,
        .tensor_core_decode_rms_project = sglang::decoder::submit_tensor_core_decode_rms_project,
        .tensor_core_prefill_swiglu_quantize =
            sglang::decoder::submit_tensor_core_prefill_swiglu_quantize,
        .decode_gqa_preprocess = attention.decode_gqa_preprocess,
        .mrope_gqa_preprocess = attention.mrope_gqa_preprocess,
        .prefill_gqa_queries = attention.prefill_gqa_queries,
        .mrope_gqa_preprocess_keys = attention.mrope_gqa_preprocess_keys,
        .decode_kv_append_device_position = attention.decode_kv_append_device_position,
        .decode_gqa_attention = attention.decode_gqa_attention,
        .try_chunked_ordered_gqa = attention.try_chunked_ordered_gqa,
        .mtp_gqa_attention_batch = attention.mtp_gqa_attention_batch,
        .mtp_seed_project_kv = sglang::decoder::submit_mtp_seed_project_kv,
        .exact_decode_gqa_attention_host_position =
            attention.exact_decode_gqa_attention_host_position,
        .exact_decode_gqa_attention_device_position =
            attention.exact_decode_gqa_attention_device_position,
        .decode_kv_append_bound = attention.decode_kv_append_bound,
        .exact_decode_gqa_attention_bound_cache = attention.exact_decode_gqa_attention_bound_cache,
        .exact_decode_gqa_attention_bound = attention.exact_decode_gqa_attention_bound,
        .vector_decode_gqa_attention_host_position =
            attention.vector_decode_gqa_attention_host_position,
        .vector_decode_gqa_attention_bound = attention.vector_decode_gqa_attention_bound,
        .read_short_gqa_graph = attention.read_short_gqa_graph,
        .target_split_gqa_lane = attention.target_split_gqa_lane,
        .target_split_gqa_bound_lane = attention.target_split_gqa_bound_lane,
        .target_split_gqa_bound_batch = attention.target_split_gqa_bound_batch,
        .target_split_gqa_batch = attention.target_split_gqa_batch,
        .paged_decode_gqa_batch = attention.paged_decode_gqa_batch,
        .paged_decode_gqa_bound_batch = attention.paged_decode_gqa_bound_batch,
        .decode_fp8_project = sglang::decoder::submit_decode_fp8_project,
        .decode_fp8_qkv = sglang::decoder::submit_decode_fp8_qkv,
        .decode_fp8_gate_up = sglang::decoder::submit_decode_fp8_gate_up,
        .prefill_peer_rms_quantize_rows = sglang::decoder::submit_prefill_peer_rms_quantize_rows,
    };
}
}
