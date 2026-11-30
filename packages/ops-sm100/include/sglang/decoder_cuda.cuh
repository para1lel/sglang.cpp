#pragma once

#include "sglang/ops/sm100/decode_records.h"
#include "sglang/ops/text_types.h"
#include "sglang/text/gqa/geometry.cuh"
#include "sglang/text_attention.h"
#include "sglang/text_ops.h"

#include <array>
#include <optional>

namespace sglang::decoder {

cudaError_t decode_embedding(const __nv_bfloat16* weight, int vocabulary, int width,
                             const TextLogitCandidate* previous, __nv_bfloat16* output,
                             cudaStream_t stream);
cudaError_t set_decode_position(int* position, int value, cudaStream_t stream,
                                int* rotary = nullptr, int rotary_value = 0);
cudaError_t advance_decode_position(int* position, int* rotary, cudaStream_t stream);
cudaError_t decode_bf16_gdn_gates(const __nv_bfloat16* weight_b, const __nv_bfloat16* weight_a,
                                  const __nv_bfloat16* input, int rows, int width,
                                  __nv_bfloat16* output_b, __nv_bfloat16* output_a,
                                  cudaStream_t stream);
cudaError_t decode_bf16_gdn_gates_local(const __nv_bfloat16* weight_b,
                                        const __nv_bfloat16* weight_a, const __nv_bfloat16* input,
                                        int rows, int width, __nv_bfloat16* output_b,
                                        __nv_bfloat16* output_a, cudaStream_t stream);

std::optional<cudaError_t> try_verify_bf16_gdn_gates(const __nv_bfloat16* weight_b,
                                                     const __nv_bfloat16* weight_a,
                                                     const VerifyGdnGateRow* rows, int count,
                                                     cudaStream_t stream);
std::optional<cudaError_t> try_verify_bf16_gdn_gates_local(const __nv_bfloat16* weight_b,
                                                           const __nv_bfloat16* weight_a,
                                                           const VerifyGdnGateRow* rows, int count,
                                                           cudaStream_t stream);
cudaError_t decode_bf16_lm_head(const __nv_bfloat16* weight, const __nv_bfloat16* input, int rows,
                                int width, __nv_bfloat16* output, cudaStream_t stream);
cudaError_t quantize_draft_head_int8(const __nv_bfloat16* input, int rows, std::uint8_t* values,
                                     float* maxima, cudaStream_t stream);
cudaError_t decode_draft_head_int8(const std::uint8_t* weight, const float* weight_maxima,
                                   const __nv_bfloat16* input, std::uint8_t* input_values,
                                   float* input_maximum, __nv_bfloat16* output, cudaStream_t stream,
                                   int vocabulary_rows = sm100_vocabulary_rows);
using DraftInt8Projection = SglangOpsSm100DraftInt8ProjectionV1;

inline constexpr int draft_wave_rows = SGLANG_OPS_SM100_DRAFT_WAVE_ROWS_V1;
using DraftArgmaxRow = SglangOpsSm100DraftArgmaxRowV1;
using DraftArgmaxRows = SglangOpsSm100DraftArgmaxRowsV1;

cudaError_t draft_argmax_wave(DraftArgmaxRows rows, int count, int width, bool finite,
                              cudaStream_t stream);
cudaError_t decode_draft_head_int8_batch(const std::uint8_t* weight, const float* weight_maxima,
                                         const DraftInt8Projection* rows, int count,
                                         cudaStream_t stream,
                                         int vocabulary_rows = sm100_vocabulary_rows);
using DecodeHeadProjections = std::array<TextBf16Projection, SGLANG_OPS_SM100_DECODE_HEAD_ROWS_V1>;
cudaError_t decode_bf16_lm_head_batch(const __nv_bfloat16* weight, int rows, int width,
                                      const DecodeHeadProjections& projections,
                                      cudaStream_t stream);
cudaError_t decode_bf16_lm_head_batch_rows(const __nv_bfloat16* weight, int rows, int width,
                                           const TextBf16Projection* projections,
                                           cudaStream_t stream);
cudaError_t decode_quantize_fp8(const __nv_bfloat16* input, int width, TextFp8Activation output,
                                cudaStream_t stream);

using VerifyQuantizeRow = SglangOpsSm100VerifyQuantizeRowV1;
using VerifyRmsQuantizeRow = SglangOpsSm100VerifyRmsQuantizeRowV1;
inline constexpr int fused_verify_rows = SGLANG_OPS_SM100_FUSED_VERIFY_ROWS_V1;
using VerifyQuantizeRows = SglangOpsSm100VerifyQuantizeRowsV1;
using WideVerifyQuantizeRows = SglangOpsSm100WideVerifyQuantizeRowsV1;
using VerifyRmsQuantizeRows = SglangOpsSm100VerifyRmsQuantizeRowsV1;
using WideVerifyRmsQuantizeRows = SglangOpsSm100WideVerifyRmsQuantizeRowsV1;

cudaError_t verify_quantize_fp8(VerifyQuantizeRows rows, int width, cudaStream_t stream);
cudaError_t verify_quantize_partial_fp8(VerifyQuantizeRows rows, int count, int width,
                                        cudaStream_t stream);
cudaError_t verify_quantize_fp8_wide(WideVerifyQuantizeRows rows, int count, int width,
                                     cudaStream_t stream);
cudaError_t verify_rms_quantize(VerifyRmsQuantizeRows rows, const __nv_bfloat16* weight,
                                cudaStream_t stream);
cudaError_t verify_rms_quantize_partial(VerifyRmsQuantizeRows rows, int count,
                                        const __nv_bfloat16* weight, cudaStream_t stream);
cudaError_t verify_rms_quantize_wide(WideVerifyRmsQuantizeRows rows, int count,
                                     const __nv_bfloat16* weight, cudaStream_t stream);

std::optional<cudaError_t> try_prefill_bf16_gdn_gates(const __nv_bfloat16* weight_b,
                                                      const __nv_bfloat16* weight_a,
                                                      const __nv_bfloat16* input, int rows,
                                                      __nv_bfloat16* output_b,
                                                      __nv_bfloat16* output_a, cudaStream_t stream);

std::optional<cudaError_t>
try_prefill_bf16_gdn_gates_sm100(const __nv_bfloat16* weight_b, const __nv_bfloat16* weight_a,
                                 const __nv_bfloat16* input, int rows, __nv_bfloat16* output_b,
                                 __nv_bfloat16* output_a, void* scratch, std::size_t scratch_bytes,
                                 cudaStream_t stream);
std::optional<cudaError_t>
try_prefill_bf16_gdn_gates_local(const __nv_bfloat16* weight_b, const __nv_bfloat16* weight_a,
                                 const __nv_bfloat16* input, int rows, __nv_bfloat16* output_b,
                                 __nv_bfloat16* output_a, cudaStream_t stream);

cudaError_t
tensor_core_prefill_gdn(int rows, const __nv_bfloat16* qkv, const __nv_bfloat16* z,
                        const __nv_bfloat16* b, const __nv_bfloat16* a, TextGdnWeights weights,
                        TextGdnState state, __nv_bfloat16* workspace, float2* gates,
                        __nv_bfloat16* output, cudaStream_t stream, void* chunk_scratch = nullptr,
                        std::size_t chunk_bytes = 0,
                        TextGdnPrefillCheckpoints checkpoints = TextGdnPrefillCheckpoints{});

cudaError_t
tensor_core_prefill_gdn(int rows, const __nv_bfloat16* qkv, const __nv_bfloat16* z,
                        const __nv_bfloat16* b, const __nv_bfloat16* a, TextGdnWeights weights,
                        TextGdnState state, __nv_bfloat16* workspace, float2* gates,
                        TextFp8Activation output, cudaStream_t stream,
                        void* chunk_scratch = nullptr, std::size_t chunk_bytes = 0,
                        TextGdnPrefillCheckpoints checkpoints = TextGdnPrefillCheckpoints{});

inline constexpr int max_gdn_prefill_segments = 4;

std::optional<cudaError_t> tensor_core_prefill_gdn_group(const GdnPrefillSegment* input, int count,
                                                         TextGdnWeights weights,
                                                         cudaStream_t stream);

cudaError_t tensor_core_prefill_gqa(Mxfp8KvCache cache, Mxfp8PageTable pages, GqaPrefillRows rows,
                                    const __nv_bfloat16* queries, __nv_bfloat16* output,
                                    cudaStream_t stream, const int* device_position = nullptr);

std::optional<cudaError_t> try_prefill_gqa_postgate_quantize(int rows, const __nv_bfloat16* q_gate,
                                                             const __nv_bfloat16* attention,
                                                             TextFp8Activation activation,
                                                             cudaStream_t stream);

enum class RmsQuantizeLaunch : std::int32_t {
    ordinary = SGLANG_OPS_SM100_RMS_ORDINARY_V1,
    packed_gate_up = SGLANG_OPS_SM100_RMS_PACKED_GATE_UP_V1,
    prefetch_decode_weights = SGLANG_OPS_SM100_RMS_PREFETCH_DECODE_WEIGHTS_V1,
    full_group_prefill = SGLANG_OPS_SM100_RMS_FULL_GROUP_PREFILL_V1,
};

cudaError_t tensor_core_prefill_rms_quantize(
    const __nv_bfloat16* branch, __nv_bfloat16* residual, const __nv_bfloat16* weight, int width,
    int rows, __nv_bfloat16* normalized, TextFp8Activation activation, cudaStream_t stream,
    RmsQuantizeLaunch launch = RmsQuantizeLaunch::ordinary);
std::optional<cudaError_t>
try_prefill_rms_quantize_vector(const __nv_bfloat16* branch, __nv_bfloat16* residual,
                                const __nv_bfloat16* weight, __nv_bfloat16* normalized,
                                TextFp8Activation activation, cudaStream_t stream);
using PrefillPeerNormRow = SglangOpsSm100PrefillPeerNormRowV1;

bool aligned_prefill_peer_norm(const PrefillPeerNormRow& row);
cudaError_t prefill_peer_rms_quantize(PrefillPeerNormRow row, const __nv_bfloat16* peer,
                                      cudaStream_t stream);
bool supports_prefill_peer_rms_quantize_rows();
cudaError_t prefill_peer_rms_quantize_rows(PrefillPeerNormRow row, const __nv_bfloat16* peer,
                                           int rank, int rows, bool vector,
                                           RmsQuantizeLaunch launch, cudaStream_t stream);
cudaError_t tensor_core_decode_rms_project(const __nv_bfloat16* branch, __nv_bfloat16* residual,
                                           const __nv_bfloat16* weight, int width, int rows,
                                           __nv_bfloat16* normalized, TextFp8Activation activation,
                                           const TextFp8DecodeTarget* targets, int count,
                                           cudaStream_t stream);
cudaError_t tensor_core_prefill_swiglu_quantize(const __nv_bfloat16* gate, const __nv_bfloat16* up,
                                                int width, int rows, TextFp8Activation activation,
                                                cudaStream_t stream);

cudaError_t decode_gqa_preprocess(const int* position, const __nv_bfloat16* q_gate,
                                  const __nv_bfloat16* keys, const __nv_bfloat16* q_norm,
                                  const __nv_bfloat16* k_norm, __nv_bfloat16* rope_queries,
                                  __nv_bfloat16* rope_keys, cudaStream_t stream);
cudaError_t mrope_gqa_preprocess(const MropePosition* positions, int rows,
                                 const __nv_bfloat16* q_gate, const __nv_bfloat16* keys,
                                 const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm,
                                 __nv_bfloat16* rope_queries, __nv_bfloat16* rope_keys,
                                 cudaStream_t stream);
cudaError_t prefill_gqa_queries(int position, const MropePosition* positions, int rows,
                                const __nv_bfloat16* q_gate, const __nv_bfloat16* norm,
                                __nv_bfloat16* queries, cudaStream_t stream);
cudaError_t mrope_gqa_preprocess_keys(const MropePosition* positions, int rows,
                                      const __nv_bfloat16* keys, const __nv_bfloat16* k_norm,
                                      __nv_bfloat16* rope_keys, cudaStream_t stream);
cudaError_t decode_kv_append(Mxfp8KvCache cache, Mxfp8PageTable pages, const int* position,
                             const __nv_bfloat16* keys, const __nv_bfloat16* values,
                             cudaStream_t stream);
cudaError_t decode_gqa_attention(Mxfp8KvCache cache, Mxfp8PageTable pages, const int* position,
                                 const __nv_bfloat16* queries, __nv_bfloat16* output,
                                 cudaStream_t stream);

std::optional<cudaError_t> try_chunked_ordered_gqa(Mxfp8KvCache cache, Mxfp8PageTable pages,
                                                   int position, const __nv_bfloat16* queries,
                                                   __nv_bfloat16* output,
                                                   ExactGqaWorkspace workspace,
                                                   cudaStream_t stream);

using DraftAttentionRow = SglangOpsSm100DraftAttentionRowV1;

inline constexpr int draft_attention_batch_rows = 16;

cudaError_t mtp_gqa_attention_batch(const DraftAttentionRow* rows, int count, bool b200,
                                    cudaStream_t stream);

cudaError_t mtp_seed_project_kv(const Fp8Weight& key, const Fp8Weight& value,
                                TextFp8ActivationView input, int rows, __nv_bfloat16* keys,
                                __nv_bfloat16* values, cudaStream_t stream);

cudaError_t exact_decode_gqa_attention(Mxfp8KvCache cache, Mxfp8PageTable pages, int position,
                                       const __nv_bfloat16* queries, __nv_bfloat16* output,
                                       ExactGqaWorkspace workspace, cudaStream_t stream,
                                       std::size_t workspace_bytes = 0, bool prefill = false);
cudaError_t exact_decode_gqa_attention(Mxfp8KvCache cache, Mxfp8PageTable pages,
                                       const int* position, const __nv_bfloat16* queries,
                                       __nv_bfloat16* output, ExactGqaWorkspace workspace,
                                       cudaStream_t stream, std::size_t workspace_bytes = 0);
cudaError_t decode_kv_append(const Mxfp8KvCache* cache, const Mxfp8PageTable* pages,
                             const int* position, const __nv_bfloat16* keys,
                             const __nv_bfloat16* values, cudaStream_t stream);
cudaError_t exact_decode_gqa_attention(const Mxfp8KvCache* cache, const Mxfp8PageTable* pages,
                                       const int* position, const __nv_bfloat16* queries,
                                       __nv_bfloat16* output, ExactGqaWorkspace workspace,
                                       cudaStream_t stream);
cudaError_t exact_decode_gqa_attention(const Mxfp8KvCache* cache, const Mxfp8PageTable* pages,
                                       const int* position, const __nv_bfloat16* queries,
                                       __nv_bfloat16* output, const ExactGqaWorkspace* workspace,
                                       cudaStream_t stream, std::size_t workspace_bytes = 0);
cudaError_t vector_decode_gqa_attention(Mxfp8KvCache cache, Mxfp8PageTable pages, int position,
                                        const __nv_bfloat16* queries, __nv_bfloat16* output,
                                        ExactGqaWorkspace workspace, cudaStream_t stream);
cudaError_t vector_decode_gqa_attention(const Mxfp8KvCache* cache, const Mxfp8PageTable* pages,
                                        const int* position, const __nv_bfloat16* queries,
                                        __nv_bfloat16* output, const ExactGqaWorkspace* workspace,
                                        cudaStream_t stream);

inline constexpr int paged_decode_lanes = 4;
inline constexpr int paged_decode_partitions = 16;
inline constexpr int paged_decode_min_visible = 8192;
inline constexpr int paged_decode_max_visible = 16384;
inline constexpr std::size_t paged_decode_scratch_bytes =
    std::size_t{paged_decode_partitions} * mxfp8_query_heads * (mxfp8_head_dim + 4) * sizeof(float);

SGLANG_GQA_HOST_DEVICE bool paged_decode_position(int position);

inline constexpr int target_split_first_position = 2047;
inline constexpr int target_split_end_position = 4096;
inline constexpr int target_split_eager_max_rows = 4 * text_gdn_max_verify_rows;

cudaError_t read_short_gqa_graph(const PagedDecodeLane* reads, const int* indices, int rows,
                                 int query_heads, cudaStream_t stream);

SGLANG_GQA_HOST_DEVICE bool target_split_position(int position,
                                                  int end = target_split_end_position);

cudaError_t target_split_gqa(PagedDecodeLane lane, cudaStream_t stream,
                             int end = target_split_end_position);
cudaError_t target_split_gqa(BoundPagedDecodeLane lane, cudaStream_t stream,
                             int end = target_split_end_position);
cudaError_t target_split_gqa(const BoundPagedDecodeLane* lanes, int count, int end,
                             cudaStream_t stream);
cudaError_t target_split_gqa(const PagedDecodeLane* lanes, int count, int end, cudaStream_t stream);

cudaError_t paged_decode_gqa(const PagedDecodeLane* lanes, int count, cudaStream_t stream);
cudaError_t paged_decode_gqa(const BoundPagedDecodeLane* lanes, int count, cudaStream_t stream);

using DecodeFp8Projection = SglangOpsSm100DecodeFp8ProjectionV1;

cudaError_t decode_fp8_project(TextFp8ActivationView input, DecodeFp8Projection projection,
                               int width, cudaStream_t stream);
cudaError_t decode_fp8_qkv(TextFp8ActivationView input, DecodeFp8Projection query,
                           DecodeFp8Projection key, DecodeFp8Projection value, int width,
                           cudaStream_t stream);
cudaError_t decode_fp8_gate_up(TextFp8ActivationView input, DecodeFp8Projection gate,
                               DecodeFp8Projection up, int width, cudaStream_t stream);

}
