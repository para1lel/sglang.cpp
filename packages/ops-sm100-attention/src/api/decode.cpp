#include "sglang/ops_sm100_attention/detail/api/tables.h"

#include "sglang/decoder_cuda.cuh"

namespace sglang::decoder {
namespace {

int32_t submit_tensor_core_prefill_gqa([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                       const SglangOpsSm100Mxfp8KvCacheV1* cache,
                                       const SglangOpsSm100Mxfp8PageTableV1* pages,
                                       const SglangOpsSm100GqaPrefillRowsV1* rows,
                                       const __nv_bfloat16* queries, __nv_bfloat16* output,
                                       void* stream, const int32_t* device_position) {
    return tensor_core_prefill_gqa(*cache, *pages, *rows, queries, output,
                                   static_cast<cudaStream_t>(stream), device_position);
}

int32_t submit_try_prefill_gqa_postgate_quantize(
    [[maybe_unused]] const SglangOpsSm100ContextV1* context, int32_t rows,
    const __nv_bfloat16* q_gate, const __nv_bfloat16* attention,
    const SglangOpsSm100TextFp8ActivationV1* activation, void* stream) {
    const auto result = try_prefill_gqa_postgate_quantize(rows, q_gate, attention, *activation,
                                                          static_cast<cudaStream_t>(stream));
    return result ? static_cast<int32_t>(*result) : SGLANG_OPS_SM100_UNSUPPORTED;
}

int32_t submit_decode_gqa_preprocess([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                     const int32_t* position, const __nv_bfloat16* q_gate,
                                     const __nv_bfloat16* keys, const __nv_bfloat16* q_norm,
                                     const __nv_bfloat16* k_norm, __nv_bfloat16* rope_queries,
                                     __nv_bfloat16* rope_keys, void* stream) {
    return decode_gqa_preprocess(position, q_gate, keys, q_norm, k_norm, rope_queries, rope_keys,
                                 static_cast<cudaStream_t>(stream));
}

int32_t submit_mrope_gqa_preprocess([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                    const SglangOpsSm100MropePositionV1* positions, int32_t rows,
                                    const __nv_bfloat16* q_gate, const __nv_bfloat16* keys,
                                    const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm,
                                    __nv_bfloat16* rope_queries, __nv_bfloat16* rope_keys,
                                    void* stream) {
    return mrope_gqa_preprocess(positions, rows, q_gate, keys, q_norm, k_norm, rope_queries,
                                rope_keys, static_cast<cudaStream_t>(stream));
}

int32_t submit_prefill_gqa_queries([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                   int32_t position, const SglangOpsSm100MropePositionV1* positions,
                                   int32_t rows, const __nv_bfloat16* q_gate,
                                   const __nv_bfloat16* norm, __nv_bfloat16* queries,
                                   void* stream) {
    return prefill_gqa_queries(position, positions, rows, q_gate, norm, queries,
                               static_cast<cudaStream_t>(stream));
}

int32_t submit_mrope_gqa_preprocess_keys([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                         const SglangOpsSm100MropePositionV1* positions,
                                         int32_t rows, const __nv_bfloat16* keys,
                                         const __nv_bfloat16* k_norm, __nv_bfloat16* rope_keys,
                                         void* stream) {
    return mrope_gqa_preprocess_keys(positions, rows, keys, k_norm, rope_keys,
                                     static_cast<cudaStream_t>(stream));
}

int32_t submit_decode_kv_append_device_position(
    [[maybe_unused]] const SglangOpsSm100ContextV1* context,
    const SglangOpsSm100Mxfp8KvCacheV1* cache, const SglangOpsSm100Mxfp8PageTableV1* pages,
    const int32_t* position, const __nv_bfloat16* keys, const __nv_bfloat16* values, void* stream) {
    return decode_kv_append(*cache, *pages, position, keys, values,
                            static_cast<cudaStream_t>(stream));
}

int32_t submit_decode_gqa_attention([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                    const SglangOpsSm100Mxfp8KvCacheV1* cache,
                                    const SglangOpsSm100Mxfp8PageTableV1* pages,
                                    const int32_t* position, const __nv_bfloat16* queries,
                                    __nv_bfloat16* output, void* stream) {
    return decode_gqa_attention(*cache, *pages, position, queries, output,
                                static_cast<cudaStream_t>(stream));
}

int32_t submit_try_chunked_ordered_gqa([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                       const SglangOpsSm100Mxfp8KvCacheV1* cache,
                                       const SglangOpsSm100Mxfp8PageTableV1* pages,
                                       int32_t position, const __nv_bfloat16* queries,
                                       __nv_bfloat16* output,
                                       const SglangOpsSm100ExactGqaWorkspaceV1* workspace,
                                       void* stream) {
    const auto result = try_chunked_ordered_gqa(*cache, *pages, position, queries, output,
                                                *workspace, static_cast<cudaStream_t>(stream));
    return result ? static_cast<int32_t>(*result) : SGLANG_OPS_SM100_UNSUPPORTED;
}

int32_t submit_mtp_gqa_attention_batch([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                       const SglangOpsSm100DraftAttentionRowV1* rows, int32_t count,
                                       int32_t b200, void* stream) {
    return mtp_gqa_attention_batch(rows, count, b200 != 0, static_cast<cudaStream_t>(stream));
}

int32_t submit_exact_decode_gqa_attention_host_position(
    [[maybe_unused]] const SglangOpsSm100ContextV1* context,
    const SglangOpsSm100Mxfp8KvCacheV1* cache, const SglangOpsSm100Mxfp8PageTableV1* pages,
    int32_t position, const __nv_bfloat16* queries, __nv_bfloat16* output,
    const SglangOpsSm100ExactGqaWorkspaceV1* workspace, void* stream, uint64_t workspace_bytes,
    int32_t prefill) {
    return exact_decode_gqa_attention(*cache, *pages, position, queries, output, *workspace,
                                      static_cast<cudaStream_t>(stream), workspace_bytes,
                                      prefill != 0);
}

int32_t submit_exact_decode_gqa_attention_device_position(
    [[maybe_unused]] const SglangOpsSm100ContextV1* context,
    const SglangOpsSm100Mxfp8KvCacheV1* cache, const SglangOpsSm100Mxfp8PageTableV1* pages,
    const int32_t* position, const __nv_bfloat16* queries, __nv_bfloat16* output,
    const SglangOpsSm100ExactGqaWorkspaceV1* workspace, void* stream, uint64_t workspace_bytes) {
    return exact_decode_gqa_attention(*cache, *pages, position, queries, output, *workspace,
                                      static_cast<cudaStream_t>(stream), workspace_bytes);
}

int32_t submit_decode_kv_append_bound([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                      const SglangOpsSm100Mxfp8KvCacheV1* cache,
                                      const SglangOpsSm100Mxfp8PageTableV1* pages,
                                      const int32_t* position, const __nv_bfloat16* keys,
                                      const __nv_bfloat16* values, void* stream) {
    return decode_kv_append(cache, pages, position, keys, values,
                            static_cast<cudaStream_t>(stream));
}

int32_t submit_exact_decode_gqa_attention_bound_cache(
    [[maybe_unused]] const SglangOpsSm100ContextV1* context,
    const SglangOpsSm100Mxfp8KvCacheV1* cache, const SglangOpsSm100Mxfp8PageTableV1* pages,
    const int32_t* position, const __nv_bfloat16* queries, __nv_bfloat16* output,
    const SglangOpsSm100ExactGqaWorkspaceV1* workspace, void* stream) {
    return exact_decode_gqa_attention(cache, pages, position, queries, output, *workspace,
                                      static_cast<cudaStream_t>(stream));
}

int32_t submit_exact_decode_gqa_attention_bound(
    [[maybe_unused]] const SglangOpsSm100ContextV1* context,
    const SglangOpsSm100Mxfp8KvCacheV1* cache, const SglangOpsSm100Mxfp8PageTableV1* pages,
    const int32_t* position, const __nv_bfloat16* queries, __nv_bfloat16* output,
    const SglangOpsSm100ExactGqaWorkspaceV1* workspace, void* stream, uint64_t workspace_bytes) {
    return exact_decode_gqa_attention(cache, pages, position, queries, output, workspace,
                                      static_cast<cudaStream_t>(stream), workspace_bytes);
}

int32_t submit_vector_decode_gqa_attention_host_position(
    [[maybe_unused]] const SglangOpsSm100ContextV1* context,
    const SglangOpsSm100Mxfp8KvCacheV1* cache, const SglangOpsSm100Mxfp8PageTableV1* pages,
    int32_t position, const __nv_bfloat16* queries, __nv_bfloat16* output,
    const SglangOpsSm100ExactGqaWorkspaceV1* workspace, void* stream) {
    return vector_decode_gqa_attention(*cache, *pages, position, queries, output, *workspace,
                                       static_cast<cudaStream_t>(stream));
}

int32_t submit_vector_decode_gqa_attention_bound(
    [[maybe_unused]] const SglangOpsSm100ContextV1* context,
    const SglangOpsSm100Mxfp8KvCacheV1* cache, const SglangOpsSm100Mxfp8PageTableV1* pages,
    const int32_t* position, const __nv_bfloat16* queries, __nv_bfloat16* output,
    const SglangOpsSm100ExactGqaWorkspaceV1* workspace, void* stream) {
    return vector_decode_gqa_attention(cache, pages, position, queries, output, workspace,
                                       static_cast<cudaStream_t>(stream));
}

int32_t submit_read_short_gqa_graph([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                    const SglangOpsSm100PagedDecodeLaneV1* reads,
                                    const int32_t* indices, int32_t rows, int32_t query_heads,
                                    void* stream) {
    return read_short_gqa_graph(reads, indices, rows, query_heads,
                                static_cast<cudaStream_t>(stream));
}

int32_t submit_target_split_gqa_lane([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                     const SglangOpsSm100PagedDecodeLaneV1* lane, void* stream,
                                     int32_t end) {
    return target_split_gqa(*lane, static_cast<cudaStream_t>(stream), end);
}

int32_t submit_target_split_gqa_bound_lane([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                           const SglangOpsSm100BoundPagedDecodeLaneV1* lane,
                                           void* stream, int32_t end) {
    return target_split_gqa(*lane, static_cast<cudaStream_t>(stream), end);
}

int32_t submit_target_split_gqa_bound_batch([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                            const SglangOpsSm100BoundPagedDecodeLaneV1* lanes,
                                            int32_t count, int32_t end, void* stream) {
    return target_split_gqa(lanes, count, end, static_cast<cudaStream_t>(stream));
}

int32_t submit_target_split_gqa_batch([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                      const SglangOpsSm100PagedDecodeLaneV1* lanes, int32_t count,
                                      int32_t end, void* stream) {
    return target_split_gqa(lanes, count, end, static_cast<cudaStream_t>(stream));
}

int32_t submit_paged_decode_gqa_batch([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                      const SglangOpsSm100PagedDecodeLaneV1* lanes, int32_t count,
                                      void* stream) {
    return paged_decode_gqa(lanes, count, static_cast<cudaStream_t>(stream));
}

int32_t submit_paged_decode_gqa_bound_batch([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                            const SglangOpsSm100BoundPagedDecodeLaneV1* lanes,
                                            int32_t count, void* stream) {
    return paged_decode_gqa(lanes, count, static_cast<cudaStream_t>(stream));
}

}
}

namespace sglang::ops_sm100_attention {

constinit const SglangOpsSm100AttentionDecodeV1 decode_table{
    .struct_size = sizeof(SglangOpsSm100AttentionDecodeV1),
    .tensor_core_prefill_gqa = sglang::decoder::submit_tensor_core_prefill_gqa,
    .try_prefill_gqa_postgate_quantize = sglang::decoder::submit_try_prefill_gqa_postgate_quantize,
    .decode_gqa_preprocess = sglang::decoder::submit_decode_gqa_preprocess,
    .mrope_gqa_preprocess = sglang::decoder::submit_mrope_gqa_preprocess,
    .prefill_gqa_queries = sglang::decoder::submit_prefill_gqa_queries,
    .mrope_gqa_preprocess_keys = sglang::decoder::submit_mrope_gqa_preprocess_keys,
    .decode_kv_append_device_position = sglang::decoder::submit_decode_kv_append_device_position,
    .decode_gqa_attention = sglang::decoder::submit_decode_gqa_attention,
    .try_chunked_ordered_gqa = sglang::decoder::submit_try_chunked_ordered_gqa,
    .mtp_gqa_attention_batch = sglang::decoder::submit_mtp_gqa_attention_batch,
    .exact_decode_gqa_attention_host_position =
        sglang::decoder::submit_exact_decode_gqa_attention_host_position,
    .exact_decode_gqa_attention_device_position =
        sglang::decoder::submit_exact_decode_gqa_attention_device_position,
    .decode_kv_append_bound = sglang::decoder::submit_decode_kv_append_bound,
    .exact_decode_gqa_attention_bound_cache =
        sglang::decoder::submit_exact_decode_gqa_attention_bound_cache,
    .exact_decode_gqa_attention_bound = sglang::decoder::submit_exact_decode_gqa_attention_bound,
    .vector_decode_gqa_attention_host_position =
        sglang::decoder::submit_vector_decode_gqa_attention_host_position,
    .vector_decode_gqa_attention_bound = sglang::decoder::submit_vector_decode_gqa_attention_bound,
    .read_short_gqa_graph = sglang::decoder::submit_read_short_gqa_graph,
    .target_split_gqa_lane = sglang::decoder::submit_target_split_gqa_lane,
    .target_split_gqa_bound_lane = sglang::decoder::submit_target_split_gqa_bound_lane,
    .target_split_gqa_bound_batch = sglang::decoder::submit_target_split_gqa_bound_batch,
    .target_split_gqa_batch = sglang::decoder::submit_target_split_gqa_batch,
    .paged_decode_gqa_batch = sglang::decoder::submit_paged_decode_gqa_batch,
    .paged_decode_gqa_bound_batch = sglang::decoder::submit_paged_decode_gqa_bound_batch,
};

}
