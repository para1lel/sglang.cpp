#include "sglang/ops_sm100_attention/detail/api/tables.h"

#include "sglang/mxfp8_gqa.h"
#include "sglang/text/gqa_decode_split.cuh"
#include "sglang/text/gqa/gqa_decode_long.cuh"

namespace sglang {
namespace {

int32_t submit_gqa_geometry_valid([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                  const SglangOpsSm100GqaGeometryV1* geometry) {
    return static_cast<int32_t>(gqa_geometry_valid(*geometry));
}

int32_t submit_gqa_geometry_matches([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                    const SglangOpsSm100GqaGeometryV1* geometry,
                                    const SglangOpsSm100Mxfp8KvCacheV1* cache) {
    return static_cast<int32_t>(gqa_geometry_matches(*geometry, *cache));
}

int32_t submit_gqa_head_pairs([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                              const SglangOpsSm100Mxfp8KvCacheV1* cache) {
    return gqa_head_pairs(*cache);
}

int32_t submit_mxfp8_kv_append([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                               const SglangOpsSm100Mxfp8KvCacheV1* cache,
                               const SglangOpsSm100Mxfp8PageTableV1* pages, int32_t first_position,
                               int32_t token_count, const void* keys, const void* values,
                               void* stream, const SglangOpsSm100GqaGeometryV1* geometry) {
    return mxfp8_kv_append(
        *cache, *pages, first_position, token_count, static_cast<const __nv_bfloat16*>(keys),
        static_cast<const __nv_bfloat16*>(values), static_cast<cudaStream_t>(stream), *geometry);
}

int32_t submit_mxfp8_gqa_attention([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                   const SglangOpsSm100Mxfp8KvCacheV1* cache,
                                   const SglangOpsSm100Mxfp8PageTableV1* pages,
                                   int32_t valid_tokens, int32_t first_query_position,
                                   int32_t query_count, const void* queries, void* output,
                                   void* stream, const SglangOpsSm100GqaGeometryV1* geometry) {
    return mxfp8_gqa_attention(*cache, *pages, valid_tokens, first_query_position, query_count,
                               static_cast<const __nv_bfloat16*>(queries),
                               static_cast<__nv_bfloat16*>(output),
                               static_cast<cudaStream_t>(stream), *geometry);
}

}
}

namespace sglang::decoder {
namespace {

int32_t submit_decode_gqa_preprocess([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                     const int32_t* position, const void* q_gate, const void* keys,
                                     const void* q_norm, const void* k_norm, void* rope_queries,
                                     void* rope_keys, void* stream,
                                     const SglangOpsSm100GqaGeometryV1* geometry) {
    return decode_gqa_preprocess(
        position, static_cast<const __nv_bfloat16*>(q_gate),
        static_cast<const __nv_bfloat16*>(keys), static_cast<const __nv_bfloat16*>(q_norm),
        static_cast<const __nv_bfloat16*>(k_norm), static_cast<__nv_bfloat16*>(rope_queries),
        static_cast<__nv_bfloat16*>(rope_keys), static_cast<cudaStream_t>(stream), *geometry);
}

int32_t submit_mrope_gqa_preprocess([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                    const SglangOpsSm100MropePositionV1* positions, int32_t rows,
                                    const void* q_gate, const void* keys, const void* q_norm,
                                    const void* k_norm, void* rope_queries, void* rope_keys,
                                    void* stream, const SglangOpsSm100GqaGeometryV1* geometry) {
    return mrope_gqa_preprocess(
        positions, rows, static_cast<const __nv_bfloat16*>(q_gate),
        static_cast<const __nv_bfloat16*>(keys), static_cast<const __nv_bfloat16*>(q_norm),
        static_cast<const __nv_bfloat16*>(k_norm), static_cast<__nv_bfloat16*>(rope_queries),
        static_cast<__nv_bfloat16*>(rope_keys), static_cast<cudaStream_t>(stream), *geometry);
}

int32_t submit_prefill_gqa_queries([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                   int32_t position, const SglangOpsSm100MropePositionV1* positions,
                                   int32_t rows, const void* q_gate, const void* norm,
                                   void* queries, void* stream,
                                   const SglangOpsSm100GqaGeometryV1* geometry) {
    return prefill_gqa_queries(position, positions, rows, static_cast<const __nv_bfloat16*>(q_gate),
                               static_cast<const __nv_bfloat16*>(norm),
                               static_cast<__nv_bfloat16*>(queries),
                               static_cast<cudaStream_t>(stream), *geometry);
}

int32_t submit_mrope_gqa_preprocess_keys([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                         const SglangOpsSm100MropePositionV1* positions,
                                         int32_t rows, const void* keys, const void* k_norm,
                                         void* rope_keys, void* stream,
                                         const SglangOpsSm100GqaGeometryV1* geometry) {
    return mrope_gqa_preprocess_keys(positions, rows, static_cast<const __nv_bfloat16*>(keys),
                                     static_cast<const __nv_bfloat16*>(k_norm),
                                     static_cast<__nv_bfloat16*>(rope_keys),
                                     static_cast<cudaStream_t>(stream), *geometry);
}

int32_t submit_try_prefill_gqa_postgate_quantize(
    [[maybe_unused]] const SglangOpsSm100ContextV1* context, int32_t rows, const void* q_gate,
    const void* attention, const SglangOpsSm100TextFp8ActivationV1* activation, void* stream,
    const SglangOpsSm100GqaGeometryV1* geometry) {
    const auto result =
        try_prefill_gqa_postgate_quantize(rows, static_cast<const __nv_bfloat16*>(q_gate),
                                          static_cast<const __nv_bfloat16*>(attention), *activation,
                                          static_cast<cudaStream_t>(stream), *geometry);
    return result ? static_cast<int32_t>(*result) : SGLANG_OPS_SM100_UNSUPPORTED;
}

int32_t submit_short_verify_supported([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                      const SglangOpsSm100PagedDecodeLaneV1* lanes, int32_t count) {
    return static_cast<int32_t>(short_verify_supported(lanes, count));
}

int32_t submit_short_verify_gqa([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                const SglangOpsSm100PagedDecodeLaneV1* lanes, int32_t count,
                                void* stream) {
    return short_verify_gqa(lanes, count, static_cast<cudaStream_t>(stream));
}

int32_t
submit_short_verify_gqa_shared_shared([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                      const SglangOpsSm100PagedDecodeLaneV1* lanes,
                                      const void* const* requests, int32_t count, void* stream) {
    return short_verify_gqa_shared(lanes, requests, count, static_cast<cudaStream_t>(stream));
}

int32_t
submit_short_verify_gqa_shared_gathered([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                        const SglangOpsSm100PagedDecodeLaneV1* device_lanes,
                                        const int32_t* indices, const void* const* requests,
                                        int32_t count, const SglangOpsSm100GqaGeometryV1* geometry,
                                        void* stream) {
    return short_verify_gqa_shared(device_lanes, indices, requests, count, *geometry,
                                   static_cast<cudaStream_t>(stream));
}

int32_t submit_text_gqa_preprocess([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                   int32_t first_position, int32_t token_count, const void* q_gate,
                                   const void* keys, const void* q_norm, const void* k_norm,
                                   void* rope_queries, void* rope_keys, void* stream,
                                   const SglangOpsSm100GqaGeometryV1* geometry) {
    return text_gqa_preprocess(
        first_position, token_count, static_cast<const __nv_bfloat16*>(q_gate),
        static_cast<const __nv_bfloat16*>(keys), static_cast<const __nv_bfloat16*>(q_norm),
        static_cast<const __nv_bfloat16*>(k_norm), static_cast<__nv_bfloat16*>(rope_queries),
        static_cast<__nv_bfloat16*>(rope_keys), static_cast<cudaStream_t>(stream), *geometry);
}

int32_t submit_text_gqa_preprocess_keys([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                        int32_t first_position, int32_t token_count,
                                        const void* keys, const void* k_norm, void* rope_keys,
                                        void* stream, const SglangOpsSm100GqaGeometryV1* geometry) {
    return text_gqa_preprocess_keys(
        first_position, token_count, static_cast<const __nv_bfloat16*>(keys),
        static_cast<const __nv_bfloat16*>(k_norm), static_cast<__nv_bfloat16*>(rope_keys),
        static_cast<cudaStream_t>(stream), *geometry);
}

int32_t submit_text_gqa_postgate([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                 int32_t token_count, const void* q_gate, const void* attention,
                                 void* output, void* stream,
                                 const SglangOpsSm100GqaGeometryV1* geometry) {
    return text_gqa_postgate(token_count, static_cast<const __nv_bfloat16*>(q_gate),
                             static_cast<const __nv_bfloat16*>(attention),
                             static_cast<__nv_bfloat16*>(output), static_cast<cudaStream_t>(stream),
                             *geometry);
}

int32_t submit_tensor_core_multirow_prefill_gqa(
    [[maybe_unused]] const SglangOpsSm100ContextV1* context,
    const SglangOpsSm100Mxfp8KvCacheV1* cache, const SglangOpsSm100Mxfp8PageTableV1* pages,
    int32_t position, int32_t rows, const void* queries, void* output, void* stream,
    const SglangOpsSm100GqaGeometryV1* geometry) {
    return tensor_core_multirow_prefill_gqa(
        *cache, *pages, position, rows, static_cast<const __nv_bfloat16*>(queries),
        static_cast<__nv_bfloat16*>(output), static_cast<cudaStream_t>(stream), *geometry);
}

int32_t submit_mtp_gqa_attention([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                 const SglangOpsSm100Mxfp8KvCacheV1* cache,
                                 const SglangOpsSm100Mxfp8PageTableV1* pages, int32_t position,
                                 const void* queries, void* output,
                                 const SglangOpsSm100ExactGqaWorkspaceV1* workspace, void* stream,
                                 const SglangOpsSm100GqaGeometryV1* geometry) {
    return mtp_gqa_attention(*cache, *pages, position, static_cast<const __nv_bfloat16*>(queries),
                             static_cast<__nv_bfloat16*>(output), *workspace,
                             static_cast<cudaStream_t>(stream), *geometry);
}

int32_t submit_target_split_gqa_graph([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                      const SglangOpsSm100BoundPagedDecodeLaneV1* lanes,
                                      int32_t count, int32_t variant, int32_t kv_heads,
                                      void* stream) {
    return target_split_gqa_graph(lanes, count, static_cast<gqa_decode::SplitVariant>(variant),
                                  kv_heads, static_cast<cudaStream_t>(stream));
}

}
}

namespace sglang::gqa_decode {
namespace {

int32_t submit_supports_eager_wide_split([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                         int32_t position) {
    return static_cast<int32_t>(supports_eager_wide_split(position));
}

int32_t submit_valid_buffers([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                             const SglangOpsSm100PagedDecodeBuffersV1* buffers) {
    return static_cast<int32_t>(valid_buffers(*buffers));
}

int32_t submit_split_variant([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                             const SglangOpsSm100PagedDecodeLaneV1* lanes, int32_t count,
                             int32_t end, int32_t allow_reuse) {
    return static_cast<int32_t>(split_variant(lanes, count, end, allow_reuse != 0));
}

int32_t submit_long_decode_status([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                  int32_t status) {
    return long_decode_status(static_cast<cudaError_t>(status));
}

int32_t submit_launch_long_decode_eager([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                        SglangOpsSm100LongGqaBatchV1* batch, int32_t requests,
                                        void* stream) {
    const auto result = launch_long_decode(*batch, requests, static_cast<cudaStream_t>(stream));
    return result ? static_cast<int32_t>(*result) : SGLANG_OPS_SM100_UNSUPPORTED;
}

SglangOpsSm100LongDecodeShapeV1
submit_long_decode_shape([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                         const SglangOpsSm100LongGqaBatchV1* batch, int32_t requests) {
    return {long_decode_shape(*batch, requests).splits};
}

int32_t submit_prepare_long_decode_binding([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                           SglangOpsSm100LongGqaGraphBindingV1* binding) {
    const auto result = prepare_long_decode_binding(*binding);
    return result ? static_cast<int32_t>(*result) : SGLANG_OPS_SM100_UNSUPPORTED;
}

int32_t submit_launch_long_decode_bound([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                        SglangOpsSm100BoundLongGqaBatchV1* batch, int32_t requests,
                                        int32_t kv_heads, SglangOpsSm100LongDecodeShapeV1 shape,
                                        void* stream) {
    const auto result = launch_long_decode(*batch, requests, kv_heads, {shape.splits},
                                           static_cast<cudaStream_t>(stream));
    return result ? static_cast<int32_t>(*result) : SGLANG_OPS_SM100_UNSUPPORTED;
}

int32_t submit_combine_long_decode_eager([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                         const SglangOpsSm100LongGqaBatchV1* batch,
                                         int32_t requests, int32_t splits, void* stream) {
    return combine_long_decode(*batch, requests, splits, static_cast<cudaStream_t>(stream));
}

int32_t submit_combine_long_decode_bound([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                         const SglangOpsSm100BoundLongGqaBatchV1* batch,
                                         int32_t requests, int32_t kv_heads, int32_t splits,
                                         void* stream) {
    return combine_long_decode(*batch, requests, kv_heads, splits,
                               static_cast<cudaStream_t>(stream));
}

}
}

namespace sglang::ops_sm100_attention {

constinit const SglangOpsSm100GqaV1 gqa_table{
    .struct_size = sizeof(SglangOpsSm100GqaV1),
    .gqa_geometry_valid = sglang::submit_gqa_geometry_valid,
    .gqa_geometry_matches = sglang::submit_gqa_geometry_matches,
    .gqa_head_pairs = sglang::submit_gqa_head_pairs,
    .mxfp8_kv_append = sglang::submit_mxfp8_kv_append,
    .mxfp8_gqa_attention = sglang::submit_mxfp8_gqa_attention,
    .decode_gqa_preprocess = sglang::decoder::submit_decode_gqa_preprocess,
    .mrope_gqa_preprocess = sglang::decoder::submit_mrope_gqa_preprocess,
    .prefill_gqa_queries = sglang::decoder::submit_prefill_gqa_queries,
    .mrope_gqa_preprocess_keys = sglang::decoder::submit_mrope_gqa_preprocess_keys,
    .try_prefill_gqa_postgate_quantize = sglang::decoder::submit_try_prefill_gqa_postgate_quantize,
    .short_verify_supported = sglang::decoder::submit_short_verify_supported,
    .short_verify_gqa = sglang::decoder::submit_short_verify_gqa,
    .short_verify_gqa_shared_shared = sglang::decoder::submit_short_verify_gqa_shared_shared,
    .short_verify_gqa_shared_gathered = sglang::decoder::submit_short_verify_gqa_shared_gathered,
    .text_gqa_preprocess = sglang::decoder::submit_text_gqa_preprocess,
    .text_gqa_preprocess_keys = sglang::decoder::submit_text_gqa_preprocess_keys,
    .text_gqa_postgate = sglang::decoder::submit_text_gqa_postgate,
    .tensor_core_multirow_prefill_gqa = sglang::decoder::submit_tensor_core_multirow_prefill_gqa,
    .mtp_gqa_attention = sglang::decoder::submit_mtp_gqa_attention,
    .supports_eager_wide_split = sglang::gqa_decode::submit_supports_eager_wide_split,
    .valid_buffers = sglang::gqa_decode::submit_valid_buffers,
    .split_variant = sglang::gqa_decode::submit_split_variant,
    .long_decode_status = sglang::gqa_decode::submit_long_decode_status,
    .launch_long_decode_eager = sglang::gqa_decode::submit_launch_long_decode_eager,
    .long_decode_shape = sglang::gqa_decode::submit_long_decode_shape,
    .prepare_long_decode_binding = sglang::gqa_decode::submit_prepare_long_decode_binding,
    .launch_long_decode_bound = sglang::gqa_decode::submit_launch_long_decode_bound,
    .combine_long_decode_eager = sglang::gqa_decode::submit_combine_long_decode_eager,
    .combine_long_decode_bound = sglang::gqa_decode::submit_combine_long_decode_bound,
    .target_split_gqa_graph = sglang::decoder::submit_target_split_gqa_graph,
};

}
