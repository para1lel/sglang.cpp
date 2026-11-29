#include "sglang/ops_sm100_attention/detail/api/tables.h"

#include "sglang/ops/verify_launch.h"

namespace sglang::decoder {
namespace {

int32_t submit_cache_covers([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                            const SglangOpsSm100Mxfp8KvCacheV1* cache,
                            const SglangOpsSm100Mxfp8PageTableV1* pages, int64_t token_count) {
    return static_cast<int32_t>(cache_covers(*cache, *pages, token_count));
}

int32_t submit_gqa_verify_preprocess_eager([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                           const SglangOpsSm100GqaVerifyPreprocessEagerV1* batch,
                                           int32_t count, const void* q_norm, const void* k_norm,
                                           void* stream,
                                           const SglangOpsSm100GqaGeometryV1* geometry) {
    return gqa_verify_preprocess(*batch, count, static_cast<const Bf16*>(q_norm),
                                 static_cast<const Bf16*>(k_norm),
                                 static_cast<cudaStream_t>(stream), *geometry);
}

int32_t submit_gqa_verify_preprocess_graph([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                           const SglangOpsSm100GqaVerifyPreprocessGraphV1* batch,
                                           int32_t count, const void* q_norm, const void* k_norm,
                                           void* stream,
                                           const SglangOpsSm100GqaGeometryV1* geometry) {
    return gqa_verify_preprocess(*batch, count, static_cast<const Bf16*>(q_norm),
                                 static_cast<const Bf16*>(k_norm),
                                 static_cast<cudaStream_t>(stream), *geometry);
}

int32_t submit_gqa_verify_append_eager([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                       const SglangOpsSm100GqaVerifyAppendEagerV1* batch,
                                       int32_t count, void* stream) {
    return gqa_verify_append(*batch, count, static_cast<cudaStream_t>(stream));
}

int32_t submit_gqa_verify_append_graph([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                       const SglangOpsSm100GqaVerifyAppendGraphV1* batch,
                                       int32_t count, void* stream) {
    return gqa_verify_append(*batch, count, static_cast<cudaStream_t>(stream));
}

int32_t submit_gqa_verify_postgate_eager([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                         const SglangOpsSm100GqaVerifyGateEagerV1* batch,
                                         int32_t count, void* stream,
                                         const SglangOpsSm100GqaGeometryV1* geometry) {
    return gqa_verify_postgate(*batch, count, static_cast<cudaStream_t>(stream), *geometry);
}

int32_t submit_gqa_verify_postgate_graph([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                         const SglangOpsSm100GqaVerifyGateGraphV1* batch,
                                         int32_t count, void* stream,
                                         const SglangOpsSm100GqaGeometryV1* geometry) {
    return gqa_verify_postgate(*batch, count, static_cast<cudaStream_t>(stream), *geometry);
}

int32_t submit_gqa_verify_preprocess_bound([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                           const SglangOpsSm100GqaVerifyPreprocessGraphV1* batch,
                                           int32_t rows, const int32_t* rotary,
                                           const SglangOpsSm100GqaGeometryV1* geometry,
                                           const void* q_norm, const void* k_norm, void* stream) {
    return gqa_verify_preprocess_bound(
        *batch, rows, rotary, *geometry, static_cast<const Bf16*>(q_norm),
        static_cast<const Bf16*>(k_norm), static_cast<cudaStream_t>(stream));
}

int32_t submit_gqa_verify_append_bound([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                       const SglangOpsSm100GqaVerifyAppendGraphV1* batch,
                                       const SglangOpsSm100PagedDecodeLaneV1* reads, int32_t rows,
                                       int32_t kv_heads, void* stream) {
    return gqa_verify_append_bound(*batch, reads, rows, kv_heads,
                                   static_cast<cudaStream_t>(stream));
}

int32_t submit_draft_verify_preprocess_keys([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                            const SglangOpsSm100GqaVerifyPreprocessEagerV1* batch,
                                            int32_t count, const void* k_norm, void* stream,
                                            const SglangOpsSm100GqaGeometryV1* geometry) {
    return draft_verify_preprocess_keys(*batch, count, static_cast<const Bf16*>(k_norm),
                                        static_cast<cudaStream_t>(stream), *geometry);
}

int32_t submit_target_short_split_gqa([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                      const SglangOpsSm100PagedDecodeLaneV1* lanes, int32_t count,
                                      void* stream) {
    return target_short_split_gqa(lanes, count, static_cast<cudaStream_t>(stream));
}

int32_t submit_target_short_split_gqa_bound([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                            const SglangOpsSm100BoundPagedDecodeLaneV1* lanes,
                                            int32_t count, int32_t kv_heads, void* stream) {
    return target_short_split_gqa(lanes, count, kv_heads, static_cast<cudaStream_t>(stream));
}

}
}

namespace sglang::ops_sm100_attention {

constinit const SglangOpsSm100AttentionVerifyV1 verify_table{
    .struct_size = sizeof(SglangOpsSm100AttentionVerifyV1),
    .cache_covers = sglang::decoder::submit_cache_covers,
    .gqa_verify_preprocess_eager = sglang::decoder::submit_gqa_verify_preprocess_eager,
    .gqa_verify_preprocess_graph = sglang::decoder::submit_gqa_verify_preprocess_graph,
    .gqa_verify_append_eager = sglang::decoder::submit_gqa_verify_append_eager,
    .gqa_verify_append_graph = sglang::decoder::submit_gqa_verify_append_graph,
    .gqa_verify_postgate_eager = sglang::decoder::submit_gqa_verify_postgate_eager,
    .gqa_verify_postgate_graph = sglang::decoder::submit_gqa_verify_postgate_graph,
    .gqa_verify_preprocess_bound = sglang::decoder::submit_gqa_verify_preprocess_bound,
    .gqa_verify_append_bound = sglang::decoder::submit_gqa_verify_append_bound,
    .draft_verify_preprocess_keys = sglang::decoder::submit_draft_verify_preprocess_keys,
    .target_short_split_gqa = sglang::decoder::submit_target_short_split_gqa,
    .target_short_split_gqa_bound = sglang::decoder::submit_target_short_split_gqa_bound,
};

}
