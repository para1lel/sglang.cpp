#include "sglang/ops_sm100/detail/client/binding.h"

#include "sglang/mxfp8_gqa.h"
#include "sglang/text/gqa_decode_split.cuh"
#include "sglang/text/gqa/gqa_decode_long.cuh"

#include <exception>

namespace sglang {

bool gqa_geometry_valid(GqaGeometry geometry) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        std::terminate();
    }
    return api->gqa->gqa_geometry_valid(ops_sm100::context(), &geometry) != 0;
}

bool gqa_geometry_matches(GqaGeometry geometry, const Mxfp8KvCache& cache) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        std::terminate();
    }
    return api->gqa->gqa_geometry_matches(ops_sm100::context(), &geometry, &cache) != 0;
}

int gqa_head_pairs(const Mxfp8KvCache& cache) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        std::terminate();
    }
    return api->gqa->gqa_head_pairs(ops_sm100::context(), &cache);
}

cudaError_t mxfp8_kv_append(Mxfp8KvCache cache, Mxfp8PageTable pages, int first_position,
                            int token_count, const __nv_bfloat16* keys, const __nv_bfloat16* values,
                            cudaStream_t stream, GqaGeometry geometry) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->gqa->mxfp8_kv_append(ops_sm100::context(), &cache, &pages,
                                                              first_position, token_count, keys,
                                                              values, stream, &geometry));
}

cudaError_t mxfp8_gqa_attention(Mxfp8KvCache cache, Mxfp8PageTable pages, int valid_tokens,
                                int first_query_position, int query_count,
                                const __nv_bfloat16* queries, __nv_bfloat16* output,
                                cudaStream_t stream, GqaGeometry geometry) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->gqa->mxfp8_gqa_attention(
        ops_sm100::context(), &cache, &pages, valid_tokens, first_query_position, query_count,
        queries, output, stream, &geometry));
}

}

namespace sglang::decoder {

cudaError_t decode_gqa_preprocess(const int* position, const __nv_bfloat16* q_gate,
                                  const __nv_bfloat16* keys, const __nv_bfloat16* q_norm,
                                  const __nv_bfloat16* k_norm, __nv_bfloat16* rope_queries,
                                  __nv_bfloat16* rope_keys, cudaStream_t stream,
                                  GqaGeometry geometry) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(
        api->gqa->decode_gqa_preprocess(ops_sm100::context(), position, q_gate, keys, q_norm,
                                        k_norm, rope_queries, rope_keys, stream, &geometry));
}

cudaError_t mrope_gqa_preprocess(const MropePosition* positions, int rows,
                                 const __nv_bfloat16* q_gate, const __nv_bfloat16* keys,
                                 const __nv_bfloat16* q_norm, const __nv_bfloat16* k_norm,
                                 __nv_bfloat16* rope_queries, __nv_bfloat16* rope_keys,
                                 cudaStream_t stream, GqaGeometry geometry) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(
        api->gqa->mrope_gqa_preprocess(ops_sm100::context(), positions, rows, q_gate, keys, q_norm,
                                       k_norm, rope_queries, rope_keys, stream, &geometry));
}

cudaError_t prefill_gqa_queries(int position, const MropePosition* positions, int rows,
                                const __nv_bfloat16* q_gate, const __nv_bfloat16* norm,
                                __nv_bfloat16* queries, cudaStream_t stream, GqaGeometry geometry) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->gqa->prefill_gqa_queries(
        ops_sm100::context(), position, positions, rows, q_gate, norm, queries, stream, &geometry));
}

cudaError_t mrope_gqa_preprocess_keys(const MropePosition* positions, int rows,
                                      const __nv_bfloat16* keys, const __nv_bfloat16* k_norm,
                                      __nv_bfloat16* rope_keys, cudaStream_t stream,
                                      GqaGeometry geometry) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->gqa->mrope_gqa_preprocess_keys(
        ops_sm100::context(), positions, rows, keys, k_norm, rope_keys, stream, &geometry));
}

std::optional<cudaError_t> try_prefill_gqa_postgate_quantize(int rows, const __nv_bfloat16* q_gate,
                                                             const __nv_bfloat16* attention,
                                                             TextFp8Activation activation,
                                                             cudaStream_t stream,
                                                             GqaGeometry geometry) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    const auto status = api->gqa->try_prefill_gqa_postgate_quantize(
        ops_sm100::context(), rows, q_gate, attention, &activation, stream, &geometry);
    if (status == SGLANG_OPS_SM100_UNSUPPORTED) {
        return std::nullopt;
    }
    return static_cast<cudaError_t>(status);
}

bool short_verify_supported(const PagedDecodeLane* lanes, int count) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        std::terminate();
    }
    return api->gqa->short_verify_supported(ops_sm100::context(), lanes, count) != 0;
}

cudaError_t short_verify_gqa(const PagedDecodeLane* lanes, int count, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(
        api->gqa->short_verify_gqa(ops_sm100::context(), lanes, count, stream));
}

cudaError_t short_verify_gqa_shared(const PagedDecodeLane* lanes, const void* const* requests,
                                    int count, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->gqa->short_verify_gqa_shared_shared(
        ops_sm100::context(), lanes, requests, count, stream));
}

cudaError_t short_verify_gqa_shared(const PagedDecodeLane* device_lanes, const int* indices,
                                    const void* const* requests, int count, GqaGeometry geometry,
                                    cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->gqa->short_verify_gqa_shared_gathered(
        ops_sm100::context(), device_lanes, indices, requests, count, &geometry, stream));
}

}

namespace sglang {

cudaError_t text_gqa_preprocess(int first_position, int token_count, const __nv_bfloat16* q_gate,
                                const __nv_bfloat16* keys, const __nv_bfloat16* q_norm,
                                const __nv_bfloat16* k_norm, __nv_bfloat16* rope_queries,
                                __nv_bfloat16* rope_keys, cudaStream_t stream,
                                GqaGeometry geometry) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->gqa->text_gqa_preprocess(
        ops_sm100::context(), first_position, token_count, q_gate, keys, q_norm, k_norm,
        rope_queries, rope_keys, stream, &geometry));
}

cudaError_t text_gqa_preprocess_keys(int first_position, int token_count, const __nv_bfloat16* keys,
                                     const __nv_bfloat16* k_norm, __nv_bfloat16* rope_keys,
                                     cudaStream_t stream, GqaGeometry geometry) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(
        api->gqa->text_gqa_preprocess_keys(ops_sm100::context(), first_position, token_count, keys,
                                           k_norm, rope_keys, stream, &geometry));
}

cudaError_t text_gqa_postgate(int token_count, const __nv_bfloat16* q_gate,
                              const __nv_bfloat16* attention, __nv_bfloat16* output,
                              cudaStream_t stream, GqaGeometry geometry) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->gqa->text_gqa_postgate(
        ops_sm100::context(), token_count, q_gate, attention, output, stream, &geometry));
}

}

namespace sglang::decoder {

cudaError_t tensor_core_multirow_prefill_gqa(Mxfp8KvCache cache, Mxfp8PageTable pages, int position,
                                             int rows, const __nv_bfloat16* queries,
                                             __nv_bfloat16* output, cudaStream_t stream,
                                             GqaGeometry geometry) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->gqa->tensor_core_multirow_prefill_gqa(
        ops_sm100::context(), &cache, &pages, position, rows, queries, output, stream, &geometry));
}

cudaError_t mtp_gqa_attention(Mxfp8KvCache cache, Mxfp8PageTable pages, int position,
                              const __nv_bfloat16* queries, __nv_bfloat16* output,
                              ExactGqaWorkspace workspace, cudaStream_t stream,
                              GqaGeometry geometry) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->gqa->mtp_gqa_attention(ops_sm100::context(), &cache,
                                                                &pages, position, queries, output,
                                                                &workspace, stream, &geometry));
}

cudaError_t target_split_gqa_graph(const BoundPagedDecodeLane* lanes, int count,
                                   gqa_decode::SplitVariant variant, int kv_heads,
                                   cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->gqa->target_split_gqa_graph(
        ops_sm100::context(), lanes, count, static_cast<int32_t>(variant), kv_heads, stream));
}

}

namespace sglang::gqa_decode {

bool supports_eager_wide_split(int position) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        std::terminate();
    }
    return api->gqa->supports_eager_wide_split(ops_sm100::context(), position) != 0;
}

bool valid_buffers(const decoder::PagedDecodeBuffers& buffers) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        std::terminate();
    }
    return api->gqa->valid_buffers(ops_sm100::context(), &buffers) != 0;
}

SplitVariant split_variant(const decoder::PagedDecodeLane* lanes, int count, int end,
                           bool allow_reuse) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        std::terminate();
    }
    return static_cast<SplitVariant>(api->gqa->split_variant(
        ops_sm100::context(), lanes, count, end, static_cast<int32_t>(allow_reuse)));
}

cudaError_t long_decode_status(cudaError_t status) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->gqa->long_decode_status(ops_sm100::context(), status));
}

std::optional<cudaError_t> launch_long_decode(LongBatch& batch, int requests, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    const auto status =
        api->gqa->launch_long_decode_eager(ops_sm100::context(), &batch, requests, stream);
    if (status == SGLANG_OPS_SM100_UNSUPPORTED) {
        return std::nullopt;
    }
    return static_cast<cudaError_t>(status);
}

LongDecodeShape long_decode_shape(const LongBatch& batch, int requests) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        std::terminate();
    }
    const auto shape = api->gqa->long_decode_shape(ops_sm100::context(), &batch, requests);
    return {shape.splits};
}

std::optional<cudaError_t> prepare_long_decode_binding(LongGraphBinding& binding) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    const auto status = api->gqa->prepare_long_decode_binding(ops_sm100::context(), &binding);
    if (status == SGLANG_OPS_SM100_UNSUPPORTED) {
        return std::nullopt;
    }
    return static_cast<cudaError_t>(status);
}

std::optional<cudaError_t> launch_long_decode(BoundLongBatch& batch, int requests, int kv_heads,
                                              LongDecodeShape shape, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    const auto status = api->gqa->launch_long_decode_bound(ops_sm100::context(), &batch, requests,
                                                           kv_heads, {shape.splits}, stream);
    if (status == SGLANG_OPS_SM100_UNSUPPORTED) {
        return std::nullopt;
    }
    return static_cast<cudaError_t>(status);
}

cudaError_t combine_long_decode(const LongBatch& batch, int requests, int splits,
                                cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->gqa->combine_long_decode_eager(
        ops_sm100::context(), &batch, requests, splits, stream));
}

cudaError_t combine_long_decode(const BoundLongBatch& batch, int requests, int kv_heads, int splits,
                                cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->gqa->combine_long_decode_bound(
        ops_sm100::context(), &batch, requests, kv_heads, splits, stream));
}

}

namespace sglang::ops_sm100 {

bool valid_gqa(const SglangOpsSm100GqaV1* table) {
    return table != nullptr && table->struct_size >= sizeof(*table) &&
           table->gqa_geometry_valid != nullptr && table->gqa_geometry_matches != nullptr &&
           table->gqa_head_pairs != nullptr && table->mxfp8_kv_append != nullptr &&
           table->mxfp8_gqa_attention != nullptr && table->decode_gqa_preprocess != nullptr &&
           table->mrope_gqa_preprocess != nullptr && table->prefill_gqa_queries != nullptr &&
           table->mrope_gqa_preprocess_keys != nullptr &&
           table->try_prefill_gqa_postgate_quantize != nullptr &&
           table->short_verify_supported != nullptr && table->short_verify_gqa != nullptr &&
           table->short_verify_gqa_shared_shared != nullptr &&
           table->short_verify_gqa_shared_gathered != nullptr &&
           table->text_gqa_preprocess != nullptr && table->text_gqa_preprocess_keys != nullptr &&
           table->text_gqa_postgate != nullptr &&
           table->tensor_core_multirow_prefill_gqa != nullptr &&
           table->mtp_gqa_attention != nullptr && table->supports_eager_wide_split != nullptr &&
           table->valid_buffers != nullptr && table->split_variant != nullptr &&
           table->long_decode_status != nullptr && table->launch_long_decode_eager != nullptr &&
           table->long_decode_shape != nullptr && table->prepare_long_decode_binding != nullptr &&
           table->launch_long_decode_bound != nullptr &&
           table->combine_long_decode_eager != nullptr &&
           table->combine_long_decode_bound != nullptr && table->target_split_gqa_graph != nullptr;
}

}
