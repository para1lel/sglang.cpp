#include "sglang/ops_sm100/detail/client/binding.h"

#include "sglang/ops/verify_launch.h"

#include <exception>

namespace sglang::decoder {

bool cache_covers(Mxfp8KvCache cache, Mxfp8PageTable pages, std::int64_t token_count) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        std::terminate();
    }
    return api->verify->cache_covers(ops_sm100::context(), &cache, &pages, token_count) != 0;
}

cudaError_t gqa_verify_preprocess(const SglangOpsSm100GqaVerifyPreprocessEagerV1& batch, int count,
                                  const Bf16* q_norm, const Bf16* k_norm, cudaStream_t stream,
                                  GqaGeometry geometry) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->verify->gqa_verify_preprocess_eager(
        ops_sm100::context(), &batch, count, q_norm, k_norm, stream, &geometry));
}

cudaError_t gqa_verify_preprocess(const SglangOpsSm100GqaVerifyPreprocessGraphV1& batch, int count,
                                  const Bf16* q_norm, const Bf16* k_norm, cudaStream_t stream,
                                  GqaGeometry geometry) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->verify->gqa_verify_preprocess_graph(
        ops_sm100::context(), &batch, count, q_norm, k_norm, stream, &geometry));
}

cudaError_t gqa_verify_append(const SglangOpsSm100GqaVerifyAppendEagerV1& batch, int count,
                              cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(
        api->verify->gqa_verify_append_eager(ops_sm100::context(), &batch, count, stream));
}

cudaError_t gqa_verify_append(const SglangOpsSm100GqaVerifyAppendGraphV1& batch, int count,
                              cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(
        api->verify->gqa_verify_append_graph(ops_sm100::context(), &batch, count, stream));
}

cudaError_t gqa_verify_postgate(const SglangOpsSm100GqaVerifyGateEagerV1& batch, int count,
                                cudaStream_t stream, GqaGeometry geometry) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->verify->gqa_verify_postgate_eager(
        ops_sm100::context(), &batch, count, stream, &geometry));
}

cudaError_t gqa_verify_postgate(const SglangOpsSm100GqaVerifyGateGraphV1& batch, int count,
                                cudaStream_t stream, GqaGeometry geometry) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->verify->gqa_verify_postgate_graph(
        ops_sm100::context(), &batch, count, stream, &geometry));
}

cudaError_t gqa_verify_preprocess_bound(
    const GqaVerifyRows<GqaVerifyPreprocessRow, sm100_verify_max_rows>& batch, int rows,
    const int* rotary, GqaGeometry geometry, const Bf16* q_norm, const Bf16* k_norm,
    cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->verify->gqa_verify_preprocess_bound(
        ops_sm100::context(), &batch, rows, rotary, &geometry, q_norm, k_norm, stream));
}

cudaError_t
gqa_verify_append_bound(const GqaVerifyRows<GqaVerifyAppendRow, sm100_verify_max_rows>& batch,
                        const PagedDecodeLane* reads, int rows, int kv_heads, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->verify->gqa_verify_append_bound(
        ops_sm100::context(), &batch, reads, rows, kv_heads, stream));
}

cudaError_t normalize_draft_inputs(DraftRmsInputRows rows, const Bf16* embedding_weight,
                                   const Bf16* hidden_weight, int count, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->verify->normalize_draft_inputs(
        ops_sm100::context(), &rows, embedding_weight, hidden_weight, count, stream));
}

cudaError_t normalize_draft_output(const DraftRmsRows& rows, const Bf16* weight, int count,
                                   cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(
        api->verify->normalize_draft_output(ops_sm100::context(), &rows, weight, count, stream));
}

cudaError_t draft_verify_preprocess_keys(const GqaVerifyRows<GqaVerifyPreprocessRow>& batch,
                                         int count, const Bf16* k_norm, cudaStream_t stream,
                                         GqaGeometry geometry) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->verify->draft_verify_preprocess_keys(
        ops_sm100::context(), &batch, count, k_norm, stream, &geometry));
}

cudaError_t pack_tc_vocab_rms(const TcVocabRmsRows& rows, const __nv_bfloat16* weight,
                              __nv_bfloat16* packed, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(
        api->verify->pack_tc_vocab_rms(ops_sm100::context(), &rows, weight, packed, stream));
}

cudaError_t target_short_split_gqa(const PagedDecodeLane* lanes, int count, cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(
        api->verify->target_short_split_gqa(ops_sm100::context(), lanes, count, stream));
}

cudaError_t target_short_split_gqa(const BoundPagedDecodeLane* lanes, int count, int kv_heads,
                                   cudaStream_t stream) {
    const auto* api = ops_sm100::api();
    if (api == nullptr) {
        return cudaErrorInitializationError;
    }
    return static_cast<cudaError_t>(api->verify->target_short_split_gqa_bound(
        ops_sm100::context(), lanes, count, kv_heads, stream));
}

}

namespace sglang::ops_sm100 {

bool valid_verify(const SglangOpsSm100VerifyV1* table) {
    return table != nullptr && table->struct_size >= sizeof(*table) &&
           table->cache_covers != nullptr && table->gqa_verify_preprocess_eager != nullptr &&
           table->gqa_verify_preprocess_graph != nullptr &&
           table->gqa_verify_append_eager != nullptr && table->gqa_verify_append_graph != nullptr &&
           table->gqa_verify_postgate_eager != nullptr &&
           table->gqa_verify_postgate_graph != nullptr &&
           table->gqa_verify_preprocess_bound != nullptr &&
           table->gqa_verify_append_bound != nullptr && table->normalize_draft_inputs != nullptr &&
           table->normalize_draft_output != nullptr &&
           table->draft_verify_preprocess_keys != nullptr && table->pack_tc_vocab_rms != nullptr &&
           table->target_short_split_gqa != nullptr &&
           table->target_short_split_gqa_bound != nullptr;
}

}
