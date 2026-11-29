#include "sglang/ops_sm100/detail/api/tables.h"

#include "sglang/ops/verify_launch.h"

namespace sglang::decoder {
namespace {

int32_t submit_normalize_draft_inputs([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                      const SglangOpsSm100DraftRmsInputRowsV1* rows,
                                      const void* embedding_weight, const void* hidden_weight,
                                      int32_t count, void* stream) {
    return normalize_draft_inputs(*rows, static_cast<const Bf16*>(embedding_weight),
                                  static_cast<const Bf16*>(hidden_weight), count,
                                  static_cast<cudaStream_t>(stream));
}

int32_t submit_normalize_draft_output([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                      const SglangOpsSm100DraftRmsRowsV1* rows, const void* weight,
                                      int32_t count, void* stream) {
    return normalize_draft_output(*rows, static_cast<const Bf16*>(weight), count,
                                  static_cast<cudaStream_t>(stream));
}

int32_t submit_pack_tc_vocab_rms([[maybe_unused]] const SglangOpsSm100ContextV1* context,
                                 const SglangOpsSm100TcVocabRmsRowsV1* rows, const void* weight,
                                 void* packed, void* stream) {
    return pack_tc_vocab_rms(*rows, static_cast<const Bf16*>(weight), static_cast<Bf16*>(packed),
                             static_cast<cudaStream_t>(stream));
}

}
}

namespace sglang::ops_sm100 {

SglangOpsSm100VerifyV1 compose_verify_table(const SglangOpsSm100AttentionVerifyV1& attention) {
    return {
        .struct_size = sizeof(SglangOpsSm100VerifyV1),
        .cache_covers = attention.cache_covers,
        .gqa_verify_preprocess_eager = attention.gqa_verify_preprocess_eager,
        .gqa_verify_preprocess_graph = attention.gqa_verify_preprocess_graph,
        .gqa_verify_append_eager = attention.gqa_verify_append_eager,
        .gqa_verify_append_graph = attention.gqa_verify_append_graph,
        .gqa_verify_postgate_eager = attention.gqa_verify_postgate_eager,
        .gqa_verify_postgate_graph = attention.gqa_verify_postgate_graph,
        .gqa_verify_preprocess_bound = attention.gqa_verify_preprocess_bound,
        .gqa_verify_append_bound = attention.gqa_verify_append_bound,
        .normalize_draft_inputs = sglang::decoder::submit_normalize_draft_inputs,
        .normalize_draft_output = sglang::decoder::submit_normalize_draft_output,
        .draft_verify_preprocess_keys = attention.draft_verify_preprocess_keys,
        .pack_tc_vocab_rms = sglang::decoder::submit_pack_tc_vocab_rms,
        .target_short_split_gqa = attention.target_short_split_gqa,
        .target_short_split_gqa_bound = attention.target_short_split_gqa_bound,
    };
}
}
