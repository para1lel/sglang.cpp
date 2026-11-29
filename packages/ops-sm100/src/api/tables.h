#pragma once

#include "sglang/ops/sm100.h"

namespace sglang::ops_sm100 {

extern const SglangOpsSm100VisionV1 vision;
extern const SglangOpsSm100DecodeV1 decode_table;
extern const SglangOpsSm100GqaV1 gqa_table;
extern const SglangOpsSm100Fp8V1 fp8_table;
extern const SglangOpsSm100AttentionV1 attention_table;
extern const SglangOpsSm100TextV1 text_table;
extern const SglangOpsSm100ProjectionV1 projection_table;
extern const SglangOpsSm100ReplayV1 replay_table;
extern const SglangOpsSm100GdnV1 gdn_table;
extern const SglangOpsSm100PrefillV1 prefill_table;
extern const SglangOpsSm100DraftV1 draft_table;
extern const SglangOpsSm100VocabularyV1 vocabulary_table;
extern const SglangOpsSm100VerifyV1 verify_table;

}
