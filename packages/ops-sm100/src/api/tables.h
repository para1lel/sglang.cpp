#pragma once

#include "sglang/ops/sm100_attention.h"

namespace sglang::ops_sm100 {

extern const SglangOpsSm100VisionV1 vision;
SglangOpsSm100DecodeV1 compose_decode_table(const SglangOpsSm100AttentionDecodeV1& attention);
extern const SglangOpsSm100Fp8V1 fp8_table;
SglangOpsSm100AttentionV1 compose_attention_table(const SglangOpsSm100AttentionTextV1& attention);
extern const SglangOpsSm100TextV1 text_table;
extern const SglangOpsSm100ProjectionV1 projection_table;
extern const SglangOpsSm100ReplayV1 replay_table;
extern const SglangOpsSm100GdnV1 gdn_table;
extern const SglangOpsSm100DraftV1 draft_table;
extern const SglangOpsSm100VocabularyV1 vocabulary_table;
SglangOpsSm100VerifyV1 compose_verify_table(const SglangOpsSm100AttentionVerifyV1& attention);
}
