#pragma once

#include "sglang/ops/sm100.h"

namespace sglang::ops_sm100 {

const SglangOpsSm100V1* api();
const SglangOpsSm100ContextV1* context();

bool valid_decode(const SglangOpsSm100DecodeV1* table);
bool valid_gqa(const SglangOpsSm100GqaV1* table);
bool valid_fp8(const SglangOpsSm100Fp8V1* table);
bool valid_attention(const SglangOpsSm100AttentionV1* table);
bool valid_text(const SglangOpsSm100TextV1* table);
bool valid_projection(const SglangOpsSm100ProjectionV1* table);
bool valid_replay(const SglangOpsSm100ReplayV1* table);
bool valid_gdn(const SglangOpsSm100GdnV1* table);
bool valid_prefill(const SglangOpsSm100PrefillV1* table);
bool valid_draft(const SglangOpsSm100DraftV1* table);
bool valid_vocabulary(const SglangOpsSm100VocabularyV1* table);
bool valid_verify(const SglangOpsSm100VerifyV1* table);

}
