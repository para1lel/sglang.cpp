#pragma once

#include "sglang/ops/sm100_attention.h"

namespace sglang::ops_sm100_attention {

extern const SglangOpsSm100GqaV1 gqa_table;
extern const SglangOpsSm100PrefillV1 prefill_table;
extern const SglangOpsSm100AttentionDecodeV1 decode_table;
extern const SglangOpsSm100AttentionTextV1 text_table;
extern const SglangOpsSm100AttentionVerifyV1 verify_table;

}
