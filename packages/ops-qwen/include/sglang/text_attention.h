#pragma once
#include "sglang/mxfp8_gqa.h"
#include "sglang/ops/sm100/gdn_records.h"
#include <cstddef>
namespace sglang {
inline constexpr int text_attention_max_tokens = 262144, text_gdn_qk_heads = 16,
                     text_gdn_value_heads = 48, text_gdn_head_dim = 128,
                     text_gdn_qk_width = text_gdn_qk_heads * text_gdn_head_dim,
                     text_gdn_value_width = text_gdn_value_heads * text_gdn_head_dim,
                     text_gdn_qkv_width = (2 * text_gdn_qk_width) + text_gdn_value_width,
                     text_gdn_history_taps = 3,
                     text_gqa_q_width = mxfp8_query_heads * mxfp8_head_dim,
                     text_gqa_q_gate_width = 2 * text_gqa_q_width,
                     text_gqa_kv_width = mxfp8_kv_heads * mxfp8_head_dim,
                     text_gdn_max_prefill_checkpoints = 12, text_gdn_max_verify_rows = 5;
enum class TextGdnMode : int32_t { prefill = 0, decode = 1 };
std::size_t text_gdn_workspace_bytes(int rows);
CuErr text_gdn_forward(int n, TextGdnMode mode, const CuBf16* qkv, const CuBf16* z, const CuBf16* b,
                       const CuBf16* a, TextGdnWeights w, TextGdnState st, CuBf16* ws,
                       std::size_t cb, CuBf16* o, CuSt s,
                       TextGdnPrefillCheckpoints cp = TextGdnPrefillCheckpoints{});
CuErr text_gqa_preprocess(int fp, int n, const CuBf16* qg, const CuBf16* k, const CuBf16* qn,
                          const CuBf16* kn, CuBf16* rq, CuBf16* rk, CuSt s,
                          GqaGeometry g = gqa_full_geometry);
CuErr text_gqa_preprocess_keys(int fp, int n, const CuBf16* k, const CuBf16* kn, CuBf16* rk, CuSt s,
                               GqaGeometry g = gqa_full_geometry);
CuErr text_gqa_postgate(int n, const CuBf16* qg, const CuBf16* a, CuBf16* o, CuSt s,
                        GqaGeometry g = gqa_full_geometry);
}
