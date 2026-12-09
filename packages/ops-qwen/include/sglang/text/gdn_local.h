#pragma once
#include "sglang/decoder_cuda.cuh"
namespace sglang {
template <int QkHeads, int ValueHeads> struct GdnShape {
    static constexpr int qk_heads = QkHeads, value_heads = ValueHeads, head_dim = text_gdn_head_dim,
                         history_taps = text_gdn_history_taps, qk_width = qk_heads * head_dim,
                         value_width = value_heads * head_dim,
                         qkv_width = (2 * qk_width) + value_width,
                         heads_per_qk = value_heads / qk_heads;
    static_assert(qk_heads > 0 && value_heads > 0 && value_heads % qk_heads == 0 &&
                  value_heads % 8 == 0);
};
using GdnFull = GdnShape<text_gdn_qk_heads, text_gdn_value_heads>;
using GdnLocal = GdnShape<text_gdn_qk_heads / 2, text_gdn_value_heads / 2>;
static_assert(GdnLocal::heads_per_qk == GdnFull::heads_per_qk);
std::size_t text_gdn_local_workspace_bytes(int rows);
CuErr text_gdn_forward_local(int n, TextGdnMode m, const CuBf16* qkv, const CuBf16* z,
                             const CuBf16* b, const CuBf16* a, TextGdnWeights w, TextGdnState st,
                             CuBf16* ws, std::size_t cb, CuBf16* o, CuSt s,
                             TextGdnPrefillCheckpoints cp = TextGdnPrefillCheckpoints{});
namespace decoder {
OptErr try_prefill_bf16_gdn_gates_sm100_local(const Bf16* wb, const Bf16* wa, const Bf16* in,
                                              int rows, Bf16* ob, Bf16* oa, void* sc,
                                              std::size_t sb, CuSt s);
CuErr tensor_core_prefill_gdn_local(int r, const Bf16* qkv, const Bf16* z, const Bf16* b,
                                    const Bf16* a, TextGdnWeights w, TextGdnState st, Bf16* ws,
                                    float2* g, TextFp8Activation o, CuSt s, void* sc = nullptr,
                                    std::size_t cb = 0,
                                    TextGdnPrefillCheckpoints cp = TextGdnPrefillCheckpoints{});
OptErr tensor_core_prefill_gdn_group_local(const GdnPrefillSegment* in, int n, TextGdnWeights w,
                                           CuSt s);
}
}
