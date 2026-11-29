#pragma once

#include "sglang/ops/text_types.h"
#include "sglang/runtime/model/qwen_text_model.h"
#include "sglang/text_attention.h"
#include "sglang/text_ops.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace sglang::decoder {

inline constexpr int hidden_size = qwen_text_model.hidden_size;
inline constexpr int intermediate_size = qwen_text_model.intermediate_size;
inline constexpr int vocab_size = qwen_text_model.vocab_size;
inline constexpr int layer_count = qwen_text_model.layer_count;
inline constexpr int full_attention_layers = layer_count / qwen_text_model.full_attention_interval;
inline constexpr int gdn_layers = layer_count - full_attention_layers;
inline constexpr std::size_t gdn_history_elements =
    static_cast<std::size_t>(text_gdn_qkv_width) * text_gdn_history_taps;
inline constexpr std::size_t gdn_state_elements =
    static_cast<std::size_t>(text_gdn_value_heads) * text_gdn_head_dim * text_gdn_head_dim;
inline constexpr std::size_t gdn_local_history_elements =
    static_cast<std::size_t>(text_gdn_qkv_width / 2) * text_gdn_history_taps;
inline constexpr std::size_t gdn_local_state_elements =
    static_cast<std::size_t>(text_gdn_value_heads / 2) * text_gdn_head_dim * text_gdn_head_dim;
static_assert(gdn_local_history_elements * 2 == gdn_history_elements);
static_assert(gdn_local_state_elements * 2 == gdn_state_elements);

static_assert(mxfp8_query_heads == QwenTextModel::query_heads);
static_assert(mxfp8_kv_heads == QwenTextModel::kv_heads);
static_assert(mxfp8_head_dim == QwenTextModel::attention_head_dim);
static_assert(text_gdn_qk_heads == QwenTextModel::gdn_key_heads);
static_assert(text_gdn_value_heads == QwenTextModel::gdn_value_heads);
static_assert(text_gdn_head_dim == QwenTextModel::gdn_head_dim);
static_assert(text_gdn_history_taps + 1 == QwenTextModel::gdn_conv_kernel_dim);
static_assert(text_attention_max_tokens == QwenTextModel::max_position_embeddings);
static_assert(text_fp8_group_size == QwenTextModel::fp8_weight_block_size);

struct Bf16Weight {
    const Bf16* values = nullptr;
    int rows = 0;
    int columns = 0;
};

struct GdnLayer {
    Fp8Weight qkv;
    Fp8Weight z;
    Bf16Weight b;
    Bf16Weight a;
    TextGdnWeights recurrent{};
    Fp8Weight output;
};

struct GqaLayer {
    Fp8Weight q_gate;
    Fp8Weight key;
    Fp8Weight value;
    const Bf16* query_norm = nullptr;
    const Bf16* key_norm = nullptr;
    Fp8Weight output;
};

struct Layer {
    const Bf16* input_norm = nullptr;
    const Bf16* attention_norm = nullptr;
    Fp8Weight mlp_gate;
    Fp8Weight mlp_up;
    Fp8Weight mlp_down;
    GdnLayer gdn;
    GqaLayer gqa;
};

struct LayerResidual {
    const Bf16* branch;
    Bf16* residual;
};

}
