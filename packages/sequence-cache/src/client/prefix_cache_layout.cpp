#include "sglang/runtime/cache/prefix_cache_layout.h"

#include <cstdint>

namespace sglang::decoder {

PrefixCacheLayout tp2_prefix_cache_layout(int rank) {
    return {
        2,
        rank,
        mxfp8_kv_heads / 2,
        QwenTextModel::gdn_key_heads / 2,
        QwenTextModel::gdn_value_heads / 2,
        true,
    };
}

std::size_t prefix_kv_payload_bytes_per_page(const PrefixCacheLayout& layout) {
    return static_cast<std::size_t>(mxfp8_page_size) * layout.kv_heads * mxfp8_head_dim;
}

std::size_t prefix_kv_scale_bytes_per_page(const PrefixCacheLayout& layout) {
    return static_cast<std::size_t>(mxfp8_page_size) * layout.kv_heads * mxfp8_groups;
}

std::array<std::size_t, 4> prefix_gdn_state_bytes(const PrefixCacheLayout& layout) {
    constexpr auto layers = qwen_text_model.layer_count -
                            (qwen_text_model.layer_count / qwen_text_model.full_attention_interval);
    constexpr auto taps = QwenTextModel::gdn_conv_kernel_dim - 1;
    constexpr auto bf16 = sizeof(std::uint16_t);
    const auto qkv_width =
        (static_cast<std::size_t>(layout.gdn_key_heads) * 2) + layout.gdn_value_heads;
    return {
        static_cast<std::size_t>(layers) * qkv_width * QwenTextModel::gdn_head_dim * taps * bf16,
        static_cast<std::size_t>(layers) * layout.gdn_value_heads * QwenTextModel::gdn_head_dim *
            QwenTextModel::gdn_head_dim * sizeof(float),
        qwen_text_model.hidden_size * bf16,
        qwen_text_model.hidden_size * bf16,
    };
}

}
