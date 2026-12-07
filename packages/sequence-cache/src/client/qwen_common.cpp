#include "sglang/decoder_media.h"
#include "sglang/runtime/cache/prefix_cache_layout.h"
#include "sglang/runtime/cache/prefix_payload.h"
#include "sglang/tokenizer/digest.h"
#include <cstdint>
#include <limits>
#include <stdexcept>
namespace sglang::decoder {
namespace {
using Sz = std::size_t;
constexpr int kRows = QwenTextModel::max_position_embeddings;
constexpr int kTgtL = qwen_text_model.layer_count / qwen_text_model.full_attention_interval;
std::string media_digest(const DecoderMedia& m) {
    if (!m.cache_identity || !m.cache_identity->matches(m))
        return {};
    const auto& l = m.layout;
    std::string mat;
    mat.reserve(16 + m.cache_identity->patches_digest().size());
    for (int const v : {static_cast<int>(l.kind), l.temporal_pairs, l.patch_height, l.patch_width})
        for (unsigned sh = 0; sh < 32; sh += 8)
            mat.push_back(static_cast<char>(static_cast<std::uint32_t>(v) >> sh));
    return mat.append(m.cache_identity->patches_digest()), tokenizer::sha256(mat);
}
}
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
std::array<Sz, 4> prefix_gdn_state_bytes(const PrefixCacheLayout& l) {
    constexpr auto L = qwen_text_model.layer_count - kTgtL;
    constexpr auto T = QwenTextModel::gdn_conv_kernel_dim - 1;
    constexpr auto B = sizeof(std::uint16_t);
    constexpr auto D = QwenTextModel::gdn_head_dim;
    const auto qkv = (static_cast<Sz>(l.gdn_key_heads) * 2) + l.gdn_value_heads;
    return {
        static_cast<Sz>(L) * qkv * D * T * B,
        static_cast<Sz>(L) * l.gdn_value_heads * D * D * sizeof(float),
        qwen_text_model.hidden_size * B,
        qwen_text_model.hidden_size * B,
    };
}
std::string prefix_cache_domain(const PrefixCacheLayout& l) {
    if (l.world_size == 1)
        return "sglang/qwen3_5/split-prefix-mxfp8-v2/";
    return "sglang/qwen3_5/split-prefix-mxfp8-v4/tp" + std::to_string(l.world_size) + "-r" +
           std::to_string(l.rank) + "/kv" + std::to_string(l.kv_heads) + "/gdn" +
           std::to_string(l.gdn_key_heads) + "x" + std::to_string(l.gdn_value_heads) + "/draft" +
           std::to_string(l.draft_lane ? l.kv_heads : 0) + "/";
}
PrefixCacheKeys::PrefixCacheKeys(const std::vector<int>& prompt, std::string_view salt,
                                 const std::vector<DecoderMedia>* media,
                                 const PrefixCacheLayout* layout, SglangCapabilityV1 binding)
    : binding_(sequence_cache_binding(binding)) {
    const auto& g = (layout != nullptr) ? *layout : tp1_prefix_cache_layout;
    std::string dom = prefix_cache_domain(g);
    dom.append(salt);
    if (prompt.size() > static_cast<Sz>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("Too many prefix-cache token rows");
    SglangCacheKeysInitV1 init(cache_string(dom), g.world_size, g.rank, g.kv_heads, kTgtL, kRows,
                               prompt.data(), nullptr, prompt.size(),
                               static_cast<int>(prompt.size()), static_cast<int>(prompt.size()));
    SglangErrorV1 err{};
    const auto& api = sequence_cache_api(binding_);
    SglangCacheKeysV1* keys = nullptr;
    std::vector<SglangCacheKeyRowV1> rows;
    std::vector<std::string> ids;
    if ((media != nullptr) && !media->empty()) {
        std::vector<DecoderMediaLayout> lays;
        lays.reserve(media->size()), ids.reserve(media->size());
        for (const auto& it : *media)
            lays.push_back(it.layout), ids.push_back(media_digest(it));
        const auto exp = prepare_multimodal_prompt(prompt, lays);
        init.tokens = nullptr, init.token_count = static_cast<int>(exp.token_ids.size()),
        init.next_position = exp.next_position, rows.reserve(exp.token_ids.size());
        auto sp = exp.spans.begin();
        for (int r = 0; r < init.token_count; ++r) {
            if (sp != exp.spans.end() && r == sp->token_begin + sp->rows)
                ++sp;
            const auto& p = exp.positions[r];
            SglangCacheKeyRowV1 in{exp.token_ids[r], {p.temporal, p.height, p.width}, -1, {}};
            if (sp != exp.spans.end() && r >= sp->token_begin) {
                const auto& id = ids[sp->media_index];
                if (id.empty())
                    break;
                in.media_identity = cache_string(id),
                in.feature_row = sp->feature_begin + r - sp->token_begin;
            }
            rows.push_back(in);
        }
        init.rows = rows.data(), init.row_count = rows.size();
    }
    check_cache_status(api.create_keys(binding_.context, &init, &keys, &err), err);
    keys_ = keys;
}
}
