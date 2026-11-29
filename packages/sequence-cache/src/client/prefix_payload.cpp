#include "sglang/runtime/cache/prefix_payload.h"

#include "sglang/decoder_media.h"
#include "sglang/runtime/cache/mxfp8_cache_geometry.h"
#include "sglang/runtime/cache/prefix_cache_layout.h"
#include "sglang/tokenizer/digest.h"

#include <limits>
#include <cstdint>
#include <stdexcept>

namespace {

void encode_integer(char*& destination, int value) {
    const auto bits = static_cast<std::uint32_t>(value);
    for (unsigned int offset = 0; offset < 32; offset += 8) {
        *destination++ = static_cast<char>(bits >> offset);
    }
}

}

namespace sglang::decoder {
namespace {

constexpr int model_rows = QwenTextModel::max_position_embeddings;
constexpr int target_layers = qwen_text_model.layer_count / qwen_text_model.full_attention_interval;

std::string media_digest(const DecoderMedia& media) {
    if (!media.cache_identity || !media.cache_identity->matches(media))
        return {};
    const auto& layout = media.layout;
    std::string material(16, '\0');
    char* out = material.data();
    encode_integer(out, static_cast<int>(layout.kind));
    encode_integer(out, layout.temporal_pairs);
    encode_integer(out, layout.patch_height);
    encode_integer(out, layout.patch_width);
    material.append(media.cache_identity->patches_digest());
    return tokenizer::sha256(material);
}

}

std::string prefix_cache_domain(const PrefixCacheLayout& layout) {
    if (layout.world_size == 1)
        return "sglang/qwen3_5/split-prefix-mxfp8-v2/";
    std::string domain = "sglang/qwen3_5/split-prefix-mxfp8-v4/tp";
    domain += std::to_string(layout.world_size);
    domain += "-r";
    domain += std::to_string(layout.rank);
    domain += "/kv";
    domain += std::to_string(layout.kv_heads);
    domain += "/gdn";
    domain += std::to_string(layout.gdn_key_heads);
    domain += 'x';
    domain += std::to_string(layout.gdn_value_heads);
    domain += "/draft";
    domain += std::to_string(layout.draft_lane ? layout.kv_heads : 0);
    domain += '/';
    return domain;
}

std::size_t prefix_payload_bytes(PrefixPayloadKind kind, int begin, int end) {
    return prefix_payload_bytes(kind, begin, end, tp1_prefix_cache_layout);
}

std::size_t prefix_payload_bytes(PrefixPayloadKind kind, int begin, int end,
                                 const PrefixCacheLayout& layout) {
    if (begin < 0 || end <= begin || end > model_rows)
        return 0;
    const bool kv_chunk =
        begin % prefix_gqa_chunk_tokens == 0 && end - begin <= prefix_gqa_chunk_tokens;
    const auto row =
        2 * static_cast<std::size_t>(layout.kv_heads) * (mxfp8_head_dim + mxfp8_groups);
    switch (kind) {
    case PrefixPayloadKind::gqa:
        return kv_chunk ? static_cast<std::size_t>(end - begin) * row * target_layers : 0;
    case PrefixPayloadKind::gdn: {
        if (begin != 0)
            return 0;
        std::size_t total = 0;
        for (const auto bytes : prefix_gdn_state_bytes(layout))
            total += bytes;
        return total;
    }
    case PrefixPayloadKind::draft:
        return kv_chunk && layout.draft_lane ? static_cast<std::size_t>(end - begin) * row : 0;
    }
    return 0;
}

PrefixCacheKeys::PrefixCacheKeys(const std::vector<int>& prompt, std::string_view salt,
                                 const std::vector<DecoderMedia>* media,
                                 const PrefixCacheLayout* layout, SglangCapabilityV1 binding)
    : binding_(sequence_cache_binding(binding)) {
    const auto& geometry = layout != nullptr ? *layout : tp1_prefix_cache_layout;
    std::string domain = prefix_cache_domain(geometry);
    domain.append(salt);
    if (prompt.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("Too many prefix-cache token rows");
    SglangCacheKeysInitV1 init{
        .domain = cache_string(domain),
        .world_size = geometry.world_size,
        .rank = geometry.rank,
        .kv_heads = geometry.kv_heads,
        .target_layers = target_layers,
        .max_tokens = model_rows,
        .tokens = prompt.data(),
        .rows = nullptr,
        .row_count = prompt.size(),
        .token_count = static_cast<int>(prompt.size()),
        .next_position = static_cast<int>(prompt.size()),
    };
    SglangErrorV1 error{};
    const auto& api = sequence_cache_api(binding_);
    SglangCacheKeysV1* keys = nullptr;
    if (media == nullptr || media->empty()) {
        check_cache_status(api.create_keys(binding_.context, &init, &keys, &error), error);
        keys_ = keys;
        return;
    }
    std::vector<DecoderMediaLayout> layouts;
    std::vector<std::string> identities;
    layouts.reserve(media->size());
    identities.reserve(media->size());
    for (const auto& item : *media) {
        layouts.push_back(item.layout);
        identities.push_back(media_digest(item));
    }
    const auto expanded = prepare_multimodal_prompt(prompt, layouts);
    init.tokens = nullptr;
    init.token_count = static_cast<int>(expanded.token_ids.size());
    init.next_position = expanded.next_position;
    std::vector<SglangCacheKeyRowV1> rows;
    rows.reserve(expanded.token_ids.size());
    auto span = expanded.spans.begin();
    for (int row = 0; row < init.token_count; ++row) {
        if (span != expanded.spans.end() && row == span->token_begin + span->rows)
            ++span;
        const auto& position = expanded.positions[row];
        SglangCacheKeyRowV1 input{
            expanded.token_ids[row],
            {position.temporal, position.height, position.width},
            -1,
            {},
        };
        if (span != expanded.spans.end() && row >= span->token_begin) {
            const auto& identity = identities[span->media_index];
            if (identity.empty())
                break;
            input.media_identity = cache_string(identity);
            input.feature_row = span->feature_begin + row - span->token_begin;
        }
        rows.push_back(input);
    }
    init.rows = rows.data();
    init.row_count = rows.size();
    check_cache_status(api.create_keys(binding_.context, &init, &keys, &error), error);
    keys_ = keys;
}

}
