#include "sglang/multimodal_prompt.h"

#include "sglang/runtime/model/qwen_text_model.h"
#include "sglang/runtime/model/qwen_tokenizer.h"

#include <algorithm>
#include <stdexcept>

namespace sglang {
namespace {

using model::image_pad;
using model::video_pad;
using model::vision_end;
using model::vision_start;

constexpr int kContext = decoder::QwenTextModel::max_position_embeddings;

bool valid_tok(int id) {
    return id >= 0 && id < decoder::qwen_text_model.vocab_size;
}

void need_room(const MultimodalPrompt& p, std::size_t rows) {
    if (rows > kContext - p.token_ids.size())
        throw std::invalid_argument("Expanded multimodal prompt exceeds the checkpoint context");
}

void push_text(MultimodalPrompt& p, int id) {
    need_room(p, 1);
    const int pos = p.next_position++;
    p.token_ids.push_back(id);
    p.positions.push_back({pos, pos, pos});
}

struct PlaneSpec {
    int id;
    int h;
    int w;
    std::size_t midx;
    int fbegin;
};

void push_plane(MultimodalPrompt& p, const PlaneSpec& s) {
    const int rows = s.h * s.w;
    need_room(p, rows);
    p.spans.push_back({static_cast<int>(p.token_ids.size()), rows, s.midx, s.fbegin});
    p.token_ids.insert(p.token_ids.end(), rows, s.id);
    const int base = p.next_position;
    for (int r = 0; r < s.h; ++r)
        for (int c = 0; c < s.w; ++c)
            p.positions.push_back({base, base + r, base + c});
    p.next_position += std::max(s.h, s.w);
}

void append_media(MultimodalPrompt& p, int id, const DecoderMediaLayout& m, std::size_t mi) {
    need_room(p, decoder_media_feature_rows(m));
    const int h = m.patch_height / 2;
    const int w = m.patch_width / 2;
    if (id == image_pad && m.kind == DecoderMediaKind::image && m.temporal_pairs == 1 &&
        m.video_timestamp_tokens.empty()) {
        push_plane(p, {id, h, w, mi, 0});
        return;
    }
    if (id != video_pad || m.kind != DecoderMediaKind::video ||
        m.video_timestamp_tokens.size() != static_cast<std::size_t>(m.temporal_pairs))
        throw std::invalid_argument("Media kind, grid, or timestamps disagree with placeholder");
    for (int t = 0; t < m.temporal_pairs; ++t) {
        const auto& ts = m.video_timestamp_tokens[t];
        if (ts.empty() || !std::all_of(ts.begin(), ts.end(), [](int x) {
                return valid_tok(x) && x != vision_start && x != vision_end && x != image_pad &&
                       x != video_pad;
            }))
            throw std::invalid_argument("Invalid tokenized video timestamp");
        for (int const tok : ts)
            push_text(p, tok);
        push_text(p, vision_start);
        push_plane(p, {id, h, w, mi, t * h * w});
        push_text(p, vision_end);
    }
}
}

int decoder_media_feature_rows(const DecoderMediaLayout& m) {
    if (m.temporal_pairs < 1 || m.patch_height < 2 || m.patch_width < 2 ||
        m.patch_height % 2 != 0 || m.patch_width % 2 != 0)
        throw std::invalid_argument("Media grid requires positive pairs and even spatial axes");
    const int h = m.patch_height / 2;
    const int w = m.patch_width / 2;
    if (h > kContext / w || m.temporal_pairs > kContext / (h * w))
        throw std::invalid_argument("Media grid exceeds the checkpoint context");
    return m.temporal_pairs * h * w;
}

MultimodalPrompt prepare_multimodal_prompt(const std::vector<int>& tmpl,
                                           const std::vector<DecoderMediaLayout>& media) {
    if (tmpl.empty() || tmpl.size() > kContext || media.empty() || media.size() > tmpl.size())
        throw std::invalid_argument("Invalid multimodal prompt or media count");
    MultimodalPrompt p;
    p.token_ids.reserve(tmpl.size());
    p.positions.reserve(tmpl.size());
    std::size_t mi = 0;
    for (std::size_t i = 0; i < tmpl.size(); ++i) {
        const int id = tmpl[i];
        if (!valid_tok(id))
            throw std::invalid_argument("Invalid token in multimodal template");
        if (id != image_pad && id != video_pad) {
            push_text(p, id);
            continue;
        }
        if (i == 0 || i + 1 == tmpl.size() || tmpl[i - 1] != vision_start ||
            tmpl[i + 1] != vision_end || mi == media.size())
            throw std::invalid_argument("Media placeholder must match one wrapped media item");
        append_media(p, id, media[mi], mi);
        ++mi;
    }
    if (mi != media.size())
        throw std::invalid_argument("Media item has no corresponding placeholder");
    return p;
}
}
