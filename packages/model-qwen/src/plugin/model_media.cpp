#include "sglang/model_qwen/detail/plugin/model_media.h"
#include "sglang/model_qwen/detail/plugin/model_state.h"

#include "sglang/media_preprocess.h"

#include <charconv>
#include <limits>
#include <span>

namespace sglang::model_qwen {
namespace {

MediaPatches prepare_patches(const SglangModelRgbV1& in) {
    DecodedRgb rgb{in.pixels, in.pixel_bytes, in.height, in.width, 1};
    if (in.kind == SGLANG_MODEL_IMAGE)
        return preprocess_image(rgb);
    if (in.kind != SGLANG_MODEL_VIDEO || in.source_indices.size > std::numeric_limits<int>::max())
        throw std::invalid_argument("Invalid model media source");
    const std::span idx(in.source_indices.data, in.source_indices.size);
    rgb.frame_count = static_cast<int>(idx.size());
    return preprocess_video(rgb, {in.source_frame_count, in.source_fps, {idx.begin(), idx.end()}},
                            VideoPreprocess::Checkpoint);
}
}

DecoderMediaLayout media_layout(const SglangModelMediaPartV1& part) {
    if (part.kind != SGLANG_MODEL_IMAGE && part.kind != SGLANG_MODEL_VIDEO)
        throw std::invalid_argument("Invalid media kind");
    DecoderMediaLayout out{
        static_cast<DecoderMediaKind>(part.kind),
        part.temporal_pairs,
        part.patch_height,
        part.patch_width,
        {},
    };
    out.video_timestamp_tokens.reserve(part.video_timestamp_count);
    for (const auto& t : std::span(part.video_timestamps, part.video_timestamp_count))
        out.video_timestamp_tokens.emplace_back(t.data, t.data + t.size);
    return out;
}

int prepare_rgb(void* inst, const SglangModelRgbV1* in, SglangModelPreparedMediaSinkV1 sink,
                void* out, SglangErrorV1* err) {
    try {
        const auto patches = prepare_patches(*in);
        std::vector<std::vector<TokenId>> timestamps;
        std::vector<SglangModelTokensV1> times;
        timestamps.reserve(patches.timestamps_seconds.size());
        times.reserve(patches.timestamps_seconds.size());
        if (!patches.timestamps_seconds.empty()) {
            const auto& tok = static_cast<State*>(inst)->tokenizer();
            for (const double sec : patches.timestamps_seconds) {
                char buf[128];
                const auto r =
                    std::to_chars(buf, buf + sizeof(buf), sec, std::chars_format::fixed, 1);
                if (r.ec != std::errc{})
                    throw std::invalid_argument("Invalid media timestamp");
                std::string s(1, '<');
                s.append(buf, r.ptr);
                s += " seconds>";
                timestamps.push_back(tok.encode(s));
                times.push_back(ids(timestamps.back()));
            }
        }
        const SglangModelMediaPartV1 part{
            in->kind,     patches.grid_thw[0], patches.grid_thw[1],   patches.grid_thw[2],
            times.data(), times.size(),        patches.pixels.data(), patches.pixels.size(),
        };
        return delivery(sink(out, &part), err);
    } catch (...) {
        return current_exception(err);
    }
}

int expand_media([[maybe_unused]] const void* model, SglangModelTokensV1 prompt,
                 const SglangModelMediaPartV1* media, size_t n, SglangModelTokenSinkV1 sink,
                 void* out, SglangErrorV1* err) {
    try {
        std::vector<DecoderMediaLayout> layouts;
        layouts.reserve(n);
        for (const auto& part : std::span(media, n))
            layouts.push_back(media_layout(part));
        const auto exp =
            prepare_multimodal_prompt({prompt.data, prompt.data + prompt.size}, layouts);
        return delivery(sink(out, {exp.token_ids.data(), exp.token_ids.size()}), err);
    } catch (...) {
        return current_exception(err);
    }
}

size_t media_count(const SglangModelMediaV1* m) {
    return m->count(m);
}
const SglangModelMediaInfoV1* media_info(const SglangModelMediaV1* m, size_t i) {
    return m->info(m, i);
}
void media_release(SglangModelMediaV1* m) {
    if (m != nullptr)
        m->release(m);
}
}
