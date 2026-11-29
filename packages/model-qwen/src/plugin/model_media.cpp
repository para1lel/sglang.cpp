#include "sglang/model_qwen/detail/plugin/model_media.h"
#include "sglang/model_qwen/detail/plugin/model_state.h"

#include "sglang/media_preprocess.h"

#include <charconv>
#include <limits>
#include <span>

namespace sglang::model_qwen {
namespace {

std::vector<TokenId> timestamp(const Tokenizer& tokenizer, double seconds) {
    char digits[128];
    const auto result =
        std::to_chars(digits, digits + sizeof(digits), seconds, std::chars_format::fixed, 1);
    if (result.ec != std::errc{}) {
        throw std::invalid_argument("Invalid media timestamp");
    }
    std::string text(1, '<');
    text.append(digits, result.ptr);
    text += " seconds>";
    return tokenizer.encode(text);
}

MediaPatches prepare(const SglangModelRgbV1& input) {
    DecodedRgb rgb{input.pixels, input.pixel_bytes, input.height, input.width, 1};
    if (input.kind == SGLANG_MODEL_IMAGE) {
        return preprocess_image(rgb);
    }
    if (input.kind != SGLANG_MODEL_VIDEO ||
        input.source_indices.size > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("Invalid model media source");
    }
    const std::span indices(input.source_indices.data, input.source_indices.size);
    rgb.frame_count = static_cast<int>(indices.size());
    const VideoMetadata metadata{
        input.source_frame_count,
        input.source_fps,
        {indices.begin(), indices.end()},
    };
    return preprocess_video(rgb, metadata, VideoPreprocess::Checkpoint);
}

}

DecoderMediaLayout media_layout(const SglangModelMediaPartV1& part) {
    if (part.kind != SGLANG_MODEL_IMAGE && part.kind != SGLANG_MODEL_VIDEO) {
        throw std::invalid_argument("Invalid media kind");
    }
    DecoderMediaLayout layout{
        static_cast<DecoderMediaKind>(part.kind),
        part.temporal_pairs,
        part.patch_height,
        part.patch_width,
        {},
    };
    layout.video_timestamp_tokens.reserve(part.video_timestamp_count);
    for (const auto& time : std::span(part.video_timestamps, part.video_timestamp_count)) {
        const std::span tokens(time.data, time.size);
        layout.video_timestamp_tokens.emplace_back(tokens.begin(), tokens.end());
    }
    return layout;
}

int prepare_rgb(void* instance, const SglangModelRgbV1* input, SglangModelPreparedMediaSinkV1 sink,
                void* output, SglangErrorV1* error) {
    try {
        const auto patches = prepare(*input);
        std::vector<std::vector<TokenId>> timestamps;
        std::vector<SglangModelTokensV1> times;
        timestamps.reserve(patches.timestamps_seconds.size());
        times.reserve(patches.timestamps_seconds.size());
        if (!patches.timestamps_seconds.empty()) {
            const auto& tokenizer = static_cast<State*>(instance)->tokenizer();
            for (const double seconds : patches.timestamps_seconds) {
                timestamps.push_back(timestamp(tokenizer, seconds));
                times.push_back(ids(timestamps.back()));
            }
        }
        const SglangModelMediaPartV1 part{
            input->kind,  patches.grid_thw[0], patches.grid_thw[1],   patches.grid_thw[2],
            times.data(), times.size(),        patches.pixels.data(), patches.pixels.size(),
        };
        return delivery(sink(output, &part), error);
    } catch (...) {
        return current_exception(error);
    }
}

int expand_media([[maybe_unused]] const void* instance, SglangModelTokensV1 prompt,
                 const SglangModelMediaPartV1* media, size_t count, SglangModelTokenSinkV1 sink,
                 void* output, SglangErrorV1* error) {
    try {
        std::vector<DecoderMediaLayout> layouts;
        layouts.reserve(count);
        for (const auto& part : std::span(media, count)) {
            layouts.push_back(media_layout(part));
        }
        const std::span tokens(prompt.data, prompt.size);
        const auto expanded = prepare_multimodal_prompt({tokens.begin(), tokens.end()}, layouts);
        return delivery(sink(output, {expanded.token_ids.data(), expanded.token_ids.size()}),
                        error);
    } catch (...) {
        return current_exception(error);
    }
}

size_t media_count(const SglangModelMediaV1* media) {
    return media->count(media);
}

const SglangModelMediaInfoV1* media_info(const SglangModelMediaV1* media, size_t index) {
    return media->info(media, index);
}

void media_release(SglangModelMediaV1* media) {
    if (media != nullptr) {
        media->release(media);
    }
}

}
