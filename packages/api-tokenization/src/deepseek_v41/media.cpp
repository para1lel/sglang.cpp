#include "sglang/api_protocols/detail/deepseek_v41_chat.h"
#include "sglang/api_protocols/detail/deepseek_v41_media.h"
#include "sglang/media_resize.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <span>
#include <stdexcept>

namespace sglang::deepseek_v41 {
namespace {

using media_detail::Size;

constexpr int min_pixels = 295936;
constexpr int merged_cell = image_patch_edge * image_downsample_ratio;
constexpr int patch_values = 3 * image_patch_edge * image_patch_edge;
constexpr auto max_resize_bytes = 128 * std::size_t{1024} * 1024;

int merged_extent(int patches) {
    return (patches + image_downsample_ratio - 1) / image_downsample_ratio;
}

Size fit_token_budget(Size source) {
    const double ratio = static_cast<double>(source.height) / source.width;
    const double width = std::sqrt(((image_max_span_tokens - 2) / ratio) + 0.25) - 0.5;
    const double height = width * ratio;
    if (width < 1.0) {
        return {(image_max_span_tokens - 2) / 2 * merged_cell, merged_cell};
    }
    if (height < 1.0) {
        return {merged_cell, (image_max_span_tokens - 3) * merged_cell};
    }
    const double scale = std::min(std::floor(width) * merged_cell / source.width,
                                  std::floor(height) * merged_cell / source.height);
    return {
        static_cast<int>(source.height * scale / image_patch_edge) * image_patch_edge,
        static_cast<int>(source.width * scale / image_patch_edge) * image_patch_edge,
    };
}

Size target_size(Size source) {
    const auto pixels = static_cast<std::size_t>(source.height) * source.width;
    if (pixels < min_pixels) {
        const double scale = std::sqrt(min_pixels / static_cast<double>(pixels));
        source = {static_cast<int>(source.height * scale), static_cast<int>(source.width * scale)};
    }
    const Size aligned{
        (source.height + image_patch_edge - 1) / image_patch_edge * image_patch_edge,
        (source.width + image_patch_edge - 1) / image_patch_edge * image_patch_edge,
    };
    const auto span =
        image_span_tokens(aligned.height / image_patch_edge, aligned.width / image_patch_edge);
    return span > image_max_span_tokens ? fit_token_budget(source) : aligned;
}

int round_even(double value) {
    const int whole = static_cast<int>(value);
    const double fraction = value - whole;
    return whole + static_cast<int>(fraction > 0.5 || (fraction == 0.5 && whole % 2 != 0));
}

Size contain(Size source, Size target) {
    const double image_ratio = static_cast<double>(source.width) / source.height;
    const double target_ratio = static_cast<double>(target.width) / target.height;
    if (image_ratio > target_ratio) {
        target.height =
            round_even(static_cast<double>(source.height) / source.width * target.width);
    } else if (image_ratio < target_ratio) {
        target.width =
            round_even(static_cast<double>(source.width) / source.height * target.height);
    }
    if (target.height < 1 || target.width < 1) {
        throw std::invalid_argument("Image aspect ratio is too extreme to resize");
    }
    return target;
}

constexpr auto normalized_rgb = [] {
    std::array<float, 256> values{};
    for (std::size_t byte = 0; byte < values.size(); ++byte) {
        const float normalized = ((static_cast<float>(byte) / 255.0F) - 0.5F) / 0.5F;
        const auto bits = std::bit_cast<std::uint32_t>(normalized);
        const auto rounded = bits + 0x7fffU + ((bits >> 16U) & 1U);
        values[byte] = std::bit_cast<float>(rounded & 0xffff0000U);
    }
    return values;
}();

std::vector<float> image_patches(const std::uint8_t* pixels, Size source, Size target) {
    const auto contained = contain(source, target);
    const auto top = round_even((target.height - contained.height) * 0.5);
    const auto left = round_even((target.width - contained.width) * 0.5);
    media_detail::Resize resize(source, contained, media_detail::ResizeFilter::PillowBicubic,
                                max_resize_bytes);
    const auto* rgb = resize.apply(pixels);
    const auto count = media_detail::rgb_bytes(target);
    std::vector<float> patches(count, normalized_rgb[127]);
    const int patch_width = target.width / image_patch_edge;
    for (int row = 0; row < contained.height; ++row) {
        const int y = row + top;
        for (int column = 0; column < contained.width; ++column) {
            const int x = column + left;
            const auto patch_row = static_cast<std::size_t>(y / image_patch_edge) * patch_width;
            const auto patch = patch_row + (x / image_patch_edge);
            const auto row_in_patch = (y % image_patch_edge) * image_patch_edge;
            const auto in_patch = row_in_patch + (x % image_patch_edge);
            const auto pixel_row = static_cast<std::size_t>(row) * contained.width;
            const auto pixel = (pixel_row + column) * 3;
            const auto patch_offset = (patch * patch_values) + in_patch;
            for (std::size_t channel = 0; channel < 3; ++channel) {
                const auto offset = patch_offset + (channel * image_patch_edge * image_patch_edge);
                patches[offset] = normalized_rgb[rgb[pixel + channel]];
            }
        }
    }
    return patches;
}

bool valid_source(const SglangModelRgbV1& input) {
    if (input.kind != SGLANG_MODEL_IMAGE || input.pixels == nullptr || input.height < 1 ||
        input.height > image_max_source_dimension || input.width < 1 ||
        input.width > image_max_source_dimension || input.source_frame_count != 0 ||
        input.source_fps != 0 || input.source_indices.size != 0) {
        return false;
    }
    const auto pixels = static_cast<std::size_t>(input.height) * input.width;
    return pixels <= image_max_source_pixels && input.pixel_bytes == pixels * 3;
}

std::size_t prepared_span(const SglangModelMediaPartV1& part) {
    constexpr int max_patches = image_max_span_tokens * image_downsample_ratio;
    if (part.kind != SGLANG_MODEL_IMAGE || part.temporal_pairs != 1 || part.patch_height < 1 ||
        part.patch_height > max_patches || part.patch_width < 1 || part.patch_width > max_patches ||
        part.video_timestamp_count != 0 || part.patches == nullptr) {
        throw std::invalid_argument("Invalid DeepSeek-V4.1 image patch layout");
    }
    const auto span = image_span_tokens(part.patch_height, part.patch_width);
    const auto values =
        static_cast<std::size_t>(part.patch_height) * part.patch_width * patch_values;
    if (span > image_max_span_tokens || part.patch_count != values) {
        throw std::invalid_argument("Invalid DeepSeek-V4.1 image patch layout");
    }
    return span;
}

int prepare_image_rgb([[maybe_unused]] auto* model, const SglangModelRgbV1* input,
                      SglangModelPreparedMediaSinkV1 sink, void* output, SglangErrorV1* error) {
    try {
        if (input == nullptr || !valid_source(*input)) {
            throw std::invalid_argument("Expected a bounded RGB8 image for DeepSeek-V4.1");
        }
        const Size source{input->height, input->width};
        const auto target = target_size(source);
        const int height = target.height / image_patch_edge;
        const int width = target.width / image_patch_edge;
        if (height < 1 || width < 1 || image_span_tokens(height, width) > image_max_span_tokens) {
            throw std::invalid_argument("Image dimensions do not fit the DeepSeek-V4.1 token grid");
        }
        const auto patches = image_patches(input->pixels, source, target);
        const SglangModelMediaPartV1 part{
            SGLANG_MODEL_IMAGE, 1, height, width, nullptr, 0, patches.data(), patches.size(),
        };
        return delivered(error, sink(output, &part));
    } catch (const std::exception&) {
        return current_exception(error);
    }
}

}

std::size_t image_span_tokens(int patch_height, int patch_width) {
    const auto rows = static_cast<std::size_t>(merged_extent(patch_height));
    const auto columns = merged_extent(patch_width) + 1;
    return (rows * columns) + 2;
}

constinit const decltype(SglangModelV1::prepare_rgb) prepare_rgb = prepare_image_rgb<void>;

int expand_media([[maybe_unused]] const void* model, SglangModelTokensV1 input,
                 const SglangModelMediaPartV1* parts, std::size_t count,
                 SglangModelTokenSinkV1 sink, void* output, SglangErrorV1* error) {
    try {
        const std::span ids(input.data, input.size);
        if (static_cast<std::size_t>(std::ranges::count(ids, image_token_id)) != count) {
            throw std::invalid_argument(
                "Image placeholders do not match DeepSeek-V4.1 image inputs");
        }
        if (count == 0) {
            return delivered(error, sink(output, input));
        }
        std::vector<std::size_t> spans;
        spans.reserve(count);
        std::size_t expanded_size = ids.size() - count;
        for (const auto& part : std::span(parts, count)) {
            expanded_size += spans.emplace_back(prepared_span(part));
        }
        std::vector<std::int32_t> expanded;
        expanded.reserve(expanded_size);
        std::size_t next = 0;
        for (const auto id : ids) {
            if (id == image_token_id) {
                expanded.insert(expanded.end(), spans[next++], id);
            } else {
                expanded.push_back(id);
            }
        }
        return delivered(error, sink(output, {expanded.data(), expanded.size()}));
    } catch (const std::exception&) {
        return current_exception(error);
    }
}

}
