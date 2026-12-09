#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace sglang::serving_http {

inline constexpr int min_media_dimension = 16;
inline constexpr int max_media_dimension = 1024;
inline constexpr int max_selected_frames = 32;

struct VideoMetadata {
    int source_frame_count = 0;
    double source_fps = 0;
    std::vector<int> frame_indices;
};

struct DecodedMedia {
    int height = 0;
    int width = 0;
    std::vector<std::uint8_t> rgb;
    VideoMetadata video;
};

struct ImageDecodeLimits {
    std::uint32_t min_dimension = min_media_dimension;
    std::uint32_t max_dimension = max_media_dimension;
    std::size_t max_pixels = static_cast<std::size_t>(max_media_dimension) * max_media_dimension;
    bool normalize_display = false;
};

void validate_image_dimensions(std::uint32_t height, std::uint32_t width, ImageDecodeLimits limits);
DecodedMedia decode_png(const std::vector<std::uint8_t>& bytes, ImageDecodeLimits limits);
DecodedMedia decode_jpeg(const std::vector<std::uint8_t>& bytes, ImageDecodeLimits limits);
DecodedMedia decode_mp4(const std::vector<std::uint8_t>& bytes, int selected_frames);
void normalize_image_orientation(DecodedMedia& image, std::span<const std::uint8_t> exif);

}
