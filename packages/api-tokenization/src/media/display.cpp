#include "sglang/api_protocols/detail/media_codec.h"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace sglang::server {
namespace {

int exif_orientation(std::span<const std::uint8_t> exif) {
    if (exif.size() < 8) {
        return 1;
    }
    const bool little = exif[0] == 'I' && exif[1] == 'I';
    if (!little && (exif[0] != 'M' || exif[1] != 'M')) {
        return 1;
    }
    const auto u16 = [little, exif](std::size_t offset) {
        return static_cast<std::uint32_t>(exif[offset + little]) << 8 | exif[offset + !little];
    };
    const auto u32 = [little, u16](std::size_t offset) {
        const std::size_t high = little ? offset + 2 : offset;
        const std::size_t low = little ? offset : offset + 2;
        return (u16(high) << 16) | u16(low);
    };
    if (u16(2) != 42) {
        return 1;
    }
    const std::size_t directory = u32(4);
    if (directory < 8 || directory > exif.size() - 2) {
        return 1;
    }
    const auto entries = u16(directory);
    if (entries > (exif.size() - directory - 2) / 12) {
        return 1;
    }
    for (std::size_t i = 0; i < entries; ++i) {
        const auto entry = directory + 2 + (i * 12);
        if (u16(entry) == 0x112 && u16(entry + 2) == 3 && u32(entry + 4) == 1) {
            const auto orientation = u16(entry + 8);
            return orientation >= 1 && orientation <= 8 ? static_cast<int>(orientation) : 1;
        }
    }
    return 1;
}

}

void validate_image_dimensions(std::uint32_t height, std::uint32_t width,
                               ImageDecodeLimits limits) {
    if (height < limits.min_dimension || height > limits.max_dimension ||
        width < limits.min_dimension || width > limits.max_dimension ||
        static_cast<std::size_t>(height) * width > limits.max_pixels) {
        throw std::invalid_argument("Image dimensions exceed the decoded image limits");
    }
}

void normalize_image_orientation(DecodedMedia& image, std::span<const std::uint8_t> exif) {
    const int orientation = exif_orientation(exif);
    if (orientation == 1) {
        return;
    }
    const bool transposed = orientation >= 5;
    constexpr std::array flip_horizontal{false, false, true, true, false, false, true, true, false};
    constexpr std::array flip_vertical{false, false, false, true, true, false, false, true, true};
    const bool flip_x = flip_horizontal[orientation];
    const bool flip_y = flip_vertical[orientation];
    const int width = transposed ? image.height : image.width;
    const int height = transposed ? image.width : image.height;
    std::vector<std::uint8_t> transposed_rgb;
    if (transposed) {
        transposed_rgb.resize(image.rgb.size());
    }
    for (int y = 0; y < image.height; ++y) {
        for (int x = 0; x < image.width; ++x) {
            const int tx = transposed ? y : x;
            const int ty = transposed ? x : y;
            const auto source = ((static_cast<std::size_t>(y) * image.width) + x) * 3;
            const auto row = static_cast<std::size_t>(flip_y ? height - 1 - ty : ty);
            const auto column = flip_x ? width - 1 - tx : tx;
            const auto destination = ((row * width) + column) * 3;
            if (transposed) {
                std::copy_n(image.rgb.data() + source, 3, transposed_rgb.data() + destination);
            } else if (source < destination) {
                std::swap_ranges(image.rgb.data() + source, image.rgb.data() + source + 3,
                                 image.rgb.data() + destination);
            }
        }
    }
    if (transposed) {
        image.rgb = std::move(transposed_rgb);
        image.width = width;
        image.height = height;
    }
}

}
