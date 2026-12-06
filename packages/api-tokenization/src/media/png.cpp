#include "sglang/api_protocols/detail/media_codec.h"

#include <array>
#include <png.h>
#include <cstring>
#include <optional>
#include <stdexcept>

namespace sglang::server {
namespace {

struct PngImage {
    png_image header{};
    PngImage() {
        header.version = PNG_IMAGE_VERSION;
    }

    PngImage(const PngImage&) = delete;
    PngImage& operator=(const PngImage&) = delete;
    PngImage(PngImage&&) = delete;
    PngImage& operator=(PngImage&&) = delete;

    ~PngImage() {
        png_image_free(&header);
    }
};

std::uint32_t big_endian(const std::uint8_t* bytes) {
    return (static_cast<std::uint32_t>(bytes[0]) << 24) |
           (static_cast<std::uint32_t>(bytes[1]) << 16) |
           (static_cast<std::uint32_t>(bytes[2]) << 8) | static_cast<std::uint32_t>(bytes[3]);
}

std::span<const std::uint8_t> png_exif(std::span<const std::uint8_t> bytes) {
    bytes = bytes.subspan(8);
    while (bytes.size() >= 12) {
        const std::size_t length = big_endian(bytes.data());
        if (length > bytes.size() - 12) {
            break;
        }
        if (std::memcmp(bytes.data() + 4, "eXIf", 4) == 0) {
            return bytes.subspan(8, length);
        }
        bytes = bytes.subspan(length + 12);
    }
    return {};
}

struct PngReader {
    png_structp decoder = nullptr;
    png_infop info = nullptr;
    std::span<const std::uint8_t> input;
    std::vector<std::uint8_t> samples;
    std::vector<png_bytep> rows;

    explicit PngReader(std::span<const std::uint8_t> bytes) : input(bytes) {
    }

    PngReader(const PngReader&) = delete;
    PngReader& operator=(const PngReader&) = delete;
    PngReader(PngReader&&) = delete;
    PngReader& operator=(PngReader&&) = delete;

    ~PngReader() {
        png_destroy_read_struct(&decoder, &info, nullptr);
    }
};

void read_png(png_structp decoder, png_bytep output, png_size_t size) {
    auto& input = static_cast<PngReader*>(png_get_io_ptr(decoder))->input;
    if (size > input.size()) {
        throw std::invalid_argument("Truncated PNG");
    }
    std::memcpy(output, input.data(), size);
    input = input.subspan(size);
}

struct PngLayout {
    std::optional<std::array<std::uint8_t, 3>> transparent;
    bool gray16;
};

PngLayout configure_samples(png_structp decoder, png_infop info) {
    const auto color = png_get_color_type(decoder, info);
    const auto depth = png_get_bit_depth(decoder, info);
    const bool palette = color == PNG_COLOR_TYPE_PALETTE;
    const bool gray16 = color == PNG_COLOR_TYPE_GRAY && depth == 16;
    const bool has_transparency = png_get_valid(decoder, info, PNG_INFO_tRNS) != 0;
    std::optional<std::array<std::uint8_t, 3>> transparent;
    if (palette) {
        png_set_palette_to_rgb(decoder);
        if (has_transparency) {
            png_set_tRNS_to_alpha(decoder);
        }
    } else if (has_transparency) {
        png_color_16p key = nullptr;
        png_get_tRNS(decoder, info, nullptr, nullptr, &key);
        const auto gray = static_cast<std::uint8_t>(depth == 1 ? key->gray * 255 : key->gray);
        transparent = color == PNG_COLOR_TYPE_GRAY ? std::array{gray, gray, gray}
                                                   : std::array{
                                                         static_cast<std::uint8_t>(key->red),
                                                         static_cast<std::uint8_t>(key->green),
                                                         static_cast<std::uint8_t>(key->blue),
                                                     };
    }
    if (!gray16 && (color & PNG_COLOR_MASK_COLOR) == 0) {
        if (depth < 8) {
            png_set_expand_gray_1_2_4_to_8(decoder);
        }
        png_set_gray_to_rgb(decoder);
    }
    if (depth == 16 && !gray16) {
        png_set_strip_16(decoder);
    }
    if (!gray16 && (color & PNG_COLOR_MASK_ALPHA) == 0 && !(palette && has_transparency)) {
        png_set_filler(decoder, 255, PNG_FILLER_AFTER);
    }
    return {transparent, gray16};
}

std::vector<std::uint8_t> composite_white(std::vector<std::uint8_t> samples, PngLayout layout) {
    const auto [transparent, gray16] = layout;
    const std::size_t stride = gray16 ? 2 : 4;
    const auto count = samples.size() / stride;
    const auto* source = samples.data();
    auto rgb = gray16 ? std::vector<std::uint8_t>(count * 3) : std::move(samples);
    for (std::size_t pixel = 0; pixel < count; ++pixel) {
        const auto* input = source + (pixel * stride);
        const auto gray = input[0] == 0 ? input[1] : std::uint8_t{255};
        const auto channels =
            gray16 ? std::array{gray, gray, gray} : std::array{input[0], input[1], input[2]};
        const unsigned opacity = gray16 ? 255 : input[3];
        const unsigned alpha = transparent == channels ? 0 : opacity;
        auto* output = rgb.data() + (pixel * 3);
        for (int channel = 0; channel < 3; ++channel) {
            const unsigned value = (channels[channel] * alpha) + (255 * (255 - alpha));
            output[channel] = static_cast<std::uint8_t>((value + 127) / 255);
        }
    }
    rgb.resize(count * 3);
    return rgb;
}

DecodedMedia decode_display_png(std::span<const std::uint8_t> bytes, int height, int width) {
    PngReader reader(bytes);
    reader.decoder = png_create_read_struct(
        PNG_LIBPNG_VER_STRING, nullptr,
        [](png_structp, png_const_charp) { throw std::invalid_argument("Invalid PNG pixels"); },
        [](png_structp, png_const_charp) {});
    if (reader.decoder != nullptr) {
        reader.info = png_create_info_struct(reader.decoder);
    }
    if (reader.info == nullptr) {
        throw std::runtime_error("Unable to create PNG decoder");
    }
    auto* const decoder = reader.decoder;
    auto* const info = reader.info;
    png_set_read_fn(decoder, &reader, read_png);
    png_read_info(decoder, info);
    const auto layout = configure_samples(decoder, info);
    png_set_interlace_handling(decoder);
    png_read_update_info(decoder, info);
    const std::size_t stride = layout.gray16 ? 2 : 4;
    const auto row_bytes = png_get_rowbytes(decoder, info);
    if (row_bytes != static_cast<std::size_t>(width) * stride) {
        throw std::invalid_argument("Invalid PNG row layout");
    }
    reader.samples.resize(row_bytes * height);
    reader.rows.resize(height);
    for (int y = 0; y < height; ++y) {
        reader.rows[y] = reader.samples.data() + (row_bytes * y);
    }
    png_read_image(decoder, reader.rows.data());
    png_read_end(decoder, info);
    DecodedMedia decoded{height, width, composite_white(std::move(reader.samples), layout), {}};
    normalize_image_orientation(decoded, png_exif(bytes));
    return decoded;
}

}

DecodedMedia decode_png(const std::vector<std::uint8_t>& bytes, ImageDecodeLimits limits) {
    PngImage image;
    auto& header = image.header;
    if (bytes.size() < 33 || (png_sig_cmp(bytes.data(), 0, 8) != 0) ||
        big_endian(bytes.data() + 8) != 13 || std::memcmp(bytes.data() + 12, "IHDR", 4) != 0) {
        throw std::invalid_argument("Invalid PNG image");
    }
    const auto width = big_endian(bytes.data() + 16);
    const auto height = big_endian(bytes.data() + 20);
    validate_image_dimensions(height, width, limits);
    if (limits.normalize_display) {
        return decode_display_png(bytes, static_cast<int>(height), static_cast<int>(width));
    }
    if ((png_image_begin_read_from_memory(&header, bytes.data(), bytes.size()) == 0) ||
        header.width != width || header.height != height) {
        throw std::invalid_argument("Invalid PNG header");
    }
    header.format = PNG_FORMAT_RGBA;
    std::vector<std::uint8_t> rgba(PNG_IMAGE_SIZE(header));
    if (png_image_finish_read(&header, nullptr, rgba.data(), 0, nullptr) == 0) {
        throw std::invalid_argument("Invalid PNG pixels");
    }
    DecodedMedia decoded{static_cast<int>(header.height), static_cast<int>(header.width), {}, {}};
    decoded.rgb.reserve(rgba.size() / 4 * 3);
    for (std::size_t offset = 0; offset < rgba.size(); offset += 4) {
        decoded.rgb.insert(decoded.rgb.end(), rgba.data() + offset, rgba.data() + offset + 3);
    }
    return decoded;
}

}
