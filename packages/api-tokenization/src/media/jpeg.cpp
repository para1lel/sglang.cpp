#include "sglang/api_protocols/detail/media_codec.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include <jerror.h>
#include <jpeglib.h>

namespace sglang::server {
namespace {

struct JpegImage {
    jpeg_error_mgr error{};
    jpeg_decompress_struct decoder{};
    DecodedMedia decoded;
    std::vector<std::uint8_t> cmyk;

    JpegImage() = default;
    JpegImage(const JpegImage&) = delete;
    JpegImage& operator=(const JpegImage&) = delete;
    JpegImage(JpegImage&&) = delete;
    JpegImage& operator=(JpegImage&&) = delete;

    ~JpegImage() {
        jpeg_destroy_decompress(&decoder);
    }
};

[[noreturn]] void fail(j_common_ptr decoder) {
    std::array<char, JMSG_LENGTH_MAX> message{};
    decoder->err->format_message(decoder, message.data());
    throw std::invalid_argument(message.data());
}

void emit(j_common_ptr decoder, int level) {
    if (level < 0 && decoder->err->msg_code == JWRN_JPEG_EOF) {
        fail(decoder);
    }
}

void decode_rows(JpegImage& image, bool cmyk) {
    auto& decoder = image.decoder;
    const auto width = decoder.output_width;
    while (decoder.output_scanline < decoder.output_height) {
        const auto offset = static_cast<std::size_t>(decoder.output_scanline) * width * 3;
        auto* rgb = image.decoded.rgb.data() + offset;
        auto* row = cmyk ? image.cmyk.data() : rgb;
        if (jpeg_read_scanlines(&decoder, &row, 1) != 1) {
            throw std::invalid_argument("Invalid JPEG pixels");
        }
        if (cmyk) {
            for (std::size_t x = 0; x < width; ++x) {
                const auto* pixel = row + (x * 4);
                auto* output = rgb + (x * 3);
                for (std::size_t c = 0; c < 3; ++c) {
                    const unsigned value = pixel[c] * pixel[3];
                    output[c] = static_cast<std::uint8_t>((value + 127) / 255);
                }
            }
        }
    }
}

}

DecodedMedia decode_jpeg(const std::vector<std::uint8_t>& bytes, ImageDecodeLimits limits) {
    if (bytes.size() < 3 || bytes[0] != 0xff || bytes[1] != 0xd8 || bytes[2] != 0xff) {
        throw std::invalid_argument("Invalid JPEG image");
    }
    JpegImage image;
    auto& decoder = image.decoder;
    decoder.err = jpeg_std_error(&image.error);
    decoder.err->error_exit = fail;
    decoder.err->emit_message = emit;
    jpeg_create_decompress(&decoder);
    jpeg_mem_src(&decoder, bytes.data(), bytes.size());
    if (limits.normalize_display) {
        jpeg_save_markers(&decoder, JPEG_APP0 + 1, 0xffff);
    }
    if (jpeg_read_header(&decoder, TRUE) != JPEG_HEADER_OK) {
        throw std::invalid_argument("Invalid JPEG header");
    }
    validate_image_dimensions(decoder.image_height, decoder.image_width, limits);
    const bool cmyk = decoder.jpeg_color_space == JCS_CMYK || decoder.jpeg_color_space == JCS_YCCK;
    decoder.out_color_space = cmyk ? JCS_CMYK : JCS_RGB;
    if (jpeg_start_decompress(&decoder) == 0) {
        throw std::invalid_argument("Invalid JPEG pixels");
    }
    const auto height = decoder.output_height;
    const auto width = decoder.output_width;
    auto& result = image.decoded;
    result.height = static_cast<int>(height);
    result.width = static_cast<int>(width);
    result.rgb.resize(static_cast<std::size_t>(height) * width * 3);
    if (cmyk) {
        image.cmyk.resize(static_cast<std::size_t>(width) * 4);
    }
    decode_rows(image, cmyk);
    if (limits.normalize_display) {
        for (const auto* marker = decoder.marker_list; marker != nullptr; marker = marker->next) {
            constexpr unsigned char exif_header[]{'E', 'x', 'i', 'f', 0, 0};
            if (marker->data_length > sizeof(exif_header) &&
                std::memcmp(marker->data, exif_header, sizeof(exif_header)) == 0) {
                normalize_image_orientation(result, {marker->data + sizeof(exif_header),
                                                     marker->data_length - sizeof(exif_header)});
                break;
            }
        }
    }
    if (jpeg_finish_decompress(&decoder) == 0) {
        throw std::invalid_argument("Invalid JPEG image");
    }
    return std::move(result);
}

}
