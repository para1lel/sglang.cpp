#include "sglang/serving_http/media_codec.h"
#include <array>
#include <cstdio>
#include <cstring>
#include <jerror.h>
#include <jpeglib.h>
#include <stdexcept>

namespace sglang::serving_http {
namespace {

constexpr auto chk = [](bool ok, const char* m) {
    if (!ok)
        throw std::invalid_argument(m);
};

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

[[noreturn]] void fail(j_common_ptr d) {
    std::array<char, JMSG_LENGTH_MAX> msg{};
    d->err->format_message(d, msg.data());
    throw std::invalid_argument(msg.data());
}

void emit(j_common_ptr d, int level) {
    if (level < 0 && d->err->msg_code == JWRN_JPEG_EOF)
        fail(d);
}

}

DecodedMedia decode_jpeg(const std::vector<std::uint8_t>& bytes, ImageDecodeLimits limits) {
    chk(bytes.size() >= 3 && bytes[0] == 0xff && bytes[1] == 0xd8 && bytes[2] == 0xff,
        "Invalid JPEG image");
    JpegImage img;
    auto& dec = img.decoder;
    dec.err = jpeg_std_error(&img.error);
    dec.err->error_exit = fail;
    dec.err->emit_message = emit;
    jpeg_create_decompress(&dec);
    jpeg_mem_src(&dec, bytes.data(), bytes.size());
    if (limits.normalize_display)
        jpeg_save_markers(&dec, JPEG_APP0 + 1, 0xffff);
    chk(jpeg_read_header(&dec, TRUE) == JPEG_HEADER_OK, "Invalid JPEG header");
    validate_image_dimensions(dec.image_height, dec.image_width, limits);
    const bool cmyk = dec.jpeg_color_space == JCS_CMYK || dec.jpeg_color_space == JCS_YCCK;
    dec.out_color_space = cmyk ? JCS_CMYK : JCS_RGB;
    chk(jpeg_start_decompress(&dec) != 0, "Invalid JPEG pixels");
    const auto h = dec.output_height;
    const auto w = dec.output_width;
    auto& res = img.decoded;
    res.height = static_cast<int>(h);
    res.width = static_cast<int>(w);
    res.rgb.resize(static_cast<std::size_t>(h) * w * 3);
    if (cmyk)
        img.cmyk.resize(static_cast<std::size_t>(w) * 4);
    while (dec.output_scanline < dec.output_height) {
        auto* rgb = res.rgb.data() + (static_cast<std::size_t>(dec.output_scanline) * w * 3);
        auto* row = cmyk ? img.cmyk.data() : rgb;
        chk(jpeg_read_scanlines(&dec, &row, 1) == 1, "Invalid JPEG pixels");
        if (cmyk)
            for (std::size_t x = 0; x < w; ++x)
                for (std::size_t c = 0; c < 3; ++c)
                    rgb[(x * 3) + c] = static_cast<std::uint8_t>(
                        ((row[(x * 4) + c] * row[(x * 4) + 3]) + 127) / 255);
    }
    if (limits.normalize_display)
        for (const auto* m = dec.marker_list; m != nullptr; m = m->next) {
            constexpr unsigned char kExif[]{'E', 'x', 'i', 'f', 0, 0};
            if (m->data_length > sizeof(kExif) && std::memcmp(m->data, kExif, sizeof(kExif)) == 0) {
                normalize_image_orientation(
                    res, {m->data + sizeof(kExif), m->data_length - sizeof(kExif)});
                break;
            }
        }
    chk(jpeg_finish_decompress(&dec) != 0, "Invalid JPEG image");
    return std::move(res);
}

}
