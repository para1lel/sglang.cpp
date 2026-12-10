#include "sglang/serving_http/media_codec.h"
#include <array>
#include <cstring>
#include <optional>
#include <png.h>
#include <stdexcept>

namespace sglang::serving_http {
namespace {

using IA = std::invalid_argument;
constexpr auto chk = [](bool ok, const char* m) {
    if (!ok)
        throw IA(m);
};
constexpr auto be32 = [](const std::uint8_t* b) {
    return (static_cast<std::uint32_t>(b[0]) << 24) | (static_cast<std::uint32_t>(b[1]) << 16) |
           (static_cast<std::uint32_t>(b[2]) << 8) | b[3];
};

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

struct PngReader {
    png_structp decoder = nullptr;
    png_infop info = nullptr;
    std::span<const std::uint8_t> input;
    std::vector<std::uint8_t> samples;
    std::vector<png_bytep> rows;
    explicit PngReader(std::span<const std::uint8_t> b) : input(b) {
    }
    PngReader(const PngReader&) = delete;
    PngReader& operator=(const PngReader&) = delete;
    PngReader(PngReader&&) = delete;
    PngReader& operator=(PngReader&&) = delete;
    ~PngReader() {
        png_destroy_read_struct(&decoder, &info, nullptr);
    }
};

std::span<const std::uint8_t> png_exif(std::span<const std::uint8_t> b) {
    for (b = b.subspan(8); b.size() >= 12;) {
        const std::size_t len = be32(b.data());
        if (len > b.size() - 12)
            break;
        if (std::memcmp(b.data() + 4, "eXIf", 4) == 0)
            return b.subspan(8, len);
        b = b.subspan(len + 12);
    }
    return {};
}

void read_png(png_structp dec, png_bytep out, png_size_t sz) {
    auto& in = static_cast<PngReader*>(png_get_io_ptr(dec))->input;
    chk(sz <= in.size(), "Truncated PNG");
    std::memcpy(out, in.data(), sz);
    in = in.subspan(sz);
}

struct PngLayout {
    std::optional<std::array<std::uint8_t, 3>> transparent;
    bool gray16 = false;
};

PngLayout configure_samples(png_structp dec, png_infop info) {
    const auto color = png_get_color_type(dec, info);
    const auto depth = png_get_bit_depth(dec, info);
    const bool pal = color == PNG_COLOR_TYPE_PALETTE;
    const bool gray16 = color == PNG_COLOR_TYPE_GRAY && depth == 16;
    const bool trns = png_get_valid(dec, info, PNG_INFO_tRNS) != 0;
    std::optional<std::array<std::uint8_t, 3>> transparent;
    if (pal) {
        png_set_palette_to_rgb(dec);
        if (trns)
            png_set_tRNS_to_alpha(dec);
    } else if (trns) {
        png_color_16p key = nullptr;
        png_get_tRNS(dec, info, nullptr, nullptr, &key);
        const auto g = static_cast<std::uint8_t>(depth == 1 ? key->gray * 255 : key->gray);
        transparent = color == PNG_COLOR_TYPE_GRAY ? std::array{g, g, g}
                                                   : std::array{
                                                         static_cast<std::uint8_t>(key->red),
                                                         static_cast<std::uint8_t>(key->green),
                                                         static_cast<std::uint8_t>(key->blue),
                                                     };
    }
    if (!gray16 && (color & PNG_COLOR_MASK_COLOR) == 0) {
        if (depth < 8)
            png_set_expand_gray_1_2_4_to_8(dec);
        png_set_gray_to_rgb(dec);
    }
    if (depth == 16 && !gray16)
        png_set_strip_16(dec);
    if (!gray16 && (color & PNG_COLOR_MASK_ALPHA) == 0 && !(pal && trns))
        png_set_filler(dec, 255, PNG_FILLER_AFTER);
    return {transparent, gray16};
}

DecodedMedia decode_display_png(std::span<const std::uint8_t> bytes, int h, int w) {
    PngReader r(bytes);
    r.decoder = png_create_read_struct(
        PNG_LIBPNG_VER_STRING, nullptr,
        [](png_structp, png_const_charp) { throw IA("Invalid PNG pixels"); },
        [](png_structp, png_const_charp) {});
    if (r.decoder != nullptr)
        r.info = png_create_info_struct(r.decoder);
    if (r.info == nullptr)
        throw std::runtime_error("Unable to create PNG decoder");
    png_set_read_fn(r.decoder, &r, read_png);
    png_read_info(r.decoder, r.info);
    const auto [transparent, gray16] = configure_samples(r.decoder, r.info);
    png_set_interlace_handling(r.decoder);
    png_read_update_info(r.decoder, r.info);
    const auto row_bytes = png_get_rowbytes(r.decoder, r.info);
    chk(row_bytes == static_cast<std::size_t>(w) * (gray16 ? 2 : 4), "Invalid PNG row layout");
    r.samples.resize(row_bytes * h);
    r.rows.resize(h);
    for (int y = 0; y < h; ++y)
        r.rows[y] = r.samples.data() + (row_bytes * y);
    png_read_image(r.decoder, r.rows.data());
    png_read_end(r.decoder, r.info);
    const std::size_t stride = gray16 ? 2 : 4;
    const auto count = r.samples.size() / stride;
    const auto* src = r.samples.data();
    auto rgb = gray16 ? std::vector<std::uint8_t>(count * 3) : std::move(r.samples);
    for (std::size_t px = 0; px < count; ++px) {
        const auto* in = src + (px * stride);
        const auto g = in[0] == 0 ? in[1] : std::uint8_t{255};
        const auto ch = gray16 ? std::array{g, g, g} : std::array{in[0], in[1], in[2]};
        const unsigned base_a = gray16 ? 255U : in[3];
        const unsigned a = transparent == ch ? 0 : base_a;
        auto* out = rgb.data() + (px * 3);
        for (int c = 0; c < 3; ++c)
            out[c] = static_cast<std::uint8_t>(((ch[c] * a) + (255 * (255 - a)) + 127) / 255);
    }
    rgb.resize(count * 3);
    DecodedMedia dec(h, w, std::move(rgb), {});
    normalize_image_orientation(dec, png_exif(bytes));
    return dec;
}

}

DecodedMedia decode_png(const std::vector<std::uint8_t>& bytes, ImageDecodeLimits limits) {
    PngImage img;
    auto& hdr = img.header;
    chk(bytes.size() >= 33 && png_sig_cmp(bytes.data(), 0, 8) == 0 &&
            be32(bytes.data() + 8) == 13 && std::memcmp(bytes.data() + 12, "IHDR", 4) == 0,
        "Invalid PNG image");
    const auto w = be32(bytes.data() + 16);
    const auto h = be32(bytes.data() + 20);
    validate_image_dimensions(h, w, limits);
    if (limits.normalize_display)
        return decode_display_png(bytes, static_cast<int>(h), static_cast<int>(w));
    chk(png_image_begin_read_from_memory(&hdr, bytes.data(), bytes.size()) != 0 && hdr.width == w &&
            hdr.height == h,
        "Invalid PNG header");
    hdr.format = PNG_FORMAT_RGBA;
    std::vector<std::uint8_t> rgba(PNG_IMAGE_SIZE(hdr));
    chk(png_image_finish_read(&hdr, nullptr, rgba.data(), 0, nullptr) != 0, "Invalid PNG pixels");
    DecodedMedia dec(static_cast<int>(hdr.height), static_cast<int>(hdr.width), {}, {});
    dec.rgb.reserve(rgba.size() / 4 * 3);
    for (std::size_t o = 0; o < rgba.size(); o += 4)
        dec.rgb.insert(dec.rgb.end(), rgba.data() + o, rgba.data() + o + 3);
    return dec;
}

}
