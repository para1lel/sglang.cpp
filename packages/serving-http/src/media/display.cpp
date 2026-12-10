#include "sglang/serving_http/media_codec.h"
#include <algorithm>
#include <array>
#include <stdexcept>

namespace sglang::serving_http {
namespace {

int exif_orientation(std::span<const std::uint8_t> exif) {
    if (exif.size() < 8)
        return 1;
    const bool le = exif[0] == 'I' && exif[1] == 'I';
    if (!le && (exif[0] != 'M' || exif[1] != 'M'))
        return 1;
    const auto u16 = [le, exif](std::size_t o) {
        return static_cast<std::uint32_t>(exif[o + le]) << 8 | exif[o + !le];
    };
    const auto u32 = [le, u16](std::size_t o) {
        return (u16(le ? o + 2 : o) << 16) | u16(le ? o : o + 2);
    };
    if (u16(2) != 42)
        return 1;
    const std::size_t dir = u32(4);
    if (dir < 8 || dir > exif.size() - 2)
        return 1;
    const auto n = u16(dir);
    if (n > (exif.size() - dir - 2) / 12)
        return 1;
    for (std::size_t i = 0; i < n; ++i) {
        const auto e = dir + 2 + (i * 12);
        if (u16(e) == 0x112 && u16(e + 2) == 3 && u32(e + 4) == 1) {
            const auto o = u16(e + 8);
            return o >= 1 && o <= 8 ? static_cast<int>(o) : 1;
        }
    }
    return 1;
}

}

void validate_image_dimensions(std::uint32_t h, std::uint32_t w, ImageDecodeLimits lim) {
    if (h < lim.min_dimension || h > lim.max_dimension || w < lim.min_dimension ||
        w > lim.max_dimension || static_cast<std::size_t>(h) * w > lim.max_pixels)
        throw std::invalid_argument("Image dimensions exceed the decoded image limits");
}

void normalize_image_orientation(DecodedMedia& image, std::span<const std::uint8_t> exif) {
    const int o = exif_orientation(exif);
    if (o == 1)
        return;
    const bool tr = o >= 5;
    constexpr std::array kFx{false, false, true, true, false, false, true, true, false};
    constexpr std::array kFy{false, false, false, true, true, false, false, true, true};
    const int w = tr ? image.height : image.width;
    const int h = tr ? image.width : image.height;
    std::vector<std::uint8_t> dst(tr ? image.rgb.size() : 0);
    for (int y = 0; y < image.height; ++y)
        for (int x = 0; x < image.width; ++x) {
            const int tx = tr ? y : x;
            const int ty = tr ? x : y;
            const auto s = ((static_cast<std::size_t>(y) * image.width) + x) * 3;
            const auto d = ((static_cast<std::size_t>(kFy[o] ? h - 1 - ty : ty) * w) +
                            (kFx[o] ? w - 1 - tx : tx)) *
                           3;
            if (tr)
                std::copy_n(image.rgb.data() + s, 3, dst.data() + d);
            else if (s < d)
                std::swap_ranges(image.rgb.data() + s, image.rgb.data() + s + 3,
                                 image.rgb.data() + d);
        }
    if (tr) {
        image.rgb = std::move(dst);
        image.width = w;
        image.height = h;
    }
}

}
