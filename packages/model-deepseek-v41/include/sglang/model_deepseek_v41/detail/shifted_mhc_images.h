#pragma once

#include <cstddef>

namespace sglang::deepseek_v41 {

struct ShiftedMhcImage {
    const unsigned char* bytes;
    unsigned int shared_bytes;
};

const ShiftedMhcImage& shifted_mhc_image(size_t index) noexcept;

}
