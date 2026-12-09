#pragma once

#include <cstddef>

namespace sglang::deepseek_v41 {

inline constexpr int image_token_id = 129264;
inline constexpr int image_max_source_dimension = 16384;
inline constexpr std::size_t image_max_source_pixels = 16 * std::size_t{1024} * 1024;

}
