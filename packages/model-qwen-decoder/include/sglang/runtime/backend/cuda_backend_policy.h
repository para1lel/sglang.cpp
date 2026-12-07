#pragma once

#include <string>

namespace sglang::decoder {

inline constexpr int wide_mtp_lanes = 8;
inline constexpr int max_wide_mtp_lanes = 32;

bool wide_mtp_width(int lanes);
std::string require_sm100_device_name(int device);
}
