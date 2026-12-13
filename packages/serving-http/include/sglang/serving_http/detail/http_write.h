#pragma once
#include <chrono>
#include <string>

namespace sglang::serving_http::detail {

inline constexpr std::chrono::seconds kWriteTimeout{2};

std::string busy_response(bool head, bool trailers);

}
