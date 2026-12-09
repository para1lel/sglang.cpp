#pragma once

#include "sglang/json.h"

#include <string>
#include <string_view>

namespace sglang::tokenizer_codec {

std::string regex_literal(std::string_view value);
inline constexpr std::string_view xml_string_pattern = "(?x)";
std::string xml_parameters_pattern(const json::Value* schema);

}
