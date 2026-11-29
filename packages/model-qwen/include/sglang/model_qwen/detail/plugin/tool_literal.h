#pragma once

#include "sglang/json.h"

namespace sglang::model_qwen {

std::optional<json::Value> parse_tool_literal(std::string_view text);

}
