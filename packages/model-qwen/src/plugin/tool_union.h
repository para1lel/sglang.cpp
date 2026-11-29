#pragma once

#include "sglang/json.h"

namespace sglang::model_qwen {

struct ToolUnionInput {
    const json::Value* value;
    const json::Value* schema;
    const json::Value* root;
};

bool matches_tool_union(ToolUnionInput input);

}
