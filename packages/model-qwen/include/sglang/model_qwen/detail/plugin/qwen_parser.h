#pragma once

#include "sglang/model_qwen/detail/plugin/chat_output.h"

namespace sglang::model_qwen {

struct QwenReasoningInput {
    std::string_view text;
    std::string_view parser_name;
};

std::optional<SeparatedReasoning> separate_qwen_reasoning(QwenReasoningInput input);
std::optional<bool> parse_qwen_tool_calls(std::string_view text, const json::Array* tools,
                                          std::string_view parser, const ChatOutputSink& sink);

}
