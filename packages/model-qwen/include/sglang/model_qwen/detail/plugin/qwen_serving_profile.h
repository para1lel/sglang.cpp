#pragma once

#include "sglang/model_qwen/detail/plugin/chat_template.h"

#include <filesystem>
#include <memory>

namespace sglang::model_qwen {

ChatTools select_qwen_chat_tools(const json::OrderedObject& chat);
std::unique_ptr<const ChatTemplate>
load_qwen_chat_template(const std::filesystem::path& checkpoint);

}

namespace sglang::model_qwen {

inline constexpr std::string_view qwen_reasoning_parser = "qwen3";
inline constexpr std::string_view qwen_tool_call_parser = "qwen3_coder";

}
