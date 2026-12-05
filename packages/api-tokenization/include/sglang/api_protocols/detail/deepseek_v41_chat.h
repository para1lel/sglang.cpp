#pragma once

#include "sglang/server/deepseek_v41_protocol.h"
#include "sglang/server/model_client.h"

namespace sglang::deepseek_v41 {

using json::Array;
using json::OrderedObject;
using json::Value;
using server::bytes;
using server::view;

inline constexpr std::string_view parser_name = "deepseek_v41";
inline constexpr std::string_view bos = "<｜begin▁of▁sentence｜>";
inline constexpr std::string_view eos = "<｜end▁of▁sentence｜>";
inline constexpr std::string_view assistant = "<｜Assistant｜>";
inline constexpr std::string_view think_open = "<think>";
inline constexpr std::string_view think_close = "</think>";
inline constexpr std::string_view calls_open = "<｜DSML｜ calls>";
inline constexpr std::string_view calls_close = "</｜DSML｜ calls>";
inline constexpr std::string_view invoke_open = "<｜DSML｜ invoke";
inline constexpr std::string_view invoke_close = "</｜DSML｜ invoke>";
inline constexpr std::string_view param_open = "<｜DSML｜ parameter";
inline constexpr std::string_view param_close = "</｜DSML｜ parameter>";

struct ToolName {
    std::string_view space;
    std::string_view name;
};

Value parse_json(std::string_view text);
const OrderedObject& object(const Value& value, std::string_view field);
const Value* supplied(const OrderedObject& value, std::string_view key);
const Array& array_option(const OrderedObject& value, std::string_view key);
std::string_view text_option(const OrderedObject& value, std::string_view key);
bool flag(const OrderedObject& value, std::string_view key, bool fallback);
int reasoning_budget(const OrderedObject& chat);
bool thinking_enabled(const OrderedObject& chat);
ToolName split_name(std::string_view name, std::string_view space = std::string_view{});
std::string qualified_name(ToolName name);
ToolName tool_name(const OrderedObject& call, const OrderedObject& function);
server::ChatTools select_tools(const OrderedObject& chat);
int status(SglangErrorV1* error, int code, std::string_view message = std::string_view{}) noexcept;
int delivered(SglangErrorV1* error, int result) noexcept;
int current_exception(SglangErrorV1* error) noexcept;

}
