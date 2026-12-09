#pragma once
#include "sglang/json.h"
#include "sglang/model_deepseek_v41/protocol.h"
namespace sglang::deepseek_v41 {
using json::Array;
using json::OrderedObject;
using json::Value;
inline constexpr std::string_view parser_name = "deepseek_v41";
inline constexpr std::string_view eos = "<｜end▁of▁sentence｜>";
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
SglangStringV1 bytes(std::string_view text) noexcept;
std::string_view view(SglangStringV1 value) noexcept;
Value parse_json(std::string_view text);
const OrderedObject& object(const Value& value, std::string_view field);
const Value* supplied(const OrderedObject& value, std::string_view key);
ToolName split_name(std::string_view name, std::string_view space = "");
std::string qualified_name(ToolName name);
ToolName tool_name(const OrderedObject& call, const OrderedObject& fn);
int status(SglangErrorV1* err, int code, std::string_view msg = "") noexcept;
int delivered(SglangErrorV1* error, int result) noexcept;
int current_exception(SglangErrorV1* error) noexcept;
}
