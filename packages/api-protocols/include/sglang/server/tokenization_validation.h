#pragma once
#include "sglang/json.h"
namespace sglang::server {
namespace detail {
enum class IntegerSeparators { single, repeated };
struct IntegerText {
    std::string_view significant;
    std::size_t digit_count;
    bool negative;
};
std::optional<IntegerText> scan_integer_text(std::string_view t,
                                             IntegerSeparators seps = IntegerSeparators::single);
}
namespace request_validation {
[[noreturn]] void invalid(std::string_view f, std::string_view m);
bool optional_bool(const json::Value* v, std::string_view f, bool fb = false);
}
const json::Value* supplied(const json::OrderedObject& fs, std::string_view k);
bool python_whitespace(char32_t p);
bool chat_truthy(const json::Value& v);
std::optional<bool> chat_boolean(const json::Value& v);
std::optional<double> chat_number(const json::Value& v);
class Tokenizer;
void validate_chat_generation(const json::OrderedObject& body, const Tokenizer& m);
json::Value normalize_tokenization_tool_schema(const json::Value& v, std::size_t idx);
}
