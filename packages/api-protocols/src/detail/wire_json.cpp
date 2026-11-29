#include "sglang/server/model_client.h"

#include "sglang/utf8.h"

#include <charconv>
#include <cmath>

namespace sglang::server {
namespace {

using json::Value;

bool python_space(char32_t scalar) {
    return (scalar >= 0x09 && scalar <= 0x0d) || (scalar >= 0x1c && scalar <= 0x20) ||
           (scalar >= 0x2000 && scalar <= 0x200a) || scalar == 0x85 || scalar == 0xa0 ||
           scalar == 0x1680 || scalar == 0x2028 || scalar == 0x2029 || scalar == 0x202f ||
           scalar == 0x205f || scalar == 0x3000;
}

bool edge_space(std::string_view text) {
    if (text.size() == 1) {
        return python_space(static_cast<unsigned char>(text.front()));
    }
    return text.size() >= 2 && text.size() <= 3 && python_space(read_utf8(text).front());
}

void append_float(std::string& output, double value, bool model) {
    if (std::isnan(value)) {
        output += std::signbit(value) ? "-n.n" : "n.n";
        return;
    }
    if (std::isinf(value)) {
        if (value < 0) {
            output += '-';
        }
        output += model ? "1e999" : "Infinity";
        return;
    }
    const auto magnitude = std::abs(value);
    const auto format = magnitude == 0 || (magnitude >= 1e-4 && magnitude < 1e16)
                            ? std::chars_format::fixed
                            : std::chars_format::scientific;
    char buffer[64];
    const auto result = std::to_chars(buffer, buffer + sizeof(buffer), value, format);
    const std::string_view spelling(buffer, static_cast<std::size_t>(result.ptr - buffer));
    output += spelling;
    if (spelling.find_first_of(".eE") == std::string_view::npos) {
        output += ".0";
    }
}

void append_scalar(std::string& output, const Value& value, bool model) {
    if (const auto text = value.string()) {
        json::append_quoted(output, *text, true);
    } else if (const auto integer = value.signed_integer()) {
        output += std::to_string(*integer);
    } else if (const auto integer = value.unsigned_integer()) {
        output += std::to_string(*integer);
    } else if (const auto* integer = value.wide_integer()) {
        output += integer->digits;
    } else if (const auto number = value.number()) {
        append_float(output, *number, model);
    } else if (const auto flag = value.boolean()) {
        output += *flag ? "true" : "false";
    } else if (value.is_null()) {
        output += "null";
    } else {
        throw std::logic_error("Expected a value from ordered JSON");
    }
}

struct Frame {
    const json::OrderedObject* object;
    const json::Array* array;
    std::size_t next = 0;
};

const Value* append_next(std::string& output, Frame& frame, bool compact) {
    if (frame.next == (frame.object != nullptr ? frame.object->size() : frame.array->size())) {
        output += frame.object != nullptr ? '}' : ']';
        return nullptr;
    }
    if (frame.next != 0) {
        output += compact ? "," : ", ";
    }
    if (frame.object != nullptr) {
        const auto& [key, value] = (*frame.object)[frame.next++];
        json::append_quoted(output, key, true);
        output += compact ? ":" : ": ";
        return &value;
    }
    return &(*frame.array)[frame.next++];
}

std::string serialize(const Value& value, bool compact, bool model) {
    std::string result;
    std::vector<Frame> frames;
    const auto* current = &value;
    while (current != nullptr) {
        if (const auto* object = current->ordered_object()) {
            result += '{';
            frames.push_back({object, nullptr});
        } else if (const auto* array = current->array()) {
            result += '[';
            frames.push_back({nullptr, array});
        } else {
            append_scalar(result, *current, model);
        }
        current = nullptr;
        while (!frames.empty()) {
            current = append_next(result, frames.back(), compact);
            if (current != nullptr) {
                break;
            }
            frames.pop_back();
        }
    }
    return result;
}

}

json::Value parse_chat_arguments(std::string_view arguments, const json::ParseOptions& syntax) {
    auto parsed = json::parse(arguments, syntax);
    if (parsed.ordered_object() == nullptr) {
        throw std::invalid_argument("Tool-call arguments must be an object");
    }
    return parsed;
}

std::string_view trim_chat_text(std::string_view text) {
    while (!text.empty()) {
        const auto size = utf8_lead(static_cast<unsigned char>(text.front())).size;
        if (!edge_space(text.substr(0, size))) {
            break;
        }
        text.remove_prefix(size);
    }
    while (!text.empty()) {
        auto start = text.size() - 1;
        while (start > 0 && (static_cast<unsigned char>(text[start]) & 0xc0) == 0x80) {
            --start;
        }
        if (!edge_space(text.substr(start))) {
            break;
        }
        text.remove_suffix(text.size() - start);
    }
    return text;
}

std::string chat_template_json(const Value& value, bool compact) {
    return serialize(value, compact, false);
}

std::string model_json(const Value& value) {
    return serialize(value, true, true);
}

}
