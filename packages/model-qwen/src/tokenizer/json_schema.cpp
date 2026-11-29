#include "sglang/decoder_constraint.h"

#include "sglang/tokenizer/json_schema_pattern.h"

#include <algorithm>
#include <iterator>
#include <set>
#include <vector>
#include <variant>

namespace sglang {
namespace {

constexpr std::size_t max_pattern_bytes = 8192;
constexpr std::string_view integer = R"(-?(?:0|[1-9][0-9]{0,17}))";
constexpr std::string_view fraction = R"((?:\.[0-9]{1,12})?)";
constexpr std::string_view string_value =
    R"json("(?:[^"\\\x00-\x1f]|\\(?:["\\/bfnrt]|u(?:[0-9a-ce-fA-CE-F][0-9a-fA-F]{3}|)json"
    R"json([dD][0-7][0-9a-fA-F]{2}|[dD][89a-bA-B][0-9a-fA-F]{2})json"
    R"json(\\u[dD][c-fC-F][0-9a-fA-F]{2})))*")json";

[[noreturn]] void invalid(std::string_view detail) {
    throw std::invalid_argument("Invalid JSON Schema: " + std::string(detail));
}

void append_pattern(std::string& output, std::string_view input) {
    if (input.size() > max_pattern_bytes - output.size()) {
        invalid("expanded pattern exceeds 8192 bytes");
    }
    output += input;
}

}

std::string tokenizer::regex_literal(std::string_view value) {
    std::string pattern;
    for (const char byte : value) {
        if (std::string_view(R"(\.^$|?*+()[]{})").find(byte) != std::string_view::npos) {
            pattern += '\\';
        }
        pattern += byte;
    }
    return pattern;
}

namespace {

using tokenizer::regex_literal;

using tokenizer::xml_string_pattern;

std::string json_literal(std::string_view value) {
    std::string json;
    json::append_quoted(json, value, true);
    return regex_literal(json);
}

std::string_view type_of(const json::Value& value) {
    if (value.string())
        return "string";
    if (value.boolean())
        return "boolean";
    if (value.is_null())
        return "null";
    if (value.signed_integer() || value.unsigned_integer())
        return "integer";
    return {};
}

bool safe_xml_text(std::string_view text) {
    constexpr std::string_view markers[] = {
        "</parameter>", "<parameter=", "</function>", "</tool_call>", "<function=",
    };
    return text.find_first_of("\r\n") == std::string_view::npos &&
           std::none_of(std::begin(markers), std::end(markers),
                        [&](auto marker) { return text.find(marker) != std::string_view::npos; });
}

std::string enum_value(const json::Value& value, std::string_view type, bool xml) {
    const auto actual = type_of(value);
    if (actual.empty() ||
        (!type.empty() && type != actual && !(type == "number" && actual == "integer"))) {
        invalid("enum supports strings, integral numbers, booleans, and null of the given type");
    }
    if (const auto text = value.string()) {
        if (text->size() > 128) {
            invalid("enum strings must contain at most 128 UTF-8 bytes");
        }
        if (xml && !safe_xml_text(*text)) {
            invalid("XML string enum contains a structural delimiter or newline");
        }
        return xml ? regex_literal(*text) : json_literal(*text);
    }
    if (const auto number = value.signed_integer())
        return std::to_string(*number);
    if (const auto number = value.unsigned_integer())
        return std::to_string(*number);
    if (const auto flag = value.boolean())
        return *flag ? "true" : "false";
    return "null";
}

std::string enumeration(const json::Value& value, std::string_view type, bool xml) {
    const auto* choices = value.array();
    if (choices == nullptr || choices->empty() || choices->size() > 16) {
        invalid("enum must have 1 to 16 scalar choices");
    }
    std::set<std::string> seen;
    std::string pattern = "(?:";
    for (const auto& choice : *choices) {
        const auto entry = enum_value(choice, type, xml);
        if (!seen.insert(entry).second) {
            invalid("enum has duplicate choices");
        }
        if (seen.size() > 1)
            append_pattern(pattern, "|");
        append_pattern(pattern, entry);
    }
    append_pattern(pattern, ")");
    return pattern;
}

const json::OrderedObject& fields(const json::Value& value) {
    if (const auto* object = value.ordered_object())
        return *object;
    invalid("expected an ordered schema object");
}

void check_keywords(const json::OrderedObject& object, std::string_view type, bool xml = false) {
    std::set<std::string_view> names;
    for (const auto& [name, value] : object) {
        if (!names.insert(name).second)
            invalid("duplicate keyword");
        if (name == "type" || name == "enum")
            continue;
        if (name == "title" || name == "description") {
            if (!value.string() || value.string()->size() > 256) {
                invalid("title and description must be strings of at most 256 UTF-8 bytes");
            }
        } else if (!(xml && type == "integer" && (name == "minimum" || name == "maximum")) &&
                   !(type == "object" && (name == "properties" || name == "required" ||
                                          name == "additionalProperties")) &&
                   !(type == "array" &&
                     (name == "items" || name == "minItems" || name == "maxItems"))) {
            invalid("unsupported keyword " + name.substr(0, 64));
        }
    }
}

std::set<std::string_view> required_names(const json::OrderedObject& schema) {
    std::set<std::string_view> names;
    if (const auto* value = json::get(schema, "required")) {
        const auto* array = value->array();
        if (array == nullptr || array->size() > 8)
            invalid("required needs an array of up to eight names");
        for (const auto& entry : *array) {
            if (!entry.string() || !names.insert(*entry.string()).second) {
                invalid("required names must be unique strings");
            }
        }
    }
    return names;
}

std::string alternatives(const std::vector<std::string>& values) {
    std::string pattern = "(?:";
    const char* separator = "";
    for (const auto& value : values) {
        append_pattern(pattern, separator);
        append_pattern(pattern, value);
        separator = "|";
    }
    append_pattern(pattern, ")");
    return pattern;
}

std::string digits(char first, char last, std::size_t tail = 0) {
    std::string pattern;
    if (first == last) {
        pattern += first;
    } else {
        pattern = std::string("[") + first + '-' + last + ']';
    }
    if (tail != 0) {
        pattern += "[0-9]{" + std::to_string(tail) + '}';
    }
    return pattern;
}

constexpr std::int64_t max_integer = 999999999999999999;
constexpr std::string_view zero_digits = "000000000000000000";
constexpr std::string_view nine_digits = "999999999999999999";

enum class DecimalBranch { initial, lower_complete, upper_complete };

struct DecimalFrame {
    std::string_view first;
    std::string_view last;
    DecimalBranch branch = DecimalBranch::initial;
};

bool decimal_prefix(std::string& pattern, DecimalFrame& frame) {
    auto& [first, last, branch] = frame;
    const auto* const common = std::mismatch(first.begin(), first.end(), last.begin()).first;
    const auto width = static_cast<std::size_t>(common - first.begin());
    pattern += first.substr(0, width);
    first.remove_prefix(width);
    last.remove_prefix(width);
    if (first.empty()) {
        return true;
    }
    if (first.find_first_not_of('0') == std::string_view::npos &&
        last.find_first_not_of('9') == std::string_view::npos) {
        pattern += "[0-9]{" + std::to_string(first.size()) + '}';
    } else if (first.size() == 1) {
        pattern += digits(first.front(), last.front());
    } else {
        return false;
    }
    return true;
}

std::string decimal_range(std::string_view first, std::string_view last) {
    std::array<DecimalFrame, zero_digits.size()> pending{};
    pending.front() = {first, last};
    std::size_t depth = 1;
    std::string pattern;
    while (depth != 0) {
        auto& frame = pending[depth - 1];
        if (frame.branch == DecimalBranch::initial) {
            if (decimal_prefix(pattern, frame)) {
                --depth;
                continue;
            }
            pattern += "(?:";
            pattern += frame.first.front();
            frame.branch = DecimalBranch::lower_complete;
            pending[depth++] = {
                frame.first.substr(1),
                nine_digits.substr(1, frame.first.size() - 1),
            };
        } else if (frame.branch == DecimalBranch::lower_complete) {
            const auto tail = frame.last.size() - 1;
            if (frame.first.front() + 1 < frame.last.front()) {
                pattern += '|';
                pattern += digits(static_cast<char>(frame.first.front() + 1),
                                  static_cast<char>(frame.last.front() - 1), tail);
            }
            pattern += '|';
            pattern += frame.last.front();
            frame.branch = DecimalBranch::upper_complete;
            pending[depth++] = {zero_digits.substr(0, tail), frame.last.substr(1)};
        } else {
            pattern += ')';
            --depth;
        }
    }
    return pattern;
}

std::string unsigned_range(std::uint64_t first, std::uint64_t last) {
    auto low = std::to_string(first);
    const auto high = std::to_string(last);
    std::vector<std::string> choices;
    for (auto length = low.size(); length < high.size(); ++length) {
        choices.push_back(decimal_range(low, std::string(length, '9')));
        low = '1' + std::string(length, '0');
    }
    choices.push_back(decimal_range(low, high));
    return alternatives(choices);
}

std::int64_t integer_bound(const json::OrderedObject& schema, std::string_view key,
                           std::int64_t fallback) {
    const auto* value = json::get(schema, key);
    if (value == nullptr)
        return fallback;
    auto number = value->signed_integer();
    if (const auto positive = value->unsigned_integer();
        !number && positive && *positive <= static_cast<std::uint64_t>(max_integer)) {
        number = static_cast<std::int64_t>(*positive);
    }
    if (!number || *number < -max_integer || *number > max_integer) {
        invalid("XML integer bounds must be signed integers of at most 18 digits");
    }
    return *number;
}

std::string bounded_integer(const json::OrderedObject& schema) {
    const auto minimum = integer_bound(schema, "minimum", -max_integer);
    const auto maximum = integer_bound(schema, "maximum", max_integer);
    if (minimum > maximum)
        invalid("minimum exceeds maximum");
    if (maximum < 0)
        return '-' + unsigned_range(-maximum, -minimum);
    if (minimum >= 0)
        return unsigned_range(minimum, maximum);
    return alternatives({'-' + unsigned_range(1, -minimum), unsigned_range(0, maximum)});
}

struct Member {
    std::string pattern;
    bool required;
};

enum class MemberSyntax { json, xml };

enum class MemberComma { none, before, after };

void optional_member(std::string& pattern, const Member& member, MemberComma comma) {
    append_pattern(pattern, "(?:");
    if (comma == MemberComma::before)
        append_pattern(pattern, ",");
    append_pattern(pattern, member.pattern);
    if (comma == MemberComma::after)
        append_pattern(pattern, ",");
    append_pattern(pattern, ")?");
}

std::string member_sequence(const std::vector<Member>& members, MemberSyntax syntax) {
    const bool xml = syntax == MemberSyntax::xml;
    const std::string_view delimiter = xml ? "" : ",";
    std::string pattern = xml ? "" : R"(\{)";
    if (std::none_of(members.begin(), members.end(),
                     [](const Member& member) { return member.required; })) {
        append_pattern(pattern, xml ? "(?:\n" : "(?:");
        const auto comma = xml ? MemberComma::none : MemberComma::before;
        for (auto first = members.begin(); first != members.end(); ++first) {
            append_pattern(pattern, "|");
            append_pattern(pattern, first->pattern);
            for (auto next = std::next(first); next != members.end(); ++next) {
                optional_member(pattern, *next, comma);
            }
        }
        append_pattern(pattern, ")");
    } else {
        const auto after_required = xml ? MemberComma::none : MemberComma::before;
        auto optional_comma = xml ? MemberComma::none : MemberComma::after;
        std::string_view separator;
        for (const auto& member : members) {
            if (member.required) {
                append_pattern(pattern, separator);
                append_pattern(pattern, member.pattern);
                separator = delimiter;
                optional_comma = after_required;
            } else {
                optional_member(pattern, member, optional_comma);
            }
        }
    }
    append_pattern(pattern, xml ? "" : R"(\})");
    return pattern;
}

int item_count(const json::OrderedObject& schema, std::string_view key, int fallback) {
    if (const auto* value = json::get(schema, key)) {
        const auto count = value->unsigned_integer();
        if (!count || *count > 8)
            invalid("array item bounds must be integers from 0 to 8");
        return static_cast<int>(*count);
    }
    return fallback;
}

void check_member_name(std::set<std::string_view>& seen, std::string_view name, bool xml) {
    if (name.size() > 64 ||
        (xml && (name.empty() || name.find_first_of("<>\r\n") != std::string_view::npos)) ||
        !seen.insert(name).second) {
        invalid(xml ? "XML parameter names must be unique valid labels of up to 64 bytes"
                    : "property names must be unique and at most 64 UTF-8 bytes");
    }
}

class ObjectFrame {
  public:
    ObjectFrame(const json::OrderedObject& schema, MemberSyntax syntax);
    bool xml() const;
    const json::Value* next();
    void append(std::string_view child);
    std::string finish() const;

  private:
    MemberSyntax syntax_;
    std::set<std::string_view> required_;
    std::set<std::string_view> seen_;
    std::vector<Member> members_;
    const json::OrderedObject* properties_ = nullptr;
    std::string pending_;
};

bool ObjectFrame::xml() const {
    return syntax_ == MemberSyntax::xml;
}

ObjectFrame::ObjectFrame(const json::OrderedObject& schema, MemberSyntax syntax) : syntax_(syntax) {
    const auto* additional = json::get(schema, "additionalProperties");
    if (additional != nullptr && additional->boolean() != false) {
        invalid(xml() ? "tool parameters must be a closed ordered object"
                      : "additionalProperties must be false");
    }
    required_ = required_names(schema);
    if (const auto* properties = json::get(schema, "properties")) {
        properties_ = &fields(*properties);
        if (properties_->size() > 8)
            invalid("an object supports at most eight properties");
    }
}

const json::Value* ObjectFrame::next() {
    if (properties_ == nullptr || members_.size() == properties_->size()) {
        return nullptr;
    }
    const auto& [name, value] = (*properties_)[members_.size()];
    check_member_name(seen_, name, xml());
    pending_ = xml() ? regex_literal("<parameter=" + name + ">\n") : json_literal(name) + ':';
    return &value;
}

void ObjectFrame::append(std::string_view child) {
    append_pattern(pending_, child);
    if (xml())
        append_pattern(pending_, "\n</parameter>\n");
    const auto& name = (*properties_)[members_.size()].first;
    members_.push_back({std::move(pending_), required_.erase(name) != 0});
}

std::string ObjectFrame::finish() const {
    if (!required_.empty())
        invalid("required contains a name outside properties");
    return member_sequence(members_, syntax_);
}

struct ArrayFrame {
    const json::Value* item;
    int minimum;
    int maximum;

    std::string finish(std::string_view pattern) const;
};

ArrayFrame array_frame(const json::OrderedObject& schema) {
    const auto* items = json::get(schema, "items");
    if (items == nullptr)
        invalid("arrays require one items schema");
    const int minimum = item_count(schema, "minItems", 0);
    const int maximum = item_count(schema, "maxItems", std::max(4, minimum));
    if (minimum > maximum)
        invalid("minItems exceeds maxItems");
    return {items, minimum, maximum};
}

std::string ArrayFrame::finish(std::string_view item_pattern) const {
    if (maximum == 0)
        return R"(\[\])";
    std::string pattern = minimum == 0 ? R"(\[(?:)" : R"(\[)";
    append_pattern(pattern, item_pattern);
    if (maximum > 1) {
        append_pattern(pattern, "(?:,");
        append_pattern(pattern, item_pattern);
        append_pattern(pattern, "){" + std::to_string(std::max(0, minimum - 1)) + ',' +
                                    std::to_string(maximum - 1) + '}');
    }
    if (minimum == 0)
        append_pattern(pattern, ")?");
    append_pattern(pattern, R"(\])");
    return pattern;
}

using Frame = std::variant<std::string, ObjectFrame, ArrayFrame>;

class Compiler {
  public:
    std::string node(const json::Value& value);
    std::string xml_parameters(const json::Value& value);

  private:
    Frame start_node(const json::Value& value, std::size_t depth, bool xml = false);
    std::string compile(Frame root);
    int node_count_ = 0;
};

Frame Compiler::start_node(const json::Value& value, std::size_t depth, bool xml) {
    if (depth > 5 || ++node_count_ > 64) {
        invalid("schema exceeds five nested levels or 64 nodes");
    }
    const auto& schema = fields(value);
    std::string_view type;
    if (const auto* field = json::get(schema, "type")) {
        if (!field->string() || field->string()->empty())
            invalid("type must be a string");
        type = *field->string();
    }
    check_keywords(schema, type, xml);
    const bool bounded =
        xml && (json::get(schema, "minimum") != nullptr || json::get(schema, "maximum") != nullptr);
    if (const auto* choices = json::get(schema, "enum"); choices != nullptr) {
        if (bounded)
            invalid("integer enums and bounds cannot be combined");
        return enumeration(*choices, type, xml);
    }
    if (bounded)
        return bounded_integer(schema);
    if (type == "object")
        return ObjectFrame(schema, MemberSyntax::json);
    if (type == "array")
        return array_frame(schema);
    if (type == "boolean")
        return std::string("(?:true|false)");
    if (type == "null")
        return std::string("null");
    if (type == "string") {
        return std::string(xml ? xml_string_pattern : string_value);
    }
    if (type == "integer")
        return std::string(integer);
    if (type == "number")
        return std::string(integer) + std::string(fraction);
    invalid("expected a supported type or a finite scalar enum");
}

std::string Compiler::compile(Frame root) {
    std::vector<Frame> stack;
    stack.push_back(std::move(root));
    while (true) {
        auto& frame = stack.back();
        if (auto* pattern = std::get_if<std::string>(&frame); pattern != nullptr) {
            auto result = std::move(*pattern);
            stack.pop_back();
            if (stack.empty()) {
                return result;
            }
            auto& parent = stack.back();
            if (auto* object = std::get_if<ObjectFrame>(&parent); object != nullptr) {
                object->append(result);
            } else {
                parent = std::get<ArrayFrame>(parent).finish(result);
            }
        } else if (auto* object = std::get_if<ObjectFrame>(&frame); object != nullptr) {
            if (const auto* value = object->next(); value != nullptr) {
                stack.push_back(start_node(*value, stack.size() + 1, object->xml()));
            } else {
                frame = object->finish();
            }
        } else {
            const auto* item = std::get<ArrayFrame>(frame).item;
            stack.push_back(start_node(*item, stack.size() + 1));
        }
    }
}

std::string Compiler::node(const json::Value& value) {
    return compile(start_node(value, 1));
}

std::string Compiler::xml_parameters(const json::Value& value) {
    const auto& schema = fields(value);
    check_keywords(schema, "object");
    const auto* type = json::get(schema, "type");
    if ((type != nullptr && type->string() != "object") || json::get(schema, "enum") != nullptr) {
        invalid("tool parameters must be a closed ordered object");
    }
    return compile(ObjectFrame(schema, MemberSyntax::xml));
}

}

std::string tokenizer::xml_parameters_pattern(const json::Value* schema) {
    return schema == nullptr || schema->is_null() ? "\n" : Compiler().xml_parameters(*schema);
}

std::shared_ptr<const TokenConstraint>
TokenConstraint::compile_json_schema(const Tokenizer& tokenizer, const json::Value& schema) {
    const auto pattern = Compiler().node(schema);
    try {
        return compile_regular(tokenizer, pattern, Kind::json_schema);
    } catch (const std::invalid_argument& error) {
        throw std::invalid_argument("JSON Schema automaton: " + std::string(error.what()));
    }
}

}
