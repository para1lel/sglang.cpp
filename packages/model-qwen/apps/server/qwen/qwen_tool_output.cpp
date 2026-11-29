#include "sglang/model_qwen/detail/plugin/qwen_parser.h"
#include "sglang/model_qwen/detail/plugin/qwen_serving_profile.h"

#include "sglang/model_qwen/detail/server/qwen/qwen_tool_syntax.h"

#include "sglang/model_qwen/detail/plugin/tool_literal.h"
#include "sglang/model_qwen/detail/plugin/tool_union.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <limits>
#include <locale>
#include <map>
#include <sstream>
#include <ranges>
#include <span>

namespace sglang::model_qwen {
namespace {

using namespace qwen_tool_syntax;

constexpr std::array schema_branches{"anyOf", "oneOf", "allOf"};
constexpr std::string_view whitespace = " \t\r\n\f\v";

std::string_view string_or(const json::Value* value, std::string_view fallback) {
    return (value != nullptr) ? value->string().value_or(fallback) : fallback;
}

std::string lowercase(std::string_view text) {
    std::string lower(text);
    for (auto& character : lower) {
        if (character >= 'A' && character <= 'Z') {
            character += 'a' - 'A';
        }
    }
    return lower;
}

enum class Conversion { string, boolean, integer, number, structured, structured_union };

struct Parameter {
    const json::Value* schema;
    const json::Value* root;
    std::optional<Conversion> conversion;
};

using Properties = std::map<std::string_view, Parameter, std::less<>>;
using ToolSchemas = std::map<std::string_view, Properties, std::less<>>;

void insert_properties(Properties& target, const json::OrderedObject& properties,
                       const json::Value& root) {
    for (const auto& [name, schema] : properties) {
        target.try_emplace(name, Parameter{&schema, &root, std::nullopt});
    }
}

void collect_properties(Properties& target, const json::Value& root) {
    std::vector<const json::Value*> pending{&root};
    while (!pending.empty()) {
        const auto& schema = *pending.back();
        pending.pop_back();
        if (const auto* properties = get_ordered(schema, "properties");
            properties != nullptr && properties->ordered_object() != nullptr) {
            insert_properties(target, *properties->ordered_object(), root);
            continue;
        }
        for (const auto* keyword : schema_branches | std::views::reverse) {
            if (const auto* branches = get_ordered(schema, keyword);
                branches != nullptr && branches->array() != nullptr) {
                for (const auto& branch : *branches->array() | std::views::reverse)
                    pending.push_back(&branch);
            }
        }
    }
}

void optional_string(const json::Value& value, std::string_view key) {
    if (const auto* entry = get_ordered(value, key);
        entry != nullptr && !entry->is_null() && !entry->string()) {
        throw std::invalid_argument(std::string(key) + ": Input should be a valid string");
    }
}

ToolSchemas read_tools(const json::Array& tools) {
    ToolSchemas schemas;
    for (const auto& tool : tools) {
        const auto* function = get_ordered(tool, "function");
        if ((function == nullptr) || (function->ordered_object() == nullptr)) {
            throw std::invalid_argument("tools.function: Input should be a valid dictionary");
        }
        const auto* type = get_ordered(tool, "type");
        if ((type != nullptr) && !type->string()) {
            throw std::invalid_argument("tools.type: Input should be a valid string");
        }
        optional_string(*function, "name");
        optional_string(*function, "description");
        const auto* parameters = get_ordered(*function, "parameters");
        if ((parameters != nullptr) && !parameters->is_null() &&
            (parameters->ordered_object() == nullptr)) {
            throw std::invalid_argument("tools.function.parameters: Expected a dictionary");
        }
        const auto* name = get_ordered(*function, "name");
        const auto text = name == nullptr ? std::nullopt : name->string();
        if (string_or(type, "function") != "function" || !text)
            continue;
        auto [entry, inserted] = schemas.try_emplace(*text);
        if (inserted && (parameters != nullptr) && (parameters->ordered_object() != nullptr)) {
            auto& properties = entry->second;
            collect_properties(properties, *parameters);
            if (properties.empty() && get_ordered(*parameters, "properties") == nullptr) {
                insert_properties(properties, *parameters->ordered_object(), *parameters);
            }
        }
    }
    return schemas;
}

std::string_view value_type(const json::Value& value) {
    if (value.is_null())
        return "null";
    if (value.boolean())
        return "boolean";
    if (value.string())
        return "string";
    if (value.signed_integer() || value.unsigned_integer() || (value.wide_integer() != nullptr)) {
        return "integer";
    }
    if (value.number())
        return "number";
    if (value.array() != nullptr)
        return "array";
    return "object";
}

std::optional<std::string_view> explicit_type(const json::Value& schema) {
    const auto* type = get_ordered(schema, "type");
    if (type == nullptr)
        return std::nullopt;
    if (const auto text = type->string())
        return text;
    if (const auto* types = type->array(); types != nullptr && !types->empty()) {
        for (const auto& member : *types) {
            if (member.string() != "null")
                return member.string().value_or("string");
        }
        return "string";
    }
    return std::nullopt;
}

bool false_schema_value(const json::Value& value) {
    return value.is_null() || value.boolean() == false || value.string() == "" ||
           value.number() == 0 || (value.array() != nullptr && value.array()->empty()) ||
           (value.ordered_object() != nullptr && value.ordered_object()->empty());
}

const json::Array* union_branches(const json::Value& schema) {
    const auto* branches = get_ordered(schema, "anyOf");
    if (branches == nullptr || false_schema_value(*branches))
        branches = get_ordered(schema, "oneOf");
    return branches == nullptr ? nullptr : branches->array();
}

std::string_view enum_type(const json::Array& values) {
    if (!values.empty()) {
        const auto type = value_type(values.front());
        if (std::ranges::all_of(values,
                                [type](const auto& value) { return value_type(value) == type; }))
            return type;
    }
    return "string";
}

enum class InferenceStage { start, union_members, enumeration, intersection_members };

struct TypeInference {
    explicit TypeInference(const json::Value* rule) : schema(rule) {
    }

    const json::Value* schema;
    std::span<const json::Value> members;
    std::string_view first;
    std::string_view non_null;
    InferenceStage stage = InferenceStage::start;
    bool has_null = false;
    bool has_string = false;
    bool multiple_non_null = false;
};

void combine_union(TypeInference& frame, std::string_view type) {
    if (type.empty())
        return;
    if (frame.first.empty())
        frame.first = type;
    if (type == "null") {
        frame.has_null = true;
    } else {
        frame.multiple_non_null |= !frame.non_null.empty() && frame.non_null != type;
        frame.non_null = type;
        frame.has_string |= type == "string";
    }
}

std::string_view combined_type(const TypeInference& frame) {
    if (frame.has_null && !frame.multiple_non_null && !frame.non_null.empty())
        return frame.non_null;
    return frame.has_string ? "string" : frame.first;
}

std::optional<std::string_view> infer_without_union(TypeInference& frame) {
    const auto& schema = *frame.schema;
    if (const auto* choices = get_ordered(schema, "enum");
        choices != nullptr && choices->array() != nullptr) {
        return enum_type(*choices->array());
    }
    if (const auto* all = get_ordered(schema, "allOf"); all != nullptr && all->array() != nullptr) {
        if (all->array()->empty())
            return "string";
        frame.stage = InferenceStage::intersection_members;
        frame.members = *all->array();
        return std::nullopt;
    }
    if (get_ordered(schema, "properties") != nullptr)
        return "object";
    if (get_ordered(schema, "items") != nullptr)
        return "array";
    return std::string_view{};
}

std::optional<std::string_view> infer_next(TypeInference& frame, std::string_view child_type) {
    const auto& schema = *frame.schema;
    if (frame.stage == InferenceStage::start) {
        if (const auto type = explicit_type(schema))
            return type;
        if (const auto* branches = union_branches(schema);
            branches != nullptr && !branches->empty()) {
            frame.stage = InferenceStage::union_members;
            frame.members = *branches;
            return std::nullopt;
        }
        frame.stage = InferenceStage::enumeration;
    }
    if (frame.stage == InferenceStage::union_members) {
        combine_union(frame, child_type);
        if (!frame.members.empty())
            return std::nullopt;
        if (const auto type = combined_type(frame); !type.empty())
            return type;
        frame.stage = InferenceStage::enumeration;
    }
    if (frame.stage == InferenceStage::enumeration)
        return infer_without_union(frame);
    if (!child_type.empty() && child_type != "string")
        return child_type;
    if (frame.members.empty())
        return "string";
    return std::nullopt;
}

std::string_view inferred_type(const json::Value& schema) {
    TypeInference frame(&schema);
    std::vector<TypeInference> parents;
    std::string_view type;
    while (true) {
        if (const auto result = infer_next(frame, type)) {
            if (parents.empty())
                return *result;
            type = *result;
            frame = parents.back();
            parents.pop_back();
        } else {
            const auto* child = &frame.members.front();
            frame.members = frame.members.subspan(1);
            parents.push_back(frame);
            frame = TypeInference(child);
        }
    }
}

Conversion conversion_for(const json::Value& schema) {
    const auto type = lowercase(trim(inferred_type(schema), whitespace));
    if (type == "boolean" || type == "bool" || type == "binary") {
        return Conversion::boolean;
    }
    if (type.starts_with("int") || type.starts_with("uint") || type.starts_with("long") ||
        type.starts_with("short") || type.starts_with("unsigned")) {
        return Conversion::integer;
    }
    if (type.starts_with("num") || type.starts_with("float")) {
        return Conversion::number;
    }
    if (type == "object" || type == "array" || type == "arr" || type.starts_with("dict") ||
        type.starts_with("list")) {
        return Conversion::structured;
    }
    if ((type == "string" || type == "str" || type == "text" || type == "varchar" ||
         type == "char" || type == "enum") &&
        (get_ordered(schema, "anyOf") != nullptr || get_ordered(schema, "oneOf") != nullptr)) {
        return Conversion::structured_union;
    }
    return Conversion::string;
}

bool digit(char character) {
    return character >= '0' && character <= '9';
}

std::string_view numeric_text(std::string_view text, std::string& normalized) {
    if (text.find('_') == std::string_view::npos) {
        return text;
    }
    normalized.reserve(text.size());
    for (std::size_t index = 0; index < text.size(); ++index) {
        if (text[index] != '_') {
            normalized += text[index];
        } else if (index == 0 || index + 1 == text.size() || !digit(text[index - 1]) ||
                   !digit(text[index + 1])) {
            return {};
        }
    }
    return normalized;
}

bool append_number(std::string& output, std::string_view text) {
    double number = 0;
    const auto status = parse_float(text, number);
    if (status == std::errc::result_out_of_range) {
        std::istringstream stream{std::string(text)};
        stream.imbue(std::locale::classic());
        stream >> number;
        if (stream.fail()) {
            number = std::copysign(std::numeric_limits<double>::infinity(), number);
        }
    } else if (status != std::errc{}) {
        return false;
    }
    if (std::isnan(number) && text.find('(') != std::string_view::npos) {
        return false;
    }
    if (std::isfinite(number) && std::trunc(number) == number &&
        text.find_first_of(".eE") == std::string_view::npos) {
        char buffer[320];
        const auto result = std::to_chars(buffer, buffer + sizeof(buffer), number + 0.0,
                                          std::chars_format::fixed, 0);
        output.append(buffer, result.ptr);
    } else {
        append_float(output, number);
    }
    return true;
}

bool append_structured(std::string& output, std::string_view raw,
                       const Parameter* union_parameter) {
    if (union_parameter != nullptr) {
        const auto start = raw.find_first_not_of(" \t\r\n");
        if (start == std::string_view::npos || (raw[start] != '{' && raw[start] != '[')) {
            return false;
        }
    }
    try {
        const auto value = json::parse(raw, json::ordered_last_key_wins);
        if ((union_parameter != nullptr) && !matches_tool_union({
                                                .value = &value,
                                                .schema = union_parameter->schema,
                                                .root = union_parameter->root,
                                            })) {
            return false;
        }
        append_json(output, value);
        return true;
    } catch (const json::ParseError&) {
        if (union_parameter == nullptr) {
            if (const auto value = parse_tool_literal(raw)) {
                append_json(output, *value);
                return true;
            }
        }
        return false;
    }
}

void append_parameter(std::string& output, std::string_view raw, Parameter* parameter) {
    if (equals_folded(raw, "null")) {
        output += "null";
        return;
    }
    if ((parameter != nullptr) && !parameter->conversion) {
        parameter->conversion = conversion_for(*parameter->schema);
    }
    const auto conversion = parameter == nullptr
                                ? Conversion::string
                                : parameter->conversion.value_or(Conversion::string);
    switch (conversion) {
    case Conversion::boolean:
        output += equals_folded(raw, "true") ? "true" : "false";
        return;
    case Conversion::integer:
    case Conversion::number: {
        std::string normalized;
        const auto text = numeric_text(trim(raw, whitespace), normalized);
        const bool converted = conversion == Conversion::integer
                                   ? append_integer(output, text, 4300)
                                   : append_number(output, text);
        if (converted) {
            return;
        }
        break;
    }
    case Conversion::structured:
    case Conversion::structured_union:
        if (append_structured(output, raw,
                              conversion == Conversion::structured_union ? parameter : nullptr)) {
            return;
        }
        break;
    case Conversion::string:
        break;
    }
    json::append_quoted(output, raw, true);
}

auto collect_parameters(std::string_view text) {
    std::vector<std::pair<std::string_view, std::string_view>> parameters;
    std::map<std::string_view, std::size_t, std::less<>> positions;
    while (true) {
        const auto start = text.find(parameter_open);
        if (start == std::string_view::npos)
            break;
        text.remove_prefix(start + parameter_open.size());
        auto end = text.find('<');
        while (end != std::string_view::npos && !text.substr(end).starts_with(parameter_close) &&
               !text.substr(end).starts_with(parameter_open)) {
            end = text.find('<', end + 1);
        }
        const bool closed =
            end != std::string_view::npos && text.substr(end).starts_with(parameter_close);
        if (end == std::string_view::npos && !text.empty() && text.back() == '\n') {
            text.remove_suffix(1);
        }
        const auto body = text.substr(0, end);
        const auto separator = body.find('>');
        if (separator != std::basic_string_view<char, std::char_traits<char>>::npos) {
            const auto name = body.substr(0, separator);
            const auto value = trim_line_feeds(body.substr(separator + 1));
            const auto [entry, inserted] = positions.try_emplace(name, parameters.size());
            if (inserted) {
                parameters.emplace_back(name, value);
            } else {
                parameters[entry->second].second = value;
            }
        }
        if (end == std::string_view::npos)
            break;
        text.remove_prefix(end + (closed ? parameter_close.size() : 0));
    }
    return parameters;
}

std::string format_parameters(std::string_view text, Properties* properties) {
    const auto parameters = collect_parameters(text);
    std::string result = "{";
    for (const auto& [name, value] : parameters) {
        if (result.size() != 1)
            result += ", ";
        json::append_quoted(result, name, true);
        result += ": ";
        Parameter* parameter = nullptr;
        if (properties != nullptr) {
            const auto found = properties->find(name);
            if (found != properties->end())
                parameter = &found->second;
        }
        append_parameter(result, value, parameter);
    }
    result += '}';
    return result;
}

bool emit_calls(const ChatOutputSink& sink, std::size_t& index, std::string_view text,
                ToolSchemas& schemas) {
    while (true) {
        const auto start = text.find(function_open);
        if (start == std::string_view::npos)
            return true;
        text.remove_prefix(start + function_open.size());
        const auto end = text.find(function_close);
        const auto body = text.substr(0, end);
        const auto separator = body.find('>');
        if (separator != std::basic_string_view<char, std::char_traits<char>>::npos) {
            const auto name = body.substr(0, separator);
            const auto schema = schemas.find(name);
            const auto parameters = format_parameters(
                body.substr(separator + 1), schema == schemas.end() ? nullptr : &schema->second);
            if (!sink({ChatOutputKind::tool_call, parameters, index++, name})) {
                return false;
            }
        }
        if (end == std::string_view::npos)
            return true;
        text.remove_prefix(end + function_close.size());
    }
}

bool parse_text(std::string_view text, bool has_tools, ToolSchemas& schemas,
                const ChatOutputSink& sink) {
    const auto first = has_tools ? text.find(tool_open) : std::string_view::npos;
    if (!sink({ChatOutputKind::content, text.substr(0, first), 0, {}})) {
        return false;
    }
    if (first == std::string_view::npos) {
        return true;
    }
    auto remaining = text.substr(first);
    bool closed = false;
    std::size_t index = 0;
    while (true) {
        const auto start = remaining.find(tool_open);
        if (start == std::string_view::npos) {
            break;
        }
        remaining.remove_prefix(start + tool_open.size());
        const auto end = remaining.find(tool_close);
        if (end == std::string_view::npos) {
            break;
        }
        closed = true;
        if (!emit_calls(sink, index, remaining.substr(0, end), schemas)) {
            return false;
        }
        remaining.remove_prefix(end + tool_close.size());
    }
    return closed || emit_calls(sink, index, text, schemas);
}

}

std::optional<bool> parse_qwen_tool_calls(std::string_view text, const json::Array* tools,
                                          std::string_view parser, const ChatOutputSink& sink) {
    auto schemas = (tools != nullptr) ? read_tools(*tools) : ToolSchemas{};
    if (parser != qwen_tool_call_parser && parser != "step3p5" && parser != "nanbeige") {
        return std::nullopt;
    }
    return parse_text(text, tools != nullptr && !tools->empty(), schemas, sink);
}

}
