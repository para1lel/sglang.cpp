#include "sglang/model_qwen/detail/plugin/qwen_parser.h"
#include "sglang/model_qwen/detail/plugin/qwen_serving_profile.h"

#include "sglang/model_qwen/detail/server/qwen/qwen_tool_syntax.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <list>
#include <span>

namespace sglang::model_qwen {
namespace {

using namespace std::string_view_literals;
using namespace qwen_tool_syntax;
using Args = std::vector<ChatArgumentType>;
using Type = ChatArgumentType;

constexpr auto think_open = "<think>"sv;
constexpr auto think_close = "</think>"sv;
constexpr auto whitespace = " \t\r\n"sv;

Type argument_type(const json::Value& value) {
    const auto text = value.string();
    constexpr std::array names{
        "string"sv, "integer"sv, "number"sv, "boolean"sv, "object"sv, "array"sv, "null"sv,
    };
    const auto* const match = std::find(names.begin(), names.end(), text);
    if (match == names.end()) {
        throw std::invalid_argument("Unsupported tool parameter type");
    }
    return static_cast<Type>(match - names.begin());
}

std::span<const json::Value> read_type(const json::Value& schema, Args& types) {
    if (schema.ordered_object() == nullptr || get_ordered(schema, "$ref") != nullptr)
        throw std::invalid_argument("Expected a supported tool parameter schema");
    if (const auto* type = get_ordered(schema, "type")) {
        if (const auto* array = type->array(); array != nullptr && !array->empty()) {
            for (const auto& item : *array)
                types.push_back(argument_type(item));
        } else {
            types.push_back(argument_type(*type));
        }
        return {};
    }
    const auto* choices = get_ordered(schema, "anyOf");
    if (choices == nullptr)
        choices = get_ordered(schema, "oneOf");
    if (choices == nullptr) {
        types.push_back(Type::string);
        return {};
    }
    if (const auto* array = choices->array(); array != nullptr && !array->empty())
        return *array;
    throw std::invalid_argument("Expected a nonempty tool parameter type union");
}

void read_types(const json::Value& schema, Args& types) {
    constexpr std::size_t max_depth = 32;
    std::array<std::span<const json::Value>, max_depth + 1> pending;
    pending.front() = {&schema, 1};
    std::size_t depth = 0;
    for (;;) {
        auto& siblings = pending[depth];
        if (siblings.empty()) {
            if (depth == 0)
                return;
            --depth;
            continue;
        }
        const auto children = read_type(siblings.front(), types);
        siblings = siblings.subspan(1);
        if (!children.empty()) {
            if (depth == max_depth)
                throw std::invalid_argument("Expected a supported tool parameter schema");
            pending[++depth] = children;
        }
    }
}

bool valid_label(std::string_view name) {
    return !name.empty() && name.find_first_of("<>\r\n") == std::string_view::npos &&
           trim(name, whitespace) == name;
}

std::string_view schema_name(const json::Value* value) {
    const auto name = (value != nullptr) ? value->string().value_or("") : ""sv;
    if (!valid_label(name)) {
        throw std::invalid_argument("Expected a nonempty tool or tool parameter name");
    }
    return name;
}

void read_enum_values(ChatToolProperty& property, const json::Value* choices) {
    if ((choices == nullptr) || (choices->array() == nullptr)) {
        return;
    }
    for (const auto& value : *choices->array()) {
        std::string spelling;
        if (const auto text = value.string()) {
            json::append_quoted(spelling, *text);
            property.enum_values.emplace(*text, std::move(spelling));
            continue;
        }
        if (const auto integer = value.signed_integer()) {
            spelling = std::to_string(*integer);
        } else if (const auto integer = value.unsigned_integer()) {
            spelling = std::to_string(*integer);
        } else if (const auto flag = value.boolean()) {
            spelling = *flag ? "true" : "false";
        } else if (value.is_null()) {
            spelling = "null";
        } else {
            continue;
        }
        property.enum_values.emplace(spelling, spelling);
    }
}

void read_properties(ChatToolSchema& schema, const json::OrderedObject& properties) {
    for (const auto& [name, property] : properties) {
        if (!valid_label(name))
            throw std::invalid_argument("Expected a valid tool parameter name");
        auto& output = schema.properties[name];
        read_types(property, output.types);
        if (schema.strict && get_ordered(property, "type") == nullptr)
            read_enum_values(output, get_ordered(property, "enum"));
    }
}

ChatToolSchema read_schema(const json::Value* value, bool strict) {
    ChatToolSchema schema;
    schema.strict = strict;
    if ((value == nullptr) || value->is_null()) {
        return schema;
    }
    const auto* type = get_ordered(*value, "type");
    if ((value->ordered_object() == nullptr) || ((type != nullptr) && type->string() != "object") ||
        get_ordered(*value, "$ref") != nullptr || get_ordered(*value, "anyOf") != nullptr ||
        get_ordered(*value, "oneOf") != nullptr) {
        throw std::invalid_argument("Expected an object as the tool parameters schema");
    }
    if (const auto* props = get_ordered(*value, "properties")) {
        const auto* object = props->ordered_object();
        if (object == nullptr) {
            throw std::invalid_argument("Expected an object for tool parameter properties");
        }
        read_properties(schema, *object);
    }
    if (const auto* required = get_ordered(*value, "required")) {
        const auto* array = required->array();
        if (array == nullptr) {
            throw std::invalid_argument("Expected an array for required tool parameters");
        }
        for (const auto& item : *array) {
            schema.required.emplace(schema_name(&item));
        }
    }
    if (const auto* additional = get_ordered(*value, "additionalProperties")) {
        if (const auto flag = additional->boolean()) {
            schema.additional_properties = *flag;
        } else {
            throw std::invalid_argument("Expected boolean additionalProperties for tools");
        }
    }
    return schema;
}

bool append_number(std::string& output, std::string_view text) {
    if (append_integer(output, text)) {
        return true;
    }
    double number = 0;
    if (parse_float(text, number) != std::errc{} || !std::isfinite(number)) {
        return false;
    }
    char buffer[64];
    const auto formatted = std::to_chars(buffer, buffer + sizeof(buffer), number);
    append_float_spelling(output, {buffer, static_cast<std::size_t>(formatted.ptr - buffer)});
    return true;
}

bool append_boolean(std::string& output, std::string_view text) {
    if (equals_folded(text, "true")) {
        output += "true";
    } else if (equals_folded(text, "false")) {
        output += "false";
    } else {
        return false;
    }
    return true;
}

bool append_collection(std::string& output, std::string_view text, Type type) {
    try {
        const auto value = json::parse(text);
        if (type == Type::object ? value.object() != nullptr : value.array() != nullptr) {
            output += text;
            return true;
        }
    } catch (const json::ParseError&) {
        return false;
    }
    return false;
}

bool append_argument(std::string& output, std::string_view raw, Type type) {
    const auto text = trim(raw, whitespace);
    switch (type) {
    case Type::string:
        json::append_quoted(output, raw);
        return true;
    case Type::integer:
        return append_integer(output, text);
    case Type::number:
        return append_number(output, text);
    case Type::boolean:
        return append_boolean(output, text);
    case Type::object:
    case Type::array:
        return append_collection(output, text, type);
    case Type::null:
        if (raw != "null") {
            return false;
        }
        output += "null";
        return true;
    }
    return false;
}

}

bool ChatOutputOptions::enabled() const {
    return separate_reasoning || !tools.empty();
}

bool ChatOutputOptions::accepts_tool_calls(std::size_t calls) const {
    return !tools.empty() && (parallel_tool_calls || calls == 0);
}

void read_chat_tools(ChatOutputOptions& options, const json::Array& tools) {
    for (const auto& tool : tools) {
        const auto* type = get_ordered(tool, "type");
        const auto* function = get_ordered(tool, "function");
        if ((type == nullptr) || type->string() != "function" || (function == nullptr)) {
            throw std::invalid_argument("Only function tools are supported");
        }
        const auto name = schema_name(get_ordered(*function, "name"));
        const auto* strict = get_ordered(*function, "strict");
        auto schema = read_schema(get_ordered(*function, "parameters"),
                                  (strict != nullptr) && strict->boolean().value_or(false));
        if (!options.tools.emplace(name, std::move(schema)).second) {
            throw std::invalid_argument("Duplicate tool name");
        }
    }
}

void read_chat_tools(ChatOutputOptions& options, const json::Value* tools) {
    if ((tools == nullptr) || tools->is_null()) {
        return;
    }
    const auto* array = tools->array();
    if (array == nullptr) {
        throw std::invalid_argument("Expected an array of function tools");
    }
    read_chat_tools(options, *array);
}

namespace {

enum class FrameAction { next, wait, close, restart, nested, abandon };

struct FrameSpan {
    std::size_t start;
    std::size_t end;
};

struct FrameScan {
    FrameAction action;
    std::size_t position = 0;
};

class ToolFrame {
  public:
    explicit ToolFrame(const ChatOutputOptions* options, std::size_t start = 0)
        : options_(options), start_(start), position_(start + tool_open.size()) {
    }

    FrameScan scan(std::string_view input);
    void resume(FrameScan result, ToolFrame& child);
    bool complete_truncated(std::string_view input);
    void release_recovery(std::list<FrameSpan>& spans) {
        spans.splice(spans.end(), provisional_);
    }
    std::string_view name() const {
        return (schema_ != nullptr) && syntax_valid_ && arguments_valid_ ? name_
                                                                         : std::string_view{};
    }
    const std::string& arguments() const {
        return arguments_;
    }

  private:
    enum class State {
        function,
        function_name,
        parameters,
        parameter_name,
        value,
        value_tool,
        close,
        recover,
    };

    struct Marker {
        std::string_view tag;
        State next;
    };

    bool marker(std::string_view input, Marker transition);
    FrameScan advance(std::string_view input);
    FrameScan parameters(std::string_view input);
    FrameScan value_tool(std::string_view input);
    FrameScan close(std::string_view input);
    std::optional<FrameScan> recover_at(std::string_view input);
    bool label(std::string_view input, bool function);
    FrameScan value(std::string_view input);
    FrameScan recover(std::string_view input);
    void convert(std::string_view raw, bool partial = false);
    bool ignoring_marker(char ch);

    const ChatOutputOptions* options_;
    const ChatToolSchema* schema_ = nullptr;
    State state_ = State::function;
    std::size_t start_;
    std::size_t position_;
    std::size_t field_start_ = 0;
    std::size_t nested_start_ = 0;
    std::list<FrameSpan> provisional_;
    std::string name_;
    std::string key_;
    std::string arguments_ = "{";
    std::set<std::string, std::less<>> seen_;
    bool syntax_valid_ = true;
    bool arguments_valid_ = true;
    bool value_started_ = false;
    bool json_value_ = false;
    bool quoted_ = false;
    bool escaped_ = false;
};

bool ToolFrame::marker(std::string_view input, Marker transition) {
    const auto [tag, next] = transition;
    const auto remaining = input.substr(position_);
    if (remaining.starts_with(tag)) {
        position_ += tag.size();
        field_start_ = position_;
        state_ = next;
        return true;
    }
    if (tag.starts_with(remaining)) {
        return false;
    }
    state_ = State::recover;
    return true;
}

bool ToolFrame::label(std::string_view input, bool function) {
    const auto end = input.find_first_of("<>\r\n", position_);
    if (end == std::string_view::npos) {
        position_ = input.size();
        return false;
    }
    const auto parsed = input.substr(field_start_, end - field_start_);
    if (input[end] != '>') {
        state_ = State::recover;
        position_ = end;
        return true;
    }
    syntax_valid_ = syntax_valid_ && valid_label(parsed);
    position_ = end + 1;
    if (function) {
        if ((options_ != nullptr) && syntax_valid_) {
            name_ = parsed;
            if (const auto it = options_->tools.find(parsed); it != options_->tools.end()) {
                schema_ = &it->second;
            }
        }
        state_ = State::parameters;
    } else {
        key_ = parsed;
        field_start_ = position_;
        value_started_ = json_value_ = quoted_ = escaped_ = false;
        state_ = State::value;
    }
    return true;
}

void ToolFrame::convert(std::string_view raw, bool partial) {
    if ((schema_ == nullptr) || !syntax_valid_ || !arguments_valid_) {
        return;
    }
    const auto property = schema_->properties.find(key_);
    const bool unknown = property == schema_->properties.end() && !schema_->additional_properties;
    if (partial && (unknown || (seen_.count(key_) != 0U))) {
        return;
    }
    if (!seen_.emplace(key_).second) {
        arguments_valid_ = false;
        return;
    }
    raw = trim_line_feeds(raw);
    if (unknown) {
        arguments_valid_ = false;
        return;
    }
    if (seen_.size() != 1) {
        arguments_ += ',';
    }
    json::append_quoted(arguments_, key_);
    arguments_ += ':';
    if (!schema_->strict && equals_folded(raw, "null")) {
        arguments_ += "null";
    } else if (property == schema_->properties.end()) {
        json::append_quoted(arguments_, raw);
    } else {
        const auto& [types, choices] = property->second;
        if (choices.empty()) {
            const auto convert = [&](Type type) { return append_argument(arguments_, raw, type); };
            arguments_valid_ = std::any_of(types.begin(), types.end(), convert);
        } else {
            const auto choice = choices.find(raw);
            arguments_valid_ = choice != choices.end();
            if (arguments_valid_) {
                arguments_ += choice->second;
            }
        }
        if (partial && !arguments_valid_) {
            json::append_quoted(arguments_, raw);
            arguments_valid_ = true;
        }
    }
}

bool ToolFrame::ignoring_marker(char ch) {
    if (!value_started_ &&
        whitespace.find(ch) == std::basic_string_view<char, std::char_traits<char>>::npos) {
        value_started_ = true;
        json_value_ = ch == '{' || ch == '[';
        if (json_value_ && (schema_ != nullptr) && schema_->strict) {
            const auto property = schema_->properties.find(key_);
            if (property != schema_->properties.end()) {
                const auto& types = property->second.types;
                const auto structured = [](Type type) {
                    return type == Type::object || type == Type::array;
                };
                json_value_ = std::any_of(types.begin(), types.end(), structured);
            }
        }
    }
    if (quoted_) {
        if (escaped_) {
            escaped_ = false;
        } else if (ch == '\\') {
            escaped_ = true;
        } else if (ch == '"') {
            quoted_ = false;
        }
        return true;
    }
    quoted_ = json_value_ && ch == '"';
    return ch != '<';
}

FrameScan ToolFrame::value(std::string_view input) {
    constexpr std::array markers{
        parameter_close, parameter_open, function_close, tool_close, tool_open,
    };
    for (; position_ < input.size(); ++position_) {
        if (ignoring_marker(input[position_])) {
            continue;
        }
        const auto rest = input.substr(position_);
        for (const auto tag : markers) {
            if (rest.starts_with(tag)) {
                if (tag == parameter_close) {
                    convert(input.substr(field_start_, position_ - field_start_));
                    position_ += tag.size();
                    provisional_.clear();
                    state_ = State::parameters;
                } else if (tag == tool_open) {
                    nested_start_ = position_;
                    position_ += tag.size();
                    state_ = State::value_tool;
                } else if (tag == function_close || tag == tool_close) {
                    return {FrameAction::abandon, position_ + tag.size()};
                } else {
                    provisional_.clear();
                    state_ = State::recover;
                }
                return {FrameAction::next};
            }
            if (tag.starts_with(rest)) {
                return {FrameAction::wait};
            }
        }
    }
    return {FrameAction::wait};
}

std::optional<FrameScan> ToolFrame::recover_at(std::string_view input) {
    constexpr std::array markers{
        tool_close, tool_open, function_open, parameter_open, parameter_close,
    };
    const auto rest = input.substr(position_);
    for (const auto tag : markers) {
        if (tag.starts_with(rest) && rest.size() < tag.size())
            return FrameScan{FrameAction::wait};
        if (!rest.starts_with(tag))
            continue;
        if (tag == tool_close)
            return FrameScan{FrameAction::close, position_ + tag.size()};
        if (tag == tool_open || (tag == parameter_close && start_ != 0))
            return FrameScan{FrameAction::restart, position_};
        if (tag == function_open || tag == parameter_open) {
            const auto next = tag == function_open ? State::function_name : State::parameter_name;
            marker(input, {tag, next});
            return FrameScan{FrameAction::next};
        }
    }
    return std::nullopt;
}

FrameScan ToolFrame::recover(std::string_view input) {
    syntax_valid_ = false;
    while (position_ < input.size()) {
        const auto next = input.find('<', position_);
        position_ = next == std::string_view::npos ? input.size() : next;
        if (const auto result = recover_at(input))
            return *result;
        ++position_;
    }
    return {FrameAction::wait};
}

FrameScan ToolFrame::parameters(std::string_view input) {
    const auto rest = input.substr(position_);
    const bool closing = rest.starts_with(function_close) || function_close.starts_with(rest);
    const auto transition = closing ? Marker{function_close, State::close}
                                    : Marker{parameter_open, State::parameter_name};
    return {marker(input, transition) ? FrameAction::next : FrameAction::wait};
}

FrameScan ToolFrame::value_tool(std::string_view input) {
    const auto rest = input.substr(position_);
    if (rest.starts_with(function_open))
        return {FrameAction::nested, nested_start_};
    if (function_open.starts_with(rest))
        return {FrameAction::wait};
    state_ = State::value;
    return {FrameAction::next};
}

FrameScan ToolFrame::close(std::string_view input) {
    if (!input.substr(position_).starts_with(tool_close))
        return {
            marker(input, {tool_close, State::recover}) ? FrameAction::next : FrameAction::wait,
        };
    if (schema_ != nullptr) {
        const auto seen = [&](const auto& name) { return seen_.count(name); };
        arguments_valid_ = arguments_valid_ &&
                           std::all_of(schema_->required.begin(), schema_->required.end(), seen);
        arguments_ += '}';
    }
    return {FrameAction::close, position_ + tool_close.size()};
}

FrameScan ToolFrame::advance(std::string_view input) {
    switch (state_) {
    case State::function:
        return {
            marker(input, {function_open, State::function_name}) ? FrameAction::next
                                                                 : FrameAction::wait,
        };
    case State::function_name:
    case State::parameter_name:
        return {
            label(input, state_ == State::function_name) ? FrameAction::next : FrameAction::wait,
        };
    case State::parameters:
        return parameters(input);
    case State::value:
        return value(input);
    case State::value_tool:
        return value_tool(input);
    case State::close:
        return close(input);
    case State::recover:
        return recover(input);
    }
    std::unreachable();
}

FrameScan ToolFrame::scan(std::string_view input) {
    for (;;) {
        if (state_ == State::function || state_ == State::parameters || state_ == State::close ||
            state_ == State::value_tool) {
            const auto next = input.find_first_not_of(whitespace, position_);
            position_ = next == std::string_view::npos ? input.size() : next;
        }
        const auto result = advance(input);
        if (result.action != FrameAction::next)
            return result;
    }
}

void ToolFrame::resume(FrameScan result, ToolFrame& child) {
    if (result.action == FrameAction::close && child.syntax_valid_) {
        provisional_.push_back({child.start_, result.position});
    } else if (result.action == FrameAction::abandon) {
        child.release_recovery(provisional_);
    }
    position_ = result.position;
    state_ = State::value;
}

std::string_view without_partial_marker(std::string_view raw) {
    const auto start = raw.rfind('<');
    if (start == std::string_view::npos) {
        return raw;
    }
    const auto tail = raw.substr(start);
    constexpr std::array markers{parameter_close, parameter_open, function_close, tool_close};
    const auto partial = [&](std::string_view tag) {
        return tail.size() < tag.size() && tag.starts_with(tail);
    };
    return std::any_of(markers.begin(), markers.end(), partial) ? raw.substr(0, start) : raw;
}

bool ToolFrame::complete_truncated(std::string_view input) {
    if ((schema_ == nullptr) || !syntax_valid_ || !arguments_valid_) {
        return false;
    }
    if (state_ == State::value || state_ == State::value_tool) {
        convert(without_partial_marker(input.substr(field_start_)), true);
    } else if (state_ != State::parameters && state_ != State::parameter_name &&
               state_ != State::close) {
        return false;
    }
    arguments_ += '}';
    return arguments_valid_;
}

}

class ChatToolFrame {
  public:
    explicit ChatToolFrame(const ChatOutputOptions& options) : frames_{ToolFrame(&options)} {
    }

    std::size_t scan(std::string_view input, bool final, bool truncated = false);
    bool emit(std::string_view input, const ChatOutputOptions& options, std::size_t& calls,
              const ChatOutputSink& sink) const;

  private:
    std::string_view name() const {
        return complete_ ? frames_.front().name() : std::string_view{};
    }
    const std::string& arguments() const {
        return frames_.front().arguments();
    }

    std::vector<ToolFrame> frames_;
    std::list<FrameSpan> recovery_;
    bool complete_ = false;
    bool dropped_ = false;
};

std::size_t ChatToolFrame::scan(std::string_view input, bool final, bool truncated) {
    for (;;) {
        auto& frame = frames_.back();
        const auto step = frame.scan(input);
        if (step.action == FrameAction::nested) {
            frames_.emplace_back(nullptr, step.position);
        } else if (step.action == FrameAction::wait) {
            if (!final) {
                return 0;
            }
            if (truncated) {
                complete_ = frames_.front().complete_truncated(input);
                dropped_ = !complete_;
                return input.size();
            }
            for (auto& pending : frames_) {
                pending.release_recovery(recovery_);
            }
            return input.size();
        } else if (frames_.size() == 1) {
            complete_ = step.action == FrameAction::close;
            if (step.action == FrameAction::abandon) {
                frame.release_recovery(recovery_);
            }
            return step.position;
        } else {
            frames_[frames_.size() - 2].resume(step, frame);
            frames_.pop_back();
        }
    }
}

bool ChatToolFrame::emit(std::string_view input, const ChatOutputOptions& options,
                         std::size_t& calls, const ChatOutputSink& sink) const {
    const auto content = [&](std::string_view raw) {
        return raw.empty() || sink({ChatOutputKind::content, raw, 0, {}});
    };
    if (!name().empty()) {
        return sink({ChatOutputKind::tool_call, arguments(), calls++, name()});
    }
    if (dropped_) {
        return true;
    }
    std::size_t emitted = 0;
    for (const auto& span : recovery_) {
        if (!options.accepts_tool_calls(calls)) {
            break;
        }
        if (!content(input.substr(emitted, span.start - emitted))) {
            return false;
        }
        const auto raw = input.substr(span.start, span.end - span.start);
        ChatToolFrame child(options);
        child.scan(raw, false);
        const bool ready =
            child.name().empty()
                ? content(raw)
                : sink({ChatOutputKind::tool_call, child.arguments(), calls++, child.name()});
        if (!ready) {
            return false;
        }
        emitted = span.end;
    }
    return content(input.substr(emitted));
}

ChatOutputParser::ChatOutputParser(const ChatOutputOptions& options) : options_(options) {
    if (options.separate_reasoning)
        phase_ = options.prompt_has_open_think ? Phase::reasoning : Phase::opening;
}

ChatOutputParser::~ChatOutputParser() = default;

}

namespace sglang::model_qwen {

std::optional<SeparatedReasoning> separate_qwen_reasoning(QwenReasoningInput input) {
    auto [text, parser_name] = input;
    using qwen_tool_syntax::equals_folded;
    constexpr std::array<std::string_view, 6> parsers{
        qwen_reasoning_parser, "qwen3-thinking", "dots", "interns1", "minimax", "nanbeige",
    };
    const auto* const parser = std::ranges::find_if(
        parsers, [&](std::string_view name) { return equals_folded(parser_name, name); });
    if (parser == parsers.end())
        return std::nullopt;
    const bool force_reasoning = *parser == "qwen3-thinking" || *parser == "minimax";
    if (!force_reasoning && text.find(think_open) == std::string_view::npos) {
        return SeparatedReasoning{{}, std::string(text)};
    }
    while (text.starts_with(think_open)) {
        text.remove_prefix(think_open.size());
    }
    const auto tool = text.find(tool_open);
    const auto close = text.substr(0, tool).find(think_close);
    if (close == std::string_view::npos) {
        return SeparatedReasoning{
            std::string(text.substr(0, tool)),
            tool == std::string_view::npos ? std::string{} : std::string(text.substr(tool)),
        };
    }
    return SeparatedReasoning{
        std::string(text.substr(0, close)),
        std::string(text.substr(close + think_close.size())),
    };
}

}

namespace sglang::model_qwen {

std::size_t ChatOutputParser::calls() const {
    return calls_;
}

bool ChatOutputParser::emit_text(std::string_view text, const ChatOutputSink& sink) {
    if (text.empty()) {
        return true;
    }
    if (phase_ != Phase::reasoning) {
        return sink({ChatOutputKind::content, text, 0, {}});
    }
    if (options_.stream_reasoning) {
        return sink({ChatOutputKind::reasoning, text, 0, {}});
    }
    reasoning_ += text;
    return true;
}

bool ChatOutputParser::flush_reasoning(const ChatOutputSink& sink) {
    const bool ok = reasoning_.empty() || sink({ChatOutputKind::reasoning, reasoning_, 0, {}});
    reasoning_.clear();
    return ok;
}

ChatOutputParser::Progress ChatOutputParser::drain_tag(std::string_view& input, bool final,
                                                       bool truncated, const ChatOutputSink& sink) {
    const bool reasoning = phase_ == Phase::reasoning;
    const bool tools = options_.accepts_tool_calls(calls_);
    if (reasoning && input.starts_with(think_close)) {
        if (!flush_reasoning(sink))
            return Progress::cancel;
        phase_ = Phase::content;
        input.remove_prefix(think_close.size());
    } else if (tools && input.starts_with(tool_open)) {
        if (!flush_reasoning(sink))
            return Progress::cancel;
        phase_ = Phase::content;
        tool_ = std::make_unique<ChatToolFrame>(options_);
    } else if (!final && ((reasoning && think_close.starts_with(input)) ||
                          (tools && tool_open.starts_with(input)))) {
        return Progress::wait;
    } else if (truncated && tools && tool_open.starts_with(input)) {
        input = {};
    } else {
        const auto next = input.find('<', 1);
        if (!emit_text(input.substr(0, next), sink))
            return Progress::cancel;
        input.remove_prefix(std::min(next, input.size()));
    }
    return Progress::advance;
}

bool ChatOutputParser::drain(bool final, const ChatOutputSink& sink) {
    std::string_view input(pending_);
    if (phase_ == Phase::opening) {
        if (input.starts_with(think_open)) {
            input.remove_prefix(think_open.size());
            phase_ = Phase::reasoning;
        } else if (!final && think_open.starts_with(input)) {
            return true;
        } else {
            phase_ = Phase::content;
        }
    }
    while (!input.empty()) {
        const bool truncated = final && truncated_ && options_.complete_truncated_calls;
        if (tool_) {
            const auto length = tool_->scan(input, final, truncated);
            if (length == 0) {
                break;
            }
            if (!tool_->emit(input.substr(0, length), options_, calls_, sink)) {
                return false;
            }
            tool_.reset();
            input.remove_prefix(length);
            continue;
        }
        const auto split = input.find('<');
        if (!emit_text(input.substr(0, split), sink)) {
            return false;
        }
        input.remove_prefix(std::min(split, input.size()));
        if (input.empty()) {
            break;
        }
        const auto progress = drain_tag(input, final, truncated, sink);
        if (progress == Progress::cancel)
            return false;
        if (progress == Progress::wait)
            break;
    }
    pending_.erase(0, pending_.size() - input.size());
    return !final || flush_reasoning(sink);
}

bool ChatOutputParser::push(std::string_view text, const ChatOutputSink& sink) {
    if (!options_.enabled()) {
        return emit_text(text, sink);
    }
    pending_.append(text);
    return drain(false, sink);
}

bool ChatOutputParser::finish(ChatEnd end, const ChatOutputSink& sink) {
    if (end == ChatEnd::cancel) {
        pending_.clear();
        reasoning_.clear();
        tool_.reset();
        return true;
    }
    truncated_ = end == ChatEnd::length;
    return drain(true, sink);
}

}
