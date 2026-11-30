#include "sglang/model_qwen/detail/plugin/qwen_serving_profile.h"

#include "sglang/model_qwen/detail/plugin/chat_template.h"

#include "sglang/model_qwen/detail/server/qwen/qwen_tool_syntax.h"

#include "sglang/tokenizer/digest.h"
#include "sglang/utf8.h"

#include <fstream>
#include <cmath>
#include <set>

namespace sglang::model_qwen {
namespace {

using json::get;
using json::OrderedObject;
using json::Value;
using namespace std::string_view_literals;

std::string checked_file(const std::filesystem::path& path, std::size_t size,
                         std::string_view digest) {
    std::ifstream stream(path, std::ios::binary);
    std::string contents(size, '\0');
    if (!stream.read(contents.data(), static_cast<std::streamsize>(size)) ||
        stream.peek() != std::char_traits<char>::eof() || tokenizer::sha256(contents) != digest) {
        throw std::runtime_error("Missing or incompatible checkpoint file: " + path.string());
    }
    return contents;
}

std::string checkpoint_literal(std::string_view source, std::string_view prefix) {
    const auto start = source.find(prefix);
    if (start == std::string_view::npos) {
        throw std::logic_error("Missing literal in the pinned chat template");
    }
    source.remove_prefix(start + 1);
    const auto end = source.find(prefix.front());
    if (end == std::string_view::npos) {
        throw std::logic_error("Missing literal delimiter in the pinned chat template");
    }
    std::string result;
    for (std::size_t index = 0; index < end; ++index) {
        if (source[index] == '\\') {
            ++index;
            if (index == end || source[index] != 'n') {
                throw std::logic_error("Unexpected escape in the pinned chat template");
            }
            result += '\n';
        } else {
            result += source[index];
        }
    }
    return result;
}

bool python_space(char32_t scalar) {
    return (scalar >= 0x09 && scalar <= 0x0d) || (scalar >= 0x1c && scalar <= 0x20) ||
           (scalar >= 0x2000 && scalar <= 0x200a) || scalar == 0x85 || scalar == 0xa0 ||
           scalar == 0x1680 || scalar == 0x2028 || scalar == 0x2029 || scalar == 0x202f ||
           scalar == 0x205f || scalar == 0x3000;
}

bool edge_space(std::string_view scalar) {
    if (scalar.size() == 1) {
        return python_space(static_cast<unsigned char>(scalar.front()));
    }
    return scalar.size() >= 2 && scalar.size() <= 3 && python_space(read_utf8(scalar).front());
}

std::string_view trim(std::string_view text) {
    while (!text.empty()) {
        const auto size = utf8_lead(static_cast<unsigned char>(text.front())).size;
        if (!edge_space(text.substr(0, size))) {
            break;
        }
        text.remove_prefix(size);
    }
    while (!text.empty()) {
        auto start = text.size() - 1;
        while ((static_cast<unsigned char>(text[start]) & 0xc0) == 0x80) {
            --start;
        }
        if (!edge_space(text.substr(start))) {
            break;
        }
        text.remove_suffix(text.size() - start);
    }
    return text;
}

std::optional<std::string_view> string(const OrderedObject& object, std::string_view key) {
    const auto* value = get(object, key);
    return (value != nullptr) ? value->string() : std::nullopt;
}

bool boolean(const OrderedObject& object, std::string_view key, bool fallback) {
    const auto* value = get(object, key);
    if (value == nullptr) {
        return fallback;
    }
    if (const auto result = value->boolean()) {
        return *result;
    }
    throw std::invalid_argument("Expected boolean " + std::string(key));
}

struct VisionCounts {
    std::size_t images = 0;
    std::size_t videos = 0;
    bool numbered{};
};

void append_media(std::string& output, const OrderedObject& part, bool image, bool system,
                  VisionCounts& vision, bool count, ChatInput input) {
    if (system) {
        throw std::invalid_argument(image ? "System message cannot contain images."
                                          : "System message cannot contain videos.");
    }
    if (input != ChatInput::checkpoint_template) {
        for (const auto& [key, value] : part) {
            if (key == "type") {
                continue;
            }
            if (key != "image" && key != "image_url" && key != "video" && key != "video_url" &&
                key != "url") {
                throw std::invalid_argument("Unexpected field in a media placeholder: " + key);
            }
            if (!value.is_null()) {
                throw std::invalid_argument("Media payloads are unsupported by the text decoder");
            }
        }
    }
    auto& number = image ? vision.images : vision.videos;
    number += static_cast<std::size_t>(count);
    if (vision.numbered) {
        output += image ? "Picture " : "Video ";
        output += std::to_string(number) + ": ";
    }
    output += image ? "<|vision_start|><|image_pad|><|vision_end|>"
                    : "<|vision_start|><|video_pad|><|vision_end|>";
}

std::string_view render_content(std::string& content, const OrderedObject& message,
                                VisionCounts& vision, bool count, bool system, ChatInput input) {
    const auto* value = get(message, "content");
    if ((value == nullptr) || value->is_null()) {
        return {};
    }
    if (const auto text = value->string()) {
        return trim(*text);
    }
    const auto* parts = value->array();
    if (parts == nullptr) {
        throw std::invalid_argument("Unexpected content type.");
    }
    content.clear();
    for (const auto& value : *parts) {
        const auto* part = value.ordered_object();
        if (part == nullptr) {
            throw std::invalid_argument("Expected an object in content parts");
        }
        const auto type = string(*part, "type");
        if (input != ChatInput::checkpoint_template && !type && get(*part, "type") != nullptr) {
            throw std::invalid_argument("Expected a string content part type");
        }
        const bool image = (get(*part, "image") != nullptr) ||
                           (get(*part, "image_url") != nullptr) || type == "image";
        const bool video = (get(*part, "video") != nullptr) || type == "video";
        if (image || video) {
            append_media(content, *part, image, system, vision, count, input);
        } else {
            const auto text = string(*part, "text");
            if (!text || (input != ChatInput::checkpoint_template && type && type != "text")) {
                throw std::invalid_argument("Unexpected item type in content.");
            }
            content += *text;
        }
    }
    return trim(content);
}

void append_float(std::string& output, double value) {
    if (std::isnan(value)) {
        output += std::signbit(value) ? "-n.n" : "n.n";
        return;
    }
    qwen_tool_syntax::append_float(output, value);
}

void append_template_scalar(std::string& output, const Value& value, bool wire) {
    if (const auto text = value.string()) {
        json::append_quoted(output, *text, true);
    } else if (const auto integer = value.signed_integer()) {
        output += std::to_string(*integer);
    } else if (const auto integer = value.unsigned_integer()) {
        output += std::to_string(*integer);
    } else if (const auto* integer = value.wide_integer()) {
        output += integer->digits;
    } else if (const auto number = value.number()) {
        if (wire && std::isinf(*number)) {
            output += std::signbit(*number) ? "-1e999" : "1e999";
        } else {
            append_float(output, *number);
        }
    } else if (const auto flag = value.boolean()) {
        output += *flag ? "true" : "false";
    } else if (value.is_null()) {
        output += "null";
    } else {
        throw std::logic_error("Expected a value from ordered JSON");
    }
}

struct JsonFrame {
    const OrderedObject* object;
    const json::Array* array;
    std::size_t next = 0;
};

const Value* next_json_value(std::string& output, JsonFrame& frame, bool compact) {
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

void append_template_json(std::string& output, const Value& value, bool compact = false,
                          bool wire = false) {
    std::vector<JsonFrame> frames;
    const auto* current = &value;
    while (current != nullptr) {
        if (const auto* object = current->ordered_object()) {
            output += '{';
            frames.push_back({object, nullptr});
        } else if (const auto* array = current->array()) {
            output += '[';
            frames.push_back({nullptr, array});
        } else {
            append_template_scalar(output, *current, wire);
        }
        current = nullptr;
        while (!frames.empty()) {
            current = next_json_value(output, frames.back(), compact);
            if (current != nullptr) {
                break;
            }
            frames.pop_back();
        }
    }
}

void append_arguments(std::string& output, const Value* value, ChatInput input) {
    if ((value == nullptr) || value->string() == "") {
        return;
    }
    Value parsed;
    const auto* args = value->ordered_object();
    if (const auto text = value->string(); input != ChatInput::checkpoint_template && text) {
        try {
            parsed = parse_chat_arguments(*text, json::ordered);
            args = parsed.ordered_object();
        } catch (const json::ParseError&) {
            throw std::invalid_argument("Tool-call arguments must contain a JSON object");
        }
    }
    if (args == nullptr) {
        throw std::invalid_argument("Tool-call arguments must be an object");
    }
    for (const auto& [name, argument] : *args) {
        output += "<parameter=";
        output += name;
        output += ">\n";
        if (const auto text = argument.string()) {
            output += *text;
        } else {
            append_template_json(output, argument);
        }
        output += "\n</parameter>\n";
    }
}

void append_tool_calls(std::string& output, const OrderedObject& message, bool has_content,
                       ChatInput input) {
    const auto* value = get(message, "tool_calls");
    if ((value == nullptr) || value->is_null()) {
        return;
    }
    const auto* calls = value->array();
    if (calls == nullptr) {
        throw std::invalid_argument("Expected an array of tool calls");
    }
    std::string_view separator = has_content ? "\n\n" : "";
    for (const auto& call : *calls) {
        const auto* function = call.ordered_object();
        if (const auto* type = (function != nullptr) ? get(*function, "type") : nullptr;
            input != ChatInput::checkpoint_template && type != nullptr &&
            type->string() != "function") {
            throw std::invalid_argument("Only function tool-call history is supported");
        }
        if (const auto* wrapper = (function != nullptr) ? get(*function, "function") : nullptr) {
            function = wrapper->ordered_object();
        }
        const auto name = (function != nullptr) ? string(*function, "name") : std::nullopt;
        if (!name) {
            throw std::invalid_argument("Expected a tool-call function name");
        }
        output += separator;
        output += "<tool_call>\n<function=";
        output += *name;
        output += ">\n";
        append_arguments(output, get(*function, "arguments"), input);
        output += "</function>\n</tool_call>";
        separator = "\n";
    }
}

std::string_view reasoning(const OrderedObject& message) {
    for (const auto key : {"reasoning_content"sv, "thinking"sv, "reasoning"sv}) {
        if (const auto* value = get(message, key); (value != nullptr) && !value->is_null()) {
            return trim(value->string().value_or(""));
        }
    }
    return {};
}

bool append_replayed_assistant(std::string& output, const OrderedObject& message, bool thinking,
                               ChatInput input, std::vector<std::size_t>& boundaries) {
    if (input != ChatInput::openai && input != ChatInput::openai_raw) {
        return false;
    }
    const auto* calls = get(message, "tool_calls");
    const auto* value = get(message, "content");
    const auto content =
        value == nullptr || value->is_null() ? std::optional(""sv) : value->string();
    if (!content || (calls != nullptr && !calls->is_null() &&
                     (calls->array() == nullptr || !calls->array()->empty()))) {
        return false;
    }
    if (const auto raw_reasoning = string(message, "reasoning_content")) {
        output += "<think>\n";
        boundaries.push_back(output.size());
        output += *raw_reasoning;
        output += "</think>";
    } else if (!thinking && reasoning(message).empty()) {
        output += "<think>\n\n</think>\n\n";
        boundaries.push_back(output.size());
    } else if (input == ChatInput::openai_raw && reasoning(message).empty() &&
               content->find("</think>") != std::string_view::npos) {
        output += "<think>\n";
        boundaries.push_back(output.size());
    } else {
        return false;
    }
    output += *content;
    return true;
}

struct Turn {
    std::string_view role;
    const OrderedObject* message;
};

std::vector<Turn> read_turns(const OrderedObject& chat) {
    const auto* value = get(chat, "messages");
    const auto* messages = (value != nullptr) ? value->array() : nullptr;
    if ((messages == nullptr) || messages->empty()) {
        throw std::invalid_argument("No messages provided. Expected a nonempty array.");
    }
    std::vector<Turn> turns;
    turns.reserve(messages->size());
    for (const auto& value : *messages) {
        const auto* message = value.ordered_object();
        const auto role = (message != nullptr) ? string(*message, "role") : std::nullopt;
        if (!role) {
            throw std::invalid_argument("Expected a message object with a string role");
        }
        const bool instruction = *role == "root" || *role == "developer";
        turns.push_back({instruction ? "system"sv : *role, message});
    }
    return turns;
}

std::size_t last_query(const std::vector<Turn>& turns, VisionCounts& vision, ChatInput input) {
    std::string scratch;
    for (auto index = turns.size(); index-- > 0;) {
        if (turns[index].role == "user") {
            const auto content =
                render_content(scratch, *turns[index].message, vision, false, false, input);
            constexpr auto open = "<tool_response>"sv;
            constexpr auto close = "</tool_response>"sv;
            if (!content.starts_with(open) || !content.ends_with(close)) {
                return index;
            }
        }
    }
    throw std::invalid_argument("No user query found in messages.");
}

void append_turns(std::string& output, const std::vector<Turn>& turns, VisionCounts& vision,
                  bool thinking, bool preserve, std::size_t query, ChatInput input,
                  std::vector<std::size_t>& boundaries) {
    std::string scratch;
    for (std::size_t index = 0; index < turns.size(); ++index) {
        const auto& [role, message] = turns[index];
        const auto content =
            render_content(scratch, *message, vision, true, role == "system", input);
        if (role == "system") {
            if (index != 0) {
                throw std::invalid_argument("System message must be at the beginning.");
            }
        } else if (role == "user") {
            output += "<|im_start|>user\n";
            output += content;
            output += "<|im_end|>\n";
        } else if (role == "assistant") {
            output += "<|im_start|>assistant\n";
            if (preserve &&
                append_replayed_assistant(output, *message, thinking, input, boundaries)) {
                output += "<|im_end|>\n";
                continue;
            }
            if (preserve || index > query) {
                output += "<think>\n";
                output += reasoning(*message);
                output += "\n</think>\n\n";
            }
            output += content;
            append_tool_calls(output, *message, !content.empty(), input);
            output += "<|im_end|>\n";
        } else if (role == "tool") {
            if (index != 0 && turns[index - 1].role != "tool") {
                output += "<|im_start|>user";
            }
            output += "\n<tool_response>\n";
            output += content;
            output += "\n</tool_response>";
            if (index + 1 == turns.size() || turns[index + 1].role != "tool") {
                output += "<|im_end|>\n";
            }
        } else {
            throw std::invalid_argument("Unexpected message role.");
        }
    }
}

class QwenChatTemplate final : public ChatTemplate {
  public:
    explicit QwenChatTemplate(const std::filesystem::path& checkpoint);
    std::string render(const OrderedObject& chat, ChatInput input) const override;
    std::string render(const OrderedObject& chat, ChatInput input, const ChatTools& selection,
                       std::vector<std::size_t>* boundaries = nullptr,
                       std::size_t* retention_boundary = nullptr) const override;

    std::string_view reasoning_instructions(const OrderedObject& chat) const;
    void append_tools(std::string& output, const json::Array& tools) const;

  private:
    std::string xhigh_;
    std::string low_;
    std::string tools_intro_;
    std::string tools_instructions_;
};

}

QwenChatTemplate::QwenChatTemplate(const std::filesystem::path& checkpoint) {
    checked_file(checkpoint / "tokenizer_config.json", 9984,
                 "207c03c41a06a9c3b0cc527d8a56115159c1eac6b59a4ffae85b646e773d074e");
    const auto source =
        checked_file(checkpoint / "chat_template.jinja", 9004,
                     "af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375");
    xhigh_ = checkpoint_literal(source, "'Reasoning effort is set to xhigh.");
    low_ = checkpoint_literal(source, "'Reasoning effort is set to low.");
    tools_intro_ = checkpoint_literal(source, "\"# Tools");
    tools_instructions_ = checkpoint_literal(source, "'\\n\\nIf you choose to call");
}

namespace {

void collect_tools(std::vector<const Value*>& output, const Value* value) {
    if ((value == nullptr) || value->is_null())
        return;
    const auto* tools = value->array();
    if (tools == nullptr)
        throw std::invalid_argument("Expected an array of tool schemas");
    for (const auto& tool : *tools)
        output.push_back(&tool);
}

void collect_message_tools(std::vector<const Value*>& output, const OrderedObject& chat) {
    const auto* list = get(chat, "messages");
    if ((list == nullptr) || (list->array() == nullptr))
        return;
    for (const auto& message : *list->array()) {
        const auto* tools = get_ordered(message, "tools");
        if ((tools == nullptr) || tools->is_null())
            continue;
        const auto* role = get_ordered(message, "role");
        if ((role != nullptr) && (role->string() == "system" || role->string() == "developer" ||
                                  role->string() == "root")) {
            collect_tools(output, tools);
        } else if ((tools->array() == nullptr) || !tools->array()->empty()) {
            throw std::invalid_argument("Message tools require a privileged instruction role");
        }
    }
}

ChatToolChoice read_tool_choice(const Value* selector, std::string_view& selected) {
    if ((selector == nullptr) || selector->is_null() || selector->string() == "auto") {
        return ChatToolChoice::automatic;
    }
    if (selector->string() == "none")
        return ChatToolChoice::none;
    if (selector->string() == "required")
        return ChatToolChoice::required;
    const auto* type = get_ordered(*selector, "type");
    const auto* function = get_ordered(*selector, "function");
    const auto* name = function != nullptr ? get_ordered(*function, "name") : nullptr;
    const auto text = name != nullptr ? name->string() : std::nullopt;
    if (type == nullptr || type->string() != "function" || !text || text->empty()) {
        throw std::invalid_argument("Unsupported tool_choice. Expected auto, none, required, "
                                    "or a named function.");
    }
    selected = *text;
    return ChatToolChoice::named;
}

}

bool ChatTools::forced() const {
    return choice == ChatToolChoice::required || choice == ChatToolChoice::named;
}

ChatTemplate::~ChatTemplate() = default;

ChatTemplate::ChatTemplate() = default;
ChatTemplate::ChatTemplate(const ChatTemplate&) = default;
ChatTemplate& ChatTemplate::operator=(const ChatTemplate&) = default;
ChatTemplate::ChatTemplate(ChatTemplate&&) noexcept = default;
ChatTemplate& ChatTemplate::operator=(ChatTemplate&&) noexcept = default;

json::Value parse_chat_arguments(std::string_view arguments, const json::ParseOptions& syntax) {
    auto parsed = json::parse(arguments, syntax);
    if (parsed.ordered_object() == nullptr) {
        throw std::invalid_argument("Tool-call arguments must be an object");
    }
    return parsed;
}

std::string_view trim_chat_text(std::string_view text) {
    return trim(text);
}

void qwen_tool_syntax::append_json(std::string& output, const Value& value) {
    append_template_json(output, value);
}

std::string chat_template_json(const json::Value& value, bool compact) {
    std::string serialized;
    append_template_json(serialized, value, compact);
    return serialized;
}

std::string model_wire_json(const json::Value& value) {
    std::string serialized;
    append_template_json(serialized, value, true, true);
    return serialized;
}

ChatTools select_qwen_chat_tools(const OrderedObject& chat) {
    ChatTools output;
    std::string_view selected;
    output.choice = read_tool_choice(get(chat, "tool_choice"), selected);
    if (const auto* parallel = get(chat, "parallel_tool_calls")) {
        if (!parallel->boolean()) {
            throw std::invalid_argument("Expected boolean parallel_tool_calls");
        }
        output.parallel = *parallel->boolean();
    }
    std::vector<const Value*> effective;
    collect_tools(effective, get(chat, "tools"));
    collect_message_tools(effective, chat);
    if (output.choice == ChatToolChoice::none)
        return output;
    std::set<std::string_view> names;
    for (const auto* tool : effective) {
        const auto* type = get_ordered(*tool, "type");
        const auto* function = get_ordered(*tool, "function");
        const auto* value = function != nullptr ? get_ordered(*function, "name") : nullptr;
        const auto name = (value != nullptr) ? value->string().value_or("") : ""sv;
        if ((type == nullptr) || type->string() != "function" || name.empty() || name.size() > 64 ||
            name.find_first_of("<>\r\n") !=
                std::basic_string_view<char, std::char_traits<char>>::npos ||
            !names.emplace(name).second) {
            throw std::invalid_argument("Expected unique function tools with valid names");
        }
        if (output.choice == ChatToolChoice::named && name != selected)
            continue;
        const auto* strict = get_ordered(*function, "strict");
        if ((strict != nullptr) && !strict->is_null()) {
            if (!strict->boolean())
                throw std::invalid_argument("Expected boolean function.strict");
            output.strict |= *strict->boolean();
        }
        output.tools.push_back(*tool);
    }
    if (output.forced() && output.tools.empty()) {
        throw std::invalid_argument("Required or named tool_choice needs an advertised function");
    }
    return output;
}

std::string QwenChatTemplate::render(const OrderedObject& chat, ChatInput input) const {
    return render(chat, input, select_qwen_chat_tools(chat));
}

std::string_view QwenChatTemplate::reasoning_instructions(const OrderedObject& chat) const {
    const auto* value = get(chat, "reasoning_effort");
    const auto effort = value != nullptr ? value->string() : std::optional("xhigh"sv);
    if (effort == "xhigh") {
        return xhigh_;
    }
    if (effort == "low") {
        return low_;
    }
    if (effort == "medium") {
        return {};
    }
    throw std::invalid_argument("Unexpected reasoning effort. Expected xhigh, medium or low.");
}

void QwenChatTemplate::append_tools(std::string& output, const json::Array& tools) const {
    output += tools_intro_;
    for (const auto& tool : tools) {
        if (tool.ordered_object() == nullptr) {
            throw std::invalid_argument("Expected a tool schema object");
        }
        output += '\n';
        append_template_json(output, tool);
    }
    output += "\n</tools>";
    output += tools_instructions_;
}

std::string QwenChatTemplate::render(const OrderedObject& chat, ChatInput input,
                                     const ChatTools& selection,
                                     std::vector<std::size_t>* boundaries,
                                     std::size_t* retention_boundary) const {
    auto turns = read_turns(chat);
    const bool thinking = boolean(chat, "enable_thinking", true);
    const bool preserve = boolean(chat, "preserve_thinking", true);
    const bool generation =
        boolean(chat, "add_generation_prompt", input != ChatInput::checkpoint_template);
    VisionCounts vision{0, 0, boolean(chat, "add_vision_id", false)};
    std::string output;
    const auto instructions = thinking ? reasoning_instructions(chat) : std::string_view{};
    const auto& tools = selection.tools;
    std::string scratch;
    const auto system =
        turns.front().role == "system"
            ? render_content(scratch, *turns.front().message, vision, false, true, input)
            : std::string_view{};
    const bool has_tools = !tools.empty();
    if (!instructions.empty() || has_tools || !system.empty()) {
        output += "<|im_start|>system\n";
        output += instructions;
        if (!instructions.empty() && (has_tools || !system.empty())) {
            output += "\n\n";
        }
        if (has_tools) {
            append_tools(output, tools);
            if (!system.empty()) {
                output += "\n\n";
            }
        }
        output += system;
        output += "<|im_end|>\n";
    }
    const auto query = last_query(turns, vision, input);
    std::vector<std::size_t> unused_boundaries;
    append_turns(output, turns, vision, thinking, preserve, query, input,
                 boundaries == nullptr ? unused_boundaries : *boundaries);
    if (retention_boundary != nullptr) {
        const auto role = turns.back().role;
        *retention_boundary = generation && (role == "user" || role == "tool") ? output.size() : 0;
    }
    if (generation) {
        output += "<|im_start|>assistant\n<think>\n";
        if (!thinking) {
            output += "\n</think>\n\n";
        }
    }
    return output;
}

std::unique_ptr<const ChatTemplate>
load_qwen_chat_template(const std::filesystem::path& checkpoint) {
    return std::make_unique<const QwenChatTemplate>(checkpoint);
}

}
