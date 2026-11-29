#include "sglang/server/tokenization.h"

#include "detail/json_options.h"
#include "sglang/json.h"
#include "sglang/server/anthropic_count.h"
#include "sglang/server/model_client.h"
#include "sglang/server/completions.h"
#include "sglang/server/http.h"
#include "sglang/server/tokenization_validation.h"
#include "sglang/utf8.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <iostream>

namespace sglang::server {
namespace {

constexpr std::string_view bad_request = "400 Bad Request";

[[noreturn]] void invalid_request(const char* message) {
    throw HttpError(bad_request, message);
}

std::string lower_ascii(std::string_view text) {
    std::string lower(text);
    for (auto& character : lower) {
        if (character >= 'A' && character <= 'Z') {
            character += 'a' - 'A';
        }
    }
    return lower;
}

bool boolean_option(const json::Value* value, std::string_view field, bool fallback = true) {
    if (value == nullptr) {
        return fallback;
    }
    if (const auto boolean = chat_boolean(*value)) {
        return *boolean;
    }
    invalid_request((std::string(field) + " must be a boolean").c_str());
}

void append_tokens(std::string& output, const std::vector<TokenId>& tokens) {
    output += '[';
    for (const auto& token : tokens) {
        if (&token != &tokens.front()) {
            output += ',';
        }
        output += std::to_string(token);
    }
    output += ']';
}

std::string_view media_part(const json::OrderedObject& part, std::string_view type) {
    const auto* media = json::get(part, type);
    if (type == "image_url" && (media != nullptr) && media->string()) {
        return "image";
    }
    const auto* media_object = (media != nullptr) ? media->ordered_object() : nullptr;
    const auto* url = (media_object != nullptr) ? json::get(*media_object, "url") : nullptr;
    if ((url == nullptr) || !url->string()) {
        invalid_request("Expected a string media URL");
    }
    if (type == "image_url") {
        if (const auto* detail = supplied(*media_object, "detail");
            (detail != nullptr) && detail->string() != "auto" && detail->string() != "default" &&
            detail->string() != "low" && detail->string() != "high") {
            invalid_request("image_url.detail must be auto, low, or high");
        }
        return "image";
    }
    if (const auto* fps = supplied(*media_object, "fps")) {
        const auto number = chat_number(*fps);
        if (!number || !std::isfinite(*number) || *number <= 0) {
            invalid_request("video_url.fps must be a finite positive number");
        }
    }
    return "video";
}

json::OrderedObject chat_part(const json::Value& item) {
    const auto* kind = json::get_ordered(item, "type");
    const auto type = kind != nullptr ? kind->string().value_or("") : "";
    const auto* part = item.ordered_object();
    if (type == "text") {
        const auto* text = json::get(*part, "text");
        if (text == nullptr || !text->string())
            invalid_request("Expected string text in content part");
        return {{"type", "text"}, {"text", *text}};
    }
    if (type == "image_url" || type == "video_url")
        return {{"type", std::string(media_part(*part, type))}};
    if (type == "tool_reference") {
        const auto* name = supplied(*part, "name");
        if (name == nullptr || !name->string())
            invalid_request("Expected a tool reference name");
    } else if (type != "audio_url" && type != "input_audio") {
        invalid_request("Unsupported chat content part type");
    }
    return {{"type", std::string(type)}};
}

json::Value chat_content(const json::Value* content, std::string_view role) {
    if (content == nullptr && role != "user")
        return "";
    if (content != nullptr && content->string())
        return *content;
    const auto* parts = content != nullptr ? content->array() : nullptr;
    if (parts == nullptr)
        invalid_request("Expected message content to be a string or an array");
    json::Array normalized;
    normalized.reserve(parts->size());
    std::string tool_text;
    bool join_text = role == "tool";
    for (const auto& item : *parts) {
        auto part = chat_part(item);
        if (join_text) {
            if (const auto* text = json::get(part, "text"); text != nullptr) {
                if (!normalized.empty())
                    tool_text += ' ';
                tool_text += text->string().value_or("");
            } else {
                join_text = false;
            }
        }
        normalized.emplace_back(std::move(part));
    }
    if (join_text)
        return tool_text;
    return normalized;
}

bool valid_history_call(const json::Value& call, bool assistant) {
    const auto* wrapper = call.ordered_object();
    const auto* function = json::get_ordered(call, "function");
    if (wrapper == nullptr || function == nullptr || function->ordered_object() == nullptr)
        return false;
    const auto* type = json::get(*wrapper, "type");
    const auto* id = supplied(*wrapper, "id");
    if ((type != nullptr && type->string() != "function") || (id != nullptr && !id->string()))
        return false;
    if (const auto* index = supplied(*wrapper, "index")) {
        const auto number = chat_number(*index);
        if (!number || !std::isfinite(*number) || std::trunc(*number) != *number)
            return false;
    }
    const auto& fields = *function->ordered_object();
    const auto* name = supplied(fields, "name");
    const auto spelling = name != nullptr ? name->string() : std::nullopt;
    if ((name != nullptr && !spelling) || (assistant && spelling.value_or("").empty()))
        return false;
    const auto* args = supplied(fields, "arguments");
    return args == nullptr || args->string() || args->ordered_object() != nullptr;
}

void validate_history(const json::Value& value, std::string_view role) {
    const auto* calls = value.array();
    if (calls == nullptr)
        invalid_request("Expected an array of tool calls");
    for (const auto& call : *calls) {
        if (!valid_history_call(call, role == "assistant"))
            invalid_request("Invalid function tool call in message history");
    }
}

void validate_turn_fields(const json::OrderedObject& message) {
    for (const auto* key : {"name", "tool_call_id", "reasoning_content"}) {
        const auto* field = supplied(message, key);
        if ((field != nullptr) && !field->string()) {
            invalid_request((std::string("Expected string ") + key).c_str());
        }
    }
    if (const auto* phase = supplied(message, "phase"); (phase != nullptr) &&
                                                        phase->string() != "commentary" &&
                                                        phase->string() != "final_answer") {
        invalid_request("Invalid message phase");
    }
    if (const auto* prefix = supplied(message, "prefix"))
        boolean_option(prefix, "prefix");
}

json::OrderedObject chat_turn(const json::Value& value) {
    const auto* message = value.ordered_object();
    const auto* field = json::get_ordered(value, "role");
    const auto spelling = field != nullptr ? field->string() : std::nullopt;
    if (!spelling)
        invalid_request("Expected a message with a string role");
    const auto role = lower_ascii(*spelling);
    if (role != "system" && role != "assistant" && role != "tool" && role != "function" &&
        role != "root" && role != "developer" && role != "latest_reminder" && *spelling != "user") {
        invalid_request("Invalid message role");
    }
    const auto* content = supplied(*message, "content");
    json::OrderedObject turn{{"role", role}, {"content", chat_content(content, role)}};
    if (role == "user")
        return turn;
    validate_turn_fields(*message);
    if (const auto* reasoning = supplied(*message, "reasoning_content")) {
        turn.emplace_back("reasoning_content", *reasoning);
    }
    if (const auto* calls = supplied(*message, "tool_calls")) {
        validate_history(*calls, role);
        turn.emplace_back("tool_calls", *calls);
    }
    if (const auto* tools = supplied(*message, "tools")) {
        if (tools->array() == nullptr)
            invalid_request("Expected an array of message tools");
        if (!tools->array()->empty())
            turn.emplace_back("tools", *tools);
    }
    return turn;
}

json::OrderedObject tool_function(const json::OrderedObject& function,
                                  const json::Value* wrapper_defer) {
    json::OrderedObject fields;
    for (const auto& [key, value] : function) {
        if (key == "name" || key == "description" || key == "parameters") {
            if (key == "description" && !value.is_null() && !value.string()) {
                invalid_request("Expected string function description");
            }
            fields.emplace_back(key, value);
        } else if (key == "strict" || key == "defer_loading") {
            if (!value.is_null()) {
                fields.emplace_back(key, boolean_option(&value, key));
            } else if (key == "defer_loading" && (wrapper_defer != nullptr)) {
                fields.emplace_back(key, boolean_option(wrapper_defer, key));
            }
        }
    }
    for (const auto* key : {"description", "parameters"}) {
        if (json::get(fields, key) == nullptr)
            fields.emplace_back(key, json::Value{});
    }
    if ((wrapper_defer != nullptr) && (json::get(fields, "defer_loading") == nullptr)) {
        fields.emplace_back("defer_loading", boolean_option(wrapper_defer, "defer_loading"));
    }
    return fields;
}

const json::Value* function_name(const json::OrderedObject* wrapper) {
    const auto* function = (wrapper != nullptr) ? json::get(*wrapper, "function") : nullptr;
    const auto* object = (function != nullptr) ? function->ordered_object() : nullptr;
    return (object != nullptr) ? json::get(*object, "name") : nullptr;
}

json::Array tokenize_tools(const json::Value* value) {
    if (value == nullptr)
        return {};
    const auto* tools = value->array();
    if (tools == nullptr)
        invalid_request("Expected an array of tools");
    json::Array normalized;
    for (const auto& tool : *tools) {
        const auto* wrapper = tool.ordered_object();
        const auto* name = function_name(wrapper);
        const auto* type = (wrapper != nullptr) ? json::get(*wrapper, "type") : nullptr;
        if ((name == nullptr) || !name->string() || ((type != nullptr) && !type->string())) {
            invalid_request("Expected a tool with a string function name and type");
        }
        const auto* defer = supplied(*wrapper, "defer_loading");
        const auto& function = *json::get(*wrapper, "function")->ordered_object();
        json::OrderedObject fields{
            {"type", (type != nullptr) ? *type : json::Value("function")},
            {"function", tool_function(function, defer)},
        };
        if (defer != nullptr)
            fields.emplace_back("defer_loading", boolean_option(defer, "defer_loading"));
        normalized.emplace_back(std::move(fields));
    }
    return normalized;
}

void validate_tool_choice(const json::Value* choice) {
    if (choice == nullptr)
        return;
    const auto text = choice->string();
    const auto* object = choice->ordered_object();
    const auto* type = (object != nullptr) ? json::get(*object, "type") : nullptr;
    const auto* function = (object != nullptr) ? json::get(*object, "function") : nullptr;
    const auto* name = function_name(object);
    if (text == "auto" || text == "none" || text == "required")
        return;
    if ((function == nullptr) || (function->ordered_object() == nullptr) ||
        ((type != nullptr) && type->string() != "function") ||
        ((name != nullptr) && !name->is_null() && !name->string())) {
        invalid_request("Invalid tool_choice");
    }
}

void normalize_tool_parameters(json::Array& tools) {
    for (std::size_t index = 0; index < tools.size(); ++index) {
        for (auto& [key, function] : *tools[index].ordered_object()) {
            if (key != "function")
                continue;
            for (auto& [field, value] : *function.ordered_object()) {
                if (field == "parameters" && !value.is_null())
                    value = normalize_tokenization_tool_schema(value, index);
            }
        }
    }
}

ChatTools select_tools(json::Array tools, const json::Value* choice) {
    ChatTools selection;
    if ((choice != nullptr) && choice->string() == "required" && tools.empty()) {
        throw std::invalid_argument("Tools cannot be empty if tool choice is set to required.");
    }
    auto selected = tools.end();
    if ((choice != nullptr) && (choice->ordered_object() != nullptr)) {
        if (tools.empty()) {
            throw std::invalid_argument(
                "Tools cannot be empty if tool choice is set to a specific tool.");
        }
        const auto* name = function_name(choice->ordered_object());
        const auto requested = (name != nullptr) ? name->string() : std::nullopt;
        selected = std::find_if(tools.begin(), tools.end(), [&](const auto& tool) {
            return function_name(tool.ordered_object())->string() == requested;
        });
        if (selected == tools.end()) {
            throw std::invalid_argument("Tool '" + std::string(requested.value_or("None")) +
                                        "' not found in tools list.");
        }
    }
    normalize_tool_parameters(tools);
    if ((choice != nullptr) && choice->string() == "none")
        return selection;
    if (selected != tools.end()) {
        const auto name = function_name(selected->ordered_object())->string();
        const std::string selected_name(name.value_or(""));
        tools.erase(std::remove_if(tools.begin(), tools.end(),
                                   [&](const auto& tool) {
                                       return function_name(tool.ordered_object())->string() !=
                                              selected_name;
                                   }),
                    tools.end());
    }
    selection.tools = std::move(tools);
    return selection;
}

json::Value history_arguments(const json::Value& value) {
    if (!value.string())
        return value;
    try {
        return parse_chat_arguments(*value.string(), tool_history_json);
    } catch (const json::ParseError&) {
        throw std::invalid_argument("Assistant tool call function.arguments must be valid JSON.");
    } catch (const std::invalid_argument&) {
        throw std::invalid_argument(
            "Assistant tool call function.arguments must be a JSON object.");
    }
}

void normalize_history(json::OrderedObject& turn) {
    const auto found = std::find_if(turn.begin(), turn.end(),
                                    [](const auto& field) { return field.first == "tool_calls"; });
    if (found == turn.end() || found->second.is_null())
        return;
    json::Array calls;
    for (const auto& call : *found->second.array()) {
        const auto& function = *json::get(*call.ordered_object(), "function")->ordered_object();
        const auto* args = supplied(function, "arguments");
        calls.emplace_back(json::OrderedObject{
            {"name", *json::get(function, "name")},
            {"arguments", (args != nullptr) ? history_arguments(*args) : json::Value{}},
        });
    }
    found->second = std::move(calls);
}

std::optional<json::Value> reasoning_effort(const json::Value* value, bool allow_boolean) {
    if (value == nullptr)
        return std::nullopt;
    auto number = value->number();
    if (allow_boolean && value->boolean() == false)
        number = 0;
    if (const auto text = value->string()) {
        if (*text == "none" || *text == "minimal" || *text == "low" || *text == "medium" ||
            *text == "high" || *text == "xhigh" || *text == "ultra" || *text == "max") {
            return *value;
        }
        const auto first = text->find_first_not_of(" \t\r\n\f\v");
        if (first != std::string_view::npos) {
            const auto last = text->find_last_not_of(" \t\r\n\f\v");
            auto numeric = text->substr(first, last - first + 1);
            if (numeric.front() == '+')
                numeric.remove_prefix(1);
            double parsed = 0;
            const auto* begin = numeric.data();
            const auto* end = begin + numeric.size();
            const auto result = std::from_chars(begin, end, parsed);
            if (result.ec == std::errc{} && result.ptr == end)
                number = parsed;
        }
    }
    if (number && *number >= 0 && *number <= 0.99)
        return json::Value(*number);
    return std::nullopt;
}

const json::OrderedObject* object_option(const json::OrderedObject& body, std::string_view key) {
    const auto* value = json::get(body, key);
    return (value != nullptr) ? value->ordered_object() : nullptr;
}

std::optional<json::Value> resolved_effort(const json::OrderedObject& body) {
    auto effort = reasoning_effort(supplied(body, "reasoning_effort"), true);
    for (const auto* key : {"reasoning", "thinking"}) {
        const auto* config = object_option(body, key);
        if (config == nullptr)
            continue;
        const auto* nested = supplied(*config, "effort");
        if ((nested == nullptr) && std::string_view(key) == "reasoning") {
            nested = supplied(*config, "reasoning_effort");
        }
        if (nested != nullptr) {
            effort = reasoning_effort(nested, false);
            if (!effort)
                throw std::invalid_argument(std::string("Invalid ") + key + " effort.");
        }
    }
    return effort;
}

std::string effort_label(const json::Value& value) {
    if (const auto text = value.string())
        return std::string(*text);
    if (value.is_null())
        return "None";
    if (const auto boolean = value.boolean())
        return *boolean ? "True" : "False";
    if (const auto number = value.number()) {
        char buffer[32];
        const auto converted = std::to_chars(buffer, buffer + sizeof(buffer), *number);
        if (converted.ec == std::errc{}) {
            std::string label(buffer, converted.ptr);
            if (!value.signed_integer() && !value.unsigned_integer() &&
                label.find_first_of(".e") == std::string::npos) {
                label += ".0";
            }
            return label;
        }
    }
    return "value";
}

void validate_template_kwargs(const json::OrderedObject& kwargs) {
    if ((json::get(kwargs, "add_generation_prompt") != nullptr) ||
        (json::get(kwargs, "tools") != nullptr)) {
        throw std::invalid_argument("Duplicate chat template arguments");
    }
    for (const auto* argument : {"tokenize", "return_dict", "conversation"}) {
        if (json::get(kwargs, argument) != nullptr) {
            throw std::invalid_argument(
                "transformers.tokenization_utils_base.PreTrainedTokenizerBase."
                "apply_chat_template() got multiple values for " +
                std::string(argument == std::string_view("conversation") ? "" : "keyword ") +
                "argument '" + argument + "'");
        }
    }
    if (json::get(kwargs, "messages") != nullptr) {
        throw std::invalid_argument(
            "jinja2.environment.Template.render() got multiple values for keyword argument "
            "'messages'");
    }
    const auto* mask = json::get(kwargs, "return_assistant_tokens_mask");
    if ((mask != nullptr) && chat_truthy(*mask)) {
        throw std::invalid_argument(
            "`return_assistant_tokens_mask=True` requires `return_dict=True` and `tokenize=True`");
    }
}

json::OrderedObject template_options(const json::OrderedObject& kwargs,
                                     const json::OrderedObject* thinking_config,
                                     const std::optional<json::Value>& effort, bool generation) {
    validate_template_kwargs(kwargs);
    const auto* thinking = json::get(kwargs, "enable_thinking");
    const auto* preserve = json::get(kwargs, "preserve_thinking");
    const auto* vision = json::get(kwargs, "add_vision_id");
    const auto* type = thinking_config != nullptr ? supplied(*thinking_config, "type") : nullptr;
    const bool default_thinking =
        (type != nullptr) ? type->string() != "disabled" : !effort || effort->string() != "none";
    const bool enable =
        (thinking != nullptr) ? thinking->boolean().value_or(true) : default_thinking;
    json::OrderedObject options{
        {"add_generation_prompt", generation},
        {"enable_thinking", enable},
        {"preserve_thinking", (preserve == nullptr) || preserve->boolean() == true},
        {"add_vision_id", (vision != nullptr) && chat_truthy(*vision)},
    };
    if ((thinking != nullptr) && !thinking->boolean().has_value()) {
        options.emplace_back("reasoning_effort", "medium");
    } else if (enable) {
        const auto* effective = json::get(kwargs, "reasoning_effort");
        if ((effective == nullptr) && effort)
            effective = &*effort;
        if (effective != nullptr) {
            const auto tier = effective->string();
            if (tier != "xhigh" && tier != "medium" && tier != "low") {
                throw std::invalid_argument(
                    "Unexpected reasoning effort " + effort_label(*effective) +
                    ". Supported types are xhigh (default), medium, and low.");
            }
            options.emplace_back("reasoning_effort", *effective);
        }
    }
    return options;
}

constexpr std::string_view continuation_tag = "CONTINUE_FINAL_MESSAGE_TAG";

json::Value* last_continuation_text(json::Value& value) {
    const auto* parts = value.array();
    if (parts == nullptr)
        return nullptr;
    for (auto index = parts->size(); index > 0; --index) {
        for (auto& [key, field] : *(*value.array())[index - 1].ordered_object()) {
            if (key == "text")
                return &field;
        }
    }
    return nullptr;
}

std::string mark_continuation(json::Value& value) {
    for (auto* field = &value; field != nullptr; field = last_continuation_text(*field)) {
        if (const auto text = field->string()) {
            std::string original(*text);
            *field = original + std::string(continuation_tag) + ' ';
            return original;
        }
    }
    throw std::invalid_argument(
        "continue_final_message is set but we could not find any text to continue "
        "in the final message!");
}

std::optional<std::string> nested_continuation(json::OrderedObject& last,
                                               const json::OrderedObject& kwargs, bool generation) {
    const auto* setting = json::get(kwargs, "continue_final_message");
    if ((setting == nullptr) || !chat_truthy(*setting))
        return std::nullopt;
    if (generation) {
        throw std::invalid_argument(
            "continue_final_message and add_generation_prompt are not compatible. Use "
            "continue_final_message when you want the model to continue the final message, "
            "and add_generation_prompt when you want to add a header that will prompt it "
            "to start a new assistant message instead.");
    }
    const auto requested = setting->string().value_or("content");
    const auto key = requested == "reasoning" || requested == "thinking"
                         ? std::string_view("reasoning_content")
                         : requested;
    for (auto& [name, value] : last) {
        if (name != key || value.is_null())
            continue;
        if (key == "content" || key == "reasoning_content")
            return mark_continuation(value);
        throw std::invalid_argument("continue_final_message is set to \"" + std::string(requested) +
                                    "\" but this is not an accepted field in the chat_template");
    }
    throw std::invalid_argument("continue_final_message is set but the final message has no \"" +
                                std::string(requested) + "\" to continue!");
}

void finish_continuation(std::string& prompt, std::string_view original) {
    const auto tag = prompt.rfind(continuation_tag);
    const auto trimmed = trim_chat_text(original);
    if (tag == std::string::npos || prompt.find(trimmed) == std::string::npos) {
        throw std::invalid_argument(
            "continue_final_message is set but the final message does not appear in the chat "
            "after applying the chat template! This can happen if the chat template deletes "
            "portions of the final message. Please verify the chat template and final message "
            "in your chat to ensure they are compatible.Final message to continue: " +
            std::string(trimmed) + "\nRendered chat:\n" + prompt);
    }
    const auto next = tag + continuation_tag.size();
    const bool preserve = next < prompt.size() && prompt[next] == ' ';
    prompt.resize(tag);
    if (!preserve) {
        const auto retained = trim_chat_text(prompt);
        prompt.resize(retained.empty() ? 0 : retained.data() - prompt.data() + retained.size());
    }
}

struct ChatTokenization {
    std::vector<json::OrderedObject> turns;
    json::Array tools;
    std::optional<bool> generation;
    bool continuation;
};

ChatTokenization read_chat_tokenization(const json::OrderedObject& body, const json::Value& value) {
    const auto* messages = value.array();
    if (messages == nullptr)
        invalid_request("Expected messages to be an array");
    const auto* effort = supplied(body, "reasoning_effort");
    if ((effort != nullptr) && !reasoning_effort(effort, true))
        invalid_request("Invalid reasoning_effort");
    const auto* generation = supplied(body, "add_generation_prompt");
    const auto* kwargs = supplied(body, "chat_template_kwargs");
    if ((kwargs != nullptr) && (kwargs->ordered_object() == nullptr)) {
        invalid_request("Expected a chat_template_kwargs object");
    }
    validate_tool_choice(supplied(body, "tool_choice"));
    ChatTokenization chat{
        {},
        tokenize_tools(supplied(body, "tools")),
        (generation != nullptr) ? std::optional(boolean_option(generation, "add_generation_prompt"))
                                : std::nullopt,
        boolean_option(json::get(body, "continue_final_message"), "continue_final_message", false),
    };
    chat.turns.reserve(messages->size());
    for (const auto& message : *messages) {
        chat.turns.push_back(chat_turn(message));
    }
    return chat;
}

std::vector<TokenId> render_chat_tokens(const CompletionTokenizer& loader,
                                        const json::OrderedObject& body, ChatTokenization& chat,
                                        const json::OrderedObject& kwargs,
                                        const std::optional<json::Value>& effort,
                                        const ChatTools& tools) {
    constexpr auto empty_conversation =
        "Cannot apply chat template to an empty conversation. Provide at least one message.";
    if (chat.turns.empty())
        throw std::invalid_argument(empty_conversation);
    auto& last = chat.turns.back();
    std::string prefix;
    for (auto& turn : chat.turns) {
        if (json::get(turn, "tools") != nullptr) {
            throw std::invalid_argument("Chat tokenization does not support message-level tools.");
        }
        const auto role = json::get(turn, "role")->string();
        if (role == "assistant")
            normalize_history(turn);
    }
    if ((!chat.generation || chat.continuation) &&
        json::get(last, "role")->string() == "assistant") {
        if (const auto text = json::get(last, "content")->string()) {
            if (chat.continuation) {
                prefix = *text;
                chat.turns.pop_back();
            } else {
                last = {{"role", "user"}, {"content", std::string(*text)}};
            }
        }
    }
    if (chat.turns.empty())
        throw std::invalid_argument(empty_conversation);
    const bool generation = chat.generation.value_or(true);
    auto options = template_options(kwargs, object_option(body, "thinking"), effort, generation);
    const auto continuation = nested_continuation(chat.turns.back(), kwargs, generation);
    json::Array messages;
    for (auto& turn : chat.turns) {
        const auto role = json::get(turn, "role")->string();
        if (role == "root" || role == "developer") {
            throw std::invalid_argument("Unexpected message role.");
        }
        messages.emplace_back(std::move(turn));
    }
    options.emplace_back("messages", std::move(messages));
    auto prompt = loader.chat_template().render(options, ChatInput::http, tools);
    if (continuation)
        finish_continuation(prompt, *continuation);
    const auto& tokenizer = loader.get();
    auto ids = tokenizer.encode(prompt);
    if (!prefix.empty()) {
        const auto tail = tokenizer.encode(prefix);
        ids.insert(ids.end(), tail.begin(), tail.end());
    }
    return ids;
}

std::vector<TokenId> tokenize_chat(const CompletionTokenizer& loader,
                                   const json::OrderedObject& body, ChatTokenization chat) {
    if (const auto* stream = json::get(body, "stream");
        (stream != nullptr) && stream->boolean() != false && stream->string() != "0" &&
        stream->number() != 0) {
        throw std::invalid_argument("stream must be a boolean");
    }
    const auto effort = resolved_effort(body);
    if (chat.turns.empty())
        throw std::invalid_argument("Messages cannot be empty.");
    validate_chat_generation(body, loader.get());
    const json::OrderedObject defaults;
    const auto* settings = object_option(body, "chat_template_kwargs");
    const auto& kwargs = (settings != nullptr) ? *settings : defaults;
    if (json::get(kwargs, "chat_template") != nullptr) {
        throw std::invalid_argument(
            "Request-supplied chat_template is not supported by this server.");
    }
    const auto tools = select_tools(std::move(chat.tools), supplied(body, "tool_choice"));
    if (chat.continuation && chat.generation == false) {
        throw std::invalid_argument("continue_final_message needs add_generation_prompt "
                                    "to open the assistant turn.");
    }
    if (supplied(body, "input_ids") != nullptr) {
        throw std::invalid_argument("Chat tokenization does not support input_ids.");
    }
    return render_chat_tokens(loader, body, chat, kwargs, effort, tools);
}

void serve_anthropic_count(const Socket& connection, const CompletionTokenizer& loader,
                           std::string_view body) {
    try {
        if (body.empty())
            throw std::invalid_argument("Field required");
        const auto request = json::parse(body, python_request_json);
        const auto converted = anthropic_count_chat(request, loader.chat_parsers().reasoning);
        ChatTokenization chat{{}, {}, std::nullopt, false};
        chat.turns.reserve(converted.messages.size());
        for (const auto& message : converted.messages) {
            chat.turns.push_back(chat_turn(message));
        }
        const auto& options = converted.options;
        const auto ids = render_chat_tokens(loader, options, chat,
                                            *object_option(options, "chat_template_kwargs"),
                                            resolved_effort(options), converted.tools);
        write_json(connection, "200 OK", "{\"input_tokens\":" + std::to_string(ids.size()) + '}');
    } catch (const HttpError& error) {
        write_anthropic_error(connection, error.status, "invalid_request_error", error.what());
    } catch (const json::ParseError&) {
        write_anthropic_error(connection, bad_request, "invalid_request_error",
                              "Invalid JSON request body");
    } catch (const std::invalid_argument& error) {
        write_anthropic_error(connection, bad_request, "invalid_request_error", error.what());
    } catch (const std::exception& error) {
        std::cerr << "Anthropic token count failed: " << error.what() << '\n';
        write_anthropic_error(connection, "500 Internal Server Error", "api_error",
                              "Internal server error");
    }
}

void tokenize(const Socket& connection, const CompletionTokenizer& loader,
              const json::OrderedObject& body) {
    const auto* prompt = supplied(body, "prompt");
    const auto* messages = supplied(body, "messages");
    if ((prompt == nullptr) == (messages == nullptr)) {
        invalid_request("Exactly one of 'prompt' or 'messages' must be provided.");
    }
    const auto text = (prompt != nullptr) ? prompt->string() : std::nullopt;
    const auto* texts = (prompt != nullptr) ? prompt->array() : nullptr;
    if ((prompt != nullptr) && !text &&
        ((texts == nullptr) || !std::all_of(texts->begin(), texts->end(), [](const auto& item) {
             return item.string().has_value();
         }))) {
        invalid_request("Expected prompt to be a string or an array of strings");
    }
    boolean_option(json::get(body, "add_special_tokens"), "add_special_tokens");
    auto chat = (messages != nullptr) ? std::optional(read_chat_tokenization(body, *messages))
                                      : std::nullopt;
    if (const auto* stream = json::get(body, "stream");
        (stream != nullptr) && chat_truthy(*stream)) {
        constexpr auto message = "OpenAIServingTokenize does not support streaming requests";
        write_tokenization_error(connection,
                                 {"501 Not Implemented", "NotImplementedError", message});
        return;
    }
    std::string output = R"({"tokens":)";
    std::string count;
    if (texts != nullptr) {
        const auto& tokenizer = loader.get();
        output += '[';
        count += '[';
        for (const auto& item : *texts) {
            if (&item != &texts->front()) {
                output += ',';
                count += ',';
            }
            const auto tokens = tokenizer.encode(item.string().value_or(""));
            append_tokens(output, tokens);
            count += std::to_string(tokens.size());
        }
        output += ']';
        count += ']';
    } else {
        std::vector<TokenId> tokens;
        if (chat) {
            try {
                tokens = tokenize_chat(loader, body, std::move(*chat));
            } catch (const std::invalid_argument& error) {
                write_tokenization_error(connection,
                                         {bad_request, "BadRequestError", error.what()});
                return;
            }
        } else {
            tokens = loader.get().encode(text.value_or(""));
        }
        append_tokens(output, tokens);
        count = std::to_string(tokens.size());
    }
    output += R"(,"count":)" + count;
    output += R"(,"max_model_len":)" + std::to_string(loader.get().context_limit()) + '}';
    write_json(connection, "200 OK", output);
}

[[noreturn]] void invalid_ids() {
    throw HttpError(bad_request, "Expected tokens to be integers in a flat or nested array");
}

std::string integer_text(std::string_view text) {
    const auto number = detail::scan_integer_text(text);
    if (!number || number->digit_count > 4300) {
        invalid_ids();
    }
    if (number->digit_count == 0) {
        return "0";
    }

    std::string digits;
    digits.reserve(number->digit_count + static_cast<std::size_t>(number->negative));
    if (number->negative) {
        digits += '-';
    }
    for (const char digit : number->significant) {
        if (digit != '_') {
            digits += digit;
        }
    }
    return digits;
}

TokenId checked_id(const json::Value& value, std::optional<std::string>& invalid,
                   TokenId vocab_size) {
    if (const auto integer = value.unsigned_integer(); integer && *integer < vocab_size) {
        return static_cast<TokenId>(*integer);
    }
    if (const auto boolean = value.boolean()) {
        return static_cast<TokenId>(*boolean);
    }
    std::string digits;
    if (const auto integer = value.signed_integer()) {
        digits = std::to_string(*integer);
    } else if (const auto integer = value.unsigned_integer()) {
        digits = std::to_string(*integer);
    } else if (const auto* wide = value.wide_integer()) {
        digits = wide->digits;
    } else if (const auto text = value.string()) {
        digits = integer_text(*text);
    } else if (const auto number = value.number();
               number && std::trunc(*number) == *number && *number > -0x1p63 && *number < 0x1p63) {
        const auto integer = static_cast<std::int64_t>(*number);
        if (integer >= 0 && static_cast<std::uint64_t>(integer) < vocab_size) {
            return static_cast<TokenId>(integer);
        }
        digits = std::to_string(integer);
    } else {
        invalid_ids();
    }
    TokenId id = 0;
    const auto* end = digits.data() + digits.size();
    const auto parsed = std::from_chars(digits.data(), end, id);
    if (parsed.ec == std::errc{} && parsed.ptr == end && id < vocab_size) {
        return id;
    }
    if (!invalid) {
        invalid = std::move(digits);
    }
    return 0;
}

std::vector<TokenId> read_ids(const json::Array& values, std::optional<std::string>& invalid,
                              TokenId vocab_size) {
    std::vector<TokenId> ids;
    ids.reserve(values.size());
    for (const auto& value : values) {
        ids.push_back(checked_id(value, invalid, vocab_size));
    }
    return ids;
}

void append_text(std::string& output, const Tokenizer& tokenizer, const std::vector<TokenId>& ids,
                 bool skip_special) {
    Utf8Stream utf8;
    std::string text;
    for (const auto id : ids) {
        text += utf8.push(tokenizer.piece(id, skip_special));
    }
    text += utf8.finish();
    json::append_quoted(output, text);
}

void detokenize(const Socket& connection, const CompletionTokenizer& loader,
                const json::Object& body) {
    const auto* tokens = json::get(body, "tokens");
    const auto* values = (tokens != nullptr) ? tokens->array() : nullptr;
    if (values == nullptr) {
        invalid_ids();
    }
    const bool skip_special =
        boolean_option(json::get(body, "skip_special_tokens"), "skip_special_tokens");
    if (values->empty()) {
        write_json(connection, "200 OK", R"({"text":""})");
        return;
    }
    const bool nested = values->front().array() != nullptr;
    std::optional<std::string> invalid;
    const auto vocab_size = loader.get().vocab_size();
    std::vector<std::vector<TokenId>> items;
    if (nested) {
        items.reserve(values->size());
        for (const auto& value : *values) {
            const auto* item = value.array();
            if (item == nullptr) {
                invalid_ids();
            }
            items.push_back(read_ids(*item, invalid, vocab_size));
        }
    } else {
        items.push_back(read_ids(*values, invalid, vocab_size));
    }
    if (invalid) {
        const auto message = "Invalid input: token id " + *invalid +
                             " is out of vocabulary; valid range is [0, " +
                             std::to_string(vocab_size) + ").";
        write_tokenization_error(connection, {bad_request, "BadRequestError", message});
        return;
    }
    const auto& tokenizer = loader.get();
    std::string output = R"({"text":)";
    if (nested) {
        output += '[';
    }
    for (const auto& ids : items) {
        if (&ids != &items.front()) {
            output += ',';
        }
        append_text(output, tokenizer, ids, skip_special);
    }
    if (nested) {
        output += ']';
    }
    output += '}';
    write_json(connection, "200 OK", output);
}

json::Value read_tokenize_body(std::string_view body) {
    try {
        return json::parse(body, json::ordered);
    } catch (const json::NumberRangeError&) {
        auto value = json::parse(body, chat_tokenization_json);
        const auto* object = value.ordered_object();
        if ((object == nullptr) || (supplied(*object, "messages") == nullptr) ||
            (supplied(*object, "prompt") != nullptr)) {
            throw;
        }
        return value;
    }
}

}

void serve_tokenization(const Socket& connection, TokenizationRoute route,
                        const CompletionTokenizer& tokenizer, std::string_view body) {
    if (route == TokenizationRoute::anthropic_count) {
        serve_anthropic_count(connection, tokenizer, body);
        return;
    }
    try {
        const bool encode = route == TokenizationRoute::tokenize;
        const auto value = encode ? read_tokenize_body(body) : json::parse(body, completion_json);
        if (encode) {
            const auto* ordered = value.ordered_object();
            if (ordered == nullptr)
                invalid_request("Expected a JSON request object");
            if (const auto* model = json::get(*ordered, "model");
                model != nullptr && !model->string())
                invalid_request("model must be a string");
            tokenize(connection, tokenizer, *ordered);
        } else {
            const auto* object = value.object();
            if (object == nullptr)
                invalid_request("Expected a JSON request object");
            if (const auto* model = json::get(*object, "model");
                model != nullptr && !model->string())
                invalid_request("model must be a string");
            detokenize(connection, tokenizer, *object);
        }
    } catch (const HttpError& error) {
        write_tokenization_error(connection, {error.status, "Bad Request", error.what()});
    } catch (const json::ParseError&) {
        write_tokenization_error(connection,
                                 {bad_request, "Bad Request", "Invalid JSON request body"});
    } catch (const std::exception& error) {
        std::cerr << "Tokenization request failed: " << error.what() << '\n';
        constexpr auto message = "Checkpoint tokenization failed";
        write_tokenization_error(connection,
                                 {"500 Internal Server Error", "InternalServerError", message});
    }
}

}
