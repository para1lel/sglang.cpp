#include "sglang/api_protocols/detail/deepseek_v41_chat.h"

#include <algorithm>
#include <stdexcept>

namespace sglang::deepseek_v41 {
namespace {

std::string_view namespace_name(const Value* value) {
    if (value == nullptr) {
        return {};
    }
    if (const auto name = value->string()) {
        return *name;
    }
    return text_option(object(*value, "tool namespace"), "name");
}

const OrderedObject& function_definition(const Value& tool) {
    const auto& definition = object(tool, "tool");
    const auto* function = supplied(definition, "function");
    if (text_option(definition, "type") != "function" || function == nullptr) {
        throw std::invalid_argument("Only function tools are supported");
    }
    return object(*function, "tool function");
}

void set_option(OrderedObject& chat, std::string_view key, const Value& value) {
    const auto found = std::ranges::find(chat, key, &OrderedObject::value_type::first);
    if (found == chat.end()) {
        chat.emplace_back(key, value);
    } else {
        found->second = value;
    }
}

OrderedObject flatten_chat(Value value) {
    object(value, "chat request");
    auto chat = std::move(*value.ordered_object());
    if (const auto* extra = supplied(chat, "chat_template_kwargs")) {
        const auto kwargs = object(*extra, "chat_template_kwargs");
        for (const auto& [key, option] : kwargs) {
            if (is_chat_template_option(nullptr, bytes(key)) == 0 ||
                key == "chat_template_kwargs") {
                throw std::invalid_argument("Unsupported chat_template_kwargs option: " + key);
            }
            set_option(chat, key, option);
        }
    }
    return chat;
}

}

Value parse_json(std::string_view text) {
    return json::parse(text, json::ordered_last_key_wins);
}

const OrderedObject& object(const Value& value, std::string_view field) {
    const auto* result = value.ordered_object();
    if (result == nullptr) {
        throw std::invalid_argument("Expected an object for " + std::string(field));
    }
    return *result;
}

const Value* supplied(const OrderedObject& value, std::string_view key) {
    const auto* field = json::get(value, key);
    return field != nullptr && !field->is_null() ? field : nullptr;
}

const Array& array_option(const OrderedObject& value, std::string_view key) {
    static const Array empty;
    const auto* field = supplied(value, key);
    if (field == nullptr) {
        return empty;
    }
    if (const auto* items = field->array()) {
        return *items;
    }
    throw std::invalid_argument("Expected an array for " + std::string(key));
}

std::string_view text_option(const OrderedObject& value, std::string_view key) {
    const auto* field = supplied(value, key);
    if (field == nullptr) {
        return {};
    }
    if (const auto text = field->string()) {
        return *text;
    }
    throw std::invalid_argument("Expected a string for " + std::string(key));
}

bool flag(const OrderedObject& value, std::string_view key, bool fallback) {
    const auto* field = supplied(value, key);
    if (field == nullptr) {
        return fallback;
    }
    if (const auto enabled = field->boolean()) {
        return *enabled;
    }
    throw std::invalid_argument("Expected a boolean for " + std::string(key));
}

int reasoning_budget(const OrderedObject& chat) {
    const auto* effort = supplied(chat, "reasoning_effort");
    if (effort == nullptr || effort->string() == "high" || effort->string() == "xhigh" ||
        effort->string() == "none") {
        return 75;
    }
    if (effort->string() == "low") {
        return 50;
    }
    if (effort->string() == "medium") {
        return 62;
    }
    if (effort->string() == "max") {
        return 100;
    }
    if (const auto budget = effort->unsigned_integer(); budget && *budget >= 1 && *budget <= 100) {
        return static_cast<int>(*budget);
    }
    throw std::invalid_argument("Expected reasoning_effort from 1 through 100, none, low, medium, "
                                "high, xhigh, or max");
}

bool thinking_enabled(const OrderedObject& chat) {
    if (const auto* effort = supplied(chat, "reasoning_effort");
        effort != nullptr && effort->string() == "none") {
        return false;
    }
    if (supplied(chat, "thinking_mode") == nullptr) {
        if (supplied(chat, "thinking") != nullptr || supplied(chat, "enable_thinking") != nullptr) {
            return flag(chat, "thinking", false) || flag(chat, "enable_thinking", false);
        }
        return true;
    }
    const auto mode = text_option(chat, "thinking_mode");
    if (mode != "chat" && mode != "thinking") {
        throw std::invalid_argument("Expected thinking_mode to be chat or thinking");
    }
    return mode == "thinking";
}

ToolName split_name(std::string_view name, std::string_view space) {
    if (const auto sign = name.find("::"); sign != std::string_view::npos) {
        const auto prefix = name.substr(0, sign);
        if (prefix.empty() || (!space.empty() && space != prefix)) {
            throw std::invalid_argument("Conflicting tool namespaces");
        }
        space = prefix;
        name.remove_prefix(sign + 2);
    }
    if (name.empty() || name.find("::") != std::string_view::npos ||
        space.find("::") != std::string_view::npos || name.find('"') != std::string_view::npos ||
        space.find('"') != std::string_view::npos) {
        throw std::invalid_argument("Invalid DSML tool name");
    }
    return {space, name};
}

std::string qualified_name(ToolName name) {
    std::string result(name.space);
    if (!result.empty()) {
        result += "::";
    }
    result += name.name;
    return result;
}

ToolName tool_name(const OrderedObject& call, const OrderedObject& function) {
    const auto* space = supplied(call, "namespace");
    return split_name(text_option(function, "name"),
                      namespace_name(space != nullptr ? space : supplied(function, "namespace")));
}

server::ChatTools select_tools(const OrderedObject& chat) {
    const auto& definitions = array_option(chat, "tools");
    const auto* choice = supplied(chat, "tool_choice");
    const auto mode =
        choice != nullptr ? choice->string() : std::optional<std::string_view>{"auto"};
    server::ChatTools result;
    result.parallel = flag(chat, "parallel_tool_calls", true);
    if (mode == "none") {
        result.choice = server::ChatToolChoice::none;
        return result;
    }
    std::string selected;
    if (!mode) {
        const auto& function = function_definition(*choice);
        selected = qualified_name(tool_name(object(*choice, "tool_choice"), function));
        result.choice = server::ChatToolChoice::named;
        result.parallel = false;
    } else if (*mode == "required") {
        result.choice = server::ChatToolChoice::required;
    } else if (*mode != "auto") {
        throw std::invalid_argument("Expected tool_choice auto, none, required, or a named tool");
    }
    for (const auto& definition : definitions) {
        const auto& function = function_definition(definition);
        const auto name = tool_name(object(definition, "tool"), function);
        if (selected.empty() || qualified_name(name) == selected) {
            result.tools.push_back(definition);
            result.strict |= flag(function, "strict", false);
        }
    }
    if (result.tools.empty() && result.choice != server::ChatToolChoice::automatic) {
        throw std::invalid_argument("tool_choice must select a supplied function tool");
    }
    return result;
}

int status(SglangErrorV1* error, int code, std::string_view message) noexcept {
    if (error != nullptr) {
        const auto count = std::min(message.size(), sizeof(error->message) - 1);
        message.copy(error->message, count);
        error->message[count] = '\0';
    }
    return code;
}

int delivered(SglangErrorV1* error, int result) noexcept {
    return result == 0 ? SGLANG_MODEL_OK
                       : status(error, SGLANG_MODEL_ERROR, "Model output receiver failed");
}

int current_exception(SglangErrorV1* error) noexcept {
    try {
        throw;
    } catch (const json::ParseError& failure) {
        return status(error, SGLANG_MODEL_INVALID, failure.what());
    } catch (const std::invalid_argument& failure) {
        return status(error, SGLANG_MODEL_INVALID, failure.what());
    } catch (const std::length_error& failure) {
        return status(error, SGLANG_MODEL_LENGTH, failure.what());
    } catch (const std::exception& failure) {
        return status(error, SGLANG_MODEL_ERROR, failure.what());
    }
}

int normalize_chat([[maybe_unused]] const void* model, SglangStringV1 text,
                   SglangModelByteSinkV1 sink, void* output, SglangErrorV1* error) {
    try {
        const auto chat = flatten_chat(parse_json(view(text)));
        const auto wire = server::model_json(chat);
        return delivered(error, sink(output, bytes(wire)));
    } catch (const std::exception&) {
        return current_exception(error);
    }
}

int is_chat_template_option([[maybe_unused]] const void* model, SglangStringV1 key) {
    const auto name = view(key);
    return static_cast<int>(name == "thinking_mode" || name == "enable_thinking" ||
                            name == "drop_thinking" || name == "reasoning_effort" ||
                            name == "chat_template_kwargs" || name == "continue_final_message" ||
                            name == "thinking");
}

int select_chat_tools([[maybe_unused]] const void* model, SglangStringV1 text,
                      SglangModelToolsSinkV1 sink, void* output, SglangErrorV1* error) {
    try {
        const auto source = parse_json(view(text));
        const auto tools = select_tools(object(source, "chat request"));
        const auto wire = server::model_json(tools.tools);
        const SglangModelToolsV1 options{
            bytes(wire),
            static_cast<int32_t>(tools.choice),
            static_cast<int32_t>(tools.parallel),
            static_cast<int32_t>(tools.strict),
        };
        return delivered(error, sink(output, &options));
    } catch (const std::exception&) {
        return current_exception(error);
    }
}

namespace {

template <class Model>
int prepare_chat_output([[maybe_unused]] Model model, const SglangModelOutputRequestV1* request,
                        SglangModelOutputSinkV1 sink, void* output,
                        SglangModelConstraintV1** constraint, SglangErrorV1* error) {
    *constraint = nullptr;
    try {
        const auto source = parse_json(view(request->chat));
        const auto& chat = object(source, "chat request");
        if (request->tools.choice == SGLANG_MODEL_TOOLS_REQUIRED ||
            request->tools.choice == SGLANG_MODEL_TOOLS_NAMED || request->tools.strict != 0) {
            throw std::invalid_argument("DeepSeek-V4.1 supports tool_choice auto and none with "
                                        "non-strict function tools");
        }
        constexpr std::string_view reasoning_header = "<｜Assistant｜><think>";
        const auto prompt = view(request->prompt);
        const bool open_think =
            thinking_enabled(chat) &&
            ((flag(chat, "add_generation_prompt", true) &&
              !flag(chat, "continue_final_message", false) && prompt.ends_with(reasoning_header)) ||
             prompt.ends_with("<｜Assistant｜><think><｜action｜>"));
        const SglangModelOutputOptionsV1 options{
            request->tools,
            static_cast<int32_t>(flag(chat, "separate_reasoning", true)),
            static_cast<int32_t>(flag(chat, "stream_reasoning", true)),
            static_cast<int32_t>(open_think),
            0,
        };
        return delivered(error, sink(output, &options));
    } catch (const std::exception&) {
        return current_exception(error);
    }
}

}

constinit const decltype(SglangModelV1::prepare_output) prepare_output = prepare_chat_output<void*>;

int32_t text_chat_reasoning([[maybe_unused]] const void* model) {
    return 1;
}

}
