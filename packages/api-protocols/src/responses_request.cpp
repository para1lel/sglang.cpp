#include "sglang/server/json_options.h"

#include "sglang/api_protocols/detail/responses_request.h"

#include "sglang/server/model_client.h"

#include <algorithm>

namespace sglang::server::responses_detail {

using json::Array;
using json::OrderedObject;
using json::Value;

RequestError::RequestError(unsigned code, const std::string& message, const char* parameter)
    : std::runtime_error(message), code(code), parameter(parameter) {
}

const Value& field(const OrderedObject& body, std::string_view key) {
    static const Value empty;
    const auto* value = json::get(body, key);
    return (value != nullptr) ? *value : empty;
}

namespace {

const OrderedObject& object(const Value& value, const char* name) {
    const auto* parsed = value.ordered_object();
    if (parsed == nullptr)
        throw RequestError(400, "Expected an object for " + std::string(name), name);
    return *parsed;
}

bool flag(const OrderedObject& body, const char* key, bool fallback) {
    const auto& value = field(body, key);
    if (value.is_null())
        return fallback;
    if (const auto result = value.boolean())
        return *result;
    throw RequestError(400, "Expected a boolean", key);
}

Array response_input(const Value& input) {
    if (input.string())
        return {OrderedObject{{"role", "user"}, {"content", input}}};
    const auto* items = input.array();
    if ((items == nullptr) || items->empty()) {
        throw RequestError(400, "Expected text or a nonempty array of message items", "input");
    }
    return *items;
}

void merge_assistant(OrderedObject& previous, const char* key, Value content) {
    if (content.is_null() || content.string() == "")
        return;
    auto const existing = std::find_if(previous.begin(), previous.end(),
                                       [&](const auto& field) { return field.first == key; });
    if (existing == previous.end()) {
        previous.emplace_back(key, std::move(content));
        return;
    }
    const auto left = existing->second.string();
    const auto right = content.string();
    if (left && right) {
        const char* separator = std::string_view(key) == "content" ? "\n\n" : "\n";
        existing->second = left->empty() ? std::string(*right)
                                         : std::string(*left) + separator + std::string(*right);
        return;
    }
    Array parts;
    for (const auto* value : {&existing->second, &content}) {
        if (const auto* array = value->array()) {
            parts.insert(parts.end(), array->begin(), array->end());
        } else if (value->string() && value->string() != "") {
            parts.emplace_back(OrderedObject{{"type", "text"}, {"text", *value}});
        }
    }
    existing->second = std::move(parts);
}

std::string reasoning_text(const OrderedObject& item) {
    for (const auto* key : {"summary", "content"}) {
        std::string text;
        if (const auto* parts = field(item, key).array()) {
            for (const auto& part : *parts) {
                const auto value = field(object(part, "input"), "text").string();
                if (value && !value->empty()) {
                    if (!text.empty())
                        text += '\n';
                    text += *value;
                }
            }
        }
        if (!text.empty())
            return text;
    }
    return {};
}

Value image_content(const OrderedObject& values, std::string_view role, bool deepseek) {
    const auto url = field(values, "image_url").string();
    const auto& detail = field(values, "detail");
    const bool png = url && url->starts_with("data:image/png;base64,");
    const bool jpeg = url && (url->starts_with("data:image/jpeg;base64,") ||
                              url->starts_with("data:image/jpg;base64,"));
    const bool automatic = detail.is_null() || detail.string() == "auto";
    const bool detailed = detail.string() == "low" || detail.string() == "high";
    if (role != "user" || !(png || (deepseek && jpeg)) || !field(values, "file_id").is_null() ||
        !(automatic || (deepseek && detailed)) || !field(values, "min_dynamic_patch").is_null() ||
        !field(values, "max_dynamic_patch").is_null() ||
        !field(values, "max_long_side_pixel").is_null()) {
        const auto* const message = deepseek
                                        ? "Expected a user inline PNG or JPEG image"
                                        : "Expected a user inline PNG image with automatic detail";
        throw RequestError(400, message, "input");
    }
    return OrderedObject{
        {"type", "image_url"},
        {"image_url", OrderedObject{{"url", std::string(*url)}}},
    };
}

Value message_content(const OrderedObject& message, std::string_view role, bool deepseek) {
    auto content = field(message, "content");
    constexpr auto label = "Developer instructions:";
    const bool developer = role == "developer";
    if (const auto text = content.string()) {
        return developer ? Value(std::string(label) + '\n' + std::string(*text)) : content;
    }
    const auto* parts = content.array();
    if (parts == nullptr)
        throw RequestError(400, "Expected message content", "input");
    Array translated;
    for (const auto& part : *parts) {
        const auto& values = object(part, "input");
        const auto kind = field(values, "type").string().value_or("");
        if (kind == "input_image") {
            translated.emplace_back(image_content(values, role, deepseek));
            continue;
        }
        const auto text = field(values, "text").string();
        if ((kind != "input_text" && kind != "output_text") || !text) {
            throw RequestError(400, "Expected a text or inline image content part", "input");
        }
        auto value = developer && translated.empty()
                         ? std::string(label) + '\n' + std::string(*text)
                         : std::string(*text);
        translated.emplace_back(OrderedObject{{"type", "text"}, {"text", std::move(value)}});
    }
    if (developer && translated.empty()) {
        translated.emplace_back(OrderedObject{{"type", "text"}, {"text", label}});
    }
    return translated;
}

void append_system_content(std::string& system, const Value& content) {
    if (!system.empty()) {
        system += "\n\n";
    }
    if (const auto text = content.string()) {
        system += *text;
        return;
    }
    const auto& parts = *content.array();
    for (const auto& part : parts) {
        if (&part != &parts.front()) {
            system += "\n\n";
        }
        system += field(*part.ordered_object(), "text").string().value_or("");
    }
}

bool previous_assistant(const Array& messages) {
    return !messages.empty() &&
           field(*messages.back().ordered_object(), "role").string() == "assistant";
}

Array messages(const Array& input, const Value& instructions, bool deepseek) {
    Array result;
    std::map<std::string, bool, std::less<>> calls;
    std::string system;
    if (const auto text = instructions.string())
        system = *text;
    for (const auto& item : input) {
        const auto& message = object(item, "input");
        if (append_responses_tool_history(message, result, calls))
            continue;
        const auto type = field(message, "type").string().value_or("message");
        const auto role = type == "reasoning" ? std::string_view("assistant")
                                              : field(message, "role").string().value_or("");
        if (type != "reasoning" &&
            (type != "message" ||
             (role != "user" && role != "assistant" && role != "system" && role != "developer"))) {
            throw RequestError(400, "Expected a plain text or reasoning message", "input");
        }
        const char* key = type == "reasoning" ? "reasoning_content" : "content";
        auto content = type == "reasoning" ? Value(reasoning_text(message))
                                           : message_content(message, role, deepseek);
        if (type == "reasoning" && content.string() == "")
            continue;
        if (role == "system" || role == "developer") {
            append_system_content(system, content);
            continue;
        }
        if (role == "assistant" && previous_assistant(result)) {
            merge_assistant(*result.back().ordered_object(), key, std::move(content));
            continue;
        }
        result.emplace_back(OrderedObject{{"role", std::string(role)}, {key, std::move(content)}});
    }
    if (!system.empty()) {
        result.insert(result.begin(),
                      OrderedObject{{"role", "system"}, {"content", std::move(system)}});
    }
    return result;
}

void validate_text_options(const OrderedObject& fields) {
    for (const auto* key : {
             "max_tool_calls",
             "session_id",
             "priority",
             "extra_key",
             "bootstrap_host",
             "bootstrap_port",
             "bootstrap_room",
             "routed_dp_rank",
             "disagg_prefill_dp_rank",
         }) {
        if (!field(fields, key).is_null()) {
            throw RequestError(400, "Unsupported Responses option: " + std::string(key), key);
        }
    }
    if (const auto* tier = json::get(fields, "service_tier");
        (tier != nullptr) && tier->string() != "auto" && tier->string() != "default" &&
        tier->string() != "flex" && tier->string() != "scale" && tier->string() != "priority") {
        throw RequestError(400, "Unsupported service tier", "service_tier");
    }
    const auto& truncation = field(fields, "truncation");
    if (!truncation.is_null() && truncation.string() != "disabled") {
        throw RequestError(400, "Only disabled truncation is supported", "truncation");
    }
}

int responses_logprob_count(const OrderedObject& fields, bool stream) {
    const auto width = logprob_width(json::get(fields, "top_logprobs"));
    if (!width) {
        throw RequestError(400, "Expected an integer top_logprobs from 0 to 20", "top_logprobs");
    }
    const auto& include = field(fields, "include");
    if (include.is_null())
        return -1;
    const auto* expansions = include.array();
    if ((expansions == nullptr) ||
        std::any_of(expansions->begin(), expansions->end(), [](const auto& key) {
            return key.string() != "message.output_text.logprobs";
        })) {
        throw RequestError(400, "Unsupported Responses include expansion", "include");
    }
    if (expansions->empty())
        return -1;
    if (stream) {
        throw RequestError(400, "logprobs are not supported in streaming mode");
    }
    return *width;
}

OrderedObject schema_descriptor(const OrderedObject& format) {
    const auto name = field(format, "name").string();
    constexpr std::string_view name_characters =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-";
    if (!name || name->empty() || name->size() > 64 ||
        name->find_first_not_of(name_characters) != std::string_view::npos) {
        throw RequestError(400,
                           "Expected a JSON Schema name of 1 to 64 letters, digits, "
                           "underscores or hyphens",
                           "text.format.name");
    }
    object(field(format, "schema"), "text.format.schema");
    if (const auto* strict = json::get(format, "strict");
        (strict != nullptr) && strict->boolean() != true) {
        throw RequestError(400, "Only strict:true is supported", "text.format.strict");
    }
    if (const auto* description = json::get(format, "description");
        (description != nullptr) &&
        (!description->string() || description->string()->size() > 256)) {
        throw RequestError(400, "Expected a string of at most 256 bytes",
                           "text.format.description");
    }
    OrderedObject descriptor;
    for (const auto& [key, value] : format) {
        if (key == "type")
            continue;
        if (key != "name" && key != "schema" && key != "strict" && key != "description") {
            throw RequestError(400, "Unsupported JSON Schema format field: " + key, "text.format");
        }
        descriptor.emplace_back(key, value);
    }
    return descriptor;
}

Value text_options(const Value& text, Value& response_format) {
    if (text.is_null())
        return {};
    const auto& config = object(text, "text");
    OrderedObject options;
    const auto& format = field(config, "format");
    if (!format.is_null()) {
        const auto& fields = object(format, "text.format");
        const auto type = field(fields, "type").string();
        if (type == "json_schema") {
            response_format =
                OrderedObject{{"type", "json_schema"}, {"json_schema", schema_descriptor(fields)}};
            options.emplace_back("format", format);
        } else if (type == "text") {
            options.emplace_back("format", OrderedObject{{"type", "text"}});
        } else {
            throw RequestError(400, "Expected text or json_schema format", "text.format.type");
        }
    }
    const auto& verbosity = field(config, "verbosity");
    if (!verbosity.is_null()) {
        if (verbosity.string() != "low" && verbosity.string() != "medium" &&
            verbosity.string() != "high") {
            throw RequestError(400, "Unsupported text verbosity", "text.verbosity");
        }
        options.emplace_back("verbosity", verbosity);
    }
    return options;
}

std::optional<std::string> request_id(const OrderedObject& fields) {
    const auto* value = json::get(fields, "request_id");
    if (value == nullptr)
        return {};
    const auto id = value->string();
    constexpr std::string_view safe =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-";
    if (!id || id->substr(0, 5) != "resp_" || id->size() <= 5 || id->size() > 128 ||
        id->find_first_not_of(safe, 5) != std::string_view::npos) {
        throw RequestError(400,
                           "Expected a URL-safe response ID beginning with 'resp_' and "
                           "containing at most 128 characters",
                           "request_id");
    }
    return std::string(*id);
}

std::pair<std::optional<std::string_view>, bool> configure_reasoning(const Value& reason,
                                                                     OrderedObject& thinking) {
    if (reason.is_null())
        return {};
    const auto& reasoning = object(reason, "reasoning");
    const auto* level = json::get(reasoning, "effort");
    const auto effort =
        (level != nullptr) ? level->string() : std::optional<std::string_view>("medium");
    if ((level != nullptr) && !level->is_null() && effort != "none" && effort != "minimal" &&
        effort != "low" && effort != "medium" && effort != "high" && effort != "xhigh" &&
        effort != "ultra" && effort != "max") {
        throw RequestError(400, "Unsupported reasoning effort", "reasoning");
    }
    const auto& view = field(reasoning, "summary");
    if (!view.is_null() && view.string() != "auto" && view.string() != "concise" &&
        view.string() != "detailed") {
        throw RequestError(400, "Unsupported reasoning summary", "reasoning");
    }
    const bool disable =
        effort == "none" || (((level == nullptr) || level->is_null()) &&
                             field(reasoning, "reasoning_effort").string() == "none");
    if (disable && (json::get(thinking, "enable_thinking") == nullptr)) {
        thinking.emplace_back("enable_thinking", false);
    }
    if (effort && (json::get(thinking, "reasoning_effort") == nullptr)) {
        thinking.emplace_back("reasoning_effort", std::string(*effort));
    }
    return {effort, !view.is_null()};
}

void append_sampling(OrderedObject& chat, const OrderedObject& fields, const Value& limit) {
    if (!limit.is_null()) {
        const auto tokens = limit.unsigned_integer();
        if (!tokens) {
            throw RequestError(400, "Expected an integer output budget", "max_output_tokens");
        }
        if (*tokens < 2) {
            throw RequestError(400, "max_new_tokens must be at least 0, got " +
                                        std::to_string(static_cast<int>(*tokens) - 2) + ".");
        }
        chat.emplace_back("max_tokens", *tokens - 2);
    }
    for (const auto* key : {
             "temperature",
             "top_p",
             "cache_salt",
             "frequency_penalty",
             "presence_penalty",
             "stop",
             "top_k",
             "min_p",
             "repetition_penalty",
         }) {
        const auto& value = field(fields, key);
        if (!value.is_null()) {
            chat.emplace_back(key, value);
        }
    }
    if (field(fields, "temperature").is_null()) {
        chat.emplace_back("temperature", 0.7);
    }
}

void validate_requested_model(const OrderedObject& fields, std::string_view model_name) {
    const auto& requested_model = field(fields, "model");
    if (!requested_model.is_null() && !requested_model.string()) {
        throw RequestError(400, "Expected a model name", "model");
    }
    if (const auto name = requested_model.string(); name && !name->empty() && *name != model_name) {
        throw RequestError(404, "The model '" + std::string(*name) + "' does not exist", "model");
    }
}

std::pair<bool, bool> storage_options(const OrderedObject& fields, bool enabled) {
    const auto& previous = field(fields, "previous_response_id");
    const auto background = flag(fields, "background", false);
    const auto* store_value = json::get(fields, "store");
    const auto persist = flag(fields, "store", store_value == nullptr);
    if (!enabled && !previous.is_null()) {
        throw RequestError(400, store_disabled, "previous_response_id");
    }
    if (!enabled && background) {
        throw RequestError(400, store_disabled, "background");
    }
    if (background && !persist) {
        throw RequestError(400, "background=true requires store=true.", "store");
    }
    return {background, persist};
}

void validate_storage(const ResponsesRequest& request) {
    if (request.store == nullptr)
        return;
    constexpr std::size_t envelope_overhead = 4096;
    if (chat_template_json(request.history).size() + chat_template_json(request.fields).size() >
        ResponseStore::record_bytes - envelope_overhead) {
        throw RequestError(413, store_limit, "input");
    }
}

}

ResponsesRequest parse_responses_request(std::string_view body, ResponseStore& store,
                                         const Tokenizer& tokenizer) {
    const auto parsed = json::parse(body, python_request_json);
    const auto& fields = object(parsed, "body");
    validate_text_options(fields);
    validate_requested_model(fields, tokenizer.model_name());
    const auto& previous = field(fields, "previous_response_id");
    const auto [background, persist] = storage_options(fields, store.enabled());
    const auto* store_value = json::get(fields, "store");
    const auto stream = flag(fields, "stream", false);
    const auto& instructions = field(fields, "instructions");
    const auto& metadata = field(fields, "metadata");
    Value response_format;
    auto text = text_options(field(fields, "text"), response_format);
    const auto& user = field(fields, "user");
    const auto& limit = field(fields, "max_output_tokens");
    const auto& reason = field(fields, "reasoning");
    const auto& kwargs = field(fields, "chat_template_kwargs");
    const auto& choice = field(fields, "tool_choice");
    const auto& truncation = field(fields, "truncation");
    if (!instructions.is_null() && !instructions.string()) {
        throw RequestError(400, "Expected text instructions", "instructions");
    }
    if (!user.is_null() && !user.string())
        throw RequestError(400, "Expected a string", "user");
    if (!metadata.is_null())
        object(metadata, "metadata");

    OrderedObject thinking =
        kwargs.is_null() ? OrderedObject{} : object(kwargs, "chat_template_kwargs");
    const auto [effort, summary] = configure_reasoning(reason, thinking);
    auto history = response_input(field(fields, "input"));
    if (!previous.is_null()) {
        const auto id = previous.string();
        if (!id)
            throw RequestError(400, "Expected a response ID", "previous_response_id");
        auto prior = store.history(*id);
        history.insert(history.begin(), prior.begin(), prior.end());
    }
    const bool deepseek = view(tokenizer.profile().tool_call_parser) == "deepseek_v41";
    auto prompt = messages(history, instructions, deepseek);
    OrderedObject chat{
        {"model", std::string(tokenizer.model_name())},
        {"messages", std::move(prompt)},
        {"stream", stream},
        {"chat_template_kwargs", std::move(thinking)},
    };
    configure_responses_tool(fields, chat);
    if (!response_format.is_null()) {
        chat.emplace_back("response_format", std::move(response_format));
    }
    append_sampling(chat, fields, limit);
    OrderedObject echo{
        {"parallel_tool_calls", flag(fields, "parallel_tool_calls", true)},
        {"tool_choice", choice.is_null() ? Value("auto") : choice},
        {"tools", field(fields, "tools").is_null() ? Value(Array{}) : field(fields, "tools")},
        {"instructions", instructions},
        {"max_output_tokens", limit},
        {"previous_response_id", previous},
        {
            "reasoning",
            OrderedObject{
                {"effort", effort && effort != "none" ? Value(std::string(*effort)) : Value{}},
                {"summary", {}},
            },
        },
        {"store", (store_value != nullptr) && store_value->is_null() ? Value{} : Value(persist)},
        {"temperature", field(fields, "temperature")},
        {"text", std::move(text)},
        {"top_p", field(fields, "top_p")},
        {
            "truncation",
            (json::get(fields, "truncation") != nullptr) ? truncation : Value("disabled"),
        },
        {"user", user},
        {"metadata", metadata.is_null() ? Value(OrderedObject{}) : metadata},
    };
    ResponsesRequest request{
        std::move(chat),       std::move(echo),
        std::move(history),    store.enabled() && persist ? &store : nullptr,
        background && !stream, summary,
        request_id(fields),    responses_logprob_count(fields, stream),
    };
    validate_storage(request);
    return request;
}
}
