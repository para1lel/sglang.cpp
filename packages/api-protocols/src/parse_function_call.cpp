#include "sglang/server/parse_function_call.h"

#include "sglang/json.h"
#include "sglang/server/http.h"
#include "sglang/server/model_client.h"
#include "sglang/utf8.h"

#include <optional>
#include <utility>

namespace sglang::server {
namespace {

constexpr std::string_view bad_request = "400 Bad Request";

std::optional<std::string> unsupported_tokenizer(std::string_view parser) {
    if (parser == "deepseek-v4" || parser == "deepseekv4" || parser == "deepseek-v41" ||
        parser == "deepseekv41") {
        return "'" + std::string(parser) +
               "' output is parsed with its model's tokenizer; "
               "this server does not serve that model";
    }
    return std::nullopt;
}

std::string parser_error(std::string_view parser) {
    if (parser == "qwen25")
        return "qwen25 was removed in SGLang 1.0; use qwen";
    if (parser == "glm45")
        return "glm45 was removed in SGLang 1.0; use glm";
    if (auto message = unsupported_tokenizer(parser))
        return std::move(*message);
    return "Unsupported tool_call_parser: " + std::string(parser);
}

std::string lowercase_ascii(std::string_view text) {
    std::string result(text);
    for (auto& character : result) {
        if (character >= 'A' && character <= 'Z') {
            character += 'a' - 'A';
        }
    }
    return result;
}

bool return_reasoning_blocks(const json::Value* value) {
    if (value == nullptr) {
        return false;
    }
    if (const auto flag = value->boolean()) {
        return *flag;
    }
    if (const auto number = value->number(); number == 0 || number == 1) {
        return number == 1;
    }
    if (const auto text = value->string()) {
        const auto flag = lowercase_ascii(*text);
        if (flag == "1" || flag == "true" || flag == "t" || flag == "yes" || flag == "y" ||
            flag == "on") {
            return true;
        }
        if (flag == "0" || flag == "false" || flag == "f" || flag == "no" || flag == "n" ||
            flag == "off") {
            return false;
        }
    }
    throw std::invalid_argument("return_blocks: Input should be a valid boolean");
}

struct FunctionProjection {
    std::string text;
    std::string calls;
    bool parsed = false;
};

int project_function(void* context, const SglangModelEventV1* event) noexcept {
    auto& output = *static_cast<FunctionProjection*>(context);
    try {
        output.parsed = true;
        if (event->kind == SGLANG_MODEL_CONTENT) {
            output.text += view(event->text);
        } else if (event->kind == SGLANG_MODEL_TOOL_CALL) {
            if (!output.calls.empty()) {
                output.calls += ',';
            }
            output.calls += R"({"tool_index":)" + std::to_string(event->index) + R"(,"name":)";
            json::append_quoted(output.calls, view(event->name), true);
            output.calls += R"(,"parameters":)";
            json::append_quoted(output.calls, view(event->text), true);
            output.calls += '}';
        }
        return 0;
    } catch (...) {
        return 1;
    }
}

struct ReasoningProjection {
    SeparatedReasoning output;
    bool parsed = false;
};

int collect_reasoning(void* context, SglangStringV1 text) noexcept {
    try {
        auto& result = *static_cast<ReasoningProjection*>(context);
        result.parsed = true;
        result.output.reasoning += view(text);
        return 0;
    } catch (...) {
        return 1;
    }
}

int collect_content(void* context, SglangStringV1 text) noexcept {
    try {
        auto& result = *static_cast<ReasoningProjection*>(context);
        result.parsed = true;
        result.output.text += view(text);
        return 0;
    } catch (...) {
        return 1;
    }
}

void validate_parser_options(const json::OrderedObject& object) {
    for (const auto* const key : {"tool_call_parser", "rid", "http_worker_ipc"}) {
        if (const auto* value = json::get(object, key);
            (value != nullptr) && !value->is_null() && !value->string()) {
            throw std::invalid_argument(std::string(key) + ": Input should be a valid string");
        }
    }
}

void write_separated_reasoning(const Socket& connection, const SeparatedReasoning& parsed,
                               bool return_blocks) {
    std::string response = R"({"reasoning_text":)";
    json::append_quoted(response, parsed.reasoning, true);
    response += R"(,"text":)";
    json::append_quoted(response, parsed.text, true);
    if (return_blocks) {
        response += R"(,"reasoning_blocks":[)";
        if (!parsed.reasoning.empty()) {
            json::append_quoted(response, parsed.reasoning, true);
        }
        response += R"(],"text_blocks":[)";
        json::append_quoted(response, parsed.text, true);
        response += R"(],"blocks":[)";
        if (!parsed.reasoning.empty()) {
            response += R"({"type":"reasoning","text":)";
            json::append_quoted(response, parsed.reasoning, true);
            response += "},";
        }
        response += R"({"type":"text","text":)";
        json::append_quoted(response, parsed.text, true);
        response += "}]";
    }
    write_json(connection, "200 OK", response + '}');
}
}

void parse_function_call(const Socket& connection, std::string_view body, const Tokenizer& model) {
    try {
        constexpr std::string_view utf8_bom = "\xef\xbb\xbf";
        const bool has_bom = body.starts_with(utf8_bom);
        if (has_bom)
            body.remove_prefix(utf8_bom.size());
        if (has_bom && body.empty())
            throw json::ParseError("Empty JSON document after UTF-8 BOM");
        const auto input =
            body.empty() ? json::Value{} : json::parse(body, json::ordered_last_key_wins);
        if (input.is_null())
            throw std::invalid_argument("body: Field required");
        const auto* object = input.ordered_object();
        if (object == nullptr)
            throw std::invalid_argument("body: Input should be a valid dictionary");
        const auto* text = json::get(*object, "text");
        if (text == nullptr)
            throw std::invalid_argument("text: Field required");
        if (!text->string())
            throw std::invalid_argument("text: Input should be a valid string");
        validate_parser_options(*object);
        const auto* tools = json::get(*object, "tools");
        if ((tools != nullptr) && (tools->array() == nullptr)) {
            throw std::invalid_argument("tools: Input should be a valid list");
        }
        const auto* parser_field = json::get(*object, "tool_call_parser");
        const auto parser =
            (parser_field != nullptr) ? parser_field->string().value_or("None") : "None";
        FunctionProjection output;
        const auto definitions = tools != nullptr ? model_json(*tools) : std::string{};
        const SglangModelToolParseV1 request{
            bytes(*text->string()),
            tools != nullptr ? bytes(definitions) : SglangStringV1{},
            bytes(parser),
        };
        SglangErrorV1 error{};
        const int status = model.api().parse_tool_calls(model.context(), &request, project_function,
                                                        &output, &error);
        if (status != SGLANG_MODEL_INVALID || error.message[0] != '\0') {
            model_status(status, error);
        }
        if (output.parsed) {
            std::string response = R"({"normal_text":)";
            json::append_quoted(response, output.text, true);
            response += R"(,"calls":[)";
            response += output.calls;
            write_json(connection, "200 OK", response + "]}");
        } else {
            write_tokenization_error(connection, {bad_request, "400", parser_error(parser)});
        }
    } catch (const json::ParseError& error) {
        if (valid_utf8(body)) {
            write_tokenization_error(
                connection,
                {bad_request, "Bad Request", std::string("JSON decode error: ") + error.what()});
        } else {
            write_tokenization_error(connection,
                                     {bad_request, "400", "There was an error parsing the body"});
        }
    } catch (const std::invalid_argument& error) {
        write_tokenization_error(connection, {bad_request, "Bad Request", error.what()});
    }
}

void separate_reasoning(const Socket& connection, std::string_view body, const Tokenizer& model) {
    try {
        if (!valid_utf8(body)) {
            throw std::invalid_argument("JSON decode error: Invalid UTF-8");
        }
        const auto input = body.empty() ? json::Value{} : json::parse(body, json::last_key_wins);
        if (input.is_null()) {
            throw std::invalid_argument("body: Field required");
        }
        const auto* object = input.object();
        if (object == nullptr) {
            throw std::invalid_argument("Input should be a valid dictionary");
        }
        for (const std::string_view key : {"rid", "http_worker_ipc"}) {
            if (const auto* value = json::get(*object, key);
                value != nullptr && !value->string() && !value->is_null()) {
                throw std::invalid_argument(std::string(key) + ": Input should be a valid string");
            }
        }
        const auto required_string = [object](std::string_view key) {
            const auto* value = json::get(*object, key);
            if (value == nullptr) {
                throw std::invalid_argument(std::string(key) + ": Field required");
            }
            if (const auto string = value->string()) {
                return *string;
            }
            throw std::invalid_argument(std::string(key) + ": Input should be a valid string");
        };
        const auto text = required_string("text");
        const auto parser = required_string("reasoning_parser");
        const bool return_blocks = return_reasoning_blocks(json::get(*object, "return_blocks"));
        if (const auto message = unsupported_tokenizer(parser);
            message && parser != view(model.profile().reasoning_parser)) {
            write_tokenization_error(connection, {bad_request, "400", *message});
            return;
        }
        ReasoningProjection result;
        SglangErrorV1 error{};
        const SglangModelReasoningSinksV1 sinks{&result, collect_reasoning, collect_content};
        const int status = model.api().separate_reasoning(model.context(), bytes(text),
                                                          bytes(parser), &sinks, &error);
        if (status != SGLANG_MODEL_INVALID || error.message[0] != '\0') {
            model_status(status, error);
        }
        if (!result.parsed) {
            write_internal_server_error(connection);
            return;
        }
        write_separated_reasoning(connection, result.output, return_blocks);
    } catch (const json::ParseError& error) {
        write_tokenization_error(connection, {
                                                 bad_request,
                                                 "Bad Request",
                                                 "JSON decode error: " + std::string(error.what()),
                                             });
    } catch (const std::invalid_argument& error) {
        write_tokenization_error(connection, {bad_request, "Bad Request", error.what()});
    }
}
}
