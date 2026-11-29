#include "sglang/server/json_options.h"

#include "sglang/server/completions.h"

#include "sglang/json.h"
#include "sglang/server/anthropic_count.h"
#include "sglang/server/batch_client.h"
#include "sglang/server/http.h"

#include "sglang/server/text_completion.h"

#include <cstdint>
#include <iostream>
#include <limits>
#include <utility>

namespace sglang::server {
namespace {

struct CompletionRequest {
    std::vector<int> prompt;
    DecoderOptions options;
};

std::optional<std::uint64_t> unsigned_integer(const json::Object& object, std::string_view key) {
    const auto* value = json::get(object, key);
    return (value != nullptr) ? value->unsigned_integer() : std::nullopt;
}

CompletionRequest parse_benchmark(const json::Object* object) {
    const auto* stops = (object != nullptr) ? json::get(*object, "stop_token_ids") : nullptr;
    const bool has_salt = (object != nullptr) && (json::get(*object, "cache_salt") != nullptr);
    const auto* temperature = (object != nullptr) ? json::get(*object, "temperature") : nullptr;
    if ((object == nullptr) ||
        object->size() != 11U + static_cast<unsigned int>(stops != nullptr) +
                              static_cast<unsigned int>(has_salt) ||
        json::get_string(*object, "model") != "benchmark" || (temperature == nullptr) ||
        temperature->number() != 0.0 || unsigned_integer(*object, "seed") != 0 ||
        json::get_boolean(*object, "ignore_eos") != true ||
        json::get_boolean(*object, "stream") != true ||
        json::get_boolean(*object, "return_token_ids") != true ||
        unsigned_integer(*object, "stream_interval") != 1 ||
        json::get_boolean(*object, "add_special_tokens") != false) {
        throw HttpError("400 Bad Request", "Expected the frozen benchmark streaming options");
    }
    const auto* stream_field = json::get(*object, "stream_options");
    const auto* stream_options = (stream_field != nullptr) ? stream_field->object() : nullptr;
    if ((stream_options == nullptr) || stream_options->size() != 1 ||
        json::get_boolean(*stream_options, "include_usage") != true) {
        throw HttpError("400 Bad Request", "Expected stream_options.include_usage=true");
    }
    const auto output_budget = unsigned_integer(*object, "max_tokens");
    if (!output_budget || *output_budget > std::numeric_limits<int>::max()) {
        throw HttpError("400 Bad Request", "Expected a nonnegative integer max_tokens");
    }
    const auto* prompt_field = json::get(*object, "prompt");
    const auto* prompt = (prompt_field != nullptr) ? prompt_field->array() : nullptr;
    if ((prompt == nullptr) || prompt->empty()) {
        throw HttpError("400 Bad Request", "Expected a nonempty prompt token ID array");
    }
    CompletionRequest request;
    request.options.max_new_tokens = static_cast<int>(*output_budget);
    set_cache_salt(*object, request.options);
    if (stops != nullptr) {
        const auto* tokens = stops->array();
        const auto id = (tokens != nullptr) && tokens->size() == 1
                            ? tokens->front().unsigned_integer()
                            : std::nullopt;
        if (!id || *id > std::numeric_limits<int>::max()) {
            throw HttpError("400 Bad Request", "Expected a single nonnegative integer stop ID");
        }
        request.options.stop_token_id = static_cast<int>(*id);
    }
    request.prompt.reserve(prompt->size());
    for (const auto& value : *prompt) {
        const auto id = value.unsigned_integer();
        if (!id || *id > std::numeric_limits<int>::max()) {
            throw HttpError("400 Bad Request", "Expected nonnegative integer prompt token IDs");
        }
        request.prompt.push_back(static_cast<int>(*id));
    }
    return request;
}

std::string choice_event(std::optional<int> token, const std::vector<int>* prompt,
                         const char* finish_reason) {
    std::string output = R"({"choices":[{"index":0,"token_ids":)";
    append_ids(output, token ? &*token : nullptr, token ? 1 : 0);
    if (prompt != nullptr) {
        output += R"(,"prompt_token_ids":)";
        append_ids(output, prompt->data(), prompt->size());
    }
    output += R"(,"finish_reason":)";
    if (finish_reason != nullptr) {
        json::append_quoted(output, finish_reason);
    } else {
        output += "null";
    }
    return output + "}]}";
}

std::string error_body(const char* message) {
    std::string output = R"({"error":{"message":)";
    json::append_quoted(output, message);
    return output + "}}";
}

void finish_stream(EventStream& stream, const CompletionRequest& request,
                   const DecoderResult& result) {
    const auto output_count = result.output_token_ids.size();
    const auto* reason = completion_reason(request.options, result, false);
    const auto* prompt = output_count == 0 ? &request.prompt : nullptr;
    if (stream.start() && stream.write(choice_event(std::nullopt, prompt, reason))) {
        const CompletionUsage usage{
            request.prompt.size(),
            output_count,
            result.cached_prompt_tokens,
        };
        finish_completion_stream(stream, "{", usage, false);
    }
}

void stream_completion(const Socket& connection, const BatchService& service, int slot,
                       const CompletionRequest& request) {
    EventStream stream(connection);
    bool first_token = true;
    auto callbacks = completion_callbacks<DecoderCallbacks>(connection, stream);
    callbacks.on_token = [&](int token) {
        const auto* prompt = std::exchange(first_token, false) ? &request.prompt : nullptr;
        return stream.start() && stream.write(choice_event(token, prompt, nullptr));
    };
    callbacks.buffer_decode_output = true;

    try {
        const auto result = service.generate(slot, request.prompt, request.options, callbacks);
        if (result.finish_reason != DecoderFinishReason::cancelled) {
            finish_stream(stream, request, result);
        }
    } catch (const std::exception& error) {
        completion_failure(stream, error);
    }
}

const json::Object* native_text_body(const json::Value& parsed, std::string_view model_name) {
    const auto* object = parsed.object();
    const auto model = (object != nullptr) ? json::get_string(*object, "model") : std::nullopt;
    const auto* prompt = (object != nullptr) ? json::get(*object, "prompt") : nullptr;
    return (object != nullptr) && model != "benchmark" &&
                   (model == model_name ||
                    ((prompt != nullptr) && (prompt->string() || (prompt->array() != nullptr))))
               ? object
               : nullptr;
}

json::Value parse_completion_body(std::string_view body, const CompletionTokenizer* tokenizer) {
    const bool allow_text = tokenizer != nullptr;
    const auto model = allow_text ? tokenizer->get().model_name() : std::string_view{};
    try {
        auto parsed = json::parse(body);
        if (allow_text && (parsed.object() != nullptr)) {
            const auto* top_k = json::get(*parsed.object(), "top_k");
            const bool wide_top_k = (top_k != nullptr) && top_k->number() &&
                                    !top_k->unsigned_integer() && !top_k->signed_integer();
            if ((wide_top_k || (json::get(*parsed.object(), "response_format") != nullptr) ||
                 (json::get(*parsed.object(), "logit_bias") != nullptr)) &&
                (native_text_body(parsed, model) != nullptr)) {
                return json::parse(body, completion_json);
            }
        }
        return parsed;
    } catch (const json::NumberRangeError&) {
        try {
            auto parsed = json::parse(body, {.float_range = json::FloatRange::allow_underflow});
            if ((parsed.object() != nullptr) &&
                json::get_string(*parsed.object(), "model") == "benchmark") {
                return parsed;
            }
        } catch (const json::NumberRangeError&) {
            if (!allow_text) {
                throw;
            }
        }
        if (allow_text) {
            auto parsed = json::parse(body, completion_json);
            if (native_text_body(parsed, model) != nullptr) {
                return parsed;
            }
        }
        throw;
    }
}

void dispatch_completion(const Socket& connection, const BatchService& service, int slot,
                         const CompletionTokenizer* tokenizer, std::string_view body) {
    service.rethrow_failure();
    json::Value parsed;
    try {
        parsed = parse_completion_body(body, tokenizer);
    } catch (const json::ParseError&) {
        throw HttpError("400 Bad Request", "Invalid JSON request body");
    }
    if (const auto* text = (tokenizer != nullptr)
                               ? native_text_body(parsed, tokenizer->get().model_name())
                               : nullptr) {
        complete_openai(connection, parse_text_request(*text, *tokenizer), *tokenizer, service,
                        slot);
        return;
    }
    stream_completion(connection, service, slot, parse_benchmark(parsed.object()));
}
}

void write_error(const Socket& connection, std::string_view status, const char* message) {
    write_json(connection, status, error_body(message));
}

void complete(const Socket& connection, const BatchService& service, int slot,
              std::string_view body) {
    dispatch_completion(connection, service, slot, nullptr, body);
}

void complete(const Socket& connection, const BatchService& service, int slot,
              const CompletionTokenizer& tokenizer, std::string_view body) {
    dispatch_completion(connection, service, slot, &tokenizer, body);
}

void complete_chat_request(const Socket& connection, const BatchService& service, int slot,
                           const CompletionTokenizer& tokenizer, std::string_view body,
                           VisionCompletion* vision, bool anthropic) {
    service.rethrow_failure();
    if (disconnected(connection)) {
        return;
    }
    auto request =
        anthropic
            ? parse_chat_request(anthropic_messages_chat(json::parse(body, python_request_json),
                                                         tokenizer.chat_parsers()),
                                 tokenizer, vision != nullptr, ChatProtocol::translated)
            : parse_chat_request(body, tokenizer, vision != nullptr);
    request.anthropic = anthropic;
    if (anthropic)
        request.chat_output.complete_truncated_calls = false;
    if (request.choices == 1) {
        complete_text(connection, request, tokenizer, service, slot, vision);
    } else {
        complete_openai(connection, {std::move(request), {}, {}}, tokenizer, service, slot, vision);
    }
}

void complete_chat(const Socket& connection, const BatchService& service, int slot,
                   const CompletionTokenizer& tokenizer, std::string_view body,
                   VisionCompletion* vision) {
    complete_chat_request(connection, service, slot, tokenizer, body, vision);
}

void complete_messages(const Socket& connection, const BatchService& service, int slot,
                       const CompletionTokenizer& tokenizer, std::string_view body,
                       VisionCompletion* vision) {
    constexpr auto bad_request = "400 Bad Request";
    constexpr auto invalid = "invalid_request_error";
    try {
        if (body.empty())
            throw std::invalid_argument("Field required");
        complete_chat_request(connection, service, slot, tokenizer, body, vision, true);
    } catch (const HttpError& error) {
        write_anthropic_error(connection, error.status, invalid, error.what());
    } catch (const json::ParseError&) {
        write_anthropic_error(connection, bad_request, invalid, "Invalid JSON request body");
    } catch (const std::invalid_argument& error) {
        write_anthropic_error(connection, bad_request, invalid, error.what());
    } catch (const std::exception& error) {
        std::cerr << "Messages request failed: " << error.what() << '\n';
        write_anthropic_error(connection, "500 Internal Server Error", "api_error",
                              "Internal server error");
    }
}

}
