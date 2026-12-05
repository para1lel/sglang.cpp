#include "sglang/server/text_completion.h"

#include "sglang/api_protocols/detail/deepseek_v41_media.h"
#include "sglang/server/model_client.h"
#include "sglang/json.h"
#include "sglang/server/http.h"
#include "sglang/server/native_generate.h"
#include "sglang/server/text_stop.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <span>
#include <utility>

namespace sglang::server {
namespace {

[[noreturn]] void bad_request(const std::string& message) {
    throw HttpError("400 Bad Request", message.c_str());
}

bool is_deepseek_v41(const Tokenizer& tokenizer) {
    return view(tokenizer.profile().tool_call_parser) == "deepseek_v41";
}

std::string token_range(std::size_t vocab_size) {
    return "[0, " + std::to_string(vocab_size) + ")";
}

std::string prompt_budget(std::size_t context_limit) {
    return "Prompt and output budget must fit the " + std::to_string(context_limit) +
           "-token context";
}

std::size_t prompt_byte_limit(const Tokenizer& tokenizer) {
    return (is_deepseek_v41(tokenizer) ? 16 : 1) * std::size_t{1024} * 1024;
}

const json::Value* request_field(const json::Object& object, std::string_view key,
                                 bool ignore_null) {
    const auto* value = json::get(object, key);
    return value != nullptr && !(ignore_null && value->is_null()) ? value : nullptr;
}

bool read_bool(const json::Object& object, std::string_view key, bool fallback = false,
               bool ignore_null = false) {
    const auto* value = request_field(object, key, ignore_null);
    if (value == nullptr)
        return fallback;
    const auto result = value->boolean();
    if (!result) {
        throw std::invalid_argument("Expected boolean " + std::string(key));
    }
    return *result;
}

int text_budget(const json::Value& value, std::size_t context_limit,
                const char* error = "Expected a nonnegative integer max_tokens") {
    const auto budget = value.unsigned_integer();
    if (!budget) {
        bad_request(error);
    }
    if (*budget >= context_limit) {
        bad_request(prompt_budget(context_limit));
    }
    return static_cast<int>(*budget);
}

void set_stops(const json::Object& object, DecoderOptions& options, const Tokenizer& tokenizer,
               bool ignore_null = false) {
    options.ignore_eos = read_bool(object, "ignore_eos", false, ignore_null);
    const bool keep_ids = !options.ignore_eos || options.min_new_tokens > 0;
    if (keep_ids) {
        const auto eos = tokenizer.profile().eos_tokens;
        options.additional_stop_token_ids.insert(eos.data, eos.data + eos.size);
    }
    if (const auto* value = request_field(object, "stop_token_ids", ignore_null)) {
        const auto* stops = value->array();
        if ((stops == nullptr) || stops->size() > tokenizer.vocab_size()) {
            bad_request("Expected an array of stop token IDs");
        }
        for (const auto& value : *stops) {
            const auto id = value.unsigned_integer();
            if (!id || *id >= tokenizer.vocab_size()) {
                bad_request("Stop token ID falls outside the vocabulary");
            }
            if (keep_ids) {
                options.additional_stop_token_ids.insert(static_cast<int>(*id));
            }
        }
    }
}

void validate_minimum(const DecoderOptions& options, const char* error) {
    if (options.min_new_tokens > options.max_new_tokens) {
        bad_request(error);
    }
}

std::vector<std::string> stop_text(const json::Object& object, bool native = false) {
    const auto* value = json::get(object, "stop");
    if ((value == nullptr) || value->is_null()) {
        return {};
    }
    std::vector<std::string> stops;
    const auto append = [&](const json::Value& item) {
        const auto text = item.string();
        if (!text || (!native && text->empty())) {
            bad_request(native ? "Expected a stop string" : "Expected a nonempty stop string");
        }
        stops.emplace_back(*text);
    };
    if (const auto* array = value->array()) {
        if (native && array->size() > 32) {
            bad_request("At most 32 stop strings are allowed");
        }
        for (const auto& item : *array) {
            append(item);
        }
    } else {
        append(*value);
    }
    return stops;
}

std::optional<double> sampling_number(const json::Value& value) {
    if (const auto* wide = value.wide_integer()) {
        double parsed = 0;
        const auto* end = wide->digits.data() + wide->digits.size();
        const auto conversion = std::from_chars(wide->digits.data(), end, parsed);
        if (conversion.ec == std::errc{} && conversion.ptr == end) {
            return parsed;
        }
    }
    return value.number();
}

int bias_token(std::string_view key, TokenId vocab_size) {
    constexpr std::string_view whitespace = " \t\n\r\f\v";
    const auto first = key.find_first_not_of(whitespace);
    if (first == std::string_view::npos) {
        bad_request("logit_bias keys must be token IDs in " + token_range(vocab_size));
    }
    key = key.substr(first, key.find_last_not_of(whitespace) - first + 1);
    if (key.front() == '+') {
        key.remove_prefix(1);
        if (key.empty() || key.front() < '0' || key.front() > '9') {
            bad_request("logit_bias keys must be token IDs in " + token_range(vocab_size));
        }
    }
    int token = -1;
    const auto* first_digit = key.data();
    const auto* end = first_digit + key.size();
    const auto parsed = std::from_chars(first_digit, end, token);
    if (parsed.ec != std::errc{} || parsed.ptr != end || token < 0 ||
        static_cast<TokenId>(token) >= vocab_size) {
        bad_request("logit_bias keys must be token IDs in " + token_range(vocab_size));
    }
    return token;
}

void set_logit_bias(const json::Object& object, DecoderOptions& options, TokenId vocab_size) {
    const auto* value = json::get(object, "logit_bias");
    if ((value == nullptr) || value->is_null()) {
        return;
    }
    std::map<int, float> entries;
    const auto read = [&](const auto& fields) {
        for (const auto& [key, value] : fields) {
            const int token = bias_token(key, vocab_size);
            const auto bias = sampling_number(value);
            if (!bias || !std::isfinite(*bias) || std::abs(*bias) > 1e30) {
                bad_request("logit_bias values must be finite numbers in [-1e30, 1e30]");
            }
            entries[token] = static_cast<float>(*bias);
        }
    };
    if (const auto* fields = value->ordered_object()) {
        read(*fields);
    } else if (const auto* fields = value->object()) {
        read(*fields);
    } else {
        bad_request("logit_bias must be an object mapping token IDs to numbers");
    }
    std::vector<DecoderLogitBias> active;
    for (const auto& [token, bias] : entries) {
        if (bias != 0) {
            active.push_back({token, bias});
        }
    }
    if (!active.empty()) {
        options.logit_bias =
            std::make_shared<const std::vector<DecoderLogitBias>>(std::move(active));
    }
}

struct SamplingNumber {
    std::string_view key;
    decltype(&DecoderOptions::temperature) member;
    double minimum;
    double maximum;
    const char* error;
    bool exclusive_minimum = false;
    bool read_wide = true;
};

constexpr SamplingNumber sampling_numbers[] = {
    SamplingNumber("frequency_penalty", &DecoderOptions::frequency_penalty, -2, 2,
                   "frequency_penalty must be a finite number in [-2, 2]"),
    SamplingNumber("presence_penalty", &DecoderOptions::presence_penalty, -2, 2,
                   "presence_penalty must be a finite number in [-2, 2]"),
    SamplingNumber("repetition_penalty", &DecoderOptions::repetition_penalty, 0, 2,
                   "repetition_penalty must be a finite number in (0, 2]", true),
    SamplingNumber("temperature", &DecoderOptions::temperature, 0,
                   std::numeric_limits<double>::max(),
                   "temperature must be finite and nonnegative"),
    SamplingNumber("top_p", &DecoderOptions::top_p, 0, 1, "top_p must be in (0, 1]", true, false),
    SamplingNumber("min_p", &DecoderOptions::min_p, 0, 1, "min_p must be in [0, 1]", false, false),
};

bool is_sampling_option(std::string_view key) {
    return key == "top_k" || std::ranges::any_of(sampling_numbers, [key](const auto& field) {
               return field.key == key;
           });
}

enum class SamplingInput { defaults, text, native };

void set_top_k(const json::Value& value, DecoderOptions& options, TokenId vocab_size) {
    const auto positive = value.unsigned_integer();
    const auto* wide = value.wide_integer();
    if (value.signed_integer() == -1) {
        options.top_k = -1;
    } else if (positive && *positive > 0) {
        options.top_k = static_cast<std::int64_t>(std::min<std::uint64_t>(*positive, vocab_size));
    } else if ((wide != nullptr) && wide->digits.front() != '-') {
        options.top_k = vocab_size;
    } else {
        bad_request("top_k must be -1 or a positive integer");
    }
}

void set_sampling(const json::Object& object, DecoderOptions& options, TokenId vocab_size,
                  SamplingInput input = SamplingInput::defaults) {
    const bool native = input == SamplingInput::native;
    options.frequency_penalty = options.presence_penalty = 0;
    for (const auto& field : sampling_numbers) {
        const bool ignore_null = native || (input == SamplingInput::defaults &&
                                            field.member == &DecoderOptions::repetition_penalty);
        const auto* value = request_field(object, field.key, ignore_null);
        if (value == nullptr)
            continue;
        const auto number = field.read_wide ? sampling_number(*value) : value->number();
        if (!number || !std::isfinite(*number) || *number < field.minimum ||
            *number > field.maximum || (field.exclusive_minimum && *number == field.minimum)) {
            bad_request(field.error);
        }
        options.*field.member = *number;
    }
    if (const auto* value = request_field(object, "top_k", native)) {
        set_top_k(*value, options, vocab_size);
    }
    const auto* const seed_key = native ? "sampling_seed" : "seed";
    if (const auto* value = request_field(object, seed_key, true)) {
        options.seed = value->signed_integer();
        if (const auto positive = value->unsigned_integer();
            positive && *positive <= std::numeric_limits<std::int64_t>::max()) {
            options.seed = static_cast<std::int64_t>(*positive);
        }
        if (!options.seed) {
            bad_request(native ? "sampling_seed must be a signed 64-bit integer"
                               : "seed must be a signed 64-bit integer");
        }
    }
}

const json::Value& response_schema(const json::Value& value) {
    const auto* format = value.ordered_object();
    const auto* type = (format != nullptr) ? json::get(*format, "type") : nullptr;
    if ((type == nullptr) || type->string() != "json_schema") {
        bad_request("Unsupported response_format: expected type json_schema");
    }
    const auto* config = json::get(*format, "json_schema");
    const auto* descriptor = (config != nullptr) ? config->ordered_object() : nullptr;
    if ((descriptor == nullptr) || format->size() != 2) {
        bad_request("Expected response_format.json_schema object");
    }
    for (const auto& [key, field] : *descriptor) {
        if (key == "schema") {
            continue;
        }
        if (key == "strict" && field.boolean() == true) {
            continue;
        }
        if (key == "name" && field.string() && !field.string()->empty() &&
            field.string()->size() <= 64) {
            continue;
        }
        if (key == "description" && field.string() && field.string()->size() <= 256) {
            continue;
        }
        bad_request("Unsupported JSON Schema response format descriptor");
    }
    const auto* schema = json::get(*descriptor, "schema");
    if (schema == nullptr) {
        bad_request("Expected response_format.json_schema.schema");
    }
    return *schema;
}

ModelConstraint compile_constraint(const json::Object& object, const Tokenizer& tokenizer,
                                   const DecoderOptions& options) {
    const auto* regex = json::get(object, "regex");
    const auto* ebnf = json::get(object, "ebnf");
    const auto* schema = json::get(object, "response_format");
    if ((schema != nullptr) && ((regex != nullptr) || (ebnf != nullptr))) {
        bad_request("Use one of response_format, regex and ebnf");
    }
    if ((regex != nullptr) && (ebnf != nullptr)) {
        bad_request("Use one of regex and ebnf");
    }
    const auto* value = (regex != nullptr) ? regex : ebnf;
    if ((value == nullptr) && (schema == nullptr)) {
        return {};
    }
    const auto source = (value != nullptr) ? value->string() : std::nullopt;
    if ((value != nullptr) && !source) {
        bad_request((regex != nullptr) ? "regex must be a string" : "ebnf must be a string");
    }
    if (read_bool(object, "ignore_eos") || (json::get(object, "stop_token_ids") != nullptr)) {
        if (schema != nullptr) {
            bad_request("JSON Schema requires model EOS stops without stop_token_ids overrides");
        }
        bad_request((regex != nullptr)
                        ? "regex requires model EOS stops without stop_token_ids overrides"
                        : "ebnf requires model EOS stops without stop_token_ids overrides");
    }
    auto kind = SGLANG_MODEL_EBNF;
    if (schema != nullptr) {
        kind = SGLANG_MODEL_JSON_SCHEMA;
    } else if (regex != nullptr) {
        kind = SGLANG_MODEL_REGEX;
    }
    const auto schema_json =
        schema != nullptr ? model_json(response_schema(*schema)) : std::string{};
    auto constraint = tokenizer.compile_constraint(kind, source.value_or(schema_json));
    if (options.max_new_tokens < tokenizer.minimum_tokens(constraint)) {
        const std::string message(tokenizer.budget_error(constraint));
        bad_request(message.c_str());
    }
    return constraint;
}

int openai_logprob_count(const json::Object& object, bool chat) {
    const auto* enabled = json::get(object, "logprobs");
    const auto* count = chat ? json::get(object, "top_logprobs") : enabled;
    const auto top = logprob_width(count);
    if (!top) {
        bad_request(chat ? "Expected integer top_logprobs in [0, 20]"
                         : "Expected integer logprobs in [0, 20]");
    }
    if (chat) {
        return read_bool(object, "logprobs") ? *top : -1;
    }
    return enabled != nullptr && !enabled->is_null() ? *top : -1;
}

TextRequest text_options(const json::Object& object, const CompletionTokenizer& tokenizer,
                         bool chat) {
    TextRequest request;
    request.chat = chat;
    const auto* choices = json::get(object, "n");
    const auto count = (choices != nullptr) ? choices->unsigned_integer().value_or(0) : 1;
    if (count < 1 || count > 4)
        bad_request("Expected n between 1 and 4");
    request.choices = count;
    request.stream = read_bool(object, "stream");
    request.data_parallel_rank = parse_data_parallel_rank(object);
    request.return_token_ids = read_bool(object, "return_token_ids");
    request.options.temperature = 1.0;
    if (chat) {
        request.options = tokenizer.chat_sampling_defaults();
    }
    const auto* budget = json::get(object, "max_tokens");
    request.options.incremental_kv = chat && ((budget == nullptr) || budget->is_null());
    if (!request.options.incremental_kv) {
        request.options.max_new_tokens =
            (budget != nullptr) ? text_budget(*budget, tokenizer.get().context_limit()) : 16;
    } else {
        request.options.max_new_tokens = 0;
    }
    if (const auto* minimum = json::get(object, "min_tokens")) {
        request.options.min_new_tokens = text_budget(*minimum, tokenizer.get().context_limit(),
                                                     "Expected a nonnegative integer min_tokens");
    }
    if (const auto* value = json::get(object, "stream_options")) {
        const auto* options = value->object();
        if (!request.stream || (options == nullptr) || options->size() != 1 ||
            !json::get_boolean(*options, "include_usage").has_value()) {
            bad_request("Expected stream_options.include_usage for a stream");
        }
        request.include_usage = read_bool(*options, "include_usage");
    }
    set_stops(object, request.options, tokenizer.get());
    request.stop_text = stop_text(object);
    set_sampling(object, request.options, tokenizer.get().vocab_size(),
                 chat ? SamplingInput::defaults : SamplingInput::text);
    set_logit_bias(object, request.options, tokenizer.get().vocab_size());
    set_cache_salt(object, request.options);
    request.options.generated_top_logprobs = openai_logprob_count(object, chat);
    if (request.options.generated_top_logprobs >= 0 && request.options.samples()) {
        bad_request("Generated logprobs require greedy sampling");
    }
    return request;
}

void finish_options(TextRequest& request, const json::Object& object,
                    const CompletionTokenizer& tokenizer) {
    if (request.options.incremental_kv) {
        const auto chat_token_limit = tokenizer.get().context_limit() - 2;
        const auto chat_prompt_limit = tokenizer.get().context_limit() - 6;
        if (request.prompt.size() >= chat_prompt_limit) {
            bad_request("Prompt must fit within the " +
                        std::to_string(tokenizer.get().context_limit()) + "-token context");
        }
        request.options.max_new_tokens = static_cast<int>(chat_token_limit - request.prompt.size());
    }
    validate_minimum(request.options, "min_tokens must not exceed the output token budget");
    request.model_constraint = compile_constraint(object, tokenizer.get(), request.options);
    if (request.options.generated_top_logprobs >= 0 && request.model_constraint) {
        bad_request("Generated logprobs do not support response constraints");
    }
    if (request.model_constraint && !request.stop_text.empty()) {
        bad_request("Text stops cannot be combined with a response constraint");
    }
}

void validate_prompt(std::string_view prompt, const Tokenizer& tokenizer) {
    const auto limit = prompt_byte_limit(tokenizer);
    if (prompt.empty() || prompt.size() > limit) {
        bad_request("Expected a nonempty prompt string of up to " + std::to_string(limit) +
                    " bytes");
    }
}

void encode_prompt(
    std::vector<int>& output, int max_new_tokens, std::string_view prompt,
    const CompletionTokenizer& tokenizer, std::span<const std::size_t> boundaries,
    std::span<const SglangModelLiteralV1> literals = std::span<const SglangModelLiteralV1>{}) {
    try {
        const auto& model = tokenizer.get();
        const auto limit = model.context_limit() - max_new_tokens;
        model.append_encoded(output, prompt, limit, boundaries, literals);
    } catch (const std::length_error&) {
        bad_request(prompt_budget(tokenizer.get().context_limit()));
    }
}

int prompt_retention_end(const Tokenizer& model, std::string_view prompt,
                         std::span<const int> tokens, std::size_t boundary) {
    if (boundary == 0 || boundary >= prompt.size() || tokens.empty())
        return 0;
    const auto opener = prompt.substr(boundary);
    std::vector<int> opening_tokens;
    try {
        model.append_encoded(opening_tokens, opener, tokens.size(), {});
    } catch (const std::length_error&) {
        return 0;
    }
    if (opening_tokens.empty() || opening_tokens.size() >= tokens.size() ||
        !std::ranges::equal(tokens.last(opening_tokens.size()), opening_tokens)) {
        return 0;
    }
    const auto first = opening_tokens.front();
    const auto marker = model.piece(first, false);
    if (marker.empty() || !opener.starts_with(marker))
        return 0;
    if (!model.piece(first, true).empty() &&
        !(is_deepseek_v41(model) && marker == "<｜Assistant｜>")) {
        return 0;
    }
    return static_cast<int>(tokens.size() - opening_tokens.size());
}

std::vector<int> token_prompt(const Tokenizer& tokenizer, const json::Value& input,
                              int max_new_tokens, const char* shape_error,
                              const std::string& token_error, bool allow_empty = false) {
    const auto* tokens = input.array();
    if ((tokens == nullptr) || (tokens->empty() && !allow_empty)) {
        bad_request(shape_error);
    }
    if (tokens->size() > tokenizer.context_limit() - max_new_tokens) {
        bad_request(prompt_budget(tokenizer.context_limit()));
    }
    std::vector<int> prompt;
    prompt.reserve(tokens->size());
    for (const auto& value : *tokens) {
        const auto token = value.unsigned_integer();
        if (!token || *token >= tokenizer.vocab_size()) {
            bad_request(token_error);
        }
        prompt.push_back(static_cast<int>(*token));
    }
    return prompt;
}

std::vector<int> completion_prompt(const json::Value& input, bool text, int max_new_tokens,
                                   const CompletionTokenizer& tokenizer) {
    if (!text) {
        return token_prompt(
            tokenizer.get(), input, max_new_tokens, "Expected a nonempty array of prompt token IDs",
            "Prompt token IDs must be integers in " + token_range(tokenizer.get().vocab_size()));
    }
    const auto prompt = input.string().value_or("");
    validate_prompt(prompt, tokenizer.get());
    std::vector<int> ids;
    encode_prompt(ids, max_new_tokens, prompt, tokenizer, {});
    return ids;
}

bool is_text_option(std::string_view key) {
    return key == "model" || key == "max_tokens" || key == "min_tokens" || key == "stream" ||
           key == "stream_options" || key == "ignore_eos" || key == "stop_token_ids" ||
           key == "stop" || key == "return_token_ids" || key == "logprobs" || key == "seed" ||
           key == "logit_bias" || key == "ebnf" || key == "regex" || key == "response_format" ||
           key == "cache_salt" || is_sampling_option(key);
}

void parse_completion_batch(const json::Array& list, bool echo, TextCompletionRequest& completion,
                            const CompletionTokenizer& tokenizer) {
    const auto& request = completion.request;
    if (request.choices > 1)
        bad_request("Multiple choices require a single completion prompt");
    if (list.size() > decoder_batch_max_lanes) {
        bad_request("Expected 1 to 32 completion batch items");
    }
    const int budget = request.options.max_new_tokens;
    if (list.size() * budget > tokenizer.get().context_limit()) {
        bad_request("Batch output budgets must total at most " +
                    std::to_string(tokenizer.get().context_limit()) + " tokens");
    }
    const bool text = list.front().string().has_value();
    completion.batch.reserve(list.size());
    for (const auto& item : list) {
        if (text ? !item.string() : (item.array() == nullptr)) {
            bad_request("Expected a homogeneous list of text prompts or token ID arrays");
        }
        auto& prompt = completion.batch.emplace_back();
        prompt.prompt = completion_prompt(item, text, budget, tokenizer);
        if (echo) {
            completion.batch_echoes.push_back(
                completion_echo(item, prompt.prompt, tokenizer.get()));
        }
    }
}

TextCompletionRequest parse_text(const json::Object& object, const CompletionTokenizer& tokenizer) {
    for (const auto& [key, value] : object) {
        if (key != "prompt" && key != "n" && key != "echo" && !is_text_option(key) &&
            !(key == "data_parallel_rank" && is_deepseek_v41(tokenizer.get()))) {
            throw std::invalid_argument("Unsupported text completion option: " + key);
        }
    }
    const auto model = tokenizer.get().model_name();
    if (json::get_string(object, "model") != model) {
        const auto expected = "Expected model " + std::string(model);
        const auto message =
            json::get_string(object, "prompt") ? expected + " for a string prompt" : expected;
        bad_request(message.c_str());
    }
    const auto* prompt = json::get(object, "prompt");
    const auto* list = (prompt != nullptr) ? prompt->array() : nullptr;
    if ((prompt == nullptr) || (!prompt->string() && ((list == nullptr) || list->empty()))) {
        bad_request("Expected a nonempty prompt string or array");
    }
    TextCompletionRequest completion;
    auto& request = completion.request;
    request = text_options(object, tokenizer, false);
    const bool echo = read_bool(object, "echo");
    request.options.score_prompt = echo && request.options.generated_top_logprobs > 0;
    const bool batch =
        (list != nullptr) && (list->front().string() || (list->front().array() != nullptr));
    if (batch) {
        parse_completion_batch(*list, echo, completion, tokenizer);
    } else {
        request.prompt =
            completion_prompt(*prompt, list == nullptr, request.options.max_new_tokens, tokenizer);
        if (echo)
            request.echo = completion_echo(*prompt, request.prompt, tokenizer.get());
    }
    finish_options(request, object, tokenizer);
    for (auto& item : completion.batch) {
        item.options = request.options;
        item.model_constraint = request.model_constraint;
        item.data_parallel_rank = request.data_parallel_rank;
    }
    return completion;
}

json::Object chat_text_options(const json::OrderedObject& chat, bool media,
                               const CompletionTokenizer& tokenizer) {
    json::Object options;
    for (const auto& [key, value] : chat) {
        if (key == "stream_options" && (value.ordered_object() != nullptr)) {
            const auto& fields = *value.ordered_object();
            options.emplace(key, json::Object(fields.begin(), fields.end()));
        } else if ((key == "temperature" || key == "top_p" || key == "top_k" || key == "min_p" ||
                    key == "seed") &&
                   value.is_null()) {
            continue;
        } else if (is_text_option(key) || key == "top_logprobs" || key == "n" ||
                   (key == "data_parallel_rank" && is_deepseek_v41(tokenizer.get()))) {
            options.emplace(key, value);
        } else if (key == "max_completion_tokens") {
            if (!value.is_null()) {
                options.insert_or_assign("max_tokens", value);
            }
        } else if (media && key == "add_special_tokens") {
            if (value.boolean() != false) {
                bad_request("Decoded media chat requires add_special_tokens=false");
            }
        } else if (key != "messages" && key != "tools" && key != "tool_choice" &&
                   key != "add_generation_prompt" && key != "separate_reasoning" &&
                   key != "stream_reasoning" && key != "parallel_tool_calls" &&
                   !tokenizer.chat_template().is_option(key)) {
            throw std::invalid_argument("Unsupported chat completion option: " + key);
        }
    }
    if (json::get_string(options, "model") != tokenizer.get().model_name()) {
        const auto message =
            "Expected model " + std::string(tokenizer.get().model_name()) + " for a chat request";
        bad_request(message.c_str());
    }
    return options;
}

}

CompletionTokenizer::CompletionTokenizer(SglangCapabilityV1 model)
    : tokenizer_(model), chat_template_(tokenizer_) {
}

CompletionTokenizer::~CompletionTokenizer() = default;

const Tokenizer& CompletionTokenizer::get() const noexcept {
    return tokenizer_;
}

const ChatTemplate& CompletionTokenizer::chat_template() const noexcept {
    return chat_template_;
}

ChatParsers CompletionTokenizer::chat_parsers() const noexcept {
    return {
        tokenizer_.profile().reasoning_enabled != 0,
        tokenizer_.profile().tool_calls_enabled != 0,
    };
}

const DecoderOptions& CompletionTokenizer::chat_sampling_defaults() const {
    std::call_once(sampling_loaded_, [this] {
        auto defaults = std::make_unique<DecoderOptions>();
        defaults->temperature = 1.0;
        const auto source = tokenizer_.profile().use_model_sampling_defaults != 0
                                ? tokenizer_.generation_config()
                                : std::string{};
        if (source.empty()) {
            sampling_defaults_ = std::move(defaults);
            return;
        }
        const auto config = json::parse(source);
        const auto* object = config.object();
        if (!object) {
            throw std::runtime_error("Expected a checkpoint generation config object");
        }
        set_sampling(*object, *defaults, tokenizer_.vocab_size());
        defaults->seed.reset();
        sampling_defaults_ = std::move(defaults);
    });
    return *sampling_defaults_;
}

TextCompletionRequest parse_text_request(const json::Object& body,
                                         const CompletionTokenizer& tokenizer) {
    return parse_text(body, tokenizer);
}

std::optional<int> logprob_width(const json::Value* value) {
    if (value == nullptr || value->is_null())
        return 0;
    const auto width = value->unsigned_integer();
    if (!width || *width > decoder_max_generated_top_logprobs)
        return std::nullopt;
    return static_cast<int>(*width);
}

namespace {

void set_cache_salt_value(const json::Value& value, DecoderOptions& options) {
    const auto salt = value.string();
    if (!salt || salt->size() > decoder_prefix_max_salt_bytes) {
        bad_request("Expected a cache_salt string of up to 256 bytes");
    }
    options.prefix_cache_salt = *salt;
}

BatchPrompt generate_options(const json::Value* params, const CompletionTokenizer& tokenizer) {
    BatchPrompt request;
    auto& options = request.options;
    options.max_new_tokens = 128;
    options.temperature = 1.0;
    const auto* object = params != nullptr ? params->object() : nullptr;
    if (object == nullptr && params != nullptr && !params->is_null()) {
        bad_request("Expected one sampling_params object");
    }
    const json::Object empty;
    const auto& sampling = object != nullptr ? *object : empty;
    for (const auto& [key, parameter] : sampling) {
        if (key == "max_new_tokens") {
            options.max_new_tokens =
                text_budget(parameter, tokenizer.get().context_limit(),
                            "Expected a finite nonnegative integer sampling_params.max_new_tokens");
        } else if (key == "min_new_tokens") {
            if (!parameter.is_null()) {
                options.min_new_tokens =
                    text_budget(parameter, tokenizer.get().context_limit(),
                                "Expected a nonnegative integer sampling_params.min_new_tokens");
            }
        } else if (key != "n" && key != "stop" && key != "sampling_seed" && key != "ignore_eos" &&
                   key != "stop_token_ids" && key != "logit_bias" && key != "regex" &&
                   key != "json_schema" && key != "ebnf" && key != "no_stop_trim" &&
                   key != "skip_special_tokens" && !is_sampling_option(key)) {
            throw std::invalid_argument("Unsupported /generate sampling parameter: " + key);
        }
    }
    validate_minimum(options, "sampling_params.min_new_tokens must not exceed max_new_tokens");
    set_sampling(sampling, options, tokenizer.get().vocab_size(), SamplingInput::native);
    set_logit_bias(sampling, options, tokenizer.get().vocab_size());
    set_stops(sampling, options, tokenizer.get(), true);
    request.model_constraint = generate_constraint(sampling, tokenizer.get(), options);
    request.no_stop_trim = read_bool(sampling, "no_stop_trim", false, true);
    request.skip_special_tokens = read_bool(sampling, "skip_special_tokens", true, true);
    return request;
}

std::shared_ptr<const NativeTextStops> generate_stops(const json::Value* params,
                                                      const CompletionTokenizer& tokenizer) {
    const auto* object = (params != nullptr) ? params->object() : nullptr;
    if (object != nullptr) {
        const auto stops = stop_text(*object, true);
        if (!stops.empty()) {
            return std::make_shared<NativeTextStops>(
                NativeTextStops{&tokenizer.get(), TextStops(stops)});
        }
    }
    return nullptr;
}

BatchPrompt generate_prompt(const json::Value& input, bool text, BatchPrompt request,
                            const CompletionTokenizer& tokenizer,
                            std::shared_ptr<const NativeTextStops> stops,
                            const std::vector<int>* history) {
    request.text_stops = std::move(stops);
    const auto history_size = (history != nullptr) ? history->size() : 0;
    if (history_size + request.options.max_new_tokens > tokenizer.get().context_limit()) {
        bad_request(prompt_budget(tokenizer.get().context_limit()));
    }
    const int occupied = request.options.max_new_tokens + static_cast<int>(history_size);
    if (text) {
        const auto prompt = input.string();
        const auto limit = prompt_byte_limit(tokenizer.get());
        if (!prompt || (prompt->empty() && (history == nullptr)) || prompt->size() > limit) {
            bad_request("Expected one nonempty text string of up to " + std::to_string(limit) +
                        " bytes");
        }
        if (!prompt->empty()) {
            encode_prompt(request.prompt, occupied, *prompt, tokenizer, {});
        }
    } else {
        request.prompt = token_prompt(
            tokenizer.get(), input, occupied, "Expected one nonempty flat array of input_ids",
            "input_ids must contain integers in " + token_range(tokenizer.get().vocab_size()),
            history != nullptr);
    }
    if (history != nullptr) {
        request.prompt.insert(request.prompt.begin(), history->begin(), history->end());
        if (request.prompt.empty()) {
            bad_request("A session request must contain input tokens after restoring history.");
        }
    }
    return request;
}

const json::Value* generate_logprob_field(const GenerateInput& input, std::string_view key,
                                          std::size_t index) {
    const auto* value = json::get(input.fields, key);
    if (const auto* list = (value != nullptr) ? value->array() : nullptr) {
        if (!input.batch || list->size() != input.count) {
            throw std::invalid_argument("Expected one " + std::string(key) + " per batch item");
        }
        return &(*list)[index];
    }
    return value;
}

void generate_logprob_options(const GenerateInput& input, std::size_t index, BatchPrompt& item) {
    const auto* enabled = generate_logprob_field(input, "return_logprob", index);
    const auto* start = generate_logprob_field(input, "logprob_start_len", index);
    const auto* top = generate_logprob_field(input, "top_logprobs_num", index);
    const auto* text = json::get(input.fields, "return_text_in_logprobs");
    if ((enabled != nullptr) && !enabled->is_null() && !enabled->boolean()) {
        bad_request("Expected boolean return_logprob");
    }
    const auto count = logprob_width(top);
    if (!count) {
        bad_request("Expected integer top_logprobs_num in [0, 20]");
    }
    if ((text != nullptr) && !text->is_null() && !text->boolean()) {
        bad_request("Expected boolean return_text_in_logprobs");
    }
    if ((enabled != nullptr) && enabled->boolean() == true) {
        if ((start != nullptr) && !start->is_null() && start->signed_integer() != -1) {
            const auto offset = start->unsigned_integer();
            if (!offset || *offset > item.prompt.size())
                bad_request("Invalid logprob_start_len");
            item.options.score_prompt = *offset < item.prompt.size();
            item.options.prompt_logprob_start = static_cast<int>(*offset);
        }
        if (item.model_constraint) {
            bad_request("Generated logprobs do not support response constraints");
        }
        if (item.options.samples()) {
            bad_request("return_logprob requires greedy sampling");
        }
        item.options.generated_top_logprobs = *count;
        item.return_text_in_logprobs = (text != nullptr) && text->boolean() == true;
    }
}

}

std::vector<BatchPrompt> parse_generate_prompts(const GenerateInput& input,
                                                const CompletionTokenizer& tokenizer,
                                                const std::vector<int>* history) {
    const auto& prompt = *json::get(input.fields, input.text ? "text" : "input_ids");
    const auto* params = json::get(input.fields, "sampling_params");
    const auto* salt = json::get(input.fields, "cache_salt");
    const auto* session = json::get(input.fields, "session_params");
    const auto* session_params = session != nullptr ? session->object() : nullptr;
    const auto session_id =
        session_params != nullptr ? json::get_string(*session_params, "id") : std::nullopt;
    const auto* list = input.batch ? prompt.array() : nullptr;
    const auto* param_list = (params != nullptr) ? params->array() : nullptr;
    const auto* salt_list =
        input.indexed() ? generate_parameter_list(salt, input.count, true) : nullptr;
    const auto broadcast =
        (param_list != nullptr) ? BatchPrompt{} : generate_options(params, tokenizer);
    const auto broadcast_stops =
        (param_list != nullptr) ? nullptr : generate_stops(params, tokenizer);
    std::vector<BatchPrompt> items;
    items.reserve(input.item_count());
    const int samples = static_cast<int>(input.samples);
    int remaining = tokenizer.get().profile().context_limit;
    for (std::size_t index = 0; index < input.count; ++index) {
        const auto* item_params = (param_list != nullptr) ? &(*param_list)[index] : nullptr;
        auto item = (item_params != nullptr) ? generate_options(item_params, tokenizer) : broadcast;
        item.data_parallel_rank = input.data_parallel_rank;
        if (session_id && is_deepseek_v41(tokenizer.get())) {
            item.session_id = *session_id;
        }
        auto& options = item.options;
        const auto* item_salt = (salt_list != nullptr) ? &(*salt_list)[index] : salt;
        if ((item_salt != nullptr) && !item_salt->is_null()) {
            set_cache_salt_value(*item_salt, options);
        }
        if (options.max_new_tokens > remaining / samples) {
            bad_request("Batch output budgets must total at most " +
                        std::to_string(tokenizer.get().context_limit()) + " tokens");
        }
        remaining -= options.max_new_tokens * samples;
        auto stops =
            (item_params != nullptr) ? generate_stops(item_params, tokenizer) : broadcast_stops;
        const auto& item_prompt = (list != nullptr) ? (*list)[index] : prompt;
        items.push_back(generate_prompt(item_prompt, input.text, std::move(item), tokenizer,
                                        std::move(stops), history));
        generate_logprob_options(input, index, items.back());
        items.insert(items.end(), input.samples - 1, items.back());
    }
    return items;
}

void set_cache_salt(const json::Object& object, DecoderOptions& options) {
    if (const auto* salt = json::get(object, "cache_salt")) {
        set_cache_salt_value(*salt, options);
    }
}

TextRequest parse_chat_request(const json::OrderedObject& chat,
                               const CompletionTokenizer& tokenizer, bool media_enabled,
                               ChatProtocol protocol) {
    auto media = parse_chat_media(chat, media_enabled, tokenizer.get());
    const auto& renderer = tokenizer.chat_template();
    const auto normalized = renderer.normalize(media ? media->chat : chat);
    const auto options = chat_text_options(normalized, media.has_value(), tokenizer);
    auto request = text_options(options, tokenizer, true);
    const auto tools = renderer.select_tools(normalized);
    if (request.choices > 1 && (media || !tools.tools.empty())) {
        bad_request("Multiple chat choices support text without tools");
    }
    const auto input =
        protocol == ChatProtocol::completions && tools.tools.empty() &&
                (!media || is_deepseek_v41(tokenizer.get()))
            ? renderer.text_chat_input(normalized, request.options.generated_top_logprobs >= 0)
            : ChatInput::http;
    std::vector<std::size_t> boundaries;
    std::vector<SglangModelLiteralV1> literals;
    std::size_t retention_boundary = 0;
    const auto prompt = renderer.render(normalized, input, &tools, &boundaries,
                                        media ? nullptr : &retention_boundary, &literals);
    validate_prompt(prompt, tokenizer.get());
    encode_prompt(request.prompt, request.options.max_new_tokens, prompt, tokenizer, boundaries,
                  literals);
    request.options.prompt_retention_end =
        prompt_retention_end(tokenizer.get(), prompt, request.prompt, retention_boundary);
    if (media) {
        auto& prepared = request.media.emplace();
        prepared.template_ids = std::move(request.prompt);
        try {
            request.prompt = expand_chat_media(prepared, media->parts, tokenizer.get());
        } catch (const std::length_error& error) {
            throw HttpError("400 Bad Request", error.what());
        }
        if (request.prompt.size() >
            tokenizer.get().context_limit() - request.options.max_new_tokens) {
            bad_request("Expanded prompt and output budget must fit the " +
                        std::to_string(tokenizer.get().context_limit()) + "-token context");
        }
    } else if (is_deepseek_v41(tokenizer.get()) &&
               std::ranges::contains(request.prompt, deepseek_v41::image_token_id)) {
        bad_request("Image placeholders require inline image inputs");
    }
    finish_options(request, options, tokenizer);
    const auto eos = tokenizer.get().profile().eos_tokens;
    const auto model_eos = std::span(eos.data, eos.size);
    const auto& stops = request.options.additional_stop_token_ids;
    const bool eos_stops =
        stops.size() == model_eos.size() &&
        std::ranges::all_of(model_eos, [&](int id) { return stops.contains(id); }) &&
        (!request.options.stop_token_id ||
         std::ranges::find(model_eos, *request.options.stop_token_id) != model_eos.end());
    auto tool_constraint = renderer.prepare_output(
        normalized, prompt, tools, request.media.has_value(), request.model_constraint != nullptr,
        eos_stops, !request.stop_text.empty(), request.chat_output);
    if (input != ChatInput::http) {
        request.replayable_reasoning =
            input == ChatInput::openai && request.chat_output.prompt_has_open_think;
        request.chat_output.separate_reasoning = request.replayable_reasoning;
    }
    if (tool_constraint) {
        request.model_constraint = std::move(tool_constraint);
    }
    if (request.options.generated_top_logprobs >= 0 && request.chat_output.enabled()) {
        bad_request("Generated logprobs do not support chat reasoning or tool output parsers");
    }
    return request;
}

TextRequest parse_chat_request(std::string_view body, const CompletionTokenizer& tokenizer,
                               bool media_enabled) {
    json::Value parsed;
    try {
        parsed = json::parse(body, json::ordered);
    } catch (const json::ParseError&) {
        throw HttpError("400 Bad Request", "Invalid JSON request body");
    }
    if (parsed.ordered_object() == nullptr) {
        throw HttpError("400 Bad Request", "Expected a JSON object for a chat request");
    }
    return parse_chat_request(*parsed.ordered_object(), tokenizer, media_enabled);
}
}
