#include "sglang/server/model_client.h"
#include "sglang/server/json_options.h"
#include "sglang/server/native_generate.h"
#include "sglang/server/http.h"
#include "sglang/server/ollama_generate.h"
#include "sglang/server/text_completion.h"
#include "sglang/server/text_stop.h"
#include "sglang/utf8.h"

#include <algorithm>
#include <iostream>
#include <iterator>
#include <limits>
#include <random>
#include <set>

namespace sglang::server {
namespace {

void validate_generate_fields(const json::Object& object) {
    for (const auto& [key, value] : object) {
        if (key == "text" || key == "input_ids" || key == "sampling_params" || key == "stream" ||
            key == "cache_salt" || key == "rid" || key == "session_params" ||
            key == "return_logprob" || key == "logprob_start_len" || key == "top_logprobs_num" ||
            key == "return_text_in_logprobs" || key == "data_parallel_rank") {
            continue;
        }
        if ((key == "return_routed_experts" && (value.is_null() || value.boolean() == false)) ||
            ((key == "lora_path" || key == "token_ids_logprob") && value.is_null())) {
            continue;
        }
        throw std::invalid_argument("Unsupported /generate field: " + key);
    }
}

std::string_view finish_type(const DecoderResult& result, const BatchPrompt& request) {
    return completion_reason(request.options, result, result.matched_text_stop.has_value(), true,
                             request.model_constraint != nullptr);
}

void append_logprob(std::string& output, int id, std::optional<float> value,
                    const Tokenizer* tokenizer) {
    output += '[';
    if (value) {
        append_score(output, *value);
    } else {
        output += "null";
    }
    output += ',' + std::to_string(id) + ',';
    if (tokenizer != nullptr) {
        json::append_quoted(output, repair_utf8(tokenizer->piece(id, false)));
    } else {
        output += "null";
    }
    output += ']';
}

void append_score_rows(std::string& output, const DecoderPromptLogprobs& scores,
                       const Tokenizer* tokenizer, bool top,
                       std::optional<int> first = std::nullopt) {
    output += '[';
    if (first) {
        if (top) {
            output += "null";
        } else {
            append_logprob(output, *first, std::nullopt, tokenizer);
        }
    }
    for (std::size_t index = 0; index < scores.size(); ++index) {
        if (first || (index != 0U))
            output += ',';
        const auto& row = *scores[index];
        if (top) {
            output += '[';
            for (std::size_t rank = 0; rank < row.alternatives.size(); ++rank) {
                if (rank != 0U)
                    output += ',';
                const auto& score = row.alternatives[rank];
                append_logprob(output, score.token_id, score.value, tokenizer);
            }
            output += ']';
        } else {
            append_logprob(output, row.selected.token_id, row.selected.value, tokenizer);
        }
    }
    output += ']';
}

void append_logprobs(std::string& output, const BatchPrompt& request, const Tokenizer& tokenizer,
                     const DecoderResult& result) {
    const auto& scores = result.generated_logprobs;
    check_generated_scores(result);
    const auto* pieces = request.return_text_in_logprobs ? &tokenizer : nullptr;
    const DecoderPromptLogprobs empty;
    const auto& prompt = result.prompt_logprobs ? *result.prompt_logprobs : empty;
    const auto first = result.prompt_logprobs
                           ? std::optional{request.prompt[request.options.prompt_logprob_start]}
                           : std::nullopt;
    output += R"(,"input_token_logprobs":)";
    append_score_rows(output, prompt, pieces, false, first);
    output += R"(,"output_token_logprobs":)";
    append_score_rows(output, scores, pieces, false);
    output += R"(,"output_token_logprobs_length":)" + std::to_string(scores.size());
    if (request.options.generated_top_logprobs > 0) {
        output += R"(,"input_top_logprobs":)";
        append_score_rows(output, prompt, pieces, true, first);
        output += R"(,"output_top_logprobs":)";
        append_score_rows(output, scores, pieces, true);
    }
}

class GenerateResponse {
  public:
    GenerateResponse(const BatchPrompt& request, const Tokenizer& tokenizer)
        : request_(&request), tokenizer_(&tokenizer) {
        if (request_->text_stops) {
            stop_buffer_.emplace(request_->text_stops->stops);
        }
    }

    void token(int id);
    bool stream_token(EventStream& stream, int id);
    std::string finish(const DecoderResult& result);
    std::string frame(std::optional<std::size_t> index, const DecoderResult& result, bool terminal);
    std::string_view decoded_text(const DecoderResult& result, bool terminal);
    bool holds_stop_prefix() const {
        return stop_buffer_ && stop_buffer_->pending();
    }

  private:
    std::string body(const std::vector<int>& ids, const DecoderResult* result, bool terminal,
                     bool include_cached = true) const;

    const BatchPrompt* request_;
    const Tokenizer* tokenizer_;
    Utf8Stream utf8_;
    std::optional<TextStopBuffer> stop_buffer_;
    std::string text_;
    std::vector<int> streamed_ids_;
    std::size_t decoded_tokens_ = 0;
};

std::string GenerateResponse::body(const std::vector<int>& ids, const DecoderResult* result,
                                   bool terminal, bool include_cached) const {
    std::string output = R"({"text":)";
    json::append_quoted(output, text_);
    output += R"(,"output_ids":)";
    append_ids(output, ids.data(), ids.size());
    output += R"(,"meta_info":{"id":)";
    json::append_quoted(output, request_->request_id->value);
    output += R"(,"prompt_tokens":)" + std::to_string(request_->prompt.size());
    output += R"(,"completion_tokens":)" + std::to_string(ids.size());
    output += R"(,"finish_reason":)";
    if (terminal && result->finish_reason == DecoderFinishReason::aborted) {
        output +=
            request_->request_id->aborted_waiting()
                ? R"({"type":"abort","message":"Abort in waiting queue"})"
                : R"({"type":"abort","message":"Aborted","status_code":null,"err_type":null})";
    } else if (terminal) {
        const auto type = finish_type(*result, *request_);
        output += R"({"type":)";
        json::append_quoted(output, type);
        if (type == "stop") {
            output += R"(,"matched":)";
            if (result->matched_text_stop) {
                const auto& stops = request_->text_stops->stops.patterns;
                json::append_quoted(output, stops[*result->matched_text_stop].text);
            } else {
                output += std::to_string(ids.back());
            }
        } else {
            output += R"(,"length":)" + std::to_string(ids.size());
        }
        output += '}';
    } else {
        output += "null";
    }
    if ((result != nullptr) && include_cached) {
        output += R"(,"cached_tokens":)" + std::to_string(result->cached_prompt_tokens);
    }
    if (terminal && view(tokenizer_->profile().tool_call_parser) == "deepseek_v41") {
        output += R"(,"mtp_drafted_tokens":)" + std::to_string(result->mtp_drafted_tokens);
        output += R"(,"mtp_accepted_tokens":)" + std::to_string(result->mtp_accepted_tokens);
        output += R"(,"mtp_rounds":)" + std::to_string(result->mtp_rounds);
    }
    if ((result != nullptr) && request_->options.generated_top_logprobs >= 0) {
        append_logprobs(output, *request_, *tokenizer_, *result);
    }
    return output + "}}";
}

void GenerateResponse::token(int id) {
    if (request_->no_stop_trim || !request_->options.stops_at(id)) {
        text_ += utf8_.push(tokenizer_->piece(id, request_->skip_special_tokens));
    }
}

bool GenerateResponse::stream_token(EventStream& stream, int id) {
    token(id);
    if (request_->options.stops_at(id)) {
        return true;
    }
    streamed_ids_.push_back(id);
    return streamed_ids_.size() == static_cast<std::size_t>(request_->options.max_new_tokens) ||
           (stream.start() && stream.write(body(streamed_ids_, nullptr, false)));
}

std::string GenerateResponse::finish(const DecoderResult& result) {
    text_ += utf8_.finish();
    return body(result.output_token_ids, &result, true);
}

std::string_view GenerateResponse::decoded_text(const DecoderResult& result, bool terminal) {
    const auto& ids = result.output_token_ids;
    while (decoded_tokens_ < ids.size()) {
        const int id = ids[decoded_tokens_++];
        if (!stop_buffer_) {
            token(id);
        } else if (result.matched_text_stop || request_->no_stop_trim ||
                   !request_->options.stops_at(id)) {
            stop_buffer_->push(utf8_.push(tokenizer_->piece(id, request_->skip_special_tokens)));
        }
    }
    if (stop_buffer_) {
        if (terminal) {
            stop_buffer_->push(utf8_.finish());
        }
        text_ += stop_buffer_->take(terminal, result.matched_text_stop, request_->no_stop_trim);
    }
    if (terminal) {
        text_ += utf8_.finish();
    }
    return text_;
}

std::string GenerateResponse::frame(std::optional<std::size_t> index, const DecoderResult& result,
                                    bool terminal) {
    decoded_text(result, terminal);
    auto output = body(result.output_token_ids, &result, terminal, terminal || index.has_value());
    if (index) {
        output.pop_back();
        output += R"(,"index":)" + std::to_string(*index) + '}';
    }
    return output;
}

using RecordTurn = std::function<void(const DecoderResult&)>;

void complete_single(const Socket& connection, EventStream& stream, const BatchService& service,
                     int slot, const CompletionTokenizer& tokenizer, const BatchPrompt& request,
                     bool streaming, const RecordTurn& record) {
    GenerateResponse response(request, tokenizer.get());
    auto callbacks = completion_callbacks<DecoderCallbacks>(connection, stream, streaming);
    callbacks.on_token = [&](int token) {
        if (streaming) {
            return response.stream_token(stream, token);
        }
        response.token(token);
        return true;
    };
    callbacks.buffer_decode_output = streaming;
    const auto result = service.generate(slot, request.prompt, request.options, callbacks, {}, 0,
                                         request.request_id, request.model_constraint,
                                         make_native_text_stop(request.text_stops),
                                         request.data_parallel_rank, request.session_id);
    if (result.finish_reason == DecoderFinishReason::cancelled || disconnected(connection)) {
        return;
    }
    const auto output = response.finish(result);
    if (record) {
        record(result);
    }
    if (!streaming) {
        write_json(connection, "200 OK", output);
    } else if (stream.start() && stream.write(output)) {
        finish_completion_stream(stream);
    }
}

void write_batch(const Socket& connection, const Tokenizer& tokenizer,
                 const std::vector<BatchPrompt>& items, const std::vector<DecoderResult>& results) {
    std::string output = "[";
    for (std::size_t index = 0; index < items.size(); ++index) {
        if (disconnected(connection)) {
            return;
        }
        GenerateResponse response(items[index], tokenizer);
        if (index != 0) {
            output += ',';
        }
        output += response.frame(std::nullopt, results[index], true);
    }
    output += ']';
    write_json(connection, "200 OK", output);
}

void complete_batch(const Socket& connection, EventStream& stream, const BatchService& service,
                    int slot, const Tokenizer& tokenizer, const std::vector<BatchPrompt>& items,
                    bool indexed, bool streaming, const RecordTurn& record) {
    std::vector<GenerateResponse> responses;
    auto callbacks = streaming
                         ? completion_callbacks<BatchCallbacks>(connection, stream)
                         : BatchCallbacks{[&] { return disconnected(connection); }, {}, {}, {}};
    if (streaming) {
        responses.reserve(items.size());
        for (const auto& item : items)
            responses.emplace_back(item, tokenizer);
        callbacks.on_output = [&](std::size_t index, const DecoderResult& result, bool terminal) {
            const auto frame_index = indexed ? std::optional{index} : std::nullopt;
            const auto output = responses[index].frame(frame_index, result, terminal);
            if (terminal && record)
                record(result);
            return stream.write(output);
        };
        callbacks.buffer_decode_output = !indexed;
    }
    const auto results = service.generate_batch(slot, items, callbacks);
    if (!results)
        return;
    if (streaming) {
        finish_completion_stream(stream);
    } else if (indexed) {
        write_batch(connection, tokenizer, items, *results);
    } else if (!disconnected(connection)) {
        GenerateResponse response(items.front(), tokenizer);
        const auto output = response.frame(std::nullopt, results->front(), true);
        if (record)
            record(results->front());
        write_json(connection, "200 OK", output);
    }
}

void complete_aborted(const Socket& connection, const Tokenizer& tokenizer,
                      const GenerateInput& input, const std::vector<BatchPrompt>& items) {
    DecoderResult result;
    result.finish_reason = DecoderFinishReason::aborted;
    for (const auto& item : items) {
        item.request_id->finish_abort();
    }
    if (!input.stream && input.indexed()) {
        write_batch(connection, tokenizer, items, std::vector<DecoderResult>(items.size(), result));
        return;
    }
    EventStream stream(connection);
    for (std::size_t index = 0; index < items.size(); ++index) {
        GenerateResponse response(items[index], tokenizer);
        if (!input.stream) {
            write_json(connection, "200 OK", response.finish(result));
            return;
        }
        const auto output =
            response.frame(input.indexed() ? std::optional{index} : std::nullopt, result, true);
        if (!stream.start() || !stream.write(output)) {
            return;
        }
    }
    finish_completion_stream(stream);
}

void complete_generate(const Socket& connection, const BatchService& service,
                       std::optional<int> slot, const CompletionTokenizer& tokenizer,
                       const GenerateInput& input, std::vector<BatchPrompt>& items,
                       const std::vector<std::unique_ptr<BatchRequestId>>& ids,
                       const RecordTurn& record) {
    const bool scored = std::any_of(items.begin(), items.end(), [](const auto& item) {
        return item.options.generated_top_logprobs >= 0;
    });
    for (std::size_t index = 0; index < items.size(); ++index) {
        items[index].request_id = ids[index].get();
    }
    if (!slot) {
        complete_aborted(connection, tokenizer.get(), input, items);
        return;
    }
    EventStream stream(connection);
    try {
        if (!input.indexed() && !items.front().text_stops && !scored &&
            !items.front().options.constraint) {
            complete_single(connection, stream, service, *slot, tokenizer, items.front(),
                            input.stream, record);
        } else {
            complete_batch(connection, stream, service, *slot, tokenizer.get(), items,
                           input.indexed(), input.stream, record);
        }
    } catch (const std::exception& error) {
        completion_failure(stream, error, CompletionErrorFormat::native_generate);
    }
}

std::string ollama_chat_prompt(json::Array messages, const CompletionTokenizer& tokenizer) {
    for (const auto& item : messages) {
        const auto role = json::get(*item.ordered_object(), "role")->string();
        if (role == "root" || role == "developer") {
            throw std::invalid_argument("Unexpected message role.");
        }
    }
    return tokenizer.chat_template().render(
        {{"messages", std::move(messages)}, {"add_generation_prompt", true}},
        ChatInput::checkpoint_template);
}

std::vector<BatchPrompt> ollama_prompts(OllamaRequest& request,
                                        const CompletionTokenizer& tokenizer) {
    auto sampling = ollama_sampling(request.options);
    const bool bounded = !sampling.at("max_new_tokens").is_null();
    if (!bounded) {
        sampling.insert_or_assign("max_new_tokens", 0);
    }
    GenerateInput input;
    input.text = true;
    input.fields.emplace("text", std::move(request.prompt));
    input.fields.emplace("sampling_params", std::move(sampling));
    auto items = parse_generate_prompts(input, tokenizer);
    if (!bounded) {
        const auto available = tokenizer.get().context_limit() - items.front().prompt.size();
        items.front().options.max_new_tokens = static_cast<int>(available);
    }
    return items;
}

void complete_ollama(const Socket& connection, const BatchService& service, std::optional<int> slot,
                     const CompletionTokenizer& tokenizer, OllamaRequest& request,
                     BatchRequestId& id) {
    EventStream stream(connection, EventStream::Format::ndjson);
    if (disconnected(connection)) {
        return;
    }
    try {
        if (request.completion == OllamaCompletion::chat) {
            request.prompt = ollama_chat_prompt(std::move(request.messages), tokenizer);
        }
        if (request.stream && !stream.start()) {
            return;
        }
        if (!slot) {
            id.finish_abort();
            throw std::runtime_error("Request aborted in waiting queue");
        }
        const auto start = std::chrono::steady_clock::now();
        auto items = ollama_prompts(request, tokenizer);
        auto& item = items.front();
        item.request_id = &id;
        BatchCallbacks callbacks{[&] { return disconnected(connection); }, {}, {}, {}};
        std::optional<GenerateResponse> response;
        std::size_t emitted = 0;
        if (request.stream) {
            response.emplace(item, tokenizer.get());
            callbacks.on_output = [&](std::size_t, const DecoderResult& result, bool terminal) {
                if (result.finish_reason == DecoderFinishReason::aborted)
                    return false;
                if (terminal)
                    return stream.write(
                        ollama_frame(request.completion, "", true, tokenizer.get().model_name()));
                const auto text = response->decoded_text(result, false);
                if (response->holds_stop_prefix())
                    return true;
                const auto delta = text.substr(emitted);
                emitted = text.size();
                return stream.write(
                    ollama_frame(request.completion, delta, false, tokenizer.get().model_name()));
            };
        }
        const auto results = service.generate_batch(*slot, items, callbacks);
        if (!results)
            return;
        if (request.stream) {
            stream.end();
        } else {
            const auto& result = results->front();
            finish_type(result, item);
            response.emplace(item, tokenizer.get());
            const auto text = response->decoded_text(result, true);
            const auto elapsed = std::chrono::steady_clock::now() - start;
            const OllamaGenerateUsage usage{
                elapsed,
                item.prompt.size(),
                result.output_token_ids.size(),
            };
            write_json(
                connection, "200 OK",
                ollama_result(request.completion, text, usage, tokenizer.get().model_name()));
        }
    } catch (const std::exception& error) {
        std::cerr << "Ollama generation failed: " << error.what() << '\n';
        if (!stream.started() && !disconnected(connection)) {
            write_internal_server_error(connection);
        }
    }
}

std::vector<std::optional<std::string>> generate_ids(const GenerateInput& input) {
    std::vector<std::optional<std::string>> ids(input.item_count());
    const auto* rid = json::get(input.fields, "rid");
    if ((rid == nullptr) || rid->is_null()) {
        return ids;
    }
    if (const auto value = rid->string()) {
        for (std::size_t index = 0; index < ids.size(); ++index) {
            auto id = std::string(*value);
            if (input.indexed()) {
                id += '_' + std::to_string(index);
            }
            ids[index] = std::move(id);
        }
        return ids;
    }
    const auto* list = rid->array();
    if (!input.indexed() || (list == nullptr) || list->size() != input.count) {
        throw std::invalid_argument("Expected a rid string or one rid string per batch item");
    }
    for (std::size_t index = 0; index < input.count; ++index) {
        const auto value = (*list)[index].string();
        if (!value) {
            throw std::invalid_argument("Expected a rid string for every batch item");
        }
        ids[index] = std::string(*value);
    }
    return ids;
}

}

std::string NativeGenerate::random_id(std::random_device& random) {
    return random_request_id({}, random);
}

struct NativeGenerate::Registration {
    explicit Registration(NativeGenerate& owner) : owner(&owner) {
    }
    ~Registration() {
        const std::scoped_lock lock(owner->mutex_);
        for (const auto& item : items) {
            const auto found = owner->ids_.find(item->value);
            if (found != owner->ids_.end() && found->second == item.get()) {
                owner->ids_.erase(found);
            }
        }
    }

    Registration(const Registration&) = delete;
    Registration& operator=(const Registration&) = delete;
    Registration(Registration&&) = delete;
    Registration& operator=(Registration&&) = delete;

    NativeGenerate* owner;
    std::vector<std::unique_ptr<BatchRequestId>> items;
};

NativeGenerate::NativeGenerate(const BatchService& service, const CompletionTokenizer& tokenizer)
    : service_(&service), tokenizer_(&tokenizer) {
}

std::string NativeGenerate::next_generated_id() {
    std::string selected = "gen-" + std::to_string(next_id_++);
    while (ids_.contains(selected)) {
        selected = "gen-" + std::to_string(next_id_++);
    }
    return selected;
}

std::shared_ptr<NativeGenerate::Registration>
NativeGenerate::register_ids(const GenerateInput& input) {
    auto ids = generate_ids(input);
    auto registration = std::make_shared<Registration>(*this);
    registration->items.reserve(ids.size());
    const std::scoped_lock lock(mutex_);
    std::set<std::string, std::less<>> normalized;
    std::optional<std::random_device> random;
    if (input.samples > 1) {
        for (const auto& id : ids) {
            if (!id) {
                continue;
            }
            const auto known = ids_.find(*id);
            if ((known != ids_.end() && !known->second->finished()) ||
                !normalized.insert(*id).second) {
                throw std::invalid_argument("Duplicate request ID detected: " + *id);
            }
        }
        random.emplace();
    }
    for (auto& id : ids) {
        std::string selected;
        if (random) {
            selected = random_id(*random);
            while (ids_.contains(selected) || normalized.contains(selected)) {
                selected = random_id(*random);
            }
        } else if (id) {
            selected = std::move(*id);
        } else {
            selected = next_generated_id();
        }
        const auto known = ids_.find(selected);
        if (known != ids_.end() && !known->second->finished()) {
            throw std::invalid_argument("Duplicate request ID detected: " + selected);
        }
        auto& item =
            registration->items.emplace_back(std::make_unique<BatchRequestId>(std::move(selected)));
        ids_.insert_or_assign(item->value, item.get());
    }
    return registration;
}

QueuedGenerate NativeGenerate::prepare(std::string_view body) {
    auto input = parse_generate_input(body);
    if (input.data_parallel_rank >= 0 &&
        view(tokenizer_->get().profile().tool_call_parser) != "deepseek_v41") {
        throw std::invalid_argument("Unsupported /generate field: data_parallel_rank");
    }
    if (input.data_parallel_rank >= service_->config().dp_size) {
        throw HttpError("400 Bad Request", "data_parallel_rank must identify a configured rank");
    }
    auto session = bind_session(input);
    auto const registration = register_ids(input);
    return {
        [this, input = std::move(input), session = std::move(session),
         registration](const Socket& connection, std::optional<int> slot) {
            if (disconnected(connection)) {
                return;
            }
            const auto& ids = registration->items;
            auto turn = session ? begin_session(input, ids.front()->value, session) : nullptr;
            auto items =
                parse_generate_prompts(input, *tokenizer_, turn ? &turn->history : nullptr);
            RecordTurn record;
            if (turn && slot) {
                turn->reserve(items.front());
                record = [&](const DecoderResult& result) { turn->finish(result); };
            }
            complete_generate(connection, *service_, slot, *tokenizer_, input, items, ids, record);
        },
        [registration] {
            return std::all_of(registration->items.begin(), registration->items.end(),
                               [](const auto& item) { return item->aborted_waiting(); });
        },
    };
}

QueuedGenerate NativeGenerate::prepare_ollama(const Socket& connection, std::string_view body,
                                              bool json_body, OllamaCompletion completion,
                                              bool anthropic_errors) {
    const auto invalid_request = [&](std::string_view message) {
        constexpr std::string_view status = "400 Bad Request";
        if (anthropic_errors) {
            write_anthropic_error(connection, status, "invalid_request_error", message);
        } else {
            write_tokenization_error(connection, {status, "Bad Request", message});
        }
    };
    OllamaRequest request;
    try {
        if (!json_body) {
            throw std::invalid_argument("body: Input should be a valid dictionary");
        }
        request = parse_ollama_request(body, completion);
    } catch (const std::invalid_argument& error) {
        invalid_request(error.what());
        return {};
    } catch (const json::ParseError& error) {
        invalid_request(error.what());
        return {};
    }
    if (completion == OllamaCompletion::generate && request.prompt.empty()) {
        const auto result =
            ollama_result(completion, "", std::nullopt, tokenizer_->get().model_name());
        if (!request.stream) {
            write_json(connection, "200 OK", result);
        } else {
            EventStream stream(connection, EventStream::Format::ndjson);
            if (stream.start() && stream.write(result)) {
                stream.end();
            }
        }
        return {};
    }
    auto const registration = register_ids(GenerateInput{});
    return {
        [this, request = std::move(request), registration](const Socket& socket,
                                                           std::optional<int> slot) mutable {
            complete_ollama(socket, *service_, slot, *tokenizer_, request, *registration->items[0]);
        },
        [registration] { return registration->items[0]->aborted_waiting(); },
    };
}

void NativeGenerate::abort(const Socket& connection, std::string_view body) {
    json::Value input;
    try {
        input = json::parse(body);
    } catch (const json::ParseError&) {
        throw std::invalid_argument("Expected a JSON object for /abort_request");
    }
    const auto* object = input.object();
    if (object == nullptr) {
        throw std::invalid_argument("Expected a JSON object for /abort_request");
    }
    const auto* rid = json::get(*object, "rid");
    const auto* all = json::get(*object, "abort_all");
    const auto name = (rid != nullptr) ? rid->string() : std::nullopt;
    const auto abort_all = (all != nullptr) ? all->boolean() : std::optional<bool>(false);
    if (((rid != nullptr) && !rid->is_null() && !name) || !abort_all) {
        throw std::invalid_argument("Expected an optional rid string and an abort_all boolean");
    }
    bool changed = false;
    {
        const std::scoped_lock lock(mutex_);
        const auto prefix = name.value_or("");
        if (*abort_all) {
            for (const auto& [id, request] : ids_) {
                changed = request->abort() || changed;
            }
        } else if (!prefix.empty()) {
            const auto exact = ids_.find(prefix);
            if (exact != ids_.end() && exact->second->abort()) {
                changed = true;
                for (auto item = std::next(exact); item != ids_.end(); ++item) {
                    if (std::string_view(item->first).substr(0, prefix.size()) != prefix) {
                        break;
                    }
                    item->second->abort(true);
                }
            }
        }
    }
    if (changed) {
        service_->notify_abort();
    }
    write_json(connection, "200 OK", "");
}

static void validate_constraint_source(SglangModelConstraintKindV1 type, std::string_view source) {
    if (type != SGLANG_MODEL_JSON_SCHEMA) {
        return;
    }
    try {
        json::parse(source, json::ordered);
    } catch (const json::ParseError&) {
        throw std::invalid_argument("sampling_params.json_schema must contain valid JSON");
    }
}

ModelConstraint generate_constraint(const json::Object& sampling, const Tokenizer& tokenizer,
                                    const DecoderOptions& options) {
    std::string_view kind;
    std::string_view source;
    for (const std::string_view field : {"regex", "json_schema", "ebnf"}) {
        const auto* value = json::get(sampling, field);
        if (value == nullptr || value->is_null()) {
            continue;
        }
        const auto text = value->string();
        if (!text) {
            const auto name = field == "regex" ? "regex" : "sampling_params." + std::string(field);
            throw std::invalid_argument(name + " must be a string");
        }
        if (text->empty()) {
            continue;
        }
        if (!kind.empty()) {
            throw std::invalid_argument("Use one of sampling_params.regex, "
                                        "sampling_params.json_schema and sampling_params.ebnf");
        }
        kind = field;
        source = *text;
    }
    if (kind.empty()) {
        return {};
    }
    const auto name = kind == "json_schema" ? "JSON Schema" : kind;
    const auto* stops = json::get(sampling, "stop_token_ids");
    if (options.ignore_eos || (stops != nullptr && !stops->is_null())) {
        throw std::invalid_argument(std::string(name) +
                                    " requires model EOS stops without stop_token_ids overrides");
    }
    auto type = SGLANG_MODEL_EBNF;
    if (kind == "json_schema") {
        type = SGLANG_MODEL_JSON_SCHEMA;
    } else if (kind == "regex") {
        type = SGLANG_MODEL_REGEX;
    }
    validate_constraint_source(type, source);
    auto constraint = tokenizer.compile_constraint(type, source);
    if (options.max_new_tokens < tokenizer.minimum_tokens(constraint)) {
        const auto target = kind == "ebnf" ? "an ebnf choice" : "the " + std::string(name);
        throw std::invalid_argument("max_new_tokens cannot complete " + target);
    }
    return constraint;
}

std::size_t GenerateInput::item_count() const {
    return count * samples;
}

bool GenerateInput::indexed() const {
    return batch || samples > 1;
}

GenerateInput parse_generate_input(std::string_view body) {
    json::Value parsed;
    try {
        parsed = json::parse(body, native_generate_json);
    } catch (const json::ParseError&) {
        throw HttpError("400 Bad Request", "Invalid JSON request body");
    }
    auto* object = parsed.object();
    if (object == nullptr) {
        throw HttpError("400 Bad Request", "Expected a JSON object for /generate");
    }
    validate_generate_fields(*object);
    GenerateInput input;
    if (const auto* stream = json::get(*object, "stream");
        stream != nullptr && !stream->is_null()) {
        if (const auto enabled = stream->boolean()) {
            input.stream = *enabled;
        } else {
            throw std::invalid_argument("Expected boolean stream");
        }
    }
    input.data_parallel_rank = parse_data_parallel_rank(*object);
    const auto* text = json::get(*object, "text");
    const auto* ids = json::get(*object, "input_ids");
    const bool has_text = (text != nullptr) && !text->is_null();
    const bool has_ids = (ids != nullptr) && !ids->is_null();
    if (has_text == has_ids) {
        throw HttpError("400 Bad Request", "Provide exactly one of text or input_ids");
    }
    const auto* list = (has_text ? text : ids)->array();
    input.text = has_text;
    input.batch =
        (list != nullptr) && (has_text || (!list->empty() && (list->front().array() != nullptr)));
    if (input.batch) {
        if (list->empty() || list->size() > decoder_batch_max_lanes) {
            throw HttpError("400 Bad Request", "Expected 1 to 32 /generate batch items");
        }
        input.count = list->size();
    }
    input.fields = std::move(*object);
    const auto* params = json::get(input.fields, "sampling_params");
    const auto* param_list = generate_parameter_list(params, input.count, false);
    input.samples = generate_sample_count(input, param_list);
    if ((param_list != nullptr) && !input.indexed()) {
        throw HttpError("400 Bad Request", "Expected one sampling_params object");
    }
    return input;
}

int parse_data_parallel_rank(const json::Object& object) {
    const auto* value = json::get(object, "data_parallel_rank");
    if (value == nullptr || value->is_null()) {
        return -1;
    }
    const auto rank = value->unsigned_integer();
    if (!rank || *rank > static_cast<unsigned>(std::numeric_limits<int>::max())) {
        throw HttpError("400 Bad Request", "data_parallel_rank must be a nonnegative integer");
    }
    return static_cast<int>(*rank);
}

const json::Array* generate_parameter_list(const json::Value* value, std::size_t count,
                                           bool strings) {
    const auto* list = (value != nullptr) ? value->array() : nullptr;
    if ((list != nullptr) &&
        (list->size() != count || std::any_of(list->begin(), list->end(), [&](const auto& item) {
             return strings ? !item.string() : !item.object();
         }))) {
        throw HttpError("400 Bad Request",
                        strings ? "Expected one cache_salt string per batch item"
                                : "Expected one sampling_params object per batch item");
    }
    return list;
}

std::size_t generate_sample_count(const GenerateInput& input, const json::Array* params) {
    const auto read_count = [](const json::Value* params) -> std::size_t {
        const auto* object = params ? params->object() : nullptr;
        const auto* value = object ? json::get(*object, "n") : nullptr;
        if (!value || value->is_null()) {
            return 1;
        }
        const auto count = value->unsigned_integer();
        if (!count || *count == 0 || *count > decoder_batch_max_lanes) {
            throw std::invalid_argument("Expected an integer sampling_params.n in [1, 32]");
        }
        return static_cast<std::size_t>(*count);
    };
    const auto samples = read_count(
        (params != nullptr) ? &params->front() : json::get(input.fields, "sampling_params"));
    if ((params != nullptr) && std::any_of(params->begin(), params->end(), [&](const auto& item) {
            return read_count(&item) != samples;
        })) {
        throw std::invalid_argument("sampling_params.n must be the same for all batch items");
    }
    if (samples > decoder_batch_max_lanes / input.count) {
        throw std::invalid_argument("Expanded /generate batch must have at most 32 items");
    }
    if (samples > 1) {
        for (const auto* key : {"return_logprob", "logprob_start_len", "top_logprobs_num"}) {
            const auto* value = json::get(input.fields, key);
            if ((value != nullptr) && (value->array() != nullptr)) {
                throw std::invalid_argument(std::string(key) + " must be scalar when n > 1");
            }
        }
    }
    return samples;
}

}
