#include "sglang/api_protocols/detail/responses_request.h"

#include "sglang/server/model_client.h"
#include "sglang/server/http.h"
#include "sglang/utf8.h"

#include <algorithm>
#include <ctime>
#include <iostream>

namespace sglang::server {
namespace {

using json::Array;
using json::OrderedObject;
using json::Value;

constexpr std::string_view response_prefix = "/v1/responses/";
constexpr std::string_view cancel_suffix = "/cancel";
constexpr auto store_full = "Response store is full";
constexpr auto id_conflict = "A stored response already has this request ID";

using responses_detail::field;
using responses_detail::RequestError;
using responses_detail::store_disabled;
using responses_detail::store_limit;

Value count(std::size_t value) {
    return static_cast<std::uint64_t>(value);
}

bool pending(const OrderedObject& envelope) {
    const auto status = field(envelope, "status").string();
    return status == "queued" || status == "in_progress";
}

}

void responses_error(const Socket& connection, unsigned code, std::string_view message,
                     const char* parameter) {
    const char* status = "400 Bad Request";
    switch (code) {
    case 404:
        status = "404 Not Found";
        break;
    case 409:
        status = "409 Conflict";
        break;
    case 413:
        status = "413 Payload Too Large";
        break;
    case 500:
        status = "500 Internal Server Error";
        break;
    case 503:
        status = "503 Service Unavailable";
        break;
    default:
        break;
    }
    const auto* const type = code >= 500 ? "server_error" : "invalid_request_error";
    write_json(connection, status,
               chat_template_json(OrderedObject{
                   {
                       "error",
                       OrderedObject{
                           {"message", std::string(message)},
                           {"type", type},
                           {"param", (parameter != nullptr) ? Value(parameter) : Value{}},
                           {"code", count(code)},
                       },
                   },
               }));
}

ResponseStore::ResponseStore(bool enabled) : enabled_(enabled) {
}

bool ResponseStore::enabled() const {
    return enabled_;
}

ResponseStore::Handle ResponseStore::lookup(std::string_view id) const {
    if (id.substr(0, 5) != "resp_") {
        throw RequestError(400,
                           "Invalid 'response_id': '" + std::string(id) +
                               "'. Expected an ID that begins with 'resp'.",
                           "response_id");
    }
    const auto found = std::find_if(entries_.begin(), entries_.end(),
                                    [&](const auto& entry) { return entry->id == id; });
    if (found == entries_.end()) {
        throw RequestError(404, "Response with id '" + std::string(id) + "' not found.",
                           "response_id");
    }
    return *found;
}

ResponseStore::Handle ResponseStore::insert(const OrderedObject& response, std::string envelope,
                                            std::string history) {
    if (envelope.size() + history.size() > record_bytes)
        throw std::logic_error(store_limit);
    auto entry = std::make_shared<Entry>();
    const auto id = field(response, "id").string();
    if (!id) {
        throw std::logic_error("A response record requires an ID");
    }
    entry->id = *id;
    entry->active = pending(response);
    entry->envelope = std::move(envelope);
    entry->history = std::move(history);
    const std::scoped_lock lock(mutex_);
    if (std::any_of(entries_.begin(), entries_.end(),
                    [&](const auto& stored) { return stored->id == entry->id; })) {
        throw RequestError(409, id_conflict, "request_id");
    }
    constexpr std::size_t capacity = 128;
    if (entries_.size() == capacity) {
        const auto oldest = std::find_if(entries_.begin(), entries_.end(),
                                         [](const auto& stored) { return !stored->active; });
        if (oldest == entries_.end())
            return {};
        entries_.erase(oldest);
    }
    entries_.push_back(entry);
    return entry;
}

bool ResponseStore::update(const Handle& entry, const OrderedObject& response,
                           std::optional<std::string> history) {
    auto envelope = chat_template_json(response);
    const std::scoped_lock lock(mutex_);
    if (entry->cancelled)
        return true;
    if (envelope.size() + (history ? history->size() : entry->history.size()) > record_bytes) {
        return false;
    }
    if (history)
        entry->history = std::move(*history);
    entry->envelope = std::move(envelope);
    entry->active = pending(response);
    return true;
}

Array ResponseStore::history(std::string_view id) {
    std::string history;
    {
        const std::scoped_lock lock(mutex_);
        history = lookup(id)->history;
    }
    return std::move(*json::parse(history, json::ordered).array());
}

std::string_view responses_method(std::string_view path) {
    if (path == responses_route)
        return "POST";
    if (path.substr(0, response_prefix.size()) != response_prefix)
        return {};
    path.remove_prefix(response_prefix.size());
    if (path.empty() || path.front() == '/')
        return {};
    const auto separator = path.find('/');
    if (separator == std::string_view::npos)
        return "GET";
    return path.substr(separator) == cancel_suffix ? "POST" : std::string_view{};
}

bool ResponseStore::serve_state(const Socket& connection, const HttpRequest& request) {
    const auto path = request.route_path();
    if (path == responses_route)
        return false;
    const auto method = responses_method(path);
    if (method.empty())
        return false;
    if (request.method != method) {
        write_method_not_allowed(connection, method, request.method == "HEAD");
        return true;
    }
    const bool cancel = method == "POST";
    auto id = path.substr(response_prefix.size());
    if (cancel)
        id.remove_suffix(cancel_suffix.size());
    try {
        if (!enabled())
            throw RequestError(400, store_disabled, "response_id");
        std::string snapshot;
        {
            const std::scoped_lock lock(mutex_);
            const auto entry = lookup(id);
            if (cancel && entry->active) {
                auto envelope = json::parse(entry->envelope, json::ordered);
                for (auto& [key, value] : *envelope.ordered_object()) {
                    if (key == "status")
                        value = "cancelled";
                }
                entry->envelope = chat_template_json(envelope);
                entry->active = false;
                entry->cancelled = true;
            }
            snapshot = entry->envelope;
        }
        write_json(connection, "200 OK", snapshot);
    } catch (const RequestError& error) {
        responses_error(connection, error.code, error.what(), error.parameter);
    }
    return true;
}

void complete_responses(const Socket& connection, const BatchService& service, int slot,
                        const CompletionTokenizer& tokenizer, std::string_view body,
                        ResponseStore& store, VisionCompletion* vision) {
    try {
        const auto envelope =
            responses_detail::parse_responses_request(body, store, tokenizer.get().model_name());
        auto request = parse_chat_request(envelope.chat, tokenizer, vision != nullptr,
                                          ChatProtocol::translated);
        if (envelope.top_logprobs >= 0) {
            if (request.options.samples() || request.model_constraint) {
                throw RequestError(400, "Output logprobs require unconstrained greedy generation",
                                   "include");
            }
            constexpr int score_budget = 8192;
            if (request.options.max_new_tokens > score_budget / (envelope.top_logprobs + 1)) {
                throw RequestError(400, "Output logprobs exceed the 8192-score budget",
                                   "max_output_tokens");
            }
            request.options.generated_top_logprobs = envelope.top_logprobs;
        }
        request.responses = &envelope;
        complete_text(connection, request, tokenizer, service, slot, vision);
    } catch (const RequestError& error) {
        responses_error(connection, error.code, error.what(), error.parameter);
    } catch (const json::ParseError&) {
        responses_error(connection, 400, "Invalid JSON request body");
    } catch (const std::invalid_argument& error) {
        responses_error(connection, 400, error.what());
    } catch (const HttpError& error) {
        responses_error(connection, 400, error.what());
    } catch (const std::exception& error) {
        std::cerr << "Responses request failed: " << error.what() << '\n';
        responses_error(connection, 500, "Internal server error");
    }
}

ResponsesOutput::ResponsesOutput(const Socket& connection, EventStream& stream,
                                 const ResponsesRequest& request, const TextRequest& text)
    : connection_(&connection), stream_(&stream), request_(&request), text_(&text),
      id_(request.id ? *request.id : random_request_id("resp_")),
      created_(static_cast<std::int64_t>(std::time(nullptr))),
      reasoning_(text.chat_output.separate_reasoning && text.chat_output.prompt_has_open_think) {
}

OrderedObject ResponsesOutput::envelope(const char* status, Value usage, Value error) const {
    OrderedObject output{
        {"id", id_},
        {"object", "response"},
        {"created_at", created_},
        {"model", field(request_->chat, "model")},
        {"output", output_},
        {"status", status},
        {"usage", std::move(usage)},
        {"error", std::move(error)},
        {
            "incomplete_details",
            std::string_view(status) == "incomplete"
                ? Value(OrderedObject{{"reason", "max_output_tokens"}})
                : Value{},
        },
    };
    const bool text_only =
        !output_.empty() && std::all_of(output_.begin(), output_.end(), [](const auto& item) {
            return field(*item.ordered_object(), "type").string() == "message";
        });
    for (const auto& [key, value] : request_->fields) {
        if (key == "text" && value.is_null() && text_only) {
            output.emplace_back(key, OrderedObject{{"format", OrderedObject{{"type", "text"}}}});
        } else {
            output.emplace_back(key, value);
        }
    }
    return output;
}

OrderedObject ResponsesOutput::part(const Item& item, bool summary) {
    if (item.reasoning) {
        return {{"type", summary ? "summary_text" : "reasoning_text"}, {"text", item.text}};
    }
    return {
        {"type", "output_text"},
        {"text", item.text},
        {"annotations", Array{}},
        {"logprobs", item.logprobs},
    };
}

OrderedObject ResponsesOutput::item_json(const Item& item, bool ready) const {
    OrderedObject result{
        {"id", item.id},
        {"type", item.reasoning ? "reasoning" : "message"},
        {"status", ready ? "completed" : "in_progress"},
        {"content", ready ? Array{part(item)} : Array{}},
    };
    if (item.reasoning) {
        result.emplace_back("summary",
                            ready && request_->summary ? Array{part(item, true)} : Array{});
        result.emplace_back("encrypted_content", Value{});
    } else {
        result.emplace_back("role", "assistant");
        result.emplace_back("phase", "final_answer");
    }
    return result;
}

bool ResponsesOutput::event(std::string_view type, OrderedObject fields) {
    return write_completion_event(*stream_, type, std::move(fields), &sequence_);
}

bool ResponsesOutput::lifecycle(std::string_view type, const char* status, Value usage,
                                Value error) {
    return event(type, {{"response", envelope(status, std::move(usage), std::move(error))}});
}

bool ResponsesOutput::start() {
    if (entry_)
        request_->store->update(entry_, envelope("in_progress"));
    return !text_->stream || stream_->started() ||
           (stream_->start() && lifecycle("response.created", "in_progress") &&
            lifecycle("response.in_progress", "in_progress"));
}

bool ResponsesOutput::queue() {
    const auto queued = envelope("queued");
    const auto serialized = chat_template_json(queued);
    entry_ = request_->store->insert(queued, serialized, chat_template_json(request_->history));
    if (!entry_) {
        responses_error(*connection_, 503, store_full);
        return false;
    }
    if (write_json(*connection_, "200 OK", serialized))
        return true;
    fail();
    return false;
}

bool ResponsesOutput::cancelled() const {
    return entry_ && entry_->cancelled;
}

OrderedObject ResponsesOutput::part_fields() const {
    if (!item_) {
        throw std::logic_error("Responses event has no active output item");
    }
    return {
        {"item_id", item_->id},
        {"output_index", count(output_.size())},
        {item_->reasoning && request_->summary ? "summary_index" : "content_index", 0},
    };
}

bool ResponsesOutput::open_item(bool reasoning) {
    if (!close_item())
        return false;
    item_.emplace(Item{random_request_id(reasoning ? "rs_" : "msg_"), {}, reasoning});
    if (!text_->stream)
        return true;
    auto fields = part_fields();
    fields.emplace_back("part", part(*item_, reasoning && request_->summary));
    return event("response.output_item.added",
                 {{"output_index", count(output_.size())}, {"item", item_json(*item_, false)}}) &&
           event(reasoning && request_->summary ? "response.reasoning_summary_part.added"
                                                : "response.content_part.added",
                 std::move(fields));
}

bool ResponsesOutput::close_item() {
    if (!item_)
        return true;
    auto completed = item_json(*item_, true);
    if (text_->stream) {
        const bool summary = item_->reasoning && request_->summary;
        auto done = part_fields();
        done.emplace_back("text", item_->text);
        if (!item_->reasoning)
            done.emplace_back("logprobs", Array{});
        auto fields = part_fields();
        fields.emplace_back("part", part(*item_, summary));
        const auto* const reasoning_event =
            summary ? "response.reasoning_summary_text.done" : "response.reasoning_text.done";
        if (!event(item_->reasoning ? reasoning_event : "response.output_text.done",
                   std::move(done)) ||
            !event(summary ? "response.reasoning_summary_part.done" : "response.content_part.done",
                   std::move(fields)) ||
            !event("response.output_item.done",
                   {{"output_index", count(output_.size())}, {"item", completed}}))
            return false;
    }
    output_.emplace_back(std::move(completed));
    item_.reset();
    return true;
}

bool ResponsesOutput::accept_tool(const ChatOutputEvent& delta) {
    if (!close_item())
        return false;
    const auto id = random_request_id("fc_");
    const auto index = count(output_.size());
    OrderedObject item{
        {"id", id},
        {"type", "function_call"},
        {"status", "in_progress"},
        {"call_id", random_request_id("call_")},
        {"name", std::string(delta.name)},
        {"arguments", ""},
    };
    if (text_->stream &&
        (!event("response.output_item.added", {{"output_index", index}, {"item", item}}) ||
         !event("response.function_call_arguments.delta",
                {{"output_index", index}, {"item_id", id}, {"delta", std::string(delta.text)}}) ||
         !event("response.function_call_arguments.done", {
                                                             {"output_index", index},
                                                             {"item_id", id},
                                                             {"name", std::string(delta.name)},
                                                             {"arguments", std::string(delta.text)},
                                                         })))
        return false;
    for (auto& [key, value] : item) {
        if (key == "status")
            value = "completed";
        if (key == "arguments")
            value = std::string(delta.text);
    }
    if (text_->stream &&
        !event("response.output_item.done", {{"output_index", index}, {"item", item}})) {
        return false;
    }
    output_.emplace_back(std::move(item));
    return true;
}

bool ResponsesOutput::accept(const ChatOutputEvent& delta) {
    if (delta.kind == ChatOutputKind::tool_call)
        return accept_tool(delta);
    if (delta.text.empty())
        return true;
    const bool reasoning = delta.kind == ChatOutputKind::reasoning;
    if ((!item_ || item_->reasoning != reasoning) && !open_item(reasoning))
        return false;
    if (!item_) {
        throw std::logic_error("Responses output item was not opened");
    }
    item_->text += delta.text;
    if (!text_->stream)
        return true;
    auto fields = part_fields();
    fields.emplace_back("delta", std::string(delta.text));
    if (!reasoning)
        fields.emplace_back("logprobs", Array{});
    const auto* const reasoning_event = request_->summary ? "response.reasoning_summary_text.delta"
                                                          : "response.reasoning_text.delta";
    return event(reasoning ? reasoning_event : "response.output_text.delta", std::move(fields));
}

void ResponsesOutput::token(std::string_view piece) {
    if (!text_->chat_output.separate_reasoning)
        return;
    if (first_token_ && piece == "<think>")
        reasoning_ = true;
    first_token_ = false;
    if (reasoning_)
        ++reasoning_tokens_;
    if (piece == "</think>")
        reasoning_ = false;
}

namespace {

std::string response_score_text(const Tokenizer& tokenizer, int id) {
    return repair_utf8(tokenizer.piece(id, false));
}

OrderedObject score_fields(std::string token, float value) {
    Array bytes;
    bytes.reserve(token.size());
    for (const unsigned char byte : token)
        bytes.emplace_back(static_cast<int>(byte));
    return {
        {"token", std::move(token)},
        {"bytes", std::move(bytes)},
        {"logprob", static_cast<double>(value)},
    };
}

Array output_logprobs(const Tokenizer& tokenizer, const DecoderResult& result) {
    check_generated_scores(result);
    Array scores;
    scores.reserve(result.output_token_ids.size());
    for (std::size_t index = 0; index < result.output_token_ids.size(); ++index) {
        const auto& row = *generated_score(result, index);
        auto distinct = distinct_score_alternatives(tokenizer, row, response_score_text);
        Array alternatives;
        alternatives.reserve(distinct.size());
        for (auto& [token, value] : distinct) {
            alternatives.emplace_back(score_fields(std::move(token), value));
        }
        auto selected =
            score_fields(response_score_text(tokenizer, row.selected.token_id), row.selected.value);
        selected.emplace_back("top_logprobs", std::move(alternatives));
        scores.emplace_back(std::move(selected));
    }
    return scores;
}

}

void ResponsesOutput::finish(const char* reason, std::size_t tokens, const DecoderResult& result,
                             const Tokenizer& tokenizer) {
    if (request_->top_logprobs >= 0 && item_ && !item_->reasoning) {
        item_->logprobs = output_logprobs(tokenizer, result);
    }
    if (cancelled() || !start() || !close_item())
        return;
    const auto prompt = text_->prompt.size();
    const auto incomplete = std::string_view(reason) == "length";
    const auto* const status = incomplete ? "incomplete" : "completed";
    OrderedObject usage{
        {"input_tokens", count(prompt)},
        {"output_tokens", count(tokens)},
        {"total_tokens", count(prompt + tokens)},
        {
            "input_tokens_details",
            OrderedObject{
                {"cached_tokens", count(result.cached_prompt_tokens)},
                {"cache_write_tokens", 0},
            },
        },
        {"output_tokens_details", OrderedObject{{"reasoning_tokens", count(reasoning_tokens_)}}},
    };
    const auto finished = envelope(status, usage);
    const auto serialized = chat_template_json(finished);
    if (request_->store != nullptr) {
        auto history = request_->history;
        history.insert(history.end(), output_.begin(), output_.end());
        auto stored_history = chat_template_json(history);
        if (entry_) {
            if (!request_->store->update(entry_, finished, std::move(stored_history))) {
                fail("response_store_limit", store_limit, 413);
            }
            return;
        }
        if (serialized.size() + stored_history.size() > ResponseStore::record_bytes) {
            fail("response_store_limit", store_limit, 413);
            return;
        }
        try {
            if (!request_->store->insert(finished, serialized, std::move(stored_history))) {
                fail("response_store_full", store_full, 503);
                return;
            }
        } catch (const RequestError& error) {
            fail("response_id_conflict", error.what(), error.code);
            return;
        }
    }
    if (text_->stream) {
        if (lifecycle(incomplete ? "response.incomplete" : "response.completed", status, usage)) {
            stream_->end();
        }
    } else {
        write_json(*connection_, "200 OK", serialized);
    }
}

void ResponsesOutput::fail() {
    fail("server_error", "Internal server error", 500);
}

void ResponsesOutput::fail(const char* code, const char* message, unsigned status) {
    OrderedObject error{{"code", code}, {"message", message}};
    output_.clear();
    if (entry_) {
        connection_->record_response(0, true);
        request_->store->update(entry_, envelope("failed", {}, std::move(error)));
    } else if (!stream_->started()) {
        responses_error(*connection_, status, message);
    } else {
        stream_->fail();
        if (lifecycle("response.failed", "failed", {}, std::move(error)))
            stream_->end();
    }
}

}
