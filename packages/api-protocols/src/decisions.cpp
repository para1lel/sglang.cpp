#include "sglang/server/decisions.h"

#include "sglang/server/chat_media.h"
#include "sglang/server/model_client.h"
#include "sglang/server/http.h"
#include "sglang/server/tokenization_validation.h"
#include "sglang/server/vision_completion.h"
#include "sglang/utf8.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <set>
#include <span>

#include <unicode/uchar.h>
#include <unicode/ustring.h>
#include <unicode/utf16.h>

namespace sglang::server {
namespace {

using json::Array;
using json::get;
using json::OrderedObject;
using json::Value;
using namespace score_detail;
using namespace std::string_view_literals;

constexpr auto version = 1;

void append_folded_scalar(std::u32string& result, char32_t point) {
    UChar input[2];
    UChar folded[6];
    int32_t size = 0;
    U16_APPEND_UNSAFE(input, size, point);
    UErrorCode status = U_ZERO_ERROR;
    const int32_t length = u_strFoldCase(folded, 6, input, size, U_FOLD_CASE_DEFAULT, &status);
    if (U_FAILURE(status) != 0) {
        throw std::runtime_error(u_errorName(status));
    }
    for (int32_t offset = 0; offset < length;) {
        UChar32 scalar = 0;
        U16_NEXT_UNSAFE(folded, offset, scalar);
        result += static_cast<char32_t>(scalar);
    }
}

std::u32string fold_name(std::u32string_view name) {
    std::u32string result;
    result.reserve(name.size());
    for (const auto point : name) {
        if (point < 128) {
            result += point >= U'A' && point <= U'Z' ? point + 32 : point;
            continue;
        }
        UVersionInfo age{};
        u_charAge(static_cast<UChar32>(point), age);
        if (age[0] > 15 || (age[0] == 15 && age[1] > 0)) {
            result += point;
            continue;
        }
        append_folded_scalar(result, point);
    }
    return result;
}

struct Question {
    std::string id;
    std::string kind;
    std::string text;
    std::vector<std::string> names;
    std::vector<std::string> details;
    std::vector<std::string> labels;
    OrderedObject legend;
};

struct Request {
    std::string model = "default";
    std::string input;
    Array image_parts;
    std::vector<Question> questions;
    double temperature = 1;
    bool return_ids = false;
    bool vision_ids = false;
};

[[noreturn]] void invalid(const std::string& message) {
    throw ScoreValidationError(message);
}

const OrderedObject& object(const Value* value, std::string_view name) {
    if ((value != nullptr) && (value->ordered_object() != nullptr))
        return *value->ordered_object();
    invalid(std::string(name) + " must be an object");
}

void fields(const OrderedObject& value, std::initializer_list<std::string_view> allowed) {
    for (const auto& [name, item] : value) {
        if (std::find(allowed.begin(), allowed.end(), name) == allowed.end()) {
            invalid("Extra inputs are not permitted: " + name);
        }
    }
}

const Array& list(const Value* value, std::string_view name, std::size_t min, std::size_t max) {
    if ((value != nullptr) && (value->array() != nullptr) && value->array()->size() >= min &&
        value->array()->size() <= max)
        return *value->array();
    invalid(std::string(name) + " has an invalid number of items or is not an array");
}

std::u32string_view stripped(std::u32string_view value) {
    while (!value.empty() && python_whitespace(value.front()))
        value.remove_prefix(1);
    while (!value.empty() && python_whitespace(value.back()))
        value.remove_suffix(1);
    return value;
}

bool supported_version(const Value& value) {
    if (value.is_null())
        return true;
    if (const auto field = value.string()) {
        const auto number = detail::scan_integer_text(*field, detail::IntegerSeparators::repeated);
        return number && !number->negative && number->significant == "1";
    }
    return value.number() == version || value.boolean().value_or(false);
}

std::string string(const Value* value, std::string_view name, bool nonblank = false) {
    if (const auto text = (value != nullptr) ? value->string() : std::nullopt;
        text && (!nonblank || !stripped(read_utf8(*text)).empty()))
        return std::string(*text);
    invalid(std::string(name) + (nonblank ? " must be a nonblank string" : " must be a string"));
}

std::string text(const Value* value, std::string_view name, bool required = true) {
    if (!required && ((value == nullptr) || value->is_null()))
        return {};
    if (value != nullptr) {
        if (const auto plain = value->string();
            plain && (!required || !stripped(read_utf8(*plain)).empty())) {
            return std::string(*plain);
        }
        if (const auto* items = value->array();
            (items != nullptr) && (!required || !items->empty())) {
            return chat_template_json(*value, true);
        }
        if (const auto* members = value->ordered_object();
            (members != nullptr) && (!required || !members->empty()))
            return chat_template_json(*value, true);
    }
    invalid(std::string(name) + (required ? " must be nonblank text, an object, or an array"
                                          : " must be text, an object, or an array"));
}

void option_name(std::string_view name, std::set<std::u32string>& seen) {
    const auto scalars = read_utf8(name);
    const auto key = stripped(scalars);
    if (key.empty())
        invalid("option names must be nonempty");
    if (std::any_of(scalars.begin(), scalars.end(), [](char32_t point) {
            return point < 0x20 || (point >= 0x7f && point <= 0x9f) || point == 0x2028 ||
                   point == 0x2029;
        }))
        invalid("option names must not contain control or line break characters");
    if (!seen.insert(fold_name(key)).second) {
        invalid("option name repeats another option");
    }
}

void choice_options(const Value* value, Question& output) {
    std::set<std::u32string> seen;
    for (const auto& item : list(value, "options", 2, 26)) {
        const auto& option = object(&item, "option");
        fields(option, {"name", "description"});
        auto name = string(get(option, "name"), "option.name");
        option_name(name, seen);
        output.labels.emplace_back(1, static_cast<char>('A' + output.names.size()));
        output.names.push_back(std::move(name));
        output.details.push_back(text(get(option, "description"), "description", false));
    }
}

Question parse_question(const Value& value) {
    const auto& question = object(&value, "question");
    Question output;
    output.id = string(get(question, "id"), "id", true);
    output.kind = string(get(question, "type"), "type");
    output.text = text(get(question, "question"), "question");
    if (output.kind == "choice") {
        fields(question, {"id", "type", "question", "options"});
        choice_options(get(question, "options"), output);
    } else if (output.kind == "score") {
        fields(question, {"id", "type", "question", "levels"});
        for (const auto& item : list(get(question, "levels"), "levels", 2, 10)) {
            output.names.push_back(std::to_string(output.names.size()));
            output.details.push_back(text(&item, "level"));
        }
        output.labels = output.names;
    } else if (output.kind == "yes_no") {
        fields(question, {"id", "type", "question", "yes", "no"});
        output.names = output.labels = {"yes", "no"};
        output.details = {
            text(get(question, "yes"), "yes", false),
            text(get(question, "no"), "no", false),
        };
    } else {
        invalid("type must be choice, score, or yes_no");
    }
    return output;
}

void parse_template(const Value* value, Request& output) {
    if (value == nullptr)
        return;
    const auto& arguments = object(value, "chat_template_kwargs");
    if (const auto* thinking = get(arguments, "enable_thinking");
        (thinking != nullptr) && thinking->boolean() != false) {
        throw std::invalid_argument("decisions need enable_thinking false or unset");
    }
    for (const auto* const key : {"messages", "tokenize", "add_generation_prompt", "tools"}) {
        if (get(arguments, key) != nullptr) {
            throw std::invalid_argument(std::string("Unsupported chat_template_kwargs: ") + key);
        }
    }
    if (const auto* vision = get(arguments, "add_vision_id")) {
        output.vision_ids = chat_truthy(*vision);
    }
}

Array parse_images(const Value* value) {
    Array images;
    if (value == nullptr)
        return images;
    for (const auto& image : list(value, "images", 0, 4)) {
        OrderedObject payload;
        if (const auto url = image.string()) {
            payload.emplace_back("url", std::string(*url));
        } else {
            payload = object(&image, "image");
            string(get(payload, "url"), "image.url");
            for (const auto* const name : {
                     "max_dynamic_patch",
                     "min_dynamic_patch",
                     "max_long_side_pixel",
                     "content_hash",
                 }) {
                if (const auto* option = get(payload, name);
                    (option != nullptr) && !option->is_null()) {
                    throw std::invalid_argument("Unsupported decision image option: " +
                                                std::string(name));
                }
            }
            if (const auto* detail = get(payload, "detail");
                (detail != nullptr) && !detail->is_null() && detail->string() != "auto" &&
                detail->string() != "default") {
                if (detail->string() != "low" && detail->string() != "high") {
                    invalid("image.detail must be auto, low, high, or null");
                }
                throw std::invalid_argument("Decision images support automatic detail only");
            }
            const auto unsupported =
                std::remove_if(payload.begin(), payload.end(), [](const auto& field) {
                    return field.first != "url" && field.first != "height" &&
                           field.first != "width";
                });
            payload.erase(unsupported, payload.end());
        }
        images.emplace_back(
            OrderedObject{{"type", "image_url"}, {"image_url", std::move(payload)}});
    }
    return images;
}

Request parse_request(std::string_view body) {
    const auto root = json::parse(body, json::ordered_last_key_wins);
    const auto& request = object(&root, "request");
    fields(request, {
                        "input",
                        "images",
                        "questions",
                        "temperature",
                        "chat_template_kwargs",
                        "prompt_format_version",
                        "return_prompt_token_ids",
                        "model",
                    });
    Request output;
    output.input = text(get(request, "input"), "input");
    if (const auto* model = get(request, "model"))
        output.model = string(model, "model");
    if (const auto* scale = get(request, "temperature")) {
        const auto number = scale->number();
        if (!number || !std::isfinite(*number) || *number <= 0) {
            invalid("temperature must be finite and greater than zero");
        }
        output.temperature = *number;
    }
    if (const auto* flag = get(request, "return_prompt_token_ids")) {
        if (!flag->boolean())
            invalid("return_prompt_token_ids must be a boolean");
        output.return_ids = *flag->boolean();
    }
    const auto& questions = list(get(request, "questions"), "questions", 1, max_score_items);
    std::set<std::string_view> ids;
    output.questions.reserve(questions.size());
    for (const auto& item : questions)
        output.questions.push_back(parse_question(item));
    for (const auto& question : output.questions) {
        if (!ids.insert(question.id).second)
            invalid("question id repeats another question");
    }
    output.image_parts = parse_images(get(request, "images"));
    if (!output.image_parts.empty() && output.return_ids) {
        throw std::invalid_argument(
            "return_prompt_token_ids cannot replay image inputs through /v1/score");
    }
    if (const auto* format = get(request, "prompt_format_version");
        (format != nullptr) && !supported_version(*format)) {
        throw std::invalid_argument(
            "prompt_format_version is not served, this server uses version 1");
    }
    parse_template(get(request, "chat_template_kwargs"), output);
    return output;
}

bool blank(const Value* value) {
    return (value == nullptr) || value->is_null() ||
           (value->string() && stripped(read_utf8(*value->string())).empty()) ||
           ((value->array() != nullptr) && value->array()->empty()) ||
           ((value->ordered_object() != nullptr) && value->ordered_object()->empty());
}

Question parse_systemone_question(std::string_view id, const Value& value) {
    const auto& fields_value = object(&value, "question");
    fields(fields_value, {"type", "instructions", "criteria"});
    Question question;
    question.id = id;
    question.kind = string(get(fields_value, "type"), "type");
    const auto* instructions = get(fields_value, "instructions");
    const auto instruction_text = text(instructions, "instructions", false);
    if (!blank(instructions))
        question.text = instruction_text;
    const auto* criteria = get(fields_value, "criteria");
    if (question.kind == "choice") {
        const auto& options = object(criteria, "criteria");
        if (options.empty() || options.size() > 255) {
            invalid("choice criteria must contain between 1 and 255 options");
        }
        std::set<std::u32string> seen;
        for (const auto& [name, detail] : options) {
            option_name(name, seen);
            question.names.push_back(name);
            question.details.push_back(text(&detail, "criterion", false));
        }
        if (options.size() <= 26) {
            for (std::size_t index = 0; index < options.size(); ++index) {
                question.labels.emplace_back(1, static_cast<char>('A' + index));
            }
        }
    } else if (question.kind == "score") {
        for (const auto& level : list(criteria, "criteria", 1, 10)) {
            auto index = std::to_string(question.names.size());
            question.names.push_back(index);
            question.details.push_back(text(&level, "criterion"));
            question.legend.emplace_back(std::move(index), level);
        }
        question.labels = question.names;
    } else if (question.kind == "noul") {
        const OrderedObject empty;
        const auto& conditions =
            (criteria == nullptr) || criteria->is_null() ? empty : object(criteria, "criteria");
        fields(conditions, {"true", "false"});
        const auto* positive = get(conditions, "true");
        const auto* negative = get(conditions, "false");
        question.details = {text(positive, "true", false), text(negative, "false", false)};
        if (blank(instructions) && blank(positive) && blank(negative)) {
            invalid("a noul question needs instructions or a true or false description");
        }
        question.kind = "yes_no";
        question.names = question.labels = {"yes", "no"};
    } else {
        invalid("type must be choice, score, or noul");
    }
    return question;
}

Request parse_systemone(const Value& root, std::string_view model) {
    const auto& request = object(&root, "request");
    for (const auto* const key :
         {"temperature", "prompt_format_version", "return_prompt_token_ids"}) {
        if (const auto* field = get(request, key); (field != nullptr) && !field->is_null()) {
            invalid(std::string(key) + " is not part of this API, use /v1/decisions for it");
        }
    }
    string(get(request, "model"), "model");
    const auto* state = get(request, "state");
    if ((state == nullptr) || state->is_null())
        invalid("state must be text, an object, or an array");
    Request output;
    output.model = model;
    output.input = text(state, "state", false);
    const auto& questions = object(get(request, "questions"), "questions");
    if (questions.empty() || questions.size() > max_score_items) {
        invalid("questions has an invalid number of entries");
    }
    output.questions.reserve(questions.size());
    for (const auto& [id, question] : questions) {
        try {
            output.questions.push_back(parse_systemone_question(id, question));
        } catch (const ScoreValidationError& error) {
            invalid("question '" + id + "': " + error.what());
        }
    }
    output.image_parts = parse_images(get(request, "images"));
    parse_template(get(request, "chat_template_kwargs"), output);
    return output;
}

std::string render_question(std::string_view input, const Question& question) {
    std::string output(input);
    output += "\n\n";
    if (question.kind == "yes_no") {
        output += "Is the following true?";
        if (!question.text.empty())
            output += " " + question.text;
        output += '\n';
    } else if (!question.text.empty()) {
        output += "Question: " + question.text + '\n';
    }
    for (std::size_t index = 0; index < question.labels.size(); ++index) {
        const auto& detail = question.details[index];
        if (question.kind == "yes_no" && detail.empty())
            continue;
        output += question.labels[index] + ": ";
        if (question.kind == "choice") {
            output += question.names[index];
            if (!detail.empty())
                output += " - " + detail;
        } else {
            output += detail;
        }
        output += '\n';
    }
    if (question.kind == "choice")
        output += "Answer with the letter of one option only.";
    else if (question.kind == "score")
        output += "Answer with the number of one level only.";
    else
        output += "Answer with yes or no only.";
    return output;
}

std::string render_prompt(const CompletionTokenizer& tokenizer, Value content, bool vision_ids) {
    Array messages{OrderedObject{{"role", "user"}, {"content", std::move(content)}}};
    return tokenizer.chat_template().render(
        {
            {"messages", std::move(messages)},
            {"enable_thinking", false},
            {"add_generation_prompt", true},
            {"add_vision_id", vision_ids},
        },
        ChatInput::http);
}

constexpr auto label_suffix = "\n\n"sv;

bool label_suffix_matches(const Tokenizer& tokenizer, std::string_view prompt,
                          const std::vector<TokenId>& ids, const std::vector<TokenId>& suffix_ids) {
    constexpr auto terminator = "</think>"sv;
    const auto marker_ids = tokenizer.encode(terminator);
    return prompt.size() >= terminator.size() + label_suffix.size() &&
           prompt.substr(prompt.size() - label_suffix.size() - terminator.size()) ==
               "</think>\n\n" &&
           marker_ids.size() == 1 && marker_ids.front() >= tokenizer.base_vocab_size() &&
           ids.size() >= 1 + suffix_ids.size() &&
           ids[ids.size() - suffix_ids.size() - 1] == marker_ids.front() &&
           std::equal(suffix_ids.rbegin(), suffix_ids.rend(), ids.rbegin());
}

std::optional<int> encode_label(const Tokenizer& tokenizer, std::string_view base,
                                const std::vector<TokenId>& ids, const std::string& label) {
    const auto candidate = tokenizer.encode(std::string(base) + label, ids.size() + 2);
    if (candidate.size() != ids.size() + 1 ||
        !std::equal(ids.begin(), ids.end(), candidate.begin()) ||
        candidate.back() >= tokenizer.base_vocab_size())
        return std::nullopt;
    return static_cast<int>(candidate.back());
}

std::vector<int> encode_labels(const Tokenizer& tokenizer, std::string_view prompt,
                               const std::vector<TokenId>& ids, const Question& question) {
    const auto suffix_ids = tokenizer.encode(label_suffix);
    const bool split = label_suffix_matches(tokenizer, prompt, ids, suffix_ids);
    const auto& base_ids = split ? suffix_ids : ids;
    const auto base_text = split ? label_suffix : prompt;
    std::vector<int> labels;
    labels.reserve(question.labels.size());
    for (const auto& label : question.labels) {
        const auto candidate = encode_label(tokenizer, base_text, base_ids, label);
        if (!candidate || std::find(labels.begin(), labels.end(), *candidate) != labels.end()) {
            throw std::invalid_argument("question '" + question.id + "': the answer label '" +
                                        label +
                                        "' is not one distinct token after the chat prompt");
        }
        labels.push_back(*candidate);
    }
    return labels;
}

std::vector<std::string> pair_labels(const CompletionTokenizer& completion, bool vision_ids) {
    const auto& tokenizer = completion.get();
    const auto suffix_ids = tokenizer.encode(label_suffix);
    for (const auto* const content : {"x", "y"}) {
        const auto prompt = render_prompt(completion, content, vision_ids);
        if (!label_suffix_matches(tokenizer, prompt, tokenizer.encode(prompt), suffix_ids)) {
            throw std::invalid_argument("More than 26 options require a stable chat prompt suffix");
        }
    }
    std::set<int> seen;
    std::vector<std::string> labels;
    for (const char first : "ABCDEFGHIJKLMNOPQRSTUVWXYZ"sv) {
        for (const char second : "ABCDEFGHIJKLMNOPQRSTUVWXYZ"sv) {
            std::string label{first, second};
            const auto id = encode_label(tokenizer, label_suffix, suffix_ids, label);
            if (id && seen.insert(*id).second)
                labels.push_back(std::move(label));
        }
    }
    return labels;
}

void prepare_decision_labels(Question& question, std::optional<std::vector<std::string>>& pairs,
                             const CompletionTokenizer& completion, bool vision_ids) {
    if (!question.labels.empty())
        return;
    if (!pairs)
        pairs = pair_labels(completion, vision_ids);
    if (question.names.size() > pairs->size()) {
        throw std::invalid_argument("Too many options for distinct two-letter labels");
    }
    const auto labels = std::span(*pairs).first(question.names.size());
    question.labels.assign(labels.begin(), labels.end());
}

std::vector<BatchPrompt> prepare(Request& request, const CompletionTokenizer& completion,
                                 const BatchCallbacks& callbacks, VisionCompletion& vision) {
    auto bytes = max_score_text_bytes;
    const auto context_limit = completion.get().context_limit();
    auto tokens = 4 * context_limit;
    auto labels = context_limit;
    if (request.input.size() > bytes / request.questions.size()) {
        throw std::length_error("Decision request exceeds the aggregate text byte budget");
    }
    std::vector<BatchPrompt> batch;
    batch.reserve(request.questions.size());
    const auto& tokenizer = completion.get();
    MediaPrompt media;
    if (!request.image_parts.empty()) {
        if (callbacks.is_cancelled())
            return {};
        const OrderedObject chat{
            {
                "messages",
                Array{OrderedObject{{"role", "user"}, {"content", std::move(request.image_parts)}}},
            },
        };
        const auto parsed = parse_chat_media(chat, true, tokenizer);
        if (!parsed)
            throw std::bad_optional_access();
        media.parts = prepare_chat_media(parsed->parts, tokenizer);
    }
    std::optional<std::vector<std::string>> pairs;
    for (auto& question : request.questions) {
        if (callbacks.is_cancelled())
            return {};
        prepare_decision_labels(question, pairs, completion, request.vision_ids);
        Value content = render_question(request.input, question);
        if (!media.parts.empty()) {
            Array blocks(media.parts.size(), OrderedObject{{"type", "image"}});
            blocks.emplace_back(OrderedObject{{"type", "text"}, {"text", std::move(content)}});
            content = std::move(blocks);
        }
        const auto prompt = render_prompt(completion, std::move(content), request.vision_ids);
        if (!consume(bytes, prompt.size()) || !consume(labels, question.labels.size())) {
            throw std::length_error("Decision request exceeds the aggregate score budget");
        }
        const auto ids = tokenizer.encode(prompt, std::min(tokens, context_limit - 1));
        std::vector<int> prompt_ids(ids.begin(), ids.end());
        auto expanded_ids = media.parts.empty()
                                ? std::vector<int>{}
                                : expand_prepared_chat_media(prompt_ids, media.parts, tokenizer);
        const auto expanded = media.parts.empty() ? prompt_ids.size() : expanded_ids.size();
        if (expanded >= context_limit || !consume(tokens, expanded)) {
            throw std::length_error("Decision request exceeds the aggregate prompt token budget");
        }
        auto& item = batch.emplace_back();
        auto& options = item.options;
        options.max_new_tokens = 0;
        options.label_token_ids = std::make_shared<const std::vector<int>>(
            encode_labels(tokenizer, prompt, ids, question));
        item.prompt =
            !media.parts.empty() && view(tokenizer.profile().tool_call_parser) == "deepseek_v41"
                ? std::move(expanded_ids)
                : std::move(prompt_ids);
        item.expanded_tokens = expanded;
    }
    if (!media.parts.empty()) {
        DecoderCallbacks media_callbacks;
        media_callbacks.is_cancelled = callbacks.is_cancelled;
        const auto features = vision.encode(media, media_callbacks);
        if (!features)
            return {};
        for (auto& prompt : batch)
            prompt.model_media = features;
    }
    return batch;
}

Array id_array(const std::vector<int>& ids) {
    return {ids.begin(), ids.end()};
}

struct AnswerDistribution {
    OrderedObject probabilities;
    std::size_t best = 0;
    long double total = 0;
    long double weighted = 0;
    long double spread = 0;
    long double uniform_spread = 0;
};

AnswerDistribution summarize_answer(const Question& question, const std::vector<double>& values,
                                    bool systemone) {
    AnswerDistribution distribution;
    const auto count = values.size();
    const bool score = question.kind == "score";
    if (question.kind == "choice" || systemone) {
        distribution.best = static_cast<std::size_t>(
            std::max_element(values.begin(), values.end()) - values.begin());
    }
    distribution.probabilities.reserve(count);
    const auto midpoint = static_cast<double>(count - 1) / 2.0;
    for (std::size_t index = 0; index < count; ++index) {
        const auto value = values[index];
        distribution.probabilities.emplace_back(question.names[index], value);
        if (score)
            distribution.weighted += static_cast<double>(index) * value;
        if (systemone)
            distribution.total += value;
        if (systemone && score) {
            distribution.spread += value * std::abs(static_cast<double>(index) -
                                                    static_cast<double>(distribution.best));
            distribution.uniform_spread += std::abs(static_cast<double>(index) - midpoint);
        }
    }
    return distribution;
}

Value answer(const Request& request, const Question& question, const BatchPrompt& prompt,
             const DecoderResult& result, bool systemone) {
    if (!result.label_logprobs || result.label_logprobs->size() != question.labels.size()) {
        throw std::logic_error(systemone ? "Missing System One result" : "Missing decision result");
    }
    const auto& logs = *result.label_logprobs;
    const auto values = probabilities(logs, request.temperature, true);
    long double mass = 0;
    for (const auto logprob : logs)
        mass += std::exp(logprob);
    const auto label_mass = static_cast<double>(mass);
    if (systemone && question.kind == "yes_no") {
        return OrderedObject{
            {"type", "noul"},
            {"noul", values.front()},
            {"x_label_mass", label_mass},
        };
    }

    auto distribution = summarize_answer(question, values, systemone);
    const auto count = values.size();
    const bool choice = question.kind == "choice";
    const bool score = question.kind == "score";
    OrderedObject output{
        {"type", question.kind},
        {"probabilities", std::move(distribution.probabilities)},
        {systemone ? "x_label_mass" : "label_mass", label_mass},
    };
    if (choice)
        output.emplace_back("choice", question.names[distribution.best]);
    if (score)
        output.emplace_back("score", static_cast<double>(distribution.weighted));
    if (systemone) {
        if (score)
            output.emplace_back("legend", question.legend);
        double confidence = 1;
        if (count > 1) {
            confidence =
                choice
                    ? std::clamp(
                          static_cast<double>(
                              ((count * (values[distribution.best] / distribution.total)) - 1) /
                              (count - 1)),
                          0.0, 1.0)
                    : std::max(0.0,
                               static_cast<double>(1 - ((distribution.spread / distribution.total) /
                                                        (distribution.uniform_spread / count))));
        }
        output.emplace_back("confidence", confidence);
    }
    if (request.return_ids) {
        output.emplace_back("prompt_token_ids", id_array(prompt.prompt));
        output.emplace_back("label_token_ids", id_array(*prompt.options.label_token_ids));
    }
    return output;
}

std::string response(const Request& request, const std::vector<BatchPrompt>& prompts,
                     const std::vector<DecoderResult>& results, bool systemone) {
    if (results.size() != prompts.size()) {
        throw std::logic_error(systemone ? "Incomplete System One batch"
                                         : "Incomplete decision batch");
    }
    OrderedObject answers;
    std::uint64_t tokens = 0;
    for (std::size_t index = 0; index < prompts.size(); ++index) {
        const auto& question = request.questions[index];
        answers.emplace_back(question.id,
                             answer(request, question, prompts[index], results[index], systemone));
        tokens += prompts[index].prompt_tokens();
    }
    if (systemone) {
        return chat_template_json(
            OrderedObject{
                {"model", request.model},
                {"answers", std::move(answers)},
                {"usage", OrderedObject{{"input_tokens", tokens}, {"output_tokens", 0}}},
            },
            true);
    }
    OrderedObject usage{
        {"prompt_tokens", tokens},
        {"total_tokens", tokens},
        {"completion_tokens", 0},
        {"reasoning_tokens", 0},
    };
    return chat_template_json(
        OrderedObject{
            {"object", "decisions"},
            {"model", request.model},
            {"prompt_format_version", version},
            {"answers", std::move(answers)},
            {"usage", std::move(usage)},
        },
        true);
}

void schema_error(const Socket& connection, bool systemone, std::string_view message) {
    if (!systemone) {
        write_tokenization_error(connection, {"400 Bad Request", "Bad Request", message});
        return;
    }
    OrderedObject error{
        {"type", "value_error"},
        {"loc", Array{"body"}},
        {"msg", std::string(message)},
    };
    write_json(connection, "422 Unprocessable Entity",
               chat_template_json(OrderedObject{{"detail", Array{std::move(error)}}}, true));
}

void serve(const Socket& connection, const BatchService& service, int slot,
           const CompletionTokenizer& tokenizer, std::string_view body,
           std::optional<std::string_view> model, VisionCompletion& vision) {
    try {
        auto request = model
                           ? parse_systemone(json::parse(body, json::ordered_last_key_wins), *model)
                           : parse_request(body);
        BatchCallbacks callbacks;
        callbacks.is_cancelled = [&] { return disconnected(connection); };
        auto const prompts = prepare(request, tokenizer, callbacks, vision);
        if (prompts.empty())
            return;
        const auto results = service.generate_batch(slot, prompts, callbacks);
        if (results) {
            write_json(connection, "200 OK",
                       response(request, prompts, *results, model.has_value()));
        }
    } catch (const ScoreValidationError& error) {
        schema_error(connection, model.has_value(), error.what());
    } catch (const json::ParseError& error) {
        schema_error(connection, model.has_value(), error.what());
    } catch (const std::invalid_argument& error) {
        write_tokenization_error(connection, {"400 Bad Request", "BadRequestError", error.what()});
    } catch (const std::length_error& error) {
        write_tokenization_error(connection, {"400 Bad Request", "BadRequestError", error.what()});
    } catch (const std::exception&) {
        write_tokenization_error(connection, {
                                                 "500 Internal Server Error",
                                                 "InternalServerError",
                                                 "Decision request failed",
                                             });
    }
}

}

void serve_decisions(const Socket& connection, const BatchService& service, int slot,
                     const CompletionTokenizer& tokenizer, std::string_view body,
                     VisionCompletion& vision) {
    serve(connection, service, slot, tokenizer, body, std::nullopt, vision);
}

void serve_systemone(const Socket& connection, const BatchService& service, int slot,
                     const CompletionTokenizer& tokenizer, std::string_view body,
                     std::string_view model, VisionCompletion& vision) {
    serve(connection, service, slot, tokenizer, body, model, vision);
}

}
