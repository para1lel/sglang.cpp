#include "sglang/api_protocols/detail/model_client_internal.h"

#include <cstddef>
#include <exception>
#include <span>
#include <utility>

namespace sglang::server {
namespace {

template <typename Token> int collect_tokens(void* context, SglangModelTokensV1 tokens) noexcept {
    try {
        auto& result = *static_cast<std::vector<Token>*>(context);
        for (const int32_t token : std::span(tokens.data, tokens.size)) {
            result.push_back(static_cast<Token>(token));
        }
        return 0;
    } catch (...) {
        return 1;
    }
}

template <typename Token>
void append_encoded_chunks(const Tokenizer& tokenizer, std::vector<Token>& output,
                           std::string_view input, std::size_t limit,
                           std::span<const std::size_t> boundaries,
                           std::span<const SglangModelLiteralV1> literals) {
    if (!literals.empty()) {
        SglangErrorV1 error{};
        const int status = tokenizer.api().encode_excluding(
            tokenizer.context(), bytes(input), limit - output.size(), literals.data(),
            literals.size(), collect_tokens<Token>, &output, &error);
        model_status(status, error);
        return;
    }
    const auto encode = [&](std::string_view chunk) {
        SglangErrorV1 error{};
        const auto status =
            tokenizer.api().encode(tokenizer.context(), bytes(chunk), limit - output.size(), 0,
                                   collect_tokens<Token>, &output, &error);
        model_status(status, error);
    };
    std::size_t start = 0;
    for (const auto boundary : boundaries) {
        encode(input.substr(start, boundary - start));
        start = boundary;
    }
    encode(input.substr(start));
}

const SglangModelProfileV1* validated_profile(SglangCapabilityV1 capability) {
    const auto* api = static_cast<const SglangModelV1*>(capability.api);
    constexpr auto size =
        offsetof(SglangModelV1, media_release) + sizeof(SglangModelV1::media_release);
    if (api == nullptr || api->struct_size < size || api->profile == nullptr ||
        api->generation_config == nullptr || api->encode == nullptr || api->piece == nullptr ||
        api->matching_pieces == nullptr || api->normalize_chat == nullptr ||
        api->is_chat_template_option == nullptr || api->select_chat_tools == nullptr ||
        api->render_chat == nullptr || api->prepare_output == nullptr ||
        api->parser_create == nullptr || api->parser_push == nullptr ||
        api->parser_finish == nullptr || api->parser_calls == nullptr ||
        api->parser_release == nullptr || api->separate_reasoning == nullptr ||
        api->parse_tool_calls == nullptr || api->compile_constraint == nullptr ||
        api->constraint_minimum_tokens == nullptr || api->constraint_budget_error == nullptr ||
        api->constraint_release == nullptr || api->prepare_rgb == nullptr ||
        api->expand_media == nullptr || api->encode_media == nullptr ||
        api->media_release == nullptr) {
        throw std::invalid_argument("Invalid model serving capability");
    }
    const auto* profile = api->profile(capability.context);
    if (profile == nullptr || view(profile->served_name).empty() || profile->context_limit < 8 ||
        profile->vocab_size < 1 || profile->base_vocab_size < 1 ||
        profile->base_vocab_size > profile->vocab_size || profile->eos_tokens.size == 0 ||
        profile->eos_tokens.data == nullptr) {
        throw std::invalid_argument("Invalid model serving profile");
    }
    return profile;
}

}

std::string_view view(SglangStringV1 value) noexcept {
    return value.size == 0 ? std::string_view{} : std::string_view(value.data, value.size);
}

SglangStringV1 bytes(std::string_view text) noexcept {
    return {text.data(), text.size()};
}

void model_status(int status, const SglangErrorV1& error) {
    if (status == SGLANG_MODEL_OK) {
        return;
    }
    const auto* message = error.message[0] == '\0' ? "Model operation failed" : error.message;
    if (status == SGLANG_MODEL_INVALID) {
        throw std::invalid_argument(message);
    }
    if (status == SGLANG_MODEL_LENGTH) {
        throw std::length_error(message);
    }
    throw std::runtime_error(message);
}

Tokenizer::Tokenizer(SglangCapabilityV1 capability)
    : capability_(capability), profile_(validated_profile(capability)) {
}

const SglangModelProfileV1& Tokenizer::profile() const noexcept {
    return *profile_;
}

const SglangModelV1& Tokenizer::api() const noexcept {
    return *static_cast<const SglangModelV1*>(capability_.api);
}

void* Tokenizer::context() const noexcept {
    return capability_.context;
}

std::optional<bool> Tokenizer::text_chat_reasoning() const noexcept {
    const auto& model = api();
    constexpr auto size =
        offsetof(SglangModelV1, text_chat_reasoning) + sizeof(SglangModelV1::text_chat_reasoning);
    if (model.struct_size < size || model.text_chat_reasoning == nullptr) {
        return std::nullopt;
    }
    return model.text_chat_reasoning(context()) != 0;
}

std::string_view Tokenizer::model_name() const noexcept {
    return view(profile_->served_name);
}

std::size_t Tokenizer::context_limit() const noexcept {
    return static_cast<std::size_t>(profile_->context_limit);
}

TokenId Tokenizer::vocab_size() const noexcept {
    return static_cast<TokenId>(profile_->vocab_size);
}

TokenId Tokenizer::base_vocab_size() const noexcept {
    return static_cast<TokenId>(profile_->base_vocab_size);
}

std::vector<TokenId> Tokenizer::encode(std::string_view input, std::size_t limit,
                                       bool split_special) const {
    std::vector<TokenId> result;
    SglangErrorV1 error{};
    const int status =
        api().encode(context(), bytes(input), limit, static_cast<int32_t>(split_special),
                     collect_tokens<TokenId>, &result, &error);
    model_status(status, error);
    return result;
}

std::vector<TokenId> Tokenizer::encode(std::string_view input,
                                       std::span<const std::size_t> boundaries,
                                       std::span<const SglangModelLiteralV1> literals) const {
    std::vector<TokenId> result;
    append_encoded_chunks(*this, result, input, std::numeric_limits<std::size_t>::max(), boundaries,
                          literals);
    return result;
}

void Tokenizer::append_encoded(std::vector<int>& output, std::string_view input, std::size_t limit,
                               std::span<const std::size_t> boundaries,
                               std::span<const SglangModelLiteralV1> literals) const {
    append_encoded_chunks(*this, output, input, limit, boundaries, literals);
}

std::string_view Tokenizer::piece(TokenId id, bool skip_special) const {
    SglangStringV1 result{};
    SglangErrorV1 error{};
    model_status(api().piece(context(), static_cast<int32_t>(id),
                             static_cast<int32_t>(skip_special), &result, &error),
                 error);
    return view(result);
}

void Tokenizer::matching_pieces(std::string_view value, std::vector<TokenId>& output) const {
    SglangErrorV1 error{};
    const int status =
        api().matching_pieces(context(), bytes(value), collect_tokens<TokenId>, &output, &error);
    model_status(status, error);
}

int collect_model_bytes(void* context, SglangStringV1 value) noexcept {
    try {
        static_cast<std::string*>(context)->append(view(value));
        return 0;
    } catch (...) {
        return 1;
    }
}

std::string Tokenizer::generation_config() const {
    std::string config;
    SglangErrorV1 error{};
    model_status(api().generation_config(context(), collect_model_bytes, &config, &error), error);
    return config;
}

ModelConstraint own_constraint(const SglangModelV1& api, SglangModelConstraintV1* constraint) {
    if (constraint == nullptr) {
        return {};
    }
    return {constraint, api.constraint_release};
}

ModelConstraint Tokenizer::compile_constraint(SglangModelConstraintKindV1 kind,
                                              std::string_view source) const {
    SglangModelConstraintV1* constraint = nullptr;
    SglangErrorV1 error{};
    const int status =
        api().compile_constraint(context(), kind, bytes(source), &constraint, &error);
    auto result = own_constraint(api(), constraint);
    model_status(status, error);
    if (!result) {
        throw std::runtime_error("Model returned no compiled output constraint");
    }
    return result;
}

int Tokenizer::minimum_tokens(const ModelConstraint& constraint) const {
    return api().constraint_minimum_tokens(constraint.get());
}

std::string_view Tokenizer::budget_error(const ModelConstraint& constraint) const {
    return view(api().constraint_budget_error(constraint.get()));
}

}
