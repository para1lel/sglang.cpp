#include "sglang/model_deepseek_v41/detail/runtime.h"

#include "sglang/json.h"
#include "sglang/server/deepseek_v41_protocol.h"

#include <stdexcept>
#include <type_traits>
#include <utility>

namespace sglang::deepseek_v41 {
namespace {

const SglangModelProfileV1* serving_profile(void* const instance) {
    return &static_cast<Runtime*>(instance)->profile;
}

int generation_config(void* const instance, SglangModelByteSinkV1 sink, void* output,
                      SglangErrorV1* error) {
    try {
        const auto& config = static_cast<Runtime*>(instance)->generation_defaults;
        return deliver(sink(output, bytes(config)), error);
    } catch (...) {
        return exception_status(error);
    }
}

int encode(void* const instance, SglangStringV1 text, size_t limit, int32_t split_special,
           SglangModelTokenSinkV1 sink, void* output, SglangErrorV1* error) {
    try {
        const auto& tokenizer = static_cast<Runtime*>(instance)->tokenizer;
        const auto tokens = tokenizer.encode(view(text), limit, split_special != 0);
        return deliver(
            sink(output, {reinterpret_cast<const int32_t*>(tokens.data()), tokens.size()}), error);
    } catch (...) {
        return exception_status(error);
    }
}

int encode_excluding(void* const instance, SglangStringV1 text, size_t limit,
                     const SglangModelLiteralV1* literals, size_t count,
                     SglangModelTokenSinkV1 sink, void* output, SglangErrorV1* error) {
    try {
        const auto& tokenizer = static_cast<Runtime*>(instance)->tokenizer;
        std::vector<std::pair<size_t, size_t>> ranges;
        ranges.reserve(count);
        for (const auto& range : std::span(literals, count))
            ranges.emplace_back(range.begin, range.end);
        const auto tokens = tokenizer.encode_excluding(view(text), limit, ranges);
        return deliver(
            sink(output, {reinterpret_cast<const int32_t*>(tokens.data()), tokens.size()}), error);
    } catch (...) {
        return exception_status(error);
    }
}

int piece(void* const instance, int32_t token, int32_t skip_special, SglangStringV1* output,
          SglangErrorV1* error) {
    try {
        const auto& tokenizer = static_cast<Runtime*>(instance)->tokenizer;
        *output = bytes(tokenizer.piece(token, skip_special != 0));
        return SGLANG_MODEL_OK;
    } catch (...) {
        return exception_status(error);
    }
}

int matching_pieces(void* const instance, SglangStringV1 input, SglangModelTokenSinkV1 sink,
                    void* output, SglangErrorV1* error) {
    try {
        const auto& tokenizer = static_cast<Runtime*>(instance)->tokenizer;
        std::vector<TokenId> tokens;
        tokenizer.matching_pieces(view(input), tokens);
        return deliver(
            sink(output, {reinterpret_cast<const int32_t*>(tokens.data()), tokens.size()}), error);
    } catch (...) {
        return exception_status(error);
    }
}

std::shared_ptr<const TokenConstraint> compile(const Tokenizer& tokenizer, int32_t kind,
                                               std::string_view source) {
    switch (kind) {
    case SGLANG_MODEL_EBNF:
        return TokenConstraint::compile(tokenizer, source);
    case SGLANG_MODEL_REGEX:
        return TokenConstraint::compile_regex(tokenizer, source);
    case SGLANG_MODEL_JSON_SCHEMA:
        return TokenConstraint::compile_json_schema(tokenizer, json::parse(source));
    default:
        throw std::invalid_argument("Invalid DeepSeek output constraint kind");
    }
}

int compile_constraint(void* const instance, int32_t kind, SglangStringV1 source,
                       SglangModelConstraintV1** output, SglangErrorV1* error) {
    try {
        const auto& tokenizer = static_cast<Runtime*>(instance)->tokenizer;
        auto* owner = new NativeConstraint(compile(tokenizer, kind, view(source)));
        *output = &owner->handle;
        return SGLANG_MODEL_OK;
    } catch (...) {
        return exception_status(error);
    }
}

int32_t minimum_tokens(const SglangModelConstraintV1* constraint) {
    return native_constraint(constraint).value->minimum_tokens();
}

SglangStringV1 budget_error(const SglangModelConstraintV1* constraint) {
    return bytes(native_constraint(constraint).value->budget_error());
}

void release_constraint(SglangModelConstraintV1* constraint) {
    const std::unique_ptr<NativeConstraint> owner(reinterpret_cast<NativeConstraint*>(constraint));
}

int media_error(SglangErrorV1* error) {
    return set_model_error(error, SGLANG_MODEL_INVALID,
                           "DeepSeek-V4.1-Flash serving accepts text inputs");
}

int prepare_rgb([[maybe_unused]] auto* instance, [[maybe_unused]] const SglangModelRgbV1* rgb,
                [[maybe_unused]] SglangModelPreparedMediaSinkV1 sink, [[maybe_unused]] auto* output,
                SglangErrorV1* error) {
    return media_error(error);
}

int expand_media([[maybe_unused]] const void* instance, SglangModelTokensV1 input,
                 [[maybe_unused]] const SglangModelMediaPartV1* parts, size_t count,
                 SglangModelTokenSinkV1 sink, void* output, SglangErrorV1* error) {
    if (count != 0)
        return media_error(error);
    return deliver(sink(output, input), error);
}

int encode_media([[maybe_unused]] auto* instance,
                 [[maybe_unused]] const SglangModelMediaPartV1* parts, size_t count,
                 [[maybe_unused]] int (*cancel)(void*), [[maybe_unused]] auto* context,
                 SglangModelMediaV1** output, SglangErrorV1* error) {
    *output = nullptr;
    return count == 0 ? SGLANG_MODEL_OK : media_error(error);
}

size_t media_count(const SglangModelMediaV1* media) {
    return media == nullptr ? 0 : media->count(media);
}

const SglangModelMediaInfoV1* media_info(const SglangModelMediaV1* media, size_t index) {
    return media == nullptr ? nullptr : media->info(media, index);
}

void media_release(SglangModelMediaV1* media) {
    if (media != nullptr)
        media->release(media);
}

}

NativeConstraint::NativeConstraint(std::shared_ptr<const TokenConstraint> constraint)
    : value(std::move(constraint)) {
}

static_assert(std::is_standard_layout_v<NativeConstraint>);

const NativeConstraint& native_constraint(const SglangModelConstraintV1* handle) noexcept {
    return *reinterpret_cast<const NativeConstraint*>(handle);
}

const SglangModelV1& serving_api() noexcept {
    static const SglangModelV1 api{
        .struct_size = sizeof(SglangModelV1),
        .profile = serving_profile,
        .generation_config = generation_config,
        .encode = encode,
        .piece = piece,
        .matching_pieces = matching_pieces,
        .normalize_chat = normalize_chat,
        .is_chat_template_option = is_chat_template_option,
        .select_chat_tools = select_chat_tools,
        .render_chat = render_chat,
        .prepare_output = prepare_output,
        .parser_create = parser_create,
        .parser_push = parser_push,
        .parser_finish = parser_finish,
        .parser_calls = parser_calls,
        .parser_release = parser_release,
        .separate_reasoning = separate_reasoning,
        .parse_tool_calls = parse_tool_calls,
        .compile_constraint = compile_constraint,
        .constraint_minimum_tokens = minimum_tokens,
        .constraint_budget_error = budget_error,
        .constraint_release = release_constraint,
        .prepare_rgb = prepare_rgb,
        .expand_media = expand_media,
        .encode_media = encode_media,
        .media_count = media_count,
        .media_info = media_info,
        .media_release = media_release,
        .run_generate = nullptr,
        .instance_identity = identity,
        .text_chat_reasoning = text_chat_reasoning,
        .render_chat_with_retention = render_chat_with_retention,
        .render_chat_with_literals = render_chat_with_literals,
        .encode_excluding = encode_excluding,
    };
    return api;
}

}
