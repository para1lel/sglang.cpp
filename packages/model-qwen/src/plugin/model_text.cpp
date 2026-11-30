#include "sglang/model_qwen/detail/plugin/model_state.h"

#include "sglang/model_qwen/detail/plugin/qwen_serving_profile.h"

namespace sglang::model_qwen {
namespace {

const SglangModelProfileV1* profile(void* instance) {
    return &static_cast<State*>(instance)->profile;
}

int generation_config(void* instance, SglangModelByteSinkV1 sink, void* output,
                      SglangErrorV1* error) {
    try {
        const auto& config = static_cast<State*>(instance)->generation_config();
        return delivery(sink(output, bytes(config)), error);
    } catch (...) {
        return current_exception(error);
    }
}

int encode(void* instance, SglangStringV1 text, size_t limit, int32_t split_special,
           SglangModelTokenSinkV1 sink, void* output, SglangErrorV1* error) {
    try {
        const auto tokens = static_cast<State*>(instance)->tokenizer().encode(view(text), limit,
                                                                              split_special != 0);
        return delivery(sink(output, ids(tokens)), error);
    } catch (...) {
        return current_exception(error);
    }
}

int piece(void* instance, int32_t token, int32_t skip_special, SglangStringV1* output,
          SglangErrorV1* error) {
    try {
        *output = bytes(static_cast<State*>(instance)->tokenizer().piece(token, skip_special != 0));
        return SGLANG_MODEL_OK;
    } catch (...) {
        return current_exception(error);
    }
}

int matching_pieces(void* instance, SglangStringV1 text, SglangModelTokenSinkV1 sink, void* output,
                    SglangErrorV1* error) {
    try {
        std::vector<TokenId> matches;
        static_cast<State*>(instance)->tokenizer().matching_pieces(view(text), matches);
        return delivery(sink(output, ids(matches)), error);
    } catch (...) {
        return current_exception(error);
    }
}

int normalize_chat([[maybe_unused]] const void* instance, SglangStringV1 text,
                   SglangModelByteSinkV1 sink, void* output, SglangErrorV1* error) {
    try {
        auto chat = chat_object(text);
        normalize_template_options(chat);
        const auto normalized = model_wire_json(std::move(chat));
        return delivery(sink(output, bytes(normalized)), error);
    } catch (...) {
        return current_exception(error);
    }
}

int is_chat_template_option([[maybe_unused]] const void* instance, SglangStringV1 key) {
    return static_cast<int>(is_template_option(view(key)));
}

int select_chat_tools([[maybe_unused]] const void* instance, SglangStringV1 text,
                      SglangModelToolsSinkV1 sink, void* output, SglangErrorV1* error) {
    try {
        const auto tools = select_qwen_chat_tools(chat_object(text));
        std::string storage;
        const auto result = tool_view(tools, storage);
        return delivery(sink(output, &result), error);
    } catch (...) {
        return current_exception(error);
    }
}

int render_chat_with_retention(void* instance, SglangStringV1 text, int32_t input,
                               const SglangModelToolsV1* tools, SglangModelByteSinkV1 sink,
                               void* output, size_t* retention_boundary, SglangErrorV1* error) {
    try {
        if (input < SGLANG_MODEL_CHAT_TEMPLATE || input > SGLANG_MODEL_CHAT_OPENAI_RAW) {
            throw std::invalid_argument("Invalid model chat input");
        }
        const auto chat = chat_object(text);
        const auto& format = static_cast<State*>(instance)->chat_template();
        const auto kind = static_cast<ChatInput>(input);
        const auto selection = tools == nullptr ? select_qwen_chat_tools(chat) : read_tools(*tools);
        if (kind == ChatInput::openai || kind == ChatInput::openai_raw) {
            std::vector<std::size_t> boundaries;
            const auto rendered =
                format.render(chat, kind, selection, &boundaries, retention_boundary);
            std::string_view pending(rendered);
            std::size_t offset = 0;
            for (const std::size_t boundary : boundaries) {
                const auto chunk = pending.substr(0, boundary - offset);
                if (sink(output, bytes(chunk)) != 0) {
                    return delivery(1, error);
                }
                pending.remove_prefix(chunk.size());
                offset = boundary;
            }
            return delivery(sink(output, bytes(pending)), error);
        }
        const auto rendered = format.render(chat, kind, selection, nullptr, retention_boundary);
        return delivery(sink(output, bytes(rendered)), error);
    } catch (...) {
        return current_exception(error);
    }
}

int render_chat(void* instance, SglangStringV1 text, int32_t input, const SglangModelToolsV1* tools,
                SglangModelByteSinkV1 sink, void* output, SglangErrorV1* error) {
    return render_chat_with_retention(instance, text, input, tools, sink, output, nullptr, error);
}

int compile_constraint(void* instance, int32_t kind, SglangStringV1 source,
                       SglangModelConstraintV1** output, SglangErrorV1* error) {
    try {
        const auto& tokenizer = static_cast<State*>(instance)->tokenizer();
        std::shared_ptr<const TokenConstraint> constraint;
        switch (kind) {
        case SGLANG_MODEL_EBNF:
            constraint = TokenConstraint::compile(tokenizer, view(source));
            break;
        case SGLANG_MODEL_REGEX:
            constraint = TokenConstraint::compile_regex(tokenizer, view(source));
            break;
        case SGLANG_MODEL_JSON_SCHEMA:
            constraint = TokenConstraint::compile_json_schema(
                tokenizer, json::parse(view(source), python_request_json));
            break;
        default:
            throw std::invalid_argument("Invalid model constraint kind");
        }
        *output = make_constraint(std::move(constraint));
        return SGLANG_MODEL_OK;
    } catch (...) {
        return current_exception(error);
    }
}

int32_t constraint_minimum_tokens(const SglangModelConstraintV1* constraint) {
    SglangQwenConstraintV1 info{};
    constraint->borrow(constraint, &info);
    return info.minimum_tokens;
}

SglangStringV1 constraint_budget_error(const SglangModelConstraintV1* constraint) {
    SglangQwenConstraintV1 info{};
    constraint->borrow(constraint, &info);
    return bytes(info.budget_error);
}

void constraint_release(SglangModelConstraintV1* constraint) {
    release_constraint(constraint);
}

int encode_media(void* instance, const SglangModelMediaPartV1* media, size_t count,
                 int (*cancelled)(void*), void* context, SglangModelMediaV1** output,
                 SglangErrorV1* error) {
    const auto& runtime = static_cast<State*>(instance)->runtime;
    if (runtime.encode_media == nullptr) {
        return status(error, SGLANG_MODEL_ERROR, "Model vision encoder is unavailable");
    }
    return runtime.encode_media(runtime.context, media, count, cancelled, context, output, error);
}

int run_generate(void* instance, const SglangPluginArgsV1* args, SglangErrorV1* error) {
    const auto& runtime = static_cast<State*>(instance)->runtime;
    if (runtime.run_generate == nullptr) {
        return status(error, SGLANG_MODEL_ERROR, "Model generation is unavailable");
    }
    return runtime.run_generate(runtime.context, args, error);
}

}

const SglangModelV1& model_api() noexcept {
    static constexpr SglangModelV1 api{
        .struct_size = sizeof(SglangModelV1),
        .profile = profile,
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
        .constraint_minimum_tokens = constraint_minimum_tokens,
        .constraint_budget_error = constraint_budget_error,
        .constraint_release = constraint_release,
        .prepare_rgb = prepare_rgb,
        .expand_media = expand_media,
        .encode_media = encode_media,
        .media_count = media_count,
        .media_info = media_info,
        .media_release = media_release,
        .run_generate = run_generate,
        .instance_identity =
            [](const void* instance) {
                const void* identity = static_cast<const State*>(instance)->runtime.identity;
                return identity != nullptr ? identity : instance;
            },
        .text_chat_reasoning = [](const void* instance) -> int32_t {
            return static_cast<const State*>(instance)->config.text_chat_reasoning;
        },
        .render_chat_with_retention = render_chat_with_retention,
    };
    return api;
}

}
