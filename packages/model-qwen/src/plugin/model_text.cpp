#include "sglang/model_qwen/detail/plugin/model_state.h"

#include "sglang/model_qwen/detail/plugin/qwen_serving_profile.h"

namespace sglang::model_qwen {
namespace {

template <typename F> int guard(SglangErrorV1* err, F&& fn) noexcept {
    try {
        return std::forward<F>(fn)();
    } catch (...) {
        return current_exception(err);
    }
}

const SglangModelProfileV1* profile(void* inst) {
    return &static_cast<State*>(inst)->profile;
}

int generation_config(void* inst, SglangModelByteSinkV1 sink, void* out, SglangErrorV1* err) {
    return guard(err, [&] {
        return delivery(sink(out, bytes(static_cast<State*>(inst)->generation_config())), err);
    });
}

int encode(void* inst, SglangStringV1 text, size_t limit, int32_t split,
           SglangModelTokenSinkV1 sink, void* out, SglangErrorV1* err) {
    return guard(err, [&] {
        const auto toks =
            static_cast<State*>(inst)->tokenizer().encode(view(text), limit, split != 0);
        return delivery(sink(out, ids(toks)), err);
    });
}

int piece(void* inst, int32_t tok, int32_t skip, SglangStringV1* out, SglangErrorV1* err) {
    return guard(err, [&] {
        *out = bytes(static_cast<State*>(inst)->tokenizer().piece(tok, skip != 0));
        return SGLANG_MODEL_OK;
    });
}

int matching_pieces(void* inst, SglangStringV1 text, SglangModelTokenSinkV1 sink, void* out,
                    SglangErrorV1* err) {
    return guard(err, [&] {
        std::vector<TokenId> m;
        static_cast<State*>(inst)->tokenizer().matching_pieces(view(text), m);
        return delivery(sink(out, ids(m)), err);
    });
}

int normalize_chat([[maybe_unused]] const void* model, SglangStringV1 text,
                   SglangModelByteSinkV1 sink, void* out, SglangErrorV1* err) {
    return guard(err, [&] {
        auto chat = chat_object(text);
        normalize_template_options(chat);
        return delivery(sink(out, bytes(model_wire_json(std::move(chat)))), err);
    });
}

int is_chat_template_option([[maybe_unused]] const void* model, SglangStringV1 key) {
    return static_cast<int>(is_template_option(view(key)));
}

int select_chat_tools([[maybe_unused]] const void* model, SglangStringV1 text,
                      SglangModelToolsSinkV1 sink, void* out, SglangErrorV1* err) {
    return guard(err, [&] {
        std::string storage;
        const auto r = tool_view(select_qwen_chat_tools(chat_object(text)), storage);
        return delivery(sink(out, &r), err);
    });
}

int render_chat_with_retention(void* inst, SglangStringV1 text, int32_t input,
                               const SglangModelToolsV1* tools, SglangModelByteSinkV1 sink,
                               void* out, size_t* ret, SglangErrorV1* err) {
    return guard(err, [&] {
        if (input < SGLANG_MODEL_CHAT_TEMPLATE || input > SGLANG_MODEL_CHAT_OPENAI_RAW)
            throw std::invalid_argument("Invalid model chat input");
        const auto chat = chat_object(text);
        const auto& fmt = static_cast<State*>(inst)->chat_template();
        const auto kind = static_cast<ChatInput>(input);
        const auto sel = tools == nullptr ? select_qwen_chat_tools(chat) : read_tools(*tools);
        if (kind == ChatInput::openai || kind == ChatInput::openai_raw) {
            std::vector<std::size_t> bounds;
            const auto rendered = fmt.render(chat, kind, sel, &bounds, ret);
            std::string_view rem(rendered);
            std::size_t off = 0;
            for (const std::size_t b : bounds) {
                const auto chunk = rem.substr(0, b - off);
                if (sink(out, bytes(chunk)) != 0)
                    return delivery(1, err);
                rem.remove_prefix(chunk.size());
                off = b;
            }
            return delivery(sink(out, bytes(rem)), err);
        }
        return delivery(sink(out, bytes(fmt.render(chat, kind, sel, nullptr, ret))), err);
    });
}

int render_chat(void* inst, SglangStringV1 text, int32_t input, const SglangModelToolsV1* tools,
                SglangModelByteSinkV1 sink, void* out, SglangErrorV1* err) {
    return render_chat_with_retention(inst, text, input, tools, sink, out, nullptr, err);
}

int compile_constraint(void* inst, int32_t kind, SglangStringV1 src, SglangModelConstraintV1** out,
                       SglangErrorV1* err) {
    return guard(err, [&] {
        const auto& tok = static_cast<State*>(inst)->tokenizer();
        std::shared_ptr<const TokenConstraint> c;
        if (kind == SGLANG_MODEL_EBNF)
            c = TokenConstraint::compile(tok, view(src));
        else if (kind == SGLANG_MODEL_REGEX)
            c = TokenConstraint::compile_regex(tok, view(src));
        else if (kind == SGLANG_MODEL_JSON_SCHEMA)
            c = TokenConstraint::compile_json_schema(tok,
                                                     json::parse(view(src), python_request_json));
        else
            throw std::invalid_argument("Invalid model constraint kind");
        *out = make_constraint(std::move(c));
        return SGLANG_MODEL_OK;
    });
}

int32_t constraint_minimum_tokens(const SglangModelConstraintV1* c) {
    SglangQwenConstraintV1 info{};
    c->borrow(c, &info);
    return info.minimum_tokens;
}

SglangStringV1 constraint_budget_error(const SglangModelConstraintV1* c) {
    SglangQwenConstraintV1 info{};
    c->borrow(c, &info);
    return bytes(info.budget_error);
}

void constraint_release(SglangModelConstraintV1* c) {
    if (c != nullptr)
        c->borrow = nullptr;
    release_constraint(c);
}

int encode_media(void* inst, const SglangModelMediaPartV1* media, size_t n, int (*canc)(void*),
                 void* ctx, SglangModelMediaV1** out, SglangErrorV1* err) {
    const auto& rt = static_cast<State*>(inst)->runtime;
    return rt.encode_media != nullptr
               ? rt.encode_media(rt.context, media, n, canc, ctx, out, err)
               : status(err, SGLANG_MODEL_ERROR, "Model vision encoder is unavailable");
}

int run_generate(void* inst, const SglangPluginArgsV1* args, SglangErrorV1* err) {
    const auto& rt = static_cast<State*>(inst)->runtime;
    return rt.run_generate != nullptr
               ? rt.run_generate(rt.context, args, err)
               : status(err, SGLANG_MODEL_ERROR, "Model generation is unavailable");
}
}

const SglangModelV1& model_api() noexcept {
    static constexpr SglangModelV1 api{
        sizeof(SglangModelV1),
        profile,
        generation_config,
        encode,
        piece,
        matching_pieces,
        normalize_chat,
        is_chat_template_option,
        select_chat_tools,
        render_chat,
        prepare_output,
        parser_create,
        parser_push,
        parser_finish,
        parser_calls,
        parser_release,
        separate_reasoning,
        parse_tool_calls,
        compile_constraint,
        constraint_minimum_tokens,
        constraint_budget_error,
        constraint_release,
        prepare_rgb,
        expand_media,
        encode_media,
        media_count,
        media_info,
        media_release,
        run_generate,
        [](const void* inst) {
            const void* id = static_cast<const State*>(inst)->runtime.identity;
            return id != nullptr ? id : inst;
        },
        [](const void* inst) -> int32_t {
            return static_cast<const State*>(inst)->config.text_chat_reasoning;
        },
        render_chat_with_retention,
        nullptr,
    };
    return api;
}
}
