#include "sglang/model_qwen/detail/plugin/model_state.h"

#include "sglang/model_qwen/detail/plugin/qwen_parser.h"

SglangModelParserV1::SglangModelParserV1(sglang::model_qwen::ChatOutputOptions settings)
    : options(std::move(settings)), parser(options) {
}

namespace sglang::model_qwen {
namespace {

template <typename F> int guard(SglangErrorV1* err, F&& fn) noexcept {
    try {
        return std::forward<F>(fn)();
    } catch (...) {
        return current_exception(err);
    }
}

bool chat_flag(const json::OrderedObject& chat, std::string_view key) {
    const auto* v = json::get(chat, key);
    if (v == nullptr)
        return true;
    if (const auto b = v->boolean())
        return *b;
    throw std::invalid_argument("Expected a boolean for " + std::string(key));
}

void check_tool_constraint(const SglangModelOutputRequestV1& req, const ChatTools& tools,
                           bool parser_enabled) {
    const bool forced = tools.forced();
    if (!forced && (!tool_constraint_applies(tools) || req.has_media != 0 ||
                    req.has_constraint != 0 || !parser_enabled))
        return;
    if (req.has_media != 0)
        throw std::invalid_argument(
            "Decoded media chat does not support tool_choice required or a named tool");
    if (req.has_constraint != 0)
        throw std::invalid_argument(
            "tool_choice 'required' or a named tool cannot be combined with "
            "response_format, regex, or ebnf: the tool-call constraint and the output "
            "constraint cannot both be honored.");
    if (!parser_enabled)
        throw std::invalid_argument(
            "tool_choice 'required' or a named tool needs --tool-call-parser qwen3_coder");
    const std::string subj =
        forced ? "tool_choice 'required' or a named tool" : "A strict tool with tool_choice auto";
    if (req.model_eos_stops == 0)
        throw std::invalid_argument(
            subj + " requires model EOS stops without ignore_eos or stop_token_ids overrides");
    if (req.has_text_stops != 0)
        throw std::invalid_argument(subj + " cannot be combined with text stops");
}

ChatOutputSink output_sink(SglangModelEventSinkV1 sink, void* ctx) {
    return [sink, ctx](const ChatOutputEvent& e) {
        const SglangModelEventV1 r{
            static_cast<int32_t>(e.kind),
            bytes(e.text),
            e.index,
            bytes(e.name),
        };
        return sink(ctx, &r) == 0;
    };
}
}

int prepare_output(void* inst, const SglangModelOutputRequestV1* req, SglangModelOutputSinkV1 sink,
                   void* ctx, SglangModelConstraintV1** constraint, SglangErrorV1* err) {
    *constraint = nullptr;
    return guard(err, [&] {
        auto& st = *static_cast<State*>(inst);
        const auto chat = chat_object(req->chat);
        const bool sep = chat_flag(chat, "separate_reasoning");
        const bool stream = chat_flag(chat, "stream_reasoning");
        const auto tools = read_tools(req->tools);
        check_tool_constraint(*req, tools, st.config.tool_calls);
        SglangModelOutputOptionsV1 opt{};
        std::string storage;
        std::unique_ptr<SglangModelConstraintV1, decltype(&release_constraint)> compiled(
            nullptr, release_constraint);
        if (req->has_media == 0 && req->has_constraint == 0) {
            opt.separate_reasoning = static_cast<int32_t>(st.config.reasoning && sep);
            opt.stream_reasoning = static_cast<int32_t>(stream);
            opt.prompt_has_open_think = static_cast<int32_t>(
                view(req->prompt).ends_with("<|im_start|>assistant\n<think>\n"));
            if (st.config.tool_calls) {
                ChatOutputOptions schemas;
                read_chat_tools(schemas, tools.tools);
                opt.tools = tool_view(tools, storage);
                if (tool_constraint_applies(tools)) {
                    compiled.reset(make_constraint(st.tool_constraints.compile(
                        st.tokenizer(), tools, opt.prompt_has_open_think != 0)));
                    opt.complete_truncated_calls = 1;
                }
            }
        }
        const int r = delivery(sink(ctx, &opt), err);
        if (r == SGLANG_MODEL_OK)
            *constraint = compiled.release();
        return r;
    });
}

int parser_create([[maybe_unused]] const void* model, const SglangModelOutputOptionsV1* req,
                  SglangModelParserV1** out, SglangErrorV1* err) {
    return guard(err, [&] {
        const auto tools = read_tools(req->tools);
        ChatOutputOptions opt;
        opt.separate_reasoning = req->separate_reasoning != 0;
        opt.stream_reasoning = req->stream_reasoning != 0;
        opt.prompt_has_open_think = req->prompt_has_open_think != 0;
        opt.complete_truncated_calls = req->complete_truncated_calls != 0;
        opt.parallel_tool_calls = tools.parallel && tools.choice != ChatToolChoice::named;
        read_chat_tools(opt, tools.tools);
        *out = new SglangModelParserV1(std::move(opt));
        return SGLANG_MODEL_OK;
    });
}

int parser_push(SglangModelParserV1* p, SglangStringV1 text, SglangModelEventSinkV1 sink, void* ctx,
                SglangErrorV1* err) {
    return guard(err, [&] {
        return delivery(static_cast<int>(!p->parser.push(view(text), output_sink(sink, ctx))), err);
    });
}

int parser_finish(SglangModelParserV1* p, int32_t end, SglangModelEventSinkV1 sink, void* ctx,
                  SglangErrorV1* err) {
    return guard(err, [&] {
        if (end < SGLANG_MODEL_PARSER_STOP || end > SGLANG_MODEL_PARSER_CANCEL)
            throw std::invalid_argument("Invalid chat termination reason");
        return delivery(
            static_cast<int>(!p->parser.finish(static_cast<ChatEnd>(end), output_sink(sink, ctx))),
            err);
    });
}

size_t parser_calls(const SglangModelParserV1* p) {
    return p->parser.calls();
}
void parser_release(SglangModelParserV1* parser) {
    if (parser != nullptr) {
        parser->options = {};
        delete parser;
    }
}

int separate_reasoning([[maybe_unused]] const void* model, SglangStringV1 text, SglangStringV1 name,
                       const SglangModelReasoningSinksV1* sinks, SglangErrorV1* err) {
    return guard(err, [&] {
        const auto parsed =
            separate_qwen_reasoning({.text = view(text), .parser_name = view(name)});
        if (!parsed)
            return status(err, SGLANG_MODEL_INVALID, {});
        const int r = sinks->reasoning(sinks->context, bytes(parsed->reasoning));
        return delivery(r == 0 ? sinks->content(sinks->context, bytes(parsed->text)) : r, err);
    });
}

int parse_tool_calls([[maybe_unused]] const void* model, const SglangModelToolParseV1* req,
                     SglangModelEventSinkV1 sink, void* ctx, SglangErrorV1* err) {
    return guard(err, [&] {
        json::Value schemas;
        if (req->tools.size != 0) {
            schemas = json::parse(view(req->tools), python_request_json);
            if (schemas.array() == nullptr)
                throw std::invalid_argument("Expected a list of chat tools");
        }
        const auto parsed = parse_qwen_tool_calls(view(req->text), schemas.array(),
                                                  view(req->parser), output_sink(sink, ctx));
        return parsed ? delivery(static_cast<int>(!*parsed), err)
                      : status(err, SGLANG_MODEL_INVALID, {});
    });
}
}
