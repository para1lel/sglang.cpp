#include "sglang/model_qwen/detail/plugin/model_state.h"

#include "sglang/model_qwen/detail/plugin/qwen_parser.h"

SglangModelParserV1::SglangModelParserV1(sglang::model_qwen::ChatOutputOptions settings)
    : options(std::move(settings)), parser(options) {
}

namespace sglang::model_qwen {
namespace {

bool chat_flag(const json::OrderedObject& chat, std::string_view key) {
    const auto* value = json::get(chat, key);
    if (value == nullptr) {
        return true;
    }
    if (const auto flag = value->boolean()) {
        return *flag;
    }
    throw std::invalid_argument("Expected a boolean for " + std::string(key));
}

void check_tool_constraint(const SglangModelOutputRequestV1& request, const ChatTools& tools,
                           bool parser_enabled) {
    const bool forced = tools.forced();
    if (!forced && (!tool_constraint_applies(tools) || (request.has_media != 0) ||
                    (request.has_constraint != 0) || !parser_enabled)) {
        return;
    }
    if (request.has_media != 0) {
        throw std::invalid_argument(
            "Decoded media chat does not support tool_choice required or a named tool");
    }
    if (request.has_constraint != 0) {
        throw std::invalid_argument(
            "tool_choice 'required' or a named tool cannot be combined with "
            "response_format, regex, or ebnf: the tool-call constraint and the output "
            "constraint cannot both be honored.");
    }
    if (!parser_enabled) {
        throw std::invalid_argument(
            "tool_choice 'required' or a named tool needs --tool-call-parser qwen3_coder");
    }
    const std::string subject =
        forced ? "tool_choice 'required' or a named tool" : "A strict tool with tool_choice auto";
    if (request.model_eos_stops == 0) {
        throw std::invalid_argument(subject + " requires model EOS stops without ignore_eos or "
                                              "stop_token_ids overrides");
    }
    if (request.has_text_stops != 0) {
        throw std::invalid_argument(subject + " cannot be combined with text stops");
    }
}

ChatOutputSink output_sink(SglangModelEventSinkV1 sink, void* context) {
    return [sink, context](const ChatOutputEvent& event) {
        const SglangModelEventV1 result{
            static_cast<int32_t>(event.kind),
            bytes(event.text),
            event.index,
            bytes(event.name),
        };
        return sink(context, &result) == 0;
    };
}

}

int prepare_output(void* instance, const SglangModelOutputRequestV1* request,
                   SglangModelOutputSinkV1 sink, void* context,
                   SglangModelConstraintV1** constraint, SglangErrorV1* error) {
    *constraint = nullptr;
    try {
        auto& state = *static_cast<State*>(instance);
        const auto chat = chat_object(request->chat);
        const bool separate = chat_flag(chat, "separate_reasoning");
        const bool stream = chat_flag(chat, "stream_reasoning");
        const auto tools = read_tools(request->tools);
        check_tool_constraint(*request, tools, state.config.tool_calls);
        SglangModelOutputOptionsV1 options{};
        std::string storage;
        std::unique_ptr<SglangModelConstraintV1, decltype(&release_constraint)> compiled(
            nullptr, release_constraint);
        if ((request->has_media == 0) && (request->has_constraint == 0)) {
            constexpr std::string_view open_suffix = "<|im_start|>assistant\n<think>\n";
            options.separate_reasoning = static_cast<int32_t>(state.config.reasoning && separate);
            options.stream_reasoning = static_cast<int32_t>(stream);
            options.prompt_has_open_think =
                static_cast<int32_t>(view(request->prompt).ends_with(open_suffix));
            if (state.config.tool_calls) {
                ChatOutputOptions schemas;
                read_chat_tools(schemas, tools.tools);
                options.tools = tool_view(tools, storage);
                if (tool_constraint_applies(tools)) {
                    compiled.reset(make_constraint(state.tool_constraints.compile(
                        state.tokenizer(), tools, options.prompt_has_open_think != 0)));
                    options.complete_truncated_calls = 1;
                }
            }
        }
        const int result = delivery(sink(context, &options), error);
        if (result == SGLANG_MODEL_OK) {
            *constraint = compiled.release();
        }
        return result;
    } catch (...) {
        return current_exception(error);
    }
}

int parser_create([[maybe_unused]] const void* instance, const SglangModelOutputOptionsV1* request,
                  SglangModelParserV1** output, SglangErrorV1* error) {
    try {
        const auto tools = read_tools(request->tools);
        ChatOutputOptions options;
        options.separate_reasoning = request->separate_reasoning != 0;
        options.stream_reasoning = request->stream_reasoning != 0;
        options.prompt_has_open_think = request->prompt_has_open_think != 0;
        options.complete_truncated_calls = request->complete_truncated_calls != 0;
        options.parallel_tool_calls = tools.parallel && tools.choice != ChatToolChoice::named;
        read_chat_tools(options, tools.tools);
        *output = new SglangModelParserV1(std::move(options));
        return SGLANG_MODEL_OK;
    } catch (...) {
        return current_exception(error);
    }
}

int parser_push(SglangModelParserV1* parser, SglangStringV1 text, SglangModelEventSinkV1 sink,
                void* context, SglangErrorV1* error) {
    try {
        return delivery(
            static_cast<int>(!parser->parser.push(view(text), output_sink(sink, context))), error);
    } catch (...) {
        return current_exception(error);
    }
}

int parser_finish(SglangModelParserV1* parser, int32_t end, SglangModelEventSinkV1 sink,
                  void* context, SglangErrorV1* error) {
    try {
        if (end < SGLANG_MODEL_PARSER_STOP || end > SGLANG_MODEL_PARSER_CANCEL) {
            throw std::invalid_argument("Invalid chat termination reason");
        }
        return delivery(static_cast<int>(!parser->parser.finish(static_cast<ChatEnd>(end),
                                                                output_sink(sink, context))),
                        error);
    } catch (...) {
        return current_exception(error);
    }
}

size_t parser_calls(const SglangModelParserV1* parser) {
    return parser->parser.calls();
}

void parser_release(SglangModelParserV1* parser) {
    const std::unique_ptr<SglangModelParserV1> owned(parser);
}

int separate_reasoning([[maybe_unused]] const void* instance, SglangStringV1 text,
                       SglangStringV1 name, const SglangModelReasoningSinksV1* sinks,
                       SglangErrorV1* error) {
    try {
        const auto parsed =
            separate_qwen_reasoning({.text = view(text), .parser_name = view(name)});
        if (!parsed) {
            return status(error, SGLANG_MODEL_INVALID, {});
        }
        const int result = sinks->reasoning(sinks->context, bytes(parsed->reasoning));
        return delivery(result == 0 ? sinks->content(sinks->context, bytes(parsed->text)) : result,
                        error);
    } catch (...) {
        return current_exception(error);
    }
}

int parse_tool_calls([[maybe_unused]] const void* instance, const SglangModelToolParseV1* request,
                     SglangModelEventSinkV1 sink, void* context, SglangErrorV1* error) {
    try {
        json::Value schemas;
        if (request->tools.size != 0) {
            schemas = json::parse(view(request->tools), python_request_json);
            if (schemas.array() == nullptr) {
                throw std::invalid_argument("Expected a list of chat tools");
            }
        }
        const auto parsed =
            parse_qwen_tool_calls(view(request->text), schemas.array(), view(request->parser),
                                  output_sink(sink, context));
        return parsed ? delivery(static_cast<int>(!*parsed), error)
                      : status(error, SGLANG_MODEL_INVALID, {});
    } catch (...) {
        return current_exception(error);
    }
}

}
