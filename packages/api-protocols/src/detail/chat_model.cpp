#include "sglang/server/json_options.h"

#include "sglang/api_protocols/detail/model_client_internal.h"

#include <exception>
#include <utility>

namespace sglang::server {

namespace {

struct PromptDelivery {
    std::string text;
    std::vector<std::size_t>* boundaries;
    std::vector<SglangModelLiteralV1>* literals;
};

int deliver_prompt(void* context, SglangStringV1 chunk) noexcept {
    auto& delivery = *static_cast<PromptDelivery*>(context);
    try {
        if (delivery.boundaries != nullptr && !delivery.text.empty()) {
            delivery.boundaries->push_back(delivery.text.size());
        }
        delivery.text.append(view(chunk));
        return 0;
    } catch (...) {
        return 1;
    }
}

int deliver_annotated_prompt(void* context, SglangStringV1 chunk,
                             const SglangModelLiteralV1* literals, std::size_t count) noexcept {
    auto& delivery = *static_cast<PromptDelivery*>(context);
    try {
        if (count != 0) {
            delivery.literals->assign(literals, literals + count);
        }
        delivery.text.append(view(chunk));
        return 0;
    } catch (...) {
        return 1;
    }
}

SglangModelToolsV1 abi_tools(const ChatTools& tools, std::string& serialized) {
    serialized = model_json(tools.tools);
    return {
        bytes(serialized),
        static_cast<int32_t>(tools.choice),
        static_cast<int32_t>(tools.parallel),
        static_cast<int32_t>(tools.strict),
    };
}

ChatTools read_tools(const SglangModelToolsV1& tools) {
    ChatTools result;
    if (tools.tools.size != 0) {
        auto parsed = json::parse(view(tools.tools), python_request_json);
        if (parsed.array() == nullptr) {
            throw std::runtime_error("Model returned invalid chat tools");
        }
        result.tools = std::move(*parsed.array());
    }
    result.choice = static_cast<ChatToolChoice>(tools.choice);
    result.parallel = tools.parallel != 0;
    result.strict = tools.strict != 0;
    return result;
}

int collect_tools(void* context, const SglangModelToolsV1* tools) noexcept {
    try {
        *static_cast<ChatTools*>(context) = read_tools(*tools);
        return 0;
    } catch (...) {
        return 1;
    }
}

int collect_options(void* context, const SglangModelOutputOptionsV1* options) noexcept {
    try {
        *static_cast<ChatOutputOptions*>(context) = {
            read_tools(options->tools),
            options->separate_reasoning != 0,
            options->stream_reasoning != 0,
            options->prompt_has_open_think != 0,
            options->complete_truncated_calls != 0,
        };
        return 0;
    } catch (...) {
        return 1;
    }
}

struct OutputDelivery {
    const ChatOutputSink* sink;
    std::exception_ptr error;
    bool rejected = false;

    bool result(int status, const SglangErrorV1& diagnostic) const {
        if (error) {
            std::rethrow_exception(error);
        }
        if (rejected) {
            return false;
        }
        model_status(status, diagnostic);
        return true;
    }
};

int deliver_output(void* context, const SglangModelEventV1* event) noexcept {
    auto& output = *static_cast<OutputDelivery*>(context);
    try {
        const ChatOutputEvent delta{
            static_cast<ChatOutputKind>(event->kind),
            view(event->text),
            event->index,
            view(event->name),
        };
        output.rejected = !(*output.sink)(delta);
        return output.rejected ? 1 : 0;
    } catch (...) {
        output.error = std::current_exception();
        return 1;
    }
}

}

bool ChatOutputOptions::enabled() const {
    return separate_reasoning || !tools.tools.empty();
}

bool ChatOutputOptions::accepts_tool_calls(std::size_t calls) const {
    return !tools.tools.empty() && (tools.parallel || calls == 0);
}

ChatTemplate::ChatTemplate(const Tokenizer& model) : model_(&model) {
}

std::string ChatTemplate::render(const json::OrderedObject& chat, ChatInput input,
                                 const ChatTools* tools,
                                 std::vector<std::size_t>* boundaries) const {
    return render(chat, input, tools, boundaries, nullptr);
}

std::string ChatTemplate::render(const json::OrderedObject& chat, ChatInput input,
                                 const ChatTools* tools, std::vector<std::size_t>* boundaries,
                                 std::size_t* retention_boundary,
                                 std::vector<SglangModelLiteralV1>* literals) const {
    const auto source = model_json(chat);
    std::string selection;
    const auto selected = tools == nullptr ? SglangModelToolsV1{} : abi_tools(*tools, selection);
    PromptDelivery prompt{{}, boundaries, literals};
    SglangErrorV1 error{};
    const auto& api = model_->api();
    const auto* selection_view = tools == nullptr ? nullptr : &selected;
    constexpr auto literal_size =
        offsetof(SglangModelV1, encode_excluding) + sizeof(SglangModelV1::encode_excluding);
    if (literals != nullptr && api.struct_size >= literal_size && api.encode_excluding != nullptr &&
        api.render_chat_with_literals != nullptr) {
        literals->clear();
        model_status(api.render_chat_with_literals(model_->context(), bytes(source),
                                                   static_cast<int32_t>(input), selection_view,
                                                   deliver_annotated_prompt, &prompt,
                                                   retention_boundary, &error),
                     error);
        return std::move(prompt.text);
    }
    constexpr auto retention_size = offsetof(SglangModelV1, render_chat_with_retention) +
                                    sizeof(SglangModelV1::render_chat_with_retention);
    const auto kind = static_cast<int32_t>(input);
    const auto status =
        retention_boundary != nullptr && api.struct_size >= retention_size &&
                api.render_chat_with_retention != nullptr
            ? api.render_chat_with_retention(model_->context(), bytes(source), kind, selection_view,
                                             deliver_prompt, &prompt, retention_boundary, &error)
            : api.render_chat(model_->context(), bytes(source), kind, selection_view,
                              deliver_prompt, &prompt, &error);
    model_status(status, error);
    return std::move(prompt.text);
}

ChatInput ChatTemplate::text_chat_input(const json::OrderedObject& chat, bool logprobs) const {
    const auto parser = model_->text_chat_reasoning();
    const auto* generation = json::get(chat, "add_generation_prompt");
    if (!parser || (generation != nullptr && generation->boolean() == false) ||
        json::get(chat, "regex") != nullptr || json::get(chat, "ebnf") != nullptr ||
        json::get(chat, "response_format") != nullptr) {
        return ChatInput::http;
    }
    const auto* separate = json::get(chat, "separate_reasoning");
    if (!*parser || (separate != nullptr && separate->boolean() == false) ||
        (separate == nullptr && logprobs)) {
        return ChatInput::openai_raw;
    }
    return ChatInput::openai;
}

std::string ChatTemplate::render(const json::OrderedObject& chat, ChatInput input,
                                 const ChatTools& tools) const {
    return render(chat, input, &tools);
}

json::OrderedObject ChatTemplate::normalize(const json::OrderedObject& chat) const {
    const auto source = model_json(chat);
    std::string normalized;
    SglangErrorV1 error{};
    model_status(model_->api().normalize_chat(model_->context(), bytes(source), collect_model_bytes,
                                              &normalized, &error),
                 error);
    auto parsed = json::parse(normalized, python_request_json);
    if (parsed.ordered_object() == nullptr) {
        throw std::runtime_error("Model returned invalid chat options");
    }
    return std::move(*parsed.ordered_object());
}

bool ChatTemplate::is_option(std::string_view key) const {
    return model_->api().is_chat_template_option(model_->context(), bytes(key)) != 0;
}

ChatTools ChatTemplate::select_tools(const json::OrderedObject& chat) const {
    const auto source = model_json(chat);
    ChatTools tools;
    SglangErrorV1 error{};
    model_status(model_->api().select_chat_tools(model_->context(), bytes(source), collect_tools,
                                                 &tools, &error),
                 error);
    return tools;
}

ModelConstraint ChatTemplate::prepare_output(const json::OrderedObject& chat,
                                             std::string_view prompt, const ChatTools& tools,
                                             bool media, bool constrained, bool model_eos,
                                             bool text_stops, ChatOutputOptions& output) const {
    const auto source = model_json(chat);
    std::string selection;
    const SglangModelOutputRequestV1 request{
        bytes(source),
        bytes(prompt),
        abi_tools(tools, selection),
        static_cast<int32_t>(media),
        static_cast<int32_t>(constrained),
        static_cast<int32_t>(model_eos),
        static_cast<int32_t>(text_stops),
    };
    SglangModelConstraintV1* constraint = nullptr;
    SglangErrorV1 error{};
    const int status = model_->api().prepare_output(model_->context(), &request, collect_options,
                                                    &output, &constraint, &error);
    auto result = own_constraint(model_->api(), constraint);
    model_status(status, error);
    return result;
}

ChatOutputParser::ChatOutputParser(const Tokenizer& model, const ChatOutputOptions& options)
    : api_(model.api()) {
    std::string selection;
    const SglangModelOutputOptionsV1 arguments{
        abi_tools(options.tools, selection),
        static_cast<int32_t>(options.separate_reasoning),
        static_cast<int32_t>(options.stream_reasoning),
        static_cast<int32_t>(options.prompt_has_open_think),
        static_cast<int32_t>(options.complete_truncated_calls),
    };
    SglangErrorV1 error{};
    const int status = api_.parser_create(model.context(), &arguments, &parser_, &error);
    if (status != SGLANG_MODEL_OK && parser_ != nullptr) {
        api_.parser_release(std::exchange(parser_, nullptr));
    }
    model_status(status, error);
    if (parser_ == nullptr) {
        throw std::runtime_error("Model returned no chat output parser");
    }
}

ChatOutputParser::~ChatOutputParser() {
    api_.parser_release(parser_);
}

bool ChatOutputParser::push(std::string_view text, const ChatOutputSink& sink) {
    OutputDelivery output{&sink, {}};
    SglangErrorV1 error{};
    const int status = api_.parser_push(parser_, bytes(text), deliver_output, &output, &error);
    return output.result(status, error);
}

bool ChatOutputParser::finish(ChatEnd end, const ChatOutputSink& sink) {
    OutputDelivery output{&sink, {}};
    SglangErrorV1 error{};
    const int status =
        api_.parser_finish(parser_, static_cast<int32_t>(end), deliver_output, &output, &error);
    return output.result(status, error);
}

std::size_t ChatOutputParser::calls() const {
    return api_.parser_calls(parser_);
}

}
