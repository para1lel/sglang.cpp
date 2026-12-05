#pragma once

#include "sglang/json.h"
#include "sglang/model_api.h"

#include <functional>
#include <limits>
#include <memory>
#include <span>

namespace sglang::server {

using TokenId = std::uint32_t;
using ModelConstraint = std::shared_ptr<const SglangModelConstraintV1>;
using ModelMedia = std::shared_ptr<const SglangModelMediaV1>;

std::string_view view(SglangStringV1 value) noexcept;
SglangStringV1 bytes(std::string_view text) noexcept;
void model_status(int status, const SglangErrorV1& error);

json::Value parse_chat_arguments(std::string_view arguments, const json::ParseOptions& syntax);
std::string_view trim_chat_text(std::string_view text);
std::string chat_template_json(const json::Value& value, bool compact = false);
std::string model_json(const json::Value& value);

enum class ChatInput { checkpoint_template, http, openai, openai_raw };
enum class ChatToolChoice { none, automatic, required, named };

struct ChatTools {
    json::Array tools;
    ChatToolChoice choice = ChatToolChoice::automatic;
    bool parallel = true;
    bool strict = false;
};

struct ChatParsers {
    bool reasoning = false;
    bool tool_calls = false;
};

struct ChatOutputOptions {
    ChatTools tools;
    bool separate_reasoning = false;
    bool stream_reasoning = true;
    bool prompt_has_open_think = false;
    bool complete_truncated_calls = false;

    bool enabled() const;
    bool accepts_tool_calls(std::size_t calls) const;
};

enum class ChatOutputKind { content, reasoning, tool_call };
enum class ChatEnd { stop, length, cancel };

struct ChatOutputEvent {
    ChatOutputKind kind;
    std::string_view text;
    std::size_t index = 0;
    std::string_view name;
};

struct SeparatedReasoning {
    std::string reasoning;
    std::string text;
};

using ChatOutputSink = std::function<bool(const ChatOutputEvent&)>;

class Tokenizer {
  public:
    explicit Tokenizer(SglangCapabilityV1 capability);

    const SglangModelProfileV1& profile() const noexcept;
    const SglangModelV1& api() const noexcept;
    void* context() const noexcept;
    std::string_view model_name() const noexcept;
    std::size_t context_limit() const noexcept;
    std::optional<bool> text_chat_reasoning() const noexcept;
    TokenId vocab_size() const noexcept;
    TokenId base_vocab_size() const noexcept;

    std::vector<TokenId> encode(std::string_view input,
                                std::size_t limit = std::numeric_limits<std::size_t>::max(),
                                bool split_special = false) const;
    std::vector<TokenId> encode(std::string_view input, std::span<const std::size_t> boundaries,
                                std::span<const SglangModelLiteralV1> literals =
                                    std::span<const SglangModelLiteralV1>{}) const;
    void append_encoded(std::vector<int>& output, std::string_view input, std::size_t limit,
                        std::span<const std::size_t> boundaries,
                        std::span<const SglangModelLiteralV1> literals =
                            std::span<const SglangModelLiteralV1>{}) const;
    std::string_view piece(TokenId id, bool skip_special = false) const;
    void matching_pieces(std::string_view value, std::vector<TokenId>& output) const;
    std::string generation_config() const;
    ModelConstraint compile_constraint(SglangModelConstraintKindV1 kind,
                                       std::string_view source) const;
    int minimum_tokens(const ModelConstraint& constraint) const;
    std::string_view budget_error(const ModelConstraint& constraint) const;

  private:
    SglangCapabilityV1 capability_;
    const SglangModelProfileV1* profile_;
};

class ChatTemplate {
  public:
    explicit ChatTemplate(const Tokenizer& model);
    std::string render(const json::OrderedObject& chat, ChatInput input,
                       const ChatTools* tools = nullptr,
                       std::vector<std::size_t>* boundaries = nullptr) const;
    std::string render(const json::OrderedObject& chat, ChatInput input, const ChatTools* tools,
                       std::vector<std::size_t>* boundaries, std::size_t* retention_boundary,
                       std::vector<SglangModelLiteralV1>* literals = nullptr) const;
    std::string render(const json::OrderedObject& chat, ChatInput input,
                       const ChatTools& tools) const;
    ChatInput text_chat_input(const json::OrderedObject& chat, bool logprobs) const;
    json::OrderedObject normalize(const json::OrderedObject& chat) const;
    bool is_option(std::string_view key) const;
    ChatTools select_tools(const json::OrderedObject& chat) const;
    ModelConstraint prepare_output(const json::OrderedObject& chat, std::string_view prompt,
                                   const ChatTools& tools, bool media, bool constrained,
                                   bool model_eos, bool text_stops,
                                   ChatOutputOptions& output) const;

  private:
    const Tokenizer* model_;
};

class ChatOutputParser {
  public:
    ChatOutputParser(const Tokenizer& model, const ChatOutputOptions& options);
    ~ChatOutputParser();
    ChatOutputParser(const ChatOutputParser&) = delete;
    ChatOutputParser& operator=(const ChatOutputParser&) = delete;
    ChatOutputParser(ChatOutputParser&&) = delete;
    ChatOutputParser& operator=(ChatOutputParser&&) = delete;
    bool push(std::string_view text, const ChatOutputSink& sink);
    bool finish(ChatEnd end, const ChatOutputSink& sink);
    std::size_t calls() const;

  private:
    const SglangModelV1& api_;
    SglangModelParserV1* parser_ = nullptr;
};

}
