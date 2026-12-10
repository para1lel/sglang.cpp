#pragma once
#include "sglang/abi/model.h"
#include "sglang/json.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace sglang::serving_http {

using TokenId = std::uint32_t;

struct OwnedModelConstraint {
    const SglangModelV2* api = nullptr;
    void* ctx = nullptr;
    SglangConstraintHandleV2* handle = nullptr;
    std::int32_t minimum_tokens = 0;
    std::string budget_error;
    OwnedModelConstraint(const SglangModelV2* a, void* c, SglangConstraintHandleV2* h,
                         const SglangConstraintInfoV2& info);
    ~OwnedModelConstraint();
    OwnedModelConstraint(const OwnedModelConstraint&) = delete;
    OwnedModelConstraint& operator=(const OwnedModelConstraint&) = delete;
    OwnedModelConstraint(OwnedModelConstraint&&) = delete;
    OwnedModelConstraint& operator=(OwnedModelConstraint&&) = delete;
};

struct OwnedModelMedia {
    const SglangModelV2* api = nullptr;
    SglangModelMediaV2* handle = nullptr;
    SglangModelMediaViewV2 view{};
    OwnedModelMedia(const SglangModelV2* a, SglangModelMediaV2* h, SglangModelMediaViewV2 v);
    ~OwnedModelMedia();
    OwnedModelMedia(const OwnedModelMedia&) = delete;
    OwnedModelMedia& operator=(const OwnedModelMedia&) = delete;
    OwnedModelMedia(OwnedModelMedia&&) = delete;
    OwnedModelMedia& operator=(OwnedModelMedia&&) = delete;
};

using ModelConstraint = std::shared_ptr<const OwnedModelConstraint>;
using ModelMedia = std::shared_ptr<const OwnedModelMedia>;

struct ModelProfile {
    std::string checkpoint;
    std::string served_name;
    std::string model_type;
    std::string architecture;
    std::string reasoning_parser;
    std::string tool_call_parser;
    std::string load_format;
    std::string weight_version;
    std::string accelerator;
    std::int32_t model_kind = SGLANG_MODEL_KIND_STANDARD;
    std::int32_t vocab_size = 0;
    std::int32_t base_vocab_size = 0;
    std::int32_t context_limit = 0;
    std::vector<std::int32_t> eos_tokens;
    std::uint64_t feature_flags = 0;

    bool has_image_understanding() const noexcept;
    bool has_audio_understanding() const noexcept;
    bool supports_inline_system() const noexcept;
    bool use_model_sampling_defaults() const noexcept;
    bool reasoning_enabled() const noexcept;
    bool tool_calls_enabled() const noexcept;
};

std::string_view view(SglangStringV1 v) noexcept;
SglangStringV1 bytes(std::string_view s) noexcept;
void model_status(int st, const SglangErrorV1& e);
json::Value parse_chat_arguments(std::string_view args, const json::ParseOptions& syn);
std::string_view trim_chat_text(std::string_view t);
std::string chat_template_json(const json::Value& v, bool cmp = false);
std::string model_json(const json::Value& v);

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
    bool accepts_tool_calls(std::size_t n) const;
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
    explicit Tokenizer(SglangCapabilityV1 c);
    const ModelProfile& profile() const noexcept;
    const SglangModelV2& api() const noexcept;
    void* context() const noexcept;
    std::string_view model_name() const noexcept;
    std::size_t context_limit() const noexcept;
    std::optional<bool> text_chat_reasoning() const noexcept;
    TokenId vocab_size() const noexcept;
    TokenId base_vocab_size() const noexcept;
    std::vector<TokenId> encode(std::string_view in,
                                std::size_t lim = std::numeric_limits<std::size_t>::max(),
                                bool split = false) const;
    using Lits = std::span<const SglangTokenLiteralV2>;
    std::vector<TokenId> encode(std::string_view in, std::span<const std::size_t> bnd,
                                Lits lits = Lits{}) const;
    void append_encoded(std::vector<int>& out, std::string_view in, std::size_t lim,
                        std::span<const std::size_t> bnd, Lits lits = Lits{}) const;
    std::string_view piece(TokenId id, bool skip = false) const;
    void matching_pieces(std::string_view v, std::vector<TokenId>& out) const;
    std::string query_json(const char* topic) const;
    std::string generation_config() const;
    ModelConstraint compile_constraint(std::int32_t kind, std::string_view src) const;
    static int minimum_tokens(const ModelConstraint& c);
    static std::string_view budget_error(const ModelConstraint& c);

  private:
    SglangCapabilityV1 capability_;
    ModelProfile profile_;
};

class ChatTemplate {
  public:
    explicit ChatTemplate(const Tokenizer& m);
    std::string render(const json::OrderedObject& c, ChatInput i, const ChatTools* t = nullptr,
                       std::vector<std::size_t>* b = nullptr) const;
    std::string render(const json::OrderedObject& chat, ChatInput in, const ChatTools* tools,
                       std::vector<std::size_t>* bnd, std::size_t* ret,
                       std::vector<SglangTokenLiteralV2>* lits = nullptr) const;
    std::string render(const json::OrderedObject& c, ChatInput i, const ChatTools& t) const;
    ChatInput text_chat_input(const json::OrderedObject& chat, bool lp) const;
    json::OrderedObject normalize(const json::OrderedObject& chat) const;
    bool is_option(std::string_view k) const;
    ChatTools select_tools(const json::OrderedObject& chat) const;
    ModelConstraint prepare_output(const json::OrderedObject& chat, std::string_view pr,
                                   const ChatTools& tools, bool media, bool constrained,
                                   bool model_eos, bool stops, ChatOutputOptions& out) const;

  private:
    const Tokenizer* model_;
};

class ChatOutputParser {
  public:
    ChatOutputParser(const Tokenizer& m, const ChatOutputOptions& o);
    ~ChatOutputParser();
    ChatOutputParser(const ChatOutputParser&) = delete;
    ChatOutputParser& operator=(const ChatOutputParser&) = delete;
    ChatOutputParser(ChatOutputParser&&) = delete;
    ChatOutputParser& operator=(ChatOutputParser&&) = delete;
    bool push(std::string_view t, const ChatOutputSink& sink);
    bool finish(ChatEnd end, const ChatOutputSink& sink);
    std::size_t calls() const;

  private:
    const SglangModelV2& api_;
    SglangModelParserV2* parser_ = nullptr;
    std::size_t calls_ = 0;
};

struct AnthropicCountChat {
    json::Array messages;
    ChatTools tools;
    json::OrderedObject options;
};

AnthropicCountChat anthropic_count_chat(const json::Value& value, bool reasoning_parser);
json::OrderedObject anthropic_messages_chat(const json::Value& value, ChatParsers parsers);

inline constexpr std::array completion_ordered_members{
    json::OrderedMember{.key = "response_format", .root_only = true},
    json::OrderedMember{"logit_bias"},
};
inline constexpr std::array native_generate_ordered_members{json::OrderedMember{"logit_bias"}};
inline constexpr json::ParseOptions completion_json{
    .wide_integers = true,
    .ordered_members = completion_ordered_members,
};
inline constexpr json::ParseOptions native_generate_json{
    .ordered_members = native_generate_ordered_members,
};
inline constexpr json::ParseOptions python_request_json{
    .ordered = true,
    .last_key_wins = true,
    .wide_integers = true,
    .float_range = json::FloatRange::allow_underflow_and_overflow,
};
inline constexpr json::ParseOptions tool_history_json{
    .ordered = true,
    .last_key_wins = true,
    .float_range = json::FloatRange::allow_underflow,
};

namespace detail {
enum class IntegerSeparators { single, repeated };
struct IntegerText {
    std::string_view significant;
    std::size_t digit_count;
    bool negative;
};
std::optional<IntegerText> scan_integer_text(std::string_view t,
                                             IntegerSeparators seps = IntegerSeparators::single);
}

namespace request_validation {
[[noreturn]] void invalid(std::string_view f, std::string_view m);
bool optional_bool(const json::Value* v, std::string_view f, bool fb = false);
}

const json::Value* supplied(const json::OrderedObject& fs, std::string_view k);
bool python_whitespace(char32_t p);
bool chat_truthy(const json::Value& v);
std::optional<bool> chat_boolean(const json::Value& v);
std::optional<double> chat_number(const json::Value& v);
void validate_chat_generation(const json::OrderedObject& body, const Tokenizer& m);
json::Value normalize_tokenization_tool_schema(const json::Value& v, std::size_t idx);

}
