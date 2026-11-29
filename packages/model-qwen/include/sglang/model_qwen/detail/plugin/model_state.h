#pragma once

#include "sglang/decoder_constraint.h"
#include "sglang/model_api.h"
#include "sglang/model_qwen/detail/plugin/chat_output.h"
#include "sglang/model_qwen/detail/plugin/chat_template.h"

#include <list>
#include <mutex>

struct SglangModelParserV1 {
    explicit SglangModelParserV1(sglang::model_qwen::ChatOutputOptions settings);
    sglang::model_qwen::ChatOutputOptions options;
    sglang::model_qwen::ChatOutputParser parser;
};

namespace sglang::model_qwen {

SglangModelConstraintV1* make_constraint(std::shared_ptr<const TokenConstraint> constraint);
void release_constraint(const SglangModelConstraintV1* constraint) noexcept;

inline constexpr json::ParseOptions python_request_json{
    .ordered = true,
    .last_key_wins = true,
    .wide_integers = true,
    .float_range = json::FloatRange::allow_underflow_and_overflow,
};

struct Settings {
    std::filesystem::path checkpoint;
    std::string accelerator;
    bool use_model_sampling = true;
    bool reasoning = false;
    bool tool_calls = false;
    bool text_chat_reasoning = true;
};

struct RuntimeCalls {
    void* context = nullptr;
    int (*encode_media)(void*, const SglangModelMediaPartV1*, size_t, int (*)(void*), void*,
                        SglangModelMediaV1**, SglangErrorV1*) = nullptr;
    int (*run_generate)(const void*, const SglangPluginArgsV1*, SglangErrorV1*) = nullptr;
    const void* identity = nullptr;
};

class QwenToolConstraints {
  public:
    std::shared_ptr<const TokenConstraint>
    compile(const Tokenizer& tokenizer, const ChatTools& tools, bool prompt_has_open_think);

  private:
    struct Entry {
        std::string pattern;
        TriggeredConstraintMode mode;
        bool parallel;
        bool prompt_has_open_think;
        std::shared_ptr<const TokenConstraint> constraint;
    };
    std::mutex mutex_;
    std::list<Entry> entries_;
};

struct State {
    State(Settings settings, RuntimeCalls calls);
    const Tokenizer& tokenizer() const;
    const ChatTemplate& chat_template() const;
    const std::string& generation_config() const;

    Settings config;
    RuntimeCalls runtime;
    SglangModelProfileV1 profile;
    QwenToolConstraints tool_constraints;
    mutable std::once_flag tokenizer_loaded;
    mutable std::unique_ptr<const Tokenizer> tokens;
    mutable std::once_flag template_loaded;
    mutable std::unique_ptr<const ChatTemplate> chat;
    mutable std::once_flag generation_config_loaded;
    mutable std::string config_json;
};

std::unique_ptr<State> create_model(Settings config, RuntimeCalls runtime = RuntimeCalls{});
const SglangModelV1& model_api() noexcept;
std::string_view view(SglangStringV1 value) noexcept;
SglangStringV1 bytes(std::string_view value) noexcept;
SglangModelTokensV1 ids(const std::vector<TokenId>& tokens) noexcept;
int status(SglangErrorV1* error, int code, std::string_view message) noexcept;
int current_exception(SglangErrorV1* error) noexcept;
int delivery(int result, SglangErrorV1* error) noexcept;
json::OrderedObject chat_object(SglangStringV1 value);
ChatTools read_tools(const SglangModelToolsV1& tools);
SglangModelToolsV1 tool_view(const ChatTools& tools, std::string& storage);
bool tool_constraint_applies(const ChatTools& tools);
void normalize_template_options(json::OrderedObject& chat);
bool is_template_option(std::string_view key);

int prepare_output(void* instance, const SglangModelOutputRequestV1* request,
                   SglangModelOutputSinkV1 sink, void* context,
                   SglangModelConstraintV1** constraint, SglangErrorV1* error);
int parser_create(const void* instance, const SglangModelOutputOptionsV1* request,
                  SglangModelParserV1** output, SglangErrorV1* error);
int parser_push(SglangModelParserV1* parser, SglangStringV1 text, SglangModelEventSinkV1 sink,
                void* context, SglangErrorV1* error);
int parser_finish(SglangModelParserV1* parser, int32_t end, SglangModelEventSinkV1 sink,
                  void* context, SglangErrorV1* error);
size_t parser_calls(const SglangModelParserV1* parser);
void parser_release(SglangModelParserV1* parser);
int separate_reasoning(const void* instance, SglangStringV1 text, SglangStringV1 name,
                       const SglangModelReasoningSinksV1* sinks, SglangErrorV1* error);
int parse_tool_calls(const void* instance, const SglangModelToolParseV1* request,
                     SglangModelEventSinkV1 sink, void* context, SglangErrorV1* error);

int prepare_rgb(void* instance, const SglangModelRgbV1* input, SglangModelPreparedMediaSinkV1 sink,
                void* output, SglangErrorV1* error);
int expand_media(const void* instance, SglangModelTokensV1 prompt,
                 const SglangModelMediaPartV1* media, size_t count, SglangModelTokenSinkV1 sink,
                 void* output, SglangErrorV1* error);
size_t media_count(const SglangModelMediaV1* media);
const SglangModelMediaInfoV1* media_info(const SglangModelMediaV1* media, size_t index);
void media_release(SglangModelMediaV1* media);

}
