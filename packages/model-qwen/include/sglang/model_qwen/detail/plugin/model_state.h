#pragma once

#include "sglang/abi/model.h"
#include "sglang/decoder_constraint.h"
#include "sglang/decoder_media.h"
#include "sglang/model_qwen/detail/plugin/chat_output.h"
#include "sglang/model_qwen/detail/plugin/chat_template.h"

#include <filesystem>
#include <list>
#include <mutex>

namespace sglang::model_qwen {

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

class QwenToolConstraints {
  public:
    std::shared_ptr<const TokenConstraint> compile(const SglangTokenizerV2& api,
                                                   SglangTokenizerHandleV2* tokenizer,
                                                   const ChatTools& tools,
                                                   bool prompt_has_open_think);

  private:
    struct Entry {
        std::string spec;
        std::shared_ptr<const TokenConstraint> constraint;
    };
    std::mutex mutex_;
    std::list<Entry> entries_;
};

struct State {
    State(Settings settings, SglangCapabilityV1 tokenizer_cap, const void* owner);
    ~State();
    State(const State&) = delete;
    State& operator=(const State&) = delete;
    State(State&&) = delete;
    State& operator=(State&&) = delete;

    const SglangTokenizerV2& tokenizer_api() const;
    SglangTokenizerHandleV2* tokenizer_handle() const;
    const ChatTemplate& chat_template() const;
    const std::string& generation_config() const;
    std::string profile_json() const;

    Settings config;
    SglangCapabilityV1 tokenizer;
    const void* owner;
    SglangModelScalarProfileV2 profile;
    QwenToolConstraints tool_constraints;
    mutable std::once_flag tokenizer_loaded;
    mutable SglangTokenizerHandleV2* tok_handle = nullptr;
    mutable std::once_flag template_loaded;
    mutable std::unique_ptr<const ChatTemplate> chat;
    mutable std::once_flag generation_config_loaded;
    mutable std::string config_json;
};

std::unique_ptr<State> create_model(Settings config, SglangCapabilityV1 tokenizer_cap,
                                    const void* owner);
std::string_view view(SglangStringV1 value) noexcept;
SglangStringV1 bytes(std::string_view value) noexcept;
int32_t status(SglangErrorV1* error, int32_t code, std::string_view message) noexcept;
int32_t current_exception(SglangErrorV1* error) noexcept;
int32_t delivery(int result, SglangErrorV1* error) noexcept;
bool tool_constraint_applies(const ChatTools& tools);
void normalize_template_options(json::OrderedObject& chat);
bool is_template_option(std::string_view key);
DecoderMediaLayout media_layout(const SglangMediaPartV2& part);

int32_t qwen_tokenize(State& st, SglangStringV1 text, size_t max_tokens, uint32_t flags,
                      const SglangTokenLiteralV2* literals, size_t literal_count,
                      SglangTokenSinkV2 sink, void* sink_ctx, SglangErrorV1* err);
int32_t qwen_detokenize_piece(State& st, int32_t token_id, int32_t skip_special,
                              SglangStringV1* out, SglangErrorV1* err);
int32_t qwen_chat_op(State& st, int32_t op, const SglangModelChatOpV2* req,
                     SglangModelChatSinkV2 sink, void* sink_ctx, SglangModelChatResultV2* out,
                     SglangErrorV1* err);
void qwen_constraint_release(SglangConstraintHandleV2* constraint) noexcept;
int32_t qwen_parser_create(const SglangModelOutputOptionsV2* options, SglangModelParserV2** out,
                           SglangErrorV1* err);
int32_t qwen_parser_push(SglangModelParserV2* parser, SglangStringV1 chunk, int32_t finish_mode,
                         SglangModelEventSinkV2 sink, void* sink_ctx, size_t* calls_out,
                         SglangErrorV1* err);
void qwen_parser_release(SglangModelParserV2* parser) noexcept;
int32_t qwen_media_prepare(State& st, int32_t op, const SglangModelMediaPrepV2* req,
                           SglangModelMediaPrepSinkV2 sink, void* sink_ctx, SglangErrorV1* err);
}
