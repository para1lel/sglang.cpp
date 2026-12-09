#pragma once

#include "sglang/abi/tokenizer.h"
#include "sglang/decoder_constraint.h"
#include "sglang/decoder_media.h"
#include "sglang/model_api.h"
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

struct RuntimeCalls {
    void* context = nullptr;
    int (*encode_media)(void*, const SglangModelMediaPartV1*, size_t, int (*)(void*), void*,
                        SglangModelMediaV1**, SglangErrorV1*) = nullptr;
    int (*run_generate)(const void*, const SglangPluginArgsV1*, SglangErrorV1*) = nullptr;
    const void* identity = nullptr;
    SglangCapabilityV1 tokenizer{};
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
    State(Settings settings, RuntimeCalls calls);
    ~State();
    State(const State&) = delete;
    State& operator=(const State&) = delete;
    State(State&&) = delete;
    State& operator=(State&&) = delete;

    const SglangTokenizerV2& tokenizer_api() const;
    SglangTokenizerHandleV2* tokenizer_handle() const;
    const ChatTemplate& chat_template() const;
    const std::string& generation_config() const;

    Settings config;
    RuntimeCalls runtime;
    SglangModelProfileV1 profile;
    QwenToolConstraints tool_constraints;
    mutable std::once_flag tokenizer_loaded;
    mutable SglangTokenizerHandleV2* tok_handle = nullptr;
    mutable std::once_flag template_loaded;
    mutable std::unique_ptr<const ChatTemplate> chat;
    mutable std::once_flag generation_config_loaded;
    mutable std::string config_json;
};

std::unique_ptr<State> create_model(Settings config, RuntimeCalls runtime = RuntimeCalls{});
const SglangModelV1& model_api() noexcept;
std::string_view view(SglangStringV1 value) noexcept;
SglangStringV1 bytes(std::string_view value) noexcept;
int status(SglangErrorV1* error, int code, std::string_view message) noexcept;
int current_exception(SglangErrorV1* error) noexcept;
int delivery(int result, SglangErrorV1* error) noexcept;
bool tool_constraint_applies(const ChatTools& tools);
void normalize_template_options(json::OrderedObject& chat);
bool is_template_option(std::string_view key);
DecoderMediaLayout media_layout(const SglangModelMediaPartV1& part);
}
