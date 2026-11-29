#pragma once

#include "sglang/server/model_client.h"

#include <mutex>

namespace sglang {
struct DecoderOptions;
}

namespace sglang::server {

class BatchService;
class Socket;
class VisionCompletion;

class CompletionTokenizer {
  public:
    explicit CompletionTokenizer(SglangCapabilityV1 model);
    ~CompletionTokenizer();
    CompletionTokenizer(const CompletionTokenizer&) = delete;
    CompletionTokenizer& operator=(const CompletionTokenizer&) = delete;
    CompletionTokenizer(CompletionTokenizer&&) = delete;
    CompletionTokenizer& operator=(CompletionTokenizer&&) = delete;
    const Tokenizer& get() const noexcept;
    const ChatTemplate& chat_template() const noexcept;
    const DecoderOptions& chat_sampling_defaults() const;
    ChatParsers chat_parsers() const noexcept;

  private:
    Tokenizer tokenizer_;
    ChatTemplate chat_template_;
    mutable std::once_flag sampling_loaded_;
    mutable std::unique_ptr<const DecoderOptions> sampling_defaults_;
};

void complete(const Socket& connection, const BatchService& service, int slot,
              std::string_view body);
void complete(const Socket& connection, const BatchService& service, int slot,
              const CompletionTokenizer& tokenizer, std::string_view body);
void complete_chat(const Socket& connection, const BatchService& service, int slot,
                   const CompletionTokenizer& tokenizer, std::string_view body,
                   VisionCompletion* vision = nullptr);
void complete_messages(const Socket& connection, const BatchService& service, int slot,
                       const CompletionTokenizer& tokenizer, std::string_view body,
                       VisionCompletion* vision);
void write_error(const Socket& connection, std::string_view status, const char* message);

}
