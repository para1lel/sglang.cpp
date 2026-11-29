#pragma once

#include "sglang/server/model_client.h"

namespace sglang::server {

class EventStream;
class Socket;
struct CompletionUsage;

class AnthropicMessages {
  public:
    AnthropicMessages(const Socket& connection, EventStream& stream, bool streaming,
                      std::size_t prompt_tokens, std::string_view model);

    void admit(std::size_t cached_tokens);
    bool accept(const ChatOutputEvent& delta);
    void finish(std::string_view reason, std::size_t output_tokens, std::size_t cached_tokens);
    void fail(std::string_view type, const char* message);

  private:
    bool start(bool failed = false);
    bool event(std::string_view kind, json::OrderedObject fields = json::OrderedObject{});
    bool close_block();
    bool open_block(ChatOutputKind kind, const json::OrderedObject& block);
    bool tool(const ChatOutputEvent& delta);
    json::OrderedObject message(json::Array content) const;
    json::OrderedObject usage(CompletionUsage usage) const;

    const Socket* connection_;
    EventStream* stream_;
    bool streaming_;
    std::size_t prompt_tokens_;
    std::string_view model_;
    std::string id_;
    std::string thinking_;
    std::string text_;
    json::Array tools_;
    std::optional<ChatOutputKind> block_;
    bool started_ = false;
    std::size_t index_ = 0;
    std::size_t cached_tokens_ = 0;
};

}
