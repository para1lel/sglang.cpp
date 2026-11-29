#pragma once

#include "sglang/server/model_client.h"

namespace sglang::server {

struct ChatParsers;

struct AnthropicCountChat {
    json::Array messages;
    ChatTools tools;
    json::OrderedObject options;
};

AnthropicCountChat anthropic_count_chat(const json::Value& value, bool reasoning_parser);
json::OrderedObject anthropic_messages_chat(const json::Value& value, ChatParsers parsers);

}
