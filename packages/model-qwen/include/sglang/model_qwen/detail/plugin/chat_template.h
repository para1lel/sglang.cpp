#pragma once

#include "sglang/json.h"

namespace sglang::model_qwen {

enum class ChatInput { checkpoint_template, http, openai, openai_raw };

enum class ChatToolChoice { none, automatic, required, named };

struct ChatTools {
    json::Array tools;
    ChatToolChoice choice = ChatToolChoice::automatic;
    bool parallel = true;
    bool strict = false;

    bool forced() const;
};

json::Value parse_chat_arguments(std::string_view arguments, const json::ParseOptions& syntax);
std::string chat_template_json(const json::Value& value, bool compact = false);
std::string model_wire_json(const json::Value& value);
std::string_view trim_chat_text(std::string_view text);

class ChatTemplate {
  public:
    virtual ~ChatTemplate();
    ChatTemplate(const ChatTemplate&);
    ChatTemplate& operator=(const ChatTemplate&);
    ChatTemplate(ChatTemplate&&) noexcept;
    ChatTemplate& operator=(ChatTemplate&&) noexcept;
    virtual std::string render(const json::OrderedObject& chat, ChatInput input) const = 0;
    virtual std::string render(const json::OrderedObject& chat, ChatInput input,
                               const ChatTools& selection,
                               std::vector<std::size_t>* boundaries = nullptr,
                               std::size_t* retention_boundary = nullptr) const = 0;

  protected:
    ChatTemplate();
};

}
