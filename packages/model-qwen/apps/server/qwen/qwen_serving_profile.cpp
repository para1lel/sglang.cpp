#include "sglang/model_qwen/detail/plugin/model_state.h"

#include <algorithm>

namespace sglang::model_qwen {

bool is_template_option(std::string_view key) {
    return key == "enable_thinking" || key == "preserve_thinking" || key == "reasoning_effort" ||
           key == "add_vision_id";
}

void normalize_template_options(json::OrderedObject& chat) {
    const auto kwargs = std::find_if(chat.begin(), chat.end(), [](const auto& field) {
        return field.first == "chat_template_kwargs";
    });
    if (kwargs == chat.end()) {
        return;
    }
    if (kwargs->second.is_null()) {
        chat.erase(kwargs);
        return;
    }
    const auto* object = kwargs->second.ordered_object();
    if (object == nullptr) {
        throw std::invalid_argument("Expected a chat_template_kwargs object");
    }
    auto settings = *object;
    chat.erase(kwargs);
    for (auto& [key, value] : settings) {
        if (!is_template_option(key)) {
            throw std::invalid_argument("Unsupported chat_template_kwargs option");
        }
        if (json::get(chat, key) == nullptr) {
            chat.emplace_back(std::move(key), std::move(value));
        }
    }
}

}
