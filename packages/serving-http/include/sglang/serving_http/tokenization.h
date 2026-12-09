#pragma once
#include <string>
#include <string_view>

namespace sglang::serving_http {

class Tokenizer;

enum class TokenizationRoute { none, tokenize, detokenize, anthropic_count };

struct TokenizationReply {
    std::string status;
    std::string json;
    std::string error_type;
    std::string error_message;
};

TokenizationReply respond_tokenization(const Tokenizer& tokenizer, TokenizationRoute route,
                                       std::string_view body);

}
