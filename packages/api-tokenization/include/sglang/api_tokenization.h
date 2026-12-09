#pragma once
#include <string>
#include <string_view>
namespace sglang::server {
class Tokenizer;
enum class TokenizationRoute { none, tokenize, detokenize, anthropic_count };
struct TokenizationReply {
    std::string status, json, error_type, error_message;
};
TokenizationReply respond_tokenization(const Tokenizer& tokenizer, TokenizationRoute route,
                                       std::string_view body);
}
