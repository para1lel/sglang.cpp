#pragma once

#include "sglang/api_tokenization.h"
#include "sglang/server/model_client.h"

#include <stdexcept>

namespace sglang::server {

inline constexpr std::string_view tokenization_bad_request = "400 Bad Request";

struct TokenizationRequestError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct TokenizationReply {
    SglangTokenizationSinkV1 sink;
    void* context;

    int json(std::string_view status, std::string_view body) const;
    int error(std::string_view status, std::string_view type, std::string_view message) const;
};

bool boolean_option(const json::Value* value, std::string_view field, bool fallback = true);
int detokenize(const TokenizationReply& reply, const Tokenizer& tokenizer,
               const json::Object& body);

extern const SglangApiTokenizationV1 tokenizer_api;

}
