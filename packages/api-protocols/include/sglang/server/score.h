#pragma once

#include "sglang/server/batch_client.h"
#include "sglang/server/model_client.h"

#include <cstddef>
#include <string_view>

namespace sglang::server {

class Socket;

namespace score_detail {

inline constexpr std::size_t max_score_items = 1024;
inline constexpr std::size_t max_score_text_bytes =
    static_cast<const std::size_t>(static_cast<long>(8 * 1024) * 1024);

bool consume(std::size_t& remaining, std::size_t count, std::size_t repetitions = 1);

std::vector<double> probabilities(const std::vector<double>& logprobs, double temperature,
                                  bool normalize);

}

struct ScoreRequest {
    std::vector<BatchPrompt> prompts;
    std::string model;
    double temperature;
    bool apply_softmax;
    bool return_token_logprobs;
};

class ScoreValidationError : public std::invalid_argument {
  public:
    using std::invalid_argument::invalid_argument;
};

ScoreRequest parse_score_request(std::string_view body, const Tokenizer& tokenizer);
std::string score_response(const ScoreRequest& request, const std::vector<DecoderResult>& results);
void serve_score(const Socket& connection, const BatchService& service, int slot,
                 const Tokenizer& tokenizer, std::string_view body);

}
