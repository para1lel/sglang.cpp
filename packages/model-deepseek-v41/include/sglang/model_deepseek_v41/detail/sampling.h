#pragma once

#include "sglang/model_deepseek_v41/detail/media.h"
#include "sglang/model_deepseek_v41/detail/runtime.h"

#include "sglang/model_deepseek_v41/dspark/verifier.h"

#include <memory>
#include <span>
#include <unordered_map>
#include <vector>

namespace sglang::deepseek_v41 {

struct TokenScore {
    SglangModelTokenLogprobsV1 value{};
    std::vector<SglangModelLogprobV1> alternatives;
};

struct ReplayPrefix {
    int32_t hit;
    int32_t begin;
};

struct Request {
    Request(const SglangModelRequestV1& request, ReplayPrefix prefix, uint64_t seed);

    int32_t token_at(int32_t position) const;
    int remaining() const;
    bool stops_at(int32_t token) const;
    bool has_penalties() const;
    bool allows_draft() const;
    int32_t append(int32_t token);
    void score_prompt(int32_t position, std::span<const float> logits);

    SglangModelOptionsV1 options;
    std::vector<int32_t> prompt;
    std::vector<RequestImage> images;
    std::vector<int32_t> generated;
    std::vector<int32_t> stops;
    std::vector<int32_t> labels;
    std::vector<SglangModelLogitBiasV1> biases;
    std::shared_ptr<const TokenConstraint> constraint;
    ConstraintCursor cursor;
    DraftRandom random;
    int32_t committed;
    int32_t prefix_hit;
    int32_t replay_begin;
    const void* callbacks;
    int32_t (*text_stop)(const void*, SglangModelTokensV1, int32_t);
    int32_t (*claim_completion)(const void*);
    std::unordered_map<int32_t, int32_t> history_counts;
    std::unordered_map<int32_t, int32_t> generated_counts;
    std::vector<std::unique_ptr<TokenScore>> prompt_scores;
};

class Sampler {
  public:
    bool distribution(Request& request, std::span<const float> logits, std::span<float> result);
    int32_t sample(Request& request, std::span<const float> logits);

  private:
    std::vector<float> adjusted_;
    std::vector<int32_t> ordering_;
    std::vector<float> probabilities_;
};

struct LogprobSelection {
    int32_t token;
    size_t top;
};

std::unique_ptr<TokenScore> logprob(std::span<const float> logits, LogprobSelection selection);
std::vector<double> label_logprobs(std::span<const float> logits, std::span<const int32_t> tokens);

}
