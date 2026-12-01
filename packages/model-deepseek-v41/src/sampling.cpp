#include "sglang/model_deepseek_v41/detail/ordinary_sampling.h"
#include "sglang/model_deepseek_v41/detail/sampling.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace sglang::deepseek_v41 {
namespace {

constexpr float forbidden = -std::numeric_limits<float>::infinity();

bool valid_token(int32_t token) {
    return token >= 0 && token < vocabulary;
}

std::vector<int32_t> copy_tokens(SglangModelTokensV1 tokens) {
    const std::span values(tokens.data, tokens.size);
    if (!std::ranges::all_of(values, valid_token))
        throw std::invalid_argument("Token ID falls outside the DeepSeek vocabulary");
    return {values.begin(), values.end()};
}

bool within(double value, std::pair<double, double> interval) {
    return std::isfinite(value) && value >= interval.first && value <= interval.second;
}

void validate_options(const SglangModelOptionsV1& options, size_t prompt) {
    if (prompt == 0 || prompt > max_positions || options.max_new_tokens < 0 ||
        static_cast<size_t>(options.max_new_tokens) > max_positions - prompt ||
        options.min_new_tokens < 0 || options.min_new_tokens > options.max_new_tokens ||
        (options.stop_token_id != -1 && !valid_token(options.stop_token_id)) ||
        (options.mtp_steps != 0 && options.mtp_steps != draft_block_size))
        throw std::invalid_argument("Invalid DeepSeek context length or generation budget");
    if (options.generated_top_logprobs < -1 || options.generated_top_logprobs > 20 ||
        (options.score_prompt != 0 &&
         (options.generated_top_logprobs < 0 || options.prompt_logprob_start < 0 ||
          static_cast<size_t>(options.prompt_logprob_start) >= prompt)))
        throw std::invalid_argument("Invalid DeepSeek logprob options");
    if (!std::isfinite(options.temperature) || options.temperature < 0 ||
        !within(options.top_p, {0, 1}) || options.top_p == 0 || !within(options.min_p, {0, 1}) ||
        (options.top_k != -1 && options.top_k < 1) || !within(options.frequency_penalty, {-2, 2}) ||
        !within(options.presence_penalty, {-2, 2}) || !within(options.repetition_penalty, {0, 2}) ||
        options.repetition_penalty == 0)
        throw std::invalid_argument("Invalid DeepSeek sampling configuration");
}

float score_logit(std::span<const float> values, int token, double normalization) {
    const double result = values[token] - normalization;
    return static_cast<float>(
        std::max(result, -static_cast<double>(std::numeric_limits<float>::max())));
}

double log_normalization(std::span<const float> logits) {
    const auto maximum = *std::ranges::max_element(logits);
    if (!std::isfinite(maximum))
        throw std::runtime_error("Target logits have no finite probability mass");
    double total = 0;
    for (const float logit : logits)
        total += std::exp(static_cast<double>(logit) - maximum);
    if (!std::isfinite(total))
        throw std::runtime_error("Target logits contain a nonfinite value");
    return maximum + std::log(total);
}

void adjust(const Request& request, std::span<float> logits) {
    const auto& options = request.options;
    if (options.repetition_penalty != 1) {
        for (const auto& [token, ignored] : request.history_counts) {
            static_cast<void>(ignored);
            auto& value = logits[token];
            value = static_cast<float>(value < 0 ? value * options.repetition_penalty
                                                 : value / options.repetition_penalty);
        }
    }
    for (const auto& [token, occurrences] : request.generated_counts) {
        const auto penalty = options.presence_penalty + (occurrences * options.frequency_penalty);
        logits[token] -= static_cast<float>(penalty);
    }
    for (const auto& bias : request.biases)
        logits[bias.token_id] += bias.bias;
    if (request.generated.size() < static_cast<size_t>(options.min_new_tokens)) {
        logits[eos_id] = forbidden;
        if (options.stop_token_id >= 0)
            logits[options.stop_token_id] = forbidden;
        for (const auto stop : request.stops)
            logits[stop] = forbidden;
    }
}

bool ranked_before(std::span<const float> logits, int32_t left, int32_t right) {
    return logits[left] > logits[right] || (logits[left] == logits[right] && left < right);
}

float softmax_weight(float value, float maximum, double temperature) {
    return static_cast<float>(std::exp((static_cast<double>(value) - maximum) / temperature));
}

}

Request::Request(const SglangModelRequestV1& request, ReplayPrefix prefix, uint64_t seed)
    : options(request.options), prompt(copy_tokens(request.prompt)),
      stops(copy_tokens(options.additional_stop_token_ids)),
      labels(copy_tokens(options.label_token_ids)), random{seed, 0}, committed(prefix.begin),
      prefix_hit(prefix.hit), replay_begin(prefix.begin), callbacks(request.callback_context),
      text_stop(request.text_stop), claim_completion(request.claim_completion) {
    validate_options(options, prompt.size());
    if (request.media != nullptr || replay_begin < 0 || replay_begin > prefix_hit ||
        prefix_hit >= static_cast<int32_t>(prompt.size()))
        throw std::invalid_argument("Invalid DeepSeek text prefill admission");
    const std::span input_biases(options.logit_bias, options.logit_bias_count);
    for (const auto bias : input_biases) {
        if (!valid_token(bias.token_id) || !std::isfinite(bias.bias))
            throw std::invalid_argument("Invalid DeepSeek logit bias");
        biases.push_back(bias);
    }
    if (options.constraint != nullptr) {
        constraint = native_constraint(options.constraint).value;
        if (options.max_new_tokens < constraint->minimum_tokens())
            throw std::invalid_argument(constraint->budget_error());
    }
    if (options.repetition_penalty != 1) {
        for (const auto token : prompt)
            ++history_counts[token];
    }
    if (options.score_prompt != 0)
        prompt_scores.reserve(prompt.size() - static_cast<size_t>(options.prompt_logprob_start) -
                              1);
}

int32_t Request::token_at(int32_t position) const {
    if (position < 0)
        return padding_id;
    const auto index = static_cast<size_t>(position);
    return index < prompt.size() ? prompt[index] : generated[index - prompt.size()];
}

int Request::remaining() const {
    return options.max_new_tokens - static_cast<int32_t>(generated.size());
}

bool Request::stops_at(int32_t token) const {
    return (options.ignore_eos == 0 && token == eos_id) || token == options.stop_token_id ||
           std::ranges::find(stops, token) != stops.end();
}

bool Request::has_penalties() const {
    return options.frequency_penalty != 0 || options.presence_penalty != 0 ||
           options.repetition_penalty != 1;
}

bool Request::allows_draft() const {
    return options.mtp_steps == draft_block_size && remaining() >= draft_block_size + 1 &&
           !constraint && !has_penalties() && biases.empty() &&
           generated.size() >= static_cast<size_t>(options.min_new_tokens);
}

int32_t Request::append(int32_t token) {
    generated.push_back(token);
    if (options.repetition_penalty != 1)
        ++history_counts[token];
    if (options.frequency_penalty != 0 || options.presence_penalty != 0)
        ++generated_counts[token];
    int32_t finish = SGLANG_MODEL_FINISH_NONE;
    if (constraint && cursor.commit(token, *constraint, remaining())) {
        finish = SGLANG_MODEL_FINISH_CONSTRAINT;
    } else if (stops_at(token)) {
        finish = SGLANG_MODEL_FINISH_STOP;
    } else if (remaining() == 0) {
        finish = SGLANG_MODEL_FINISH_LENGTH;
    }
    if (text_stop != nullptr) {
        const int32_t result = text_stop(callbacks, {&token, 1},
                                         static_cast<int32_t>(finish != SGLANG_MODEL_FINISH_NONE));
        if (result == 1)
            finish = SGLANG_MODEL_FINISH_STOP;
        if (result < 0)
            finish = SGLANG_MODEL_FINISH_ABORTED;
    }
    return finish;
}

void Request::score_prompt(int32_t position, std::span<const float> logits) {
    prompt_scores.push_back(
        logprob(logits, {prompt[position], static_cast<size_t>(options.generated_top_logprobs)}));
}

bool Sampler::distribution(Request& request, std::span<const float> logits,
                           std::span<float> result) {
    const auto& options = request.options;
    if (request.has_penalties() || !request.biases.empty() ||
        request.generated.size() < static_cast<size_t>(options.min_new_tokens)) {
        adjusted_.assign(logits.begin(), logits.end());
        adjust(request, adjusted_);
        logits = adjusted_;
    }
    if (request.constraint) {
        request.cursor.candidates(*request.constraint, request.remaining());
        ordering_ = request.cursor.ids();
    } else {
        ordering_.resize(vocabulary);
        std::iota(ordering_.begin(), ordering_.end(), 0);
    }
    const auto ranked = [logits](int32_t left, int32_t right) {
        return ranked_before(logits, left, right);
    };
    if (ordering_.empty())
        return false;
    const int32_t best = *std::ranges::min_element(ordering_, ranked);
    const float maximum = logits[best];
    if (!std::isfinite(maximum))
        return false;
    std::ranges::fill(result, 0);
    if (options.temperature == 0) {
        result[best] = 1;
        return true;
    }
    const size_t k = options.top_k > 0 ? static_cast<size_t>(options.top_k) : ordering_.size();
    if (k < ordering_.size()) {
        std::nth_element(ordering_.begin(), ordering_.begin() + static_cast<ptrdiff_t>(k),
                         ordering_.end(), ranked);
        ordering_.resize(k);
    }
    const double temperature = std::max(options.temperature, 1e-5);
    double total = 0;
    for (const auto token : ordering_) {
        result[token] = softmax_weight(logits[token], maximum, temperature);
        total += result[token];
    }
    if (total <= 0 || !std::isfinite(total))
        return false;
    if (options.top_p < 1) {
        std::ranges::sort(ordering_, ranked);
        const double limit = total * options.top_p;
        total = 0;
        for (const auto token : ordering_) {
            if (total >= limit)
                result[token] = 0;
            total += result[token];
        }
    }
    double retained = 0;
    for (const auto token : ordering_) {
        if (result[token] < options.min_p)
            result[token] = 0;
        retained += result[token];
    }
    for (const auto token : ordering_)
        result[token] = static_cast<float>(result[token] / retained);
    return true;
}

int32_t Sampler::sample(Request& request, std::span<const float> logits) {
    if (request.options.temperature == 0 && !request.constraint && !request.has_penalties() &&
        request.biases.empty() &&
        request.generated.size() >= static_cast<size_t>(request.options.min_new_tokens)) {
        const auto best = std::ranges::max_element(logits);
        return std::isfinite(*best) ? static_cast<int32_t>(best - logits.begin()) : -1;
    }
    probabilities_.resize(vocabulary);
    if (!distribution(request, logits, probabilities_))
        return -1;
    if (request.options.temperature == 0)
        return static_cast<int32_t>(std::ranges::max_element(probabilities_) -
                                    probabilities_.begin());
    auto draw = request.random.uniform();
    int32_t last = -1;
    for (int32_t token = 0; token < vocabulary; ++token) {
        const float probability = probabilities_[token];
        if (probability <= 0)
            continue;
        draw -= probability;
        if (draw <= 0)
            return token;
        last = token;
    }
    return last;
}

int32_t finish_ordinary_sample(Sampler& sampler, Request& request, const OrdinarySample& sample,
                               int32_t token, std::span<const float> fallback_logits) {
    if (token == ordinary_sample_host)
        return sampler.sample(request, fallback_logits);
    if (token >= 0 && !sample.greedy)
        ++request.random.counter;
    return token;
}

std::unique_ptr<TokenScore> logprob(std::span<const float> logits, LogprobSelection selection) {
    const auto [token, top] = selection;
    auto score = std::make_unique<TokenScore>();
    const auto normalization = log_normalization(logits);
    if (top > 0) {
        std::vector<int32_t> order(logits.size());
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(
            order.begin(), order.begin() + static_cast<ptrdiff_t>(top), order.end(),
            [logits](int32_t left, int32_t right) { return ranked_before(logits, left, right); });
        score->alternatives.reserve(top);
        for (size_t i = 0; i < top; ++i)
            score->alternatives.push_back({order[i], score_logit(logits, order[i], normalization)});
    }
    score->value = {
        {token, score_logit(logits, token, normalization)},
        score->alternatives.data(),
        score->alternatives.size(),
    };
    return score;
}

std::vector<double> label_logprobs(std::span<const float> logits, std::span<const int32_t> tokens) {
    const auto normalization = log_normalization(logits);
    std::vector<double> scores;
    scores.reserve(tokens.size());
    for (const auto token : tokens)
        scores.push_back(score_logit(logits, token, normalization));
    return scores;
}

}
