#include "sglang/model_deepseek_v41/runtime.h"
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
bool within(double v, double lo, double hi) {
    return std::isfinite(v) && v >= lo && v <= hi;
}
bool ranked_before(std::span<const float> logits, int32_t a, int32_t b) {
    return logits[a] > logits[b] || (logits[a] == logits[b] && a < b);
}
std::vector<int32_t> copy_tokens(SglangModelTokensV1 tokens) {
    const std::span values(tokens.data, tokens.size);
    if (!std::ranges::all_of(values, valid_token))
        throw std::invalid_argument("Token ID falls outside the DeepSeek vocabulary");
    return {values.begin(), values.end()};
}
void validate_options(const SglangModelOptionsV1& o, size_t prompt) {
    if (prompt == 0 || prompt > max_positions || o.max_new_tokens < 0 ||
        static_cast<size_t>(o.max_new_tokens) > max_positions - prompt || o.min_new_tokens < 0 ||
        o.min_new_tokens > o.max_new_tokens ||
        (o.stop_token_id != -1 && !valid_token(o.stop_token_id)) ||
        (o.mtp_steps != 0 && o.mtp_steps != draft_block_size))
        throw std::invalid_argument("Invalid DeepSeek context length or generation budget");
    if (o.generated_top_logprobs < -1 || o.generated_top_logprobs > 20 ||
        (o.score_prompt != 0 && (o.generated_top_logprobs < 0 || o.prompt_logprob_start < 0 ||
                                 static_cast<size_t>(o.prompt_logprob_start) >= prompt)))
        throw std::invalid_argument("Invalid DeepSeek logprob options");
    if (!std::isfinite(o.temperature) || o.temperature < 0 || !within(o.top_p, 0, 1) ||
        o.top_p == 0 || !within(o.min_p, 0, 1) || (o.top_k != -1 && o.top_k < 1) ||
        !within(o.frequency_penalty, -2, 2) || !within(o.presence_penalty, -2, 2) ||
        !within(o.repetition_penalty, 0, 2) || o.repetition_penalty == 0)
        throw std::invalid_argument("Invalid DeepSeek sampling configuration");
}
float score_logit(std::span<const float> values, int token, double norm) {
    return static_cast<float>(
        std::max(values[token] - norm, -double{std::numeric_limits<float>::max()}));
}
double log_normalization(std::span<const float> logits) {
    const auto mx = *std::ranges::max_element(logits);
    if (!std::isfinite(mx))
        throw std::runtime_error("Target logits have no finite probability mass");
    double total = 0;
    for (const float v : logits)
        total += std::exp(static_cast<double>(v) - mx);
    if (!std::isfinite(total))
        throw std::runtime_error("Target logits contain a nonfinite value");
    return mx + std::log(total);
}
void adjust(const Request& r, std::span<float> logits) {
    const auto& o = r.options;
    if (o.repetition_penalty != 1)
        for (const auto& [tok, count] : r.history_counts) {
            static_cast<void>(count);
            logits[tok] = static_cast<float>(logits[tok] < 0 ? logits[tok] * o.repetition_penalty
                                                             : logits[tok] / o.repetition_penalty);
        }
    for (const auto& [tok, n] : r.generated_counts)
        logits[tok] -= static_cast<float>(o.presence_penalty + (n * o.frequency_penalty));
    for (const auto& b : r.biases)
        logits[b.token_id] += b.bias;
    if (r.generated.size() < static_cast<size_t>(o.min_new_tokens)) {
        logits[eos_id] = forbidden;
        if (o.stop_token_id >= 0)
            logits[o.stop_token_id] = forbidden;
        for (const auto stop : r.stops)
            logits[stop] = forbidden;
    }
}
}
Request::Request(const SglangModelRequestV1& request, ReplayPrefix prefix, uint64_t seed)
    : options(request.options), prompt(copy_tokens(request.prompt)),
      stops(copy_tokens(options.additional_stop_token_ids)),
      labels(copy_tokens(options.label_token_ids)), random{seed, 0}, committed(prefix.begin),
      prefix_hit(prefix.hit), replay_begin(prefix.begin), callbacks(request.callback_context),
      text_stop(request.text_stop), claim_completion(request.claim_completion) {
    validate_options(options, prompt.size());
    if (replay_begin < 0 || replay_begin > prefix_hit ||
        prefix_hit >= static_cast<int32_t>(prompt.size()))
        throw std::invalid_argument("Invalid DeepSeek prefill admission");
    for (const auto bias : std::span(options.logit_bias, options.logit_bias_count)) {
        if (!valid_token(bias.token_id) || !std::isfinite(bias.bias))
            throw std::invalid_argument("Invalid DeepSeek logit bias");
        biases.push_back(bias);
    }
    if (options.constraint != nullptr) {
        constraint = native_constraint(options.constraint).value;
        if (options.max_new_tokens < constraint->minimum_tokens())
            throw std::invalid_argument(constraint->budget_error());
    }
    if (options.repetition_penalty != 1)
        for (const auto token : prompt)
            ++history_counts[token];
    if (options.score_prompt != 0)
        prompt_scores.reserve(prompt.size() - static_cast<size_t>(options.prompt_logprob_start) -
                              1);
}
int32_t Request::token_at(int32_t pos) const {
    if (pos < 0)
        return padding_id;
    const auto i = static_cast<size_t>(pos);
    return i < prompt.size() ? prompt[i] : generated[i - prompt.size()];
}
int Request::remaining() const {
    return options.max_new_tokens - static_cast<int32_t>(generated.size());
}
bool Request::stops_at(int32_t t) const {
    return (options.ignore_eos == 0 && t == eos_id) || t == options.stop_token_id ||
           std::ranges::find(stops, t) != stops.end();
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
    if (constraint && cursor.commit(token, *constraint, remaining()))
        finish = SGLANG_MODEL_FINISH_CONSTRAINT;
    else if (stops_at(token))
        finish = SGLANG_MODEL_FINISH_STOP;
    else if (remaining() == 0)
        finish = SGLANG_MODEL_FINISH_LENGTH;
    if (text_stop != nullptr) {
        const int32_t r = text_stop(callbacks, {&token, 1},
                                    static_cast<int32_t>(finish != SGLANG_MODEL_FINISH_NONE));
        if (r == 1)
            finish = SGLANG_MODEL_FINISH_STOP;
        if (r < 0)
            finish = SGLANG_MODEL_FINISH_ABORTED;
    }
    return finish;
}
void Request::score_prompt(int32_t pos, std::span<const float> logits) {
    prompt_scores.push_back(
        logprob(logits, {prompt[pos], static_cast<size_t>(options.generated_top_logprobs)}));
}
bool Sampler::distribution(Request& r, std::span<const float> logits, std::span<float> result) {
    const auto& o = r.options;
    if (r.has_penalties() || !r.biases.empty() ||
        r.generated.size() < static_cast<size_t>(o.min_new_tokens)) {
        adjusted_.assign(logits.begin(), logits.end());
        adjust(r, adjusted_);
        logits = adjusted_;
    }
    if (r.constraint) {
        r.cursor.candidates(*r.constraint, r.remaining());
        ordering_ = r.cursor.ids();
    } else {
        ordering_.resize(vocabulary);
        std::iota(ordering_.begin(), ordering_.end(), 0);
    }
    const auto ranked = [logits](int32_t a, int32_t b) { return ranked_before(logits, a, b); };
    if (ordering_.empty())
        return false;
    const int32_t best = *std::ranges::min_element(ordering_, ranked);
    const float mx = logits[best];
    if (!std::isfinite(mx))
        return false;
    std::ranges::fill(result, 0.0F);
    if (o.temperature == 0) {
        result[best] = 1;
        return true;
    }
    const size_t k = o.top_k > 0 ? static_cast<size_t>(o.top_k) : ordering_.size();
    if (k < ordering_.size()) {
        std::nth_element(ordering_.begin(), ordering_.begin() + static_cast<ptrdiff_t>(k),
                         ordering_.end(), ranked);
        ordering_.resize(k);
    }
    const double temp = std::max(o.temperature, 1e-5);
    double total = 0;
    for (const auto tok : ordering_) {
        result[tok] = static_cast<float>(std::exp((static_cast<double>(logits[tok]) - mx) / temp));
        total += result[tok];
    }
    if (total <= 0 || !std::isfinite(total))
        return false;
    if (o.top_p < 1) {
        std::ranges::sort(ordering_, ranked);
        const double limit = total * o.top_p;
        total = 0;
        for (const auto tok : ordering_) {
            if (total >= limit)
                result[tok] = 0;
            total += result[tok];
        }
    }
    double retained = 0;
    for (const auto tok : ordering_) {
        if (result[tok] < o.min_p)
            result[tok] = 0;
        retained += result[tok];
    }
    for (const auto tok : ordering_)
        result[tok] = static_cast<float>(result[tok] / retained);
    return true;
}
int32_t Sampler::sample(Request& r, std::span<const float> logits) {
    if (r.options.temperature == 0 && !r.constraint && !r.has_penalties() && r.biases.empty() &&
        r.generated.size() >= static_cast<size_t>(r.options.min_new_tokens)) {
        const auto best = std::ranges::max_element(logits);
        return std::isfinite(*best) ? static_cast<int32_t>(best - logits.begin()) : -1;
    }
    probabilities_.resize(vocabulary);
    if (!distribution(r, logits, probabilities_))
        return -1;
    if (r.options.temperature == 0)
        return static_cast<int32_t>(std::ranges::max_element(probabilities_) -
                                    probabilities_.begin());
    auto draw = r.random.uniform();
    int32_t last = -1;
    for (int32_t tok = 0; tok < vocabulary; ++tok) {
        if (probabilities_[tok] <= 0)
            continue;
        draw -= probabilities_[tok];
        if (draw <= 0)
            return tok;
        last = tok;
    }
    return last;
}
int32_t finish_ordinary_sample(Sampler& sampler, Request& r, const OrdinarySample& sample,
                               int32_t token, std::span<const float> fallback_logits) {
    if (token == ordinary_sample_host)
        return sampler.sample(r, fallback_logits);
    if (token >= 0 && !sample.greedy)
        ++r.random.counter;
    return token;
}
std::unique_ptr<TokenScore> logprob(std::span<const float> logits, LogprobSelection sel) {
    auto score = std::make_unique<TokenScore>();
    const auto norm = log_normalization(logits);
    if (sel.top > 0) {
        std::vector<int32_t> order(logits.size());
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + static_cast<ptrdiff_t>(sel.top),
                          order.end(),
                          [logits](int32_t a, int32_t b) { return ranked_before(logits, a, b); });
        score->alternatives.reserve(sel.top);
        for (size_t i = 0; i < sel.top; ++i)
            score->alternatives.push_back({order[i], score_logit(logits, order[i], norm)});
    }
    score->value = {
        {sel.token, score_logit(logits, sel.token, norm)},
        score->alternatives.data(),
        score->alternatives.size(),
    };
    return score;
}
std::vector<double> label_logprobs(std::span<const float> logits, std::span<const int32_t> tokens) {
    const auto norm = log_normalization(logits);
    std::vector<double> scores;
    scores.reserve(tokens.size());
    for (const auto tok : tokens)
        scores.push_back(score_logit(logits, tok, norm));
    return scores;
}
}
