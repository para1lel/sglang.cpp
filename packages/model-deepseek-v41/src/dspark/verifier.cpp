#include "sglang/model_deepseek_v41/dspark/verifier.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace sglang::deepseek_v41 {
namespace {

class Distribution {
  public:
    explicit Distribution(std::span<const float> weights)
        : weights_(weights), mass_(std::accumulate(weights.begin(), weights.end(), 0.0)) {
        if (!std::isfinite(mass_) || mass_ <= 0.0) {
            throw std::invalid_argument("invalid DSpark probability mass");
        }
        inverse_mass_ = 1.0 / mass_;
    }

    double operator[](size_t token) const {
        return weights_[token] * inverse_mass_;
    }

    size_t size() const {
        return weights_.size();
    }

    double raw(size_t token) const {
        return weights_[token];
    }
    double mass() const {
        return mass_;
    }

  private:
    std::span<const float> weights_;
    double mass_;
    double inverse_mass_;
};

double residual_weight(const Distribution& target, const Distribution& proposal, double prefix,
                       size_t token) {
    return std::max((prefix * target[token]) - proposal[token], 0.0);
}

double residual_mass(const Distribution& target, const Distribution& proposal, double prefix) {
    double mass = 0.0;
    for (size_t token = 0; token < target.size(); ++token) {
        mass += residual_weight(target, proposal, prefix, token);
    }
    return mass;
}

template <class Weight>
int32_t draw(Weight weight, int32_t size, DraftRandom& random, double mass) {
    if (!(mass > 0.0)) {
        throw std::logic_error("empty DSpark correction distribution");
    }
    const double threshold = std::min(random.uniform() * mass, std::nextafter(mass, 0.0));
    double cumulative = 0.0;
    for (int32_t token = 0; token < size; ++token) {
        cumulative += weight(token);
        if (cumulative > threshold) {
            return token;
        }
    }
    throw std::logic_error("DSpark correction exceeds its probability mass");
}

DraftCommit verify_greedy(const std::array<int32_t, draft_block_size>& tokens,
                          std::span<const float> target, int32_t size) {
    DraftCommit commit{0, -1};
    for (int32_t step = 0; step <= draft_block_size; ++step) {
        const auto row = target.subspan(static_cast<size_t>(step) * size, size);
        const auto best = std::max_element(row.begin(), row.end());
        if (!std::isfinite(*best))
            return {0, -1};
        const auto token = static_cast<int32_t>(best - row.begin());
        if (commit.next_token < 0 && (step == draft_block_size || token != tokens[step]))
            commit = {step, token};
    }
    return commit;
}

}

double DraftRandom::uniform() {
    uint64_t bits = seed + (0x9e3779b97f4a7c15ULL * ++counter);
    bits = (bits ^ (bits >> 30)) * 0xbf58476d1ce4e5b9ULL;
    bits = (bits ^ (bits >> 27)) * 0x94d049bb133111ebULL;
    bits ^= bits >> 31;
    return (static_cast<double>(bits >> 12) + 0.5) * 0x1p-52;
}

int32_t DraftCommit::target_rows_to_commit() const noexcept {
    return accepted + 1;
}

DraftCommit verify_draft(const std::array<int32_t, draft_block_size>& draft_tokens,
                         std::span<const float> target_rows,
                         const std::array<std::span<const float>, draft_block_size>& draft_rows,
                         int32_t vocabulary_size, bool greedy, DraftRandom& random) {
    if (vocabulary_size <= 0 ||
        target_rows.size() != static_cast<size_t>(vocabulary_size) * (draft_block_size + 1)) {
        throw std::invalid_argument("invalid DSpark verification shape");
    }
    if (greedy) {
        return verify_greedy(draft_tokens, target_rows, vocabulary_size);
    }
    for (const auto proposal : draft_rows) {
        if (proposal.size() != static_cast<size_t>(vocabulary_size)) {
            throw std::invalid_argument("invalid DSpark proposal shape");
        }
    }

    const auto row = [vocabulary_size](std::span<const float> rows, int32_t step) {
        return Distribution(
            rows.subspan(static_cast<size_t>(step) * vocabulary_size, vocabulary_size));
    };
    auto target = row(target_rows, 0);
    auto proposal = Distribution(draft_rows[0]);
    auto correction_target = target;
    auto correction_proposal = proposal;
    double correction_prefix = 1.0;
    int32_t accepted = 0;
    double prefix = 1.0;
    for (int32_t step = 0; step < draft_block_size; ++step) {
        const int32_t token = draft_tokens[step];
        if (token < 0 || token >= vocabulary_size || proposal[token] <= 0.0) {
            throw std::invalid_argument("invalid DSpark sampled token");
        }
        prefix = std::min(prefix * (target[token] / proposal[token]), 1.0);
        target = row(target_rows, step + 1);
        const double uniform = random.uniform();
        if (step + 1 == draft_block_size) {
            if (uniform <= prefix) {
                return {
                    draft_block_size,
                    draw([&](int32_t id) { return target.raw(id); }, vocabulary_size, random,
                         target.mass()),
                };
            }
            break;
        }
        proposal = Distribution(draft_rows[step + 1]);
        const double residual = residual_mass(target, proposal, prefix);
        const double denominator = residual + (1.0 - prefix);
        if (denominator == 0.0 || uniform <= residual / denominator) {
            accepted = step + 1;
            correction_target = target;
            correction_proposal = proposal;
            correction_prefix = prefix;
        }
    }
    const double mass = residual_mass(correction_target, correction_proposal, correction_prefix);
    const auto weight = [&](int32_t token) {
        return residual_weight(correction_target, correction_proposal, correction_prefix, token);
    };
    return {accepted, draw(weight, vocabulary_size, random, mass)};
}

}
