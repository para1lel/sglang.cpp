#include "sglang/decoder_constraint.h"

#include "sglang/json.h"
#include "sglang/utf8.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <map>
#include <span>
#include <stdexcept>
#include <string>

namespace sglang {
namespace {
constexpr std::array qwen_eos{end_of_text, end_of_message};

constexpr int max_choices = 32;
constexpr int max_literal_bytes = 256;
constexpr int max_choice_bytes = 2048;
constexpr int max_grammar_bytes = 16384;

constexpr const char* grammar_error =
    "Expected ebnf with one root rule and nonempty double-quoted string alternatives";

void skip_space(std::string_view& text) {
    const auto start = text.find_first_not_of(" \t\r\n");
    text.remove_prefix(start == std::string_view::npos ? text.size() : start);
}

bool consume(std::string_view& text, std::string_view prefix) {
    skip_space(text);
    if (text.substr(0, prefix.size()) != prefix) {
        return false;
    }
    text.remove_prefix(prefix.size());
    return true;
}

std::string literal(std::string_view& text) {
    skip_space(text);
    if (text.empty() || text.front() != '"') {
        throw std::invalid_argument(grammar_error);
    }
    for (std::size_t end = 1; end < text.size(); ++end) {
        if (text[end] == '\\') {
            ++end;
        } else if (text[end] == '"') {
            try {
                const auto parsed = json::parse(text.substr(0, end + 1));
                text.remove_prefix(end + 1);
                if (const auto value = parsed.string())
                    return std::string(*value);
                break;
            } catch (const json::ParseError&) {
                break;
            }
        }
    }
    throw std::invalid_argument(grammar_error);
}

std::vector<std::string> choices(std::string_view text) {
    if (text.size() > max_grammar_bytes || !consume(text, "root") || !consume(text, "::=")) {
        throw std::invalid_argument(grammar_error);
    }
    std::vector<std::string> values;
    std::size_t total = 0;
    for (;;) {
        auto value = literal(text);
        if (!valid_utf8(value)) {
            throw std::invalid_argument("ebnf literals must contain valid UTF-8");
        }
        total += value.size();
        if (value.empty() || value.size() > max_literal_bytes || total > max_choice_bytes ||
            values.size() == max_choices) {
            throw std::invalid_argument("ebnf accepts up to 32 nonempty literals, "
                                        "256 bytes each and 2048 bytes total");
        }
        values.push_back(std::move(value));
        if (!consume(text, "|"))
            break;
    }
    if (!text.empty()) {
        throw std::invalid_argument(grammar_error);
    }
    return values;
}

}

TokenConstraint::TokenConstraint(const Tokenizer& tokenizer)
    : nodes_(1), vocab_size_(tokenizer.vocab_size()), eos_ids_(tokenizer.eos_ids()) {
}

TokenConstraint::TokenConstraint(const SglangQwenConstraintV1& view)
    : view_(view), eos_ids_(qwen_eos) {
    view_.retain(view_.context);
}

TokenConstraint::~TokenConstraint() {
    if (view_.release != nullptr) {
        view_.release(view_.context);
    }
}

SglangQwenConstraintNodeV1 TokenConstraint::node(int index) const noexcept {
    if (view_.node != nullptr) {
        return view_.node(view_.context, index);
    }
    const auto& entry = nodes_[index];
    return {
        entry.edges.data(), entry.edges.size(), static_cast<int32_t>(entry.accepting),
        entry.minimum,      entry.fallback,
    };
}

const unsigned char* TokenConstraint::minimums() const noexcept {
    const auto storage = std::as_bytes(std::span(nodes_));
    const auto* start = reinterpret_cast<const unsigned char*>(storage.data());
    return start + offsetof(Node, minimum);
}

size_t TokenConstraint::minimum_stride() noexcept {
    return sizeof(Node);
}

int TokenConstraint::node_minimum(int index) const noexcept {
    if (view_.minimums == nullptr) {
        return nodes_[index].minimum;
    }
    int32_t result{};
    const size_t offset = static_cast<size_t>(index) * view_.minimum_stride;
    std::memcpy(&result, view_.minimums + offset, sizeof(result));
    return result;
}

int TokenConstraint::minimum_tokens() const {
    if (view_.node != nullptr) {
        return view_.minimum_tokens;
    }
    const int minimum = nodes_.front().minimum;
    return is_triggered() && minimum != std::numeric_limits<int>::max() ? 0 : minimum;
}

bool TokenConstraint::is_triggered() const {
    return view_.node != nullptr ? view_.triggered != 0 : kind_ == Kind::triggered;
}
bool TokenConstraint::uses_wide_mask() const {
    return view_.node != nullptr ? view_.wide_mask != 0 : uses_wide_mask_;
}
bool TokenConstraint::is_regex() const {
    return view_.node != nullptr ? view_.regex != 0 : kind_ == Kind::regex;
}

const char* TokenConstraint::budget_error() const {
    if (view_.node != nullptr) {
        return view_.budget_error;
    }
    switch (kind_) {
    case Kind::regex:
        return "max_tokens is too small to complete the regex";
    case Kind::json_schema:
        return "max_tokens is too small to complete the JSON Schema";
    case Kind::ebnf:
        return "max_tokens is too small to complete an ebnf choice";
    case Kind::triggered:
        return "max_tokens is too small to complete a tool call";
    }
    throw std::logic_error("Unknown output constraint");
}

int TokenConstraint::target(const SglangQwenConstraintNodeV1& node, int token) {
    const std::span edges(node.edges, node.edge_count);
    const auto edge =
        std::lower_bound(edges.begin(), edges.end(), token, [](const auto& entry, int id) {
            return static_cast<int>(entry.token) < id;
        });
    return edge != edges.end() && static_cast<int>(edge->token) == token ? edge->next
                                                                         : node.fallback;
}

bool constraint_eos(int token) {
    return std::ranges::find(qwen_eos, static_cast<TokenId>(token)) != qwen_eos.end();
}

void ConstraintCursor::candidates(const TokenConstraint& constraint, int remaining,
                                  bool force_mask) {
    candidates_.clear();
    const auto node = constraint.node(node_);
    const std::span edges(node.edges, node.edge_count);
    const int limit = constraint.is_triggered() ? std::numeric_limits<int>::max() : remaining;
    const auto allowed = [&](int next) {
        return next >= 0 && constraint.node_minimum(next) < limit;
    };
    if (node.fallback < 0) {
        for (const auto& edge : edges) {
            if (allowed(edge.next)) {
                candidates_.push_back(static_cast<int>(edge.token));
            }
        }
    } else {
        auto edge = edges.begin();
        for (int token = 0; token < static_cast<int>(constraint.vocab_size_); ++token) {
            int next = node.fallback;
            if (edge != edges.end() && static_cast<int>(edge->token) == token) {
                next = (edge++)->next;
            }
            if (allowed(next)) {
                candidates_.push_back(token);
            }
        }
    }
    if (node.accepting != 0) {
        for (const auto id : constraint.eos_ids_) {
            const auto token = static_cast<int>(id);
            candidates_.insert(std::lower_bound(candidates_.begin(), candidates_.end(), token),
                               token);
        }
    }
    mask_.clear();
    if (force_mask || candidates_.size() > constraint_max_candidates) {
        mask_.assign((constraint.vocab_size_ + 31) / 32, 0);
        for (const int id : candidates_) {
            const auto token = static_cast<unsigned>(id);
            mask_[token / 32] |= std::uint32_t{1} << (token % 32);
        }
    }
}

const std::vector<int>& ConstraintCursor::ids() const {
    return candidates_;
}
const std::vector<std::uint32_t>& ConstraintCursor::mask() const {
    return mask_;
}

void ConstraintCursor::reset_to(const ConstraintCursor& other) {
    node_ = other.node_;
}

bool ConstraintCursor::commit(int token, const TokenConstraint& constraint, int remaining) {
    const auto node = constraint.node(node_);
    if (node.accepting != 0 &&
        std::ranges::contains(constraint.eos_ids_, static_cast<TokenId>(token))) {
        return true;
    }
    const int target = TokenConstraint::target(node, token);
    if (target < 0 ||
        constraint.node_minimum(target) >
            (constraint.is_triggered() ? std::numeric_limits<int>::max() - 1 : remaining)) {
        throw std::logic_error("Selected token violates the output constraint");
    }
    node_ = target;
    const auto next = constraint.node(node_);
    return !constraint.is_triggered() && next.accepting != 0 &&
           (remaining == 0 || (next.edge_count == 0 && next.fallback < 0));
}

void TokenConstraint::finalize_choice(Node& node) {
    auto& edges = node.edges;
    std::sort(edges.begin(), edges.end(),
              [](const Edge& left, const Edge& right) { return left.token < right.token; });
    edges.erase(
        std::unique(edges.begin(), edges.end(),
                    [](const Edge& left, const Edge& right) { return left.token == right.token; }),
        edges.end());
    if (edges.size() > constraint_max_candidates - eos_ids_.size())
        throw std::invalid_argument("ebnf has too many next-token choices");
    if (node.accepting) {
        node.minimum = 0;
        return;
    }
    for (const auto& edge : edges) {
        const auto next = nodes_[edge.next].minimum;
        if (next != std::numeric_limits<int>::max())
            node.minimum = std::min(node.minimum, 1 + next);
    }
}

std::shared_ptr<const TokenConstraint> TokenConstraint::compile(const Tokenizer& tokenizer,
                                                                std::string_view ebnf) {
    const auto values = choices(ebnf);
    auto result = std::shared_ptr<TokenConstraint>(new TokenConstraint(tokenizer));
    std::vector<std::map<char, int>> trie(1);
    std::vector<TokenId> tokens;
    const auto add_choice = [&](const std::string& value) {
        std::vector<int> nodes{0};
        for (const char byte : value) {
            const auto [entry, inserted] =
                trie[nodes.back()].try_emplace(byte, static_cast<int>(trie.size()));
            nodes.push_back(entry->second);
            if (inserted) {
                trie.emplace_back();
                result->nodes_.emplace_back();
            }
        }
        result->nodes_[nodes.back()].accepting = true;
        for (std::size_t offset = 0; offset < value.size(); ++offset) {
            auto& edges = result->nodes_[nodes[offset]].edges;
            for (std::size_t length = 1; length <= value.size() - offset; ++length) {
                tokens.clear();
                tokenizer.matching_pieces(std::string_view(value).substr(offset, length), tokens);
                for (const TokenId token : tokens) {
                    edges.push_back({token, nodes[offset + length]});
                }
            }
        }
    };
    for (const auto& value : values)
        add_choice(value);
    for (auto node = result->nodes_.rbegin(); node != result->nodes_.rend(); ++node)
        result->finalize_choice(*node);
    if (result->minimum_tokens() == std::numeric_limits<int>::max()) {
        throw std::invalid_argument("ebnf choices cannot be represented by the tokenizer");
    }
    return result;
}

}
