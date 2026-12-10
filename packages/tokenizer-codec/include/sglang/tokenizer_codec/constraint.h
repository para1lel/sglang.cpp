#pragma once

#include "sglang/tokenizer_codec/tokenizer.h"

#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace sglang::json {
class Value;
}

namespace sglang::tokenizer_codec {

inline constexpr int constraint_max_candidates = 4096;

namespace regex {
struct State;
}

enum class TriggeredConstraintMode { optional, required, single };

struct ConstraintEdge {
    std::uint32_t token;
    std::int32_t next;
};

struct ConstraintMaskQuery {
    int state = 0;
    int remaining = 0;
    bool force_mask = false;
};

struct ConstraintStep {
    int state = 0;
    int token = 0;
    int remaining = 0;
};

struct ConstraintMaskOutput {
    std::vector<std::int32_t> ids;
    std::vector<std::uint32_t> mask;
    bool allow_eos = false;
};

struct ConstraintAdvanceOutput {
    std::int32_t next_state = -1;
    bool finished = false;
};

class TokenConstraint {
  public:
    static std::shared_ptr<const TokenConstraint> compile(const Tokenizer& tokenizer,
                                                          std::string_view ebnf);
    static std::shared_ptr<const TokenConstraint> compile_regex(const Tokenizer& tokenizer,
                                                                std::string_view pattern);
    static std::shared_ptr<const TokenConstraint> compile_json_schema(const Tokenizer& tokenizer,
                                                                      const json::Value& schema);
    static std::shared_ptr<const TokenConstraint>
    compile_triggered(const Tokenizer& tokenizer, std::string_view continuation,
                      TriggeredConstraintMode mode, std::string_view trigger, bool parallel,
                      std::string_view prelude_end);
    static std::shared_ptr<const TokenConstraint> compile_qwen_tools(const Tokenizer& tokenizer,
                                                                     std::string_view spec_json);

    int minimum_tokens() const;
    bool is_triggered() const;
    bool uses_wide_mask() const;
    bool is_regex() const;
    const char* budget_error() const;
    ConstraintMaskOutput candidates(ConstraintMaskQuery query) const;
    ConstraintAdvanceOutput advance(ConstraintStep step) const;

    ~TokenConstraint();
    TokenConstraint(const TokenConstraint&) = delete;
    TokenConstraint& operator=(const TokenConstraint&) = delete;
    TokenConstraint(TokenConstraint&&) = delete;
    TokenConstraint& operator=(TokenConstraint&&) = delete;

  private:
    enum class Kind { ebnf, regex, json_schema, triggered };

    struct Node {
        std::vector<ConstraintEdge> edges;
        bool accepting = false;
        int minimum = std::numeric_limits<int>::max();
        int fallback = -1;
    };

    explicit TokenConstraint(const Tokenizer& tokenizer);
    static std::shared_ptr<const TokenConstraint>
    compile_regular(const Tokenizer& tokenizer, std::string_view pattern, Kind kind);
    static std::shared_ptr<const TokenConstraint>
    compile_states(const Tokenizer& tok, const std::vector<regex::State>& sts, Kind k);
    void finalize_choice(Node& nd);
    void prune_regex_node(std::size_t idx, const std::vector<int>& min);
    static int target(const Node& nd, int tok);

    std::vector<Node> nodes_;
    TokenId vocab_size_ = qwen_vocab_size;
    std::span<const TokenId> eos_ids_;
    bool uses_wide_mask_ = false;
    Kind kind_ = Kind::ebnf;
};

}
