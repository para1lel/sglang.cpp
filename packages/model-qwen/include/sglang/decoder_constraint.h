#pragma once

#include "sglang/abi/tokenizer.h"
#include "sglang/runtime/model/qwen_text_model.h"
#include "sglang/runtime/model/qwen_tokenizer.h"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace sglang {

using TokenId = std::uint32_t;
inline constexpr TokenId model_vocab_size = decoder::qwen_text_model.vocab_size;
inline constexpr TokenId end_of_text = model::qwen_end_of_text;
inline constexpr TokenId end_of_message = model::qwen_end_of_message;
inline constexpr std::size_t checkpoint_context = decoder::QwenTextModel::max_position_embeddings;
inline constexpr TokenId checkpoint_base_vocab_size = model::qwen_tokenizer_base_vocab;
inline constexpr std::string_view model_name = model::qwen_served_name;

inline constexpr int constraint_max_candidates = 4096;
inline constexpr int constraint_mask_words = (model_vocab_size + 31) / 32;

class ConstraintCursor;

class TokenConstraint {
  public:
    TokenConstraint(const SglangTokenizerV2* api, SglangConstraintHandleV2* handle,
                    SglangConstraintInfoV2 info);
    ~TokenConstraint();
    TokenConstraint(const TokenConstraint&) = delete;
    TokenConstraint& operator=(const TokenConstraint&) = delete;
    TokenConstraint(TokenConstraint&&) = delete;
    TokenConstraint& operator=(TokenConstraint&&) = delete;

    int minimum_tokens() const;
    bool is_triggered() const;
    bool uses_wide_mask() const;
    bool is_regex() const;
    const char* budget_error() const;
    const SglangTokenizerV2* api() const noexcept;
    const SglangConstraintHandleV2* handle() const noexcept;

  private:
    const SglangTokenizerV2* api_ = nullptr;
    SglangConstraintHandleV2* handle_ = nullptr;
    SglangConstraintInfoV2 info_{};
    std::string budget_error_;
};

bool constraint_eos(int token);
std::shared_ptr<const TokenConstraint> borrow_qwen_constraint(const SglangConstraintHandleV2* h,
                                                              const void* owner);

class ConstraintCursor {
  public:
    void candidates(const TokenConstraint& constraint, int remaining, bool force_mask = false);
    const std::vector<int>& ids() const;
    const std::vector<std::uint32_t>& mask() const;
    void reset_to(const ConstraintCursor& other);
    bool commit(int token, const TokenConstraint& constraint, int remaining);

  private:
    std::vector<int> candidates_;
    std::vector<std::uint32_t> mask_;
    int node_ = 0;
};

}
