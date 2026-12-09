#include "sglang/decoder_constraint.h"

#include <stdexcept>

namespace sglang {
namespace {
struct MaskCollect {
    std::vector<int>* ids = nullptr;
    std::vector<std::uint32_t>* mask = nullptr;
    std::size_t calls = 0;
    int accept(const SglangConstraintNodeV2* node) {
        ++calls;
        ids->assign(node->allowed_tokens, node->allowed_tokens + node->allowed_count);
        if (node->mask != nullptr && node->mask_words != 0)
            mask->assign(node->mask, node->mask + node->mask_words);
        else
            mask->clear();
        return 0;
    }
};

int on_mask(void* ctx, const SglangConstraintNodeV2* node) {
    return static_cast<MaskCollect*>(ctx)->accept(node);
}
}

TokenConstraint::TokenConstraint(const SglangTokenizerV2* api, SglangConstraintHandleV2* handle,
                                 SglangConstraintInfoV2 info)
    : api_(api), handle_(handle), info_(info),
      budget_error_(info.budget_error.data != nullptr
                        ? std::string(info.budget_error.data, info.budget_error.size)
                        : std::string{}) {
}

TokenConstraint::~TokenConstraint() {
    if (api_ != nullptr && handle_ != nullptr)
        api_->constraint_release(handle_);
}

int TokenConstraint::minimum_tokens() const {
    return info_.minimum_tokens;
}

bool TokenConstraint::is_triggered() const {
    return info_.is_triggered != 0;
}

bool TokenConstraint::uses_wide_mask() const {
    return info_.uses_wide_mask != 0;
}

bool TokenConstraint::is_regex() const {
    return info_.is_regex != 0;
}

const char* TokenConstraint::budget_error() const {
    return budget_error_.c_str();
}

const SglangTokenizerV2* TokenConstraint::api() const noexcept {
    return api_;
}

const SglangConstraintHandleV2* TokenConstraint::handle() const noexcept {
    return handle_;
}

bool constraint_eos(int token) {
    return token == static_cast<int>(end_of_text) || token == static_cast<int>(end_of_message);
}

std::shared_ptr<const TokenConstraint> borrow_qwen_constraint(const SglangModelConstraintV1* h) {
    if (h == nullptr || h->borrow == nullptr)
        return nullptr;
    return *static_cast<const std::shared_ptr<const TokenConstraint>*>(h->borrow(h));
}

void ConstraintCursor::candidates(const TokenConstraint& constraint, int remaining,
                                  bool force_mask) {
    candidates_.clear();
    mask_.clear();
    MaskCollect collect{&candidates_, &mask_};
    SglangErrorV1 err{};
    const int32_t rc = constraint.api()->constraint_mask(constraint.handle(), node_, remaining,
                                                         static_cast<int32_t>(force_mask), on_mask,
                                                         &collect, &err);
    if (rc != SGLANG_TOKENIZER_OK)
        throw std::logic_error(err.message[0] != '\0' ? err.message
                                                      : "Failed to evaluate constraint mask");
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
    int32_t next_state = -1;
    int32_t finished = 0;
    SglangErrorV1 err{};
    const int32_t rc = constraint.api()->constraint_advance(
        constraint.handle(), node_, token, remaining, &next_state, &finished, &err);
    if (rc != SGLANG_TOKENIZER_OK)
        throw std::logic_error(
            err.message[0] != '\0' ? err.message : "Selected token violates the output constraint");
    node_ = next_state;
    return finished != 0;
}

}
