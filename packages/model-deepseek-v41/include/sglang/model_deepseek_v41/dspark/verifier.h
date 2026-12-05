#pragma once

#include <array>
#include <cstdint>
#include <span>

namespace sglang::deepseek_v41 {

inline constexpr int32_t draft_block_size = 5;

struct DraftRandom {
    uint64_t seed = 0;
    uint64_t counter = 0;

    double uniform();
};

struct DraftCommit {
    int32_t accepted;
    int32_t next_token;

    int32_t target_rows_to_commit() const noexcept;
};
DraftCommit verify_draft(const std::array<int32_t, draft_block_size>& draft_tokens,
                         std::span<const float> target_rows,
                         const std::array<std::span<const float>, draft_block_size>& draft_rows,
                         int32_t vocabulary_size, bool greedy, DraftRandom& random);

}
