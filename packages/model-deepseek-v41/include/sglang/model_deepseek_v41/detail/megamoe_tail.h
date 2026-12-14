#pragma once
#include "sglang/model_deepseek_v41/core.h"
#include <array>
#include <span>
namespace sglang::deepseek_v41::megamoe_detail {
struct MegaExpertSlice {
    int source = 0;
    int first = 0;
    int rows = 0;
    int output = 0;
};
struct MegaExpertTail {
    int first = 0;
    int rounds = 0;
    std::array<std::array<MegaExpertSlice, max_ranks>, max_ranks> plan{};
};
struct SharedSlice {
    int owner = 0;
    int first = 0;
    int rows = 0;
};
struct SharedPlan {
    bool active = false;
    std::array<SharedSlice, max_ranks> slice{};
};
MegaExpertTail mega_expert_tail(std::span<const int> rows, std::span<const int> output_capacity,
                                int rcap);
SharedPlan plan_shared_split(std::span<const int> rows, int rcap);
}
