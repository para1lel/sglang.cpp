#pragma once

#include "sglang/model_deepseek_v41/checkpoint.h"

#include <array>

namespace sglang::deepseek_v41 {

struct MegaExpertSlice {
    int source;
    int first;
    int rows;
    int output;
};

struct MegaExpertTail {
    int owner;
    int first;
    int length;
    std::array<int, dep_ranks> scratch;
};

MegaExpertTail mega_expert_tail(const std::array<int, dep_ranks>& rows,
                                const std::array<int, dep_ranks>& output_capacity, int capacity);
std::array<MegaExpertSlice, dep_ranks> mega_local_slices(const std::array<int, dep_ranks>& rows,
                                                         int first, int capacity);
std::array<MegaExpertSlice, dep_ranks> mega_tail_slices(const std::array<int, dep_ranks>& rows,
                                                        const MegaExpertTail& tail, int& first,
                                                        int capacity);

}
