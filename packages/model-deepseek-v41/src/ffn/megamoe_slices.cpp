#include "sglang/model_deepseek_v41/detail/megamoe_slices.h"

#include <algorithm>

namespace sglang::deepseek_v41 {

MegaExpertTail mega_expert_tail(const std::array<int, dep_ranks>& rows,
                                const std::array<int, dep_ranks>& output_capacity, int capacity) {
    const auto owner = static_cast<int>(std::max_element(rows.begin(), rows.end()) - rows.begin());
    MegaExpertTail tail{owner, rows[owner], 0, {}};
    if (rows[owner] <= capacity)
        return tail;

    int second = 0;
    int donor_capacity = 0;
    for (int rank = 0; rank < dep_ranks; ++rank) {
        if (rank == owner)
            continue;
        second = std::max(second, rows[rank]);
        tail.scratch[rank] = std::clamp(output_capacity[rank] - rows[rank], 0, capacity);
        donor_capacity += tail.scratch[rank];
    }
    const int first = ((second + capacity - 1) / capacity) * capacity;
    const int length = rows[owner] - first;
    if (length > capacity && donor_capacity != 0 &&
        (length + capacity + donor_capacity - 1) / (capacity + donor_capacity) <
            (length + capacity - 1) / capacity) {
        tail.first = first;
        tail.length = length;
    }
    return tail;
}

std::array<MegaExpertSlice, dep_ranks> mega_local_slices(const std::array<int, dep_ranks>& rows,
                                                         int first, int capacity) {
    std::array<MegaExpertSlice, dep_ranks> slices{};
    for (int rank = 0; rank < dep_ranks; ++rank) {
        slices[rank] = {
            rank,
            first,
            std::clamp(rows[rank] - first, 0, capacity),
            first,
        };
    }
    return slices;
}

std::array<MegaExpertSlice, dep_ranks> mega_tail_slices(const std::array<int, dep_ranks>& rows,
                                                        const MegaExpertTail& tail, int& first,
                                                        int capacity) {
    std::array<MegaExpertSlice, dep_ranks> slices{};
    const int last = tail.first + tail.length;
    const int local = std::min(last - first, capacity);
    slices[tail.owner] = {tail.owner, first, local, first};
    first += local;
    for (int rank = 0; rank < dep_ranks; ++rank) {
        if (rank == tail.owner)
            continue;
        const int count = std::min(last - first, tail.scratch[rank]);
        slices[rank] = {tail.owner, first, count, rows[rank]};
        first += count;
    }
    return slices;
}

}
