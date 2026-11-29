#pragma once

#include "sglang/parallel/api.h"

#include <cstdint>
#include <vector>

namespace sglang::decoder {

using TpArRankCounters = SglangParallelRankCountersV1;

struct TpArCounters {
    int ranks = 0;
    bool mnnvl_built = false;
    bool mnnvl_active = false;
    std::vector<TpArRankCounters> per_rank;

    struct TpArWidthCounters {
        std::uint64_t width = 0;
        std::vector<std::uint64_t> mnnvl_calls_total;
        std::vector<std::uint64_t> nccl_calls_total;
        std::vector<std::uint64_t> bytes_payload_total;
    };
    std::vector<TpArWidthCounters> widths;
};

}
