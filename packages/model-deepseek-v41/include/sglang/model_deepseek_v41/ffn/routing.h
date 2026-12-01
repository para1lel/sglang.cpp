#pragma once

#include "sglang/model_deepseek_v41/checkpoint.h"

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace sglang::deepseek_v41 {

struct RouteRange {
    int first;
    int rows;
};

struct RouteGeometry {
    int local_experts;
    int top_k;
};

struct RankRoutePlan {
    std::array<RouteRange, dep_ranks> send;
    std::array<RouteRange, dep_ranks> receive;
    std::vector<RouteRange> experts;
    std::vector<int32_t> slots;
    int outgoing_rows;
    int incoming_rows;
    int vector_jobs;
    int tensor_jobs;
};

using RankExpertIds = std::array<std::span<const int32_t>, dep_ranks>;
using RoutePlan = std::array<RankRoutePlan, dep_ranks>;

RoutePlan plan_routes(const RankExpertIds& ids, RouteGeometry geometry);

}
