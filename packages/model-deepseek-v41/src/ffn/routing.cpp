#include "sglang/model_deepseek_v41/ffn/routing.h"

#include <algorithm>
#include <stdexcept>

namespace sglang::deepseek_v41 {
namespace {

int assign_offsets(std::span<RouteRange> ranges) {
    int next = 0;
    for (auto& range : ranges) {
        range.first = next;
        next += range.rows;
    }
    return next;
}

void size_buffers(RoutePlan& plan, const RankExpertIds& ids, int local_experts) {
    for (auto& rank : plan)
        rank.experts.resize(local_experts);

    for (int source = 0; source < dep_ranks; ++source) {
        for (const int expert : ids[source]) {
            if (expert < 0 || expert >= dep_ranks * local_experts)
                throw std::runtime_error("DeepSeek router returned an invalid expert ID");
            const int owner = expert / local_experts;
            ++plan[source].send[owner].rows;
            ++plan[owner].receive[source].rows;
            ++plan[owner].experts[expert % local_experts].rows;
        }
    }
    for (auto& rank : plan) {
        rank.outgoing_rows = assign_offsets(rank.send);
        rank.incoming_rows = assign_offsets(rank.receive);
        assign_offsets(rank.experts);
        for (const auto& expert : rank.experts) {
            if (expert.rows < expert_tensor_min_rows)
                rank.vector_jobs += expert.rows;
            else
                rank.tensor_jobs += 1 + ((expert.rows - 1) / expert_tile_rows);
        }
        const auto outgoing = static_cast<size_t>(rank.outgoing_rows);
        rank.slots.resize((2 * outgoing) + rank.incoming_rows);
    }
}

void order_returns(RankRoutePlan& rank, std::span<const int32_t> ids, int top_k) {
    auto first = rank.slots.begin() + rank.outgoing_rows;
    const auto last = first + rank.outgoing_rows;
    for (; first != last; first += top_k) {
        std::sort(first, first + top_k, [&](int left, int right) {
            return ids[rank.slots[left]] < ids[rank.slots[right]];
        });
    }
}

}

RoutePlan plan_routes(const RankExpertIds& ids, RouteGeometry geometry) {
    const auto [local_experts, top_k] = geometry;
    RoutePlan plan{};
    size_buffers(plan, ids, local_experts);
    std::array<std::vector<int>, dep_ranks> received_by_expert;
    for (auto& counts : received_by_expert)
        counts.resize(local_experts);

    for (int source = 0; source < dep_ranks; ++source) {
        auto& outgoing = plan[source];
        std::array<int, dep_ranks> sent{};
        for (int slot = 0; slot < outgoing.outgoing_rows; ++slot) {
            const int expert = ids[source][slot];
            const int owner = expert / local_experts;
            const int local_expert = expert % local_experts;
            auto& incoming = plan[owner];
            const int peer_slot = sent[owner]++;
            const int dispatch_slot = outgoing.send[owner].first + peer_slot;
            const int receive_slot = incoming.receive[source].first + peer_slot;
            const int expert_slot =
                incoming.experts[local_expert].first + received_by_expert[owner][local_expert]++;
            outgoing.slots[dispatch_slot] = slot;
            outgoing.slots[static_cast<size_t>(outgoing.outgoing_rows) + slot] = dispatch_slot;
            const size_t gather_offset = 2 * static_cast<size_t>(incoming.outgoing_rows);
            incoming.slots[gather_offset + expert_slot] = receive_slot;
        }
        order_returns(outgoing, ids[source], top_k);
    }
    return plan;
}

}
