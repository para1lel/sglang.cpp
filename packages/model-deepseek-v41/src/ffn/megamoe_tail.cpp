#include "sglang/model_deepseek_v41/detail/megamoe_tail.h"
#include <algorithm>
#include <array>
#include <cstdint>
namespace sglang::deepseek_v41::megamoe_detail {
namespace {
using RankInts = std::array<int, max_ranks>;
struct RoundCtx {
    int world = 0;
    int rcap = 0;
    std::span<const int> rows;
    RankInts scratch{};
    RankInts rem{};
    RankInts gcap{};
    RankInts gcnt{};
};
int pick_owner(const RoundCtx& c) {
    int best = -1;
    for (int o = 0; o < c.world; ++o) {
        if (c.rem[o] <= 0)
            continue;
        if (best < 0) {
            best = o;
            continue;
        }
        const bool need = c.rem[o] > c.gcap[o];
        const bool bneed = c.rem[best] > c.gcap[best];
        const bool higher = static_cast<int64_t>(c.rem[o]) * c.gcnt[best] >
                            static_cast<int64_t>(c.rem[best]) * c.gcnt[o];
        if (need != bneed ? need : higher)
            best = o;
    }
    return best;
}
RankInts assign_donors(RoundCtx& c) {
    RankInts owner_of{};
    owner_of.fill(-1);
    RankInts donors{};
    int ndon = 0;
    for (int r = 0; r < c.world; ++r)
        if (c.scratch[r] > 0)
            donors[ndon++] = r;
    for (int i = 1; i < ndon; ++i) {
        const int d = donors[i];
        int j = i;
        while (j > 0 && c.scratch[donors[j - 1]] < c.scratch[d])
            donors[j] = donors[j - 1], --j;
        donors[j] = d;
    }
    for (int i = 0; i < ndon; ++i) {
        const int best = pick_owner(c);
        if (best >= 0)
            owner_of[donors[i]] = best, c.gcap[best] += c.scratch[donors[i]], ++c.gcnt[best];
    }
    return owner_of;
}
RankInts waterfill(std::span<const int> caps, int total) {
    const int m = static_cast<int>(caps.size());
    RankInts take{};
    int left = total;
    while (left > 0) {
        int active = 0;
        for (int j = 0; j < m; ++j)
            if (take[j] < caps[j])
                ++active;
        const int share = std::max(1, left / active);
        for (int j = 0; j < m && left > 0; ++j) {
            const int add = std::min({left, share, caps[j] - take[j]});
            take[j] += add, left -= add;
        }
    }
    return take;
}
int assign_tail_round(RoundCtx& c, RankInts& next_row,
                      std::array<MegaExpertSlice, max_ranks>& slices) {
    c.rem.fill(0), c.gcap.fill(0), c.gcnt.fill(0);
    for (int r = 0; r < c.world; ++r)
        if (c.rem[r] = c.rows[r] - next_row[r]; c.rem[r] > 0)
            c.gcap[r] = c.rcap, c.gcnt[r] = 1;
    const RankInts owner_of = assign_donors(c);
    int max_sl = 0;
    for (int o = 0; o < c.world; ++o) {
        if (c.rem[o] <= 0)
            continue;
        RankInts mem{};
        RankInts caps{};
        int m = 0;
        mem[m] = o, caps[m++] = c.rcap;
        for (int r = 0; r < c.world; ++r)
            if (owner_of[r] == o)
                mem[m] = r, caps[m++] = c.scratch[r];
        const RankInts take =
            waterfill({caps.data(), static_cast<size_t>(m)}, std::min(c.rem[o], c.gcap[o]));
        for (int j = 0; j < m; ++j) {
            const int r = mem[j];
            slices[r] = {o, next_row[o], take[j], r == o ? next_row[o] : c.rows[r]};
            next_row[o] += take[j], max_sl = std::max(max_sl, take[j]);
        }
    }
    return max_sl;
}
struct TailSim {
    MegaExpertTail tail;
    int straggler = 0;
    bool ok = false;
};
bool any_remaining(std::span<const int> rows, const RankInts& next_row) {
    for (size_t r = 0; r < rows.size(); ++r)
        if (next_row[r] < rows[r])
            return true;
    return false;
}
struct SimInput {
    std::span<const int> rows;
    std::span<const int> output_capacity;
    int rcap = 0;
    int first = 0;
};
TailSim simulate_tail(const SimInput& in) {
    const int world = static_cast<int>(in.rows.size());
    RoundCtx ctx{world, in.rcap, in.rows, {}, {}, {}, {}};
    RankInts next_row{};
    int donor_cap = 0;
    for (int r = 0; r < world; ++r) {
        next_row[r] = std::min(in.rows[r], in.first);
        if (in.rows[r] <= in.first)
            ctx.scratch[r] = std::clamp(in.output_capacity[r] - in.rows[r], 0, in.rcap),
            donor_cap += ctx.scratch[r];
    }
    TailSim sim{{in.first, 0, {}}, 0, false};
    if (donor_cap == 0)
        return sim;
    while (sim.tail.rounds < max_ranks && any_remaining(in.rows, next_row))
        sim.straggler += assign_tail_round(ctx, next_row, sim.tail.plan[sim.tail.rounds++]);
    sim.ok = !any_remaining(in.rows, next_row);
    return sim;
}
bool seen_before(std::span<const int> rows, int idx) {
    for (int j = 0; j < idx; ++j)
        if (rows[j] == rows[idx])
            return true;
    return false;
}
}
MegaExpertTail mega_expert_tail(std::span<const int> rows, std::span<const int> output_capacity,
                                int rcap) {
    const int world = static_cast<int>(rows.size());
    if (world <= 0 || world > max_ranks || static_cast<int>(output_capacity.size()) != world ||
        rcap <= 0)
        return {};
    const int max_row = *std::ranges::max_element(rows);
    MegaExpertTail best{max_row, 0, {}};
    if (max_row <= rcap)
        return best;
    const int plain_rounds = (max_row + rcap - 1) / rcap;
    int best_rounds = plain_rounds;
    int best_straggler = max_row;
    for (int i = 0; i < world; ++i) {
        const int cand = rows[i];
        const int main_rounds = (cand + rcap - 1) / rcap;
        if (cand >= max_row || seen_before(rows, i) || main_rounds >= plain_rounds)
            continue;
        const auto sim = simulate_tail({rows, output_capacity, rcap, cand});
        const int tot_rounds = main_rounds + sim.tail.rounds;
        const int tot_straggler = cand + sim.straggler;
        if (!sim.ok || tot_rounds > plain_rounds)
            continue;
        if (tot_rounds == plain_rounds && tot_straggler + 512 > max_row)
            continue;
        if (tot_rounds < best_rounds ||
            (tot_rounds == best_rounds && tot_straggler < best_straggler))
            best = sim.tail, best_rounds = tot_rounds, best_straggler = tot_straggler;
    }
    return best;
}
}
