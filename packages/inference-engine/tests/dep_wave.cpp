#include "sglang/inference_engine/detail/dep_state.h"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <numeric>
#include <source_location>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {
namespace detail = sglang::engine::detail;
using Location = std::source_location;
constexpr detail::PrefillCapArgs mixed{2, 32768, true, {0, 0}};
constexpr detail::PrefillCapArgs wide{2, 32768, true, {2, 2}};
constexpr int decoder = sglang::engine::kMaxDepLanes - 1;
constexpr int decode_phase = SGLANG_MODEL_DEP_PHASE_DECODE;
constexpr int prefill_phase = SGLANG_MODEL_DEP_PHASE_PREFILL;

void expect(bool ok, const char* message, Location caller = Location::current()) {
    if (!ok)
        throw std::runtime_error(std::to_string(caller.line()) + ": " + message);
}
void fill_output(detail::DepJob& job) {
    job.push_step({});
    job.push_step({});
}
std::int32_t aborted(std::int32_t op) {
    return static_cast<std::int32_t>(op == SGLANG_ENGINE_ABORT_QUERY);
}

struct Prompt {
    int lane;
    int length;
    int hit = 0;
};
struct Span {
    int lane;
    int begin;
    int end;
};
struct Requests {
    std::uint64_t sequence = 0;

    std::shared_ptr<detail::DepJob> request(int length, bool health = false) {
        sglang::engine::EnginePrompt input;
        input.prompt.resize(length);
        return std::make_shared<detail::DepJob>(++sequence, std::move(input), 5, health,
                                                std::make_shared<detail::JobSignal>());
    }
    detail::DepJob& attach(detail::DepRank& rank, Prompt p, int extra = 1) {
        auto& slot = rank.lanes.at(p.lane);
        expect(!slot, "Admission replaced an active job");
        slot = request(p.length);
        auto& job = *slot;
        job.in.options.max_new_tokens = 1;
        job.lane = p.lane;
        job.mark_admitted(p.hit);
        constexpr sglang::engine::cache::DepPrefix cold{};
        if (!rank.cache.acquire(cold, detail::dep_pages_for(p.length + extra), job.lease))
            throw std::runtime_error("Insufficient pages for test prompt");
        if (p.hit != 0) {
            rank.cache.publish(job.lease, job.in.prompt, {}, {}, p.hit, {});
            job.rbegin = p.hit - 140;
        }
        job.pos = job.rbegin;
        return job;
    }
    static void release(detail::DepRank& rank, int lane) {
        auto& slot = rank.lanes[lane];
        rank.cache.release(slot->lease);
        slot.reset();
    }
};
struct Scenario : Requests {
    explicit Scenario(int pages = 512) : rank(pages) {
    }
    detail::DepRank rank;
    detail::DepJob& admit(Prompt p) {
        auto& job = attach(rank, p, 128);
        if (p.lane == decoder) {
            job.in.options.max_new_tokens = 128;
            job.pos = job.pend;
        }
        return job;
    }
    void retire(int lane) {
        release(rank, lane);
    }
    void wave(std::initializer_list<Span> expected, detail::PrefillCapArgs mode = mixed,
              Location caller = Location::current()) {
        const auto require = [caller](bool ok, const char* msg) { expect(ok, msg, caller); };
        detail::DepWave w(mode.dp_ranks);
        if (const auto& job = rank.lanes[decoder])
            w.add(0, *job, decode_phase, job->pos + 6);
        const int cap = detail::dep_prefill_cap(mode);
        detail::dep_plan_prefill(rank, 0, w, cap, mode.any_decode);
        const auto& plan = w.plans[0];
        require(plan.lane_count == expected.size(), "Wrong number of scheduled lanes");
        int rows = 0;
        int prefill = 0;
        std::size_t index = 0;
        for (const auto span : expected) {
            const auto& lane = plan.lanes[index++];
            const bool decode = span.lane == decoder;
            const int phase = decode ? decode_phase : prefill_phase;
            require(lane.lane == span.lane && lane.phase == phase, "Wrong service order or phase");
            auto& job = *rank.lanes[span.lane];
            require(lane.begin == span.begin && lane.end == span.end && lane.begin == job.pos,
                    "Wrong token interval");
            require(lane.prefix_hit == job.hit && lane.replay_begin == job.rbegin,
                    "Wrong prefix or replay boundary");
            const auto& pages = job.lease.pages;
            require(lane.pages == pages.data() && lane.page_count == pages.size(),
                    "Wrong page lease");
            rows += span.end - span.begin;
            job.commit_position(lane.end);
            if (!decode) {
                prefill += span.end - span.begin;
                if (job.pos == job.pend)
                    retire(span.lane);
            }
        }
        require(w.rows[0] == rows && rows <= cap, "Wrong target row budget");
        require(w.pre == prefill, "Wrong prefill accounting");
        const auto [ranks, maximum] = detail::dep_planned_prefill_stats(w);
        require(ranks == static_cast<int>(prefill > 0) && maximum == prefill,
                "Wrong prefill input to decode pacing");
    }
    void fitting_arrivals(int count, Location caller = Location::current()) {
        for (int i = 0; i < count; ++i) {
            admit({0, 4096});
            wave({{0, 0, 4096}}, wide, caller);
        }
    }
};

struct Planner : Requests {
    explicit Planner(int pages)
        : ranks{
              detail::DepRank{pages},
              detail::DepRank{pages},
              detail::DepRank{pages},
              detail::DepRank{pages},
          } {
        opt.page_capacity = pages;
    }
    std::array<detail::DepRank, 4> ranks;
    sglang::engine::DepOptions opt;
    int debt = 0;
    int hold = 0;

    detail::DepJob& decode(int r, int lane, bool boundary = false) {
        auto& job = attach(ranks[r], {lane, boundary ? detail::kDepPageToks - 1 : 64});
        job.in.options.max_new_tokens = 128;
        job.pos = job.pend + static_cast<int>(boundary);
        job.emitted = 1 + static_cast<int>(boundary);
        return job;
    }
    void plan(detail::DepWave& wave) {
        for (int r = 0; r < wave.rank_count; ++r)
            detail::dep_plan_decode(ranks[r], r, wave, opt);
        detail::dep_complete_plan(std::span(ranks).first(static_cast<std::size_t>(wave.rank_count)),
                                  wave, opt, debt, hold);
    }
    void commit(const detail::DepWave& wave) {
        for (int r = 0; r < wave.rank_count; ++r) {
            auto& rank = ranks[r];
            const auto& plan = wave.plans[r];
            for (const auto& span : std::span(plan.lanes, plan.lane_count)) {
                const auto& slot = rank.lanes.at(span.lane);
                expect(slot && span.begin == slot->pos && span.end > span.begin,
                       "Planned interval lost or repeated work");
                auto& job = *slot;
                if (span.phase == decode_phase) {
                    expect(job.pos >= job.pend, "Decoded before completing prefill");
                    job.commit_position(span.begin + 1);
                    ++job.emitted;
                    rank.cache.trim(job.lease, detail::dep_pages_for(job.pos + 1));
                } else {
                    expect(span.phase == prefill_phase && span.end <= job.pend,
                           "Invalid prefill interval");
                    job.commit_position(span.end);
                    if (job.pos == job.pend)
                        release(rank, span.lane);
                }
            }
        }
    }
};

void remaining_work_and_replay() {
    Scenario s;
    s.admit({8, 13052, 8192});
    s.admit({1, 5000});
    s.admit({6, 4920});
    s.wave({{6, 0, 2048}});
    s.wave({{6, 2048, 4096}});
    s.wave({{6, 4096, 4920}, {8, 8052, 9276}});
    s.wave({{8, 9276, 11324}});
    s.wave({{8, 11324, 13052}, {1, 0, 320}});
}
void no_size_cliff() {
    for (const int length : {8192, 8193}) {
        Scenario s;
        s.admit({9, 32000});
        s.wave({{9, 0, 4096}}, wide);
        s.fitting_arrivals(6);
        s.admit({3, length});
        s.wave({{3, 0, 4096}}, wide);
        s.wave({{3, 4096, 8192}}, wide);
        s.admit({1, 1});
        s.wave({{9, 4096, 8192}}, wide);
    }
}
void fitting_oldest() {
    Scenario s;
    s.admit({9, 4096});
    for (int wave = 0; wave < 8; ++wave) {
        s.admit({2, 2048});
        s.admit({1, 2048});
        s.wave({{2, 0, 2048}, {1, 0, 2048}}, wide);
    }
    s.admit({1, 2048});
    s.wave({{9, 0, 4096}}, wide);
}
void short_after_two_predecessors() {
    for (const int length : {512, 6144}) {
        Scenario s{1024};
        s.admit({9, 65536});
        s.admit({4, 81920});
        s.admit({2, 8192});
        s.wave({{2, 0, 4096}}, wide);
        s.wave({{2, 4096, 8192}}, wide);
        s.admit({1, length});
        if (length == 512) {
            s.wave({{1, 0, 512}, {9, 0, 3584}}, wide);
        } else {
            s.wave({{1, 0, 4096}}, wide);
            s.wave({{1, 4096, 6144}, {9, 0, 2048}}, wide);
        }
    }
}
struct ArrivalCase {
    int first;
    int second;
    int first_by;
    int both_by;
};
void continuous_fitting_arrivals(ArrivalCase input) {
    Scenario s{1536};
    constexpr std::array<int, 2> lanes{decoder - 1, decoder - 2};
    s.admit({lanes[0], input.first});
    s.admit({lanes[1], input.second});
    std::array<int, 2> bypassed{};
    for (int wave = 1; wave <= input.both_by; ++wave) {
        s.admit({wave - 1, 4096});
        detail::DepWave w(2);
        detail::dep_plan_prefill(s.rank, 0, w, 4096, true);
        expect(w.plans[0].lane_count == 1 && w.pre == 4096, "Lost a mixed service opportunity");
        const auto& span = w.lanes[0][0];
        auto& job = *s.rank.lanes.at(span.lane);
        expect(span.phase == prefill_phase && span.begin == job.pos && span.end == job.pos + 4096,
               "Discontinuous mixed prefill");
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            const auto& older = s.rank.lanes[lanes[i]];
            if (older && job.seq > older->seq) {
                bypassed[i] += span.end - span.begin;
                expect(2 * bypassed[i] <= 65536 + older->pos, "Younger arrivals exceeded bound");
            }
        }
        job.commit_position(span.end);
        if (job.pos == job.pend)
            s.retire(span.lane);
        if (wave == input.first_by)
            expect(!s.rank.lanes[lanes[0]], "Oldest missed completion bound");
        if (!s.rank.lanes[lanes[0]] && !s.rank.lanes[lanes[1]])
            return;
    }
    throw std::runtime_error("Both predecessors must finish under sustained arrivals");
}
struct Blocker {
    int lane;
    int length;
    int finish_by;
};
void check_bypasses(const detail::DepRank& rank, const detail::DepWave& wave,
                    std::initializer_list<Blocker> jobs, std::span<int> bypassed) {
    const auto& plan = wave.plans[0];
    std::array<bool, sglang::engine::kMaxDepLanes> completed{};
    int rows = 0;
    for (const auto& span : std::span(plan.lanes, plan.lane_count)) {
        const auto& selected = rank.lanes.at(span.lane);
        expect(selected && span.phase == prefill_phase, "Missing mixed prefill job");
        const int chunk = std::min(4096 - rows, selected->pend - selected->pos);
        expect(span.end - span.begin == chunk, "Split a chunk to bypass an older job");
        rows += chunk;
        completed[span.lane] = span.end == selected->pend;
        for (const auto& job : jobs) {
            const auto& older = rank.lanes[job.lane];
            if (older && !completed[job.lane] && older->seq < selected->seq) {
                bypassed[job.lane] += span.end - span.begin;
                expect(2 * bypassed[job.lane] <= 65536 + older->pos,
                       "A bypass exceeded an older job's committed service allowance");
            }
        }
    }
    expect(rows == 4096, "Ready work left unused rows in the mixed plan");
}
void saturated_predecessors(std::initializer_list<Blocker> jobs, int short_by) {
    Planner p(1536);
    p.opt.mixed_prefill_cap = 4096;
    auto& rank = p.ranks[0];
    int waves = 0;
    for (const auto& job : jobs) {
        p.attach(rank, {job.lane, job.length});
        waves = std::max(waves, job.finish_by);
    }
    p.decode(1, 0);
    constexpr int tiny = sglang::engine::kMaxDepLanes - 1;
    std::array<int, sglang::engine::kMaxDepLanes> bypassed{};
    for (int wave = 1; wave <= waves; ++wave) {
        if (wave == 9)
            p.attach(rank, {tiny, 1});
        const auto* const slot = std::find(rank.lanes.begin(), rank.lanes.end(), nullptr);
        const int arrival = static_cast<int>(slot - rank.lanes.begin());
        expect(arrival < 60, "Sustained arrivals exhausted the available lanes");
        p.attach(rank, {arrival, 4096});
        detail::DepWave w(2);
        p.plan(w);
        expect(w.dec == 1 && w.rows[0] == 4096, "Mixed service stalled under sustained arrivals");
        check_bypasses(rank, w, jobs, bypassed);
        p.commit(w);
        if (wave <= 8)
            expect(!rank.lanes[arrival], "Did not serve the initial fitting arrival");
        if (wave == 8 + short_by)
            expect(!rank.lanes[tiny], "Saturated predecessors held a one-row job too long");
        for (const auto& job : jobs)
            if (wave == job.finish_by)
                expect(!rank.lanes[job.lane], "Older job starved under sustained arrivals");
    }
}
void one_row_refund() {
    Scenario s;
    auto& oldest = s.admit({9, 32000});
    s.fitting_arrivals(7);
    s.admit({4, 4095});
    s.wave({{4, 0, 4095}, {9, 0, 1}}, wide);
    s.admit({5, 2});
    detail::DepWave w(2);
    detail::dep_plan_prefill(s.rank, 0, w, 4096, true);
    const auto& first = w.lanes[0][0];
    expect(w.width == 1 && first.lane == 9 && first.begin == 1 && first.end == 4097,
           "One residual row allowed a two-row bypass");
    expect(oldest.bypass_debt == 65533, "Uncommitted work repaid bypass debt");
    oldest.commit_position(2);
    s.admit({1, 3});
    s.wave({{5, 0, 2}, {9, 2, 4096}}, wide);
}
void decode_and_short_prefill_residual() {
    Scenario s;
    s.admit({2, 30000});
    s.fitting_arrivals(6);
    s.admit({decoder, 64});
    s.admit({3, 8192});
    s.admit({4, 8192});
    s.admit({5, 1034});
    s.admit({6, 1000});
    s.wave({{decoder, 64, 70}, {6, 0, 1000}, {5, 0, 1034}, {3, 0, 2056}}, wide);
    s.wave({{decoder, 70, 76}, {3, 2056, 6146}}, wide);
    s.wave({{decoder, 76, 82}, {2, 0, 4090}}, wide);
    s.wave({{decoder, 82, 88}, {3, 6146, 8192}, {2, 4090, 6134}}, wide);
    s.wave({{decoder, 88, 94}, {2, 6134, 10224}}, wide);
}
void available_after_decode() {
    Scenario s;
    s.admit({2, 30000});
    s.fitting_arrivals(6);
    s.admit({3, 8193});
    s.wave({{3, 0, 4096}}, wide);
    s.wave({{3, 4096, 6150}}, {2, 2054, true, {2, 2}});
    s.admit({decoder, 64});
    s.wave({{decoder, 64, 70}, {3, 6150, 8192}});
    s.wave({{decoder, 70, 76}}, {2, 6, true, {1, 1}});
    s.wave({{decoder, 76, 82}, {2, 0, 2042}});
    s.wave({{decoder, 82, 88}, {3, 8192, 8193}, {2, 2042, 4083}});
}
void cancellation_and_slot_reuse() {
    Scenario s;
    auto& oldest = s.admit({2, 30000});
    s.fitting_arrivals(8);
    fill_output(oldest);
    s.admit({4, 2048});
    s.wave({{4, 0, 2048}});
    oldest.pending.pop_front();
    oldest.pending_count.store(1);
    s.admit({1, 2048});
    s.wave({{2, 0, 2048}});
    oldest.mark_cancelled();
    s.retire(2);
    s.wave({{1, 0, 2048}});
    s.admit({2, 30000});
    s.admit({1, 5000});
    s.wave({{1, 0, 4096}}, wide);
}
void tiny_cap_and_backpressure() {
    Scenario s;
    s.admit({decoder, 64});
    s.admit({4, 30000});
    s.admit({3, 12});
    for (const auto prompt : {Prompt{2, 1}, Prompt{1, 8}})
        fill_output(s.admit(prompt));
    s.wave({{decoder, 64, 70}}, {4, 6, true, {1, 1}});
    s.wave({{decoder, 70, 76}, {3, 0, 1}}, {4, 7, true, {1, 1}});
}
void legacy_order() {
    Scenario pure;
    pure.admit({2, 32000});
    pure.admit({1, 5000});
    pure.wave({{2, 0, 2048}}, {4, 2048, false, {1, 1}});
    pure.wave({{1, 0, 5000}, {2, 2048, 5240}}, {4, 32768, false, {1, 1}});
    Scenario single;
    single.admit({decoder, 64});
    single.admit({2, 32000});
    single.admit({1, 5000});
    single.wave({{decoder, 64, 70}, {2, 0, 2042}}, {1, 32768, true, {1, 1}});
}

struct PressureCase {
    std::array<int, 4> rows;
    int heavy;
    int cap;
    int debt;
    int holds;
};
void mixed_pressure(PressureCase input, Location caller = Location::current()) {
    std::array<Scenario, 4> group;
    detail::DepWave w(4);
    for (int i = 0; i < 20; ++i) {
        auto& job = group[3].admit({i, 64});
        job.in.options.max_new_tokens = 128;
        job.pos = job.pend;
        w.add(3, job, decode_phase, job.pos + 6);
    }
    int ready = 0;
    for (int r = 0; r < 4; ++r) {
        if (input.rows[r] == 0)
            continue;
        ++ready;
        group[r].admit({24, 1});
        if (input.rows[r] > 1)
            group[r].admit({25, 8052 + input.rows[r] - 1, 8192});
    }
    group[3].admit({21, 2048}).mark_cancelled();
    group[3].admit({22, 1}).in.abort_ctl = aborted;
    fill_output(group[1].admit({30, 4096}));
    fill_output(group[3].admit({30, 4096}));
    detail::PrefillPressure pressure;
    for (const auto& s : group)
        pressure.add(s.rank);
    expect(pressure.ready == ready && pressure.heavy == input.heavy, "Wrong pressure", caller);
    int debt = 0;
    int hold = 0;
    expect(!detail::dep_decide_skip_prefill(4, w.dec, pressure, debt, hold),
           "Initial mixed wave held below 36 decodes", caller);
    const int cap = detail::dep_prefill_cap({4, 32768, true, pressure});
    expect(cap == input.cap, "Wrong cap for ready and heavy ranks", caller);
    for (int r = 0; r < 4; ++r) {
        detail::dep_plan_prefill(group[r].rank, r, w, cap, true);
        const int wanted = input.rows[r] + (r == 3 ? 120 : 0);
        expect(w.rows[r] == std::min(wanted, input.cap), "Wrong rank budget", caller);
    }
    const auto [ranks, maximum] = detail::dep_planned_prefill_stats(w);
    expect(ranks == ready && maximum == std::min(input.rows[0], input.cap),
           "Wrong planned prefill rows across ranks", caller);
    debt = detail::dep_next_decode_debt({debt, w.dec, ranks, maximum});
    expect(debt == input.debt, "Wrong decode debt for planned prefill", caller);
    expect(detail::dep_decide_skip_prefill(4, w.dec, pressure, debt, hold) == (input.debt > 0),
           "Mixed wave ignored decode debt", caller);
    debt = 0;
    for (int i = 0; i < input.holds; ++i)
        expect(detail::dep_decide_skip_prefill(4, 56, pressure, debt, hold),
               "Light ranks defeated initial decode hold", caller);
    expect(!detail::dep_decide_skip_prefill(4, 56, pressure, debt, hold),
           "Ready prefill held too long", caller);
}
void pressure_boundaries() {
    mixed_pressure({{30000, 0, 0, 0}, 1, 2048, 1, 3});
    mixed_pressure({{30000, 1, 0, 0}, 1, 3072, 1, 1});
    mixed_pressure({{30000, 2048, 0, 0}, 1, 3072, 1, 1});
    mixed_pressure({{30000, 2049, 0, 0}, 2, 3072, 1, 0});
    mixed_pressure({{30000, 1, 1, 0}, 1, 3072, 1, 1});
    mixed_pressure({{30000, 30000, 1, 0}, 2, 6144, 1, 0});
    mixed_pressure({{30000, 30000, 30000, 0}, 3, 6144, 1, 0});
    mixed_pressure({{30000, 1, 1, 30000}, 2, 6144, 1, 0});
    mixed_pressure({{30000, 30000, 1, 30000}, 3, 6144, 1, 0});
    mixed_pressure({{30000, 30000, 30000, 30000}, 4, 6144, 1, 0});
    mixed_pressure({{30000, 2048, 2048, 0}, 1, 3072, 1, 1});
    mixed_pressure({{30000, 2049, 2049, 0}, 3, 4096, 1, 0});
    mixed_pressure({{1024, 1, 1, 0}, 0, 3072, 0, 1});
    mixed_pressure({{1025, 1, 1, 0}, 0, 3072, 1, 1});
}
struct HoldCase {
    int decodes;
    int hard_debt;
    int light_holds;
};
void two_heavy_ranks(HoldCase input) {
    const auto [decodes, hard_debt, light_holds] = input;
    int debt = detail::dep_next_decode_debt({0, decodes, 2, 3072});
    int hold = 0;
    expect(debt == hard_debt, "Wrong debt after two heavy prefills");
    for (int remaining = hard_debt; remaining > 0; --remaining) {
        expect(detail::dep_decide_skip_prefill(4, decodes, {2, 2}, debt, hold),
               "Two heavy ranks bypassed outstanding decode debt");
        debt = detail::dep_next_decode_debt({debt, decodes, 0, 0});
        expect(debt == remaining - 1, "Wrong decode-only repayment");
    }
    expect(!detail::dep_decide_skip_prefill(4, decodes, {2, 2}, debt, hold),
           "Two heavy ranks incurred an extra hold after repaying debt");
    for (int i = 0; i < light_holds; ++i)
        expect(detail::dep_decide_skip_prefill(4, decodes, {3, 1}, debt, hold),
               "Multiple light ranks bypassed the decode hold");
    expect(!detail::dep_decide_skip_prefill(4, decodes, {3, 1}, debt, hold),
           "Light ranks held longer than the decode tier permits");
}
void pacing_transitions() {
    struct Tier {
        int decodes;
        int small;
        int big;
    };
    for (const auto t : {
             Tier{15, 0, 0},
             Tier{16, 0, 1},
             Tier{35, 0, 1},
             Tier{36, 1, 3},
             Tier{55, 1, 3},
             Tier{56, 3, 4},
             Tier{75, 3, 4},
             Tier{76, 4, 5},
         }) {
        expect(detail::dep_next_decode_debt({0, t.decodes, 4, 1024}) == t.small,
               "Wrong decode tier at 1024 rows");
        expect(detail::dep_next_decode_debt({0, t.decodes, 1, 1025}) == t.big,
               "Wrong decode tier above 1024 rows");
    }
    int debt = 3;
    int hold = 0;
    for (int remaining = 2; remaining >= 0; --remaining) {
        expect(detail::dep_decide_skip_prefill(4, 20, {4, 4}, debt, hold),
               "Heavy ranks bypassed existing decode debt");
        debt = detail::dep_next_decode_debt({debt, 20, 0, 0});
        expect(debt == remaining, "Decode-only wave did not repay one debt");
    }
    two_heavy_ranks({56, 4, 1});
    two_heavy_ranks({76, 5, 2});
    two_heavy_ranks({96, 5, 3});
    expect(detail::dep_decide_skip_prefill(4, 56, {1, 1}, debt, hold), "Missing initial hold");
    expect(detail::dep_decide_skip_prefill(4, 76, {1, 1}, debt, hold), "Missing increased hold");
    expect(!detail::dep_decide_skip_prefill(4, 56, {2, 1}, debt, hold) && hold == 0,
           "Lower tier did not release held work");
    debt = 4;
    hold = 2;
    expect(!detail::dep_decide_skip_prefill(4, 0, {1, 1}, debt, hold) && debt == 0 && hold == 0,
           "Pure prefill retained decode pacing");
    expect(detail::dep_next_decode_debt({4, 0, 1, 8192}) == 0, "Pure wave incurred decode debt");
    debt = 1;
    expect(!detail::dep_decide_skip_prefill(1, 76, {1, 1}, debt, hold) && debt == 0,
           "Single rank inherited DEP4 decode pacing");
}

struct DecodeTier {
    int scheduled;
    int holds;
    int debt;
};
void partially_blocked(DecodeTier tier) {
    Planner p(64);
    p.decode(0, 0, true);
    p.attach(p.ranks[0], {1, 16127});
    for (int i = 0; i < tier.scheduled; ++i)
        p.decode(1 + (i % 2), i / 2);
    for (int step = 0; step <= tier.holds; ++step) {
        detail::DepWave w(4);
        p.plan(w);
        expect(w.dec == tier.scheduled && w.rows[1] + w.rows[2] == 6 * tier.scheduled,
               "Page starvation lost a runnable decode or counted an unreserved lane");
        if (step < tier.holds) {
            expect(w.pre == 0 && p.debt == 0, "Mixed wave released before its decode tier");
        } else {
            expect(w.rows[0] == 2048 && w.pre == 2048 && p.hold == 0,
                   "Blocked decode inflated the hold or reduced the mixed cap");
            expect(p.debt == tier.debt, "Decode debt included a page-blocked lane");
        }
        p.commit(w);
    }
}
void blocked_decode_with_prefill() {
    Planner p(128);
    auto& rank = p.ranks[0];
    for (int i = 0; i < 16; ++i)
        p.decode(0, i, true);
    p.attach(rank, {16, 16384});
    p.attach(rank, {17, 11776});
    p.debt = 2;
    for (const int begin : {0, 8192}) {
        detail::DepWave w(4);
        p.plan(w);
        const auto& first = w.lanes[0][0];
        expect(w.dec == 0 && w.pre == 8192 && w.width == 1 && first.lane == 16 &&
                   first.phase == prefill_phase && first.begin == begin &&
                   first.end == begin + 8192,
               "All decodes blocked but prefill lost its pure cap or oldest-first order");
        expect(p.debt == 0 && p.hold == 0, "Pure prefill inherited mixed pacing");
        p.commit(w);
    }
    detail::DepWave resumed(4);
    p.plan(resumed);
    expect(resumed.dec == 16 && resumed.pre == 2048 - (16 * 6) && p.debt == 1,
           "Released pages did not restore mixed decode and residual prefill");
    expect(resumed.lanes[0][0].lane == 2, "Blocked waves rotated decode priority twice");
}
void empty_wakeups() {
    for (const auto& [debt, hold] : {std::pair{2, 0}, std::pair{0, 2}}) {
        Planner p(57);
        auto& rank = p.ranks[0];
        for (int i = 0; i < 56; ++i)
            fill_output(p.decode(0, i));
        p.debt = debt;
        p.hold = hold;
        for (int attempt = 0; attempt < 3; ++attempt) {
            if (attempt == 1)
                p.decode(0, 56, true);
            detail::DepWave w(4);
            p.plan(w);
            expect(w.width == 0 && p.debt == debt && p.hold == hold,
                   "Output backpressure consumed pacing without a submitted wave");
        }
        for (int i = 0; i < 56; ++i) {
            auto& job = *rank.lanes[i];
            job.pending.pop_front();
            job.pending_count.store(1);
        }
        Planner::release(rank, 56);
        p.attach(p.ranks[1], {0, 4096});
        detail::DepWave resumed(4);
        p.plan(resumed);
        expect(resumed.dec == 56 && resumed.pre == 0 && resumed.lanes[0][0].lane == 0,
               "Empty wakeups changed priority or released held work");
        expect(debt > 0 ? p.debt == 1 && p.hold == 0 : p.debt == 0 && p.hold == 3,
               "Resuming did not charge exactly one real decode wave");
        p.commit(resumed);
        for (int i = 0; i < 56; ++i)
            Planner::release(rank, i);
        Planner::release(p.ranks[1], 0);
        detail::DepWave empty(4);
        p.plan(empty);
        expect(empty.width == 0 && p.debt == 0 && p.hold == 0,
               "Departed decoders left stale pacing for the next batch");
    }
}

void pending_stages(bool loaded) {
    Scenario s;
    auto& rank = s.rank;
    auto& cache = rank.cache;
    sglang::engine::SchedulerOptions opt;
    opt.dep_prefix_rewind = 140;
    const auto pending = [&](int rows, bool live = false, Location caller = Location::current()) {
        int running = 0;
        expect(rank.pending_prefill_rows(opt, running) == rows, "Wrong pending rows", caller);
        expect(running == static_cast<int>(live), "Wrong admission count", caller);
    };
    s.admit({0, 5000, 4096});
    s.retire(0);
    const auto j = s.request(16384);
    rank.q.push_back(j);
    pending(16384);
    const auto local = rank.probe(*j, true).prefix;
    cache.pin_chain(local.tail);
    std::vector<std::int32_t> pages;
    expect(cache.reserve_for_staging(16, 0, pages), "Cannot reserve staging pages");
    j->staging_hit = local.pages * detail::kDepPageToks;
    rank.staging.splice(rank.staging.end(), rank.q, rank.q.begin());
    pending(12428);
    if (!loaded) {
        cache.free_staging_pages(pages);
        cache.unpin_chain(local.tail);
        rank.q.splice(rank.q.begin(), rank.staging, rank.staging.begin());
        pending(16384);
        j->mark_cancelled();
        pending(0);
        return;
    }
    auto& lease = j->lease;
    const auto prefix = cache.install_external_pages(local, j->in.prompt, {}, pages, lease.pages);
    lease.canonical_pages = lease.pages;
    lease.published = prefix.pages;
    j->hit = prefix.pages * detail::kDepPageToks;
    rank.staged_ready.splice(rank.staged_ready.end(), rank.staging, rank.staging.begin());
    pending(8332);
    opt.dep_prefix_rewind = 0;
    pending(8192);
    opt.dep_prefix_rewind = 140;
    expect(cache.reserve(lease, detail::dep_pages_for(j->pend + 1)), "Cannot admit ready job");
    rank.staged_ready.pop_front();
    rank.lanes[0] = j;
    j->lane = 0;
    j->mark_admitted(j->hit);
    j->rbegin = 8052;
    j->pos = j->rbegin;
    pending(8332, true);
    detail::DepWave w(4);
    detail::dep_plan_prefill(rank, 0, w, 2048, true);
    expect(w.width == 1 && w.lanes[0][0].end == 10100, "Wrong first post-load interval");
    pending(8332, true);
    j->commit_position(w.lanes[0][0].end);
    pending(6284, true);
    s.retire(0);
    pending(0);
}
void pending_exclusions() {
    Scenario s;
    auto& rank = s.rank;
    sglang::engine::SchedulerOptions opt;
    opt.dep_prefix_rewind = 140;
    rank.q.push_back(s.request(300));
    rank.q.push_back(s.request(128, true));
    rank.staging.push_back(s.request(500));
    rank.staged_ready.push_back(s.request(1000));
    rank.staged_ready.front()->hit = 512;
    rank.lanes[0] = s.request(256, true);
    rank.lanes[0]->lane = 0;
    rank.lanes[0]->mark_admitted(0);
    s.admit({decoder, 64});
    auto& active = s.admit({3, 800});
    int running = 3;
    expect(rank.pending_prefill_rows(opt, running) == 2228, "Pending owners not summed once");
    expect(running == 5, "Running count lost other ranks or included non-lane work");
    rank.staging.front()->mark_cancelled();
    rank.staged_ready.front()->in.abort_ctl = aborted;
    active.mark_cancelled();
    running = 0;
    expect(rank.pending_prefill_rows(opt, running) == 300, "Cancelled or aborted work counted");
    expect(running == 2, "Cancelled active lane retired before release");
}
void dep8_cap_and_pacing() {
    expect(detail::dep_prefill_cap({8, 32768, true, {3, 3}}) == 2048, "DEP8 cap below half ready");
    expect(detail::dep_prefill_cap({8, 32768, true, {4, 3}}) == 3072, "DEP8 cap at half ready");
    expect(detail::dep_prefill_cap({8, 32768, true, {6, 5}}) == 3072, "DEP8 cap below 3/4 heavy");
    expect(detail::dep_prefill_cap({8, 32768, true, {6, 6}}) == 4096, "DEP8 cap at 3/4 heavy");
    expect(detail::dep_prefill_cap({8, 32768, true, {8, 8}}) == 4096, "DEP8 cap at full heavy");
    expect(detail::dep_prefill_cap({8, 32768, false, {1, 1}, 1024}) == 8192,
           "Pure prefill must ignore mixed_prefill_cap");
    expect(detail::dep_prefill_cap({1, 32768, true, {1, 1}, 1024}) == 1024,
           "Single-rank mixed cap override failed");
    expect(detail::dep_prefill_cap({1, 512, true, {1, 1}, 1024}) == 512,
           "Mixed cap override must respect max_target_rows");
    expect(detail::dep_prefill_cap({8, 32768, true, {8, 8}, 3072}) == 3072,
           "DEP8 mixed cap override failed");
    struct Tier {
        int decodes;
        int small;
        int big;
    };
    for (const auto t : {
             Tier{31, 0, 0},
             Tier{32, 0, 1},
             Tier{71, 0, 1},
             Tier{72, 1, 3},
             Tier{111, 1, 3},
             Tier{112, 3, 4},
             Tier{151, 3, 4},
             Tier{152, 4, 5},
         }) {
        expect(detail::dep_next_decode_debt({0, t.decodes, 8, 1024, 8}) == t.small,
               "DEP8 wrong decode tier at 1024 rows");
        expect(detail::dep_next_decode_debt({0, t.decodes, 1, 1025, 8}) == t.big,
               "DEP8 wrong decode tier above 1024 rows");
    }
    int debt = 0;
    int hold = 0;
    expect(!detail::dep_decide_skip_prefill(8, 71, {1, 1}, debt, hold),
           "DEP8 held below 72 decodes");
    expect(!detail::dep_decide_skip_prefill(8, 152, {4, 4}, debt, hold),
           "DEP8 held with 4 heavy ranks");
    for (const auto& [decodes, ready, lim] : {
             std::tuple{72, 3, 3},
             std::tuple{112, 3, 5},
             std::tuple{152, 3, 6},
             std::tuple{72, 4, 1},
             std::tuple{112, 4, 2},
             std::tuple{152, 4, 3},
         }) {
        debt = 0;
        hold = 0;
        for (int i = 0; i < lim; ++i)
            expect(detail::dep_decide_skip_prefill(8, decodes, {ready, 3}, debt, hold),
                   "DEP8 released prefill hold early");
        expect(!detail::dep_decide_skip_prefill(8, decodes, {ready, 3}, debt, hold) && hold == 0,
               "DEP8 held prefill longer than limit");
    }
}
void dep8_wave_and_override() {
    Requests req;
    std::vector<detail::DepRank> ranks;
    ranks.reserve(8);
    for (int r = 0; r < 8; ++r)
        ranks.emplace_back(512);
    sglang::engine::DepOptions opt;
    opt.page_capacity = 512;
    for (int r = 0; r < 8; ++r)
        for (int i = 0; i < 9; ++i) {
            auto& job = req.attach(ranks[r], {i, 64});
            job.in.options.max_new_tokens = 128;
            job.pos = job.pend;
            job.emitted = 1;
        }
    for (int r = 0; r < 3; ++r)
        req.attach(ranks[r], {10, 30000});
    int debt = 0;
    int hold = 0;
    for (int step = 0; step < 3; ++step) {
        detail::DepWave w(8);
        for (int r = 0; r < 8; ++r)
            detail::dep_plan_decode(ranks[r], r, w, opt);
        detail::dep_complete_plan(ranks, w, opt, debt, hold);
        expect(w.dec == 72 && w.pre == 0 && debt == 0 && hold == step + 1,
               "DEP8 3 heavy ranks did not coalesce on hold");
    }
    opt.mixed_prefill_cap = 1536;
    detail::DepWave released(8);
    for (int r = 0; r < 8; ++r)
        detail::dep_plan_decode(ranks[r], r, released, opt);
    detail::dep_complete_plan(ranks, released, opt, debt, hold);
    expect(released.dec == 72 && hold == 0 && debt == 3,
           "DEP8 released wave did not incur scaled decode debt");
    for (int r = 0; r < 3; ++r)
        expect(released.rows[r] == 1536, "DEP8 mixed_prefill_cap override not applied");
    for (int r = 3; r < 8; ++r)
        expect(released.rows[r] == 54, "DEP8 decode-only rank rows mismatch");
}
void dep_pacing_caps_and_sha_keys() {
    expect(detail::dep_next_decode_debt({0, 152, 1, 2048, 8, 2}) == 2,
           "max_decode_debt did not cap DEP8 debt");
    expect(detail::dep_next_decode_debt({0, 152, 1, 2048, 8, 0}) == 0,
           "Zero max_decode_debt did not suppress DEP8 debt");
    expect(detail::dep_next_decode_debt({3, 152, 0, 0, 8, 1}) == 2,
           "max_decode_debt altered decode-only repayment");
    int debt = 0;
    int hold = 0;
    expect(detail::dep_decide_skip_prefill(8, 152, {3, 3}, debt, hold, 1),
           "max_prefill_hold=1 did not hold once");
    expect(!detail::dep_decide_skip_prefill(8, 152, {3, 3}, debt, hold, 1) && hold == 0,
           "max_prefill_hold=1 held past cap");
    expect(!detail::dep_decide_skip_prefill(8, 152, {3, 3}, debt, hold, 0) && hold == 0,
           "max_prefill_hold=0 did not release immediately");
    sglang::engine::cache::DepPageCache cache(16);
    cache.set_cache_identity("id");
    std::vector<int> toks(512);
    std::iota(toks.begin(), toks.end(), 0);
    constexpr sglang::engine::cache::DepPrefix empty{};
    std::vector<SglangKvKeyV1> full;
    cache.compute_suffix_keys(empty, toks, "s", 0, 2, full);
    std::vector<SglangKvKeyV1> inc;
    cache.compute_suffix_keys(empty, toks, "s", 0, 1, inc);
    sglang::engine::cache::DepPageCache::extend_suffix_keys(inc.back(), toks, 1, 1, inc);
    constexpr std::array<std::uint8_t, 32> kH0{
        0x60, 0xcc, 0x6c, 0x96, 0xdb, 0x30, 0x20, 0x96, 0x82, 0x98, 0x73,
        0x83, 0x3c, 0x54, 0x72, 0x6a, 0x8a, 0xf7, 0x2a, 0x89, 0xbd, 0x86,
        0xff, 0xde, 0xdf, 0xcd, 0x5a, 0xc3, 0x82, 0x7a, 0xef, 0x7f,
    };
    constexpr std::array<std::uint8_t, 32> kH1{
        0x00, 0x2a, 0x3d, 0xc8, 0xcf, 0xc2, 0x72, 0xb8, 0x92, 0x1d, 0x70,
        0xcb, 0xd1, 0x10, 0xc2, 0xa3, 0x01, 0x85, 0x05, 0x09, 0x23, 0x0a,
        0x2a, 0x39, 0xe1, 0x44, 0xf5, 0xf0, 0x84, 0x4b, 0xed, 0x8d,
    };
    expect(full.size() == 2 && inc.size() == 2, "Wrong suffix key count");
    expect(std::memcmp(full[0].bytes, kH0.data(), 32) == 0, "SHA-256 page0 mismatch");
    expect(std::memcmp(full[1].bytes, kH1.data(), 32) == 0, "SHA-256 page1 mismatch");
    expect(std::memcmp(inc[1].bytes, kH1.data(), 32) == 0, "extend_suffix_keys mismatch");
}
void dep8_quantile_cap_and_single_rank_heavy() {
    Requests req;
    std::vector<detail::DepRank> ranks;
    ranks.reserve(8);
    for (int r = 0; r < 8; ++r)
        ranks.emplace_back(512);
    req.attach(ranks[0], {0, 100000});
    detail::PrefillPressure p1;
    for (const auto& rk : ranks)
        p1.add(rk);
    expect(p1.quantile_rows(8) == 0 && detail::dep_prefill_cap({8, 32768, true, p1}) == 2048,
           "Single straggler rank inflated DEP8 cap");
    for (int r = 1; r < 5; ++r)
        req.attach(ranks[r], {0, 5000});
    detail::PrefillPressure p5;
    for (const auto& rk : ranks)
        p5.add(rk);
    expect(p5.quantile_rows(8) == 5000 && detail::dep_prefill_cap({8, 32768, true, p5}) == 5120,
           "DEP8 5-rank quantile cap failed");
    for (int r = 1; r < 5; ++r)
        req.attach(ranks[r], {1, 4000});
    detail::PrefillPressure p_hi;
    for (const auto& rk : ranks)
        p_hi.add(rk);
    expect(detail::dep_prefill_cap({8, 32768, true, p_hi}) == 6144,
           "DEP8 quantile cap exceeded 6144 ceiling");
    detail::DepRank single(512);
    for (int i = 0; i < 8; ++i) {
        auto& d = req.attach(single, {i, 64});
        d.in.options.max_new_tokens = 128;
        d.pos = d.pend;
        d.emitted = 1;
    }
    auto& heavy = req.attach(single, {8, 16384});
    sglang::engine::DepOptions opt;
    opt.page_capacity = 512;
    opt.single_rank_heavy_debt = 2;
    int debt = 0;
    int hold = 0;
    detail::DepWave w0(1);
    detail::dep_plan_decode(single, 0, w0, opt);
    detail::dep_complete_plan(std::span(&single, 1), w0, opt, debt, hold);
    expect(w0.dec == 8 && w0.pre > 0 && debt == 2, "Single-rank heavy prefill did not set debt");
    heavy.commit_position(w0.lanes[0][w0.plans[0].lane_count - 1].end);
    auto& light = req.attach(single, {9, 1024});
    detail::DepWave w1(1);
    detail::dep_plan_decode(single, 0, w1, opt);
    detail::dep_complete_plan(std::span(&single, 1), w1, opt, debt, hold);
    expect(w1.pre == 1024 && debt == 1, "Short prefill failed to bypass single-rank heavy debt");
    light.commit_position(light.pend);
    detail::DepWave w2(1);
    detail::dep_plan_decode(single, 0, w2, opt);
    detail::dep_complete_plan(std::span(&single, 1), w2, opt, debt, hold);
    expect(w2.pre == 0 && debt == 0, "Heavy prefill did not wait for single-rank debt repayment");
}
}

int main() {
    try {
        remaining_work_and_replay();
        no_size_cliff();
        fitting_oldest();
        short_after_two_predecessors();
        continuous_fitting_arrivals({65536, 81920, 32, 54});
        continuous_fitting_arrivals({81920, 65536, 38, 52});
        saturated_predecessors({{62, 65536, 32}, {60, 81920, 54}}, 5);
        saturated_predecessors({{62, 81920, 38}, {60, 65536, 52}}, 5);
        saturated_predecessors({{62, 65536, 32}, {60, 73728, 51}, {61, 81920, 72}}, 14);
        one_row_refund();
        decode_and_short_prefill_residual();
        available_after_decode();
        cancellation_and_slot_reuse();
        tiny_cap_and_backpressure();
        legacy_order();
        pressure_boundaries();
        pacing_transitions();
        for (const auto tier : {
                 DecodeTier{15, 0, 0},
                 DecodeTier{16, 0, 1},
                 DecodeTier{35, 0, 1},
                 DecodeTier{36, 0, 3},
                 DecodeTier{55, 0, 3},
                 DecodeTier{56, 3, 4},
                 DecodeTier{75, 3, 4},
                 DecodeTier{76, 5, 5},
                 DecodeTier{96, 6, 5},
             })
            partially_blocked(tier);
        blocked_decode_with_prefill();
        empty_wakeups();
        pending_stages(true);
        pending_stages(false);
        pending_exclusions();
        dep8_cap_and_pacing();
        dep8_wave_and_override();
        dep_pacing_caps_and_sha_keys();
        dep8_quantile_cap_and_single_rank_heavy();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "dep_wave.cpp:" << error.what() << '\n';
        return 1;
    }
}
