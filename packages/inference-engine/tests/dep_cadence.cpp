#include "sglang/inference_engine/detail/dep_state.h"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <memory>
#include <source_location>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace detail = sglang::engine::detail;
using Location = std::source_location;
constexpr int kDecodePhase = SGLANG_MODEL_DEP_PHASE_DECODE;
constexpr int kPrefillPhase = SGLANG_MODEL_DEP_PHASE_PREFILL;
constexpr int kTestPages = 2048;

void expect(bool ok, const char* message, Location caller = Location::current()) {
    if (!ok)
        throw std::runtime_error(std::to_string(caller.line()) + ": " + message);
}

struct Slot {
    int rank;
    int lane;
};

struct Harness {
    explicit Harness(int dp_ranks) : wave(dp_ranks) {
        ranks.reserve(static_cast<std::size_t>(dp_ranks));
        for (int r = 0; r < dp_ranks; ++r)
            ranks.emplace_back(kTestPages);
        opt.page_capacity = kTestPages;
    }
    std::vector<detail::DepRank> ranks;
    sglang::engine::DepOptions opt;
    detail::DepWave wave;
    std::uint64_t seq = 0;
    int debt = 0;
    int hold = 0;

    std::shared_ptr<detail::DepJob> make_job(int length) {
        sglang::engine::EnginePrompt input;
        input.prompt.resize(static_cast<std::size_t>(length));
        return std::make_shared<detail::DepJob>(++seq, std::move(input), 5, false,
                                                std::make_shared<detail::JobSignal>());
    }
    detail::DepJob& attach(Slot s, int length) {
        auto& rank = ranks[static_cast<std::size_t>(s.rank)];
        auto& slot = rank.lanes.at(static_cast<std::size_t>(s.lane));
        expect(!slot, "Lane already occupied");
        slot = make_job(length);
        auto& job = *slot;
        job.in.options.max_new_tokens = 128;
        job.lane = s.lane;
        job.mark_admitted(0);
        constexpr sglang::engine::cache::DepPrefix cold{};
        if (!rank.cache.acquire(cold, detail::dep_pages_for(length + 128), job.lease))
            throw std::runtime_error("Insufficient cache pages in test");
        return job;
    }
    detail::DepJob& add_decoder(Slot s) {
        auto& job = attach(s, 64);
        job.pos = job.pend;
        job.emitted = 1;
        return job;
    }
    void plan() {
        const int n = static_cast<int>(ranks.size());
        wave.reset(n);
        for (int r = 0; r < n; ++r)
            detail::dep_plan_decode(ranks[static_cast<std::size_t>(r)], r, wave, opt);
        detail::dep_complete_plan(ranks, wave, opt, debt, hold);
    }
    void commit() {
        const int n = static_cast<int>(ranks.size());
        for (int r = 0; r < n; ++r) {
            auto& rank = ranks[static_cast<std::size_t>(r)];
            const auto& plan_r = wave.plans[static_cast<std::size_t>(r)];
            for (const auto& span : std::span(plan_r.lanes, plan_r.lane_count)) {
                auto& slot = rank.lanes.at(static_cast<std::size_t>(span.lane));
                expect(slot && span.begin == slot->pos && span.end > span.begin,
                       "Invalid planned span");
                if (span.phase == kDecodePhase) {
                    slot->commit_position(span.begin + 1);
                    ++slot->emitted;
                    rank.cache.trim(slot->lease, detail::dep_pages_for(slot->pos + 1));
                } else {
                    expect(span.phase == kPrefillPhase && span.end <= slot->pend,
                           "Invalid prefill span");
                    slot->commit_position(span.end);
                    if (slot->pos == slot->pend) {
                        rank.cache.release(slot->lease);
                        slot.reset();
                    }
                }
            }
        }
    }
};

void hold_and_lockstep_flush_dep8() {
    Harness h(8);
    h.opt.prefill_interval = 32;
    for (int r = 0; r < 8; ++r) {
        for (int lane = 0; lane < 4; ++lane)
            h.add_decoder({r, lane});
        h.attach({r, 10}, 40000);
    }
    for (int cycle = 0; cycle < 2; ++cycle) {
        for (int step = 1; step <= 32; ++step) {
            h.plan();
            expect(h.wave.dec == 32 && h.wave.pre == 0,
                   "Cadence did not hold heavy prefill for exact N waves");
            expect(h.debt == 0 && h.hold == step, "Wrong cadence hold counter");
            h.commit();
        }
        h.plan();
        expect(h.wave.dec == 32 && h.debt == 0 && h.hold == 0,
               "Flush wave did not reset cadence counter");
        for (int r = 0; r < 8; ++r)
            expect(h.wave.rows[static_cast<std::size_t>(r)] == 16384,
                   "Flush wave did not fill default 16384 cap across all ranks");
        h.commit();
    }
    h.plan();
    expect(h.wave.dec == 32 && h.wave.pre == 0 && h.hold == 1,
           "Post-flush wave did not resume N-wave hold");
}

void custom_flush_cap_and_clamping() {
    expect(detail::dep_prefill_cap({4, 32768, true, {1, 1}, 0, 24, 0}) == 16384,
           "Default flush cap should be 16384");
    expect(detail::dep_prefill_cap({4, 32768, true, {1, 1}, 0, 24, 12288}) == 12288,
           "Custom flush cap not applied");
    expect(detail::dep_prefill_cap({4, 8192, true, {4, 4}, 0, 24, 12288}) == 8192,
           "Flush cap must clamp to max_target_rows");
    expect(detail::dep_prefill_cap({1, 32768, true, {1, 1}, 0, 24, 12288}) == 2048,
           "Single-rank must ignore DP prefill_interval");
    Harness h(4);
    h.opt.prefill_interval = 4;
    h.opt.prefill_flush_cap = 12288;
    for (int r = 0; r < 4; ++r) {
        for (int lane = 0; lane < 3; ++lane)
            h.add_decoder({r, lane});
        h.attach({r, 10}, 30000);
    }
    for (int step = 0; step < 4; ++step) {
        h.plan();
        expect(h.wave.pre == 0, "DEP4 cadence released early");
        h.commit();
    }
    h.plan();
    expect(h.hold == 0 && h.debt == 0, "DEP4 flush did not reset hold");
    for (int r = 0; r < 4; ++r)
        expect(h.wave.rows[static_cast<std::size_t>(r)] == 12288,
               "DEP4 flush did not apply custom 12288 cap");
}

void immediate_pure_prefill_and_decode_starvation() {
    Harness pure(4);
    pure.opt.prefill_interval = 24;
    pure.opt.prefill_flush_cap = 10240;
    for (int r = 0; r < 4; ++r)
        pure.attach({r, 0}, 20000);
    pure.plan();
    expect(pure.wave.dec == 0 && pure.hold == 0 && pure.debt == 0,
           "Pure prefill must flush immediately");
    for (int r = 0; r < 4; ++r)
        expect(pure.wave.rows[static_cast<std::size_t>(r)] == 10240,
               "Pure prefill did not use flush cap");

    Harness starving(8);
    starving.opt.prefill_interval = 32;
    for (int i = 0; i < 15; ++i)
        starving.add_decoder({i % 8, i / 8});
    starving.attach({0, 10}, 20000);
    starving.plan();
    expect(starving.wave.dec == 15 && starving.wave.pre > 0 && starving.hold == 0,
           "Decode starvation safety valve did not flush below 2*dp_ranks");

    starving.add_decoder({7, 1});
    starving.plan();
    expect(starving.wave.dec == 16 && starving.wave.pre == 0 && starving.hold == 1,
           "Cadence did not hold once active decodes reached 2*dp_ranks");
}

void waiting_queue_safety_valve() {
    Harness h(4);
    h.opt.prefill_interval = 24;
    h.opt.max_waiting = 16;
    for (int r = 0; r < 4; ++r) {
        for (int lane = 0; lane < 4; ++lane)
            h.add_decoder({r, lane});
        h.attach({r, 10}, 20000);
    }
    for (int i = 0; i < 11; ++i)
        h.ranks[2].q.push_back(h.make_job(1024));
    h.plan();
    expect(h.wave.pre == 0 && h.hold == 1, "Waiting valve triggered below max_waiting - 4");
    h.commit();

    h.ranks[2].staging.push_back(h.make_job(1024));
    h.plan();
    expect(h.wave.pre > 0 && h.hold == 0,
           "Waiting valve did not flush at max_waiting - 4 (q + staging)");
    for (int r = 0; r < 4; ++r)
        expect(h.wave.rows[static_cast<std::size_t>(r)] == 16384,
               "Waiting valve flush did not flush all ranks in lockstep");
}

void idle_lull_and_empty_wakeup() {
    Harness h(4);
    h.opt.prefill_interval = 6;
    for (int r = 0; r < 4; ++r)
        for (int lane = 0; lane < 3; ++lane)
            h.add_decoder({r, lane});
    for (int step = 0; step < 10; ++step) {
        h.plan();
        expect(h.wave.dec == 12 && h.wave.pre == 0 && h.hold == std::min(step + 1, 6),
               "Idle pure-decode cadence did not advance and saturate at interval");
        h.commit();
    }
    h.attach({0, 10}, 30000);
    h.plan();
    expect(h.wave.pre > 0 && h.hold == 0,
           "First arrival after quiet period did not flush immediately");
    h.commit();
    h.plan();
    expect(h.wave.pre == 0 && h.hold == 1, "Next wave after flush did not restart hold");
    for (int r = 0; r < 4; ++r)
        for (int lane = 0; lane < 3; ++lane) {
            auto& job = *h.ranks[static_cast<std::size_t>(r)].lanes[static_cast<std::size_t>(lane)];
            job.push_step({});
            job.push_step({});
        }
    auto& pre = *h.ranks[0].lanes[10];
    pre.push_step({});
    pre.push_step({});
    h.plan();
    expect(h.wave.width == 0 && h.hold == 1, "Empty backpressure wakeup corrupted cadence hold");
}

void balanced_vs_straggler_flush_dep8() {
    Harness h(8);
    h.opt.prefill_interval = 4;
    h.opt.max_waiting = 16;
    for (int r = 0; r < 8; ++r)
        for (int lane = 0; lane < 3; ++lane)
            h.add_decoder({r, lane});
    h.attach({0, 10}, 30000);
    h.hold = 4;
    h.plan();
    expect(h.wave.rows[0] == 8192 && h.hold == 0,
           "Solitary DEP8 straggler was not clamped to 8192");

    h.attach({1, 10}, 30000);
    h.attach({2, 10}, 30000);
    h.hold = 4;
    h.plan();
    expect(h.wave.rows[0] == 8192 && h.wave.rows[1] == 8192 && h.wave.rows[2] == 8192,
           "3/8 asymmetric DEP8 stragglers were not clamped to 8192");

    h.attach({3, 10}, 30000);
    h.hold = 4;
    h.plan();
    for (int r = 0; r < 4; ++r)
        expect(h.wave.rows[static_cast<std::size_t>(r)] == 16384,
               "Balanced 4/8 DEP8 flush did not get full 16384 cap");

    Harness medium(8);
    medium.opt.prefill_interval = 4;
    for (int r = 0; r < 8; ++r)
        for (int lane = 0; lane < 3; ++lane)
            medium.add_decoder({r, lane});
    medium.attach({0, 10}, 30000);
    for (int r = 1; r < 8; ++r)
        medium.attach({r, 10}, 2000);
    medium.hold = 4;
    medium.plan();
    expect(medium.wave.rows[0] == 16384,
           "All-active DEP8 flush (no light ranks) was wrongly clamped");

    Harness urgent(8);
    urgent.opt.prefill_interval = 16;
    urgent.opt.max_waiting = 16;
    for (int r = 0; r < 8; ++r)
        for (int lane = 0; lane < 3; ++lane)
            urgent.add_decoder({r, lane});
    urgent.attach({0, 10}, 30000);
    for (int i = 0; i < 12; ++i)
        urgent.ranks[0].q.push_back(urgent.make_job(1024));
    urgent.plan();
    expect(urgent.wave.rows[0] == 16384 && urgent.hold == 0,
           "Waiting-urgent solitary straggler did not get full flush cap");
}

void balanced_vs_straggler_flush_dep4() {
    Harness h(4);
    h.opt.prefill_interval = 16;
    h.opt.prefill_flush_cap = 24576;
    for (int r = 0; r < 4; ++r)
        for (int lane = 0; lane < 3; ++lane)
            h.add_decoder({r, lane});
    h.attach({0, 10}, 30000);
    h.hold = 16;
    h.plan();
    expect(h.wave.rows[0] == 8192 && h.hold == 0,
           "Solitary DEP4 straggler was not clamped to 8192");

    h.attach({1, 10}, 30000);
    h.hold = 16;
    h.plan();
    expect(h.wave.rows[0] == 24576 && h.wave.rows[1] == 24576,
           "Balanced 2/4 DEP4 flush did not get full 24576 cap");

    Harness pure(4);
    pure.opt.prefill_interval = 16;
    pure.opt.prefill_flush_cap = 24576;
    pure.attach({0, 10}, 30000);
    pure.plan();
    expect(pure.wave.dec == 0 && pure.wave.rows[0] == 24576,
           "Pure-prefill solitary prompt did not get full 24576 cap");
}

void dep4_legacy_quantile_cap_and_hold_threshold() {
    Harness h(4);
    h.attach({0, 0}, 100000);
    detail::PrefillPressure p1;
    for (const auto& rk : h.ranks)
        p1.add(rk);
    expect(p1.quantile_rows(4) == 0 && detail::dep_prefill_cap({4, 32768, true, p1}) == 2048,
           "Single straggler rank inflated DEP4 cap");
    h.attach({1, 0}, 5000);
    detail::PrefillPressure p2;
    for (const auto& rk : h.ranks)
        p2.add(rk);
    expect(p2.quantile_rows(4) == 5000 && detail::dep_prefill_cap({4, 32768, true, p2}) == 5120,
           "DEP4 2-rank upper-median quantile cap failed");
    h.attach({1, 1}, 4000);
    detail::PrefillPressure p2_hi;
    for (const auto& rk : h.ranks)
        p2_hi.add(rk);
    expect(p2_hi.quantile_rows(4) == 9000 &&
               detail::dep_prefill_cap({4, 32768, true, p2_hi}) == 6144,
           "DEP4 2-rank quantile cap did not reach 6144 ceiling");
    h.attach({2, 0}, 5000);
    detail::PrefillPressure p3;
    for (const auto& rk : h.ranks)
        p3.add(rk);
    expect(p3.quantile_rows(4) == 9000 && detail::dep_prefill_cap({4, 32768, true, p3}) == 6144,
           "DEP4 3-rank quantile cap failed");
    int debt = 0;
    int hold = 0;
    expect(!detail::dep_decide_skip_prefill(4, 55, {1, 1}, debt, hold),
           "DEP4 legacy held below 56 decodes");
    expect(detail::dep_decide_skip_prefill(4, 56, {1, 1}, debt, hold) && hold == 1,
           "DEP4 legacy did not hold at 56 decodes");
    expect(detail::dep_next_decode_debt({0, 100, 4, 6144, 4}) == 5,
           "DEP4 legacy decode debt exceeded 5");
}

void dep4_bypass_limit_and_wave_snapshot() {
    Harness h(4);
    h.opt.mixed_prefill_cap = 4096;
    h.add_decoder({1, 0});
    auto& oldest = h.attach({0, 60}, 65536);
    for (int wave = 0; wave < 64; ++wave) {
        h.attach({0, 0}, 4096);
        h.plan();
        expect(h.wave.plans[0].lane_count == 1 && h.wave.lanes[0][0].lane == 0,
               "DEP4 blocked short arrival before 524288 bypass debt limit");
        h.commit();
    }
    expect(oldest.bypass_debt == 524288 && oldest.pos == 0,
           "DEP4 bypass debt did not reach 524288");
    h.attach({0, 0}, 4096);
    h.plan();
    expect(h.wave.plans[0].lane_count == 1 && h.wave.lanes[0][0].lane == 60,
           "DEP4 did not serve oldest job once 524288 bypass debt saturated");
    h.wave.snapshot_pages();
    const auto& ln = h.wave.lanes[0][0];
    const auto orig = oldest.lease.pages;
    expect(ln.pages != orig.data() && ln.page_count == orig.size(),
           "DepWave::snapshot_pages did not detach page buffer from job lease");
    expect(std::equal(orig.begin(), orig.end(), ln.pages),
           "DepWave::snapshot_pages corrupted copied page IDs");
    oldest.lease.pages.assign(orig.size(), -1);
    expect(std::equal(orig.begin(), orig.end(), ln.pages),
           "Mutating job lease altered snapshotted wave pages");
}
}

int main() {
    try {
        hold_and_lockstep_flush_dep8();
        custom_flush_cap_and_clamping();
        immediate_pure_prefill_and_decode_starvation();
        waiting_queue_safety_valve();
        idle_lull_and_empty_wakeup();
        balanced_vs_straggler_flush_dep8();
        balanced_vs_straggler_flush_dep4();
        dep4_legacy_quantile_cap_and_hold_threshold();
        dep4_bypass_limit_and_wave_snapshot();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "dep_cadence.cpp:" << error.what() << '\n';
        return 1;
    }
}
