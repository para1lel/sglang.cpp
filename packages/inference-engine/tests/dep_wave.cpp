#include "sglang/inference_engine/detail/dep_state.h"
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <source_location>
#include <stdexcept>
#include <string>
#include <utility>

namespace {
namespace detail = sglang::engine::detail;
using Location = std::source_location;
constexpr detail::PrefillCapArgs mixed{4, 32768, true, 1};
constexpr detail::PrefillCapArgs wide{4, 32768, true, 3};
constexpr int decoder = sglang::engine::kMaxDepLanes - 1;
constexpr int decode_phase = SGLANG_MODEL_DEP_PHASE_DECODE;
constexpr int prefill_phase = SGLANG_MODEL_DEP_PHASE_PREFILL;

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
struct Scenario {
    detail::DepRank rank{512};
    std::uint64_t sequence = 0;

    detail::DepJob& admit(Prompt p) {
        sglang::engine::EnginePrompt input;
        input.prompt.resize(p.length);
        input.options.max_new_tokens = p.lane == decoder ? 128 : 1;
        auto& slot = rank.lanes[p.lane];
        slot = std::make_shared<detail::DepJob>(++sequence, std::move(input), 5, false,
                                                std::make_shared<detail::JobSignal>());
        auto& job = *slot;
        job.lane = p.lane;
        job.mark_admitted(p.hit);
        constexpr sglang::engine::cache::DepPrefix cold{};
        if (!rank.cache.acquire(cold, detail::dep_pages_for(p.length + 128), job.lease))
            throw std::runtime_error("Insufficient pages for test prompt");
        if (p.hit != 0) {
            rank.cache.publish(job.lease, job.in.prompt, {}, {}, p.hit, {});
            job.rbegin = p.hit - 140;
        }
        job.pos = p.lane == decoder ? job.pend : job.rbegin;
        return job;
    }
    void retire(int lane) {
        auto& slot = rank.lanes[lane];
        rank.cache.release(slot->lease);
        slot.reset();
    }
    void wave(std::initializer_list<Span> expected, detail::PrefillCapArgs mode = mixed,
              Location caller = Location::current()) {
        const auto require = [line = caller.line()](bool ok, const char* message) {
            if (!ok)
                throw std::runtime_error(std::to_string(line) + ": " + message);
        };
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
            job.pos = lane.end;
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
};

void remaining_work_and_replay() {
    Scenario s;
    s.admit({5, 30000});
    s.admit({7, 5100});
    s.admit({8, 13052, 8192});
    s.admit({1, 5000});
    s.admit({6, 4920});
    s.wave({{6, 0, 2048}});
    s.wave({{6, 2048, 4096}});
    s.wave({{6, 4096, 4920}, {8, 8052, 9276}});
    s.wave({{8, 9276, 11324}});
    s.wave({{8, 11324, 13052}, {1, 0, 320}});
}
void oldest_after_exact_limit() {
    Scenario s;
    s.admit({9, 32000});
    s.admit({3, 8193});
    s.wave({{9, 0, 4096}}, wide);
    s.admit({7, 8192});
    s.admit({5, 8192});
    s.admit({1, 8192});
    s.wave({{7, 0, 4096}}, wide);
    s.wave({{7, 4096, 8192}}, wide);
    s.wave({{5, 0, 4096}}, wide);
    s.wave({{5, 4096, 8192}}, wide);
    s.wave({{9, 4096, 8192}}, wide);
    s.wave({{1, 0, 4096}}, wide);
}
void decode_and_short_prefill_residual() {
    Scenario s;
    s.admit({decoder, 64});
    s.admit({2, 30000});
    s.admit({3, 8192});
    s.admit({4, 8192});
    s.admit({5, 1034});
    s.admit({6, 1000});
    s.wave({{decoder, 64, 70}, {6, 0, 1000}, {5, 0, 1034}, {3, 0, 2056}}, wide);
    s.wave({{decoder, 70, 76}, {3, 2056, 6146}}, wide);
    s.wave({{decoder, 76, 82}, {3, 6146, 8192}, {4, 0, 2044}}, wide);
    s.wave({{decoder, 82, 88}, {2, 0, 4090}}, wide);
    s.wave({{decoder, 88, 94}, {4, 2044, 6134}}, wide);
}
void cancellation_and_slot_reuse() {
    Scenario s;
    auto& oldest = s.admit({2, 30000});
    s.admit({3, 8192});
    s.admit({4, 8192});
    s.wave({{3, 0, 4096}}, wide);
    s.wave({{3, 4096, 8192}}, wide);
    s.wave({{4, 0, 4096}}, wide);
    s.wave({{4, 4096, 8192}}, wide);
    oldest.mark_cancelled();
    s.retire(2);
    s.admit({2, 30000});
    s.admit({1, 5000});
    s.wave({{1, 0, 4096}}, wide);
}
void tiny_cap_and_backpressure() {
    Scenario s;
    s.admit({decoder, 64});
    s.admit({4, 30000});
    s.admit({3, 12});
    for (const auto prompt : {Prompt{2, 1}, Prompt{1, 8}}) {
        auto& full = s.admit(prompt);
        full.push_step({});
        full.push_step({});
    }
    s.wave({{decoder, 64, 70}}, {4, 6, true, 1});
    s.wave({{decoder, 70, 76}, {3, 0, 1}}, {4, 7, true, 1});
}
void legacy_order() {
    Scenario pure;
    pure.admit({2, 32000});
    pure.admit({1, 5000});
    pure.wave({{2, 0, 2048}}, {4, 2048, false, 1});
    pure.wave({{1, 0, 5000}, {2, 2048, 5240}}, {4, 32768, false, 1});
    Scenario single;
    single.admit({decoder, 64});
    single.admit({2, 32000});
    single.admit({1, 5000});
    single.wave({{decoder, 64, 70}, {2, 0, 2042}}, {1, 32768, true, 1});
}
}

int main() {
    try {
        remaining_work_and_replay();
        oldest_after_exact_limit();
        decode_and_short_prefill_residual();
        cancellation_and_slot_reuse();
        tiny_cap_and_backpressure();
        legacy_order();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "dep_wave.cpp:" << error.what() << '\n';
        return 1;
    }
}
