#include "sglang/model_deepseek_v41/detail/attention/state.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

namespace model = sglang::deepseek_v41;

constexpr int32_t window = 128;

void require(bool satisfied, std::string_view message) {
    if (!satisfied) {
        throw std::runtime_error(std::string(message));
    }
}

void wave_threshold() {
    require(!model::upper_prefill_enabled(767), "767 rows must use the ordinary target wave");
    require(model::upper_prefill_enabled(768), "768 rows must enable the upper replay cut");
    require(model::upper_prefill_enabled(769), "769 rows must enable the upper replay cut");
}

void lane_thresholds() {
    struct Trial {
        model::AttentionLane lane;
        int32_t expected{};
    };
    const std::array trials{
        Trial{{0, 0, 127, 0, 0, {}, 127, true, true}, 0},
        Trial{{0, 0, 128, 0, 0, {}, 128, true, true}, 0},
        Trial{{0, 0, 129, 0, 0, {}, 129, true, true}, 1},
        Trial{{0, 0, 767, 0, 0, {}, 767, true, true}, 639},
        Trial{{0, 0, 768, 0, 0, {}, 768, true, true}, 640},
        Trial{{0, 0, 769, 0, 0, {}, 769, true, true}, 641},
        Trial{{0, 0, 4097, 0, 0, {}, 4097, true, true}, 3969},
        Trial{{0, 32768, 65536, 0, 0, {}, 65536, true, true}, 65408},
        Trial{{0, 256, 800, 256, 117, {}, 800, true, true}, 672},
        Trial{{0, 65536, 65691, 0, 0, {}, 65691, true, true}, 65563},
        Trial{{0, 65536, 65663, 0, 0, {}, 65663, true, true}, 65536},
        Trial{{0, 117, 273, 256, 117, {}, 273, true, true}, 117},
        Trial{{0, 116, 383, 256, 116, {}, 383, true, true}, 116},
        Trial{{0, 116, 384, 256, 116, {}, 384, true, true}, 116},
        Trial{{0, 116, 385, 256, 116, {}, 385, true, true}, 257},
        Trial{{0, 0, 769, 0, 0, {}, 768, true, true}, 0},
        Trial{{0, 0, 769, 0, 0, {}, 769, true, false}, 0},
        Trial{{0, 0, 769, 0, 0, {}, 769, false, true}, 0},
    };
    for (const Trial& trial : trials) {
        require(model::upper_prefill_begin(trial.lane) == trial.expected,
                "Incorrect per-lane upper replay start");
    }
}

void require_span(const model::QuerySpan& span, int64_t ring, int64_t chunk, int32_t first,
                  int32_t end, int32_t chunk_first, int32_t pages, int32_t visible) {
    require(span.swa_ring_base == ring && span.swa_ring_rows == window &&
                span.swa_chunk_base == chunk && span.swa_first == first && span.swa_end == end &&
                span.swa_chunk_first == chunk_first && span.page_offset == pages &&
                span.global_visible == visible,
            "Incorrect attention span after the upper replay cut");
}

void mixed_wave() {
    const std::array lanes{
        model::AttentionLane{2, 0, 769, 0, 0, {}, 769, true, true},
        model::AttentionLane{0, 1021, 1027, 0, 0, {}, 1021, false, false},
        model::AttentionLane{3, 117, 273, 256, 117, {}, 273, true, true},
        model::AttentionLane{1, 2320, 2376, 0, 0, {}, 2376, true, false},
    };
    constexpr std::array<int32_t, 4> page_offsets{0, 4, 9, 11};
    constexpr std::array<int32_t, 4> window_starts{641, 1021, 145, 2320};
    model::AttentionPlan lower;
    for (size_t index = 0; index < lanes.size(); ++index) {
        const auto& lane = lanes[index];
        lower.lanes.push_back({.request = lane, .window_first = window_starts[index]});
        lower.append_rows(page_offsets[index], lane, 2);
    }
    require(lower.rows() == 987 && lower.spans[1].host.size() == 987,
            "The lower wave must retain both ratios and every original row");
    require(lower.retained_row(17) == 17, "The ordinary wave must preserve rank rows");
    require_span(lower.spans[1].host.at(641), 256, 0, 514, 642, 0, 0, 321);

    model::AttentionPlan upper;
    model::AttentionMetadata<model::QuerySpan> cut;
    upper.append_retained(lower, cut);
    require(upper.rows() == 346 && upper.retained_rows.size() == 346 && cut.host.size() == 346,
            "The upper wave must retain the cold suffix and all three other lanes");
    require(upper.spans[1].host.empty(), "The upper wave must not build an unused ratio-two span");
    require(upper.window_sources.host.size() == 318 && upper.window_sources.host.at(127) == 127 &&
                upper.window_sources.host.at(128) == 128 &&
                upper.window_sources.host.at(134) == 162 &&
                upper.window_sources.host.at(262) == 290,
            "Upper SWA staging must translate each lane without admitting omitted rows");

    struct Segment {
        int32_t upper_row;
        int32_t original_row;
        int32_t position;
        int32_t count;
        int32_t phase;
    };
    constexpr std::array segments{
        Segment{0, 641, 641, 128, SGLANG_DEEPSEEK_V41_ATTENTION_PREFILL},
        Segment{128, 769, 1021, 6, SGLANG_DEEPSEEK_V41_ATTENTION_DECODE},
        Segment{134, 775, 117, 156, SGLANG_DEEPSEEK_V41_ATTENTION_PREFILL},
        Segment{290, 931, 2320, 56, SGLANG_DEEPSEEK_V41_ATTENTION_PREFILL},
    };
    for (const Segment& segment : segments) {
        for (int32_t offset = 0; offset < segment.count; ++offset) {
            const auto row = static_cast<size_t>(segment.upper_row) + static_cast<size_t>(offset);
            const auto original =
                static_cast<size_t>(segment.original_row) + static_cast<size_t>(offset);
            require(upper.positions.host.at(row) == segment.position + offset &&
                        upper.retained_rows.at(row) == segment.original_row + offset,
                    "The upper row must preserve original causal position and lane order");
            require(lower.spans[0].host.at(original).attention_phase == segment.phase &&
                        lower.spans[1].host.at(original).attention_phase == segment.phase &&
                        cut.host.at(row).attention_phase == segment.phase &&
                        upper.spans[0].host.at(row).attention_phase == segment.phase,
                    "Full, cut, and retained spans must preserve the producing lane's phase");
        }
    }
    require_span(cut.host.at(0), 256, 0, 514, 642, 0, 0, 642);
    require_span(upper.spans[0].host.at(0), 256, 0, 641, 642, 641, 0, 642);
    require_span(cut.host.at(128), 0, 769, 894, 1022, 1021, 4, 1022);
    require_span(upper.spans[0].host.at(128), 0, 128, 894, 1022, 1021, 4, 1022);
    require_span(cut.host.at(134), 384, 775, 117, 118, 117, 9, 118);
    require_span(upper.spans[0].host.at(134), 384, 134, 117, 118, 117, 9, 118);
    require_span(upper.spans[0].host.at(290), 128, 290, 2193, 2321, 2320, 11, 2321);

    for (int32_t row = 931; row < 987; ++row) {
        require(upper.retained_row(row) == row - 641,
                "Every prompt score row must survive a neighboring lane's replay cut");
    }
    require(upper.retained_row(768) == 127 && upper.retained_row(985) == 344,
            "Score rows must refer to the proper lane after compaction");
    require(upper.retained_row(641) == 0 && upper.retained_row(643) == 2 &&
                upper.retained_row(770) == 129 && upper.retained_row(908) == 267,
            "Committed cold, accepted decode, and rewound rows must translate correctly");
    try {
        static_cast<void>(upper.retained_row(640));
    } catch (const std::logic_error&) {
        return;
    }
    throw std::runtime_error("A discarded row must not alias the next retained row");
}

void odd_remainder() {
    const model::AttentionLane lane{0, 65536, 65691, 0, 0, {}, 65691, true, true};
    model::AttentionPlan lower;
    lower.lanes.push_back({.request = lane, .window_first = 65563});
    lower.append_rows(15, lane, 2);
    model::AttentionPlan upper;
    model::AttentionMetadata<model::QuerySpan> cut;
    upper.append_retained(lower, cut);
    require(upper.rows() == 128 && upper.retained_row(27) == 0 && upper.retained_row(154) == 127,
            "Odd continuation must map the first and last committed suffix rows");
    require_span(cut.host.front(), 0, 0, 65436, 65564, 65536, 15, 65564);
    require_span(upper.spans[0].host.front(), 0, 0, 65563, 65564, 65563, 15, 65564);
    require_span(upper.spans[0].host.back(), 0, 0, 65563, 65691, 65563, 15, 65691);
}

void cooperative_replay(int32_t replay) {
    constexpr int32_t hit = 130816;
    constexpr int32_t wave_rows = 32768;
    constexpr int32_t page_offset = 19;
    const auto begin = hit - replay;
    const auto end = begin + wave_rows;
    const auto suffix = end - window;
    const model::AttentionLane lane{
        0, begin, end, hit, begin, {}, end, true, model::upper_prefill_enabled(wave_rows),
    };
    model::AttentionPlan lower;
    lower.lanes.push_back({.request = lane, .window_first = suffix});
    lower.append_rows(page_offset, lane, 2);
    model::AttentionPlan upper;
    model::AttentionMetadata<model::QuerySpan> cut;
    upper.append_retained(lower, cut);
    require(lower.rows() == wave_rows && upper.rows() == replay + window,
            "The first hit wave must keep all replay rows and the terminal suffix");
    for (int32_t row = 0; row < upper.rows(); ++row) {
        const bool replay_row = row < replay;
        const auto position = replay_row ? begin + row : suffix + row - replay;
        const auto original = position - begin;
        const auto original_floor = std::max(begin, position + 1 - window);
        require(upper.positions.host.at(row) == position && upper.retained_row(original) == row,
                "A retained cooperative row must keep its causal position");
        require_span(cut.host.at(row), 0, 0, original_floor, position + 1, begin, page_offset,
                     position + 1);
        if (replay_row) {
            require_span(upper.spans[0].host.at(row), 0, 0, original_floor, position + 1, begin,
                         page_offset, position + 1);
        } else {
            require_span(upper.spans[0].host.at(row), 0, replay, suffix, position + 1, suffix,
                         page_offset, position + 1);
            require(upper.window_sources.host.at(row - replay) == row,
                    "SWAs and DSpark must commit the contiguous terminal suffix");
        }
    }
    const auto expected_blocks = static_cast<size_t>(upper.rows()) * model::max_candidate_blocks;
    require(upper.candidate_elements == expected_blocks && upper.candidate_ranges.size() == 1,
            "The separated bands must use the original lane's candidate width");
}

void all_scored_replay() {
    constexpr int32_t hit = 130816;
    constexpr int32_t begin = hit - 140;
    constexpr int32_t end = begin + 32768;
    const model::AttentionLane scored{0, begin, end, hit, begin, {}, end, true, false};
    model::AttentionPlan lower;
    lower.lanes.push_back({.request = scored, .window_first = end - window});
    lower.append_rows(0, scored, 2);
    model::AttentionPlan upper;
    model::AttentionMetadata<model::QuerySpan> cut;
    upper.append_retained(lower, cut);
    require(upper.rows() == 0 && cut.host.empty() && lower.rows() == end - begin,
            "A scored hit wave must retain the full-width path");
    for (int32_t row = 0; row < lower.rows(); ++row) {
        require(upper.retained_row(row) == row && lower.positions.host.at(row) == begin + row,
                "A scored hit wave must preserve every original score row");
    }
}

struct CandidateSlice {
    int32_t end_row;
    int32_t ids_per_row;
    size_t first_id;
    size_t end_id;
};

void require_candidate_slices(const model::AttentionPlan& plan,
                              const std::array<CandidateSlice, 5>& expected) {
    require(plan.candidate_ranges.size() == expected.size(),
            "Adjacent lanes of equal width must share one candidate range");
    int32_t first_row = 0;
    for (size_t index = 0; index < expected.size(); ++index) {
        const auto& range = plan.candidate_ranges.at(index);
        const auto& slice = expected.at(index);
        require(range.end == slice.end_row && range.width == slice.ids_per_row,
                "Candidate padding must preserve logical rows and IDs per row");
        const auto range_ids =
            static_cast<size_t>(range.end - first_row) * static_cast<size_t>(range.width);
        const auto first_id = range.end_offset - range_ids;
        if (slice.ids_per_row == model::max_candidate_blocks) {
            require((first_id * sizeof(int32_t)) % 32 == 0,
                    "Paged candidate IDs must start at a 32-byte aligned offset");
        }
        require(first_id == slice.first_id && range.end_offset == slice.end_id,
                "Each candidate range must preserve its exact logical ID slice");
        first_row = range.end;
    }
    require(plan.rows() == first_row && plan.candidate_elements == expected.back().end_id,
            "Candidate allocation must cover the last logical ID after internal padding");
}

void mixed_candidate_ranges() {
    const std::array lanes{
        model::AttentionLane{0, 5, 6, 0, 0, {}, 5, false, false},
        model::AttentionLane{1, 6, 8, 0, 0, {}, 6, false, false},
        model::AttentionLane{2, 65536, 66305, 0, 0, {}, 66305, true, true},
        model::AttentionLane{3, 8, 11, 0, 0, {}, 8, false, false},
        model::AttentionLane{4, 70000, 70005, 0, 0, {}, 70000, false, false},
        model::AttentionLane{5, 7, 8, 0, 0, {}, 7, false, false},
    };
    model::AttentionPlan full;
    int32_t page_offset = 0;
    for (const auto& lane : lanes) {
        const auto first = std::max(lane.begin, lane.earliest_commit - window);
        full.lanes.push_back({.request = lane, .window_first = first});
        full.append_rows(page_offset++, lane, 2);
        full.append_candidates(lane);
    }
    model::AttentionPlan retained;
    model::AttentionMetadata<model::QuerySpan> cut;
    retained.append_retained(full, cut);
    constexpr std::array full_slices{
        CandidateSlice{3, 1, 0, 3},
        CandidateSlice{772, 2048, 8, 1'574'920},
        CandidateSlice{775, 2, 1'574'920, 1'574'926},
        CandidateSlice{780, 2048, 1'574'928, 1'585'168},
        CandidateSlice{781, 1, 1'585'168, 1'585'169},
    };
    constexpr std::array retained_slices{
        CandidateSlice{3, 1, 0, 3},
        CandidateSlice{131, 2048, 8, 262'152},
        CandidateSlice{134, 2, 262'152, 262'158},
        CandidateSlice{139, 2048, 262'160, 272'400},
        CandidateSlice{140, 1, 272'400, 272'401},
    };
    require_candidate_slices(full, full_slices);
    require_candidate_slices(retained, retained_slices);
}

void padded_decode_phase() {
    const model::AttentionLane lane{0, 1021, 1027, 0, 0, {}, 1022, false, false};
    model::AttentionPlan plan;
    plan.append_rows(0, lane, 2);
    plan.pad_decode(8);
    for (const auto& spans : plan.spans) {
        for (size_t row = 0; row < 6; ++row)
            require(spans.host.at(row).attention_phase == SGLANG_DEEPSEEK_V41_ATTENTION_DECODE,
                    "Graph padding must preserve the phase of every active decode row");
        for (size_t row = 6; row < 8; ++row)
            require(spans.host.at(row).attention_phase == SGLANG_DEEPSEEK_V41_ATTENTION_PREFILL &&
                        spans.host.at(row).swa_end == 0 && spans.host.at(row).global_visible == 0,
                    "Padded graph rows must have phase zero and no visible cache records");
    }
}
}

int main() {
    try {
        wave_threshold();
        lane_thresholds();
        mixed_wave();
        odd_remainder();
        for (const auto replay : {139, 140, 141})
            cooperative_replay(replay);
        all_scored_replay();
        mixed_candidate_ranges();
        padded_decode_phase();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    std::cout << "Upper prefill selection, row translation, candidate layout, and phase passed\n";
    return 0;
}
