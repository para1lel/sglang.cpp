#include "sglang/model_deepseek_v41/detail/attention/state.h"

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
    };
    constexpr std::array segments{
        Segment{0, 641, 641, 128},
        Segment{128, 769, 1021, 6},
        Segment{134, 775, 117, 156},
        Segment{290, 931, 2320, 56},
    };
    for (const Segment& segment : segments) {
        for (int32_t offset = 0; offset < segment.count; ++offset) {
            const auto row = static_cast<size_t>(segment.upper_row) + static_cast<size_t>(offset);
            require(upper.positions.host.at(row) == segment.position + offset &&
                        upper.retained_rows.at(row) == segment.original_row + offset,
                    "The upper row must preserve original causal position and lane order");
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

}

int main() {
    try {
        wave_threshold();
        lane_thresholds();
        mixed_wave();
        odd_remainder();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    std::cout << "Upper prefill selection and mixed-wave row translation passed\n";
    return 0;
}
