#include "sglang/model_deepseek_v41/detail/attention/state.h"

#include <algorithm>
#include <stdexcept>
#ifdef SGLANG_DEEPSEEK_V41_FUSED_ATTENTION
    #include <unordered_map>
#endif

namespace sglang::deepseek_v41 {

template <typename T> const T* AttentionMetadata<T>::data() const noexcept {
    return static_cast<const T*>(device.data());
}

template <typename T> void AttentionMetadata<T>::upload(int rank_device, cudaStream_t stream) {
    if (host.empty())
        return;
    const size_t bytes = host.size() * sizeof(T);
    device.reserve(rank_device, bytes);
    check_cuda(cudaMemcpyAsync(device.data(), host.data(), bytes, cudaMemcpyHostToDevice, stream),
               "Upload target attention metadata");
}

template struct AttentionMetadata<int32_t>;
template struct AttentionMetadata<int64_t>;
template struct AttentionMetadata<QuerySpan>;
template struct AttentionMetadata<PairEmission>;
#ifdef SGLANG_DEEPSEEK_V41_FUSED_ATTENTION
template struct AttentionMetadata<FlashMlaGatherPage>;
#endif

int32_t AttentionPlan::rows() const noexcept {
    return static_cast<int32_t>(positions.host.size());
}

bool upper_prefill_enabled(int32_t rank_rows) noexcept {
    constexpr int32_t min_rows = 768;
    return rank_rows >= min_rows;
}

int32_t upper_prefill_begin(const AttentionLane& lane) noexcept {
    const auto begin = lane.end - attention_window;
    if (!lane.allow_upper_trim || !lane.prefill || lane.earliest_commit != lane.end ||
        begin <= std::max(lane.begin, lane.prefix_hit))
        return lane.begin;
    return begin;
}

int32_t upper_prefill_layer() noexcept {
    return candidate_layer;
}

namespace {

int32_t candidate_width(int32_t visible) {
    return std::min(max_candidate_blocks,
                    (visible + candidate_block_width - 1) / candidate_block_width);
}

size_t align_candidate_range(size_t elements) noexcept {
    constexpr size_t alignment = 32 / sizeof(int32_t);
    static_assert(max_candidate_blocks % alignment == 0);
    return (elements + alignment - 1) & ~(alignment - 1);
}
}

void AttentionPlan::append_candidates(const AttentionLane& lane) {
    const auto width = candidate_width(lane.end);
    const auto end = rows();
    const bool extends = !candidate_ranges.empty() && candidate_ranges.back().width == width;
    if (!extends)
        candidate_elements = align_candidate_range(candidate_elements);
    candidate_elements += static_cast<size_t>(lane.end - lane.begin) * width;
    if (extends)
        candidate_ranges.back() = {end, width, candidate_elements};
    else
        candidate_ranges.push_back({end, width, candidate_elements});
}

#ifdef SGLANG_DEEPSEEK_V41_FUSED_ATTENTION
void AttentionPlan::append_mode(const AttentionLane& lane) {
    const auto mode = lane.prefill ? FlashMlaMode::prefill : FlashMlaMode::decode;
    if (!mode_ranges.empty() && mode_ranges.back().mode == mode)
        mode_ranges.back().end = rows();
    else
        mode_ranges.push_back({rows(), mode});
}
#endif

int32_t AttentionPlan::max_candidate_width() const noexcept {
    return candidate_width(max_visible[0]);
}

void AttentionPlan::reset() {
    lanes.clear();
    fresh.clear();
    candidate_ranges.clear();
    retained_rows.clear();
#ifdef SGLANG_DEEPSEEK_V41_FUSED_ATTENTION
    mode_ranges.clear();
#endif
    positions.host.clear();
    pages.host.clear();
    for (auto& span : spans)
        span.host.clear();
    for (auto& emission : emissions) {
        emission.slots.host.clear();
        emission.positions.host.clear();
    }
    pairs.host.clear();
    window_sources.host.clear();
    tail_sources.host.clear();
    max_visible = {};
    fresh_rows = 0;
    candidate_elements = 0;
}

void AttentionPlan::upload(int device, cudaStream_t stream) {
    positions.upload(device, stream);
    pages.upload(device, stream);
    for (auto& span : spans)
        span.upload(device, stream);
    for (auto& emission : emissions) {
        emission.slots.upload(device, stream);
        emission.positions.upload(device, stream);
    }
    pairs.upload(device, stream);
    window_sources.upload(device, stream);
    tail_sources.upload(device, stream);
}

size_t AttentionPlan::device_bytes() const noexcept {
    auto bytes = positions.device.size() + pages.device.size() + pairs.device.size() +
                 window_sources.device.size() + tail_sources.device.size() +
                 window_commit_sources.device.size() + window_commit_slots.device.size() +
                 tail_commit_sources.device.size() + tail_commit_slots.device.size();
    for (size_t i = 0; i < spans.size(); ++i)
        bytes += spans[i].device.size() + emissions[i].slots.device.size() +
                 emissions[i].positions.device.size();
    return bytes;
}

void TargetAttentionState::prepare(std::span<const AttentionLane> lanes, cudaStream_t stream) {
    const DeviceGuard guard(device);
    plan.reset();
    upper.reset();
    cut_spans.host.clear();
    for (auto lane : lanes) {
        if (lane.earliest_commit < 0)
            lane.earliest_commit = lane.begin;
        append(lane);
    }
#ifdef SGLANG_DEEPSEEK_V41_FUSED_ATTENTION
    plan_owner_gather(stream);
#endif
    upper.append_retained(plan, cut_spans);
    reserve();
    if (wide_projection.enabled(plan.rows())) {
        wide_projection.reserve();
        wide_projection.prepare(wide_weights, stream);
    }
    plan.upload(device, stream);
#ifdef SGLANG_DEEPSEEK_V41_FUSED_ATTENTION
    prepare_rotary(plan, stream);
#endif
}

void AttentionPlan::append_retained(const AttentionPlan& full,
                                    AttentionMetadata<QuerySpan>& cut_spans) {
    if (std::ranges::none_of(full.lanes, [](const AttentionBatchLane& lane) {
            return upper_prefill_begin(lane.request) != lane.request.begin;
        }))
        return;
    int32_t lower_row = 0;
    for (const auto& lower : full.lanes) {
        const auto& original = lower.request;
        const auto suffix = upper_prefill_begin(original);
        const auto first = full.spans[0].host.begin();
        const auto page_offset = first[lower_row].page_offset;
        const auto append_span = [&](const AttentionLane& span) {
            append_rows(page_offset, span, 1);
            const auto begin = lower_row + span.begin - original.begin;
            const auto end = lower_row + span.end - original.begin;
            cut_spans.host.insert(cut_spans.host.end(), first + begin, first + end);
            for (int32_t row = begin; row < end; ++row)
                retained_rows.push_back(row);
        };
        const auto lane_base = rows();
        auto lane = original;
        if (suffix != original.begin && original.prefix_hit > original.begin) {
            lane.end = original.prefix_hit;
            append_span(lane);
        }
        lane = original;
        lane.begin = suffix;
        if (suffix != original.begin)
            lane.swa_floor = suffix;
        const auto suffix_base = rows();
        append_span(lane);
        for (int32_t position = lower.window_first; position < original.end; ++position)
            window_sources.host.push_back(suffix_base + position - suffix);
        lane.begin = lane.end - (rows() - lane_base);
        append_candidates(lane);
#ifdef SGLANG_DEEPSEEK_V41_FUSED_ATTENTION
        append_mode(original);
#endif
        lower_row += original.end - original.begin;
    }
}

int32_t AttentionPlan::retained_row(int32_t row) const {
    if (retained_rows.empty())
        return row;
    const auto retained = std::ranges::lower_bound(retained_rows, row);
    if (retained == retained_rows.end() || *retained != row)
        throw std::logic_error("Selected an elided DeepSeek prefill row");
    return static_cast<int32_t>(retained - retained_rows.begin());
}

#ifdef SGLANG_DEEPSEEK_V41_FUSED_ATTENTION
void TargetAttentionState::plan_owner_gather(cudaStream_t stream) {
    constexpr int32_t minimum_rows = 128;
    constexpr int32_t max_slots = 131072;
    gather.pages.host.clear();
    gather.page_slots.host.clear();
    gather.ring_rows.host.clear();
    if (plan.rows() < minimum_rows || plan.mode_ranges.size() != 1 ||
        plan.mode_ranges.front().mode != FlashMlaMode::prefill || plan.max_visible[0] > max_slots ||
        page_tokens > max_slots)
        return;

    const auto max_pages = static_cast<size_t>(max_slots / page_tokens);
    std::unordered_map<int32_t, int32_t> page_slots;
    page_slots.reserve(std::min(max_pages, plan.pages.host.size()));
    size_t page_offset = 0;
    for (const auto& lane : plan.lanes) {
        for (int32_t first = 0; first < lane.request.end; first += page_tokens) {
            const auto physical = plan.pages.host[page_offset++];
            const auto tokens = std::min(page_tokens, lane.request.end - first);
            const auto [slot, inserted] =
                page_slots.try_emplace(physical, static_cast<int32_t>(gather.pages.host.size()));
            if (inserted) {
                if (gather.pages.host.size() == max_pages) {
                    gather.pages.host.clear();
                    gather.page_slots.host.clear();
                    return;
                }
                gather.pages.host.push_back({physical, tokens});
            } else {
                auto& page = gather.pages.host[slot->second];
                page.tokens = std::max(page.tokens, tokens);
            }
            gather.page_slots.host.push_back(slot->second);
        }
    }
    const auto bank_rows = static_cast<int32_t>(gather.pages.host.size()) * page_tokens +
                           plan.rows() + static_cast<int32_t>(cursors.size()) * attention_window;
    const auto tile = std::min(plan.rows(), attention_tile_rows);
    const auto top_k = std::min(max_index_topk, plan.max_visible[0]);
    const auto gathered_bytes = static_cast<size_t>(bank_rows) * head_width * bf16_bytes +
                                flashmla_gathered_workspace(tile, top_k);
    if (gathered_bytes >= flashmla_fused_workspace(tile, top_k, FlashMlaMode::prefill)) {
        gather.pages.host.clear();
        gather.page_slots.host.clear();
        return;
    }
    gather.ring_rows.host.resize(cursors.size() * attention_window, -1);
    for (const auto& lane : plan.lanes) {
        const auto& request = lane.request;
        const auto first = std::max(request.swa_floor, request.begin + 1 - attention_window);
        for (int32_t position = first; position < request.begin; ++position) {
            const auto row = request.slot * attention_window + position % attention_window;
            gather.ring_rows.host[row] = row;
        }
    }
    gather.pages.upload(device, stream);
    gather.page_slots.upload(device, stream);
    gather.ring_rows.upload(device, stream);
}

void TargetAttentionState::prepare_rotary(const AttentionPlan& batch, cudaStream_t stream) {
    if (batch.rows() == 0)
        return;
    check_cuda(flashmla_rotary_rows(batch.positions.data(), frequencies(-1),
                                    static_cast<float*>(work.rotary_rows[0].data()), batch.rows(),
                                    stream),
               "Prepare uncompressed target rotary rows");
    check_cuda(flashmla_rotary_rows(batch.positions.data(), frequencies(0),
                                    static_cast<float*>(work.rotary_rows[1].data()), batch.rows(),
                                    stream),
               "Prepare compressed target rotary rows");
}
#endif

void TargetAttentionState::append(const AttentionLane& lane) {
    if (lane.slot < 0 || static_cast<size_t>(lane.slot) >= cursors.size() || lane.swa_floor < 0 ||
        lane.begin < lane.swa_floor || lane.end <= lane.begin || lane.end > max_positions ||
        lane.prefix_hit < 0 || lane.prefix_hit % page_tokens != 0 ||
        (lane.prefix_hit != 0 ? lane.swa_floor > lane.prefix_hit : lane.swa_floor != 0) ||
        lane.earliest_commit < lane.begin || lane.earliest_commit > lane.end)
        throw std::invalid_argument("Invalid target attention lane");
    const auto& cursor = cursors[lane.slot];
    if (lane.begin != lane.swa_floor &&
        (lane.begin != cursor.end || lane.swa_floor != cursor.floor ||
         lane.prefix_hit != cursor.prefix_hit))
        throw std::invalid_argument("Noncontiguous target attention lane");
    if (std::any_of(plan.lanes.begin(), plan.lanes.end(), [&](const AttentionBatchLane& current) {
            return current.request.slot == lane.slot;
        }))
        throw std::invalid_argument("Repeated target attention lane");
    const int32_t page_count = ((lane.end - 1) / page_tokens) + 1;
    if (lane.pages.size() < static_cast<size_t>(page_count))
        throw std::invalid_argument("Missing target attention cache page");
    const auto pages = lane.pages.first(page_count);
    if (std::any_of(pages.begin(), pages.end(),
                    [&](int32_t page) { return page < 0 || page >= page_capacity; }))
        throw std::invalid_argument("Invalid target attention cache page");
    const auto row_base = plan.rows();
    const auto page_offset = static_cast<int32_t>(plan.pages.host.size());
    plan.pages.host.insert(plan.pages.host.end(), pages.begin(), pages.end());
    plan.append_rows(page_offset, lane, 2);
    plan.append_candidates(lane);
#ifdef SGLANG_DEEPSEEK_V41_FUSED_ATTENTION
    plan.append_mode(lane);
#endif
    append_emissions(lane, row_base);
    stage_lane(lane, row_base);
}

void AttentionPlan::append_rows(int32_t page_offset, const AttentionLane& lane,
                                int32_t query_ratios) {
    const auto row_base = rows();
    const int64_t ring_base = static_cast<int64_t>(lane.slot) * attention_window;
    for (int32_t position = lane.begin; position < lane.end; ++position) {
        const int32_t first = std::max(lane.swa_floor, position + 1 - attention_window);
        positions.host.push_back(position);
        for (int32_t ratio = 1; ratio <= query_ratios; ++ratio) {
            spans[ratio - 1].host.push_back({
                ring_base,
                row_base,
                attention_window,
                first,
                position + 1,
                lane.begin,
                page_offset,
                (position + 1) / ratio,
            });
        }
    }
    for (int32_t ratio = 1; ratio <= query_ratios; ++ratio)
        max_visible[ratio - 1] = std::max(max_visible[ratio - 1], lane.end / ratio);
}

void TargetAttentionState::append_emissions(const AttentionLane& lane, int32_t row_base) {
    const auto first = std::max(lane.begin, lane.prefix_hit);
    if (first >= lane.end)
        return;
    const auto input_row = row_base + first - lane.begin;
    const auto count = lane.end - first;
    if (!plan.fresh.empty() && plan.fresh.back().input_row + plan.fresh.back().count == input_row)
        plan.fresh.back().count += count;
    else
        plan.fresh.push_back({input_row, plan.fresh_rows, count});
    for (int32_t position = first; position < lane.end; ++position) {
        const auto page = static_cast<int64_t>(lane.pages[position / page_tokens]);
        const int32_t offset = position % page_tokens;
        plan.emissions[0].slots.host.push_back((page * page_tokens) + offset);
        plan.emissions[0].positions.host.push_back(position);
        if (position % 2 != 0) {
            const auto right = plan.fresh_rows + position - first;
            const auto left = position == first ? -lane.slot - 1 : right - 1;
            plan.pairs.host.push_back({left, right});
            plan.emissions[1].slots.host.push_back((page * (page_tokens / 2)) + (offset / 2));
            plan.emissions[1].positions.host.push_back(position - 1);
        }
    }
    plan.fresh_rows += count;
}

void TargetAttentionState::stage_lane(const AttentionLane& lane, int32_t row_base) {
    const auto window_first = std::max(lane.begin, lane.earliest_commit - attention_window);
    const auto tail_start = std::max({lane.begin, lane.prefix_hit, lane.earliest_commit - 1});
    const auto tail_first = tail_start + (tail_start % 2);
    const auto window_base = static_cast<int32_t>(plan.window_sources.host.size());
    const auto tail_base = static_cast<int32_t>(plan.tail_sources.host.size());
    auto request = lane;
    request.pages = {};
    plan.lanes.push_back({request, window_first, window_base, tail_first, tail_base});
    for (int32_t position = window_first; position < lane.end; ++position)
        plan.window_sources.host.push_back(row_base + position - lane.begin);
    for (int32_t position = tail_first; position < lane.end; position += 2)
        plan.tail_sources.host.push_back(plan.fresh_rows - (lane.end - position));
}

void TargetAttentionState::plan_commit(std::span<const int32_t> ends) {
    if (ends.size() != plan.lanes.size())
        throw std::invalid_argument("Invalid target attention commit size");
    plan.window_commit_sources.host.clear();
    plan.window_commit_slots.host.clear();
    plan.tail_commit_sources.host.clear();
    plan.tail_commit_slots.host.clear();
    for (size_t i = 0; i < ends.size(); ++i) {
        const auto& lane = plan.lanes[i];
        const auto end = ends[i];
        if (end < lane.request.earliest_commit || end > lane.request.end)
            throw std::invalid_argument("Invalid target attention commit position");
        const int64_t ring_base = static_cast<int64_t>(lane.request.slot) * attention_window;
        const auto begin = std::max(lane.request.begin, end - attention_window);
        for (int32_t position = begin; position < end; ++position) {
            plan.window_commit_sources.host.push_back(lane.window_base + position -
                                                      lane.window_first);
            plan.window_commit_slots.host.push_back(ring_base + (position % attention_window));
        }
        if (end % 2 != 0 && end - 1 >= lane.tail_first) {
            const auto tail = (end - 1 - lane.tail_first) / 2;
            plan.tail_commit_sources.host.push_back(lane.tail_base + tail);
            plan.tail_commit_slots.host.push_back(lane.request.slot);
        }
    }
}

void TargetAttentionState::commit(std::span<const int32_t> ends, cudaStream_t stream) {
    const DeviceGuard guard(device);
    plan_commit(ends);
    auto& windows = plan.window_commit_sources;
    auto& window_slots = plan.window_commit_slots;
    auto& tails = plan.tail_commit_sources;
    auto& tail_slots = plan.tail_commit_slots;
    windows.upload(device, stream);
    window_slots.upload(device, stream);
    tails.upload(device, stream);
    tail_slots.upload(device, stream);
    if (!windows.host.empty()) {
        const auto count = static_cast<int32_t>(windows.host.size());
        for (int32_t layer = 0; layer < target_layers; ++layer) {
            check_cuda(copy_cache_rows(staged_window_at(layer), windows.data(), window_slots.data(),
                                       ring_at(layer), count, swa_row_bytes, stream),
                       "Commit target sliding window");
        }
    }
    if (!tails.host.empty()) {
        const auto count = static_cast<int32_t>(tails.host.size());
        for (int32_t owner = 0; owner < static_cast<int32_t>(owners.size()) - 1; ++owner) {
            const auto& cache = owners[owner];
            check_cuda(copy_cache_rows(cache.tail.data(), tails.data(), tail_slots.data(),
                                       cache.saved.data(), count, head_width * sizeof(float),
                                       stream),
                       "Commit target compressor values");
            check_cuda(copy_cache_rows(cache.tail_gates.data(), tails.data(), tail_slots.data(),
                                       cache.saved_gates.data(), count, head_width * sizeof(float),
                                       stream),
                       "Commit target compressor gates");
        }
    }
    for (size_t i = 0; i < ends.size(); ++i) {
        const auto& lane = plan.lanes[i].request;
        cursors[lane.slot] = {ends[i], lane.swa_floor, lane.prefix_hit};
    }
}

}
