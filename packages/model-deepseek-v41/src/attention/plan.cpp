#include "sglang/model_deepseek_v41/detail/attention/state.h"

#include "sglang/ops/detail/sparse_prefill.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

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

void AttentionPlan::plan_sparse_prefill() {
    const auto& entries = spans[0].host;
    for (int32_t begin = 0; begin < rows();) {
        const auto phase = entries[begin].attention_phase;
        const auto boundary =
            std::find_if(entries.begin() + begin + 1, entries.end(),
                         [phase](const QuerySpan& span) { return span.attention_phase != phase; });
        const auto end = static_cast<int32_t>(boundary - entries.begin());
        const bool wide = phase == SGLANG_DEEPSEEK_V41_ATTENTION_PREFILL;
        sparse_prefill_runs.push_back({end, wide});
        if (!wide)
            legacy_sparse_rows = std::max(legacy_sparse_rows, end - begin);
        begin = end;
    }
}

void AttentionPlan::plan_fused_prefill(FusedPrefillScratch scratch) {
    constexpr auto row_bytes = static_cast<size_t>(head_width) * bf16_bytes;
    const bool sole_lane = lanes.size() == 1;
    if (!sole_lane && scratch.shared_kv_limit == 0)
        return;
    int32_t offset = 0;
    for (const auto& lane : lanes) {
        const auto& request = lane.request;
        const auto end = offset + request.end - request.begin;
        FusedPrefillRun run{offset, end};
        offset = end;
        const auto fresh_rows = request.end - std::max(request.begin, request.prefix_hit);
        if (!request.prefill || fresh_rows < attention_projection_prefill_rows)
            continue;
        for (size_t ratio = sole_lane ? 0 : 1; ratio < spans.size(); ++ratio) {
            const auto& first = spans[ratio].host[run.begin];
            const auto& last = spans[ratio].host[run.end - 1];
            const auto total = last.global_visible + last.swa_end - first.swa_first;
            const auto bytes = static_cast<size_t>(total) * row_bytes;
            if (bytes <= scratch.dedicated) {
                run.kv_rows[ratio] = total;
            } else if (ratio == 1 && total <= scratch.shared_kv_limit && bytes <= scratch.shared) {
                constexpr size_t alignment = 256;
                const auto start = (scratch.shared - bytes) & ~(alignment - 1);
                if (start >= scratch.live_prefix && start != 0) {
                    run.scratch_offset = start;
                    run.kv_rows[ratio] = total;
                }
            }
            run.compact[ratio] =
                scratch.compact && bytes > scratch.dedicated && run.kv_rows[ratio] == 0;
        }
        if (run.kv_rows[0] != 0 || run.kv_rows[1] != 0 || run.compact[0] || run.compact[1])
            fused_prefill_runs.push_back(run);
    }
}

void AttentionPlan::plan_compact_prefill(const AttentionPlan& full) {
    if (retained_rows.empty())
        return;
    auto first = retained_rows.begin();
    for (const auto& run : full.fused_prefill_runs) {
        if (!run.compact[0])
            continue;
        first = std::ranges::lower_bound(first, retained_rows.end(), run.begin);
        const auto last = std::ranges::lower_bound(first, retained_rows.end(), run.end);
        if (first != last) {
            fused_prefill_runs.push_back({
                .begin = static_cast<int32_t>(first - retained_rows.begin()),
                .end = static_cast<int32_t>(last - retained_rows.begin()),
                .compact = {true, false},
            });
        }
        first = last;
    }
}

void AttentionPlan::reset() {
    lanes.clear();
    fresh.clear();
    candidate_ranges.clear();
    sparse_prefill_runs.clear();
    fused_prefill_runs.clear();
    retained_rows.clear();
    media_copies.clear();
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
    legacy_sparse_rows = 0;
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

bool decode_graph_eligible(std::span<const AttentionLane> lanes, int32_t graph_rows) noexcept {
    constexpr int32_t max_rows = 144;
    constexpr int32_t max_lane_rows = 6;
    if (graph_rows <= 0 || graph_rows > max_rows)
        return false;
    auto remaining = graph_rows;
    for (const auto& lane : lanes) {
        const int64_t count = static_cast<int64_t>(lane.end) - lane.begin;
        if (lane.prefill || lane.begin < lane.prefix_hit || count <= 0 || count > max_lane_rows ||
            count > remaining)
            return false;
        remaining -= static_cast<int32_t>(count);
    }
    return true;
}

void TargetAttentionState::prepare(std::span<const AttentionLane> lanes, cudaStream_t stream,
                                   int32_t padded_rows, bool use_graph_workspace) {
    const DeviceGuard guard(device);
    if (padded_rows != 0 && !decode_graph_eligible(lanes, padded_rows))
        throw std::invalid_argument("Invalid target attention padded decode batch");
    padded_decode = padded_rows != 0;
    if (graph_workspace != use_graph_workspace) {
        std::swap(plan, inactive_plan);
        std::swap(work, inactive_work);
        graph_workspace = use_graph_workspace;
    }
    plan.reset();
    upper.reset();
    gathered_prefill_owner = -1;
    gathered_prefill_run = nullptr;
    cut_spans.host.clear();
    for (auto lane : lanes) {
        if (lane.earliest_commit < 0)
            lane.earliest_commit = lane.begin;
        append(lane);
    }
    upper.append_retained(plan, cut_spans);
    if (padded_decode)
        plan.pad_decode(padded_rows);
    if (graph_workspace)
        reserve_decode_metadata(padded_rows);
    if (!padded_decode && operators.supports_wide_sparse_prefill()) {
        plan.plan_sparse_prefill();
        upper.plan_sparse_prefill();
    }
    reserve();
    if (!padded_decode && fused_kv.data() != nullptr) {
        const auto shape = tile_scratch_shape();
        const auto shared_limit =
            plan.sparse_prefill_runs.empty() ? 0 : operators.fused_sparse_prefill_shared_kv_limit();
        constexpr auto compact_bank_bytes =
            static_cast<size_t>(fused_sparse_prefill_kv_limit) * head_width * bf16_bytes;
        const auto compact_scratch =
            operators.compact_sparse_prefill_workspace(compact_sparse_prefill_tile_limit);
        plan.plan_fused_prefill({
            fused_kv.size(),
            tile_scratch.size(),
            tile_scratch_bytes(shape),
            shared_limit,
            fused_kv.size() >= compact_bank_bytes && compact_scratch != 0 &&
                compact_scratch <= tile_scratch.size(),
        });
        upper.plan_compact_prefill(plan);
    }
    if (wide_projection.enabled(plan.rows())) {
        wide_projection.reserve();
        wide_projection.prepare(wide_weights, stream);
    }
    plan.upload(device, stream);
    prepare_rotary(plan, stream);
}

void AttentionPlan::pad_decode(int32_t rows) {
    const auto capacity = static_cast<size_t>(rows);
    positions.host.resize(capacity);
    window_sources.host.resize(capacity, -1);
    tail_sources.host.resize(capacity, -1);
    pairs.host.resize(capacity, {0, -1});
    fresh = {{0, 0, rows}};
    fresh_rows = rows;
    candidate_elements = capacity * max_candidate_blocks;
    candidate_ranges = {{rows, max_candidate_blocks, candidate_elements}};
    for (size_t i = 0; i < spans.size(); ++i) {
        max_visible[i] = max_positions / (static_cast<int32_t>(i) + 1);
        spans[i].host.resize(capacity);
        emissions[i].slots.host.resize(capacity, -1);
        emissions[i].positions.host.resize(capacity);
    }
}

void TargetAttentionState::reserve_decode_metadata(int32_t rows) {
    const auto capacity = static_cast<size_t>(rows);
    const size_t pages_per_lane = (static_cast<size_t>(max_positions - 1) / page_tokens) + 1;
    plan.pages.device.reserve(device, capacity * pages_per_lane * sizeof(int32_t));
    plan.window_commit_sources.device.reserve(device, capacity * sizeof(int32_t));
    plan.window_commit_slots.device.reserve(device, capacity * sizeof(int64_t));
    plan.tail_commit_sources.device.reserve(device, capacity * sizeof(int32_t));
    plan.tail_commit_slots.device.reserve(device, capacity * sizeof(int64_t));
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

void TargetAttentionState::prepare_rotary(const AttentionPlan& batch, cudaStream_t stream) {
    if (batch.rows() == 0)
        return;
    check_cuda(operators.attention_rotary_rows(batch.positions.data(), frequencies(-1),
                                               static_cast<float*>(work.rotary_rows[0].data()),
                                               batch.rows(), stream),
               "Prepare uncompressed target rotary rows");
    check_cuda(operators.attention_rotary_rows(batch.positions.data(), frequencies(0),
                                               static_cast<float*>(work.rotary_rows[1].data()),
                                               batch.rows(), stream),
               "Prepare compressed target rotary rows");
}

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
    append_emissions(lane, row_base);
    stage_lane(lane, row_base);
}

void AttentionPlan::append_rows(int32_t page_offset, const AttentionLane& lane,
                                int32_t query_ratios) {
    const auto row_base = rows();
    for (const auto& capture : lane.media_captures) {
        const auto end = capture.replay_begin;
        if (capture.slot < 0 || end <= lane.begin || end > lane.end)
            continue;
        const auto begin = TargetAttention::media_floor(end);
        const auto fresh = std::max(begin, lane.begin);
        media_copies.push_back(
            {capture.slot, lane.slot, begin, end, fresh, row_base + fresh - lane.begin});
    }
    const int64_t ring_base = static_cast<int64_t>(lane.slot) * attention_window;
    const auto phase =
        lane.prefill ? SGLANG_DEEPSEEK_V41_ATTENTION_PREFILL : SGLANG_DEEPSEEK_V41_ATTENTION_DECODE;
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
                phase,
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
            check_cuda(operators.copy_cache_rows(staged_window_at(layer), windows.data(),
                                                 window_slots.data(), ring_at(layer), count,
                                                 swa_row_bytes, stream),
                       "Commit target sliding window");
        }
    }
    if (!tails.host.empty()) {
        const auto count = static_cast<int32_t>(tails.host.size());
        for (int32_t owner = 0; owner < static_cast<int32_t>(owners.size()) - 1; ++owner) {
            const auto& cache = owners[owner];
            check_cuda(operators.copy_cache_rows(work.tails[owner].data(), tails.data(),
                                                 tail_slots.data(), cache.saved.data(), count,
                                                 head_width * sizeof(float), stream),
                       "Commit target compressor values");
            check_cuda(operators.copy_cache_rows(work.tail_gates[owner].data(), tails.data(),
                                                 tail_slots.data(), cache.saved_gates.data(), count,
                                                 head_width * sizeof(float), stream),
                       "Commit target compressor gates");
        }
    }
    for (size_t i = 0; i < ends.size(); ++i) {
        const auto& lane = plan.lanes[i].request;
        cursors[lane.slot] = {ends[i], lane.swa_floor, lane.prefix_hit};
    }
}

}
