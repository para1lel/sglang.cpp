#include "sglang/model_deepseek_v41/detail/attention/state.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace sglang::deepseek_v41 {

namespace {

static_assert(max_positions <= index_score_elements);
static_assert(attention_tile_rows * max_candidate_blocks * candidate_block_width <=
              index_score_elements);

struct IndexScoreTile {
    int32_t rows;
    int32_t stride;
    int32_t page_offset = -1;
    int32_t max_visible = 0;
};

IndexScoreTile index_score_tile(std::span<const QuerySpan> spans) {
    IndexScoreTile tile{0, 1};
    for (const auto& span : spans) {
        const int32_t stride = std::max(tile.stride, span.global_visible);
        if (stride > index_score_elements / (tile.rows + 1))
            break;
        ++tile.rows;
        tile.stride = stride;
    }
    return tile;
}

#ifdef SGLANG_DEEPSEEK_V41_PAGED_INDEX
constexpr int32_t paged_index_min_rows = 4;
constexpr int32_t paged_index_min_visible = 65536;

IndexScoreTile paged_score_tile(std::span<const QuerySpan> spans) {
    const auto size = static_cast<int32_t>(spans.size());
    for (int32_t first = 0; first < size;) {
        const int32_t page_offset = spans[first].page_offset;
        int32_t end = first + 1;
        while (end < size && spans[end].page_offset == page_offset)
            ++end;
        const int32_t visible = spans[end - 1].global_visible;
        if (end - first >= paged_index_min_rows && visible >= paged_index_min_visible) {
            if (first == 0)
                return {end, 1, page_offset, visible};
            return {first, 1};
        }
        first = end;
    }
    return {size, 1};
}
#endif

IndexScoreTile select_score_tile(std::span<const QuerySpan> spans, int32_t candidates, bool reindex,
                                 [[maybe_unused]] bool paged) {
#ifdef SGLANG_DEEPSEEK_V41_PAGED_INDEX
    if (paged && (candidates == 0 || candidates == max_candidate_blocks)) {
        const auto tile = paged_score_tile(spans);
        if (tile.page_offset >= 0)
            return tile;
        spans = spans.first(tile.rows);
    }
#endif
    if (reindex)
        return {static_cast<int32_t>(spans.size()), candidates * candidate_block_width};
    return index_score_tile(spans);
}

}

#ifdef SGLANG_DEEPSEEK_V41_PAGED_INDEX
void TargetAttentionState::reserve_paged_index() {
    if (page_tokens % index_subpage_rows != 0 || plan.max_visible[0] < paged_index_min_visible)
        return;
    int32_t rows = 0;
    int32_t visible = 0;
    for (const auto& entry : plan.lanes) {
        const auto& lane = entry.request;
        const int32_t count = lane.end - lane.begin;
        if (count >= paged_index_min_rows && lane.end >= paged_index_min_visible) {
            rows = std::max(rows, std::min(attention_tile_rows, count));
            visible = std::max(visible, lane.end);
        }
    }
    if (rows == 0)
        return;
    const size_t bytes = std::max(paged_index_workspace_bound(rows, visible, false),
                                  paged_index_workspace_bound(rows, visible, true));
    if (work.paged_index_scratch.size() == 0)
        check_cuda(paged_index_initialize(), "Initialize target paged index attention");
    work.paged_index_scratch.reserve(device, bytes);
}
#endif

void TargetAttentionState::select(const AttentionLayer& attention, const AttentionTile& batch,
                                  cudaStream_t stream) {
    const auto [layer, owner_id, top_k] = attention;
    const auto row = batch.row;
    const auto count = batch.count;
    const auto& weights = layers[layer];
    const auto& owner = owners[owner_id];
    const auto& query_batch = queries(layer);
    const auto* coefficients = frequencies(owner_id);
    const auto* positions = query_batch.positions.data() + row;
    void* query = work.index_vectors.data();
    void* head_weights = work.index_weights.data();
    auto* queries = static_cast<uint8_t*>(work.index_queries.data());
    const auto query_status =
        plan.rows() >= 2 * attention_tile_rows
            ? project_mxfp8(batch.query_rank, weights.index_query, query, count, stream)
            : linear(batch.query_rank, weights.index_query, query, count, Scalar::bf16,
                     Scalar::bf16, stream);
    check_cuda(query_status, "Project target index queries");
    check_cuda(rope(query, coefficients, positions, count, index_heads, index_width, rotary_width,
                    false, stream),
               "Rotate target index queries");
    check_cuda(pack(query, nullptr, queries, count * index_heads, CacheFormat::index_mxfp4, stream),
               "Pack target index queries");
    check_cuda(
        linear_bf16(batch.input, weights.index_weights, head_weights, count, Scalar::bf16, stream),
        "Project target index head weights");
    const bool uses_candidates = layer >= candidate_layer;
    const bool reindex = layer > candidate_layer;
    const auto& spans = query_spans(layer, cache_ratio(owner_id));
    const std::span<const QuerySpan> host_spans(spans.host.data() + row, count);
    const float scale = 1.0F / std::sqrt(static_cast<float>(index_width * index_heads));
    auto* selected = static_cast<int32_t*>(work.selected.data());
    auto* candidate = static_cast<int32_t*>(work.candidates.data());
    auto range = uses_candidates ? std::ranges::upper_bound(query_batch.candidate_ranges, row, {},
                                                            &CandidateRange::end)
                                 : query_batch.candidate_ranges.end();
#ifdef SGLANG_DEEPSEEK_V41_PAGED_INDEX
    const bool paged_keys = owner.page_rows % index_subpage_rows == 0;
    const bool paged =
        paged_keys && work.paged_index_scratch.size() != 0 && top_k == max_index_topk;
#else
    constexpr bool paged_keys = false;
    constexpr bool paged = false;
#endif
    for (int32_t start = 0; start < count;) {
        const auto base = row + start;
        const int32_t candidate_count = uses_candidates ? range->width : 0;
        const int32_t limit =
            uses_candidates ? std::min(count - start, range->end - base) : count - start;
        const auto tile =
            select_score_tile(host_spans.subspan(start, limit), candidate_count, reindex, paged);
        int32_t* blocks = nullptr;
        if (uses_candidates) {
            const auto remaining = static_cast<size_t>(range->end - base) * candidate_count;
            blocks = candidate + (range->end_offset - remaining);
        }
        const IndexPlan index{
            static_cast<const uint8_t*>(owner.keys.data()),
            plan.pages.data(),
            spans.data() + base,
            reindex ? blocks : nullptr,
            layer == candidate_layer ? blocks : nullptr,
            selected + (static_cast<size_t>(base) * top_k),
            static_cast<float*>(work.scores.data()),
            owner.page_rows,
            tile.rows,
            index_heads,
            top_k,
            candidate_count,
            tile.stride,
            work.selection_scratch.data(),
            paged_keys,
            page_capacity,
            tile.page_offset,
            tile.max_visible,
        };
        const auto offset = static_cast<size_t>(start) * index_heads;
        const auto* packed = queries + (offset * index_row_bytes);
        const auto* weighted = static_cast<const uint8_t*>(head_weights) + (offset * bf16_bytes);
#ifdef SGLANG_DEEPSEEK_V41_PAGED_INDEX
        const auto status = tile.page_offset >= 0
                                ? paged_index_select(packed, weighted, index, scale,
                                                     work.paged_index_scratch.data(), stream)
                                : index_select(packed, weighted, index, scale, stream);
#else
        const auto status = index_select(packed, weighted, index, scale, stream);
#endif
        check_cuda(status, "Select target sparse attention records");
        start += tile.rows;
        if (uses_candidates && row + start == range->end)
            ++range;
    }
}

AttentionRecords TargetAttentionState::records(const AttentionLayer& attention,
                                               int32_t row) const noexcept {
    CacheView cache{
        ring_at(attention.layer),
        static_cast<const uint8_t*>(work.window.data()),
        nullptr,
        nullptr,
        0,
    };
    const int32_t* selected = nullptr;
    int32_t ratio = 1;
    if (attention.top_k != 0) {
        const auto& owner = owners[attention.owner];
        ratio = cache_ratio(attention.owner);
        cache.global = static_cast<const uint8_t*>(owner.global.data());
        cache.pages = plan.pages.data();
        cache.page_rows = owner.page_rows;
        selected = static_cast<const int32_t*>(work.selected.data()) +
                   (static_cast<size_t>(row) * attention.top_k);
    }
    return {cache, query_spans(attention.layer, ratio).data() + row, selected};
}

cudaError_t TargetAttentionState::project_mxfp8(const void* input, Matrix weight, void* output,
                                                int32_t count, cudaStream_t stream) const {
    if (count > attention_tile_rows && weight.format == WeightFormat::mxfp8) {
        return linear_prefill_mxfp8_wide(
            input, weight, output, count, static_cast<uint8_t*>(work.projection_packed.data()),
            static_cast<uint8_t*>(work.projection_scales.data()), stream);
    }
    if (weight.format == WeightFormat::mxfp8 &&
        (count >= prefill_projection_min_rows || plan.rows() < prefill_projection_min_rows)) {
        return linear_prefill_mxfp8(input, weight, output, count,
                                    static_cast<uint8_t*>(work.projection_packed.data()),
                                    static_cast<uint8_t*>(work.projection_scales.data()), stream);
    }
    return linear(input, weight, output, count, Scalar::bf16, Scalar::bf16, stream);
}

void TargetAttentionState::project_prefill(Matrix ordinary, const WideProjectionBatch& batch,
                                           Matrix packed) const {
    if (wide_projection.enabled(plan.rows()) && batch.rows >= wide_projection_min_rows) {
        wide_projection.project(packed, batch);
    } else {
        check_cuda(project_mxfp8(batch.input, ordinary, batch.output, batch.rows, batch.stream),
                   "Project target prefill activation");
    }
}

void TargetAttentionState::attend(const AttentionLayer& attention, const AttentionTile& batch,
                                  cudaStream_t stream) {
    const auto& weights = layers[attention.layer];
    const auto count = batch.count;
    if (attention.top_k != 0 && indexes_at(attention.layer))
        select(attention, batch, stream);
    if (batch.projected_query == nullptr) {
        check_cuda(
            project_mxfp8(batch.query_rank, weights.query_b, work.query_b.data(), count, stream),
            "Project target queries");
    }
    project_output(attention, batch, stream);
}

#ifndef SGLANG_DEEPSEEK_V41_FUSED_ATTENTION
void TargetAttentionState::project_output(const AttentionLayer& attention,
                                          const AttentionTile& batch, cudaStream_t stream) {
    const auto [layer, owner_id, top_k] = attention;
    const auto& weights = layers[layer];
    const auto count = batch.count;
    const auto* positions = queries(layer).positions.data() + batch.row;
    const auto* coefficients = frequencies(owner_id);
    void* query = work.query_b.data();
    void* attended = work.attended.data();
    void* projected = work.output_a.data();
    check_cuda(rope(query, coefficients, positions, count, query_heads, head_width, rotary_width,
                    false, stream),
               "Rotate target queries");
    const auto [cache, spans, selected] = records(attention, batch.row);
    const float scale = 1.0F / std::sqrt(static_cast<float>(head_width));
    check_cuda(sparse_attention(query, weights.sink, spans, cache, selected, attended, count,
                                query_heads, top_k, scale, stream),
               "Attend over target sliding-window and sparse KV");
    check_cuda(rope(attended, coefficients, positions, count, query_heads, head_width, rotary_width,
                    true, stream),
               "Invert target attention rotation");
    if (weights.output_a.format == WeightFormat::bf16) {
        check_cuda(quantize_mxfp8(attended, count, query_heads * head_width, stream),
                   "Quantize target grouped output input");
    }
    check_cuda(grouped_linear(attended, weights.output_a, projected, count, output_groups, stream),
               "Project grouped target attention output");
    check_cuda(linear(projected, weights.output_b, batch.output, count, Scalar::bf16, Scalar::bf16,
                      stream),
               "Project target attention output");
}
#else
FlashMlaGatheredCache TargetAttentionState::gather_view(int32_t layer,
                                                        int32_t owner) const noexcept {
    const auto& wave = layer == candidate_layer ? plan : queries(layer);
    const auto global_rows =
        static_cast<int32_t>(gather.pages.host.size()) * owners[owner].page_rows;
    return {work.fused_scratch.data(), gather.page_slots.data(), global_rows,
            static_cast<int32_t>(gather.ring_rows.host.size()), wave.rows()};
}

void TargetAttentionState::gather_cache(const AttentionLayer& attention, cudaStream_t stream) {
    const auto [layer, owner, top_k] = attention;
    if (owner < 0 || top_k == 0 || gather.pages.host.empty())
        return;
    const auto view = gather_view(layer, owner);
    const auto cache = records(attention, 0).cache;
    if (layer == kv_owner_layers[owner]) {
        check_cuda(flashmla_gather_owner_pages(cache, gather.pages.data(),
                                               static_cast<int32_t>(gather.pages.host.size()),
                                               cache_ratio(owner), view.bank, stream),
                   "Gather target owner cache");
    }
    check_cuda(flashmla_gather_swa_rows(cache, gather.ring_rows.data(), view, stream),
               "Gather target sliding window");
}

void TargetAttentionState::project_output(const AttentionLayer& attention,
                                          const AttentionTile& batch, cudaStream_t stream) {
    const auto [layer, owner_id, top_k] = attention;
    const auto& weights = layers[layer];
    const auto count = batch.count;
    const auto* rotary = static_cast<const float*>(work.rotary_rows[owner_id >= 0 ? 1 : 0].data());
    const auto* query = batch.projected_query != nullptr
                            ? batch.projected_query
                            : static_cast<const uint8_t*>(work.query_b.data());
    auto* attended = static_cast<uint8_t*>(work.attended.data());
    auto* scales = static_cast<uint8_t*>(work.attended_scales.data());
    auto* projected = static_cast<uint8_t*>(work.output_a.data());
    auto* projected_scales = static_cast<uint8_t*>(work.output_a_scales.data());
    constexpr int32_t width = query_heads * head_width;
    constexpr int32_t scale_width = width / 32;
    const float scale = 1.0F / std::sqrt(static_cast<float>(head_width));

    const auto& wave = queries(layer);
    auto* output_base = static_cast<uint8_t*>(batch.output) -
                        (static_cast<size_t>(batch.row) * hidden_width * bf16_bytes);
    const auto output_tile = attention_output_tile_rows(static_cast<size_t>(wave.rows()));
    const auto& mode_ranges = wave.mode_ranges;
    auto range = std::ranges::upper_bound(mode_ranges, batch.row, {}, &AttentionModeRange::end);
    for (int32_t start = 0; start < count;) {
        const auto row = batch.row + start;
        const auto bank_row = row % output_tile;
        const auto run_rows = std::min({count - start, range->end - row, output_tile - bank_row});
        const auto [cache, spans, selected] = records(attention, row);
        const auto offset = static_cast<size_t>(start) * width;
        const auto rope_offset = static_cast<size_t>(row) * rotary_width;
        const FlashMlaPackedActivation packed{
            attended + (static_cast<size_t>(bank_row) * width),
            scales + (static_cast<size_t>(bank_row) * scale_width),
        };
        const FlashMlaAttention launch{cache, page_capacity, run_rows, top_k, scale};
        const auto* run_query = query + (offset * bf16_bytes);
        if (attention.owner >= 0 && top_k != 0 && !gather.pages.host.empty()) {
            const auto view = gather_view(layer, attention.owner);
            const auto bank_rows = view.global_rows + view.ring_rows + view.chunk_rows;
            auto* scratch = static_cast<uint8_t*>(view.bank) +
                            (static_cast<size_t>(bank_rows) * head_width * bf16_bytes);
            check_cuda(flashmla_gathered(run_query, weights.sink, spans, {selected, nullptr},
                                         rotary + rope_offset, packed, launch, view, scratch,
                                         stream),
                       "Run gathered target sparse attention");
        } else {
            check_cuda(flashmla_fused(run_query, weights.sink, spans, {selected, nullptr},
                                      rotary + rope_offset, packed, launch, range->mode,
                                      work.fused_scratch.data(), stream,
                                      FlashMlaOutputOrder::fused),
                       "Run fused target sparse attention");
        }
        start += run_rows;
        const auto end = row + run_rows;
        if (end == range->end)
            ++range;
        const auto output_rows = bank_row + run_rows;
        if (output_rows != output_tile && end != wave.rows())
            continue;
        auto* output =
            output_base + (static_cast<size_t>(row - bank_row) * hidden_width * bf16_bytes);
        if (wide_projection.enabled(wave.rows()) && output_rows >= wide_projection_min_rows) {
            wide_projection.project_output(wide_weights[layer], scales,
                                           {attended, output, output_rows, stream});
        } else {
            check_cuda(grouped_linear_mxfp8(attended, scales, weights.output_a, projected,
                                            projected_scales, output_rows, output_groups, stream),
                       "Project grouped packed target attention output");
            check_cuda(linear_mxfp8(projected, projected_scales, weights.output_b, output,
                                    output_rows, stream),
                       "Project packed target attention output");
        }
    }
}
#endif

const AttentionPlan& TargetAttentionState::queries(int32_t layer) const noexcept {
    return layer >= candidate_layer && upper.rows() != 0 ? upper : plan;
}

const AttentionMetadata<QuerySpan>&
TargetAttentionState::query_spans(int32_t layer, int32_t ratio) const noexcept {
    if (layer == candidate_layer && upper.rows() != 0)
        return cut_spans;
    return queries(layer).spans[ratio - 1];
}

void TargetAttentionState::write_upper_prefill_cache(const void* input, cudaStream_t stream) {
    const DeviceGuard guard(device);
    build_window(candidate_layer, plan, input, stream);
    append_cache(cache_owner(candidate_layer), input, stream);
    upper.upload(device, stream);
    cut_spans.upload(device, stream);
#ifdef SGLANG_DEEPSEEK_V41_FUSED_ATTENTION
    prepare_rotary(upper, stream);
#endif
}

void TargetAttentionState::forward(int32_t layer, const void* input, void* output,
                                   cudaStream_t stream) {
    const auto& batch = queries(layer);
    const auto rows = batch.rows();
    if (rows == 0)
        return;
    if (layer < 0 || layer >= target_layers)
        throw std::invalid_argument("Invalid target attention layer");
    const DeviceGuard guard(device);
    const auto& weights = layers[layer];
    auto* normalized = static_cast<uint8_t*>(work.query_a.data());
    const bool compact = !batch.retained_rows.empty();
    const auto owner = cache_owner(layer);
    const int32_t top_k =
        owner < 0 ? 0 : std::min(max_index_topk, batch.max_visible[cache_ratio(owner) - 1]);
    const bool write_window = layer != candidate_layer || upper.rows() == 0;
    const bool joined =
        write_window && !compact && rows <= compact_projection_pair_rows &&
        (rows >= prefill_projection_min_rows || plan.rows() < prefill_projection_min_rows) &&
        weights.query_a.format == WeightFormat::mxfp8 &&
        weights.window_kv.format == WeightFormat::mxfp8;
    if (write_window) {
        build_window(layer, batch, input, stream, joined ? normalized : nullptr);
        if (owner >= 0 && layer == kv_owner_layers[owner])
            append_cache(owner, input, stream);
    }
#ifdef SGLANG_DEEPSEEK_V41_FUSED_ATTENTION
    gather_cache({layer, owner, top_k}, stream);
#endif
    const auto projection_tile =
        compact ? attention_tile_rows : attention_projection_tile_rows(rows);
    const auto& packed_weights = wide_weights[layer];
    auto* query = static_cast<uint8_t*>(work.query_b.data());
    const auto* source = static_cast<const uint8_t*>(input);
    auto* destination = static_cast<uint8_t*>(output);
    const auto tail = plan.rows() % attention_tile_rows;
    int32_t packed_rows = 0;
    if (compact) {
        packed_rows = rows;
        if (tail > 0 && tail < prefill_projection_min_rows) {
            const auto retained = std::ranges::lower_bound(batch.retained_rows, plan.rows() - tail);
            packed_rows = static_cast<int32_t>(retained - batch.retained_rows.begin());
        }
    }
    for (int32_t first = 0; first < rows;) {
        const auto remaining = rows - first;
        auto projected_rows = std::min(projection_tile, remaining);
        const auto packed = packed_rows - first;
        if (packed > 0) {
            projected_rows =
                packed <= attention_tile_rows
                    ? packed
                    : std::min(attention_tile_rows, packed - prefill_projection_min_rows);
        } else if (!compact && projected_rows == remaining && remaining > attention_tile_rows &&
                   tail > 0 && tail < prefill_projection_min_rows) {
            projected_rows -= tail;
        }
        const auto offset = static_cast<size_t>(first) * hidden_width * bf16_bytes;
        if (!joined) {
            const WideProjectionBatch projection{
                source + offset,
                normalized,
                projected_rows,
                stream,
            };
            project_prefill(weights.query_a, projection, packed_weights.query_a);
        }
        check_cuda(rms_norm(normalized, weights.query_norm, normalized, projected_rows, query_rank,
                            rms_epsilon, stream),
                   "Normalize target query rank");
        const bool wide_query =
            wide_projection.enabled(rows) && projected_rows >= wide_projection_min_rows;
        if (wide_query) {
            wide_projection.project(packed_weights.query_b,
                                    {normalized, query, projected_rows, stream});
        }
        for (int32_t at = 0; at < projected_rows; at += attention_tile_rows) {
            const auto row_offset = static_cast<size_t>(at) * bf16_bytes;
            const auto count = std::min(attention_tile_rows, projected_rows - at);
            const AttentionTile tile{
                source + offset + (row_offset * hidden_width),
                destination + offset + (row_offset * hidden_width),
                first + at,
                count,
                normalized + (row_offset * query_rank),
                wide_query ? query + (row_offset * query_heads * head_width) : nullptr,
            };
            attend({layer, owner, top_k}, tile, stream);
        }
        first += projected_rows;
    }
}

}
