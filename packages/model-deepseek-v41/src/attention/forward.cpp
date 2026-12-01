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

}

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
        query_batch.rows() >= 2 * attention_tile_rows
            ? project_mxfp8(work.query_a.data(), weights.index_query, query, count, stream)
            : linear(work.query_a.data(), weights.index_query, query, count, Scalar::bf16,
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
    for (int32_t start = 0; start < count;) {
        const auto base = row + start;
        const int32_t candidate_count = uses_candidates ? range->width : 0;
        const int32_t limit =
            uses_candidates ? std::min(count - start, range->end - base) : count - start;
        const auto tile = reindex ? IndexScoreTile{limit, candidate_count * candidate_block_width}
                                  : index_score_tile(host_spans.subspan(start, limit));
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
        };
        const auto offset = static_cast<size_t>(start) * index_heads;
        check_cuda(index_select(queries + (offset * index_row_bytes),
                                static_cast<const uint8_t*>(head_weights) + (offset * bf16_bytes),
                                index, scale, stream),
                   "Select target sparse attention records");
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
    if (count >= prefill_projection_min_rows && weight.format == WeightFormat::mxfp8) {
        return linear_prefill_mxfp8(input, weight, output, count,
                                    static_cast<uint8_t*>(work.projection_packed.data()),
                                    static_cast<uint8_t*>(work.projection_scales.data()), stream);
    }
    return linear(input, weight, output, count, Scalar::bf16, Scalar::bf16, stream);
}

void TargetAttentionState::attend(const AttentionLayer& attention, const AttentionTile& batch,
                                  cudaStream_t stream) {
    const auto& weights = layers[attention.layer];
    const auto count = batch.count;
    void* qr = work.query_a.data();
    check_cuda(project_mxfp8(batch.input, weights.query_a, qr, count, stream),
               "Project target query rank");
    check_cuda(rms_norm(qr, weights.query_norm, qr, count, query_rank, rms_epsilon, stream),
               "Normalize target query rank");
    if (attention.top_k != 0 && indexes_at(attention.layer))
        select(attention, batch, stream);
    check_cuda(project_mxfp8(qr, weights.query_b, work.query_b.data(), count, stream),
               "Project target queries");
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
void TargetAttentionState::project_output(const AttentionLayer& attention,
                                          const AttentionTile& batch, cudaStream_t stream) {
    const auto [layer, owner_id, top_k] = attention;
    const auto& weights = layers[layer];
    const auto count = batch.count;
    const auto* rotary = static_cast<const float*>(work.rotary_rows[owner_id >= 0 ? 1 : 0].data());
    const auto* query = static_cast<const uint8_t*>(work.query_b.data());
    auto* attended = static_cast<uint8_t*>(work.attended.data());
    auto* scales = static_cast<uint8_t*>(work.attended_scales.data());
    auto* projected = static_cast<uint8_t*>(work.output_a.data());
    auto* projected_scales = static_cast<uint8_t*>(work.output_a_scales.data());
    constexpr int32_t width = query_heads * head_width;
    constexpr int32_t scale_width = width / 32;
    const float scale = 1.0F / std::sqrt(static_cast<float>(head_width));

    const auto& mode_ranges = queries(layer).mode_ranges;
    auto range = std::ranges::upper_bound(mode_ranges, batch.row, {}, &AttentionModeRange::end);
    for (int32_t start = 0; start < count; ++range) {
        const auto row = batch.row + start;
        const auto run_rows = std::min(count - start, range->end - row);
        const auto [cache, spans, selected] = records(attention, row);
        const auto offset = static_cast<size_t>(start) * width;
        const auto rope_offset = static_cast<size_t>(row) * rotary_width;
        const FlashMlaPackedActivation packed{
            attended + offset,
            scales + (static_cast<size_t>(start) * scale_width),
        };
        check_cuda(flashmla_fused(query + (offset * bf16_bytes), weights.sink, spans,
                                  {selected, nullptr}, rotary + rope_offset, packed,
                                  {cache, page_capacity, run_rows, top_k, scale}, range->mode,
                                  work.fused_scratch.data(), stream, FlashMlaOutputOrder::fused),
                   "Run fused target sparse attention");
        start += run_rows;
    }
    check_cuda(grouped_linear_mxfp8(attended, scales, weights.output_a, projected, projected_scales,
                                    count, output_groups, stream),
               "Project grouped packed target attention output");
    check_cuda(
        linear_mxfp8(projected, projected_scales, weights.output_b, batch.output, count, stream),
        "Project packed target attention output");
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
    const auto owner = cache_owner(layer);
    const int32_t top_k =
        owner < 0 ? 0 : std::min(max_index_topk, batch.max_visible[cache_ratio(owner) - 1]);
    if (layer != candidate_layer || upper.rows() == 0) {
        build_window(layer, batch, input, stream);
        if (owner >= 0 && layer == kv_owner_layers[owner])
            append_cache(owner, input, stream);
    }
    for (int32_t row = 0; row < rows; row += attention_tile_rows) {
        const auto offset = static_cast<size_t>(row) * hidden_width * bf16_bytes;
        const auto count = std::min(attention_tile_rows, rows - row);
        const AttentionTile tile{
            static_cast<const uint8_t*>(input) + offset,
            static_cast<uint8_t*>(output) + offset,
            row,
            count,
        };
        attend({layer, owner, top_k}, tile, stream);
    }
}

}
