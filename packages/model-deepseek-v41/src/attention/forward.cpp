#include "sglang/model_deepseek_v41/detail/attention/state.h"
#include "sglang/ops/detail/sparse_prefill.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace sglang::deepseek_v41 {
namespace {

struct ProjectionTiles {
    int32_t width;
    int32_t packed;
    int32_t tail;
    bool compact;
};

ProjectionTiles projection_tiles(const AttentionPlan& batch, int32_t full_rows) {
    const auto rows = batch.rows();
    const auto tail = full_rows % attention_tile_rows;
    const bool compact = !batch.retained_rows.empty();
    if (!compact)
        return {attention_projection_tile_rows(rows), 0, tail, false};
    auto packed = rows;
    if (tail > 0 && tail < prefill_projection_min_rows) {
        const auto retained = std::ranges::lower_bound(batch.retained_rows, full_rows - tail);
        packed = static_cast<int32_t>(retained - batch.retained_rows.begin());
    }
    return {attention_tile_rows, packed, tail, true};
}

int32_t projection_rows(ProjectionTiles tiles, int32_t first, int32_t remaining) {
    const auto packed = tiles.packed - first;
    if (packed > 0)
        return packed <= attention_tile_rows
                   ? packed
                   : std::min(attention_tile_rows, packed - prefill_projection_min_rows);
    const auto width = std::min(tiles.width, remaining);
    if (!tiles.compact && width == remaining && remaining > attention_tile_rows && tiles.tail > 0 &&
        tiles.tail < prefill_projection_min_rows)
        return width - tiles.tail;
    return width;
}

constexpr int32_t paged_min_rows = 32;
constexpr int32_t paged_min_visible = 16384;

struct PagedIndexRun {
    int32_t rows;
    int32_t page_offset;
};

PagedIndexRun paged_index_run(std::span<const QuerySpan> spans) {
    for (auto first = spans.begin(); spans.end() - first >= paged_min_rows;) {
        const auto page_offset = first->page_offset;
        const auto phase = first->attention_phase;
        const auto last = std::ranges::find_if_not(
            first + 1, spans.end(), [page_offset, phase](const QuerySpan& span) {
                return span.page_offset == page_offset && span.attention_phase == phase;
            });
        const auto rows = static_cast<int32_t>(last - first);
        if (phase == SGLANG_DEEPSEEK_V41_ATTENTION_PREFILL && rows >= paged_min_rows &&
            last[-1].global_visible >= paged_min_visible) {
            if (first == spans.begin())
                return {rows, page_offset};
            return {static_cast<int32_t>(first - spans.begin()), -1};
        }
        first = last;
    }
    return {static_cast<int32_t>(spans.size()), -1};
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
        plan.rows() >= 2 * attention_tile_rows
            ? project_mxfp8(batch.query_rank, weights.index_query, query, count, stream)
            : operators.linear(batch.query_rank, weights.index_query, query, count, Scalar::bf16,
                               Scalar::bf16, stream);
    check_cuda(query_status, "Project target index queries");
    check_cuda(operators.rope(query, coefficients, positions, count, index_heads, index_width,
                              rotary_width, false, stream),
               "Rotate target index queries");
    check_cuda(operators.pack(query, nullptr, queries, count * index_heads,
                              CacheFormat::index_mxfp4, stream),
               "Pack target index queries");
    check_cuda(operators.linear_bf16(batch.input, weights.index_weights, head_weights, count,
                                     Scalar::bf16, stream),
               "Project target index head weights");
    const bool uses_candidates = layer >= candidate_layer;
    const bool reindex = layer > candidate_layer;
    const auto ratio = cache_ratio(owner_id);
    const auto& spans = query_spans(layer, ratio);
    const auto upper_bound = query_batch.max_visible[ratio - 1];
    const float scale = 1.0F / std::sqrt(static_cast<float>(index_width * index_heads));
    auto* selected = static_cast<int32_t*>(work.selected.data());
    auto* candidate = static_cast<int32_t*>(work.candidates.data());
    auto range = uses_candidates ? std::ranges::upper_bound(query_batch.candidate_ranges, row, {},
                                                            &CandidateRange::end)
                                 : query_batch.candidate_ranges.end();
    const bool paged_keys = owner.page_rows % index_subpage_rows == 0;
    const bool paged_prefill = !padded_decode && !uses_candidates && paged_keys &&
                               (owner.page_rows == 128 || owner.page_rows == 256) &&
                               top_k == max_index_topk && upper_bound >= paged_min_visible;
    for (int32_t start = 0; start < count;) {
        const auto base = row + start;
        const int32_t candidate_count = uses_candidates ? range->width : 0;
        int32_t limit =
            uses_candidates ? std::min(count - start, range->end - base) : count - start;
        auto max_visible = upper_bound;
        int32_t physical_map_offset = -1;
        if (!padded_decode) {
            const auto host_spans = std::span(spans.host).subspan(base, limit);
            if (paged_prefill) {
                const auto run = paged_index_run(host_spans);
                limit = run.rows;
                physical_map_offset = run.page_offset;
            }
            max_visible = std::ranges::max(host_spans.first(limit), {}, &QuerySpan::global_visible)
                              .global_visible;
        }
        int32_t* blocks = nullptr;
        if (uses_candidates) {
            const auto remaining = static_cast<size_t>(range->end - base) * candidate_count;
            blocks = candidate + (range->end_offset - remaining);
        }
        const IndexPlan index{
            .keys = static_cast<const uint8_t*>(owner.keys.data()),
            .pages = plan.pages.data(),
            .spans = spans.data() + base,
            .candidates = reindex ? blocks : nullptr,
            .candidate_output = layer == candidate_layer ? blocks : nullptr,
            .selected = selected + (static_cast<size_t>(base) * top_k),
            .scores = nullptr,
            .page_rows = owner.page_rows,
            .rows = limit,
            .heads = index_heads,
            .top_k = top_k,
            .candidate_count = candidate_count,
            .score_stride = 0,
            .selection_scratch = nullptr,
            .paged64_keys = static_cast<uint8_t>(paged_keys),
            .physical_page_count = page_capacity,
            .physical_map_offset = physical_map_offset,
            .max_visible = std::max(1, max_visible),
        };
        const auto offset = static_cast<size_t>(start) * index_heads;
        const auto* packed = queries + (offset * index_row_bytes);
        const auto* weighted = static_cast<const uint8_t*>(head_weights) + (offset * bf16_bytes);
        check_cuda(operators.index_select_bounded(packed, weighted, index, scale,
                                                  tile_scratch.data(), stream),
                   "Select target sparse attention records");
        start += limit;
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
        return operators.linear_prefill_mxfp8_wide(
            input, weight, output, count, static_cast<uint8_t*>(work.projection_packed.data()),
            static_cast<uint8_t*>(work.projection_scales.data()), stream);
    }
    if (weight.format == WeightFormat::mxfp8 &&
        (count >= prefill_projection_min_rows || plan.rows() < prefill_projection_min_rows)) {
        return operators.linear_prefill_mxfp8(
            input, weight, output, count, static_cast<uint8_t*>(work.projection_packed.data()),
            static_cast<uint8_t*>(work.projection_scales.data()), stream);
    }
    return operators.linear(input, weight, output, count, Scalar::bf16, Scalar::bf16, stream);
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
    if (attention.top_k != 0 && indexes_at(attention.layer)) {
        for (int32_t start = 0; start < count; start += attention_tile_rows) {
            const auto offset = static_cast<size_t>(start) * bf16_bytes;
            auto index = batch;
            index.input = static_cast<const uint8_t*>(batch.input) + (offset * hidden_width);
            index.query_rank =
                static_cast<const uint8_t*>(batch.query_rank) + (offset * query_rank);
            index.row += start;
            index.count = std::min(attention_tile_rows, count - start);
            select(attention, index, stream);
        }
    }
    if (batch.projected_query == nullptr) {
        constexpr int32_t wide_query_min_rows = 192;
        const bool wide_query = count >= wide_query_min_rows && count <= attention_tile_rows &&
                                queries(attention.layer).rows() < wide_projection_threshold &&
                                wide_projection.prepared();
        auto* query = work.query_b.data();
        if (wide_query) {
            wide_projection.project(wide_weights[attention.layer].query_b,
                                    {batch.query_rank, query, count, stream});
        } else {
            check_cuda(project_mxfp8(batch.query_rank, weights.query_b, query, count, stream),
                       "Project target queries");
        }
    }
    project_output(attention, batch, stream);
}

void* TargetAttentionState::fused_prefill_data(const FusedPrefillRun& run,
                                               int32_t ratio) const noexcept {
    if (ratio == 1 && run.scratch_offset != 0)
        return static_cast<uint8_t*>(tile_scratch.data()) + run.scratch_offset;
    return fused_kv.data();
}

bool TargetAttentionState::fast_prefill_fits(const FusedPrefillRun& run,
                                             int32_t rows) const noexcept {
    if (fast_prefill_tile_bytes == 0)
        return false;
    const auto bytes = operators.fast_sparse_prefill_workspace(rows);
    const auto available = run.scratch_offset == 0 ? tile_scratch.size() : run.scratch_offset;
    return bytes != 0 && bytes <= available;
}

int32_t
TargetAttentionState::prefill_attention_tile(const AttentionPlan& wave,
                                             const AttentionLayer& attention) const noexcept {
    if (wave.lanes.size() == 1 && !wave.fused_prefill_runs.empty() && attention.top_k != 0 &&
        cache_ratio(attention.owner) == 2 && wave.fused_prefill_runs.front().kv_rows[1] != 0 &&
        fast_prefill_fits(wave.fused_prefill_runs.front(), attention_projection_wide_rows))
        return attention_projection_wide_rows;
    return attention_tile_rows;
}

void TargetAttentionState::gather_fused_prefill(const AttentionLayer& attention,
                                                const FusedPrefillRun& run, cudaStream_t stream) {
    const bool loaded = gathered_prefill_run == &run && gathered_prefill_owner == attention.owner;
    if (loaded && gathered_prefill_layer == attention.layer)
        return;
    const auto& wave = queries(attention.layer);
    const int ratio = cache_ratio(attention.owner) - 1;
    gathered_prefill_layer = attention.layer;
    const auto& spans = wave.spans[ratio].host;
    const auto first = run.begin;
    const auto last = run.end - 1;
    const SglangDeepSeekV41PrefillCacheV1 cache{
        records(attention, first).cache,
        spans[first],
        page_capacity,
        spans[last].global_visible,
        spans[last].swa_end,
        static_cast<int32_t>(wave.pages.host.size()),
        static_cast<int32_t>(cursors.size()) * attention_window,
        wave.rows(),
    };
    auto* gathered = static_cast<uint8_t*>(fused_prefill_data(run, ratio));
    if (!loaded) {
        check_cuda(operators.gather_sparse_prefill(cache, gathered, stream),
                   "Gather fused target sparse prefill cache");
        gathered_prefill_owner = attention.owner;
        gathered_prefill_run = &run;
        return;
    }
    auto window = cache;
    window.global_rows = 0;
    const auto offset = static_cast<size_t>(cache.global_rows) * head_width * bf16_bytes;
    check_cuda(operators.gather_sparse_prefill(window, gathered + offset, stream),
               "Gather fused target sliding-window prefill cache");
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
    constexpr int32_t width = query_heads * head_width;
    constexpr int32_t scale_width = width / 32;
    const float scale = 1.0F / std::sqrt(static_cast<float>(head_width));

    const auto& wave = queries(layer);
    const int ratio = owner_id >= 0 ? cache_ratio(owner_id) - 1 : 0;
    auto* output_base = static_cast<uint8_t*>(batch.output) -
                        (static_cast<size_t>(batch.row) * hidden_width * bf16_bytes);
    const auto& runs = wave.sparse_prefill_runs;
    auto run = top_k == 0 ? runs.end()
                          : std::ranges::upper_bound(runs, batch.row, {}, &SparsePrefillRun::end);
    const auto& fused_runs = wave.fused_prefill_runs;
    auto bank = top_k == 0
                    ? fused_runs.end()
                    : std::ranges::upper_bound(fused_runs, batch.row, {}, &FusedPrefillRun::end);
    for (int32_t start = 0; start < count;) {
        const auto row = batch.row + start;
        const auto output_tile = output_projection_tile_rows(wave.rows(), row);
        const auto bank_row = row % output_tile;
        auto run_rows = std::min(count - start, output_tile - bank_row);
        if (run != runs.end())
            run_rows = std::min(run_rows, run->end - row);
        while (bank != fused_runs.end() &&
               (row >= bank->end || (bank->kv_rows[ratio] == 0 && !bank->compact[ratio])))
            ++bank;
        const bool wide = run != runs.end() && run->wide;
        const bool banked = wide && bank != fused_runs.end() && row >= bank->begin;
        const bool compact = banked && bank->compact[ratio];
        if (bank != fused_runs.end())
            run_rows = std::min(run_rows, (row < bank->begin ? bank->begin : bank->end) - row);
        const bool fast = banked && !compact && ratio == 1 && fast_prefill_fits(*bank, run_rows);
        if (!fast)
            run_rows = std::min(run_rows,
                                compact ? compact_sparse_prefill_tile_limit : attention_tile_rows);
        const auto [cache, spans, selected] = records(attention, row);
        const auto offset = static_cast<size_t>(start) * width;
        const auto rope_offset = static_cast<size_t>(row) * rotary_width;
        const SparseAttentionOutput packed{
            attended + (static_cast<size_t>(bank_row) * width),
            scales + (static_cast<size_t>(bank_row) * scale_width),
        };
        const SparseAttentionPlan launch{cache, run_rows, top_k, scale};
        const auto* run_query = query + (offset * bf16_bytes);
        const auto* run_rotary = rotary + rope_offset;
        if (banked) {
            const SglangDeepSeekV41PrefillBatchV1 prefill{
                run_query, weights.sink,  spans, selected, run_rotary, nullptr,
                packed,    run_rows,      top_k, 0,        0,          0,
                cache,     page_capacity, scale,
            };
            launch_banked_attention(attention, *bank, prefill, ratio, fast, stream);
        } else if (wide) {
            check_cuda(operators.wide_sparse_prefill(run_query, weights.sink, spans, selected,
                                                     run_rotary, packed, launch, page_capacity,
                                                     stream),
                       "Run wide target sparse prefill");
        } else {
            if (batch.retained_decode && (row != 0 || run_rows != wave.rows()))
                throw std::logic_error("Retained target attention requires a single decode tile");
            const SglangDeepSeekV41RetainedBatchV1 decode{
                run_query,     weights.sink,        spans, selected, run_rotary, packed, launch,
                page_capacity, tile_scratch.data(),
            };
            launch_packed_attention(decode, batch.retained_decode, stream);
        }
        start += run_rows;
        const auto end = row + run_rows;
        if (run != runs.end() && end == run->end)
            ++run;
        const auto output_rows = bank_row + run_rows;
        if (output_rows != output_tile && end != wave.rows())
            continue;
        auto* output =
            output_base + (static_cast<size_t>(row - bank_row) * hidden_width * bf16_bytes);
        project_output_tile(layer, {attended, output, output_rows, stream});
    }
}

void TargetAttentionState::launch_banked_attention(const AttentionLayer& attention,
                                                   const FusedPrefillRun& run,
                                                   SglangDeepSeekV41PrefillBatchV1 batch,
                                                   int32_t ratio, bool fast, cudaStream_t stream) {
    const auto& wave = queries(attention.layer);
    if (run.compact[ratio]) {
        const SglangDeepSeekV41PrefillCacheV1 cache{
            .source = batch.source,
            .first = {},
            .physical_pages = page_capacity,
            .global_rows = 0,
            .window_end = 0,
            .page_table_rows = static_cast<int32_t>(plan.pages.host.size()),
            .ring_rows = static_cast<int32_t>(cursors.size()) * attention_window,
            .chunk_rows = attention.layer == candidate_layer ? plan.rows() : wave.rows(),
        };
        batch.kv = fused_kv.data();
        gathered_prefill_run = nullptr;
        check_cuda(operators.compact_sparse_prefill(batch, cache, tile_scratch.data(), stream),
                   "Run compact target sparse prefill");
        return;
    }
    gather_fused_prefill(attention, run, stream);
    const auto& geometry = wave.spans[ratio].host;
    batch.kv = fused_prefill_data(run, ratio);
    batch.global_rows = geometry[run.end - 1].global_visible;
    batch.window_first = geometry[run.begin].swa_first;
    batch.kv_rows = run.kv_rows[ratio];
    const auto status = fast ? operators.fast_sparse_prefill(batch, tile_scratch.data(), stream)
                             : operators.fused_sparse_prefill(batch, stream);
    check_cuda(status, "Run banked target sparse prefill");
}

void TargetAttentionState::launch_packed_attention(SglangDeepSeekV41RetainedBatchV1 batch,
                                                   bool retained, cudaStream_t stream) const {
    if (retained) {
        check_cuda(operators.retained_sparse_attention(batch, stream),
                   "Run retained target sparse attention");
        return;
    }
    check_cuda(operators.sparse_attention_mxfp8(batch.query, batch.sink, batch.spans,
                                                batch.selected, batch.rotary, batch.output,
                                                batch.plan, batch.workspace, stream),
               "Run target sparse attention");
}

void TargetAttentionState::project_output_tile(int32_t layer, const WideProjectionBatch& batch) {
    auto [attended, output, rows, stream] = batch;
    const auto* scales = static_cast<const uint8_t*>(work.attended_scales.data());
    if (rows >= wide_projection_min_rows && wide_projection.prepared()) {
        wide_projection.project_output(wide_weights[layer], scales, batch);
        return;
    }
    const auto& weights = layers[layer];
    auto* projected = static_cast<uint8_t*>(work.output_a.data());
    auto* projected_scales = static_cast<uint8_t*>(work.output_a_scales.data());
    check_cuda(operators.grouped_linear_mxfp8(static_cast<const uint8_t*>(attended), scales,
                                              weights.output_a, projected, projected_scales, rows,
                                              output_groups, stream),
               "Project grouped packed target attention output");
    if (wide_projection.try_project_packed_output(wide_weights[layer].output_b, projected_scales,
                                                  {projected, output, rows, stream}))
        return;
    check_cuda(
        operators.linear_mxfp8(projected, projected_scales, weights.output_b, output, rows, stream),
        "Project packed target attention output");
}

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
    prepare_rotary(upper, stream);
}

void TargetAttentionState::forward(int32_t layer, AttentionBuffers buffers, cudaStream_t stream) {
    const auto& batch = queries(layer);
    const auto rows = batch.rows();
    if (rows == 0)
        return;
    if (layer < 0 || layer >= target_layers)
        throw std::invalid_argument("Invalid target attention layer");
    const DeviceGuard guard(device);
    const auto& weights = layers[layer];
    auto* normalized = static_cast<uint8_t*>(work.query_a.data());
    const auto tiles = projection_tiles(batch, plan.rows());
    const auto owner = cache_owner(layer);
    const int32_t top_k =
        owner < 0 ? 0 : std::min(max_index_topk, batch.max_visible[cache_ratio(owner) - 1]);
    const bool retained = buffers.retained_decode && owner >= 0;
    if (retained && (!padded_decode || rows > retained_workspace_rows || top_k != max_index_topk))
        throw std::logic_error("Invalid retained target attention decode plan or workspace");
    const bool write_window = layer != candidate_layer || upper.rows() == 0;
    const bool retained_pair = padded_decode && rows >= retained_projection_pair_min_rows &&
                               rows <= retained_projection_pair_max_rows;
    const bool joined =
        write_window && !tiles.compact && (rows <= compact_projection_pair_rows || retained_pair) &&
        (rows >= prefill_projection_min_rows || plan.rows() < prefill_projection_min_rows) &&
        weights.query_a.format == WeightFormat::mxfp8 &&
        weights.window_kv.format == WeightFormat::mxfp8;
    if (write_window) {
        build_window(layer, batch, buffers.input, stream, joined ? normalized : nullptr);
        if (owner >= 0 && layer == kv_owner_layers[owner])
            append_cache(owner, buffers.input, stream);
    }
    const AttentionLayer attention{layer, owner, top_k};
    const auto& packed_weights = wide_weights[layer];
    auto* query = static_cast<uint8_t*>(work.query_b.data());
    const auto* source = static_cast<const uint8_t*>(buffers.input);
    auto* destination = static_cast<uint8_t*>(buffers.output);
    for (int32_t first = 0; first < rows;) {
        const auto projected_rows = projection_rows(tiles, first, rows - first);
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
        check_cuda(operators.rms_norm(normalized, weights.query_norm, normalized, projected_rows,
                                      query_rank, rms_epsilon, stream),
                   "Normalize target query rank");
        const bool wide_query =
            wide_projection.enabled(rows) && projected_rows >= wide_projection_min_rows;
        if (wide_query) {
            wide_projection.project(packed_weights.query_b,
                                    {normalized, query, projected_rows, stream});
        }
        const auto tile_rows = wide_query && projected_rows == attention_projection_wide_rows
                                   ? prefill_attention_tile(batch, attention)
                                   : attention_tile_rows;
        for (int32_t at = 0; at < projected_rows; at += tile_rows) {
            const auto row_offset = static_cast<size_t>(at) * bf16_bytes;
            const auto count = std::min(tile_rows, projected_rows - at);
            const AttentionTile tile{
                source + offset + (row_offset * hidden_width),
                destination + offset + (row_offset * hidden_width),
                first + at,
                count,
                normalized + (row_offset * query_rank),
                wide_query ? query + (row_offset * query_heads * head_width) : nullptr,
                retained,
            };
            attend(attention, tile, stream);
        }
        first += projected_rows;
    }
}
}
