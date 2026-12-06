#include "sglang/model_deepseek_v41/attention.h"
#include "sglang/ops/detail/internal.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace sglang::deepseek_v41 {
namespace {
struct ProjectionTiles {
    int32_t width, packed, tail;
    bool compact;
};
struct AttentionLayer {
    int32_t layer, owner, top_k;
};
struct AttentionTile {
    const void* input;
    void* output;
    int32_t row, count;
    const void* query_rank;
    const uint8_t* projected_query;
    bool retained_decode;
};
struct AttentionRecords {
    CacheView cache;
    const QuerySpan* spans;
    const int32_t* selected;
};
constexpr int32_t paged_min_rows = 32;
constexpr int32_t paged_min_visible = 16384;
ProjectionTiles projection_tiles(const AttentionPlan& batch, int32_t full_rows) {
    const auto rows = batch.rows();
    const auto tail = full_rows % attention_tile_rows;
    if (batch.retained_rows.empty())
        return {attention_projection_tile_rows(rows), 0, tail, false};
    auto packed = rows;
    if (tail > 0 && tail < prefill_projection_min_rows)
        packed =
            static_cast<int32_t>(std::ranges::lower_bound(batch.retained_rows, full_rows - tail) -
                                 batch.retained_rows.begin());
    return {attention_tile_rows, packed, tail, true};
}
int32_t projection_rows(ProjectionTiles t, int32_t first, int32_t rem) {
    const auto p = t.packed - first;
    if (p > 0)
        return p <= attention_tile_rows
                   ? p
                   : std::min(attention_tile_rows, p - prefill_projection_min_rows);
    const auto w = std::min(t.width, rem);
    return (!t.compact && w == rem && rem > attention_tile_rows && t.tail > 0 &&
            t.tail < prefill_projection_min_rows)
               ? w - t.tail
               : w;
}
std::pair<int32_t, int32_t> paged_index_run(std::span<const QuerySpan> spans) {
    for (auto first = spans.begin(); spans.end() - first >= paged_min_rows;) {
        const auto poff = first->page_offset;
        const auto phase = first->attention_phase;
        const auto last = std::ranges::find_if_not(first + 1, spans.end(), [=](const auto& sp) {
            return sp.page_offset == poff && sp.attention_phase == phase;
        });
        const auto n = static_cast<int32_t>(last - first);
        if (phase == SGLANG_DEEPSEEK_V41_ATTENTION_PREFILL && n >= paged_min_rows &&
            last[-1].global_visible >= paged_min_visible)
            return first == spans.begin()
                       ? std::pair{n, poff}
                       : std::pair{static_cast<int32_t>(first - spans.begin()), -1};
        first = last;
    }
    return {static_cast<int32_t>(spans.size()), -1};
}
cudaError_t project_mxfp8(const TargetAttention& s, const void* in, Matrix w, void* out,
                          int32_t count, cudaStream_t stream) {
    auto* p = s.work.projection_packed.bytes();
    auto* sc = s.work.projection_scales.bytes();
    if (count > attention_tile_rows && w.format == WeightFormat::mxfp8)
        return linear_prefill_mxfp8_wide(in, w, out, count, p, sc, stream);
    if (w.format == WeightFormat::mxfp8 &&
        (count >= prefill_projection_min_rows || s.plan.rows() < prefill_projection_min_rows))
        return linear_prefill_mxfp8(in, w, out, count, p, sc, stream);
    return linear(in, w, out, count, Scalar::bf16, Scalar::bf16, stream);
}
void project_prefill(const TargetAttention& s, Matrix ord, const WideProjectionBatch& b,
                     Matrix packed) {
    if (s.wide_projection.enabled(s.plan.rows()) && b.rows >= wide_projection_min_rows)
        s.wide_projection.project(packed, b);
    else
        check_cuda(project_mxfp8(s, b.input, ord, b.output, b.rows, b.stream));
}
void build_window(TargetAttention& s, int32_t layer, const AttentionPlan& batch, const void* input,
                  cudaStream_t stream, void* query = nullptr) {
    const auto& w = s.layers[layer];
    const auto count = batch.rows();
    const auto tile =
        batch.retained_rows.empty() ? attention_projection_tile_rows(count) : attention_tile_rows;
    auto* kv = s.work.attended.bytes();
    if (query != nullptr) {
        check_cuda(linear_pair_mxfp8(input, {w.query_a, query}, {w.window_kv, kv}, count,
                                     s.work.projection_packed.bytes(),
                                     s.work.projection_scales.bytes(), stream));
    } else {
        const auto* src = static_cast<const uint8_t*>(input);
        for (int32_t row = 0; row < count;) {
            const auto rem = count - row;
            const auto n = rem <= tile ? rem : std::min(tile, rem - 64);
            const auto off = static_cast<size_t>(row) * bf16_bytes;
            project_prefill(s, w.window_kv,
                            {src + (off * hidden_width), kv + (off * head_width), n, stream},
                            s.wide_weights[layer].window_kv);
            row += n;
        }
    }
    check_cuda(rms_norm(kv, w.window_norm, kv, count, head_width, rms_epsilon, stream));
    check_cuda(rope(kv, s.frequencies(cache_owner(layer)), batch.positions.data(), count, 1,
                    head_width, rotary_width, false, stream));
    auto* packed = s.work.window.bytes();
    check_cuda(pack(kv, nullptr, packed, count, CacheFormat::swa_mxfp8, stream));
    for (const auto& c : batch.media_copies) {
        const auto* ring =
            s.ring_at(layer) + (static_cast<size_t>(c.lane) * attention_window * swa_row_bytes);
        auto* out = s.media_root_at(c.slot, layer);
        for (auto p = c.begin; p < c.fresh;) {
            const auto off = p % attention_window;
            const auto n = std::min(c.fresh - p, attention_window - off);
            copy_d2d(out + (static_cast<size_t>(p - c.begin) * swa_row_bytes),
                     static_cast<size_t>(n) * swa_row_bytes,
                     ring + (static_cast<size_t>(off) * swa_row_bytes), stream);
            p += n;
        }
        copy_d2d(out + (static_cast<size_t>(c.fresh - c.begin) * swa_row_bytes),
                 static_cast<size_t>(c.end - c.fresh) * swa_row_bytes,
                 packed + (static_cast<size_t>(c.row) * swa_row_bytes), stream);
    }
    check_cuda(copy_cache_rows(
        packed, batch.window_sources.data(), nullptr, s.staged_window_at(layer),
        static_cast<int32_t>(batch.window_sources.host.size()), swa_row_bytes, stream));
}
void project_fresh(const TargetAttention& s, const void* input, Matrix w, float* out,
                   cudaStream_t stream) {
    const auto* src = static_cast<const uint8_t*>(input);
    for (const auto& r : s.plan.fresh)
        check_cuda(linear_bf16(src + (static_cast<size_t>(r.input_row) * hidden_width * bf16_bytes),
                               w, out + (static_cast<size_t>(r.output_row) * w.rows), r.count,
                               Scalar::fp32, stream));
}
void append_cache(TargetAttention& s, int32_t owner_id, const void* input, cudaStream_t stream) {
    const int32_t ratio = cache_ratio(owner_id);
    const auto& em = s.plan.emissions[ratio - 1];
    const auto count = static_cast<int32_t>(em.slots.host.size());
    const auto& w = s.layers[kv_owner_layers[owner_id]];
    const auto& owner = s.owners[owner_id];
    void* latent = s.work.latent.data();
    auto* vals = static_cast<float*>(s.work.compressor_values.data());
    if (ratio == 2) {
        if (count != 0 || !s.plan.tail_sources.host.empty()) {
            auto* gates = static_cast<float*>(s.work.pair_gates.data());
            project_fresh(s, input, w.compressor, vals, stream);
            project_fresh(s, input, w.gate, gates, stream);
            check_cuda(compress_pairs(vals, gates, static_cast<const float*>(owner.saved.data()),
                                      static_cast<const float*>(owner.saved_gates.data()),
                                      s.plan.pairs.data(), w.compressor_norm, latent, count,
                                      rms_epsilon, stream));
            const auto tails = static_cast<int32_t>(s.plan.tail_sources.host.size());
            check_cuda(copy_cache_rows(vals, s.plan.tail_sources.data(), nullptr,
                                       s.work.tails[owner_id].data(), tails,
                                       head_width * sizeof(float), stream));
            check_cuda(copy_cache_rows(gates, s.plan.tail_sources.data(), nullptr,
                                       s.work.tail_gates[owner_id].data(), tails,
                                       head_width * sizeof(float), stream));
        }
    } else if (count != 0) {
        project_fresh(s, input, w.compressor, vals, stream);
        check_cuda(
            rms_norm_fp32(vals, w.compressor_norm, latent, count, head_width, rms_epsilon, stream));
    }
    if (count == 0)
        return;
    void* key = s.work.index_vectors.data();
    check_cuda(linear(latent, w.index_key, key, count, Scalar::bf16, Scalar::bf16, stream));
    check_cuda(rms_norm(key, w.index_norm, key, count, index_width, rms_epsilon, stream));
    const auto* coeffs = s.frequencies(owner_id);
    check_cuda(
        rope(key, coeffs, em.positions.data(), count, 1, index_width, rotary_width, false, stream));
    const auto fmt = owner.page_rows % index_subpage_rows == 0 ? CacheFormat::index_mxfp4_page64
                                                               : CacheFormat::index_mxfp4;
    check_cuda(pack(key, em.slots.data(), owner.keys.bytes(), count, fmt, stream));
    check_cuda(pack_global_nvfp4(latent, coeffs, em.positions.data(), em.slots.data(),
                                 owner.global.bytes(), count, stream));
}
AttentionRecords make_records(const TargetAttention& s, const AttentionLayer& att,
                              int32_t row) noexcept {
    CacheView cache{s.ring_at(att.layer), s.work.window.bytes(), nullptr, nullptr, 0};
    const int32_t* selected = nullptr;
    int32_t ratio = 1;
    if (att.top_k != 0) {
        const auto& owner = s.owners[att.owner];
        ratio = cache_ratio(att.owner);
        cache.global = owner.global.bytes();
        cache.pages = s.plan.pages.data();
        cache.page_rows = owner.page_rows;
        selected = static_cast<const int32_t*>(s.work.selected.data()) +
                   (static_cast<size_t>(row) * att.top_k);
    }
    return {cache, s.query_spans(att.layer, ratio).data() + row, selected};
}
void select_records(TargetAttention& s, const AttentionLayer& att, const AttentionTile& b,
                    cudaStream_t stream) {
    const auto& w = s.layers[att.layer];
    const auto& qb = s.queries(att.layer);
    const auto& owner = s.owners[att.owner];
    void* q = s.work.index_vectors.data();
    auto* hw = s.work.index_weights.bytes();
    auto* qs = s.work.index_queries.bytes();
    check_cuda(
        s.plan.rows() >= 128
            ? project_mxfp8(s, b.query_rank, w.index_query, q, b.count, stream)
            : linear(b.query_rank, w.index_query, q, b.count, Scalar::bf16, Scalar::bf16, stream));
    check_cuda(rope(q, s.frequencies(att.owner), qb.positions.data() + b.row, b.count, index_heads,
                    index_width, rotary_width, false, stream));
    check_cuda(pack(q, nullptr, qs, b.count * index_heads, CacheFormat::index_mxfp4, stream));
    check_cuda(linear_bf16(b.input, w.index_weights, hw, b.count, Scalar::bf16, stream));
    const bool uses_cand = att.layer >= candidate_layer;
    const auto ratio = cache_ratio(att.owner);
    const auto& spans = s.query_spans(att.layer, ratio);
    const auto ub = qb.max_visible[ratio - 1];
    const float scale = 1.0F / std::sqrt(static_cast<float>(index_width * index_heads));
    auto range =
        uses_cand ? std::ranges::upper_bound(qb.candidate_ranges, b.row, {}, &CandidateRange::end)
                  : qb.candidate_ranges.end();
    const bool pkeys = owner.page_rows % index_subpage_rows == 0;
    const bool ppf = !s.padded_decode && !uses_cand && pkeys &&
                     (owner.page_rows == 128 || owner.page_rows == 256) &&
                     att.top_k == max_index_topk && ub >= paged_min_visible;
    for (int32_t start = 0; start < b.count;) {
        const auto base = b.row + start;
        const int32_t ccnt = uses_cand ? range->width : 0;
        int32_t lim = uses_cand ? std::min(b.count - start, range->end - base) : b.count - start;
        auto mvis = ub;
        int32_t moff = -1;
        if (!s.padded_decode) {
            const auto hs = std::span(spans.host).subspan(base, lim);
            if (ppf)
                std::tie(lim, moff) = paged_index_run(hs);
            mvis = std::ranges::max(hs.first(lim), {}, &QuerySpan::global_visible).global_visible;
        }
        int32_t* blks =
            uses_cand ? static_cast<int32_t*>(s.work.candidates.data()) +
                            (range->end_offset - (static_cast<size_t>(range->end - base) * ccnt))
                      : nullptr;
        const IndexPlan idx{
            owner.keys.bytes(),
            s.plan.pages.data(),
            spans.data() + base,
            att.layer > candidate_layer ? blks : nullptr,
            att.layer == candidate_layer ? blks : nullptr,
            static_cast<int32_t*>(s.work.selected.data()) + (static_cast<size_t>(base) * att.top_k),
            nullptr,
            owner.page_rows,
            lim,
            index_heads,
            att.top_k,
            ccnt,
            0,
            nullptr,
            static_cast<uint8_t>(pkeys),
            s.page_capacity,
            moff,
            std::max(1, mvis),
        };
        const auto off = static_cast<size_t>(start) * index_heads;
        check_cuda(index_select_bounded(qs + (off * index_row_bytes), hw + (off * bf16_bytes), idx,
                                        scale, s.tile_scratch.data(), stream));
        start += lim;
        if (uses_cand && b.row + start == range->end)
            ++range;
    }
}
void* fused_prefill_data(const TargetAttention& s, const FusedPrefillRun& run,
                         int32_t ratio) noexcept {
    return ratio == 1 && run.scratch_offset != 0 ? s.tile_scratch.bytes() + run.scratch_offset
                                                 : s.fused_kv.data();
}
bool fast_prefill_fits(const TargetAttention& s, const FusedPrefillRun& run,
                       int32_t rows) noexcept {
    if (s.fast_prefill_tile_bytes == 0)
        return false;
    const auto bytes = fast_sparse_prefill_workspace(rows);
    return bytes != 0 &&
           bytes <= (run.scratch_offset == 0 ? s.tile_scratch.size() : run.scratch_offset);
}
void gather_fused_prefill(TargetAttention& s, const AttentionLayer& att, const FusedPrefillRun& run,
                          cudaStream_t stream) {
    const bool loaded = s.gathered_prefill_run == &run && s.gathered_prefill_owner == att.owner;
    if (loaded && s.gathered_prefill_layer == att.layer)
        return;
    const auto& wave = s.queries(att.layer);
    const int ratio = cache_ratio(att.owner) - 1;
    s.gathered_prefill_layer = att.layer;
    const auto& spans = wave.spans[ratio].host;
    SglangDeepSeekV41PrefillCacheV1 cache{
        make_records(s, att, run.begin).cache,
        spans[run.begin],
        s.page_capacity,
        spans[run.end - 1].global_visible,
        spans[run.end - 1].swa_end,
        static_cast<int32_t>(wave.pages.host.size()),
        static_cast<int32_t>(s.cursors.size()) * attention_window,
        wave.rows(),
    };
    auto* dst = static_cast<uint8_t*>(fused_prefill_data(s, run, ratio));
    if (!loaded) {
        check_cuda(gather_sparse_prefill(cache, dst, stream));
        s.gathered_prefill_owner = att.owner;
        s.gathered_prefill_run = &run;
        return;
    }
    const auto off = static_cast<size_t>(cache.global_rows) * head_width * bf16_bytes;
    cache.global_rows = 0;
    check_cuda(gather_sparse_prefill(cache, dst + off, stream));
}
void project_output_tile(const TargetAttention& s, int32_t layer, const WideProjectionBatch& b) {
    const auto* scales = s.work.attended_scales.bytes();
    if (b.rows >= wide_projection_min_rows && s.wide_projection.prepared()) {
        s.wide_projection.project_output(s.wide_weights[layer], scales, b);
        return;
    }
    const auto& w = s.layers[layer];
    auto* proj = s.work.output_a.bytes();
    auto* psc = s.work.output_a_scales.bytes();
    check_cuda(grouped_linear_mxfp8(static_cast<const uint8_t*>(b.input), scales, w.output_a, proj,
                                    psc, b.rows, output_groups, b.stream));
    if (!s.wide_projection.try_project_packed_output(s.wide_weights[layer].output_b, psc,
                                                     {proj, b.output, b.rows, b.stream}))
        check_cuda(linear_mxfp8(proj, psc, w.output_b, b.output, b.rows, b.stream));
}
void dispatch_attention_run(TargetAttention& s, const AttentionLayer& att, const AttentionTile& b,
                            const FusedPrefillRun* bank, int ratio, bool fast, bool compact,
                            int32_t row, int32_t run_rows, const void* rq, const float* rr,
                            SparseAttentionOutput packed, cudaStream_t stream) {
    const auto& wave = s.queries(att.layer);
    const auto [cache, spans, selected] = make_records(s, att, row);
    const float scale = 1.0F / std::sqrt(static_cast<float>(head_width));
    if (fast) {
        gather_fused_prefill(s, att, *bank, stream);
        const auto& g = wave.spans[ratio].host;
        check_cuda(fast_sparse_prefill(
            {
                rq,
                s.layers[att.layer].sink,
                spans,
                selected,
                rr,
                fused_prefill_data(s, *bank, ratio),
                packed,
                run_rows,
                att.top_k,
                bank->kv_rows[ratio],
                g[bank->end - 1].global_visible,
                g[bank->begin].swa_first,
                cache,
                s.page_capacity,
                scale,
            },
            s.tile_scratch.data(), stream));
    } else if (compact) {
        s.gathered_prefill_run = nullptr;
        check_cuda(compact_sparse_prefill(
            {
                rq,
                s.layers[att.layer].sink,
                spans,
                selected,
                rr,
                s.fused_kv.data(),
                packed,
                run_rows,
                att.top_k,
                0,
                0,
                0,
                cache,
                s.page_capacity,
                scale,
            },
            {
                cache,
                {},
                s.page_capacity,
                0,
                0,
                static_cast<int32_t>(s.plan.pages.host.size()),
                static_cast<int32_t>(s.cursors.size()) * attention_window,
                att.layer == candidate_layer ? s.plan.rows() : wave.rows(),
            },
            s.tile_scratch.data(), stream));
    } else {
        if (b.retained_decode && (row != 0 || run_rows != wave.rows()))
            throw std::logic_error("Retained target attention requires a single decode tile");
        const SparseAttentionPlan launch{cache, run_rows, att.top_k, scale};
        if (b.retained_decode)
            check_cuda(retained_sparse_attention(
                {
                    rq,
                    s.layers[att.layer].sink,
                    spans,
                    selected,
                    rr,
                    packed,
                    launch,
                    s.page_capacity,
                    s.tile_scratch.data(),
                },
                stream));
        else
            check_cuda(sparse_attention_mxfp8(rq, s.layers[att.layer].sink, spans, selected, rr,
                                              packed, launch, s.tile_scratch.data(), stream));
    }
}
struct RunSlice {
    const FusedPrefillRun* bank = nullptr;
    bool fast = false;
    bool compact = false;
    int32_t rows = 0;
};
void prepare_tile_query(TargetAttention& s, const AttentionLayer& att, const AttentionTile& b,
                        cudaStream_t stream) {
    if (att.top_k != 0 && indexes_at(att.layer)) {
        for (int32_t st = 0; st < b.count; st += attention_tile_rows) {
            const auto off = static_cast<size_t>(st) * bf16_bytes;
            select_records(s, att,
                           {
                               static_cast<const uint8_t*>(b.input) + (off * hidden_width),
                               b.output,
                               b.row + st,
                               std::min(attention_tile_rows, b.count - st),
                               static_cast<const uint8_t*>(b.query_rank) + (off * query_rank),
                               b.projected_query,
                               b.retained_decode,
                           },
                           stream);
        }
    }
    if (b.projected_query != nullptr)
        return;
    auto* q = s.work.query_b.data();
    if (b.count >= 192 && b.count <= attention_tile_rows &&
        s.queries(att.layer).rows() < wide_projection_threshold && s.wide_projection.prepared())
        s.wide_projection.project(s.wide_weights[att.layer].query_b,
                                  {b.query_rank, q, b.count, stream});
    else
        check_cuda(project_mxfp8(s, b.query_rank, s.layers[att.layer].query_b, q, b.count, stream));
}
struct RunBounds {
    int32_t row = 0;
    int32_t max_rows = 0;
    int ratio = 0;
};
RunSlice select_run_slice(const TargetAttention& s, const SparsePrefillRun* run,
                          const FusedPrefillRun* bank, RunBounds bounds) {
    int32_t rrows = bounds.max_rows;
    if (run != nullptr)
        rrows = std::min(rrows, run->end - bounds.row);
    const bool wide = run != nullptr && run->wide;
    const bool banked = wide && bank != nullptr && bounds.row >= bank->begin;
    const bool fast = banked && !bank->compact[bounds.ratio] && fast_prefill_fits(s, *bank, rrows);
    const bool compact = (banked && !fast) || (wide && !banked && s.compact_prefill_ready);
    if (bank != nullptr)
        rrows = std::min(rrows, (bounds.row < bank->begin ? bank->begin : bank->end) - bounds.row);
    if (!fast)
        rrows = std::min(rrows, compact ? compact_sparse_prefill_tile_limit : attention_tile_rows);
    return {bank, fast, compact, rrows};
}
void attend_and_project(TargetAttention& s, const AttentionLayer& att, const AttentionTile& b,
                        cudaStream_t stream) {
    prepare_tile_query(s, att, b, stream);
    const auto* rot = static_cast<const float*>(s.work.rotary_rows[att.owner >= 0 ? 1 : 0].data());
    const auto* query = b.projected_query != nullptr ? b.projected_query : s.work.query_b.bytes();
    auto* att_buf = s.work.attended.bytes();
    auto* sc = s.work.attended_scales.bytes();
    constexpr int32_t width = query_heads * head_width;
    const auto& wave = s.queries(att.layer);
    const int ratio = att.owner >= 0 ? cache_ratio(att.owner) - 1 : 0;
    auto* out_base =
        static_cast<uint8_t*>(b.output) - (static_cast<size_t>(b.row) * hidden_width * bf16_bytes);
    const auto& runs = wave.sparse_prefill_runs;
    const auto& fruns = wave.fused_prefill_runs;
    auto run = att.top_k == 0 ? runs.end()
                              : std::ranges::upper_bound(runs, b.row, {}, &SparsePrefillRun::end);
    auto bank = att.top_k == 0 ? fruns.end()
                               : std::ranges::upper_bound(fruns, b.row, {}, &FusedPrefillRun::end);
    for (int32_t st = 0; st < b.count;) {
        const auto row = b.row + st;
        const auto otile = s.output_projection_tile_rows(wave.rows(), row);
        const auto brow = row % otile;
        while (bank != fruns.end() &&
               (row >= bank->end || (bank->kv_rows[ratio] == 0 && !bank->compact[ratio])))
            ++bank;
        const auto slice = select_run_slice(s, run != runs.end() ? &*run : nullptr,
                                            bank != fruns.end() ? &*bank : nullptr,
                                            {row, std::min(b.count - st, otile - brow), ratio});
        dispatch_attention_run(s, att, b, slice.bank, ratio, slice.fast, slice.compact, row,
                               slice.rows, query + (static_cast<size_t>(st) * width * bf16_bytes),
                               rot + (static_cast<size_t>(row) * rotary_width),
                               {
                                   att_buf + (static_cast<size_t>(brow) * width),
                                   sc + (static_cast<size_t>(brow) * (width / 32)),
                               },
                               stream);
        st += slice.rows;
        const auto end = row + slice.rows;
        if (run != runs.end() && end == run->end)
            ++run;
        if (brow + slice.rows == otile || end == wave.rows())
            project_output_tile(
                s, att.layer,
                {
                    att_buf,
                    out_base + (static_cast<size_t>(row - brow) * hidden_width * bf16_bytes),
                    brow + slice.rows,
                    stream,
                });
    }
}
bool can_join_window_query(const TargetAttention& s, const AttentionWeights& w,
                           const ProjectionTiles& tiles, int32_t rows, bool write_win) {
    const bool ret_pair = s.padded_decode && rows >= retained_projection_pair_min_rows &&
                          rows <= retained_projection_pair_max_rows;
    return write_win && !tiles.compact && (rows <= compact_projection_pair_rows || ret_pair) &&
           (rows >= prefill_projection_min_rows || s.plan.rows() < prefill_projection_min_rows) &&
           w.query_a.format == WeightFormat::mxfp8 && w.window_kv.format == WeightFormat::mxfp8;
}
bool can_run_fast_wide(const TargetAttention& s, const AttentionPlan& batch,
                       const AttentionLayer& att) {
    return batch.lanes.size() == 1 && !batch.fused_prefill_runs.empty() && att.top_k != 0 &&
           att.owner >= 0 &&
           batch.fused_prefill_runs.front().kv_rows[cache_ratio(att.owner) - 1] != 0 &&
           fast_prefill_fits(s, batch.fused_prefill_runs.front(), attention_projection_wide_rows);
}
struct LayerChunk {
    const uint8_t* src = nullptr;
    uint8_t* dst = nullptr;
    int32_t first = 0;
    int32_t prows = 0;
    int32_t rows = 0;
    bool joined = false;
    bool fast_wide = false;
    bool retained = false;
};
void run_layer_chunk(TargetAttention& s, const AttentionLayer& att, const LayerChunk& c,
                     cudaStream_t stream) {
    const auto& w = s.layers[att.layer];
    auto* norm = s.work.query_a.bytes();
    auto* query = s.work.query_b.bytes();
    const auto off = static_cast<size_t>(c.first) * hidden_width * bf16_bytes;
    if (!c.joined)
        project_prefill(s, w.query_a, {c.src + off, norm, c.prows, stream},
                        s.wide_weights[att.layer].query_a);
    check_cuda(rms_norm(norm, w.query_norm, norm, c.prows, query_rank, rms_epsilon, stream));
    const bool wide_q = s.wide_projection.enabled(c.rows) && c.prows >= wide_projection_min_rows;
    if (wide_q)
        s.wide_projection.project(s.wide_weights[att.layer].query_b,
                                  {norm, query, c.prows, stream});
    const auto trows = wide_q && c.prows == attention_projection_wide_rows && c.fast_wide
                           ? attention_projection_wide_rows
                           : attention_tile_rows;
    for (int32_t at = 0; at < c.prows; at += trows) {
        const auto roff = static_cast<size_t>(at) * bf16_bytes;
        attend_and_project(s, att,
                           {
                               c.src + off + (roff * hidden_width),
                               c.dst + off + (roff * hidden_width),
                               c.first + at,
                               std::min(trows, c.prows - at),
                               norm + (roff * query_rank),
                               wide_q ? query + (roff * query_heads * head_width) : nullptr,
                               c.retained,
                           },
                           stream);
    }
}
}
const AttentionPlan& TargetAttention::queries(int32_t layer) const noexcept {
    return layer >= candidate_layer && upper.rows() != 0 ? upper : plan;
}
const AttentionMetadata<QuerySpan>& TargetAttention::query_spans(int32_t layer,
                                                                 int32_t ratio) const noexcept {
    return layer == candidate_layer && upper.rows() != 0 ? cut_spans
                                                         : queries(layer).spans[ratio - 1];
}
void TargetAttention::write_upper_prefill_cache(const void* input, cudaStream_t stream) {
    const DeviceGuard guard(device);
    build_window(*this, candidate_layer, plan, input, stream);
    append_cache(*this, cache_owner(candidate_layer), input, stream);
    upper.upload(device, stream);
    cut_spans.upload(device, stream);
    prepare_rotary(upper, stream);
}
void TargetAttention::forward_layer(int32_t layer, ForwardIO io, cudaStream_t stream,
                                    bool retained_decode_flag) {
    const auto& batch = queries(layer);
    const auto rows = batch.rows();
    if (rows == 0)
        return;
    if (layer < 0 || layer >= target_layers)
        throw std::invalid_argument("Invalid target attention layer");
    const DeviceGuard guard(device);
    const auto& w = layers[layer];
    const auto tiles = projection_tiles(batch, plan.rows());
    const auto owner = cache_owner(layer);
    const int32_t top_k =
        owner < 0 ? 0 : std::min(max_index_topk, batch.max_visible[cache_ratio(owner) - 1]);
    const bool retained = retained_decode_flag && owner >= 0;
    if (retained && (!padded_decode || rows > retained_workspace_rows || top_k != max_index_topk))
        throw std::logic_error("Invalid retained target attention decode plan or workspace");
    const bool write_win = layer != candidate_layer || upper.rows() == 0;
    const bool joined = can_join_window_query(*this, w, tiles, rows, write_win);
    if (write_win) {
        build_window(*this, layer, batch, io.input, stream,
                     joined ? work.query_a.bytes() : nullptr);
        if (owner >= 0 && layer == kv_owner_layers[owner])
            append_cache(*this, owner, io.input, stream);
    }
    const AttentionLayer att{layer, owner, top_k};
    const bool fast_wide = can_run_fast_wide(*this, batch, att);
    const auto* src = static_cast<const uint8_t*>(io.input);
    auto* dst = static_cast<uint8_t*>(io.output);
    for (int32_t first = 0; first < rows;) {
        const auto prows = projection_rows(tiles, first, rows - first);
        run_layer_chunk(*this, att, {src, dst, first, prows, rows, joined, fast_wide, retained},
                        stream);
        first += prows;
    }
}
}
