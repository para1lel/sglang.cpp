#include "sglang/model_deepseek_v41/attention.h"
#include "sglang/ops/detail/internal.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace sglang::deepseek_v41 {
namespace {
template <class T, class U> constexpr T as(U x) noexcept {
    return static_cast<T>(x);
}
struct ProjTiles {
    int32_t width, packed, tail;
    bool compact;
};
struct AttLayer {
    int32_t layer, owner, top_k;
};
struct AttTile {
    const void* input;
    void* output;
    int32_t row, count;
    const void* qrank;
    const uint8_t* pquery;
    bool retained;
};
struct AttRecs {
    CacheView cache;
    const QuerySpan* spans;
    const int32_t* selected;
};
constexpr int32_t paged_min_rows = 32;
constexpr int32_t paged_min_visible = 16384;
ProjTiles proj_tiles(const AttentionPlan& batch, int32_t full) {
    const auto rows = batch.rows();
    const auto tail = full % attention_tile_rows;
    if (batch.retained_rows.empty())
        return {attention_projection_tile_rows(rows), 0, tail, false};
    auto packed = rows;
    if (tail > 0 && tail < prefill_projection_min_rows)
        packed = as<int32_t>(std::ranges::lower_bound(batch.retained_rows, full - tail) -
                             batch.retained_rows.begin());
    return {attention_tile_rows, packed, tail, true};
}
int32_t proj_rows(ProjTiles t, int32_t first, int32_t rem) {
    if (const auto p = t.packed - first; p > 0)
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
    for (auto a = spans.begin(); spans.end() - a >= paged_min_rows;) {
        const auto poff = a->page_offset;
        const auto ph = a->attention_phase;
        const auto b = std::ranges::find_if_not(a + 1, spans.end(), [=](const auto& sp) {
            return sp.page_offset == poff && sp.attention_phase == ph;
        });
        const auto n = as<int32_t>(b - a);
        if (ph == SGLANG_DEEPSEEK_V41_ATTENTION_PREFILL && n >= paged_min_rows &&
            b[-1].global_visible >= paged_min_visible)
            return a == spans.begin() ? std::pair{n, poff}
                                      : std::pair{as<int32_t>(a - spans.begin()), -1};
        a = b;
    }
    return {as<int32_t>(spans.size()), -1};
}
cudaError_t project_mxfp8(const TargetAttention& s, const void* in, Matrix w, void* out, int32_t n,
                          cudaStream_t st) {
    auto* p = s.work.projection_packed.bytes();
    auto* sc = s.work.projection_scales.bytes();
    if (n > attention_tile_rows && w.format == WeightFormat::mxfp8)
        return linear_prefill_mxfp8_wide(in, w, out, n, p, sc, st);
    if (w.format == WeightFormat::mxfp8 &&
        (n >= prefill_projection_min_rows || s.plan.rows() < prefill_projection_min_rows))
        return linear_prefill_mxfp8(in, w, out, n, p, sc, st);
    return linear(in, w, out, n, Scalar::bf16, Scalar::bf16, st);
}
void project_prefill(const TargetAttention& s, Matrix ord, const WideProjectionBatch& b,
                     Matrix pk) {
    if (s.wide_projection.enabled(s.plan.rows()) && b.rows >= wide_projection_min_rows)
        s.wide_projection.project(pk, b);
    else
        check_cuda(project_mxfp8(s, b.input, ord, b.output, b.rows, b.stream));
}
void build_window(TargetAttention& s, int32_t layer, const AttentionPlan& batch, const void* in,
                  cudaStream_t st, void* query = nullptr) {
    const auto& w = s.layers[layer];
    const auto n = batch.rows();
    const auto tile =
        batch.retained_rows.empty() ? attention_projection_tile_rows(n) : attention_tile_rows;
    auto* kv = s.work.attended.bytes();
    if (query != nullptr) {
        check_cuda(linear_pair_mxfp8(in, {w.query_a, query}, {w.window_kv, kv}, n,
                                     s.work.projection_packed.bytes(),
                                     s.work.projection_scales.bytes(), st));
    } else {
        const auto* src = as<const uint8_t*>(in);
        for (int32_t r = 0; r < n;) {
            const auto rem = n - r;
            const auto k = rem <= tile ? rem : std::min(tile, rem - 64);
            const auto off = as<size_t>(r) * bf16_bytes;
            project_prefill(s, w.window_kv,
                            {src + (off * hidden_width), kv + (off * head_width), k, st},
                            s.wide_weights[layer].window_kv);
            r += k;
        }
    }
    check_cuda(rms_norm(kv, w.window_norm, kv, n, head_width, rms_epsilon, st));
    check_cuda(rope(kv, s.frequencies(cache_owner(layer)), batch.positions.data(), n, 1, head_width,
                    rotary_width, false, st));
    auto* pk = s.work.window.bytes();
    check_cuda(pack(kv, nullptr, pk, n, CacheFormat::swa_mxfp8, st));
    for (const auto& c : batch.media_copies) {
        const auto* ring =
            s.ring_at(layer) + (as<size_t>(c.lane) * attention_window * swa_row_bytes);
        auto* out = s.media_root_at(c.slot, layer);
        for (auto p = c.begin; p < c.fresh;) {
            const auto off = p % attention_window;
            const auto k = std::min(c.fresh - p, attention_window - off);
            copy_d2d(out + (as<size_t>(p - c.begin) * swa_row_bytes), as<size_t>(k) * swa_row_bytes,
                     ring + (as<size_t>(off) * swa_row_bytes), st);
            p += k;
        }
        copy_d2d(out + (as<size_t>(c.fresh - c.begin) * swa_row_bytes),
                 as<size_t>(c.end - c.fresh) * swa_row_bytes,
                 pk + (as<size_t>(c.row) * swa_row_bytes), st);
    }
    check_cuda(copy_cache_rows(pk, batch.window_sources.data(), nullptr, s.staged_window_at(layer),
                               as<int32_t>(batch.window_sources.host.size()), swa_row_bytes, st));
}
void project_fresh(const TargetAttention& s, const void* in, Matrix w, float* out,
                   cudaStream_t st) {
    const auto* src = as<const uint8_t*>(in);
    for (const auto& r : s.plan.fresh)
        check_cuda(linear_bf16(src + (as<size_t>(r.input_row) * hidden_width * bf16_bytes), w,
                               out + (as<size_t>(r.output_row) * w.rows), r.count, Scalar::fp32,
                               st));
}
void append_cache(TargetAttention& s, int32_t oid, const void* in, cudaStream_t st) {
    const int32_t ratio = cache_ratio(oid);
    const auto& em = s.plan.emissions[ratio - 1];
    const auto n = as<int32_t>(em.slots.host.size());
    const auto& w = s.layers[kv_owner_layers[oid]];
    const auto& o = s.owners[oid];
    void* lat = s.work.latent.data();
    auto* vals = as<float*>(s.work.compressor_values.data());
    if (ratio == 2) {
        if (n != 0 || !s.plan.tail_sources.host.empty()) {
            auto* g = as<float*>(s.work.pair_gates.data());
            project_fresh(s, in, w.compressor, vals, st), project_fresh(s, in, w.gate, g, st);
            check_cuda(compress_pairs(vals, g, as<const float*>(o.saved.data()),
                                      as<const float*>(o.saved_gates.data()), s.plan.pairs.data(),
                                      w.compressor_norm, lat, n, rms_epsilon, st));
            const auto tn = as<int32_t>(s.plan.tail_sources.host.size());
            check_cuda(copy_cache_rows(vals, s.plan.tail_sources.data(), nullptr,
                                       s.work.tails[oid].data(), tn, head_width * 4, st));
            check_cuda(copy_cache_rows(g, s.plan.tail_sources.data(), nullptr,
                                       s.work.tail_gates[oid].data(), tn, head_width * 4, st));
        }
    } else if (n != 0) {
        project_fresh(s, in, w.compressor, vals, st);
        check_cuda(rms_norm_fp32(vals, w.compressor_norm, lat, n, head_width, rms_epsilon, st));
    }
    if (n == 0)
        return;
    void* key = s.work.index_vectors.data();
    check_cuda(linear(lat, w.index_key, key, n, Scalar::bf16, Scalar::bf16, st));
    check_cuda(rms_norm(key, w.index_norm, key, n, index_width, rms_epsilon, st));
    const auto* f = s.frequencies(oid);
    check_cuda(rope(key, f, em.positions.data(), n, 1, index_width, rotary_width, false, st));
    const auto fmt = o.page_rows % index_subpage_rows == 0 ? CacheFormat::index_mxfp4_page64
                                                           : CacheFormat::index_mxfp4;
    check_cuda(pack(key, em.slots.data(), o.keys.bytes(), n, fmt, st));
    check_cuda(
        pack_global_nvfp4(lat, f, em.positions.data(), em.slots.data(), o.global.bytes(), n, st));
}
AttRecs make_records(const TargetAttention& s, const AttLayer& att, int32_t row) noexcept {
    CacheView c{s.ring_at(att.layer), s.work.window.bytes(), nullptr, nullptr, 0};
    const int32_t* sel = nullptr;
    int32_t ratio = 1;
    if (att.top_k != 0) {
        const auto& o = s.owners[att.owner];
        ratio = cache_ratio(att.owner);
        c.global = o.global.bytes(), c.pages = s.plan.pages.data(), c.page_rows = o.page_rows;
        sel = as<const int32_t*>(s.work.selected.data()) + (as<size_t>(row) * att.top_k);
    }
    return {c, s.query_spans(att.layer, ratio).data() + row, sel};
}
void select_records(TargetAttention& s, const AttLayer& att, const AttTile& b, cudaStream_t st) {
    const auto& w = s.layers[att.layer];
    const auto& qb = s.queries(att.layer);
    const auto& o = s.owners[att.owner];
    void* q = s.work.index_vectors.data();
    auto* hw = s.work.index_weights.bytes();
    auto* qs = s.work.index_queries.bytes();
    check_cuda(s.plan.rows() >= 128
                   ? project_mxfp8(s, b.qrank, w.index_query, q, b.count, st)
                   : linear(b.qrank, w.index_query, q, b.count, Scalar::bf16, Scalar::bf16, st));
    check_cuda(rope(q, s.frequencies(att.owner), qb.positions.data() + b.row, b.count, index_heads,
                    index_width, rotary_width, false, st));
    check_cuda(pack(q, nullptr, qs, b.count * index_heads, CacheFormat::index_mxfp4, st));
    check_cuda(linear_bf16(b.input, w.index_weights, hw, b.count, Scalar::bf16, st));
    const bool cand = att.layer >= candidate_layer;
    const auto ratio = cache_ratio(att.owner);
    const auto& spans = s.query_spans(att.layer, ratio);
    const auto ub = qb.max_visible[ratio - 1];
    const float sc = 1.0F / std::sqrt(as<float>(index_width * index_heads));
    auto rng = cand ? std::ranges::upper_bound(qb.candidate_ranges, b.row, {}, &CandidateRange::end)
                    : qb.candidate_ranges.end();
    const bool pkeys = o.page_rows % index_subpage_rows == 0;
    const bool ppf = !s.padded_decode && !cand && pkeys &&
                     (o.page_rows == 128 || o.page_rows == 256) && att.top_k == max_index_topk &&
                     ub >= paged_min_visible;
    for (int32_t i = 0; i < b.count;) {
        const auto base = b.row + i;
        const int32_t cc = cand ? rng->width : 0;
        int32_t lim = cand ? std::min(b.count - i, rng->end - base) : b.count - i;
        auto mvis = ub;
        int32_t moff = -1;
        if (!s.padded_decode) {
            const auto hs = std::span(spans.host).subspan(base, lim);
            if (ppf)
                std::tie(lim, moff) = paged_index_run(hs);
            mvis = std::ranges::max(hs.first(lim), {}, &QuerySpan::global_visible).global_visible;
        }
        const auto coff = cand ? rng->end_offset - (as<size_t>(rng->end - base) * cc) : 0U;
        const IndexPlan idx(o.keys.bytes(), s.plan.pages.data(), spans.data() + base,
                            cand && att.layer > candidate_layer
                                ? as<const int32_t*>(s.work.candidates.data()) + coff
                                : nullptr,
                            cand && att.layer == candidate_layer
                                ? as<int32_t*>(s.work.candidates.data()) + coff
                                : nullptr,
                            as<int32_t*>(s.work.selected.data()) + (as<size_t>(base) * att.top_k),
                            nullptr, o.page_rows, lim, index_heads, att.top_k, cc, 0, nullptr,
                            as<uint8_t>(pkeys), s.page_capacity, moff, std::max(1, mvis));
        const auto off = as<size_t>(i) * index_heads;
        check_cuda(index_select_bounded(qs + (off * index_row_bytes), hw + (off * bf16_bytes), idx,
                                        sc, s.tile_scratch.data(), st));
        i += lim;
        if (cand && b.row + i == rng->end)
            ++rng;
    }
}
void* fused_prefill_data(const TargetAttention& s, const FusedPrefillRun& run, int32_t r) noexcept {
    return r == 1 && run.scratch_offset != 0 ? s.tile_scratch.bytes() + run.scratch_offset
                                             : s.fused_kv.data();
}
bool fast_prefill_fits(const TargetAttention& s, const FusedPrefillRun& run, int32_t n) noexcept {
    if (s.fast_prefill_tile_bytes == 0)
        return false;
    const auto b = fast_sparse_prefill_workspace(n);
    return b != 0 && b <= (run.scratch_offset == 0 ? s.tile_scratch.size() : run.scratch_offset);
}
void gather_fused_prefill(TargetAttention& s, const AttLayer& att, const FusedPrefillRun& run,
                          cudaStream_t st) {
    const bool loaded = s.gathered_prefill_run == &run && s.gathered_prefill_owner == att.owner;
    if (loaded && s.gathered_prefill_layer == att.layer)
        return;
    const auto& wave = s.queries(att.layer);
    const int r = cache_ratio(att.owner) - 1;
    s.gathered_prefill_layer = att.layer;
    const auto& sp = wave.spans[r].host;
    SglangDeepSeekV41PrefillCacheV1 cache(
        make_records(s, att, run.begin).cache, sp[run.begin], s.page_capacity,
        sp[run.end - 1].global_visible, sp[run.end - 1].swa_end,
        as<int32_t>(wave.pages.host.size()), as<int32_t>(s.cursors.size()) * attention_window,
        wave.rows());
    auto* dst = as<uint8_t*>(fused_prefill_data(s, run, r));
    if (!loaded) {
        check_cuda(gather_sparse_prefill(cache, dst, st));
        s.gathered_prefill_owner = att.owner, s.gathered_prefill_run = &run;
        return;
    }
    const auto off = as<size_t>(cache.global_rows) * head_width * bf16_bytes;
    cache.global_rows = 0;
    check_cuda(gather_sparse_prefill(cache, dst + off, st));
}
void project_output_tile(const TargetAttention& s, int32_t layer, const WideProjectionBatch& b) {
    const auto* sc = s.work.attended_scales.bytes();
    if (b.rows >= wide_projection_min_rows && s.wide_projection.prepared()) {
        s.wide_projection.project_output(s.wide_weights[layer], sc, b);
        return;
    }
    const auto& w = s.layers[layer];
    auto* proj = s.work.output_a.bytes();
    auto* psc = s.work.output_a_scales.bytes();
    check_cuda(grouped_linear_mxfp8(as<const uint8_t*>(b.input), sc, w.output_a, proj, psc, b.rows,
                                    output_groups, b.stream));
    if (!s.wide_projection.try_project_packed_output(s.wide_weights[layer].output_b, psc,
                                                     {proj, b.output, b.rows, b.stream}))
        check_cuda(linear_mxfp8(proj, psc, w.output_b, b.output, b.rows, b.stream));
}
void dispatch_attention_run(TargetAttention& s, const AttLayer& att, const AttTile& b,
                            const FusedPrefillRun* bank, int r, bool fast, bool compact,
                            int32_t row, int32_t rn, const void* rq, const float* rr,
                            SparseAttentionOutput pk, cudaStream_t st) {
    const auto& wave = s.queries(att.layer);
    const auto [cache, spans, sel] = make_records(s, att, row);
    const float sc = 1.0F / std::sqrt(as<float>(head_width));
    if (fast || compact) {
        SglangDeepSeekV41PrefillBatchV1 req(rq, s.layers[att.layer].sink, spans, sel, rr,
                                            s.fused_kv.data(), pk, rn, att.top_k, 0, 0, 0, cache,
                                            s.page_capacity, sc);
        if (fast) {
            gather_fused_prefill(s, att, *bank, st);
            const auto& g = wave.spans[r].host;
            req.kv = fused_prefill_data(s, *bank, r), req.kv_rows = bank->kv_rows[r];
            req.global_rows = g[bank->end - 1].global_visible,
            req.window_first = g[bank->begin].swa_first;
            check_cuda(fast_sparse_prefill(req, s.tile_scratch.data(), st));
        } else {
            s.gathered_prefill_run = nullptr;
            const SglangDeepSeekV41PrefillCacheV1 comp(
                cache, {}, s.page_capacity, 0, 0, as<int32_t>(s.plan.pages.host.size()),
                as<int32_t>(s.cursors.size()) * attention_window,
                att.layer == candidate_layer ? s.plan.rows() : wave.rows());
            check_cuda(compact_sparse_prefill(req, comp, s.tile_scratch.data(), st));
        }
        return;
    }
    if (b.retained && (row != 0 || rn != wave.rows()))
        throw std::logic_error("Retained target attention requires a single decode tile");
    const SparseAttentionPlan launch{cache, rn, att.top_k, sc};
    if (b.retained)
        check_cuda(retained_sparse_attention(
            SglangDeepSeekV41RetainedBatchV1(rq, s.layers[att.layer].sink, spans, sel, rr, pk,
                                             launch, s.page_capacity, s.tile_scratch.data()),
            st));
    else
        check_cuda(sparse_attention_mxfp8(rq, s.layers[att.layer].sink, spans, sel, rr, pk, launch,
                                          s.tile_scratch.data(), st));
}
void prepare_tile_queries(TargetAttention& s, const AttLayer& att, const AttTile& b,
                          cudaStream_t st) {
    if (att.top_k != 0 && indexes_at(att.layer))
        for (int32_t i = 0; i < b.count; i += attention_tile_rows) {
            const auto off = as<size_t>(i) * bf16_bytes;
            select_records(s, att,
                           AttTile(as<const uint8_t*>(b.input) + (off * hidden_width), b.output,
                                   b.row + i, std::min(attention_tile_rows, b.count - i),
                                   as<const uint8_t*>(b.qrank) + (off * query_rank), b.pquery,
                                   b.retained),
                           st);
        }
    if (b.pquery != nullptr)
        return;
    auto* q = s.work.query_b.data();
    if (b.count >= 192 && b.count <= attention_tile_rows &&
        s.queries(att.layer).rows() < wide_projection_threshold && s.wide_projection.prepared())
        s.wide_projection.project(s.wide_weights[att.layer].query_b, {b.qrank, q, b.count, st});
    else
        check_cuda(project_mxfp8(s, b.qrank, s.layers[att.layer].query_b, q, b.count, st));
}
struct SliceDecision {
    int32_t rows;
    bool fast, compact;
};
struct SliceQuery {
    int ratio;
    int32_t row, lim;
};
SliceDecision decide_slice(const TargetAttention& s, const SparsePrefillRun* rp,
                           const FusedPrefillRun* bp, SliceQuery sq) {
    int32_t rn = rp != nullptr ? std::min(sq.lim, rp->end - sq.row) : sq.lim;
    const bool wide = rp != nullptr && rp->wide;
    const bool banked = wide && bp != nullptr && sq.row >= bp->begin;
    const bool fast = banked && !bp->compact[sq.ratio] && fast_prefill_fits(s, *bp, rn);
    const bool compact = (banked && !fast) || (wide && !banked && s.compact_prefill_ready);
    if (bp != nullptr)
        rn = std::min(rn, (sq.row < bp->begin ? bp->begin : bp->end) - sq.row);
    if (!fast)
        rn = std::min(rn, compact ? compact_sparse_prefill_tile_limit : attention_tile_rows);
    return {rn, fast, compact};
}
void attend_and_project(TargetAttention& s, const AttLayer& att, const AttTile& b,
                        cudaStream_t st) {
    prepare_tile_queries(s, att, b, st);
    const auto* rot = as<const float*>(s.work.rotary_rows[att.owner >= 0 ? 1 : 0].data());
    const auto* query = b.pquery != nullptr ? b.pquery : s.work.query_b.bytes();
    auto* ab = s.work.attended.bytes();
    auto* sc = s.work.attended_scales.bytes();
    constexpr int32_t W = query_heads * head_width;
    const auto& wave = s.queries(att.layer);
    const int ratio = att.owner >= 0 ? cache_ratio(att.owner) - 1 : 0;
    auto* obase = as<uint8_t*>(b.output) - (as<size_t>(b.row) * hidden_width * bf16_bytes);
    const auto& runs = wave.sparse_prefill_runs;
    const auto& fruns = wave.fused_prefill_runs;
    auto run = att.top_k == 0 ? runs.end()
                              : std::ranges::upper_bound(runs, b.row, {}, &SparsePrefillRun::end);
    auto bank = att.top_k == 0 ? fruns.end()
                               : std::ranges::upper_bound(fruns, b.row, {}, &FusedPrefillRun::end);
    for (int32_t i = 0; i < b.count;) {
        const auto row = b.row + i;
        const auto otile = s.output_projection_tile_rows(wave.rows(), row);
        const auto brow = row % otile;
        while (bank != fruns.end() &&
               (row >= bank->end || (bank->kv_rows[ratio] == 0 && !bank->compact[ratio])))
            ++bank;
        const auto* rp = run != runs.end() ? &*run : nullptr;
        const auto* bp = bank != fruns.end() ? &*bank : nullptr;
        const auto [rn, fast, compact] =
            decide_slice(s, rp, bp, {ratio, row, std::min(b.count - i, otile - brow)});
        dispatch_attention_run(
            s, att, b, bp, ratio, fast, compact, row, rn, query + (as<size_t>(i) * W * bf16_bytes),
            rot + (as<size_t>(row) * rotary_width),
            {ab + (as<size_t>(brow) * W), sc + (as<size_t>(brow) * (W / 32))}, st);
        i += rn;
        if (run != runs.end() && row + rn == run->end)
            ++run;
        if (brow + rn == otile || row + rn == wave.rows())
            project_output_tile(
                s, att.layer,
                {ab, obase + (as<size_t>(row - brow) * hidden_width * bf16_bytes), brow + rn, st});
    }
}
struct LayerRun {
    AttLayer att{};
    TargetAttention::ForwardIO io{};
    ProjTiles tiles{};
    int32_t rows = 0;
    bool joined = false;
    bool fast_wide = false;
    bool retained = false;
};
void run_layer_tiles(TargetAttention& s, const LayerRun& r, cudaStream_t st) {
    const auto& w = s.layers[r.att.layer];
    const auto* src = as<const uint8_t*>(r.io.input);
    auto* norm = s.work.query_a.bytes();
    auto* q = s.work.query_b.bytes();
    for (int32_t first = 0; first < r.rows;) {
        const auto pn = proj_rows(r.tiles, first, r.rows - first);
        const auto off = as<size_t>(first) * hidden_width * bf16_bytes;
        if (!r.joined)
            project_prefill(s, w.query_a, {src + off, norm, pn, st},
                            s.wide_weights[r.att.layer].query_a);
        check_cuda(rms_norm(norm, w.query_norm, norm, pn, query_rank, rms_epsilon, st));
        const bool wide_q = s.wide_projection.enabled(r.rows) && pn >= wide_projection_min_rows;
        if (wide_q)
            s.wide_projection.project(s.wide_weights[r.att.layer].query_b, {norm, q, pn, st});
        const auto tn = wide_q && pn == attention_projection_wide_rows && r.fast_wide
                            ? attention_projection_wide_rows
                            : attention_tile_rows;
        for (int32_t at = 0; at < pn; at += tn) {
            const auto roff = as<size_t>(at) * bf16_bytes;
            attend_and_project(
                s, r.att,
                AttTile(src + off + (roff * hidden_width),
                        as<uint8_t*>(r.io.output) + off + (roff * hidden_width), first + at,
                        std::min(tn, pn - at), norm + (roff * query_rank),
                        wide_q ? q + (roff * query_heads * head_width) : nullptr, r.retained),
                st);
        }
        first += pn;
    }
}
bool joined_projection_ok(const TargetAttention& s, const AttentionWeights& w, bool write_win,
                          bool compact, int32_t rows) noexcept {
    const bool ret_pair = s.padded_decode && rows >= retained_projection_pair_min_rows &&
                          rows <= retained_projection_pair_max_rows;
    return write_win && !compact && (rows <= compact_projection_pair_rows || ret_pair) &&
           (rows >= prefill_projection_min_rows || s.plan.rows() < prefill_projection_min_rows) &&
           w.query_a.format == WeightFormat::mxfp8 && w.window_kv.format == WeightFormat::mxfp8;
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
void TargetAttention::write_upper_prefill_cache(const void* in, cudaStream_t st) {
    const DeviceGuard guard(device);
    build_window(*this, candidate_layer, plan, in, st);
    append_cache(*this, cache_owner(candidate_layer), in, st);
    upper.upload(device, st), cut_spans.upload(device, st), prepare_rotary(upper, st);
}
void TargetAttention::forward_layer(int32_t layer, ForwardIO io, cudaStream_t st, bool ret_flag) {
    const auto& batch = queries(layer);
    const auto rows = batch.rows();
    if (rows == 0)
        return;
    if (layer < 0 || layer >= target_layers)
        throw std::invalid_argument("Invalid target attention layer");
    const DeviceGuard guard(device);
    const auto& w = layers[layer];
    const auto tiles = proj_tiles(batch, plan.rows());
    const auto owner = cache_owner(layer);
    const int32_t top_k =
        owner < 0 ? 0 : std::min(max_index_topk, batch.max_visible[cache_ratio(owner) - 1]);
    const bool retained = ret_flag && owner >= 0;
    if (retained && (!padded_decode || rows > retained_workspace_rows || top_k != max_index_topk))
        throw std::logic_error("Invalid retained target attention decode plan or workspace");
    const bool write_win = layer != candidate_layer || upper.rows() == 0;
    const bool joined = joined_projection_ok(*this, w, write_win, tiles.compact, rows);
    if (write_win) {
        build_window(*this, layer, batch, io.input, st, joined ? work.query_a.bytes() : nullptr);
        if (owner >= 0 && layer == kv_owner_layers[owner])
            append_cache(*this, owner, io.input, st);
    }
    const bool fast_wide =
        batch.lanes.size() == 1 && !batch.fused_prefill_runs.empty() && top_k != 0 && owner >= 0 &&
        batch.fused_prefill_runs.front().kv_rows[cache_ratio(owner) - 1] != 0 &&
        fast_prefill_fits(*this, batch.fused_prefill_runs.front(), attention_projection_wide_rows);
    run_layer_tiles(*this, {{layer, owner, top_k}, io, tiles, rows, joined, fast_wide, retained},
                    st);
}
}
