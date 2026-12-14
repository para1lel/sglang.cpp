#include "sglang/model_deepseek_v41/attention.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
namespace sglang::deepseek_v41 {
namespace {
void ck(cudaError_t r) {
    check_cuda(r);
}
template <class T> constexpr size_t sz(T x) noexcept {
    return static_cast<size_t>(x);
}
template <class T> constexpr int32_t i32(T x) noexcept {
    return static_cast<int32_t>(x);
}
template <class T, class U> constexpr T as(U x) noexcept {
    return static_cast<T>(x);
}
constexpr int32_t kPgMinR = 32, kPgMinV = 4096, kTile = attention_tile_rows,
                  kMinP = prefill_projection_min_rows, kWideMin = wide_projection_min_rows;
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
ProjTiles proj_tiles(const AttentionPlan& b, int32_t full) {
    const auto rows = b.rows();
    const auto tail = full % kTile;
    if (b.retained_rows.empty())
        return {attention_projection_tile_rows(rows), 0, tail, false};
    auto pk = rows;
    if (tail > 0 && tail < kMinP)
        pk = i32(std::ranges::lower_bound(b.retained_rows, full - tail) - b.retained_rows.begin());
    return {kTile, pk, tail, true};
}
int32_t proj_rows(ProjTiles t, int32_t first, int32_t rem) {
    if (const auto p = t.packed - first; p > 0)
        return p <= kTile ? p : std::min(kTile, p - kMinP);
    const auto w = std::min(t.width, rem);
    return !t.compact && w == rem && rem > kTile && t.tail > 0 && t.tail < kMinP ? w - t.tail : w;
}
std::pair<int32_t, int32_t> paged_index_run(std::span<const QuerySpan> sp) {
    for (auto a = sp.begin(); sp.end() - a >= kPgMinR;) {
        const auto poff = a->page_offset;
        const auto ph = a->attention_phase;
        const auto b = std::ranges::find_if_not(a + 1, sp.end(), [=](const auto& x) {
            return x.page_offset == poff && x.attention_phase == ph;
        });
        if (const auto n = i32(b - a);
            ph == attention_prefill && n >= kPgMinR && b[-1].global_visible >= kPgMinV)
            return a == sp.begin() ? std::pair{n, poff} : std::pair{i32(a - sp.begin()), -1};
        a = b;
    }
    return {i32(sp.size()), -1};
}
cudaError_t project_mxfp8(const TargetAttention& s, const void* in, Matrix w, void* out, int32_t n,
                          cudaStream_t st) {
    if (w.format == WeightFormat::mxfp8 && (n >= kMinP || s.plan.rows() < kMinP))
        return linear_prefill_mxfp8(in, w, out, n, s.work.projection_packed.bytes(),
                                    s.work.projection_scales.bytes(), st, 1,
                                    n > kTile ? 2048 : kTile);
    return linear(in, w, out, n, Scalar::bf16, Scalar::bf16, st);
}
void project_prefill(const TargetAttention& s, Matrix ord, const WideProjectionBatch& b,
                     Matrix pk) {
    if (s.wide_projection.enabled(s.plan.rows()) && b.rows >= kWideMin)
        s.wide_projection.project(pk, b);
    else if (b.rows >= 17 && s.wide_projection.try_project_1sm(pk, b))
        return;
    else
        ck(project_mxfp8(s, b.input, ord, b.output, b.rows, b.stream));
}
void build_window(TargetAttention& s, int32_t layer, const AttentionPlan& b, const void* in,
                  cudaStream_t st, void* query = nullptr, bool prequant = false) {
    const auto& w = s.layers[layer];
    const auto n = b.rows();
    const auto tile = b.retained_rows.empty() ? attention_projection_tile_rows(n) : kTile;
    auto* kv = s.work.attended.bytes();
    auto* pk = s.work.window.bytes();
    if (query != nullptr && prequant) {
        constexpr size_t kRowB = sz(head_width + query_rank) * bf16_bytes;
        const auto& fw = s.wide_weights[layer].wkv_qa;
        if (fw.data != nullptr && fw.format == WeightFormat::mxfp8 &&
            s.work.query_b.size() >= sz(n) * kRowB) {
            auto* tmp = s.work.query_b.bytes();
            s.wide_projection.project_prequant_input(fw, {in, tmp, n, st}, 0, true);
            WideAttentionProjection::split_wkv_qa({tmp, kv, query, n, st});
        } else {
            s.wide_projection.project_prequant_input(s.wide_weights[layer].window_kv,
                                                     {in, kv, n, st}, 0, true);
            s.wide_projection.project_prequant_input(s.wide_weights[layer].query_a,
                                                     {in, query, n, st}, 0, true);
        }
    } else if (query != nullptr) {
        constexpr size_t kRowB = sz(head_width + query_rank) * bf16_bytes;
        const auto& fw = s.wide_weights[layer].wkv_qa;
        if (n >= kMinP && n < kWideMin && s.wide_projection.prepared() && fw.data != nullptr &&
            fw.format == WeightFormat::mxfp8 && s.work.query_b.size() >= sz(n) * kRowB &&
            s.wide_projection.try_project_1sm(fw, {in, s.work.query_b.bytes(), n, st}))
            WideAttentionProjection::split_wkv_qa({s.work.query_b.bytes(), kv, query, n, st});
        else
            ck(linear_pair_mxfp8(in, {w.query_a, query}, {w.window_kv, kv}, n,
                                 s.work.projection_packed.bytes(), s.work.projection_scales.bytes(),
                                 st));
    } else if (prequant && n >= 24 && w.window_kv.format == WeightFormat::mxfp8 &&
               s.wide_projection.prepared()) {
        s.wide_projection.project_prequant_input(s.wide_weights[layer].window_kv, {in, kv, n, st},
                                                 0, n < kWideMin);
    } else {
        const auto* src = as<const uint8_t*>(in);
        for (int32_t r = 0; r < n;) {
            const auto rem = n - r;
            const auto k = rem <= tile ? rem : std::min(tile, rem - 64);
            const auto off = sz(r) * bf16_bytes;
            project_prefill(s, w.window_kv,
                            {src + (off * hidden_width), kv + (off * head_width), k, st},
                            s.wide_weights[layer].window_kv);
            r += k;
        }
    }
    ck(rms_norm(kv, w.window_norm, kv, n, head_width, rms_epsilon, st));
    ck(rope(kv, s.frequencies(cache_owner(layer)), b.positions.data(), n, 1, head_width,
            rotary_width, false, st));
    ck(pack(kv, nullptr, pk, n, CacheFormat::swa_mxfp8, st));
    for (const auto& c : b.media_copies) {
        const auto* ring = s.ring_at(layer) + (sz(c.lane) * attention_window * swa_row_bytes);
        auto* out = s.media_root_at(c.slot, layer);
        for (auto p = c.begin; p < c.fresh;) {
            const auto off = p % attention_window;
            const auto k = std::min(c.fresh - p, attention_window - off);
            copy_d2d(out + (sz(p - c.begin) * swa_row_bytes), sz(k) * swa_row_bytes,
                     ring + (sz(off) * swa_row_bytes), st);
            p += k;
        }
        copy_d2d(out + (sz(c.fresh - c.begin) * swa_row_bytes), sz(c.end - c.fresh) * swa_row_bytes,
                 pk + (sz(c.row) * swa_row_bytes), st);
    }
    ck(copy_cache_rows(pk, b.window_sources.data(), nullptr, s.staged_window_at(layer),
                       i32(b.window_sources.host.size()), swa_row_bytes, st));
}
void project_fresh(const TargetAttention& s, const void* in, Matrix w, float* out,
                   cudaStream_t st) {
    const auto* src = as<const uint8_t*>(in);
    for (const auto& r : s.plan.fresh)
        ck(linear_bf16(src + (sz(r.input_row) * hidden_width * bf16_bytes), w,
                       out + (sz(r.output_row) * w.rows), r.count, Scalar::fp32, st));
}
void append_cache(TargetAttention& s, int32_t oid, const void* in, cudaStream_t st) {
    const int32_t ratio = cache_ratio(oid);
    const auto& em = s.plan.emissions[ratio - 1];
    const auto n = i32(em.slots.host.size());
    const auto& w = s.layers[kv_owner_layers[oid]];
    const auto& o = s.owners[oid];
    void* lat = s.work.latent.data();
    auto* vals = as<float*>(s.work.compressor_values.data());
    if (ratio == 2) {
        if (n != 0 || !s.plan.tail_sources.host.empty()) {
            auto* g = as<float*>(s.work.pair_gates.data());
            project_fresh(s, in, w.compressor, vals, st), project_fresh(s, in, w.gate, g, st);
            ck(compress_pairs(vals, g, as<const float*>(o.saved.data()),
                              as<const float*>(o.saved_gates.data()), s.plan.pairs.data(),
                              w.compressor_norm, lat, n, rms_epsilon, st));
            const auto tn = i32(s.plan.tail_sources.host.size());
            ck(copy_cache_rows(vals, s.plan.tail_sources.data(), nullptr, s.work.tails[oid].data(),
                               tn, head_width * 4, st));
            ck(copy_cache_rows(g, s.plan.tail_sources.data(), nullptr,
                               s.work.tail_gates[oid].data(), tn, head_width * 4, st));
        }
    } else if (n != 0) {
        project_fresh(s, in, w.compressor, vals, st);
        ck(rms_norm_fp32(vals, w.compressor_norm, lat, n, head_width, rms_epsilon, st));
    }
    if (n == 0)
        return;
    void* key = s.work.index_vectors.data();
    const auto* f = s.frequencies(oid);
    ck(project_mxfp8(s, lat, w.index_key, key, n, st));
    ck(rms_norm(key, w.index_norm, key, n, index_width, rms_epsilon, st));
    ck(rope(key, f, em.positions.data(), n, 1, index_width, rotary_width, false, st));
    ck(pack(key, em.slots.data(), o.keys.bytes(), n,
            o.page_rows % index_subpage_rows == 0 ? CacheFormat::index_mxfp4_page64
                                                  : CacheFormat::index_mxfp4,
            st));
    ck(pack_global_nvfp4(lat, f, em.positions.data(), em.slots.data(), o.global.bytes(), n, st));
}
AttRecs make_records(const TargetAttention& s, const AttLayer& att, int32_t row) noexcept {
    CacheView c{s.ring_at(att.layer), s.work.window.bytes(), nullptr, nullptr, 0};
    const int32_t* sel = nullptr;
    int32_t ratio = 1;
    if (att.top_k != 0) {
        const auto& o = s.owners[att.owner];
        ratio = cache_ratio(att.owner), c.global = o.global.bytes(), c.pages = s.plan.pages.data(),
        c.page_rows = o.page_rows,
        sel = as<const int32_t*>(s.work.selected.data()) + (sz(row) * att.top_k);
    }
    return {c, s.query_spans(att.layer, ratio).data() + row, sel};
}
bool project_index_query(const TargetAttention& s, int32_t layer, const AttTile& b, void* q,
                         cudaStream_t st) {
    const auto& wi = s.wide_weights[layer].index_query;
    if (wi.data != nullptr && wi.format == WeightFormat::mxfp8) {
        if (s.wide_projection.enabled(s.plan.rows()) && b.count >= kWideMin)
            return s.wide_projection.project(wi, {b.qrank, q, b.count, st}), true;
        if (b.count >= 17 && s.wide_projection.try_project_1sm(wi, {b.qrank, q, b.count, st}))
            return true;
    }
    const auto& w = s.layers[layer];
    ck(s.plan.rows() >= kMinP
           ? project_mxfp8(s, b.qrank, w.index_query, q, b.count, st)
           : linear(b.qrank, w.index_query, q, b.count, Scalar::bf16, Scalar::bf16, st));
    return false;
}
bool select_records(TargetAttention& s, const AttLayer& att, const AttTile& b, cudaStream_t st) {
    const auto& w = s.layers[att.layer];
    const auto& qb = s.queries(att.layer);
    const auto& o = s.owners[att.owner];
    void* q = s.work.index_vectors.data();
    auto* hw = s.work.index_weights.bytes();
    auto* qs = s.work.index_queries.bytes();
    const bool used_wide = project_index_query(s, att.layer, b, q, st);
    ck(rope(q, s.frequencies(att.owner), qb.positions.data() + b.row, b.count, index_heads,
            index_width, rotary_width, false, st));
    ck(pack(q, nullptr, qs, b.count * index_heads, CacheFormat::index_mxfp4, st));
    ck(linear_bf16(b.input, w.index_weights, hw, b.count, Scalar::bf16, st));
    const auto ratio = cache_ratio(att.owner);
    const auto ub = qb.max_visible[ratio - 1];
    const auto& spans = s.query_spans(att.layer, ratio);
    const float sc = 1.0F / std::sqrt(as<float>(index_width * index_heads));
    const bool cand = att.layer >= candidate_layer;
    const bool pkeys = o.page_rows % index_subpage_rows == 0;
    const bool ppf = !s.padded_decode && att.layer <= candidate_layer && pkeys &&
                     (o.page_rows == 128 || o.page_rows == 256) && att.top_k == max_index_topk &&
                     ub >= kPgMinV;
    auto rng = cand ? std::ranges::upper_bound(qb.candidate_ranges, b.row, {}, &CandidateRange::end)
                    : qb.candidate_ranges.end();
    for (int32_t i = 0; i < b.count;) {
        const auto base = b.row + i;
        const auto cc = cand ? rng->width : 0;
        int32_t lim = cand ? std::min(b.count - i, rng->end - base) : b.count - i;
        int32_t mvis = ub;
        int32_t moff = -1;
        if (!s.padded_decode) {
            const auto hs = std::span(spans.host).subspan(base, lim);
            if (ppf)
                std::tie(lim, moff) = paged_index_run(hs);
            mvis = std::ranges::max(hs.first(lim), {}, &QuerySpan::global_visible).global_visible;
        }
        const auto coff = cand ? rng->end_offset - (sz(rng->end - base) * cc) : 0U;
        const IndexPlan idx(o.keys.bytes(), s.plan.pages.data(), spans.data() + base,
                            cand && att.layer > candidate_layer
                                ? as<const int32_t*>(s.work.candidates.data()) + coff
                                : nullptr,
                            cand && att.layer == candidate_layer
                                ? as<int32_t*>(s.work.candidates.data()) + coff
                                : nullptr,
                            as<int32_t*>(s.work.selected.data()) + (sz(base) * att.top_k), nullptr,
                            o.page_rows, lim, index_heads, att.top_k, cc, 0, nullptr,
                            as<uint8_t>(pkeys), s.page_capacity, moff, std::max(1, mvis));
        const auto off = sz(i) * index_heads;
        ck(index_select_bounded(qs + (off * index_row_bytes), hw + (off * bf16_bytes), idx, sc,
                                s.tile_scratch.data(), st));
        if (i += lim; cand && b.row + i == rng->end)
            ++rng;
    }
    return used_wide;
}
void* fused_kv_ptr(const TargetAttention& s, const FusedPrefillRun& run, int32_t r) noexcept {
    return r == 1 && run.scratch_offset != 0 ? s.tile_scratch.bytes() + run.scratch_offset
                                             : s.fused_kv.data();
}
bool fast_prefill_fits(const TargetAttention& s, const FusedPrefillRun& run, int32_t n) noexcept {
    const auto b = s.fast_prefill_tile_bytes == 0 ? 0U : fast_sparse_prefill_workspace(n);
    return b != 0 && b <= (run.scratch_offset == 0 ? s.tile_scratch.size() : run.scratch_offset);
}
void gather_fused_prefill(TargetAttention& s, const AttLayer& att, const FusedPrefillRun& run,
                          cudaStream_t st) {
    const bool swa_only = att.top_k == 0;
    const bool loaded =
        !swa_only && s.gathered_prefill_run == &run && s.gathered_prefill_owner == att.owner;
    if (s.gathered_prefill_run == &run && s.gathered_prefill_layer == att.layer)
        return;
    const auto& wave = s.queries(att.layer);
    const int r = att.owner >= 0 ? cache_ratio(att.owner) - 1 : 0;
    s.gathered_prefill_layer = att.layer;
    const auto& sp = wave.spans[r].host;
    PrefillCache cache(make_records(s, att, run.begin).cache, sp[run.begin], s.page_capacity,
                       swa_only ? 0 : sp[run.end - 1].global_visible, sp[run.end - 1].swa_end,
                       i32(wave.pages.host.size()), i32(s.cursors.size()) * attention_window,
                       wave.rows());
    auto* dst = as<uint8_t*>(swa_only ? s.fused_kv.data() : fused_kv_ptr(s, run, r));
    if (!loaded) {
        ck(gather_sparse_prefill(cache, dst, st));
        s.gathered_prefill_owner = att.owner, s.gathered_prefill_run = &run;
        return;
    }
    const auto off = sz(cache.global_rows) * head_width * bf16_bytes;
    cache.global_rows = 0, ck(gather_sparse_prefill(cache, dst + off, st));
}
void project_output_tile(const TargetAttention& s, int32_t layer, const WideProjectionBatch& b) {
    const auto* sc = s.work.attended_scales.bytes();
    if (b.rows >= kWideMin && s.wide_projection.prepared()) {
        s.wide_projection.project_output(s.wide_weights[layer], sc, b);
        return;
    }
    if (s.wide_projection.try_project_output_1sm(s.wide_weights[layer], sc, b))
        return;
    const auto& w = s.layers[layer];
    auto* proj = s.work.output_a.bytes();
    auto* psc = s.work.output_a_scales.bytes();
    ck(grouped_linear_mxfp8(as<const uint8_t*>(b.input), sc, w.output_a, proj, psc, b.rows,
                            s.local_groups, b.stream));
    ck(linear_mxfp8(proj, psc, w.output_b, b.output, b.rows, b.stream));
}
void dispatch_attention_run(TargetAttention& s, const AttLayer& att, const AttTile& b,
                            const FusedPrefillRun* bank, int r, bool fast, bool compact,
                            int32_t row, int32_t rn, const void* rq, const float* rr,
                            SparseAttentionOutput pk, cudaStream_t st) {
    const auto& wave = s.queries(att.layer);
    const auto [cache, spans, sel] = make_records(s, att, row);
    const float sc = 1.0F / std::sqrt(as<float>(head_width));
    if (fast || compact) {
        PrefillBatch req(rq, s.layers[att.layer].sink, spans, sel, rr, s.fused_kv.data(), pk, rn,
                         att.top_k, 0, 0, 0, cache, s.page_capacity, s.local_heads, sc);
        if (fast) {
            gather_fused_prefill(s, att, *bank, st);
            const auto& g = wave.spans[r].host;
            const bool swa_only = att.top_k == 0;
            req.kv = swa_only ? s.fused_kv.data() : fused_kv_ptr(s, *bank, r),
            req.kv_rows =
                swa_only ? g[bank->end - 1].swa_end - g[bank->begin].swa_first : bank->kv_rows[r],
            req.global_rows = swa_only ? 0 : g[bank->end - 1].global_visible,
            req.window_first = g[bank->begin].swa_first;
            ck(fast_sparse_prefill(req, s.tile_scratch.data(), st));
        } else {
            s.gathered_prefill_run = nullptr;
            const PrefillCache comp(cache, {}, s.page_capacity, 0, 0, i32(s.plan.pages.host.size()),
                                    i32(s.cursors.size()) * attention_window,
                                    att.layer == candidate_layer ? s.plan.rows() : wave.rows());
            ck(compact_sparse_prefill(req, comp, s.tile_scratch.data(), st));
        }
        return;
    }
    if (b.retained && (row != 0 || rn != wave.rows()))
        throw std::logic_error("Retained target attention requires a single decode tile");
    const auto& sp_host = wave.spans[r].host;
    const bool slice_ret =
        b.retained ||
        (!s.padded_decode && s.supports_retained_decode(rn) && rn <= s.retained_workspace_rows &&
         std::ranges::all_of(std::span(sp_host).subspan(row, rn), [](const auto& sp) {
             return sp.attention_phase == attention_decode && sp.swa_end > sp.swa_first;
         }));
    const SparseAttentionPlan launch{cache, rn, att.top_k, s.local_heads, sc};
    ck(slice_ret ? retained_sparse_attention(RetainedBatch(rq, s.layers[att.layer].sink, spans, sel,
                                                           rr, pk, launch, s.page_capacity,
                                                           s.tile_scratch.data()),
                                             st)
                 : sparse_attention_mxfp8(rq, s.layers[att.layer].sink, spans, sel, rr, pk, launch,
                                          s.tile_scratch.data(), st));
}
void prepare_tile_queries(TargetAttention& s, const AttLayer& att, const AttTile& b,
                          cudaStream_t st) {
    bool qrank_preq = false;
    if (att.top_k != 0 && indexes_at(att.layer))
        for (int32_t i = 0; i < b.count; i += kTile) {
            const auto off = sz(i) * bf16_bytes;
            const bool uw = select_records(
                s, att,
                AttTile(as<const uint8_t*>(b.input) + (off * hidden_width), b.output, b.row + i,
                        std::min(kTile, b.count - i),
                        as<const uint8_t*>(b.qrank) + (off * query_rank), b.pquery, b.retained),
                st);
            if (b.count <= kTile)
                qrank_preq = uw;
        }
    if (b.pquery != nullptr)
        return;
    auto* q = s.work.query_b.data();
    const auto& wq = s.wide_weights[att.layer].query_b;
    if (qrank_preq && b.count >= kMinP && b.count < wide_projection_min_rows &&
        s.wide_projection.prepared())
        s.wide_projection.project_prequant_1sm(wq, {b.qrank, q, b.count, st});
    else if (s.wide_projection.enabled(s.plan.rows()) && b.count >= kWideMin)
        s.wide_projection.project(wq, {b.qrank, q, b.count, st});
    else if (!s.wide_projection.try_project_1sm(wq, {b.qrank, q, b.count, st}))
        ck(project_mxfp8(s, b.qrank, s.layers[att.layer].query_b, q, b.count, st));
}
struct SliceDec {
    int32_t rows;
    bool fast, compact;
};
struct SlicePos {
    int ratio;
    int32_t row, lim;
};
SliceDec decide_slice(const TargetAttention& s, const SparsePrefillRun* rp,
                      const FusedPrefillRun* bp, SlicePos pos, bool has_top_k) {
    int32_t rn = rp != nullptr ? std::min(pos.lim, rp->end - pos.row) : pos.lim;
    const bool wide = rp != nullptr && rp->wide;
    const bool banked = wide && bp != nullptr && pos.row >= bp->begin;
    if (bp != nullptr)
        rn = std::min(rn, (pos.row < bp->begin ? bp->begin : bp->end) - pos.row);
    const bool can_fast = banked && (!has_top_k || !bp->compact[pos.ratio]);
    bool fast = can_fast && fast_prefill_fits(s, *bp, rn);
    if (can_fast && !fast) {
        rn = std::min(rn, kTile);
        fast = fast_prefill_fits(s, *bp, rn);
    }
    const bool compact =
        has_top_k && ((banked && !fast) || (wide && !banked && s.compact_prefill_limit != 0));
    if (!fast)
        rn = std::min(rn, compact ? s.compact_prefill_limit : kTile);
    return {rn, fast, compact};
}
void attend_and_project(TargetAttention& s, const AttLayer& att, const AttTile& b,
                        cudaStream_t st) {
    prepare_tile_queries(s, att, b, st);
    const auto* rot = as<const float*>(s.work.rotary_rows[att.owner >= 0 ? 1 : 0].data());
    const auto* query = b.pquery != nullptr ? b.pquery : s.work.query_b.bytes();
    auto* ab = s.work.attended.bytes();
    auto* sc = s.work.attended_scales.bytes();
    const auto& wave = s.queries(att.layer);
    const int ratio = att.owner >= 0 ? cache_ratio(att.owner) - 1 : 0;
    auto* obase = as<uint8_t*>(b.output) - (sz(b.row) * hidden_width * bf16_bytes);
    const auto& runs = wave.sparse_prefill_runs;
    const auto& fruns = wave.fused_prefill_runs;
    auto run = std::ranges::upper_bound(runs, b.row, {}, &SparsePrefillRun::end);
    auto bank = std::ranges::upper_bound(fruns, b.row, {}, &FusedPrefillRun::end);
    const int32_t aw = s.local_heads * head_width;
    for (int32_t i = 0; i < b.count;) {
        const auto row = b.row + i;
        const auto otile = s.output_projection_tile_rows(wave.rows(), row);
        const auto brow = row % otile;
        while (bank != fruns.end() &&
               (row >= bank->end ||
                (att.top_k != 0 && bank->kv_rows[ratio] == 0 && !bank->compact[ratio])))
            ++bank;
        const auto* rp = run != runs.end() ? &*run : nullptr;
        const auto* bp = bank != fruns.end() ? &*bank : nullptr;
        const auto [rn, fast, compact] = decide_slice(
            s, rp, bp, {ratio, row, std::min(b.count - i, otile - brow)}, att.top_k != 0);
        dispatch_attention_run(s, att, b, bp, ratio, fast, compact, row, rn,
                               query + (sz(i) * aw * bf16_bytes), rot + (sz(row) * rotary_width),
                               {ab + (sz(brow) * aw), sc + (sz(brow) * (aw / 32))}, st);
        if (i += rn; run != runs.end() && row + rn == run->end)
            ++run;
        if (brow + rn == otile || row + rn == wave.rows())
            project_output_tile(
                s, att.layer,
                {ab, obase + (sz(row - brow) * hidden_width * bf16_bytes), brow + rn, st});
    }
}
struct LayerRun {
    AttLayer att{};
    TargetAttention::ForwardIO io{};
    ProjTiles tiles{};
    int32_t rows = 0;
    bool joined = false, retained = false;
};
void run_layer_tiles(TargetAttention& s, const LayerRun& r, cudaStream_t st) {
    const auto& w = s.layers[r.att.layer];
    const auto* src = as<const uint8_t*>(r.io.input);
    auto* norm = s.work.query_a.bytes();
    auto* q = s.work.query_b.bytes();
    for (int32_t first = 0; first < r.rows;) {
        const auto pn = proj_rows(r.tiles, first, r.rows - first);
        const auto off = sz(first) * hidden_width * bf16_bytes;
        if (!r.joined) {
            const bool use_preq = r.io.prequant && s.wide_projection.prepared() &&
                                  w.query_a.format == WeightFormat::mxfp8 && pn >= 24 &&
                                  (first % 128 == 0) && (pn % 128 == 0 || first + pn == r.rows);
            if (use_preq)
                s.wide_projection.project_prequant_input(s.wide_weights[r.att.layer].query_a,
                                                         {src + off, norm, pn, st}, first,
                                                         pn < kWideMin);
            else
                project_prefill(s, w.query_a, {src + off, norm, pn, st},
                                s.wide_weights[r.att.layer].query_a);
        }
        ck(rms_norm(norm, w.query_norm, norm, pn, query_rank, rms_epsilon, st));
        const bool wide_q = s.wide_projection.enabled(r.rows) && pn >= kWideMin;
        if (wide_q)
            s.wide_projection.project(s.wide_weights[r.att.layer].query_b, {norm, q, pn, st});
        const auto tn = wide_q ? pn : kTile;
        const int32_t aw = s.local_heads * head_width;
        for (int32_t at = 0; at < pn; at += tn) {
            const auto roff = sz(at) * bf16_bytes;
            attend_and_project(s, r.att,
                               AttTile(src + off + (roff * hidden_width),
                                       as<uint8_t*>(r.io.output) + off + (roff * hidden_width),
                                       first + at, std::min(tn, pn - at),
                                       norm + (roff * query_rank),
                                       wide_q ? q + (roff * aw) : nullptr, r.retained),
                               st);
        }
        first += pn;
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
void TargetAttention::write_upper_prefill_cache(const void* in, cudaStream_t st) {
    const DeviceGuard guard(device);
    build_window(*this, candidate_layer, plan, in, st);
    append_cache(*this, cache_owner(candidate_layer), in, st);
    upper.upload_packed(device, staging, sz(upper.rows()), st);
    if (!cut_spans.host.empty()) {
        const size_t n = cut_spans.host.size() * sizeof(QuerySpan);
        cut_spans.device.reserve(device, n), cut_spans.view = nullptr;
        uint8_t* h = staging.acquire({device, n});
        std::memcpy(h, cut_spans.host.data(), n);
        copy_h2d(cut_spans.device.data(), n, h, st);
        staging.record(device, st);
    }
    prepare_rotary(upper, st);
}
void TargetAttention::forward_layer(int32_t layer, ForwardIO io, cudaStream_t st, bool ret_flag) {
    const auto& b = queries(layer);
    const auto rows = b.rows();
    if (rows == 0)
        return;
    if (layer < 0 || layer >= target_layers)
        throw std::invalid_argument("Invalid target attention layer");
    const DeviceGuard guard(device);
    const auto& w = layers[layer];
    const auto tiles = proj_tiles(b, plan.rows());
    const auto owner = cache_owner(layer);
    const auto top_k =
        owner < 0 ? 0 : std::min(max_index_topk, b.max_visible[cache_ratio(owner) - 1]);
    const bool retained = ret_flag;
    const bool write_win = layer != candidate_layer || upper.rows() == 0;
    const bool ret_pair =
        rows >= retained_projection_pair_min_rows && rows <= retained_projection_pair_max_rows;
    const bool prequant_pair = io.prequant && write_win && !tiles.compact && rows >= 24 &&
                               rows <= kTile && w.query_a.format == WeightFormat::mxfp8 &&
                               w.window_kv.format == WeightFormat::mxfp8 &&
                               wide_projection.prepared();
    const bool joined =
        prequant_pair ||
        (write_win && !tiles.compact && (rows <= compact_projection_pair_rows || ret_pair) &&
         (rows >= kMinP || plan.rows() < kMinP) && w.query_a.format == WeightFormat::mxfp8 &&
         w.window_kv.format == WeightFormat::mxfp8);
    if (retained && (rows > retained_workspace_rows || top_k > max_index_topk))
        throw std::logic_error("Invalid retained target attention decode plan or workspace");
    if (write_win) {
        build_window(*this, layer, b, io.input, st, joined ? work.query_a.bytes() : nullptr,
                     joined ? prequant_pair : io.prequant);
        if (owner >= 0 && layer == kv_owner_layers[owner])
            append_cache(*this, owner, io.input, st);
    }
    run_layer_tiles(*this, {{layer, owner, top_k}, io, tiles, rows, joined, retained}, st);
}
}
