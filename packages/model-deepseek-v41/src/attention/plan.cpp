#include "sglang/model_deepseek_v41/attention.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numbers>
#include <ranges>
#include <stdexcept>
#include <string>
#include <utility>
namespace sglang::deepseek_v41 {
namespace {
using sz = size_t;
using i32 = int32_t;
constexpr i32 ret_ptok = 256, awin = attention_window, atile = attention_tile_rows,
              pmin = attention_projection_prefill_rows, pwide = attention_projection_wide_rows;
template <class T, class U> constexpr T as(U x) noexcept {
    return static_cast<T>(x);
}
constexpr i32 upper_begin(const AttentionLane& l) noexcept {
    const auto b = l.end - awin;
    return !l.allow_upper_trim || !l.prefill || l.earliest_commit != l.end || b <= l.begin ? l.begin
                                                                                           : b;
}
AttentionWeights load_attention(const RankWeights& rank, i32 layer) {
    const auto p = "layers." + std::to_string(layer) + ".attn.";
    const auto w = [&](const char* n) { return rank.at(p + n); };
    const auto* fused = rank.find(p + "wkv_qa.weight");
    AttentionWeights r{
        w("wq_a.weight"),
        w("wq_b.weight"),
        w("wkv.weight"),
        fused != nullptr ? *fused : Matrix{},
        w("wo_a.weight"),
        w("wo_b.weight"),
        {},
        {},
        {},
        {},
        {},
        w("q_norm.weight").data,
        w("kv_norm.weight").data,
        nullptr,
        nullptr,
        as<const float*>(w("attn_sink").data),
    };
    if (const auto o = cache_owner(layer); o >= 0 && layer == kv_owner_layers[o]) {
        r.compressor = w("compressor.wkv.weight"), r.index_key = w("indexer.wk.weight"),
        r.compressor_norm = w("compressor.norm.weight").data,
        r.index_norm = w("indexer.k_norm.weight").data;
        if (cache_ratio(o) == 2)
            r.gate = w("compressor.wgate.weight");
    }
    if (indexes_at(layer))
        r.index_query = w("indexer.wq_b.weight"),
        r.index_weights = w("indexer.weights_proj.weight");
    return r;
}
std::array<float, rotary_width> rotary_frequencies() {
    constexpr double comp = 160000.0;
    const auto corr = [](double rot) {
        return rotary_width * std::log(65536.0 / (rot * 2.0 * std::numbers::pi)) /
               (2.0 * std::log(comp));
    };
    const auto lo = as<float>(std::max(0.0, std::floor(corr(32.0))));
    const auto hi = as<float>(std::min(as<double>(rotary_width - 1), std::ceil(corr(1.0))));
    std::array<float, rotary_width> res{};
    for (i32 p = 0; p < rotary_width / 2; ++p) {
        const auto e = as<float>(p * 2) / rotary_width;
        const float f = 1.0F / std::pow(as<float>(comp), e);
        const float r = std::clamp((as<float>(p) - lo) / (hi - lo), 0.0F, 1.0F);
        res[p] = 1.0F / std::pow(10000.0F, e),
        res[p + (rotary_width / 2)] = ((f / 16.0F) * r) + (f * (1.0F - r));
    }
    return res;
}
sz tile_scratch_bytes(const TargetAttention& s) noexcept {
    const auto rows = s.graph_workspace ? atile : std::min(s.plan.rows(), atile);
    if (rows == 0)
        return 0;
    const auto leg =
        s.plan.sparse_prefill_runs.empty()
            ? rows
            : std::min(rows, std::max(s.plan.legacy_sparse_rows, s.upper.legacy_sparse_rows));
    const auto vis = s.plan.max_visible[0];
    return std::max({
        index_workspace(rows, vis, false),
        index_workspace(rows, vis, true),
        sparse_attention_workspace(leg, std::min(max_index_topk, vis)),
        sparse_attention_workspace(rows, 0),
        s.retained_workspace_rows > 0
            ? retained_sparse_workspace(std::min(rows, s.retained_workspace_rows))
            : sz{0},
    });
}
sz plan_bytes(const AttentionPlan& p) noexcept {
    auto b = p.packed_dev.size() + p.commit_dev.size() + p.positions.device.size() +
             p.pages.device.size() + p.pairs.device.size() + p.window_sources.device.size() +
             p.tail_sources.device.size() + p.window_commit_sources.device.size() +
             p.window_commit_slots.device.size() + p.tail_commit_sources.device.size() +
             p.tail_commit_slots.device.size();
    for (sz i = 0; i < 2; ++i)
        b += p.spans[i].device.size() + p.emissions[i].slots.device.size() +
             p.emissions[i].positions.device.size();
    return b;
}
constexpr sz align16(sz n) noexcept {
    return (n + 15U) & ~sz{15};
}
struct PackedLayout {
    sz pos, win, tail, sp0, sp1, e0s, e0p, e1s, e1p, pair, pages;
};
PackedLayout packed_layout(sz cap) noexcept {
    PackedLayout l{};
    sz off = 0;
    const auto next = [&](sz bytes) {
        const sz r = off;
        off += align16(bytes);
        return r;
    };
    l.pos = next(cap * sizeof(i32));
    l.win = next(cap * sizeof(i32));
    l.tail = next(cap * sizeof(i32));
    l.sp0 = next(cap * sizeof(QuerySpan));
    l.sp1 = next(cap * sizeof(QuerySpan));
    l.e0s = next(cap * sizeof(int64_t));
    l.e0p = next(cap * sizeof(i32));
    l.e1s = next(cap * sizeof(int64_t));
    l.e1p = next(cap * sizeof(i32));
    l.pair = next(cap * sizeof(PairEmission));
    l.pages = off;
    return l;
}
sz work_bytes(const AttentionWorkspace& w) noexcept {
    auto b = w.window.size() + w.staged_window.size() + w.query_a.size() + w.query_b.size() +
             w.projection_packed.size() + w.projection_scales.size() + w.attended.size() +
             w.output_a.size() + w.latent.size() + w.compressor_values.size() +
             w.pair_gates.size() + w.index_vectors.size() + w.index_queries.size() +
             w.index_weights.size() + w.selected.size() + w.candidates.size() +
             w.rotary_rows[0].size() + w.rotary_rows[1].size() + w.attended_scales.size() +
             w.output_a_scales.size();
    for (sz i = 0; i < w.tails.size(); ++i)
        b += w.tails[i].size() + w.tail_gates[i].size();
    return b;
}
void reset_plan(AttentionPlan& p) {
    p.lanes.clear(), p.fresh.clear(), p.candidate_ranges.clear(), p.sparse_prefill_runs.clear(),
        p.fused_prefill_runs.clear(), p.retained_rows.clear(), p.media_copies.clear(),
        p.positions.host.clear(), p.pages.host.clear(), p.pairs.host.clear(),
        p.window_sources.host.clear(), p.tail_sources.host.clear();
    for (sz i = 0; i < 2; ++i)
        p.spans[i].host.clear(), p.emissions[i].slots.host.clear(),
            p.emissions[i].positions.host.clear();
    p.max_visible = {}, p.fresh_rows = p.legacy_sparse_rows = 0, p.candidate_elements = 0;
}
void pad_decode_plan(AttentionPlan& p, i32 rows) {
    const auto cap = as<sz>(rows);
    p.positions.host.resize(cap), p.window_sources.host.resize(cap, -1),
        p.tail_sources.host.resize(cap, -1), p.pairs.host.resize(cap, {0, -1}),
        p.fresh = {{0, 0, rows}}, p.fresh_rows = rows,
        p.candidate_elements = cap * max_candidate_blocks,
        p.candidate_ranges = {{rows, max_candidate_blocks, p.candidate_elements}};
    for (sz i = 0; i < 2; ++i)
        p.max_visible[i] = max_positions / (as<i32>(i) + 1), p.spans[i].host.resize(cap),
        p.emissions[i].slots.host.resize(cap, -1), p.emissions[i].positions.host.resize(cap);
}
void append_candidates(AttentionPlan& p, const AttentionLane& l) {
    constexpr sz al = 32 / sizeof(i32);
    const auto w =
        std::min(max_candidate_blocks, (l.end + candidate_block_width - 1) / candidate_block_width);
    const bool ext = !p.candidate_ranges.empty() && p.candidate_ranges.back().width == w;
    if (!ext)
        p.candidate_elements = (p.candidate_elements + al - 1) & ~(al - 1);
    p.candidate_elements += as<sz>(l.end - l.begin) * w;
    if (ext)
        p.candidate_ranges.back() = {p.rows(), w, p.candidate_elements};
    else
        p.candidate_ranges.emplace_back(p.rows(), w, p.candidate_elements);
}
void append_rows(AttentionPlan& p, i32 poff, const AttentionLane& l, i32 ratios) {
    const auto base = p.rows();
    const auto ph = l.prefill ? attention_prefill : attention_decode;
    for (const auto& c : l.media_captures)
        if (c.slot >= 0 && c.replay_begin > l.begin && c.replay_begin <= l.end) {
            const auto beg = std::max(0, c.replay_begin - (awin - 1));
            const auto fr = std::max(beg, l.begin);
            p.media_copies.emplace_back(c.slot, l.slot, beg, c.replay_begin, fr,
                                        base + fr - l.begin);
        }
    const int64_t rbase = as<int64_t>(l.slot) * awin;
    for (i32 pos = l.begin; pos < l.end; ++pos) {
        const i32 first = std::max(l.swa_floor, pos + 1 - awin);
        p.positions.host.push_back(pos);
        for (i32 r = 1; r <= ratios; ++r)
            p.spans[r - 1].host.emplace_back(rbase, base, awin, first, pos + 1, l.begin, poff,
                                             (pos + 1) / r, ph);
    }
    for (i32 r = 1; r <= ratios; ++r)
        p.max_visible[r - 1] = std::max(p.max_visible[r - 1], l.end / r);
}
void append_retained(AttentionPlan& up, const AttentionPlan& full,
                     AttentionMetadata<QuerySpan>& cut) {
    if (std::ranges::none_of(
            full.lanes, [](const auto& l) { return upper_begin(l.request) != l.request.begin; }))
        return;
    i32 lrow = 0;
    for (const auto& lower : full.lanes) {
        const auto& orig = lower.request;
        const auto first = full.spans[0].host.begin();
        const auto suf = upper_begin(orig);
        const auto poff = first[lrow].page_offset;
        const auto lbase = up.rows();
        const auto emit = [&](const AttentionLane& sp) {
            append_rows(up, poff, sp, 1);
            const auto b = lrow + sp.begin - orig.begin;
            const auto e = lrow + sp.end - orig.begin;
            cut.host.insert(cut.host.end(), first + b, first + e);
            for (i32 r = b; r < e; ++r)
                up.retained_rows.push_back(r);
        };
        auto lane = orig;
        const auto p_end = std::min(orig.prefix_hit, suf);
        if (suf != orig.begin && p_end > orig.begin)
            lane.end = p_end, emit(lane);
        lane = orig, lane.begin = suf;
        if (suf != orig.begin)
            lane.swa_floor = suf;
        const auto sbase = up.rows();
        emit(lane);
        for (i32 pos = lower.window_first; pos < orig.end; ++pos)
            up.window_sources.host.push_back(sbase + pos - suf);
        lane.begin = lane.end - (up.rows() - lbase), append_candidates(up, lane);
        lrow += orig.end - orig.begin;
    }
}
void plan_sparse_prefill(AttentionPlan& p) {
    const auto& es = p.spans[0].host;
    for (i32 beg = 0; beg < p.rows();) {
        const auto ph = es[beg].attention_phase;
        const auto it = std::find_if(es.begin() + beg + 1, es.end(),
                                     [ph](const auto& s) { return s.attention_phase != ph; });
        const auto end = as<i32>(it - es.begin());
        const bool wide = ph == attention_prefill;
        p.sparse_prefill_runs.emplace_back(end, wide);
        if (!wide)
            p.legacy_sparse_rows = std::max(p.legacy_sparse_rows, end - beg);
        beg = end;
    }
}
struct FusedPlanCap {
    sz live;
    i32 slim;
    bool bank_ok;
};
void plan_fused_ratio(const TargetAttention& s, FusedPrefillRun& run, int r, FusedPlanCap cap) {
    constexpr auto rb = as<sz>(head_width) * bf16_bytes;
    constexpr i32 kSmallBankCap = 65536;
    const auto& a = s.plan.spans[r].host[run.begin];
    const auto& b = s.plan.spans[r].host[run.end - 1];
    const auto tot = b.global_visible + b.swa_end - a.swa_first;
    const auto bytes = as<sz>(tot) * rb;
    const auto ratio_cap = as<sz>(r == 0 ? 1024 : 512) * as<sz>(run.end - run.begin);
    const bool large_ok = tot <= kSmallBankCap || (cap.bank_ok && as<sz>(tot) <= ratio_cap);
    if (large_ok && bytes <= s.fused_kv.size())
        run.kv_rows[r] = tot;
    else if (r == 1 && large_ok && tot <= cap.slim && bytes <= s.tile_scratch.size())
        if (const auto st = (s.tile_scratch.size() - bytes) & ~sz{255}; st >= cap.live && st != 0)
            run.scratch_offset = st, run.kv_rows[r] = tot;
    if (run.kv_rows[r] == 0 && s.compact_prefill_limit != 0 &&
        b.global_visible > max_index_topk + awin)
        run.compact[r] = true;
}
void plan_fused_prefill(TargetAttention& s, FusedPlanCap cap) {
    if (s.plan.lanes.size() > 1 && cap.slim == 0)
        return;
    i32 pre_lanes = 0;
    for (const auto& lane : s.plan.lanes)
        if (lane.request.prefill &&
            lane.request.end - std::max(lane.request.begin, lane.request.prefix_hit) >= awin)
            ++pre_lanes;
    i32 off = 0;
    for (const auto& lane : s.plan.lanes) {
        const auto& req = lane.request;
        const auto end = off + req.end - req.begin;
        FusedPrefillRun run{off, end, {}, 0, {}};
        off = end;
        if (!req.prefill || req.end - std::max(req.begin, req.prefix_hit) < awin)
            continue;
        cap.bank_ok = pre_lanes <= 1 || (end - run.begin) >= 256;
        for (int r = 0; r < 2; ++r)
            plan_fused_ratio(s, run, r, cap);
        if (run.kv_rows[0] != 0 || run.kv_rows[1] != 0 || run.compact[0] || run.compact[1])
            s.plan.fused_prefill_runs.push_back(run);
    }
}
void plan_compact_prefill(AttentionPlan& up, const AttentionPlan& full) {
    if (up.retained_rows.empty())
        return;
    auto first = up.retained_rows.begin();
    for (const auto& run : full.fused_prefill_runs) {
        if (!run.compact[0])
            continue;
        first = std::ranges::lower_bound(first, up.retained_rows.end(), run.begin);
        const auto last = std::ranges::lower_bound(first, up.retained_rows.end(), run.end);
        if (first != last)
            up.fused_prefill_runs.emplace_back(
                as<i32>(first - up.retained_rows.begin()), as<i32>(last - up.retained_rows.begin()),
                std::array<i32, 2>{}, sz{0}, std::array<bool, 2>{true, false});
        first = last;
    }
}
void reserve_attention_buffers(TargetAttention& s) {
    const auto rows = as<sz>(s.plan.rows());
    const auto tile = std::min(rows, as<sz>(atile));
    const auto pt = std::min(rows, as<sz>(attention_projection_tile_rows(s.plan.rows())));
    const auto fr = as<sz>(s.plan.fresh_rows);
    const auto pr = s.plan.pairs.host.empty() && s.plan.tail_sources.host.empty() ? 0 : fr;
    const auto tb = s.plan.tail_sources.host.size() * head_width * 4;
    const auto ot = std::min(rows, as<sz>(s.output_projection_tile_rows(s.plan.rows(), 0)));
    const bool wide_on = s.wide_projection.enabled(s.plan.rows());
    const auto pp = wide_on ? std::min(pt, as<sz>(wide_projection_min_rows)) : pt;
    const auto oa = wide_on ? std::min(ot, as<sz>(wide_projection_min_rows)) : ot;
    const auto aw = as<sz>(s.local_heads) * head_width;
    const auto ow = as<sz>(s.local_groups) * output_rank;
    auto& w = s.work;
    const auto res = [&](DeviceBuffer& b, sz n) { b.reserve(s.device, n); };
    res(w.window, rows * swa_row_bytes);
    res(w.staged_window, s.plan.window_sources.host.size() * target_layers * swa_row_bytes);
    res(w.query_a, pt * query_rank * bf16_bytes);
    res(w.query_b, (wide_on ? pt : tile) * aw * bf16_bytes);
    res(w.projection_packed, pp * hidden_width), res(w.projection_scales, pp * (hidden_width / 32));
    res(w.attended, std::max(rows * head_width * bf16_bytes, ot * aw));
    res(w.attended_scales, ot * (aw / 32)), res(w.output_a, oa * ow);
    res(w.output_a_scales, oa * (ow / 32)), res(w.rotary_rows[0], rows * rotary_width * 4);
    res(w.rotary_rows[1], rows * rotary_width * 4), res(w.latent, fr * head_width * bf16_bytes);
    res(w.compressor_values, fr * head_width * 4), res(w.pair_gates, pr * head_width * 4);
    res(w.index_vectors, std::max(fr, tile * index_heads) * index_width * bf16_bytes);
    res(w.index_queries, tile * index_heads * index_row_bytes);
    res(w.index_weights, tile * index_heads * bf16_bytes);
    res(s.tile_scratch, std::max(tile_scratch_bytes(s), s.fast_prefill_tile_bytes));
    res(w.selected, rows * as<sz>(std::min(s.plan.max_visible[0], max_index_topk)) * 4);
    res(w.candidates, s.queries(candidate_layer).candidate_elements * 4);
    for (sz o = 0; o + 1 < s.owners.size(); ++o)
        res(w.tails[o], tb), res(w.tail_gates[o], tb);
}
void append_fresh_emissions(TargetAttention& s, const AttentionLane& l, i32 base) {
    const auto first = std::max(l.begin, l.prefix_hit);
    if (first >= l.end)
        return;
    const auto in_row = base + first - l.begin;
    const auto cnt = l.end - first;
    if (!s.plan.fresh.empty() &&
        s.plan.fresh.back().input_row + s.plan.fresh.back().count == in_row)
        s.plan.fresh.back().count += cnt;
    else
        s.plan.fresh.emplace_back(in_row, s.plan.fresh_rows, cnt);
    for (i32 pos = first; pos < l.end; ++pos) {
        const auto pg = as<int64_t>(l.pages[pos / s.page_tokens]);
        const i32 off = pos % s.page_tokens;
        s.plan.emissions[0].slots.host.push_back((pg * s.page_tokens) + off),
            s.plan.emissions[0].positions.host.push_back(pos);
        if (pos % 2 != 0) {
            const auto right = s.plan.fresh_rows + pos - first;
            s.plan.pairs.host.emplace_back(pos == first ? -l.slot - 1 : right - 1, right),
                s.plan.emissions[1].slots.host.push_back((pg * (s.page_tokens / 2)) + (off / 2)),
                s.plan.emissions[1].positions.host.push_back(pos - 1);
        }
    }
    s.plan.fresh_rows += cnt;
}
void append_lane(TargetAttention& s, AttentionLane l) {
    const bool bad = l.prefix_hit != 0 ? l.swa_floor > l.prefix_hit : l.swa_floor != 0;
    if (l.slot < 0 || as<sz>(l.slot) >= s.cursors.size() || l.swa_floor < 0 ||
        l.begin < l.swa_floor || l.end <= l.begin || l.end > max_positions || l.prefix_hit < 0 ||
        l.prefix_hit % s.page_tokens != 0 || bad || l.earliest_commit < l.begin ||
        l.earliest_commit > l.end)
        throw std::invalid_argument("Invalid target attention lane");
    const auto& cur = s.cursors[l.slot];
    if (l.begin != l.swa_floor &&
        (l.begin != cur.end || l.swa_floor != cur.floor || l.prefix_hit != cur.prefix_hit))
        throw std::invalid_argument("Noncontiguous target attention lane");
    if (std::ranges::any_of(s.plan.lanes, [&](const auto& c) { return c.request.slot == l.slot; }))
        throw std::invalid_argument("Repeated target attention lane");
    const i32 pcnt = ((l.end - 1) / s.page_tokens) + 1;
    if (l.pages.size() < as<sz>(pcnt))
        throw std::invalid_argument("Missing target attention cache page");
    const auto pages = l.pages.first(pcnt);
    if (std::ranges::any_of(pages, [&](i32 p) { return p < 0 || p >= s.page_capacity; }))
        throw std::invalid_argument("Invalid target attention cache page");
    const auto base = s.plan.rows();
    const auto poff = as<i32>(s.plan.pages.host.size());
    s.plan.pages.host.insert(s.plan.pages.host.end(), pages.begin(), pages.end());
    append_rows(s.plan, poff, l, 2), append_candidates(s.plan, l),
        append_fresh_emissions(s, l, base);
    const auto wf = std::max(l.begin, l.earliest_commit - awin);
    const auto ts = std::max({l.begin, l.prefix_hit, l.earliest_commit - 1});
    const auto tf = ts + (ts % 2);
    l.pages = {};
    s.plan.lanes.emplace_back(l, wf, as<i32>(s.plan.window_sources.host.size()), tf,
                              as<i32>(s.plan.tail_sources.host.size()));
    for (i32 pos = wf; pos < l.end; ++pos)
        s.plan.window_sources.host.push_back(base + pos - l.begin);
    for (i32 pos = tf; pos < l.end; pos += 2)
        s.plan.tail_sources.host.push_back(s.plan.fresh_rows - (l.end - pos));
}
}
template <typename T> const T* AttentionMetadata<T>::data() const noexcept {
    return view != nullptr ? view : as<const T*>(device.data());
}
template <typename T> void AttentionMetadata<T>::upload(int dev, cudaStream_t stream) {
    view = nullptr;
    if (host.empty())
        return;
    const sz n = host.size() * sizeof(T);
    device.reserve(dev, n), copy_h2d(device.data(), n, host.data(), stream);
}
template struct AttentionMetadata<i32>;
template struct AttentionMetadata<int64_t>;
template struct AttentionMetadata<QuerySpan>;
template struct AttentionMetadata<PairEmission>;
i32 cache_owner(i32 layer) {
    return as<i32>(std::upper_bound(kv_owner_layers.begin(), kv_owner_layers.end(), layer) -
                   kv_owner_layers.begin()) -
           1;
}
i32 cache_ratio(i32 owner) {
    return owner == as<i32>(kv_owner_layers.size()) - 1 ? 1 : 2;
}
bool indexes_at(i32 layer) {
    return std::ranges::find(kv_owner_layers, layer) != kv_owner_layers.end() ||
           (layer > candidate_layer && layer % 4 == 0);
}
i32 attention_projection_tile_rows(i32 rows) noexcept {
    return rows >= pmin ? pwide : atile;
}
bool decode_graph_eligible(std::span<const AttentionLane> lanes, i32 rows) noexcept {
    if (rows <= 0 || rows > 384)
        return false;
    auto rem = rows;
    for (const auto& l : lanes) {
        const int64_t n = as<int64_t>(l.end) - l.begin;
        if (l.prefill || l.begin < l.prefix_hit || n <= 0 || n > 6 || n > rem)
            return false;
        rem -= as<i32>(n);
    }
    return true;
}
i32 AttentionPlan::rows() const noexcept {
    return as<i32>(positions.host.size());
}
i32 AttentionPlan::retained_row(i32 row) const {
    if (retained_rows.empty())
        return row;
    const auto it = std::ranges::lower_bound(retained_rows, row);
    if (it == retained_rows.end() || *it != row)
        throw std::logic_error("Selected an elided DeepSeek prefill row");
    return as<i32>(it - retained_rows.begin());
}
void AttentionPlan::upload(int dev, cudaStream_t stream) {
    for (auto* m : {&positions, &pages, &window_sources, &tail_sources})
        m->upload(dev, stream);
    for (sz i = 0; i < 2; ++i)
        spans[i].upload(dev, stream), emissions[i].slots.upload(dev, stream),
            emissions[i].positions.upload(dev, stream);
    pairs.upload(dev, stream);
}
void AttentionPlan::upload_packed(int dev, PinnedStaging& stage, sz row_cap, cudaStream_t stream) {
    const sz cap = std::max({
        packed_row_cap,
        row_cap,
        positions.host.size(),
        window_sources.host.size(),
        tail_sources.host.size(),
        spans[0].host.size(),
        spans[1].host.size(),
        emissions[0].slots.host.size(),
        emissions[1].slots.host.size(),
        pairs.host.size(),
    });
    packed_row_cap = cap;
    const auto l = packed_layout(cap);
    const sz pbytes = pages.host.size() * sizeof(i32);
    const sz total = l.pages + pbytes;
    if (total == 0)
        return;
    packed_dev.reserve(dev, total);
    uint8_t* h = stage.acquire({dev, total});
    uint8_t* d = packed_dev.bytes();
    const auto bind = [&](auto& m, sz off) {
        using E = std::decay_t<decltype(m.host)>::value_type;
        m.view = reinterpret_cast<const E*>(d + off);
        if (!m.host.empty())
            std::memcpy(h + off, m.host.data(), m.host.size() * sizeof(E));
    };
    bind(positions, l.pos);
    bind(window_sources, l.win);
    bind(tail_sources, l.tail);
    bind(spans[0], l.sp0);
    bind(spans[1], l.sp1);
    bind(emissions[0].slots, l.e0s);
    bind(emissions[0].positions, l.e0p);
    bind(emissions[1].slots, l.e1s);
    bind(emissions[1].positions, l.e1p);
    bind(pairs, l.pair);
    bind(pages, l.pages);
    copy_h2d(d, total, h, stream);
    stage.record(dev, stream);
}
TargetAttention::TargetAttention(const RankWeights& w, i32 slots, i32 ptoks, i32 pcap, i32 tp_size)
    : device(w.device()), page_tokens(ptoks), page_capacity(pcap),
      local_heads(query_heads / tp_size), local_groups(output_groups / tp_size),
      wide_projection({device, output_groups / tp_size}) {
    if (slots <= 0 || ptoks <= 0 || ptoks % 2 != 0 || pcap <= 0 ||
        (tp_size != 1 && tp_size != 2 && tp_size != 4))
        throw std::invalid_argument("Invalid target attention cache geometry");
    const DeviceGuard guard(device);
    cudaDeviceProp props{};
    check_cuda(cudaGetDeviceProperties(&props, device));
    banked_prefill = props.major == 10 && props.minor == 0 && props.multiProcessorCount == 148,
    retained_decode = banked_prefill && ptoks == ret_ptok, cursors.resize(slots);
    for (i32 l = 0; l < target_layers; ++l)
        layers[l] = load_attention(w, l),
        wide_weights[l] = {
            layers[l].query_a,  layers[l].query_b,  layers[l].window_kv,   layers[l].wkv_qa,
            layers[l].output_a, layers[l].output_b, layers[l].index_query,
        };
    for (sz o = 0; o < owners.size(); ++o) {
        const auto ratio = cache_ratio(as<i32>(o));
        owners[o].page_rows = ptoks / ratio;
        if (ratio == 2) {
            const auto bytes = cursors.size() * head_width * 4;
            owners[o].saved.reserve(device, bytes), owners[o].saved_gates.reserve(device, bytes);
        }
    }
    allocate_pages(pcap);
    ring.reserve(device, cursors.size() * target_layers * awin * swa_row_bytes);
    media_roots.reserve(device, sz{SGLANG_MODEL_DEP_MEDIA_ROOTS_V2} * target_layers * (awin - 1) *
                                    swa_row_bytes);
    const auto coeffs = rotary_frequencies();
    rope_frequencies.reserve(device, sizeof(coeffs));
    check_cuda(
        cudaMemcpy(rope_frequencies.data(), coeffs.data(), sizeof(coeffs), cudaMemcpyHostToDevice));
}
void TargetAttention::allocate_pages(i32 cap) {
    const DeviceGuard guard(device);
    if (cap < page_capacity)
        for (auto& c : owners)
            c.global = {}, c.keys = {};
    for (auto& c : owners) {
        const auto rows = as<sz>(cap) * c.page_rows;
        c.global.reserve(device, rows * global_row_bytes),
            c.keys.reserve(device, rows * index_row_bytes);
    }
    page_capacity = cap;
}
void TargetAttention::restore_media_root(i32 lane, SglangModelDepMediaCaptureV2 root, i32 hit,
                                         cudaStream_t stream) {
    const auto rep = root.replay_begin;
    const auto first = std::max(0, rep - (awin - 1));
    if (lane < 0 || as<sz>(lane) >= cursors.size() || root.slot < 0 ||
        root.slot >= SGLANG_MODEL_DEP_MEDIA_ROOTS_V2 || rep <= 0 || hit < 0 || hit > rep)
        throw std::invalid_argument("Invalid media prefix sliding window restore");
    const DeviceGuard guard(device);
    for (i32 l = 0; l < target_layers; ++l) {
        auto* dst = ring_at(l) + (as<sz>(lane) * awin * swa_row_bytes);
        const auto* saved = media_root_at(root.slot, l);
        for (auto p = first; p < rep;) {
            const auto off = p % awin;
            const auto n = std::min(rep - p, awin - off);
            copy_d2d(dst + (as<sz>(off) * swa_row_bytes), as<sz>(n) * swa_row_bytes,
                     saved + (as<sz>(p - first) * swa_row_bytes), stream),
                p += n;
        }
    }
    cursors[lane] = {rep, first, hit};
}
void TargetAttention::reserve_workspace(i32 rows, cudaStream_t stream) {
    const DeviceGuard guard(device);
    const auto cap = as<sz>(rows);
    const auto lanes = cursors.size();
    const auto pages = (as<sz>(max_positions - 1) / page_tokens) + 1;
    const auto wins = std::min(cap, lanes * awin);
    const auto tails = std::min(cap, lanes * 4);
    pad_decode_plan(plan, rows), plan.legacy_sparse_rows = rows,
                                 plan.window_sources.host.resize(wins),
                                 plan.tail_sources.host.resize(tails);
    if (banked_prefill && rows >= pmin)
        fused_kv.reserve(device, as<sz>(fused_sparse_prefill_kv_limit) * head_width * bf16_bytes),
            fast_prefill_tile_bytes = fast_sparse_prefill_workspace(pwide);
    reserve_attention_buffers(*this), reset_plan(plan);
    const auto l = packed_layout(cap);
    const sz packed_bytes = l.pages + (lanes * pages * 4);
    plan.packed_row_cap = cap;
    plan.packed_dev.reserve(device, packed_bytes);
    staging.reserve({device, packed_bytes});
    plan.commit_dev.reserve(device, align16(wins * 4) + align16(wins * 8) + align16(lanes * 4) +
                                        align16(lanes * 8));
    upper.packed_row_cap = cap;
    upper.packed_dev.reserve(device, l.pages);
    cut_spans.device.reserve(device, cap * sizeof(QuerySpan));
    if (wide_projection.enabled(rows))
        wide_projection.reserve(), wide_projection.prepare(wide_weights, stream);
}
void TargetAttention::reserve_retained_decode(i32 graph_rows) {
    const sz bytes =
        supports_retained_decode(graph_rows) ? retained_sparse_workspace(graph_rows) : sz{0};
    if (bytes != 0)
        tile_scratch.reserve(device, bytes),
            retained_workspace_rows = std::max(retained_workspace_rows, graph_rows);
}
void TargetAttention::prepare(std::span<const AttentionLane> lanes, cudaStream_t stream,
                              i32 padded_rows, bool use_graph) {
    const DeviceGuard guard(device);
    if (padded_rows != 0 && !decode_graph_eligible(lanes, padded_rows))
        throw std::invalid_argument("Invalid target attention padded decode batch");
    padded_decode = padded_rows != 0;
    if (graph_workspace != use_graph)
        std::swap(plan, inactive_plan), std::swap(work, inactive_work), graph_workspace = use_graph;
    reset_plan(plan), reset_plan(upper), cut_spans.host.clear(), gathered_prefill_owner = -1,
                                                                 gathered_prefill_run = nullptr;
    for (auto l : lanes)
        l.earliest_commit = l.earliest_commit < 0 ? l.begin : l.earliest_commit,
        append_lane(*this, l);
    append_retained(upper, plan, cut_spans);
    if (padded_decode)
        pad_decode_plan(plan, padded_rows);
    if (graph_workspace) {
        const auto cap = std::max(plan.packed_row_cap, as<sz>(padded_rows));
        plan.packed_row_cap = cap;
        const auto ppl = (as<sz>(max_positions - 1) / page_tokens) + 1;
        const auto l = packed_layout(cap);
        plan.packed_dev.reserve(device, l.pages + (cursors.size() * ppl * 4));
        plan.commit_dev.reserve(device, align16(cap * 4) + align16(cap * 8) + align16(cap * 4) +
                                            align16(cap * 8));
    }
    if (!padded_decode && banked_prefill)
        plan_sparse_prefill(plan), plan_sparse_prefill(upper);
    reserve_attention_buffers(*this), compact_prefill_limit = 0;
    if (!padded_decode && fused_kv.data() != nullptr) {
        const auto sl =
            plan.sparse_prefill_runs.empty() ? 0 : fused_sparse_prefill_shared_kv_limit();
        constexpr auto bb = as<sz>(fused_sparse_prefill_kv_limit) * head_width * bf16_bytes;
        const auto live = std::max(tile_scratch_bytes(*this), fast_prefill_tile_bytes);
        if (fused_kv.size() >= bb) {
            if (const auto cs = compact_sparse_prefill_workspace(compact_prefill_wide_tile);
                cs != 0 && cs <= tile_scratch.size())
                compact_prefill_limit = compact_prefill_wide_tile;
            else if (const auto cs0 =
                         compact_sparse_prefill_workspace(compact_sparse_prefill_tile_limit);
                     cs0 != 0 && cs0 <= tile_scratch.size())
                compact_prefill_limit = compact_sparse_prefill_tile_limit;
        }
        plan_fused_prefill(*this, {live, sl, true}), plan_compact_prefill(upper, plan);
    }
    if (wide_projection.enabled(plan.rows()))
        wide_projection.reserve(), wide_projection.prepare(wide_weights, stream);
    plan.upload_packed(device, staging, as<sz>(padded_decode ? padded_rows : plan.rows()), stream);
    prepare_rotary(plan, stream);
}
void TargetAttention::prepare_rotary(const AttentionPlan& batch, cudaStream_t stream) {
    if (batch.rows() == 0)
        return;
    for (int i = 0; i < 2; ++i)
        check_cuda(attention_rotary_rows(batch.positions.data(), frequencies(i - 1),
                                         as<float*>(work.rotary_rows[i].data()), batch.rows(),
                                         stream));
}
void TargetAttention::commit(std::span<const i32> ends, cudaStream_t stream) {
    const DeviceGuard guard(device);
    if (ends.size() != plan.lanes.size())
        throw std::invalid_argument("Invalid target attention commit size");
    auto& ws = plan.window_commit_sources;
    auto& ts = plan.tail_commit_sources;
    auto& wd = plan.window_commit_slots;
    auto& td = plan.tail_commit_slots;
    ws.host.clear(), wd.host.clear(), ts.host.clear(), td.host.clear();
    for (sz i = 0; i < ends.size(); ++i) {
        const auto& l = plan.lanes[i];
        const auto end = ends[i];
        if (end < l.request.earliest_commit || end > l.request.end)
            throw std::invalid_argument("Invalid target attention commit position");
        const int64_t rbase = as<int64_t>(l.request.slot) * awin;
        for (i32 p = std::max(l.request.begin, end - awin); p < end; ++p)
            ws.host.push_back(l.window_base + p - l.window_first),
                wd.host.push_back(rbase + (p % awin));
        if (end % 2 != 0 && end - 1 >= l.tail_first)
            ts.host.push_back(l.tail_base + ((end - 1 - l.tail_first) / 2)),
                td.host.push_back(l.request.slot);
    }
    const sz o0 = 0;
    const sz o1 = o0 + align16(ws.host.size() * sizeof(i32));
    const sz o2 = o1 + align16(wd.host.size() * sizeof(int64_t));
    const sz o3 = o2 + align16(ts.host.size() * sizeof(i32));
    const sz total = o3 + align16(td.host.size() * sizeof(int64_t));
    if (total != 0) {
        plan.commit_dev.reserve(device, total);
        uint8_t* h = staging.acquire({device, total});
        uint8_t* d = plan.commit_dev.bytes();
        const auto bind = [&](auto& m, sz off) {
            using E = std::decay_t<decltype(m.host)>::value_type;
            m.view = reinterpret_cast<const E*>(d + off);
            if (!m.host.empty())
                std::memcpy(h + off, m.host.data(), m.host.size() * sizeof(E));
        };
        bind(ws, o0), bind(wd, o1), bind(ts, o2), bind(td, o3);
        copy_h2d(d, total, h, stream);
        staging.record(device, stream);
    }
    if (!ws.host.empty())
        check_cuda(
            copy_cache_rows_layers(work.staged_window.data(), ws.data(), wd.data(), ring.data(),
                                   as<i32>(ws.host.size()), swa_row_bytes, target_layers,
                                   as<int64_t>(plan.window_sources.host.size()) * swa_row_bytes,
                                   as<int64_t>(cursors.size()) * awin * swa_row_bytes, stream));
    if (!ts.host.empty()) {
        const auto n = as<i32>(ts.host.size());
        for (sz o = 0; o + 1 < owners.size(); ++o)
            check_cuda(copy_cache_rows(work.tails[o].data(), ts.data(), td.data(),
                                       owners[o].saved.data(), n, head_width * 4, stream)),
                check_cuda(copy_cache_rows(work.tail_gates[o].data(), ts.data(), td.data(),
                                           owners[o].saved_gates.data(), n, head_width * 4,
                                           stream));
    }
    for (sz i = 0; i < ends.size(); ++i)
        cursors[plan.lanes[i].request.slot] = {
            ends[i],
            plan.lanes[i].request.swa_floor,
            plan.lanes[i].request.prefix_hit,
        };
}
i32 TargetAttention::output_projection_tile_rows(i32 rows, i32 row) const noexcept {
    if (rows >= wide_projection_threshold)
        return wide_projection_tile;
    if (rows < wide_projection_tile || !wide_projection.prepared())
        return atile;
    return rows - (row - (row % wide_projection_tile)) >= wide_projection_min_rows
               ? wide_projection_tile
               : atile;
}
uint8_t* TargetAttention::ring_at(i32 layer) const noexcept {
    return ring.bytes() + (as<sz>(layer) * cursors.size() * awin * swa_row_bytes);
}
uint8_t* TargetAttention::staged_window_at(i32 layer) const noexcept {
    return work.staged_window.bytes() +
           (as<sz>(layer) * plan.window_sources.host.size() * swa_row_bytes);
}
uint8_t* TargetAttention::media_root_at(i32 slot, i32 layer) const noexcept {
    return media_roots.bytes() +
           (((as<sz>(slot) * target_layers) + as<sz>(layer)) * (awin - 1) * swa_row_bytes);
}
const float* TargetAttention::frequencies(i32 owner) const noexcept {
    return as<const float*>(rope_frequencies.data()) + (owner >= 0 ? rotary_width / 2 : 0);
}
sz TargetAttention::index_page_bytes() const noexcept {
    sz pages = 0;
    for (const auto& o : owners)
        pages += o.global.size() + o.keys.size();
    return pages;
}
sz TargetAttention::device_bytes() const noexcept {
    auto b = ring.size() + tile_scratch.size() + fused_kv.size() + rope_frequencies.size() +
             work_bytes(work) + work_bytes(inactive_work) + plan_bytes(plan) +
             plan_bytes(inactive_plan) + plan_bytes(upper) + cut_spans.device.size() +
             wide_projection.device_bytes() + media_roots.size();
    for (const auto& o : owners)
        b += o.global.size() + o.keys.size() + o.saved.size() + o.saved_gates.size();
    return b;
}
uint64_t TargetAttention::graph_generation() const noexcept {
    return tile_scratch.size() + plan_bytes(graph_workspace ? plan : inactive_plan) +
           work_bytes(graph_workspace ? work : inactive_work);
}
bool TargetAttention::supports_retained_decode(i32 rows) const noexcept {
    return retained_decode && page_capacity > 0 &&
           page_capacity <= std::numeric_limits<i32>::max() / ret_ptok && rows > 0 && rows <= 384 &&
           cursors.size() <= 64;
}
bool TargetAttention::can_replay_retained_decode(
    i32 rows, sz active_rows, std::span<const AttentionLane> lanes) const noexcept {
    return active_rows != 0 && std::cmp_less_equal(active_rows, rows) &&
           supports_retained_decode(rows) && std::ranges::all_of(lanes, [](const auto& l) {
               return !l.prefill && l.end - l.begin >= 1 && l.end - l.begin <= 6 && l.begin > 0 &&
                      l.begin >= l.prefix_hit;
           });
}
}
