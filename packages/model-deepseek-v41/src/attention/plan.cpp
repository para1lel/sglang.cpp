#include "sglang/model_deepseek_v41/attention.h"
#include "sglang/ops/detail/internal.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <ranges>
#include <stdexcept>
#include <string>
#include <utility>
namespace sglang::deepseek_v41 {
namespace {
constexpr std::array retained_decode_widths{6, 12, 48, 64, 72, 96};
constexpr int32_t retained_page_tokens = 256;
template <class T, class U> constexpr T as(U x) noexcept {
    return static_cast<T>(x);
}
constexpr int32_t media_floor(int32_t rep) noexcept {
    return std::max(0, rep - (attention_window - 1));
}
constexpr int32_t upper_begin(const AttentionLane& l) noexcept {
    const auto b = l.end - attention_window;
    return (!l.allow_upper_trim || !l.prefill || l.earliest_commit != l.end ||
            b <= std::max(l.begin, l.prefix_hit))
               ? l.begin
               : b;
}
AttentionWeights load_attention(const RankWeights& rank, int32_t layer) {
    const auto p = "layers." + std::to_string(layer) + ".attn.";
    const auto w = [&](const char* n) { return rank.at(p + n); };
    AttentionWeights r{};
    r.query_a = w("wq_a.weight"), r.query_b = w("wq_b.weight"), r.window_kv = w("wkv.weight");
    r.output_a = w("wo_a.weight"), r.output_b = w("wo_b.weight");
    r.query_norm = w("q_norm.weight").data, r.window_norm = w("kv_norm.weight").data;
    r.sink = as<const float*>(w("attn_sink").data);
    if (const auto o = cache_owner(layer); o >= 0 && layer == kv_owner_layers[o]) {
        r.compressor = w("compressor.wkv.weight");
        r.compressor_norm = w("compressor.norm.weight").data;
        r.index_key = w("indexer.wk.weight");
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
    constexpr float base = 10000.0F;
    constexpr float comp = 160000.0F;
    const auto corr = [](double rot) {
        return rotary_width * std::log(65536.0 / (rot * 2.0 * std::numbers::pi)) /
               (2.0 * std::log(comp));
    };
    const auto lo = as<float>(std::max(0.0, std::floor(corr(32.0))));
    const auto hi = as<float>(std::min(as<double>(rotary_width - 1), std::ceil(corr(1.0))));
    std::array<float, rotary_width> res{};
    for (int32_t p = 0; p < rotary_width / 2; ++p) {
        const auto e = as<float>(p * 2) / rotary_width;
        res[p] = 1.0F / std::pow(base, e);
        const float f = 1.0F / std::pow(comp, e);
        const float r = std::clamp((as<float>(p) - lo) / (hi - lo), 0.0F, 1.0F);
        res[p + (rotary_width / 2)] = ((f / 16.0F) * r) + (f * (1.0F - r));
    }
    return res;
}
size_t tile_scratch_bytes(const TargetAttention& s) noexcept {
    const auto rows =
        s.graph_workspace ? attention_tile_rows : std::min(s.plan.rows(), attention_tile_rows);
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
    });
}
size_t plan_bytes(const AttentionPlan& p) noexcept {
    auto b = p.positions.device.size() + p.pages.device.size() + p.pairs.device.size() +
             p.window_sources.device.size() + p.tail_sources.device.size() +
             p.window_commit_sources.device.size() + p.window_commit_slots.device.size() +
             p.tail_commit_sources.device.size() + p.tail_commit_slots.device.size();
    for (size_t i = 0; i < 2; ++i)
        b += p.spans[i].device.size() + p.emissions[i].slots.device.size() +
             p.emissions[i].positions.device.size();
    return b;
}
size_t work_bytes(const AttentionWorkspace& w) noexcept {
    auto b = w.window.size() + w.staged_window.size() + w.query_a.size() + w.query_b.size() +
             w.projection_packed.size() + w.projection_scales.size() + w.attended.size() +
             w.output_a.size() + w.latent.size() + w.compressor_values.size() +
             w.pair_gates.size() + w.index_vectors.size() + w.index_queries.size() +
             w.index_weights.size() + w.selected.size() + w.candidates.size() +
             w.rotary_rows[0].size() + w.rotary_rows[1].size() + w.attended_scales.size() +
             w.output_a_scales.size();
    for (size_t i = 0; i < w.tails.size(); ++i)
        b += w.tails[i].size() + w.tail_gates[i].size();
    return b;
}
void reset_plan(AttentionPlan& p) {
    p.lanes.clear(), p.fresh.clear(), p.candidate_ranges.clear(), p.sparse_prefill_runs.clear();
    p.fused_prefill_runs.clear(), p.retained_rows.clear(), p.media_copies.clear();
    p.positions.host.clear(), p.pages.host.clear(), p.pairs.host.clear();
    p.window_sources.host.clear(), p.tail_sources.host.clear();
    for (size_t i = 0; i < 2; ++i)
        p.spans[i].host.clear(), p.emissions[i].slots.host.clear(),
            p.emissions[i].positions.host.clear();
    p.max_visible = {}, p.fresh_rows = p.legacy_sparse_rows = 0, p.candidate_elements = 0;
}
void pad_decode_plan(AttentionPlan& p, int32_t rows) {
    const auto cap = as<size_t>(rows);
    p.positions.host.resize(cap), p.window_sources.host.resize(cap, -1);
    p.tail_sources.host.resize(cap, -1), p.pairs.host.resize(cap, {0, -1});
    p.fresh = {{0, 0, rows}}, p.fresh_rows = rows;
    p.candidate_elements = cap * max_candidate_blocks;
    p.candidate_ranges = {{rows, max_candidate_blocks, p.candidate_elements}};
    for (size_t i = 0; i < 2; ++i)
        p.max_visible[i] = max_positions / (as<int32_t>(i) + 1), p.spans[i].host.resize(cap),
        p.emissions[i].slots.host.resize(cap, -1), p.emissions[i].positions.host.resize(cap);
}
void append_candidates(AttentionPlan& p, const AttentionLane& lane) {
    constexpr size_t align = 32 / sizeof(int32_t);
    const auto w = std::min(max_candidate_blocks,
                            (lane.end + candidate_block_width - 1) / candidate_block_width);
    const bool ext = !p.candidate_ranges.empty() && p.candidate_ranges.back().width == w;
    if (!ext)
        p.candidate_elements = (p.candidate_elements + align - 1) & ~(align - 1);
    p.candidate_elements += as<size_t>(lane.end - lane.begin) * w;
    if (ext)
        p.candidate_ranges.back() = {p.rows(), w, p.candidate_elements};
    else
        p.candidate_ranges.emplace_back(p.rows(), w, p.candidate_elements);
}
void append_rows(AttentionPlan& p, int32_t poff, const AttentionLane& lane, int32_t ratios) {
    const auto base = p.rows();
    for (const auto& c : lane.media_captures) {
        if (c.slot < 0 || c.replay_begin <= lane.begin || c.replay_begin > lane.end)
            continue;
        const auto beg = media_floor(c.replay_begin);
        const auto fr = std::max(beg, lane.begin);
        p.media_copies.emplace_back(c.slot, lane.slot, beg, c.replay_begin, fr,
                                    base + fr - lane.begin);
    }
    const int64_t rbase = as<int64_t>(lane.slot) * attention_window;
    const auto ph =
        lane.prefill ? SGLANG_DEEPSEEK_V41_ATTENTION_PREFILL : SGLANG_DEEPSEEK_V41_ATTENTION_DECODE;
    for (int32_t pos = lane.begin; pos < lane.end; ++pos) {
        const int32_t first = std::max(lane.swa_floor, pos + 1 - attention_window);
        p.positions.host.push_back(pos);
        for (int32_t r = 1; r <= ratios; ++r)
            p.spans[r - 1].host.emplace_back(rbase, base, attention_window, first, pos + 1,
                                             lane.begin, poff, (pos + 1) / r, ph);
    }
    for (int32_t r = 1; r <= ratios; ++r)
        p.max_visible[r - 1] = std::max(p.max_visible[r - 1], lane.end / r);
}
void append_retained(AttentionPlan& up, const AttentionPlan& full,
                     AttentionMetadata<QuerySpan>& cut) {
    if (std::ranges::none_of(
            full.lanes, [](const auto& l) { return upper_begin(l.request) != l.request.begin; }))
        return;
    int32_t lrow = 0;
    for (const auto& lower : full.lanes) {
        const auto& orig = lower.request;
        const auto suf = upper_begin(orig);
        const auto first = full.spans[0].host.begin();
        const auto poff = first[lrow].page_offset;
        const auto emit = [&](const AttentionLane& sp) {
            append_rows(up, poff, sp, 1);
            const auto b = lrow + sp.begin - orig.begin;
            const auto e = lrow + sp.end - orig.begin;
            cut.host.insert(cut.host.end(), first + b, first + e);
            for (int32_t r = b; r < e; ++r)
                up.retained_rows.push_back(r);
        };
        const auto lbase = up.rows();
        auto lane = orig;
        if (suf != orig.begin && orig.prefix_hit > orig.begin)
            lane.end = orig.prefix_hit, emit(lane);
        lane = orig, lane.begin = suf;
        if (suf != orig.begin)
            lane.swa_floor = suf;
        const auto sbase = up.rows();
        emit(lane);
        for (int32_t pos = lower.window_first; pos < orig.end; ++pos)
            up.window_sources.host.push_back(sbase + pos - suf);
        lane.begin = lane.end - (up.rows() - lbase);
        append_candidates(up, lane);
        lrow += orig.end - orig.begin;
    }
}
void plan_sparse_prefill(AttentionPlan& p) {
    const auto& es = p.spans[0].host;
    for (int32_t beg = 0; beg < p.rows();) {
        const auto ph = es[beg].attention_phase;
        const auto it = std::find_if(es.begin() + beg + 1, es.end(),
                                     [ph](const auto& s) { return s.attention_phase != ph; });
        const auto end = as<int32_t>(it - es.begin());
        const bool wide = ph == SGLANG_DEEPSEEK_V41_ATTENTION_PREFILL;
        p.sparse_prefill_runs.emplace_back(end, wide);
        if (!wide)
            p.legacy_sparse_rows = std::max(p.legacy_sparse_rows, end - beg);
        beg = end;
    }
}
struct ScratchBudget {
    size_t live = 0;
    int32_t slim = 0;
};
void plan_fused_ratio(const TargetAttention& s, int r, ScratchBudget budget, FusedPrefillRun& run) {
    constexpr auto rb = as<size_t>(head_width) * bf16_bytes;
    const auto& a = s.plan.spans[r].host[run.begin];
    const auto& b = s.plan.spans[r].host[run.end - 1];
    const auto tot = b.global_visible + b.swa_end - a.swa_first;
    const auto bytes = as<size_t>(tot) * rb;
    if (bytes <= s.fused_kv.size()) {
        run.kv_rows[r] = tot;
    } else if (r == 1 && tot <= budget.slim && bytes <= s.tile_scratch.size()) {
        if (const auto st = (s.tile_scratch.size() - bytes) & ~size_t{255};
            st >= budget.live && st != 0)
            run.scratch_offset = st, run.kv_rows[r] = tot;
    }
    if (run.kv_rows[r] == 0 && s.compact_prefill_ready &&
        b.global_visible > max_index_topk + attention_window)
        run.compact[r] = true;
}
void plan_fused_prefill(TargetAttention& s, size_t live, int32_t slim) {
    const bool sole = s.plan.lanes.size() == 1;
    if (!sole && slim == 0)
        return;
    int32_t off = 0;
    for (const auto& lane : s.plan.lanes) {
        const auto& req = lane.request;
        const auto end = off + req.end - req.begin;
        FusedPrefillRun run{off, end, {}, 0, {}};
        off = end;
        if (!req.prefill ||
            req.end - std::max(req.begin, req.prefix_hit) < attention_projection_prefill_rows)
            continue;
        for (int r = sole ? 0 : 1; r < 2; ++r)
            plan_fused_ratio(s, r, ScratchBudget{live, slim}, run);
        if (run.kv_rows[0] != 0 || run.kv_rows[1] != 0 || run.compact[0] || run.compact[1])
            s.plan.fused_prefill_runs.push_back(run);
    }
}
void plan_compact_prefill(AttentionPlan& up, const AttentionPlan& full) {
    if (up.retained_rows.empty())
        return;
    const auto base = up.retained_rows.begin();
    auto first = base;
    for (const auto& run : full.fused_prefill_runs) {
        if (!run.compact[0])
            continue;
        first = std::ranges::lower_bound(first, up.retained_rows.end(), run.begin);
        const auto last = std::ranges::lower_bound(first, up.retained_rows.end(), run.end);
        if (first != last)
            up.fused_prefill_runs.emplace_back(as<int32_t>(first - base), as<int32_t>(last - base),
                                               std::array<int32_t, 2>{}, size_t{0},
                                               std::array<bool, 2>{true, false});
        first = last;
    }
}
void reserve_attention_buffers(TargetAttention& s) {
    const auto rows = as<size_t>(s.plan.rows());
    const auto tile = std::min(rows, as<size_t>(attention_tile_rows));
    const auto pt = std::min(rows, as<size_t>(attention_projection_tile_rows(s.plan.rows())));
    const auto fr = as<size_t>(s.plan.fresh_rows);
    const auto pr = s.plan.pairs.host.empty() && s.plan.tail_sources.host.empty() ? 0 : fr;
    const auto tb = s.plan.tail_sources.host.size() * head_width * sizeof(float);
    const auto ot = std::min(rows, as<size_t>(s.output_projection_tile_rows(s.plan.rows(), 0)));
    constexpr auto aw = as<size_t>(query_heads) * head_width;
    constexpr auto ow = as<size_t>(output_groups) * output_rank;
    auto& w = s.work;
    const auto res = [&](DeviceBuffer& b, size_t n) { b.reserve(s.device, n); };
    res(w.window, rows * swa_row_bytes);
    res(w.staged_window, s.plan.window_sources.host.size() * target_layers * swa_row_bytes);
    res(w.query_a, pt * query_rank * bf16_bytes);
    res(w.query_b, (s.wide_projection.enabled(s.plan.rows()) ? pt : tile) * aw * bf16_bytes);
    res(w.projection_packed, pt * hidden_width), res(w.projection_scales, pt * (hidden_width / 32));
    res(w.attended, std::max(rows * head_width * bf16_bytes, ot * aw));
    res(w.attended_scales, ot * (aw / 32)), res(w.output_a, ot * ow);
    res(w.output_a_scales, ot * (ow / 32));
    res(w.rotary_rows[0], rows * rotary_width * 4), res(w.rotary_rows[1], rows * rotary_width * 4);
    res(w.latent, fr * head_width * bf16_bytes), res(w.compressor_values, fr * head_width * 4);
    res(w.pair_gates, pr * head_width * 4);
    res(w.index_vectors, std::max(fr, tile * index_heads) * index_width * bf16_bytes);
    res(w.index_queries, tile * index_heads * index_row_bytes);
    res(w.index_weights, tile * index_heads * bf16_bytes);
    res(s.tile_scratch, std::max(tile_scratch_bytes(s), s.fast_prefill_tile_bytes));
    res(w.selected, rows * as<size_t>(std::min(s.plan.max_visible[0], max_index_topk)) * 4);
    res(w.candidates, s.queries(candidate_layer).candidate_elements * 4);
    for (size_t o = 0; o + 1 < s.owners.size(); ++o)
        res(w.tails[o], tb), res(w.tail_gates[o], tb);
}
void append_fresh_emissions(TargetAttention& s, const AttentionLane& lane, int32_t base) {
    const auto first = std::max(lane.begin, lane.prefix_hit);
    if (first >= lane.end)
        return;
    const auto in_row = base + first - lane.begin;
    const auto cnt = lane.end - first;
    if (!s.plan.fresh.empty() &&
        s.plan.fresh.back().input_row + s.plan.fresh.back().count == in_row)
        s.plan.fresh.back().count += cnt;
    else
        s.plan.fresh.emplace_back(in_row, s.plan.fresh_rows, cnt);
    for (int32_t pos = first; pos < lane.end; ++pos) {
        const auto pg = as<int64_t>(lane.pages[pos / s.page_tokens]);
        const int32_t off = pos % s.page_tokens;
        s.plan.emissions[0].slots.host.push_back((pg * s.page_tokens) + off);
        s.plan.emissions[0].positions.host.push_back(pos);
        if (pos % 2 != 0) {
            const auto right = s.plan.fresh_rows + pos - first;
            s.plan.pairs.host.emplace_back(pos == first ? -lane.slot - 1 : right - 1, right);
            s.plan.emissions[1].slots.host.push_back((pg * (s.page_tokens / 2)) + (off / 2));
            s.plan.emissions[1].positions.host.push_back(pos - 1);
        }
    }
    s.plan.fresh_rows += cnt;
}
void append_lane(TargetAttention& s, const AttentionLane& lane) {
    const bool bad = lane.prefix_hit != 0 ? lane.swa_floor > lane.prefix_hit : lane.swa_floor != 0;
    if (lane.slot < 0 || as<size_t>(lane.slot) >= s.cursors.size() || lane.swa_floor < 0 ||
        lane.begin < lane.swa_floor || lane.end <= lane.begin || lane.end > max_positions ||
        lane.prefix_hit < 0 || lane.prefix_hit % s.page_tokens != 0 || bad ||
        lane.earliest_commit < lane.begin || lane.earliest_commit > lane.end)
        throw std::invalid_argument("Invalid target attention lane");
    const auto& cur = s.cursors[lane.slot];
    if (lane.begin != lane.swa_floor &&
        (lane.begin != cur.end || lane.swa_floor != cur.floor || lane.prefix_hit != cur.prefix_hit))
        throw std::invalid_argument("Noncontiguous target attention lane");
    if (std::ranges::any_of(s.plan.lanes,
                            [&](const auto& c) { return c.request.slot == lane.slot; }))
        throw std::invalid_argument("Repeated target attention lane");
    const int32_t pcnt = ((lane.end - 1) / s.page_tokens) + 1;
    if (lane.pages.size() < as<size_t>(pcnt))
        throw std::invalid_argument("Missing target attention cache page");
    const auto pages = lane.pages.first(pcnt);
    if (std::ranges::any_of(pages, [&](int32_t p) { return p < 0 || p >= s.page_capacity; }))
        throw std::invalid_argument("Invalid target attention cache page");
    const auto base = s.plan.rows();
    const auto poff = as<int32_t>(s.plan.pages.host.size());
    s.plan.pages.host.insert(s.plan.pages.host.end(), pages.begin(), pages.end());
    append_rows(s.plan, poff, lane, 2);
    append_candidates(s.plan, lane);
    append_fresh_emissions(s, lane, base);
    const auto wf = std::max(lane.begin, lane.earliest_commit - attention_window);
    const auto ts = std::max({lane.begin, lane.prefix_hit, lane.earliest_commit - 1});
    const auto tf = ts + (ts % 2);
    auto req = lane;
    req.pages = {};
    s.plan.lanes.emplace_back(req, wf, as<int32_t>(s.plan.window_sources.host.size()), tf,
                              as<int32_t>(s.plan.tail_sources.host.size()));
    for (int32_t pos = wf; pos < lane.end; ++pos)
        s.plan.window_sources.host.push_back(base + pos - lane.begin);
    for (int32_t pos = tf; pos < lane.end; pos += 2)
        s.plan.tail_sources.host.push_back(s.plan.fresh_rows - (lane.end - pos));
}
}
template <typename T> const T* AttentionMetadata<T>::data() const noexcept {
    return as<const T*>(device.data());
}
template <typename T> void AttentionMetadata<T>::upload(int dev, cudaStream_t stream) {
    if (host.empty())
        return;
    const size_t n = host.size() * sizeof(T);
    device.reserve(dev, n), copy_h2d(device.data(), n, host.data(), stream);
}
template struct AttentionMetadata<int32_t>;
template struct AttentionMetadata<int64_t>;
template struct AttentionMetadata<QuerySpan>;
template struct AttentionMetadata<PairEmission>;
int32_t cache_owner(int32_t layer) {
    return as<int32_t>(std::upper_bound(kv_owner_layers.begin(), kv_owner_layers.end(), layer) -
                       kv_owner_layers.begin()) -
           1;
}
int32_t cache_ratio(int32_t owner) {
    return owner == as<int32_t>(kv_owner_layers.size()) - 1 ? 1 : 2;
}
bool indexes_at(int32_t layer) {
    return std::ranges::find(kv_owner_layers, layer) != kv_owner_layers.end() ||
           (layer > candidate_layer && layer % 4 == 0);
}
int32_t attention_projection_tile_rows(int32_t rows) noexcept {
    return rows >= attention_projection_prefill_rows ? attention_projection_wide_rows
                                                     : attention_tile_rows;
}
bool decode_graph_eligible(std::span<const AttentionLane> lanes, int32_t rows) noexcept {
    if (rows <= 0 || rows > 144)
        return false;
    auto rem = rows;
    for (const auto& l : lanes) {
        const int64_t n = as<int64_t>(l.end) - l.begin;
        if (l.prefill || l.begin < l.prefix_hit || n <= 0 || n > 6 || n > rem)
            return false;
        rem -= as<int32_t>(n);
    }
    return true;
}
int32_t AttentionPlan::rows() const noexcept {
    return as<int32_t>(positions.host.size());
}
int32_t AttentionPlan::retained_row(int32_t row) const {
    if (retained_rows.empty())
        return row;
    const auto it = std::ranges::lower_bound(retained_rows, row);
    if (it == retained_rows.end() || *it != row)
        throw std::logic_error("Selected an elided DeepSeek prefill row");
    return as<int32_t>(it - retained_rows.begin());
}
void AttentionPlan::upload(int dev, cudaStream_t stream) {
    for (auto* m : {&positions, &pages, &window_sources, &tail_sources})
        m->upload(dev, stream);
    for (size_t i = 0; i < 2; ++i)
        spans[i].upload(dev, stream), emissions[i].slots.upload(dev, stream),
            emissions[i].positions.upload(dev, stream);
    pairs.upload(dev, stream);
}
TargetAttention::TargetAttention(const RankWeights& weights, int32_t slots, int32_t ptoks,
                                 int32_t pcap)
    : device(weights.device()), page_tokens(ptoks), page_capacity(pcap), wide_projection(device) {
    if (slots <= 0 || ptoks <= 0 || ptoks % 2 != 0 || pcap <= 0)
        throw std::invalid_argument("Invalid target attention cache geometry");
    const DeviceGuard guard(device);
    cudaDeviceProp props{};
    check_cuda(cudaGetDeviceProperties(&props, device));
    banked_prefill = props.major == 10 && props.minor == 0 && props.multiProcessorCount == 148;
    retained_decode = banked_prefill && ptoks == retained_page_tokens;
    cursors.resize(slots);
    for (int32_t l = 0; l < target_layers; ++l) {
        layers[l] = load_attention(weights, l);
        wide_weights[l] =
            WideAttentionWeights(layers[l].query_a, layers[l].query_b, layers[l].window_kv,
                                 layers[l].output_a, layers[l].output_b);
    }
    for (size_t o = 0; o < owners.size(); ++o) {
        const auto ratio = cache_ratio(as<int32_t>(o));
        owners[o].page_rows = ptoks / ratio;
        if (ratio == 2) {
            const auto bytes = cursors.size() * head_width * sizeof(float);
            owners[o].saved.reserve(device, bytes), owners[o].saved_gates.reserve(device, bytes);
        }
    }
    allocate_pages(pcap);
    ring.reserve(device, cursors.size() * target_layers * attention_window * swa_row_bytes);
    media_roots.reserve(device, size_t{SGLANG_MODEL_DEP_MEDIA_ROOTS} * target_layers *
                                    (attention_window - 1) * swa_row_bytes);
    const auto coeffs = rotary_frequencies();
    rope_frequencies.reserve(device, sizeof(coeffs));
    check_cuda(
        cudaMemcpy(rope_frequencies.data(), coeffs.data(), sizeof(coeffs), cudaMemcpyHostToDevice));
}
void TargetAttention::allocate_pages(int32_t cap) {
    const DeviceGuard guard(device);
    if (cap < page_capacity)
        for (auto& c : owners)
            c.global = {}, c.keys = {};
    for (auto& c : owners) {
        const auto rows = as<size_t>(cap) * c.page_rows;
        c.global.reserve(device, rows * global_row_bytes),
            c.keys.reserve(device, rows * index_row_bytes);
    }
    page_capacity = cap;
}
void TargetAttention::restore_media_root(int32_t lane, SglangModelDepMediaCaptureV1 root,
                                         int32_t hit, cudaStream_t stream) {
    const auto rep = root.replay_begin;
    const auto first = media_floor(rep);
    if (lane < 0 || as<size_t>(lane) >= cursors.size() || root.slot < 0 ||
        root.slot >= SGLANG_MODEL_DEP_MEDIA_ROOTS || rep <= 0 || hit < 0 || hit > rep)
        throw std::invalid_argument("Invalid media prefix sliding window restore");
    const DeviceGuard guard(device);
    for (int32_t l = 0; l < target_layers; ++l) {
        auto* dst = ring_at(l) + (as<size_t>(lane) * attention_window * swa_row_bytes);
        const auto* saved = media_root_at(root.slot, l);
        for (auto p = first; p < rep;) {
            const auto off = p % attention_window;
            const auto n = std::min(rep - p, attention_window - off);
            copy_d2d(dst + (as<size_t>(off) * swa_row_bytes), as<size_t>(n) * swa_row_bytes,
                     saved + (as<size_t>(p - first) * swa_row_bytes), stream);
            p += n;
        }
    }
    cursors[lane] = {rep, first, hit};
}
void TargetAttention::reserve_workspace(int32_t rows, cudaStream_t stream) {
    const DeviceGuard guard(device);
    const auto cap = as<size_t>(rows);
    const auto lanes = cursors.size();
    const auto pages = (as<size_t>(max_positions - 1) / page_tokens) + 1;
    const auto wins = std::min(cap, lanes * attention_window);
    const auto tails = std::min(cap, lanes * 4);
    pad_decode_plan(plan, rows);
    plan.window_sources.host.resize(wins), plan.tail_sources.host.resize(tails);
    plan.legacy_sparse_rows = rows;
    if (banked_prefill && rows >= attention_projection_prefill_rows) {
        fused_kv.reserve(device,
                         as<size_t>(fused_sparse_prefill_kv_limit) * head_width * bf16_bytes);
        fast_prefill_tile_bytes = fast_sparse_prefill_workspace(attention_projection_wide_rows);
    }
    reserve_attention_buffers(*this);
    reset_plan(plan);
    const auto res = [&](DeviceBuffer& b, size_t n) { b.reserve(device, n); };
    res(plan.positions.device, cap * 4), res(plan.pages.device, lanes * pages * 4);
    res(plan.pairs.device, cap * sizeof(PairEmission));
    res(plan.window_sources.device, wins * 4), res(plan.tail_sources.device, tails * 4);
    res(plan.window_commit_sources.device, wins * 4),
        res(plan.window_commit_slots.device, wins * 8);
    res(plan.tail_commit_sources.device, lanes * 4), res(plan.tail_commit_slots.device, lanes * 8);
    res(cut_spans.device, cap * sizeof(QuerySpan)), res(upper.positions.device, cap * 4);
    res(upper.spans[0].device, cap * sizeof(QuerySpan)), res(upper.window_sources.device, wins * 4);
    for (size_t i = 0; i < 2; ++i)
        res(plan.spans[i].device, cap * sizeof(QuerySpan)),
            res(plan.emissions[i].positions.device, cap * 4),
            res(plan.emissions[i].slots.device, cap * 8);
    if (wide_projection.enabled(rows))
        wide_projection.reserve(), wide_projection.prepare(wide_weights, stream);
}
void TargetAttention::reserve_retained_decode(int32_t graph_rows) {
    size_t bytes = 0;
    for (const auto r : retained_decode_widths) {
        if (r > graph_rows)
            break;
        if (supports_retained_decode(r)) {
            const auto req = retained_sparse_workspace(r);
            if (req == 0)
                throw std::runtime_error("Zero retained sparse attention workspace");
            bytes = std::max(bytes, req);
        }
    }
    if (bytes != 0)
        tile_scratch.reserve(device, bytes),
            retained_workspace_rows = std::max(retained_workspace_rows, graph_rows);
}
void TargetAttention::prepare(std::span<const AttentionLane> lanes, cudaStream_t stream,
                              int32_t padded_rows, bool use_graph) {
    const DeviceGuard guard(device);
    if (padded_rows != 0 && !decode_graph_eligible(lanes, padded_rows))
        throw std::invalid_argument("Invalid target attention padded decode batch");
    padded_decode = padded_rows != 0;
    if (graph_workspace != use_graph)
        std::swap(plan, inactive_plan), std::swap(work, inactive_work), graph_workspace = use_graph;
    reset_plan(plan), reset_plan(upper), cut_spans.host.clear();
    gathered_prefill_owner = -1, gathered_prefill_run = nullptr;
    for (auto l : lanes) {
        if (l.earliest_commit < 0)
            l.earliest_commit = l.begin;
        append_lane(*this, l);
    }
    append_retained(upper, plan, cut_spans);
    if (padded_decode)
        pad_decode_plan(plan, padded_rows);
    if (graph_workspace) {
        const auto cap = as<size_t>(padded_rows);
        const auto ppl = (as<size_t>(max_positions - 1) / page_tokens) + 1;
        plan.pages.device.reserve(device, cap * ppl * 4);
        plan.window_commit_sources.device.reserve(device, cap * 4);
        plan.window_commit_slots.device.reserve(device, cap * 8);
        plan.tail_commit_sources.device.reserve(device, cap * 4);
        plan.tail_commit_slots.device.reserve(device, cap * 8);
    }
    if (!padded_decode && banked_prefill)
        plan_sparse_prefill(plan), plan_sparse_prefill(upper);
    reserve_attention_buffers(*this);
    compact_prefill_ready = false;
    if (!padded_decode && fused_kv.data() != nullptr) {
        const auto sl =
            plan.sparse_prefill_runs.empty() ? 0 : fused_sparse_prefill_shared_kv_limit();
        constexpr auto bb = as<size_t>(fused_sparse_prefill_kv_limit) * head_width * bf16_bytes;
        const auto cs = compact_sparse_prefill_workspace(compact_sparse_prefill_tile_limit);
        compact_prefill_ready = fused_kv.size() >= bb && cs != 0 && cs <= tile_scratch.size();
        const auto live =
            std::max(tile_scratch_bytes(*this), fast_sparse_prefill_workspace(attention_tile_rows));
        plan_fused_prefill(*this, live, sl);
        plan_compact_prefill(upper, plan);
    }
    if (wide_projection.enabled(plan.rows()))
        wide_projection.reserve(), wide_projection.prepare(wide_weights, stream);
    plan.upload(device, stream), prepare_rotary(plan, stream);
}
void TargetAttention::prepare_rotary(const AttentionPlan& batch, cudaStream_t stream) {
    if (batch.rows() == 0)
        return;
    for (int i = 0; i < 2; ++i)
        check_cuda(attention_rotary_rows(batch.positions.data(), frequencies(i - 1),
                                         as<float*>(work.rotary_rows[i].data()), batch.rows(),
                                         stream));
}
void TargetAttention::commit(std::span<const int32_t> ends, cudaStream_t stream) {
    const DeviceGuard guard(device);
    if (ends.size() != plan.lanes.size())
        throw std::invalid_argument("Invalid target attention commit size");
    auto& ws = plan.window_commit_sources;
    auto& ts = plan.tail_commit_sources;
    auto& wd = plan.window_commit_slots;
    auto& td = plan.tail_commit_slots;
    ws.host.clear(), wd.host.clear(), ts.host.clear(), td.host.clear();
    for (size_t i = 0; i < ends.size(); ++i) {
        const auto& l = plan.lanes[i];
        const auto end = ends[i];
        if (end < l.request.earliest_commit || end > l.request.end)
            throw std::invalid_argument("Invalid target attention commit position");
        const int64_t rbase = as<int64_t>(l.request.slot) * attention_window;
        for (int32_t p = std::max(l.request.begin, end - attention_window); p < end; ++p)
            ws.host.push_back(l.window_base + p - l.window_first),
                wd.host.push_back(rbase + (p % attention_window));
        if (end % 2 != 0 && end - 1 >= l.tail_first)
            ts.host.push_back(l.tail_base + ((end - 1 - l.tail_first) / 2)),
                td.host.push_back(l.request.slot);
    }
    ws.upload(device, stream), wd.upload(device, stream), ts.upload(device, stream),
        td.upload(device, stream);
    if (!ws.host.empty())
        for (int32_t l = 0; l < target_layers; ++l)
            check_cuda(copy_cache_rows(staged_window_at(l), ws.data(), wd.data(), ring_at(l),
                                       as<int32_t>(ws.host.size()), swa_row_bytes, stream));
    if (!ts.host.empty()) {
        const auto n = as<int32_t>(ts.host.size());
        for (size_t o = 0; o + 1 < owners.size(); ++o) {
            check_cuda(copy_cache_rows(work.tails[o].data(), ts.data(), td.data(),
                                       owners[o].saved.data(), n, head_width * 4, stream));
            check_cuda(copy_cache_rows(work.tail_gates[o].data(), ts.data(), td.data(),
                                       owners[o].saved_gates.data(), n, head_width * 4, stream));
        }
    }
    for (size_t i = 0; i < ends.size(); ++i) {
        const auto& r = plan.lanes[i].request;
        cursors[r.slot] = {ends[i], r.swa_floor, r.prefix_hit};
    }
}
int32_t TargetAttention::output_projection_tile_rows(int32_t rows, int32_t row) const noexcept {
    if (rows >= wide_projection_threshold)
        return wide_projection_tile;
    if (rows < wide_projection_tile || !wide_projection.prepared())
        return attention_tile_rows;
    return rows - (row - (row % wide_projection_tile)) >= wide_projection_min_rows
               ? wide_projection_tile
               : attention_tile_rows;
}
uint8_t* TargetAttention::ring_at(int32_t layer) const noexcept {
    return ring.bytes() + (as<size_t>(layer) * cursors.size() * attention_window * swa_row_bytes);
}
uint8_t* TargetAttention::staged_window_at(int32_t layer) const noexcept {
    return work.staged_window.bytes() +
           (as<size_t>(layer) * plan.window_sources.host.size() * swa_row_bytes);
}
uint8_t* TargetAttention::media_root_at(int32_t slot, int32_t layer) const noexcept {
    return media_roots.bytes() + (((as<size_t>(slot) * target_layers) + as<size_t>(layer)) *
                                  (attention_window - 1) * swa_row_bytes);
}
const float* TargetAttention::frequencies(int32_t owner) const noexcept {
    return as<const float*>(rope_frequencies.data()) + (owner >= 0 ? rotary_width / 2 : 0);
}
AttentionMemory TargetAttention::memory() const noexcept {
    size_t pages = 0;
    for (const auto& o : owners)
        pages += o.global.size() + o.keys.size();
    return AttentionMemory(ring.size(), work.window.size() + inactive_work.window.size(),
                           work.staged_window.size() + inactive_work.staged_window.size(), pages,
                           media_roots.size());
}
size_t TargetAttention::device_bytes() const noexcept {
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
bool TargetAttention::supports_retained_decode(int32_t rows) const noexcept {
    return retained_decode && page_capacity > 0 &&
           page_capacity <= std::numeric_limits<int32_t>::max() / retained_page_tokens &&
           std::ranges::binary_search(retained_decode_widths, rows);
}
bool TargetAttention::can_replay_retained_decode(
    int32_t rows, size_t active_rows, std::span<const AttentionLane> lanes) const noexcept {
    constexpr int32_t v = 6;
    const bool narrow = rows <= 12;
    return active_rows != 0 && std::cmp_less_equal(active_rows, rows) &&
           (!narrow || std::cmp_equal(active_rows, rows)) && active_rows == lanes.size() * v &&
           supports_retained_decode(rows) && std::ranges::all_of(lanes, [narrow](const auto& l) {
               return !l.prefill && l.end - l.begin == v && l.begin > 0 &&
                      l.begin >= l.prefix_hit &&
                      (!narrow || (l.begin - l.swa_floor >= 57 && (l.begin + 1) / 2 >= 58));
           });
}
}
