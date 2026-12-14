#include "sglang/model_deepseek_v41/detail/ops_client.h"
#include "sglang/model_deepseek_v41/detail/target_cleanup.h"
#include "sglang/model_deepseek_v41/detail/target_state.h"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <utility>
namespace sglang::deepseek_v41 {
namespace {
using sz = size_t;
using i32 = int32_t;
constexpr int kLanes = 64, kDecW = 6, kBatch = kLanes * kDecW, kTap0 = target_layers - 3,
              kUpper = candidate_layer, kH = hidden_width, kV = vocabulary, kLayers = target_layers,
              kMaxRanks = max_ranks;
constexpr float kEps = rms_epsilon;
constexpr sz kRow = sz{kH} * 2;
void ck(cudaError_t e) {
    check_cuda(e);
}
template <class T, class U> constexpr T as(U x) noexcept {
    return static_cast<T>(x);
}
template <class T> T* ptr(const DeviceBuffer& b) noexcept {
    return static_cast<T*>(b.data());
}
constexpr sz align16(sz n) noexcept {
    return (n + 15U) & ~sz{15U};
}
struct PinnedSamples {
    std::array<OrdinarySample, kLanes> inputs;
    std::array<i32, kLanes> tokens;
};
std::shared_ptr<void> alloc_pinned(sz bytes) {
    void* p = nullptr;
    ck(cudaMallocHost(&p, bytes));
    return {p, [](void* x) { static_cast<void>(cudaFreeHost(x)); }};
}
template <class... B> sz total_bytes(const B&... b) noexcept {
    return (b.size() + ...);
}
void log_cleanup_error(const char* context, const std::exception& e) noexcept {
    static_cast<void>(std::fputs(context, stderr));
    static_cast<void>(std::fputs(e.what(), stderr));
    static_cast<void>(std::fputc('\n', stderr));
}
template <class F> void par_ranks(const RankLaunchPool* pool, int world, const F& fn) {
    RankLaunchPool::dispatch(
        pool, world, [](int r, const void* p) { (*static_cast<const F*>(p))(r); }, &fn);
}
}
bool target_can_fuse_ffn_post(TargetFfnFuseCtx c) noexcept {
    const i32 nxt = c.layer + 1;
    return nxt < kLayers && nxt != 1 && nxt != 14 && (!c.has_draft || nxt < kTap0) &&
           (c.pad || nxt != kUpper) && ops_deepseek_v41().mhc.mhc_shifted_supported(c.rows) != 0;
}
sz TargetWork::bytes() const noexcept {
    return total_bytes(tok_hist, res, in, out, amix, fmix, mhc_dots, taps[0], taps[1], taps[2]);
}
i32* TargetWork::ids_ptr() const noexcept {
    return ptr<i32>(tok_hist);
}
i32* TargetWork::hist_ptr() const noexcept {
    return reinterpret_cast<i32*>(tok_hist.bytes() + hist_off);
}
TargetRankState::TargetRankState(const RankWeights& w, int rank_id, TargetModelConfig cfg,
                                 const SglangGpuRuntimeV2& api, void* gpu_ctx,
                                 SglangGpuCommGroupV2* group)
    : rank(rank_id), dev(w.device()), tp_size(cfg.parallel.tp), embed(w.at("embed.weight")),
      norm(w.at("norm.weight")), head(w.at("head.weight")), stream(dev), rw(&w),
      attn(w, cfg.lanes, cfg.page_tokens, cfg.page_capacity, tp_size) {
    if (head.format != WeightFormat::bf16 || head.rows != kV / tp_size || head.cols != kH)
        throw std::invalid_argument("Invalid DeepSeek target vocabulary weight");
    reserve_scores(as<sz>(cfg.lanes) * (cfg.draft ? kDecW : 1)), layers.reserve(kLayers);
    for (int l = 0; l < kLayers; ++l) {
        const auto p = "layers." + std::to_string(l);
        layers.emplace_back(load_mhc(w, p, MhcBranch::attention), load_mhc(w, p, MhcBranch::ffn),
                            load_ffn(w, p, rank));
    }
    if (cfg.draft)
        draft = std::make_unique<DraftModel>(
            w, DraftPlacement{rank, dev, cfg.lanes, tp_size, &api, gpu_ctx, group}, stream.get(),
            ffn);
    if (tp_size > 1)
        events = detail::create_target_events(
            dev, {&ev_sync, &ev_fork, &ev_join, &ev_done, &ev_vocab, &ev_vocab_done});
}
TargetRankState::~TargetRankState() = default;
void TargetRankState::reserve_scores(sz cap) {
    s_idx.reserve(dev, cap * 4), s_res.reserve(dev, cap * kRow * hc_streams),
        s_hid.reserve(dev, cap * kRow), s_mix.reserve(dev, cap * hc_coefficients * 4);
    if (tp_size > 1) {
        s_bf16_shard.reserve(dev, cap * as<sz>(kV / tp_size) * 2);
        if (rank == 0)
            s_bf16.reserve(dev, cap * kV * 2), s_log.reserve(dev, cap * kV * 4);
    } else {
        s_bf16.reserve(dev, cap * kV * 2), s_log.reserve(dev, cap * kV * 4);
    }
}
void TargetRankState::reserve_compute(i32 cap, std::span<const i32> ret) {
    const auto n = as<sz>(cap);
    if (cap > work.cap) {
        work.cap = cap, work.hist_off = align16(n * 4);
        work.tok_hist.reserve(dev, work.hist_off + (n * engram_lookbacks * 4));
    }
    work.res.reserve(dev, n * kRow * hc_streams), work.in.reserve(dev, n * kRow),
        work.out.reserve(dev, n * kRow), work.amix.reserve(dev, n * hc_coefficients * 4),
        work.fmix.reserve(dev, n * hc_coefficients * 4),
        work.mhc_dots.reserve(dev, mhc_tf32_scratch_bytes(cap));
    if (draft)
        for (auto& tap : work.taps)
            tap.reserve(dev, (ret.empty() ? n : ret.size()) * kRow);
}
void TargetRankState::select_work(bool dec) noexcept {
    if (gwork != dec)
        std::swap(work, alt), gwork = dec;
}
sz TargetRankState::graph_size() const noexcept {
    return attn.graph_generation() + (gwork ? work : alt).bytes() + ffn.device_bytes();
}
void TargetRankState::prefetch_engram(i32 n) const {
    if (engram->host_offload())
        engram->prefetch_rank(engram_layers.front(), work.hist_ptr(), n, stream.get(), rank);
}
void TargetRankState::apply_engram(i32 layer, const uint16_t* image_mask, i32 n) const {
    const EngramRankBatch b{work.hist_ptr(), work.res.data(), n, stream.get(), image_mask};
    if (!engram->host_offload()) {
        engram->apply_rank_p2p(layer, b, rank);
        return;
    }
    engram->apply_prefetched_rank(layer, b, rank);
    if (layer == engram_layers.front())
        engram->prefetch_rank(engram_layers.back(), b.ids_history, n, b.stream, rank);
}
void TargetRankState::join_engram() const noexcept {
    try {
        engram->join_rank(stream.get(), rank);
    } catch (const std::exception& e) {
        log_cleanup_error("DeepSeek-V4.1-Flash Engram join failed: ", e);
    }
}
void TargetRankState::embed_tokens(i32 n, std::span<const ImageSlice> imgs) {
    auto* const s = stream.get();
    ck(embedding(embed.data, kV, kH, work.ids_ptr(), work.in.data(), n, s));
    if (!imgs.empty()) {
        const sz mb = as<sz>(rows) * 2;
        img_rows.reserve(dev, mb);
        auto* mask = ptr<uint16_t>(img_rows);
        fill_async(mask, 0, mb, s);
        auto* dst = work.in.bytes();
        for (const auto& sl : imgs) {
            auto& img = *sl.image;
            auto& emb = img.embeddings[rank];
            if (emb.data() == nullptr) {
                const auto& in = *img.input;
                emb.reserve(dev, as<sz>(in.rows) * kRow);
                vision->encode(in.patches, {&in.grid, 1}, emb.data(), s);
            }
            copy_d2d(dst + (as<sz>(sl.target) * kRow), as<sz>(sl.rows) * kRow,
                     emb.bytes() + (as<sz>(sl.source) * kRow), s);
            fill_async(mask + sl.target, 0xff, as<sz>(sl.rows) * 2, s);
        }
    }
    ck(mhc_expand(work.in.data(), work.res.data(), ptr<float>(work.fmix), n, kH, s));
    const auto& w = layers.front().attention;
    const MhcFp8Out fp8 =
        n <= wide_projection_preq_rows ? attn.wide_projection.fp8_stage() : MhcFp8Out{};
    l0_preq = mhc_shifted_fp8(w,
                              {
                                  work.res.data(),
                                  ptr<float>(work.fmix),
                                  ptr<float>(work.amix),
                                  work.in.data(),
                                  n,
                                  s,
                                  ptr<float>(work.mhc_dots),
                              },
                              fp8);
}
void TargetRankState::prepare_tokens(const TargetRankBatch& b, i32 pad, bool skip_embed) {
    const DeviceGuard g(dev);
    auto* const s = stream.get();
    if (b.history.size() != b.tokens.size())
        throw std::invalid_argument("DeepSeek V4.1 token and Engram history lengths differ");
    rows = as<int>(b.tokens.size()), has_img = !b.images.empty();
    if (rows == 0)
        return;
    const auto n = std::max(rows, pad);
    reserve_compute(n, attn.upper.retained_rows);
    if (!gwork)
        work.hist_off = align16(as<sz>(n) * 4);
    const sz total = work.hist_off + (as<sz>(n) * engram_lookbacks * 4);
    auto* const h = tok_staging.acquire({dev, total});
    std::memcpy(h, b.tokens.data(), b.tokens.size_bytes());
    if (n > rows)
        std::memset(h + b.tokens.size_bytes(), 0, as<sz>(n - rows) * 4);
    std::memcpy(h + work.hist_off, b.history.data(), b.history.size_bytes());
    if (n > rows)
        std::memset(h + work.hist_off + b.history.size_bytes(), 0,
                    as<sz>(n - rows) * engram_lookbacks * 4);
    copy_h2d(work.tok_hist.data(), total, h, s);
    tok_staging.record(dev, s);
    if (!skip_embed) {
        prefetch_engram(rows);
        embed_tokens(n, b.images);
    }
}
FfnRank TargetRankState::make_ffn(i32 l, i32 n) {
    return {
        &layers[l].weights, &ffn, dev, stream.get(), n, work.in.data(), work.out.data(), nullptr, 0,
    };
}
std::unique_ptr<DecodeGraph> TargetRankState::capture_full(i32 n, bool ret) {
    auto* const s = stream.get();
    for (i32 l = 0; l < kLayers; ++l)
        mega_ffn->prepare_capture(l, rank, make_ffn(l, n));
    auto g = std::make_unique<DecodeGraph>(dev, s);
    const bool ok = g->capture([&] {
        try {
            if (n > 0) {
                prefetch_engram(n);
                embed_tokens(n, {});
            }
            for (i32 l = 0; l < kLayers; ++l) {
                if (n > 0 && (l == 1 || l == 14))
                    apply_engram(l, nullptr, n);
                bool preq = false;
                if (n > 0) {
                    const bool fp =
                        l > 0 && target_can_fuse_ffn_post({l - 1, n, true, draft != nullptr});
                    forward_attn(l, n, true, ret, fp);
                    preq = prepare_ffn_fp8(l, n, mega_ffn->fp8_stage(rank));
                }
                mega_ffn->enqueue_rank_capture(l, rank, make_ffn(l, n), MegaMoePass::target, preq);
                if (n > 0 && !target_can_fuse_ffn_post({l, n, true, draft != nullptr})) {
                    const bool solo = l + 1 == 1 || l + 1 == 14 || l + 1 == kLayers;
                    ck(mhc_post(work.out.data(), work.res.data(), ptr<float>(work.fmix),
                                work.res.data(), n, kH, s, solo));
                }
            }
        } catch (...) {
            join_engram();
            throw;
        }
    });
    return ok ? std::move(g) : nullptr;
}
void TargetRankState::prepare_graphs(i32 max_rows, bool capture) {
    const DeviceGuard g(dev);
    auto* const s = stream.get();
    stream.synchronize();
    gcap = max_rows, graphs.clear(), rank_commit_graphs.clear(), empty_graph.reset(),
    gstorage.reset();
    if (max_rows > 0)
        attn.reserve_retained_decode(max_rows);
    if (max_rows == 0 || (!capture && !ret_verify))
        return;
    if (capture) {
        select_work(true), attn.prepare({}, s, max_rows, true), reserve_compute(max_rows, {});
        if (ffn.routing.size() < as<sz>(max_rows) * 6 * 8)
            MegaMoeWorkspace::reserve_routes(make_ffn(0, max_rows));
        empty_graph = capture_full(0, false);
    }
    for (const auto lim : target_graph_widths) {
        const i32 n = std::min(lim, max_rows);
        DecodeBucket bkt{};
        bkt.rows = n, bkt.retained_decode = attn.supports_retained_decode(n);
        if (capture) {
            attn.prepare({}, s, n, true);
            if (bkt.retained_decode)
                bkt.graph_ret = capture_full(n, true);
            if (!bkt.graph_ret)
                bkt.graph = capture_full(n, false);
        }
        graphs.push_back(std::move(bkt));
        if (n == max_rows)
            break;
    }
    if (capture)
        gstorage = graph_size();
}
const DecodeBucket* TargetRankState::pick_bucket(const TargetAttentionSpec& b, bool replay,
                                                 bool& ret) const {
    if (b.row_count == 0 || b.has_images)
        return nullptr;
    const auto it =
        std::ranges::find_if(graphs, [&](const auto& g) { return g.rows >= b.row_count; });
    if (it == graphs.end())
        return nullptr;
    ret = it->retained_decode &&
          attn.can_replay_retained_decode(it->rows, as<sz>(b.row_count), b.lanes);
    if (ret)
        return &*it;
    if (!replay)
        return nullptr;
    const auto ord =
        std::find_if(it, graphs.end(), [](const auto& g) { return g.graph != nullptr; });
    return ord == graphs.end() ? nullptr : &*ord;
}
void TargetRankState::compact_buf(i32 w, void* raw, i32 n, const i32* idx) const {
    const sz bytes = as<sz>(w) * 2;
    const auto batch = as<i32>(work.out.size() / bytes);
    auto* dst = static_cast<uint8_t*>(raw);
    auto* const s = stream.get();
    for (i32 f = 0; f < n; f += batch) {
        const auto k = std::min(batch, n - f);
        ck(gather_rows(dst, idx + f, work.out.data(), k, w, s));
        copy_d2d(dst + (as<sz>(f) * bytes), as<sz>(k) * bytes, work.out.data(), s);
    }
}
void TargetRankState::compact_upper() {
    const auto& ret = attn.upper.retained_rows;
    if (ret.empty())
        return;
    auto* const s = stream.get();
    attn.write_upper_prefill_cache(work.in.data(), s);
    i32* idx = work.ids_ptr();
    if (has_img)
        ret_idx.reserve(dev, ret.size() * 4), idx = ptr<i32>(ret_idx);
    copy_h2d(idx, ret.size() * 4, ret.data(), s);
    const auto n = as<i32>(ret.size());
    compact_buf(hc_streams * kH, work.res.data(), n, idx),
        compact_buf(2 * hc_coefficients, work.amix.data(), n, idx);
    if (has_img)
        compact_buf(2, work.ids_ptr(), n, idx), compact_buf(8, work.hist_ptr(), n, idx),
            compact_buf(1, img_rows.data(), n, idx);
    ck(gather_rows(work.in.data(), idx, work.out.data(), n, kH, s));
    copy_d2d(work.in.data(), as<sz>(n) * kRow, work.out.data(), s), rows = n;
}
void TargetRankState::input_mhc(const MhcWeights& w, bool is_attn, bool shifted, i32 n) {
    const auto* pr = ptr<float>(is_attn ? work.fmix : work.amix);
    auto* mx = ptr<float>(is_attn ? work.amix : work.fmix);
    auto* dots = ptr<float>(work.mhc_dots);
    if (shifted)
        mhc_shifted(w, {work.res.data(), pr, mx, work.in.data(), n, stream.get(), dots});
    else
        begin_mhc(w, work.res.data(), pr, mx, work.in.data(), n, stream.get(), MhcPrecision::tf32,
                  dots);
}
void TargetRankState::forward_attn(i32 l, i32 n, bool pad, bool ret, bool fused_prev) {
    bool preq = l == 0 && l0_preq;
    l0_preq = false;
    if (draft && l >= kTap0)
        ck(mhc_mean(work.res.data(), work.taps[l - kTap0].data(), n, kH, kH, stream.get()));
    if (l > 0) {
        const bool can_preq = n <= wide_projection_preq_rows &&
                              (pad || l != kUpper || attn.upper.retained_rows.empty());
        const MhcFp8Out fp8 = can_preq ? attn.wide_projection.fp8_stage() : MhcFp8Out{};
        const MhcPrenormBatch mb{
            work.res.data(), ptr<float>(work.fmix),     ptr<float>(work.amix), work.in.data(), n,
            stream.get(),    ptr<float>(work.mhc_dots),
        };
        if (fused_prev) {
            if (fp8.values != nullptr) {
                if (!mhc_shifted_post_fp8(layers[l].attention, mb, work.out.data(), work.res.data(),
                                          fp8))
                    throw std::logic_error("Unexpected unaligned fused mHC post");
                preq = true;
            } else if (!mhc_shifted_post(layers[l].attention, mb, work.out.data(),
                                         work.res.data())) {
                throw std::logic_error("Unexpected unaligned fused mHC post");
            }
        } else if (fp8.values != nullptr) {
            preq = mhc_shifted_fp8(layers[l].attention, mb, fp8);
        } else {
            input_mhc(layers[l].attention, true, true, n);
        }
    }
    if (!pad && l == kUpper && !attn.upper.retained_rows.empty())
        compact_upper(), preq = false;
    attn.forward_layer(l, {work.in.data(), work.out.data(), preq}, stream.get(), ret);
}
void TargetRankState::prepare_ffn(i32 l, i32 n) {
    static_cast<void>(prepare_ffn_fp8(l, n, {}));
}
bool TargetRankState::prepare_ffn_fp8(i32 l, i32 n, MhcFp8Out fp8) {
    const auto* am = ptr<float>(work.amix);
    const MhcPrenormBatch mb{
        work.res.data(), am, ptr<float>(work.fmix), work.in.data(), n, stream.get(),
    };
    if (fp8.values != nullptr &&
        mhc_shifted_post_fp8(layers[l].ffn, mb, work.out.data(), work.res.data(), fp8))
        return true;
    if (mhc_shifted_post(layers[l].ffn, mb, work.out.data(), work.res.data()))
        return false;
    ck(mhc_post(work.out.data(), work.res.data(), am, work.res.data(), n, kH, stream.get()));
    input_mhc(layers[l].ffn, false, true, n);
    return false;
}
uint8_t* TargetRankState::prepare_host_scores(std::span<const i32> sel,
                                              std::span<const TargetScoreRange> ranges, sz ord_n) {
    if (sel.size() > kBatch)
        throw std::invalid_argument("Too many target score rows");
    score_count = 0, sample_count = ord_n, scores_pending = !sel.empty();
    if (!scores_pending)
        return nullptr;
    for (const auto& r : ranges)
        score_count += r.count * kV;
    constexpr sz ib = as<sz>(kBatch) * 4;
    const sz req = score_count / kV;
    if (!host_scores || req > host_cap) {
        const sz keep =
            req == 0
                ? 0
                : std::max(req, std::min(as<sz>(kBatch), std::max(as<sz>(kLanes), 2 * host_cap)));
        host_scores = alloc_pinned(ib + (keep * kV * 4)), host_cap = keep;
    }
    auto* st = as<uint8_t*>(host_scores.get());
    std::ranges::transform(sel, reinterpret_cast<i32*>(st),
                           [&](i32 r) { return attn.upper.retained_row(r); });
    return st;
}
void TargetRankState::project_head(const uint8_t* st, sz sel_n, void* out_bf16) {
    const DeviceGuard g(dev);
    auto* const s = stream.get();
    const auto n = as<i32>(sel_n);
    reserve_scores(sel_n), copy_h2d(s_idx.data(), sel_n * 4, st, s);
    const auto* idx = ptr<i32>(s_idx);
    ck(gather_rows(work.res.data(), idx, s_res.data(), n, hc_streams * kH, s));
    ck(gather_rows(work.fmix.data(), idx, s_mix.data(), n, 2 * hc_coefficients, s));
    ck(mhc_pre(s_res.data(), ptr<float>(s_mix), s_hid.data(), n, kH, s));
    ck(rms_norm(s_hid.data(), norm.data, s_hid.data(), n, kH, kEps, s));
    ck(linear_bf16(s_hid.data(), head, out_bf16, n, Scalar::bf16, s));
}
float* TargetRankState::finish_logits(uint8_t* st, i32 n, std::span<const TargetScoreRange> ranges,
                                      std::span<const OrdinarySample> ord, bool verify) {
    const DeviceGuard g(dev);
    auto* const s = stream.get();
    constexpr sz ib = as<sz>(kBatch) * 4;
    if (!ord.empty()) {
        if (!host_samples)
            host_samples = alloc_pinned(sizeof(PinnedSamples));
        auto* hs = as<PinnedSamples*>(host_samples.get());
        const bool stoch = std::ranges::any_of(ord, [](const auto& x) { return !x.greedy; });
        std::ranges::copy(ord, hs->inputs.begin()),
            copy_h2d(samp_in.data(), ord.size_bytes(), hs->inputs.data(), s);
        ck(sample_ordinary(
            {
                ptr<uint16_t>(s_bf16),
                ptr<OrdinarySample>(samp_in),
                ptr<i32>(samp_tok),
                samp_tile.data(),
                stoch ? ptr<float>(s_log) : nullptr,
            },
            as<i32>(ord.size()), s));
        copy_d2h(hs->tokens.data(), ord.size() * 4, samp_tok.data(), s);
    }
    if (score_count == 0 && !verify)
        return nullptr;
    auto* const logits = ptr<float>(s_log);
    ck(widen_target_scores(s_bf16.data(), logits, n, s));
    auto* dst = reinterpret_cast<float*>(st + ib);
    for (const auto& r : ranges) {
        const sz k = r.count * kV;
        copy_d2h(dst, k * 4, logits + (r.offset * kV), s), dst += k;
    }
    return logits;
}
float* TargetRankState::launch_logits(std::span<const i32> sel,
                                      std::span<const TargetScoreRange> ranges,
                                      std::span<const OrdinarySample> ord, bool verify) {
    auto* const st = prepare_host_scores(sel, ranges, ord.size());
    if (st == nullptr)
        return nullptr;
    project_head(st, sel.size(), s_bf16.data());
    return finish_logits(st, as<i32>(sel.size()), ranges, ord, verify);
}
sz TargetRankState::device_bytes() const noexcept {
    return attn.device_bytes() + work.bytes() + alt.bytes() + ffn.device_bytes() +
           total_bytes(img_rows, ret_idx, samp_in, samp_tok, samp_tile, s_idx, s_res, s_hid, s_mix,
                       s_bf16, s_bf16_shard, s_log, handoff_anc) +
           (vision ? vision->device_bytes() : 0) + (draft ? draft->device_bytes() : 0);
}
void TargetState::synchronize() const {
    std::exception_ptr failure;
    try {
        par_ranks(pool.get(), world_size, [&](int i) {
            if (ranks[i])
                ranks[i]->stream.synchronize();
        });
    } catch (...) {
        failure = std::current_exception();
    }
    if (engram) {
        try {
            engram->synchronize();
        } catch (...) {
            if (!failure)
                failure = std::current_exception();
        }
    }
    if (failure)
        std::rethrow_exception(failure);
}
void TargetState::apply_engram(i32 l) const {
    par_ranks(pool.get(), world_size, [&](int i) {
        if (const auto& r = ranks[i]; r->rows != 0)
            r->apply_engram(l, r->has_img ? ptr<uint16_t>(r->img_rows) : nullptr, r->rows);
    });
}
FfnRank TargetState::run_layer_attn(TargetRankState& r, TargetLayerSlot slot) {
    const bool ret = slot.ret_dec;
    bool preq = false;
    if (r.rows != 0) {
        const DeviceGuard g(r.dev);
        const auto n = std::max(slot.brow, r.rows);
        const bool fp = slot.layer > 0 && target_can_fuse_ffn_post({
                                              slot.layer - 1,
                                              n,
                                              slot.brow != 0,
                                              r.draft != nullptr,
                                          });
        r.forward_attn(slot.layer, n, slot.brow != 0, ret, fp);
        const auto fn = std::max(slot.brow, r.rows);
        if (r.mega_ffn != nullptr && slot.brow == 0 && fn == r.rows &&
            fn <= r.mega_ffn->round_cap())
            preq = r.prepare_ffn_fp8(slot.layer, fn, r.mega_ffn->fp8_stage(r.rank, false));
        else
            r.prepare_ffn(slot.layer, fn);
    }
    return {
        &r.layers[slot.layer].weights,
        &r.ffn,
        r.dev,
        r.stream.get(),
        r.rows,
        r.work.in.data(),
        r.work.out.data(),
        r.has_img ? ptr<uint16_t>(r.img_rows) : nullptr,
        slot.layer < kUpper ? as<int>(r.work.out.size() / kRow) : 0,
        preq,
    };
}
bool TargetState::try_launch_fused_graph(const TargetForwardPrep& p) const {
    for (int i = 0; i < world_size; ++i) {
        const auto& r = *ranks[i];
        if (!r.gstorage || r.gstorage != r.graph_size())
            return false;
    }
    par_ranks(pool.get(), world_size, [&](int i) {
        const auto& r = *ranks[i];
        mega_ffn->set_req_rows(i, r.stream.get(), r.rows);
        const DecodeGraph* g = p.bkts[i] == nullptr
                                   ? r.empty_graph.get()
                                   : (p.ret_dec[i] ? p.bkts[i]->graph_ret : p.bkts[i]->graph).get();
        g->launch();
    });
    return true;
}
void TargetState::run_eager_layers(const TargetForwardPrep& p) const {
    for (i32 l = 0; l < kLayers; ++l) {
        std::array<FfnRank, kMaxRanks> ffn{};
        par_ranks(pool.get(), world_size, [&](int i) {
            auto& r = *ranks[i];
            if ((l == 1 || l == 14) && r.rows != 0)
                r.apply_engram(l, r.has_img ? ptr<uint16_t>(r.img_rows) : nullptr, r.rows);
            ffn[i] = run_layer_attn(r, {l, p.brows[i], p.ret_dec[i]});
        });
        mega_ffn->forward(l, std::span(ffn).first(as<sz>(world_size)));
        const bool solo = l + 1 == 1 || l + 1 == 14 || l + 1 == kLayers;
        par_ranks(pool.get(), world_size, [&](int i) {
            const auto& r = ranks[i];
            if (r->rows == 0)
                return;
            const auto n = std::max(p.brows[i], r->rows);
            if (target_can_fuse_ffn_post({l, n, p.brows[i] != 0, r->draft != nullptr}))
                return;
            const DeviceGuard g(r->dev);
            ck(mhc_post(r->work.out.data(), r->work.res.data(), ptr<float>(r->work.fmix),
                        r->work.res.data(), n, kH, r->stream.get(), solo));
        });
    }
}
TargetModel::TargetModel(const Checkpoint& ckpt, TokenizerBinding tok,
                         const SglangGpuRuntimeV2& api, void* gpu_ctx, SglangGpuCommGroupV2* group,
                         TargetModelConfig cfg)
    : state_(new TargetState(), &detail::release_target) {
    const int world = world_size(cfg.parallel);
    if (world <= 0 || world > kMaxRanks)
        throw std::invalid_argument("Invalid DeepSeek target world size");
    state_->gpu = &api, state_->gpu_ctx = gpu_ctx, state_->group = group,
    state_->parallel = cfg.parallel, state_->world_size = world;
    std::array<const RankWeights*, kMaxRanks> weights{};
    std::array<int, kMaxRanks> devs{};
    std::array<cudaStream_t, kMaxRanks> st{};
    for (int r = 0; r < world; ++r)
        weights[r] = &ckpt.rank(r), devs[r] = weights[r]->device(),
        state_->ranks[r] =
            std::make_unique<TargetRankState>(*weights[r], r, cfg, api, gpu_ctx, group),
        st[r] = state_->ranks[r]->stream.get();
    const auto w_span = std::span(weights).first(as<sz>(world));
    const auto d_span = std::span(devs).first(as<sz>(world));
    const auto s_span = std::span(st).first(as<sz>(world));
    state_->engram = std::make_unique<Engram>(tok, w_span, d_span, cfg.max_rows, *api.comm, group);
    state_->mega_ffn = std::make_unique<MegaMoeWorkspace>(d_span, s_span, cfg.draft, cfg.parallel);
    state_->pool = std::make_unique<RankLaunchPool>(d_span);
    state_->mega_ffn->set_launch_pool(state_->pool.get());
    for (int r = 0; r < world; ++r)
        state_->ranks[r]->mega_ffn = state_->mega_ffn.get(),
        state_->ranks[r]->engram = state_->engram.get();
    for (int l = 0; l < kLayers; ++l) {
        std::array<const MegaMoeWeights*, kMaxRanks> packed{};
        for (int r = 0; r < world; ++r)
            packed[r] = state_->ranks[r]->layers[l].weights.packed;
        state_->mega_ffn->bind(l, std::span(packed).first(as<sz>(world)), d_span);
    }
    if (cfg.draft) {
        std::array<DraftModel*, kMaxRanks> drafts{};
        for (int r = 0; r < world; ++r)
            drafts[r] = state_->ranks[r]->draft.get(),
            drafts[r]->set_launch_pool(state_->pool.get());
        DraftModel::bind_ffn(*state_->mega_ffn, std::span(drafts).first(as<sz>(world)));
    }
    state_->query_mnnvl_handles();
    for (int r = 0; r < world; ++r)
        if (state_->ranks[r]->draft)
            state_->ranks[r]->draft->set_mnnvl(&state_->mnnvl);
    state_->kv_xfer = std::make_shared<KvTransferPool>(*state_);
}
void TargetModel::allocate_pages(i32 cap) {
    for (int i = 0; i < state_->world_size; ++i)
        state_->ranks[i]->attn.allocate_pages(cap);
}
void TargetModel::reserve_workspace(i32 rows) {
    for (int i = 0; i < state_->world_size; ++i) {
        const auto& r = state_->ranks[i];
        const DeviceGuard g(r->dev);
        const auto n = as<sz>(rows);
        const int d = r->dev;
        auto* s = r->stream.get();
        r->select_work(false), r->reserve_compute(rows, {}), r->img_rows.reserve(d, n * 2),
            r->ret_idx.reserve(d, n * 4), r->handoff_anc.reserve(d, as<sz>(kLanes) * 16),
            r->samp_in.reserve(d, sizeof(PinnedSamples::inputs)),
            r->samp_tok.reserve(d, sizeof(PinnedSamples::tokens)),
            r->samp_tile.reserve(d, ordinary_sampling_tile_bytes(kLanes)),
            r->vision = std::make_unique<VisionEncoder>(*r->rw), r->vision->reserve_workspace(),
            r->attn.reserve_workspace(rows, s), r->reserve_scores(target_prompt_score_rows),
            r->tok_staging.reserve({d, align16(n * 4) + (n * engram_lookbacks * 4)});
        if (r->tp_size == 1 || r->rank == 0) {
            if (!r->host_scores) {
                constexpr sz ib = as<sz>(kBatch) * 4;
                r->host_scores = alloc_pinned(ib + (as<sz>(kBatch) * kV * 4)), r->host_cap = kBatch;
            }
            if (!r->host_samples)
                r->host_samples = alloc_pinned(sizeof(PinnedSamples));
            if (!r->fb_scores)
                r->fb_scores = alloc_pinned(sz{kV} * 4);
        }
        MegaMoeWorkspace::reserve_routes(
            {&r->layers.front().weights, &r->ffn, d, s, rows, nullptr, nullptr});
        if (r->draft)
            r->draft->reserve_workspace();
    }
}
void TargetModel::prepare_transport() {
    const int world = state_->world_size;
    std::array<SglangGpuDepRankExchangeV2, kMaxRanks> xfer{};
    for (int r = 0; r < world; ++r) {
        const auto& s = *state_->ranks[r];
        const DeviceGuard g(s.dev);
        fill_async(s.work.in.data(), 0, 1, s.stream.get()), xfer[r].stream = s.stream.get();
        for (int p = 0; p < world; ++p)
            if (p != r)
                xfer[r].peers[p] = {s.work.in.data(), 1, s.work.out.bytes() + p, 1};
    }
    SglangErrorV1 err{};
    if (state_->gpu->comm->dep_exchange(state_->group, xfer.data(), as<sz>(world), &err) != 0)
        throw std::runtime_error(err.message);
    if (state_->parallel.tp > 1) {
        state_->query_mnnvl_handles();
        for (int r = 0; r < world; ++r)
            if (state_->ranks[r]->draft)
                state_->ranks[r]->draft->set_mnnvl(&state_->mnnvl);
        for (int r = 0; r < world; ++r) {
            const auto& s = state_->ranks[r];
            const DeviceGuard g(s->dev);
            fill_async(s->work.out.data(), 0, kRow, s->stream.get());
        }
        state_->tp_allreduce(1, nullptr);
    }
    if (state_->gpu->control(state_->gpu_ctx, state_->group, SGLANG_GPU_CTRL_QUIESCE_GROUP, nullptr,
                             0, nullptr, nullptr, nullptr, &err) != 0)
        throw std::runtime_error(err.message);
}
void TargetModel::prepare_decode_graphs(i32 max_rows, bool capture, bool ret_verify) {
    if (max_rows < 0 || max_rows > target_graph_widths.back())
        throw std::invalid_argument("Invalid DeepSeek target graph capacity");
    if (state_->parallel.tp > 1) {
        state_->prepare_tp_graphs(max_rows, capture, ret_verify);
        return;
    }
    for (int i = 0; i < state_->world_size; ++i) {
        const auto& s = state_->ranks[i];
        s->ret_verify = ret_verify;
        s->prepare_graphs(max_rows, capture);
    }
}
void TargetModel::prepare_attention(std::span<const TargetAttentionSpec> specs, bool pure_graph) {
    if (state_->parallel.tp > 1) {
        state_->prepare_tp_attention(specs[0], pure_graph);
        return;
    }
    const int world = state_->world_size;
    TargetForwardPrep p{};
    p.all_fused = true;
    int total_rows = 0;
    for (int i = 0; i < world; ++i) {
        auto& r = *state_->ranks[i];
        const auto& b = specs[i];
        if (pure_graph && r.gstorage && r.gstorage != r.graph_size())
            r.prepare_graphs(r.gcap, true);
        const bool replay = pure_graph && r.gstorage && !b.has_images && b.row_count > 0 &&
                            decode_graph_eligible(b.lanes, r.gcap);
        p.bkts[i] = r.pick_bucket(b, replay, p.ret_dec[i]);
        p.brows[i] = p.bkts[i] != nullptr ? p.bkts[i]->rows : 0;
        const bool rank_ok =
            b.row_count == 0
                ? r.empty_graph != nullptr
                : (replay && p.bkts[i] != nullptr &&
                   (p.ret_dec[i] ? p.bkts[i]->graph_ret : p.bkts[i]->graph) != nullptr);
        p.all_fused = p.all_fused && rank_ok;
        total_rows += b.row_count;
    }
    p.all_fused = p.all_fused && total_rows > 0 && (total_rows * 6) < (56 * 384);
    if (!p.all_fused) {
        p.bkts = {}, p.brows = {};
        for (int i = 0; i < world; ++i) {
            const auto& r = *state_->ranks[i];
            const auto& b = specs[i];
            const auto n = b.row_count;
            p.ret_dec[i] = !b.has_images && n > 0 && n <= r.attn.retained_workspace_rows &&
                           r.attn.can_replay_retained_decode(n, as<sz>(n), b.lanes);
        }
    }
    par_ranks(state_->pool.get(), world, [&](int i) {
        auto& r = *state_->ranks[i];
        const DeviceGuard g(r.dev);
        r.select_work(p.bkts[i] != nullptr);
        r.attn.prepare(specs[i].lanes, r.stream.get(), p.brows[i], p.bkts[i] != nullptr);
    });
    p.valid = true;
    state_->prep = p;
}
namespace {
const TargetRankBatch& rank_batch(std::span<const TargetRankBatch> batches, bool tp, int i) {
    return tp ? batches[0] : batches[i];
}
void embed_fallback_ranks(TargetState& st, const TargetForwardPrep& p,
                          std::span<const TargetRankBatch> batches, bool tp) {
    par_ranks(st.pool.get(), st.world_size, [&](int i) {
        auto& r = *st.ranks[i];
        const auto& b = rank_batch(batches, tp, i);
        if (r.rows != 0) {
            const DeviceGuard g(r.dev);
            r.prefetch_engram(r.rows);
            r.embed_tokens(std::max(r.rows, p.brows[i]), b.images);
        }
    });
}
}
void TargetModel::forward(std::span<const TargetRankBatch> batches, bool pure_graph) {
    const bool tp = state_->parallel.tp > 1;
    const int world = state_->world_size;
    if (!state_->prep.valid) {
        std::array<TargetAttentionSpec, kMaxRanks> specs{};
        const int n = tp ? 1 : world;
        for (int i = 0; i < n; ++i)
            specs[i] = {
                batches[i].lanes,
                as<i32>(batches[i].tokens.size()),
                !batches[i].images.empty(),
                batches[i].full_verification,
            };
        prepare_attention(std::span(specs).first(as<sz>(n)), pure_graph);
    }
    const auto p = std::exchange(state_->prep, {});
    try {
        par_ranks(state_->pool.get(), world, [&](int i) {
            const auto& b = rank_batch(batches, tp, i);
            state_->ranks[i]->prepare_tokens(b, p.brows[i], p.all_fused && !b.tokens.empty());
        });
        if (p.all_fused) {
            if (tp ? state_->try_launch_tp_graph(p) : state_->try_launch_fused_graph(p))
                return;
            embed_fallback_ranks(*state_, p, batches, tp);
        }
        if (tp)
            state_->run_tp_eager_layers(p);
        else
            state_->run_eager_layers(p);
    } catch (...) {
        for (int i = 0; i < world; ++i)
            state_->ranks[i]->join_engram();
        throw;
    }
}
std::span<const float> TargetModel::logits(i32 rank, std::span<const i32> rows) {
    const TargetScoreRange all{0, rows.size()};
    launch_logits(rank, rows, {&all, 1}, {}, false);
    return read_logits(rank);
}
float* TargetModel::launch_logits(i32 rank, std::span<const i32> rows,
                                  std::span<const TargetScoreRange> ranges,
                                  std::span<const OrdinarySample> ord, bool verify) {
    if (state_->parallel.tp > 1)
        return state_->launch_tp_logits(rows, ranges, ord, verify);
    return state_->ranks[rank]->launch_logits(rows, ranges, ord, verify);
}
std::span<const float> TargetModel::read_logits(i32 rank) {
    const auto& r = *state_->ranks[rank];
    if (r.scores_pending)
        r.stream.synchronize();
    if (r.score_count == 0)
        return {};
    return {reinterpret_cast<const float*>(as<const uint8_t*>(r.host_scores.get()) +
                                           (as<sz>(kBatch) * 4)),
            r.score_count};
}
std::span<const i32> TargetModel::read_samples(i32 rank) const {
    const auto& r = *state_->ranks[rank];
    if (r.sample_count == 0)
        return {};
    return {as<const PinnedSamples*>(r.host_samples.get())->tokens.data(), r.sample_count};
}
std::span<const float> TargetModel::read_sample_logits(SampleLogitSlice slice) {
    auto& r = *state_->ranks[slice.rank];
    constexpr sz bytes = sz{kV} * 4;
    const DeviceGuard g(r.dev);
    if (!r.fb_scores)
        r.fb_scores = alloc_pinned(bytes);
    const auto* bf16 = ptr<uint16_t>(r.s_bf16) + (as<sz>(slice.offset) * kV);
    ck(widen_target_scores(bf16, ptr<float>(r.s_log), 1, r.stream.get()));
    copy_d2h(r.fb_scores.get(), bytes, r.s_log.data(), r.stream.get()), r.stream.synchronize();
    return {as<const float*>(r.fb_scores.get()), kV};
}
void TargetModel::commit(i32 rank, std::span<const i32> ends,
                         std::span<const TargetContext> contexts) {
    if (state_->parallel.tp > 1) {
        const int world = state_->world_size;
        std::array<std::array<DraftContext, lane_limit>, kMaxRanks> pending{};
        std::array<std::span<const DraftContext>, kMaxRanks> spans{};
        std::array<DraftModel*, kMaxRanks> drafts{};
        const bool has_draft = state_->ranks[0]->draft != nullptr;
        cudaGraphExec_t ctx_exec = nullptr;
        const auto d_span = std::span(drafts).first(as<sz>(world));
        const auto s_span = std::span(spans).first(as<sz>(world));
        if (has_draft) {
            for (int rk = 0; rk < world; ++rk) {
                auto& r = *state_->ranks[rk];
                sz count = 0;
                for (const auto& c : contexts) {
                    if (c.count == 0)
                        continue;
                    const i32 skip = std::max(c.count - draft_window, 0);
                    const auto ret = r.attn.upper.retained_row(c.row + skip);
                    std::array<const void*, 3> views{};
                    for (sz t = 0; t < 3; ++t)
                        views[t] = r.work.taps[t].bytes() + (as<sz>(ret) * kRow);
                    pending[rk][count++] = {views, c.lane, c.position + skip, c.count - skip};
                }
                spans[rk] = {pending[rk].data(), count}, drafts[rk] = r.draft.get();
            }
            ctx_exec = DraftModel::prepare_tp_record_context(
                d_span, s_span, state_->ranks[0]->gstorage.has_value());
        }
        if (state_->try_tp_attn_commit_graph(ends, ctx_exec)) {
            if (has_draft && ctx_exec == nullptr)
                DraftModel::record_context_tp(d_span, s_span, false);
            return;
        }
        for (int rk = 0; rk < world; ++rk) {
            auto& r = *state_->ranks[rk];
            const DeviceGuard g(r.dev);
            r.attn.commit(ends, r.stream.get());
        }
        if (has_draft) {
            if (ctx_exec != nullptr)
                DraftModel::launch_tp_record_context(d_span, ctx_exec);
            else
                DraftModel::record_context_tp(d_span, s_span, false);
        }
        return;
    }
    auto& r = *state_->ranks[rank];
    const DeviceGuard g(r.dev);
    if (!TargetState::try_rank_attn_commit_graph(r, ends))
        r.attn.commit(ends, r.stream.get());
    if (!r.draft)
        return;
    std::array<DraftContext, lane_limit> pending{};
    sz count = 0;
    for (const auto& c : contexts) {
        if (c.count == 0)
            continue;
        const i32 skip = std::max(c.count - draft_window, 0);
        const auto ret = r.attn.upper.retained_row(c.row + skip);
        std::array<const void*, 3> views{};
        for (sz t = 0; t < 3; ++t)
            views[t] = r.work.taps[t].bytes() + (as<sz>(ret) * kRow);
        pending[count++] = {views, c.lane, c.position + skip, c.count - skip};
    }
    r.draft->record_context({pending.data(), count});
}
void TargetModel::restore_media_root(MediaRootRestore rr) {
    const int b = state_->parallel.tp > 1 ? 0 : rr.rank;
    const int e = state_->parallel.tp > 1 ? state_->world_size : rr.rank + 1;
    for (int rk = b; rk < e; ++rk) {
        auto& s = *state_->ranks[rk];
        s.attn.restore_media_root(rr.lane, {rr.slot, rr.replay}, rr.hit, s.stream.get());
    }
}
std::vector<DraftModel*> TargetModel::draft() const {
    std::vector<DraftModel*> out(as<sz>(state_->world_size));
    for (int r = 0; r < state_->world_size; ++r)
        out[r] = state_->ranks[r]->draft.get();
    return out;
}
sz TargetModel::index_page_bytes(i32 rank) const noexcept {
    return state_->ranks[rank]->attn.index_page_bytes();
}
sz TargetModel::device_bytes() const noexcept {
    sz b = state_->engram->device_bytes() + state_->mega_ffn->bytes();
    if (state_->kv_xfer)
        b += state_->kv_xfer->device_bytes();
    for (int i = 0; i < state_->world_size; ++i)
        b += state_->ranks[i]->device_bytes();
    return b;
}
std::vector<cudaStream_t> TargetModel::streams() const {
    std::vector<cudaStream_t> out(as<sz>(state_->world_size));
    for (int r = 0; r < state_->world_size; ++r)
        out[r] = state_->ranks[r]->stream.get();
    return out;
}
void TargetModel::quiesce_kv_transfer() const {
    if (state_->kv_xfer)
        state_->kv_xfer->quiesce();
}
void TargetModel::synchronize() const {
    state_->synchronize();
}
}
