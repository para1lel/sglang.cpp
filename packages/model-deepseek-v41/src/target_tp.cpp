#include "sglang/model_deepseek_v41/detail/target_state.h"
#include <algorithm>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <utility>
namespace sglang::deepseek_v41 {
namespace {
using sz = size_t;
using i32 = int32_t;
constexpr int kUpper = candidate_layer, kH = hidden_width, kV = vocabulary, kLayers = target_layers,
              kMaxRanks = max_ranks;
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
struct CaptureCounter {
    mutable int64_t total = 0, twoshot = 0;
};
void record_ar_cb(const void* ctx, int32_t two_shot) noexcept {
    if (ctx == nullptr)
        return;
    const auto& c = *static_cast<const CaptureCounter*>(ctx);
    ++c.total;
    if (two_shot != 0)
        ++c.twoshot;
}
constexpr sz align16(sz n) noexcept {
    return (n + 15U) & ~sz{15U};
}
struct TpEagerFfnSpec {
    i32 layer, post_n, brow;
    bool fused_ffn;
};
FfnRank prepare_tp_eager_ffn(TargetRankState& s, const MegaMoeWorkspace* mega_ffn,
                             TpEagerFfnSpec sp) {
    const DeviceGuard g(s.dev);
    bool preq = false;
    if (!sp.fused_ffn) {
        if (mega_ffn != nullptr && sp.brow == 0 && sp.post_n == s.rows &&
            sp.post_n <= mega_ffn->round_cap())
            preq = s.prepare_ffn_fp8(sp.layer, sp.post_n, mega_ffn->fp8_stage(s.rank, false));
        else
            s.prepare_ffn(sp.layer, sp.post_n);
    }
    return {
        &s.layers[sp.layer].weights,
        &s.ffn,
        s.dev,
        s.stream.get(),
        s.rows,
        s.work.in.data(),
        s.work.out.data(),
        s.has_img ? ptr<uint16_t>(s.img_rows) : nullptr,
        sp.layer < kUpper ? as<int>(s.work.out.size() / kRow) : 0,
        preq,
    };
}
struct CommitLayout {
    sz o0, o1, o2, o3, total;
    i32 bkt, ts_cap;
};
CommitLayout commit_layout(i32 bkt) noexcept {
    const i32 ts = std::min(bkt, lane_limit);
    const sz o0 = 0;
    const sz o1 = o0 + align16(as<sz>(bkt) * sizeof(i32));
    const sz o2 = o1 + align16(as<sz>(bkt) * sizeof(int64_t));
    const sz o3 = o2 + align16(as<sz>(ts) * sizeof(i32));
    return {o0, o1, o2, o3, o3 + align16(as<sz>(ts) * sizeof(int64_t)), bkt, ts};
}
using TargetRanks = std::array<std::unique_ptr<TargetRankState>, kMaxRanks>;
template <class F>
std::shared_ptr<CUgraphExec_st> capture_ranks(const TargetRanks& ranks, int world, F body) {
    const auto& r0 = *ranks[0];
    return detail::capture_tp_exec(r0.dev, r0.stream.get(), [&] {
        int forked = 1;
        std::exception_ptr fail;
        try {
            ck(cudaEventRecord(r0.ev_fork, r0.stream.get()));
            for (; forked < world; ++forked) {
                const auto& r = *ranks[forked];
                const DeviceGuard gr(r.dev);
                ck(cudaStreamWaitEvent(r.stream.get(), r0.ev_fork, 0));
            }
            body();
        } catch (...) {
            fail = std::current_exception();
            for (int r = 0; r < forked; ++r)
                ranks[r]->join_engram();
        }
        for (int r = 1; r < forked; ++r) {
            try {
                const DeviceGuard gr(ranks[r]->dev);
                ck(cudaEventRecord(ranks[r]->ev_join, ranks[r]->stream.get()));
                const DeviceGuard g0(r0.dev);
                ck(cudaStreamWaitEvent(r0.stream.get(), ranks[r]->ev_join, 0));
            } catch (...) {
                if (!fail)
                    fail = std::current_exception();
            }
        }
        if (fail)
            std::rethrow_exception(fail);
    });
}
void enqueue_rank_attn_commit(const TargetRankState& sr, CommitLayout lay) {
    const DeviceGuard gr(sr.dev);
    auto* const s = sr.stream.get();
    const auto* d = sr.tp_commit_dev.bytes();
    const auto* pws = reinterpret_cast<const i32*>(d + lay.o0);
    const auto* pwd = reinterpret_cast<const int64_t*>(d + lay.o1);
    const auto* pts = reinterpret_cast<const i32*>(d + lay.o2);
    const auto* ptd = reinterpret_cast<const int64_t*>(d + lay.o3);
    ck(copy_cache_rows_layers(
        sr.attn.work.staged_window.data(), pws, pwd, sr.attn.ring.data(), lay.bkt, swa_row_bytes,
        kLayers, as<int64_t>(lay.bkt) * swa_row_bytes,
        as<int64_t>(sr.attn.cursors.size()) * attention_window * swa_row_bytes, s));
    for (sz o = 0; o + 1 < sr.attn.owners.size(); ++o)
        ck(copy_cache_rows(sr.attn.work.tails[o].data(), pts, ptd, sr.attn.owners[o].saved.data(),
                           lay.ts_cap, head_width * 4, s)),
            ck(copy_cache_rows(sr.attn.work.tail_gates[o].data(), pts, ptd,
                               sr.attn.owners[o].saved_gates.data(), lay.ts_cap, head_width * 4,
                               s));
}
std::shared_ptr<CUgraphExec_st> capture_tp_attn_commit(const TargetRanks& ranks, int world,
                                                       CommitLayout lay) {
    return capture_ranks(ranks, world, [&] {
        for (int r = 0; r < world; ++r)
            enqueue_rank_attn_commit(*ranks[r], lay);
    });
}
std::shared_ptr<CUgraphExec_st> capture_rank_attn_commit(const TargetRankState& sr,
                                                         CommitLayout lay) {
    return detail::capture_tp_exec(sr.dev, sr.stream.get(),
                                   [&] { enqueue_rank_attn_commit(sr, lay); });
}
struct TpCommitHost {
    std::array<i32, 384> ws{};
    std::array<int64_t, 384> wd{};
    std::array<i32, lane_limit> ts{};
    std::array<int64_t, lane_limit> td{};
};
bool fill_tp_commit_host(const TargetAttention& att, std::span<const i32> ends, i32 bkt,
                         CommitLayout lay, TpCommitHost& h) {
    h.ws.fill(-1), h.wd.fill(-1), h.ts.fill(-1), h.td.fill(-1);
    sz wn = 0;
    sz tn = 0;
    for (sz i = 0; i < ends.size(); ++i) {
        const auto& l = att.plan.lanes[i];
        const auto end = ends[i];
        if (end < l.request.earliest_commit || end > l.request.end)
            throw std::invalid_argument("Invalid target attention commit position");
        const int64_t rbase = as<int64_t>(l.request.slot) * attention_window;
        for (i32 p = std::max(l.request.begin, end - attention_window); p < end; ++p) {
            if (wn >= as<sz>(bkt))
                return false;
            h.ws[wn] = l.window_base + p - l.window_first,
            h.wd[wn] = rbase + (p % attention_window), ++wn;
        }
        if (end % 2 != 0 && end - 1 >= l.tail_first) {
            if (tn >= as<sz>(lay.ts_cap))
                return false;
            h.ts[tn] = l.tail_base + ((end - 1 - l.tail_first) / 2), h.td[tn] = l.request.slot,
            ++tn;
        }
    }
    return true;
}
template <class F> void par_ranks(const RankLaunchPool* pool, int world, const F& fn) {
    RankLaunchPool::dispatch(
        pool, world, [](int r, const void* p) { (*static_cast<const F*>(p))(r); }, &fn);
}
void copy_extra_handoff(const TargetRankState& sr, const uint8_t* stg_tok, const uint8_t* stg_hist,
                        i32 row_off, i32 extra, cudaStream_t s) {
    if (extra <= 0)
        return;
    copy_h2d(sr.work.ids_ptr() + row_off, as<sz>(extra) * 4, stg_tok, s);
    copy_h2d(sr.work.hist_ptr() + (as<sz>(row_off) * engram_lookbacks),
             as<sz>(extra) * engram_lookbacks * 4, stg_hist, s);
}
}
void TargetState::query_mnnvl_handles() {
    mnnvl = {};
    if (parallel.tp <= 1 || gpu == nullptr || gpu->control == nullptr || group == nullptr)
        return;
    struct Sink {
        SglangGpuMnnvlHandlesV2* out = nullptr;
        bool ok = false;
    } sink{&mnnvl, false};
    const auto cb = [](void* ctx, SglangStringV1 bytes) noexcept -> int32_t {
        auto& s = *static_cast<Sink*>(ctx);
        if (bytes.size != sizeof(SglangGpuMnnvlHandlesV2))
            return -1;
        std::memcpy(s.out, bytes.data, sizeof(SglangGpuMnnvlHandlesV2));
        s.ok = true;
        return 0;
    };
    int32_t avail = 0;
    SglangErrorV1 err{};
    if (gpu->control(gpu_ctx, group, SGLANG_GPU_CTRL_MNNVL_HANDLES, nullptr, 0, cb, &sink, &avail,
                     &err) != 0 ||
        !sink.ok || avail == 0 || mnnvl.num_ranks != parallel.tp)
        mnnvl = {};
}
bool TargetState::can_fuse_ar_mhc(i32 n) const noexcept {
    return mnnvl.num_ranks == parallel.tp && mhc_ar_shifted_supported(n) &&
           as<sz>(n) * as<sz>(parallel.tp - 1) * kRow <= mnnvl.buffer_size_bytes;
}
void TargetState::tp_allreduce(i32 n, const SglangGpuCaptureV2* cap) const {
    std::array<void*, kMaxRanks> bufs{};
    std::array<SglangGpuStreamV2, kMaxRanks> sts{};
    for (int r = 0; r < world_size; ++r)
        bufs[r] = ranks[r]->work.out.data(), sts[r] = ranks[r]->stream.get();
    SglangErrorV1 err{};
    if (gpu->comm->allreduce_bf16(group, bufs.data(), sts.data(), as<sz>(n) * kH,
                                  SGLANG_GPU_AR_NONE, cap, nullptr, &err) != 0)
        throw std::runtime_error(err.message);
}
bool TargetState::try_tp_ar_ffn_prep(i32 l, i32 n, const SglangGpuCaptureV2* cap) const {
    if (!can_fuse_ar_mhc(n))
        return false;
    for (int r = 0; r < world_size; ++r)
        if (ranks[r]->layers[l].ffn.packed == nullptr)
            return false;
    par_ranks(pool.get(), world_size, [&](int r) {
        auto& sr = *ranks[r];
        const DeviceGuard gr(sr.dev);
        if (!mhc_ar_shifted_post(sr.layers[l].ffn,
                                 {
                                     sr.work.res.data(),
                                     ptr<float>(sr.work.amix),
                                     ptr<float>(sr.work.fmix),
                                     sr.work.in.data(),
                                     n,
                                     sr.stream.get(),
                                 },
                                 sr.work.out.data(), sr.work.res.data(), mnnvl, r))
            throw std::logic_error("Unexpected fused AR+mHC FFN failure");
    });
    if (cap != nullptr && cap->record != nullptr)
        cap->record(cap->ctx, 0);
    return true;
}
bool TargetState::try_tp_ar_attn_prep(i32 l, i32 n, const SglangGpuCaptureV2* cap) const {
    if (!can_fuse_ar_mhc(n))
        return false;
    for (int r = 0; r < world_size; ++r)
        if (ranks[r]->layers[l].attention.packed == nullptr)
            return false;
    par_ranks(pool.get(), world_size, [&](int r) {
        auto& sr = *ranks[r];
        const DeviceGuard gr(sr.dev);
        if (!mhc_ar_shifted_post(sr.layers[l].attention,
                                 {
                                     sr.work.res.data(),
                                     ptr<float>(sr.work.fmix),
                                     ptr<float>(sr.work.amix),
                                     sr.work.in.data(),
                                     n,
                                     sr.stream.get(),
                                 },
                                 sr.work.out.data(), sr.work.res.data(), mnnvl, r))
            throw std::logic_error("Unexpected fused AR+mHC attention failure");
    });
    if (cap != nullptr && cap->record != nullptr)
        cap->record(cap->ctx, 0);
    return true;
}
void TargetState::enqueue_tp_body(i32 n, bool ret, const SglangGpuCaptureV2* cap) const {
    const auto& r0 = *ranks[0];
    for (int r = 0; r < world_size; ++r) {
        const DeviceGuard gr(ranks[r]->dev);
        ranks[r]->prefetch_engram(n);
        ranks[r]->embed_tokens(n, {});
    }
    bool pending_ffn_ar = false;
    for (i32 l = 0; l < kLayers; ++l) {
        if (l == 1 || l == 14)
            for (int r = 0; r < world_size; ++r)
                ranks[r]->apply_engram(l, nullptr, n);
        if (pending_ffn_ar) {
            if (!try_tp_ar_attn_prep(l, n, cap))
                throw std::logic_error("Deferred fused AR+mHC attention unavailable");
            for (int r = 0; r < world_size; ++r) {
                const DeviceGuard gr(ranks[r]->dev);
                ranks[r]->attn.forward_layer(l,
                                             {ranks[r]->work.in.data(), ranks[r]->work.out.data()},
                                             ranks[r]->stream.get(), ret);
            }
            pending_ffn_ar = false;
        } else {
            const bool fp =
                l > 0 && target_can_fuse_ffn_post({l - 1, n, true, r0.draft != nullptr});
            for (int r = 0; r < world_size; ++r) {
                const DeviceGuard gr(ranks[r]->dev);
                ranks[r]->forward_attn(l, n, true, ret, fp);
            }
        }
        const bool fused_ffn = try_tp_ar_ffn_prep(l, n, cap);
        if (!fused_ffn)
            tp_allreduce(n, cap);
        for (int r = 0; r < world_size; ++r) {
            const DeviceGuard gr(ranks[r]->dev);
            const bool preq = !fused_ffn && ranks[r]->prepare_ffn_fp8(l, n, mega_ffn->fp8_stage(r));
            mega_ffn->enqueue_rank_capture(l, r, ranks[r]->make_ffn(l, n), MegaMoePass::target,
                                           preq);
        }
        const bool fuse_next = target_can_fuse_ffn_post({l, n, true, r0.draft != nullptr});
        if (fuse_next && can_fuse_ar_mhc(n) &&
            ranks[0]->layers[l + 1].attention.packed != nullptr) {
            pending_ffn_ar = true;
            continue;
        }
        tp_allreduce(n, cap);
        if (!fuse_next) {
            const bool solo = l + 1 == 1 || l + 1 == 14 || l + 1 == kLayers;
            for (int r = 0; r < world_size; ++r) {
                const DeviceGuard gr(ranks[r]->dev);
                ck(mhc_post(ranks[r]->work.out.data(), ranks[r]->work.res.data(),
                            ptr<float>(ranks[r]->work.fmix), ranks[r]->work.res.data(), n, kH,
                            ranks[r]->stream.get(), solo));
            }
        }
    }
}
TpGraphExec TargetState::capture_tp_full(i32 n, bool ret) const {
    for (int r = 0; r < world_size; ++r)
        for (i32 l = 0; l < kLayers; ++l)
            mega_ffn->prepare_capture(l, r, ranks[r]->make_ffn(l, n));
    CaptureCounter cnt{};
    const SglangGpuCaptureV2 cap{n, &cnt, &record_ar_cb};
    auto exec = capture_ranks(ranks, world_size, [&] { enqueue_tp_body(n, ret, &cap); });
    return {std::move(exec), cnt.total, cnt.twoshot};
}
void TargetState::prepare_tp_graphs(i32 max_rows, bool capture, bool ret_verify) {
    synchronize();
    tp_graphs.clear(), tp_commit_graphs.clear();
    for (int i = 0; i < world_size; ++i) {
        auto& r = ranks[i];
        const DeviceGuard g(r->dev);
        r->ret_verify = ret_verify, r->gcap = max_rows, r->gstorage.reset();
        if (max_rows > 0)
            r->attn.reserve_retained_decode(max_rows);
    }
    if (max_rows == 0 || (!capture && !ret_verify))
        return;
    if (capture)
        for (int i = 0; i < world_size; ++i) {
            auto& r = ranks[i];
            const DeviceGuard g(r->dev);
            auto* const s = r->stream.get();
            r->select_work(true), r->attn.prepare({}, s, max_rows, true),
                r->reserve_compute(max_rows, {});
            if (r->ffn.routing.size() < as<sz>(max_rows) * 6 * 8)
                MegaMoeWorkspace::reserve_routes(r->make_ffn(0, max_rows));
        }
    for (const auto lim : target_graph_widths) {
        const i32 n = std::min(lim, max_rows);
        TpDecodeBucket bkt{};
        bkt.rows = n, bkt.retained_decode = ranks[0]->attn.supports_retained_decode(n);
        if (capture) {
            for (int i = 0; i < world_size; ++i) {
                auto& r = ranks[i];
                const DeviceGuard g(r->dev);
                r->attn.prepare({}, r->stream.get(), n, true);
            }
            if (bkt.retained_decode)
                bkt.graph_ret = capture_tp_full(n, true);
            if (!bkt.graph_ret.exec)
                bkt.graph = capture_tp_full(n, false);
        }
        tp_graphs.push_back(std::move(bkt));
        if (n == max_rows)
            break;
    }
    if (capture)
        for (int i = 0; i < world_size; ++i)
            ranks[i]->gstorage = ranks[i]->graph_size();
}
const TpDecodeBucket* TargetState::pick_tp_bucket(const TargetAttentionSpec& b, bool replay,
                                                  bool& ret) const {
    if (b.row_count == 0 || b.has_images)
        return nullptr;
    const auto it =
        std::ranges::find_if(tp_graphs, [&](const auto& g) { return g.rows >= b.row_count; });
    if (it == tp_graphs.end())
        return nullptr;
    ret = it->retained_decode &&
          ranks[0]->attn.can_replay_retained_decode(it->rows, as<sz>(b.row_count), b.lanes);
    if (ret)
        return &*it;
    if (!replay)
        return nullptr;
    const auto ord =
        std::find_if(it, tp_graphs.end(), [](const auto& g) { return g.graph.exec != nullptr; });
    return ord == tp_graphs.end() ? nullptr : &*ord;
}
bool TargetState::try_launch_tp_graph(const TargetForwardPrep& p) const {
    if (p.tp_bkt == nullptr)
        return false;
    for (int i = 0; i < world_size; ++i)
        if (!ranks[i]->gstorage || ranks[i]->gstorage != ranks[i]->graph_size())
            return false;
    const auto& rec = p.ret_dec[0] ? p.tp_bkt->graph_ret : p.tp_bkt->graph;
    if (rec.exec == nullptr)
        return false;
    for (int i = 0; i < world_size; ++i)
        mega_ffn->set_req_rows(i, ranks[i]->stream.get(), ranks[i]->rows);
    const auto& r0 = *ranks[0];
    for (int r = 1; r < world_size; ++r) {
        const DeviceGuard gr(ranks[r]->dev);
        ck(cudaEventRecord(ranks[r]->ev_sync, ranks[r]->stream.get()));
        const DeviceGuard g0(r0.dev);
        ck(cudaStreamWaitEvent(r0.stream.get(), ranks[r]->ev_sync, 0));
    }
    const DeviceGuard g0(r0.dev);
    ck(cudaGraphLaunch(rec.exec.get(), r0.stream.get()));
    ck(cudaEventRecord(r0.ev_done, r0.stream.get()));
    for (int r = 1; r < world_size; ++r) {
        const DeviceGuard gr(ranks[r]->dev);
        ck(cudaStreamWaitEvent(ranks[r]->stream.get(), r0.ev_done, 0));
    }
    if (rec.ar_total > 0) {
        const std::array<int64_t, 3> args{p.tp_bkt->rows, rec.ar_total, rec.ar_twoshot};
        SglangErrorV1 err{};
        if (gpu->control(gpu_ctx, group, SGLANG_GPU_CTRL_RECORD_REPLAY, args.data(), args.size(),
                         nullptr, nullptr, nullptr, &err) != 0)
            throw std::runtime_error(err.message);
    }
    return true;
}
void TargetState::run_tp_eager_layers(const TargetForwardPrep& p) const {
    if (ranks[0]->rows == 0)
        return;
    bool pending_ffn_ar = false;
    for (i32 l = 0; l < kLayers; ++l) {
        if (l == 1 || l == 14)
            apply_engram(l);
        const auto pre_n = std::max(p.brows[0], ranks[0]->rows);
        if (pending_ffn_ar) {
            if (!try_tp_ar_attn_prep(l, pre_n, nullptr))
                throw std::logic_error("Deferred eager fused AR+mHC attention unavailable");
            par_ranks(pool.get(), world_size, [&](int r) {
                const DeviceGuard g(ranks[r]->dev);
                ranks[r]->attn.forward_layer(l,
                                             {ranks[r]->work.in.data(), ranks[r]->work.out.data()},
                                             ranks[r]->stream.get(), p.ret_dec[0]);
            });
            pending_ffn_ar = false;
        } else {
            const bool fp = l > 0 && target_can_fuse_ffn_post({
                                         l - 1,
                                         pre_n,
                                         p.brows[0] != 0,
                                         ranks[0]->draft != nullptr,
                                     });
            par_ranks(pool.get(), world_size, [&](int r) {
                const DeviceGuard g(ranks[r]->dev);
                ranks[r]->forward_attn(l, pre_n, p.brows[0] != 0, p.ret_dec[0], fp);
            });
        }
        const auto post_n = std::max(p.brows[0], ranks[0]->rows);
        const bool fused_ffn = try_tp_ar_ffn_prep(l, post_n, nullptr);
        if (!fused_ffn)
            tp_allreduce(post_n, nullptr);
        std::array<FfnRank, kMaxRanks> ffn{};
        par_ranks(pool.get(), world_size, [&](int r) {
            ffn[r] =
                prepare_tp_eager_ffn(*ranks[r], mega_ffn.get(), {l, post_n, p.brows[0], fused_ffn});
        });
        mega_ffn->forward(l, std::span(ffn).first(as<sz>(world_size)));
        const bool fuse_next =
            target_can_fuse_ffn_post({l, post_n, p.brows[0] != 0, ranks[0]->draft != nullptr});
        if (fuse_next && can_fuse_ar_mhc(post_n) &&
            ranks[0]->layers[l + 1].attention.packed != nullptr) {
            pending_ffn_ar = true;
            continue;
        }
        tp_allreduce(post_n, nullptr);
        if (!fuse_next) {
            const bool solo = l + 1 == 1 || l + 1 == 14 || l + 1 == kLayers;
            par_ranks(pool.get(), world_size, [&](int r) {
                const auto& s = *ranks[r];
                const DeviceGuard g(s.dev);
                ck(mhc_post(s.work.out.data(), s.work.res.data(), ptr<float>(s.work.fmix),
                            s.work.res.data(), post_n, kH, s.stream.get(), solo));
            });
        }
    }
}
float* TargetState::launch_tp_logits(std::span<const i32> sel,
                                     std::span<const TargetScoreRange> ranges,
                                     std::span<const OrdinarySample> ord, bool verify) {
    auto& r0 = *ranks[0];
    auto* const st = r0.prepare_host_scores(sel, ranges, ord.size());
    if (st == nullptr)
        return nullptr;
    VocabShards sh{};
    sh.num_shards = world_size;
    par_ranks(pool.get(), world_size, [&](int r) {
        auto& sr = *ranks[r];
        if (r > 0) {
            const DeviceGuard gr(sr.dev);
            ck(cudaStreamWaitEvent(sr.stream.get(), r0.ev_vocab_done, 0));
        }
        sr.project_head(st, sel.size(), sr.s_bf16_shard.data());
        sh.ptr[r] = sr.s_bf16_shard.data();
        if (r > 0) {
            const DeviceGuard gr(sr.dev);
            ck(cudaEventRecord(sr.ev_vocab, sr.stream.get()));
        }
    });
    const DeviceGuard g0(r0.dev);
    for (int r = 1; r < world_size; ++r)
        ck(cudaStreamWaitEvent(r0.stream.get(), ranks[r]->ev_vocab, 0));
    ck(gather_vocab_shards(sh, r0.s_bf16.data(), as<i32>(sel.size()), (kV / world_size) * 2,
                           r0.stream.get()));
    ck(cudaEventRecord(r0.ev_vocab_done, r0.stream.get()));
    return r0.finish_logits(st, as<i32>(sel.size()), ranges, ord, verify);
}
void TargetState::prepare_tp_attention(const TargetAttentionSpec& b, bool pure_graph) {
    if (pure_graph && ranks[0]->gstorage) {
        const auto active = std::span(ranks).first(as<sz>(world_size));
        const bool stale = std::ranges::any_of(
            active, [](const auto& r) { return !r->gstorage || r->gstorage != r->graph_size(); });
        if (stale)
            prepare_tp_graphs(ranks[0]->gcap, true, ranks[0]->ret_verify);
    }
    TargetForwardPrep p{};
    const bool replay = pure_graph && ranks[0]->gstorage && !b.has_images && b.row_count > 0 &&
                        decode_graph_eligible(b.lanes, ranks[0]->gcap);
    bool rdec = false;
    p.tp_bkt = pick_tp_bucket(b, replay, rdec);
    p.ret_dec.fill(rdec), p.brows.fill(p.tp_bkt != nullptr ? p.tp_bkt->rows : 0);
    p.all_fused = replay && p.tp_bkt != nullptr &&
                  (rdec ? p.tp_bkt->graph_ret.exec : p.tp_bkt->graph.exec) != nullptr;
    if (!p.all_fused) {
        p.tp_bkt = nullptr, p.brows = {};
        const auto n = b.row_count;
        p.ret_dec.fill(!b.has_images && n > 0 && n <= ranks[0]->attn.retained_workspace_rows &&
                       ranks[0]->attn.can_replay_retained_decode(n, as<sz>(n), b.lanes));
    }
    par_ranks(pool.get(), world_size, [&](int i) {
        auto& r = ranks[i];
        const DeviceGuard g(r->dev);
        r->select_work(p.tp_bkt != nullptr);
        r->attn.prepare(b.lanes, r->stream.get(), p.brows[0], p.tp_bkt != nullptr);
    });
    p.valid = true, prep = p;
}
bool TargetState::can_device_handoff() const noexcept {
    if (!prep.valid || !prep.all_fused)
        return false;
    const sz hoff = ranks[0]->work.hist_off;
    for (int r = 0; r < world_size; ++r) {
        const auto& sr = *ranks[r];
        if (!sr.gstorage || sr.gstorage != sr.graph_size() || !sr.gwork)
            return false;
        if (parallel.tp > 1) {
            if (sr.work.tok_hist.data() == nullptr || sr.work.hist_off != hoff ||
                sr.work.cap < prep.brows[0])
                return false;
        } else if (prep.brows[r] > 0 &&
                   (sr.work.tok_hist.data() == nullptr || sr.work.cap < prep.brows[r])) {
            return false;
        }
    }
    if (parallel.tp > 1)
        return prep.tp_bkt != nullptr &&
               (prep.ret_dec[0] ? prep.tp_bkt->graph_ret.exec : prep.tp_bkt->graph.exec) != nullptr;
    return true;
}
static void forward_from_draft_tp(TargetState& st, const TargetForwardPrep& p,
                                  const DraftModel* draft0, const RankHandoff& ho) {
    constexpr i32 kVer = draft_block_size + 1;
    auto& r0 = *st.ranks[0];
    const i32 lanes = as<i32>(ho.anchors.size());
    const i32 extra = as<i32>(ho.extra_tokens.size());
    const i32 n_rows = (lanes * kVer) + extra;
    const auto& rec = p.ret_dec[0] ? p.tp_bkt->graph_ret : p.tp_bkt->graph;
    DraftHandoff h{};
    h.draft_tokens = lanes > 0 ? draft0->proposal_tokens_device() : nullptr;
    h.hist_off = r0.work.hist_off, h.lanes = lanes, h.padded_rows = p.brows[0],
    h.num_dsts = st.world_size;
    for (int r = 0; r < st.world_size; ++r) {
        st.ranks[r]->rows = n_rows, st.ranks[r]->has_img = false;
        h.dst_tok_hist[r] = st.ranks[r]->work.tok_hist.data();
        st.mega_ffn->set_req_rows(r, st.ranks[r]->stream.get(), n_rows);
    }
    for (int r = 1; r < st.world_size; ++r) {
        const DeviceGuard gr(st.ranks[r]->dev);
        ck(cudaEventRecord(st.ranks[r]->ev_sync, st.ranks[r]->stream.get()));
        const DeviceGuard g0(r0.dev);
        ck(cudaStreamWaitEvent(r0.stream.get(), st.ranks[r]->ev_sync, 0));
    }
    const DeviceGuard g0(r0.dev);
    const sz ab = ho.anchors.size_bytes();
    const sz tb = ho.extra_tokens.size_bytes();
    const sz hb = ho.extra_history.size_bytes();
    uint8_t* stg = ab + tb + hb > 0 ? r0.tok_staging.acquire({r0.dev, ab + tb + hb}) : nullptr;
    if (ab > 0) {
        r0.handoff_anc.reserve(r0.dev, ab), std::memcpy(stg, ho.anchors.data(), ab);
        copy_h2d(r0.handoff_anc.data(), ab, stg, r0.stream.get());
        h.anchors4 = ptr<i32>(r0.handoff_anc);
    }
    if (extra > 0)
        std::memcpy(stg + ab, ho.extra_tokens.data(), tb),
            std::memcpy(stg + ab + tb, ho.extra_history.data(), hb);
    ck(draft_handoff_tokens(h, r0.stream.get()));
    for (int r = 0; r < st.world_size; ++r)
        copy_extra_handoff(*st.ranks[r], stg + ab, stg + ab + tb, lanes * kVer, extra,
                           r0.stream.get());
    if (stg != nullptr)
        r0.tok_staging.record(r0.dev, r0.stream.get());
    ck(cudaGraphLaunch(rec.exec.get(), r0.stream.get()));
    ck(cudaEventRecord(r0.ev_done, r0.stream.get()));
    for (int r = 1; r < st.world_size; ++r) {
        const DeviceGuard gr(st.ranks[r]->dev);
        ck(cudaStreamWaitEvent(st.ranks[r]->stream.get(), r0.ev_done, 0));
    }
    if (rec.ar_total > 0) {
        const std::array<int64_t, 3> args{p.tp_bkt->rows, rec.ar_total, rec.ar_twoshot};
        SglangErrorV1 err{};
        if (st.gpu->control(st.gpu_ctx, st.group, SGLANG_GPU_CTRL_RECORD_REPLAY, args.data(),
                            args.size(), nullptr, nullptr, nullptr, &err) != 0)
            throw std::runtime_error(err.message);
    }
}
static void forward_from_draft_dp_rank(TargetState& st, const TargetForwardPrep& p, int r,
                                       const DraftModel* draft, const RankHandoff& ho) {
    constexpr i32 kVer = draft_block_size + 1;
    auto& sr = *st.ranks[r];
    const i32 lanes = as<i32>(ho.anchors.size());
    const i32 extra = as<i32>(ho.extra_tokens.size());
    sr.rows = (lanes * kVer) + extra, sr.has_img = false;
    st.mega_ffn->set_req_rows(r, sr.stream.get(), sr.rows);
    if (sr.rows > 0) {
        const DeviceGuard g(sr.dev);
        const sz ab = ho.anchors.size_bytes();
        const sz tb = ho.extra_tokens.size_bytes();
        const sz hb = ho.extra_history.size_bytes();
        auto* stg = sr.tok_staging.acquire({sr.dev, ab + tb + hb});
        DraftHandoff h{};
        if (ab > 0) {
            sr.handoff_anc.reserve(sr.dev, ab), std::memcpy(stg, ho.anchors.data(), ab);
            copy_h2d(sr.handoff_anc.data(), ab, stg, sr.stream.get());
            h.anchors4 = ptr<i32>(sr.handoff_anc);
            h.draft_tokens = draft->proposal_tokens_device();
        }
        if (extra > 0)
            std::memcpy(stg + ab, ho.extra_tokens.data(), tb),
                std::memcpy(stg + ab + tb, ho.extra_history.data(), hb);
        h.dst_tok_hist[0] = sr.work.tok_hist.data(), h.hist_off = sr.work.hist_off, h.lanes = lanes,
        h.padded_rows = p.brows[r], h.num_dsts = 1;
        ck(draft_handoff_tokens(h, sr.stream.get()));
        copy_extra_handoff(sr, stg + ab, stg + ab + tb, lanes * kVer, extra, sr.stream.get());
        sr.tok_staging.record(sr.dev, sr.stream.get());
    }
    const DecodeGraph* g = p.bkts[r] == nullptr
                               ? sr.empty_graph.get()
                               : (p.ret_dec[r] ? p.bkts[r]->graph_ret : p.bkts[r]->graph).get();
    g->launch();
}
void TargetState::forward_from_draft(std::span<DraftModel* const> drafts,
                                     std::span<const RankHandoff> handoffs) {
    const auto p = std::exchange(prep, {});
    if (parallel.tp > 1) {
        forward_from_draft_tp(*this, p, drafts[0], handoffs[0]);
        return;
    }
    par_ranks(pool.get(), world_size,
              [&](int r) { forward_from_draft_dp_rank(*this, p, r, drafts[r], handoffs[r]); });
}
bool TargetState::try_tp_attn_commit_graph(std::span<const i32> ends, cudaGraphExec_t extra_exec) {
    const auto& r0 = *ranks[0];
    if (parallel.tp <= 1 || !r0.attn.padded_decode || !r0.attn.graph_workspace || !r0.gstorage ||
        ends.size() != r0.attn.plan.lanes.size())
        return false;
    const i32 bkt = r0.attn.plan.rows();
    if (bkt <= 0 || bkt > 384 || as<sz>(bkt) != r0.attn.plan.window_sources.host.size())
        return false;
    const auto lay = commit_layout(bkt);
    const auto max_lay = commit_layout(384);
    const sz gen = r0.graph_size();
    for (int r = 0; r < world_size; ++r) {
        auto& sr = *ranks[r];
        if (!sr.attn.padded_decode || !sr.attn.graph_workspace || !sr.gstorage ||
            sr.gstorage != sr.graph_size() ||
            as<sz>(bkt) != sr.attn.plan.window_sources.host.size())
            return false;
        sr.tp_commit_dev.reserve(sr.dev, max_lay.total);
    }
    TpCommitHost host{};
    if (!fill_tp_commit_host(r0.attn, ends, bkt, lay, host))
        return false;
    auto it =
        std::ranges::find_if(tp_commit_graphs, [bkt](const auto& g) { return g.rows == bkt; });
    if (it == tp_commit_graphs.end()) {
        tp_commit_graphs.push_back({{}, bkt, 0});
        it = std::prev(tp_commit_graphs.end());
    }
    if (!it->exec || it->gen != gen) {
        it->exec = capture_tp_attn_commit(ranks, world_size, lay);
        if (!it->exec)
            return false;
        it->gen = gen;
    }
    for (int r = 0; r < world_size; ++r) {
        auto& sr = *ranks[r];
        const DeviceGuard gr(sr.dev);
        auto* h = sr.attn.staging.acquire({sr.dev, lay.total});
        std::memcpy(h + lay.o0, host.ws.data(), as<sz>(bkt) * sizeof(i32));
        std::memcpy(h + lay.o1, host.wd.data(), as<sz>(bkt) * sizeof(int64_t));
        std::memcpy(h + lay.o2, host.ts.data(), as<sz>(lay.ts_cap) * sizeof(i32));
        std::memcpy(h + lay.o3, host.td.data(), as<sz>(lay.ts_cap) * sizeof(int64_t));
        copy_h2d(sr.tp_commit_dev.data(), lay.total, h, sr.stream.get());
        sr.attn.staging.record(sr.dev, sr.stream.get());
        if (r > 0) {
            ck(cudaEventRecord(sr.ev_sync, sr.stream.get()));
            const DeviceGuard g0(r0.dev);
            ck(cudaStreamWaitEvent(r0.stream.get(), sr.ev_sync, 0));
        }
    }
    const DeviceGuard g0(r0.dev);
    ck(cudaGraphLaunch(it->exec.get(), r0.stream.get()));
    if (extra_exec != nullptr)
        ck(cudaGraphLaunch(extra_exec, r0.stream.get()));
    ck(cudaEventRecord(r0.ev_done, r0.stream.get()));
    for (int r = 1; r < world_size; ++r) {
        const DeviceGuard gr(ranks[r]->dev);
        ck(cudaStreamWaitEvent(ranks[r]->stream.get(), r0.ev_done, 0));
    }
    for (int r = 0; r < world_size; ++r) {
        auto& att = ranks[r]->attn;
        for (sz i = 0; i < ends.size(); ++i)
            att.cursors[att.plan.lanes[i].request.slot] = {
                ends[i],
                att.plan.lanes[i].request.swa_floor,
                att.plan.lanes[i].request.prefix_hit,
            };
    }
    return true;
}
bool TargetState::try_rank_attn_commit_graph(TargetRankState& sr, std::span<const i32> ends) {
    if (!sr.attn.padded_decode || !sr.attn.graph_workspace || !sr.gstorage ||
        *sr.gstorage != sr.graph_size() || ends.size() != sr.attn.plan.lanes.size())
        return false;
    const i32 bkt = sr.attn.plan.rows();
    if (bkt <= 0 || bkt > 384 || as<sz>(bkt) != sr.attn.plan.window_sources.host.size())
        return false;
    const auto lay = commit_layout(bkt);
    const auto max_lay = commit_layout(384);
    sr.tp_commit_dev.reserve(sr.dev, max_lay.total);
    TpCommitHost host{};
    if (!fill_tp_commit_host(sr.attn, ends, bkt, lay, host))
        return false;
    const sz gen = sr.graph_size();
    auto it =
        std::ranges::find_if(sr.rank_commit_graphs, [bkt](const auto& g) { return g.rows == bkt; });
    if (it == sr.rank_commit_graphs.end()) {
        sr.rank_commit_graphs.push_back({{}, bkt, 0});
        it = std::prev(sr.rank_commit_graphs.end());
    }
    if (!it->exec || it->gen != gen) {
        it->exec = capture_rank_attn_commit(sr, lay);
        if (!it->exec)
            return false;
        it->gen = gen;
    }
    auto* h = sr.attn.staging.acquire({sr.dev, lay.total});
    std::memcpy(h + lay.o0, host.ws.data(), as<sz>(bkt) * sizeof(i32));
    std::memcpy(h + lay.o1, host.wd.data(), as<sz>(bkt) * sizeof(int64_t));
    std::memcpy(h + lay.o2, host.ts.data(), as<sz>(lay.ts_cap) * sizeof(i32));
    std::memcpy(h + lay.o3, host.td.data(), as<sz>(lay.ts_cap) * sizeof(int64_t));
    copy_h2d(sr.tp_commit_dev.data(), lay.total, h, sr.stream.get());
    sr.attn.staging.record(sr.dev, sr.stream.get());
    ck(cudaGraphLaunch(it->exec.get(), sr.stream.get()));
    for (sz i = 0; i < ends.size(); ++i)
        sr.attn.cursors[sr.attn.plan.lanes[i].request.slot] = {
            ends[i],
            sr.attn.plan.lanes[i].request.swa_floor,
            sr.attn.plan.lanes[i].request.prefix_hit,
        };
    return true;
}
}
