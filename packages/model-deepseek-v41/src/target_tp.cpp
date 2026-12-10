#include "sglang/model_deepseek_v41/detail/target_state.h"
#include <algorithm>
#include <stdexcept>
#include <utility>
namespace sglang::deepseek_v41 {
namespace {
using sz = size_t;
using i32 = int32_t;
constexpr int kUpper = candidate_layer, kH = hidden_width, kV = vocabulary, kLayers = target_layers,
              kRanks = dep_ranks;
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
}
void TargetState::tp_allreduce(i32 n, const SglangGpuCaptureV2* cap) const {
    std::array<void*, kRanks> bufs{};
    std::array<SglangGpuStreamV2, kRanks> sts{};
    for (int r = 0; r < kRanks; ++r)
        bufs[r] = ranks[r]->work.out.data(), sts[r] = ranks[r]->stream.get();
    SglangErrorV1 err{};
    if (gpu->comm->allreduce_bf16(group, bufs.data(), sts.data(), as<sz>(n) * kH,
                                  SGLANG_GPU_AR_NONE, cap, nullptr, &err) != 0)
        throw std::runtime_error(err.message);
}
void TargetState::enqueue_tp_body(i32 n, bool ret, const SglangGpuCaptureV2* cap) const {
    const auto& r0 = *ranks[0];
    ck(cudaEventRecord(r0.ev_fork, r0.stream.get()));
    for (int r = 1; r < kRanks; ++r) {
        const DeviceGuard gr(ranks[r]->dev);
        ck(cudaStreamWaitEvent(ranks[r]->stream.get(), r0.ev_fork, 0));
    }
    for (int r = 0; r < kRanks; ++r) {
        const DeviceGuard gr(ranks[r]->dev);
        ranks[r]->embed_tokens(n, {});
    }
    for (i32 l = 0; l < kLayers; ++l) {
        if (l == 1 || l == 14)
            for (int r = 0; r < kRanks; ++r)
                engram->apply_rank_p2p(l,
                                       {
                                           ranks[r]->work.hist_ptr(),
                                           ranks[r]->work.res.data(),
                                           n,
                                           ranks[r]->stream.get(),
                                           nullptr,
                                       },
                                       r);
        const bool fp = l > 0 && target_can_fuse_ffn_post({l - 1, n, true, r0.draft != nullptr});
        for (int r = 0; r < kRanks; ++r) {
            const DeviceGuard gr(ranks[r]->dev);
            ranks[r]->forward_attn(l, n, true, ret, fp);
        }
        tp_allreduce(n, cap);
        for (int r = 0; r < kRanks; ++r) {
            const DeviceGuard gr(ranks[r]->dev);
            ranks[r]->prepare_ffn(l, n);
            mega_ffn->enqueue_rank_capture(l, r, ranks[r]->make_ffn(l, n));
        }
        tp_allreduce(n, cap);
        if (!target_can_fuse_ffn_post({l, n, true, r0.draft != nullptr})) {
            const bool solo = l + 1 == 1 || l + 1 == 14 || l + 1 == kLayers;
            for (int r = 0; r < kRanks; ++r) {
                const DeviceGuard gr(ranks[r]->dev);
                ck(mhc_post(ranks[r]->work.out.data(), ranks[r]->work.res.data(),
                            ptr<float>(ranks[r]->work.fmix), ranks[r]->work.res.data(), n, kH,
                            ranks[r]->stream.get(), solo));
            }
        }
    }
    for (int r = 1; r < kRanks; ++r) {
        const DeviceGuard gr(ranks[r]->dev);
        ck(cudaEventRecord(ranks[r]->ev_join, ranks[r]->stream.get()));
        const DeviceGuard g0(r0.dev);
        ck(cudaStreamWaitEvent(r0.stream.get(), ranks[r]->ev_join, 0));
    }
}
TpGraphExec TargetState::capture_tp_full(i32 n, bool ret) const {
    for (int r = 0; r < kRanks; ++r)
        for (i32 l = 0; l < kLayers; ++l)
            mega_ffn->prepare_capture(l, r, ranks[r]->make_ffn(l, n));
    const auto& r0 = *ranks[0];
    CaptureCounter cnt{};
    const SglangGpuCaptureV2 cap{n, &cnt, &record_ar_cb};
    const DeviceGuard g0(r0.dev);
    if (cudaStreamBeginCapture(r0.stream.get(), cudaStreamCaptureModeThreadLocal) != cudaSuccess)
        return {};
    std::exception_ptr fail;
    try {
        enqueue_tp_body(n, ret, &cap);
    } catch (...) {
        fail = std::current_exception();
    }
    cudaGraph_t graph = nullptr;
    const auto end = cudaStreamEndCapture(r0.stream.get(), &graph);
    if (fail) {
        if (graph != nullptr)
            static_cast<void>(cudaGraphDestroy(graph));
        std::rethrow_exception(fail);
    }
    if (end != cudaSuccess)
        return {};
    cudaGraphExec_t raw = nullptr;
    const auto inst = cudaGraphInstantiateWithFlags(&raw, graph, 0);
    ck(cudaGraphDestroy(graph));
    if (inst != cudaSuccess)
        return {};
    std::shared_ptr<std::remove_pointer_t<cudaGraphExec_t>> exec{
        raw, [d = r0.dev](cudaGraphExec_t e) {
            int prev = -1;
            if (cudaGetDevice(&prev) == cudaSuccess && cudaSetDevice(d) == cudaSuccess)
                static_cast<void>(cudaGraphExecDestroy(e)), static_cast<void>(cudaSetDevice(prev));
        }};
    return {std::move(exec), cnt.total, cnt.twoshot};
}
void TargetState::prepare_tp_graphs(i32 max_rows, bool capture, bool ret_verify) {
    tp_graphs.clear();
    for (auto& r : ranks) {
        const DeviceGuard g(r->dev);
        r->stream.synchronize(), r->ret_verify = ret_verify, r->gcap = max_rows,
                                 r->gstorage.reset();
        if (max_rows > 0)
            r->attn.reserve_retained_decode(max_rows);
    }
    if (max_rows == 0 || (!capture && !ret_verify))
        return;
    if (capture)
        for (auto& r : ranks) {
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
            for (auto& r : ranks) {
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
        for (auto& r : ranks)
            r->gstorage = r->graph_size();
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
    for (const auto& r : ranks)
        if (!r->gstorage || r->gstorage != r->graph_size())
            return false;
    const auto& rec = p.ret_dec[0] ? p.tp_bkt->graph_ret : p.tp_bkt->graph;
    if (rec.exec == nullptr)
        return false;
    for (int i = 0; i < kRanks; ++i)
        mega_ffn->set_req_rows(i, ranks[i]->stream.get(), ranks[i]->rows);
    const auto& r0 = *ranks[0];
    for (int r = 1; r < kRanks; ++r) {
        const DeviceGuard gr(ranks[r]->dev);
        ck(cudaEventRecord(ranks[r]->ev_sync, ranks[r]->stream.get()));
        const DeviceGuard g0(r0.dev);
        ck(cudaStreamWaitEvent(r0.stream.get(), ranks[r]->ev_sync, 0));
    }
    const DeviceGuard g0(r0.dev);
    ck(cudaGraphLaunch(rec.exec.get(), r0.stream.get()));
    ck(cudaEventRecord(r0.ev_done, r0.stream.get()));
    for (int r = 1; r < kRanks; ++r) {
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
    for (i32 l = 0; l < kLayers; ++l) {
        if (l == 1 || l == 14)
            apply_engram(l);
        const auto pre_n = std::max(p.brows[0], ranks[0]->rows);
        const bool fp = l > 0 && target_can_fuse_ffn_post(
                                     {l - 1, pre_n, p.brows[0] != 0, ranks[0]->draft != nullptr});
        for (int r = 0; r < kRanks; ++r) {
            const DeviceGuard g(ranks[r]->dev);
            ranks[r]->forward_attn(l, pre_n, p.brows[0] != 0, p.ret_dec[0], fp);
        }
        const auto post_n = std::max(p.brows[0], ranks[0]->rows);
        tp_allreduce(post_n, nullptr);
        std::array<FfnRank, kRanks> ffn{};
        for (int r = 0; r < kRanks; ++r) {
            auto& s = *ranks[r];
            const DeviceGuard g(s.dev);
            s.prepare_ffn(l, post_n);
            ffn[r] = {
                &s.layers[l].weights,
                &s.ffn,
                s.dev,
                s.stream.get(),
                s.rows,
                s.work.in.data(),
                s.work.out.data(),
                s.has_img ? ptr<uint16_t>(s.img_rows) : nullptr,
                l < kUpper ? as<int>(s.work.out.size() / kRow) : 0,
            };
        }
        mega_ffn->forward(l, ffn);
        tp_allreduce(post_n, nullptr);
        if (!target_can_fuse_ffn_post({l, post_n, p.brows[0] != 0, ranks[0]->draft != nullptr})) {
            const bool solo = l + 1 == 1 || l + 1 == 14 || l + 1 == kLayers;
            for (int r = 0; r < kRanks; ++r) {
                const auto& s = *ranks[r];
                const DeviceGuard g(s.dev);
                ck(mhc_post(s.work.out.data(), s.work.res.data(), ptr<float>(s.work.fmix),
                            s.work.res.data(), post_n, kH, s.stream.get(), solo));
            }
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
    for (int r = 0; r < kRanks; ++r) {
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
    }
    const DeviceGuard g0(r0.dev);
    for (int r = 1; r < kRanks; ++r)
        ck(cudaStreamWaitEvent(r0.stream.get(), ranks[r]->ev_vocab, 0));
    ck(gather_vocab_shards(sh, r0.s_bf16.data(), as<i32>(sel.size()), (kV / kRanks) * 2,
                           r0.stream.get()));
    ck(cudaEventRecord(r0.ev_vocab_done, r0.stream.get()));
    return r0.finish_logits(st, as<i32>(sel.size()), ranges, ord, verify);
}
void TargetState::prepare_tp_attention(const TargetAttentionSpec& b, bool pure_graph) {
    if (pure_graph && ranks[0]->gstorage) {
        const bool stale = std::ranges::any_of(
            ranks, [](const auto& r) { return !r->gstorage || r->gstorage != r->graph_size(); });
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
    for (auto& r : ranks) {
        const DeviceGuard g(r->dev);
        r->select_work(p.tp_bkt != nullptr);
        r->attn.prepare(b.lanes, r->stream.get(), p.brows[0], p.tp_bkt != nullptr);
    }
    p.valid = true, prep = p;
}
}
