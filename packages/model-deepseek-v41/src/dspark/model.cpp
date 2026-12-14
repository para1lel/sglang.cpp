#include "sglang/model_deepseek_v41/attention.h"
#include "sglang/model_deepseek_v41/detail/rank_pool.h"
#include "sglang/model_deepseek_v41/runtime.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
namespace sglang::deepseek_v41 {
namespace {
using namespace detail;
constexpr size_t kBkt = 7;
constexpr int32_t kLayers = draft_layers, kBlk = draft_block_size, kNoise = 128799, kHead = kLayers,
                  kSample = kHead + 1;
constexpr float kScale = 0.0441941738F;
struct TpGraphRec {
    std::shared_ptr<CUgraphExec_st> exec;
    int64_t ar_total = 0, ar_twoshot = 0;
};
struct CaptureCounter {
    mutable int64_t total = 0, twoshot = 0;
};
void record_ar_cb(const void* ctx, int32_t ts) {
    const auto& c = *static_cast<const CaptureCounter*>(ctx);
    ++c.total, c.twoshot += static_cast<int64_t>(ts != 0);
}
void ck(cudaError_t r) {
    check_cuda(r);
}
template <class T> constexpr size_t sz(T v) noexcept {
    return static_cast<size_t>(v);
}
template <class T> constexpr int32_t i32(T v) noexcept {
    return static_cast<int32_t>(v);
}
template <class T> T* ptr(const DeviceBuffer& b) {
    return static_cast<T*>(b.data());
}
template <class... Bs> size_t total_bytes(const Bs&... bs) noexcept {
    return (bs.size() + ...);
}
template <class F> void par_ranks(const RankLaunchPool* p, int n, const F& fn) {
    RankLaunchPool::dispatch(
        p, n, [](int r, const void* c) { (*static_cast<const F*>(c))(r); }, &fn);
}
template <class T> struct Pinned {
    void reserve(size_t n) {
        if (n > cap) {
            T* p = nullptr;
            const size_t alloc = std::max(n, cap * 2);
            ck(cudaMallocHost(reinterpret_cast<void**>(&p), alloc * sizeof(T))),
                buf = {p, [](T* x) { static_cast<void>(cudaFreeHost(x)); }}, cap = alloc;
        }
    }
    std::shared_ptr<T> buf;
    size_t cap = 0;
};
struct DraftStage {
    DraftStage(const RankWeights& w, int32_t rank, const std::string& p, size_t lanes)
        : wq_a(w.at(p + ".attn.wq_a.weight")), wq_b(w.at(p + ".attn.wq_b.weight")),
          wkv(w.at(p + ".attn.wkv.weight")), wo_a(w.at(p + ".attn.wo_a.weight")),
          wo_b(w.at(p + ".attn.wo_b.weight")), q_norm(w.at(p + ".attn.q_norm.weight")),
          kv_norm(w.at(p + ".attn.kv_norm.weight")),
          sink(static_cast<const float*>(w.at(p + ".attn.attn_sink").data)),
          amhc(load_mhc(w, p, MhcBranch::attention)), fmhc(load_mhc(w, p, MhcBranch::ffn)),
          ffn(load_ffn(w, p, rank)), ring(w.device(), lanes * draft_window * swa_row_bytes) {
        if (const auto* fw = w.find(p + ".attn.wkv_qa.weight"); fw != nullptr)
            wkv_qa = *fw;
    }
    Matrix wq_a, wq_b, wkv, wkv_qa{}, wo_a, wo_b, q_norm, kv_norm;
    const float* sink;
    MhcWeights amhc, fmhc;
    FfnWeights ffn;
    DeviceBuffer ring;
};
using ContextRange = std::pair<int32_t, int32_t>;
bool ctx_ready(ContextRange c, int32_t pos) noexcept {
    return pos >= 0 && pos < max_positions &&
           ((pos == 0 && c.second < 0) ||
            (c.second == pos && c.first <= std::max(0, pos - draft_window)));
}
struct DraftGraphBucket {
    int32_t lanes = 0;
    std::array<std::unique_ptr<DecodeGraph>, kSample + 1> proposal;
    std::array<bool, kHead + 1> switched{};
    std::unique_ptr<DecodeGraph> verification;
};
}
struct DraftModelState {
    DraftModelState(const RankWeights& w, FfnWorkspace& ws, DraftPlacement pl, cudaStream_t s)
        : rank(pl.rank), dev(w.device()), tp_size(pl.tp_size),
          local_heads(query_heads / pl.tp_size), local_groups(draft_output_groups / pl.tp_size),
          local_out_w(local_groups * output_rank), stream(s), ffn(&ws), gpu(pl.gpu),
          gpu_ctx(pl.gpu_ctx), group(pl.group), embed(w.at("embed.weight")),
          head(w.at("head.weight")), main_proj(w.at("mtp.0.main_proj.weight")),
          wide_main_proj(main_proj), main_norm(w.at("mtp.0.main_norm.weight")),
          head_norm(w.at("mtp.2.norm.weight")), mk_embed(w.at("mtp.2.markov_head.embed.weight")),
          mk_head(w.at("mtp.2.markov_head.head.weight")),
          stages{
              DraftStage(w, pl.rank, "mtp.0", sz(pl.lanes)),
              DraftStage(w, pl.rank, "mtp.1", sz(pl.lanes)),
              DraftStage(w, pl.rank, "mtp.2", sz(pl.lanes)),
          },
          wide_proj({dev, draft_output_groups / pl.tp_size}), freqs(dev, sz(rotary_width / 2) * 4),
          ctx(sz(pl.lanes), {0, -1}), used(sz(pl.lanes)),
          meta_lay(draft_meta_layout(sz(pl.lanes))) {
        for (int32_t l = 0; l < kLayers; ++l)
            wide_w[l] = {
                stages[l].wq_a,
                stages[l].wq_b,
                stages[l].wkv,
                stages[l].wkv_qa,
                stages[l].wo_a,
                stages[l].wo_b,
                {},
            };
        std::array<float, rotary_width / 2> h{};
        fill_draft_rotary_freqs(h),
            ck(cudaMemcpy(freqs.data(), h.data(), sizeof(h), cudaMemcpyHostToDevice));
        for (auto* e : {&prop_done, &ev_sync, &ev_vocab, &ev_join})
            ck(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
    }
    ~DraftModelState() {
        if (int prev = -1;
            cudaGetDevice(&prev) == cudaSuccess && cudaSetDevice(dev) == cudaSuccess) {
            for (auto* e : {prop_done, ev_sync, ev_vocab, ev_join})
                if (e != nullptr)
                    static_cast<void>(cudaEventDestroy(e));
            static_cast<void>(cudaSetDevice(prev));
        }
    }
    DraftModelState(const DraftModelState&) = delete;
    DraftModelState& operator=(const DraftModelState&) = delete;
    DraftModelState(DraftModelState&&) = delete;
    DraftModelState& operator=(DraftModelState&&) = delete;
    template <class T> T* meta_at(size_t off) const noexcept {
        return reinterpret_cast<T*>(w_meta.bytes() + off);
    }
    void reserve_ctx(size_t n) {
        constexpr size_t jw = sz(kLayers) * hidden_width;
        cj.reserve(dev, n * jw * 2), cp.reserve(dev, n * hidden_width * 2),
            ckv.reserve(dev, n * head_width * 2), cpos.reserve(dev, n * 4),
            cslot.reserve(dev, n * 8), cq.reserve(dev, n * (jw + (jw / 32) + 64)),
            d_ctx_batch.reserve(dev, sizeof(DraftContextBatch));
    }
    void reserve_wave(size_t reqs) {
        const size_t cap = std::max(reqs, ctx.size());
        const size_t n = cap * kBlk;
        const size_t hb = n * hidden_width * 2;
        const auto res = [&](DeviceBuffer& b, size_t bytes) { b.reserve(dev, bytes); };
        meta_lay = draft_meta_layout(cap);
        res(w_meta, meta_lay.total), res(w_id, n * 4), res(w_pr, n * 4), res(w_in, hb),
            res(w_out, hb), res(w_res, hb * hc_streams), res(w_pre, n * hc_coefficients * 4),
            res(w_mix, n * hc_coefficients * 4), res(w_ql, n * query_rank * 2),
            res(w_q, n * sz(local_heads) * head_width * 2),
            res(w_at, n * sz(local_heads) * head_width * 2), res(w_kv, n * head_width * 2),
            res(w_pk, n * swa_row_bytes), res(w_go, n * sz(local_out_w) * 2);
        if (tp_size > 1)
            res(w_pb_shard, n * sz(vocabulary / tp_size) * 4);
        if (tp_size == 1 || rank == 0)
            res(w_pb, n * vocabulary * 4);
    }
    void reserve_ver(size_t n) {
        v_it.reserve(dev, n * sizeof(VerificationDraws)),
            v_rw.reserve(dev, n * (kBlk + 1) * sizeof(VerificationRow)),
            v_rs.reserve(dev, n * sizeof(DraftVerificationResult)), vh_it.reserve(n),
            vh_rs.reserve(n);
    }
    void record_ctx_tail(int32_t n) const {
        auto* const p = ptr<uint8_t>(cq);
        auto* const ks = p + (sz(n) * hidden_width);
        const bool wide = n >= prefill_projection_min_rows && n <= 384 && wide_proj.prepared();
        if (!wide || !wide_proj.try_project_1sm(wide_main_proj, {cj.data(), cp.data(), n, stream}))
            ck(linear_prefill_mxfp8(cj.data(), main_proj, cp.data(), n, p,
                                    p + (sz(n) * kLayers * hidden_width), stream, 1, 2048));
        ck(rms_norm(cp.data(), main_norm.data, cp.data(), n, hidden_width, rms_epsilon, stream));
        const bool fp8 = stages[0].wkv.format == WeightFormat::mxfp8;
        const bool wide_kv = wide && fp8;
        if (wide_kv)
            wide_proj.pack_bf16(cp.data(), n, hidden_width, stream);
        else if (fp8)
            ck(quantize_prefill_mxfp8(cp.data(), p, ks, static_cast<int64_t>(n) * hidden_width,
                                      stream));
        for (int32_t i = 0; i < kLayers; ++i) {
            const auto& st = stages[i];
            auto* kv = ptr<uint16_t>(ckv);
            if (wide_kv)
                wide_proj.project_prequant_1sm(wide_w[i].window_kv, {cp.data(), kv, n, stream});
            else
                ck(fp8 ? linear_mxfp8(p, ks, st.wkv, kv, n, stream)
                       : linear(cp.data(), st.wkv, kv, n, Scalar::bf16, Scalar::bf16, stream));
            ck(rms_norm(kv, st.kv_norm.data, kv, n, head_width, rms_epsilon, stream)),
                ck(rope(kv, ptr<float>(freqs), ptr<int32_t>(cpos), n, 1, head_width, rotary_width,
                        false, stream)),
                ck(pack(kv, ptr<int64_t>(cslot), ptr<uint8_t>(st.ring), n, CacheFormat::swa_mxfp8,
                        stream));
        }
    }
    void update_ctx_ranges(std::span<const DraftContext> list) {
        for (const auto& it : list) {
            auto& rec = ctx[it.lane];
            const int32_t end = it.first + it.count;
            rec = {std::max(rec.second == it.first ? rec.first : it.first, end - draft_window),
                   end};
        }
    }
    void upload_ctx_batch(const DraftContextBatch& batch) {
        auto* h = staging.acquire({dev, sizeof(DraftContextBatch)});
        std::memcpy(h, &batch, sizeof(DraftContextBatch)),
            copy_h2d(d_ctx_batch.data(), sizeof(DraftContextBatch), h, stream),
            staging.record(dev, stream);
    }
    void record_block(std::span<const DraftContext> list, size_t total) {
        if (const size_t idx = ctx_bkt_idx(i32(total));
            graphs_ready && list.size() <= lane_limit && idx < kCtxBkts.size()) {
            const int32_t bkt = kCtxBkts[idx];
            reserve_ctx(std::max(size_t{draft_window}, sz(bkt)));
            if (ctx_cap_ptr != cj.data()) {
                ctx_graphs = {};
                tp_ctx_graphs = {};
                ctx_cap_ptr = cj.data();
            }
            auto& slot = ctx_graphs[idx];
            if (!slot) {
                auto g = std::make_unique<DecodeGraph>(dev, stream);
                if (g->capture([&] {
                        ck(draft_context_inputs_batch_dev(ptr<DraftContextBatch>(d_ctx_batch), bkt,
                                                          cj.data(), ptr<int32_t>(cpos),
                                                          ptr<int64_t>(cslot), stream)),
                            record_ctx_tail(bkt);
                    }))
                    slot = std::move(g);
            }
            if (slot) {
                upload_ctx_batch(make_draft_ctx_batch(list)), slot->launch(),
                    update_ctx_ranges(list);
                return;
            }
        }
        reserve_ctx(std::max(size_t{draft_window}, total));
        for (size_t i = 0, off = 0; i < list.size();) {
            const auto batch = make_draft_ctx_batch(
                list.subspan(i, std::min(list.size() - i, size_t{lane_limit})));
            i += std::min(list.size() - i, size_t{lane_limit});
            if (batch.total_rows > 0)
                ck(draft_context_inputs_batch(
                    batch, ptr<uint16_t>(cj) + (off * kLayers * hidden_width),
                    ptr<int32_t>(cpos) + off, ptr<int64_t>(cslot) + off, stream)),
                    off += sz(batch.total_rows);
        }
        record_ctx_tail(i32(total)), update_ctx_ranges(list);
    }
    void prepare(std::span<const DraftRequest> reqs) {
        if (reqs.size() > ctx.size())
            throw std::invalid_argument("too many requests for the DSpark rank");
        const auto n = i32(reqs.size());
        rows = n * kBlk, dev_cnt = ver_cnt = 0, result.resize(n), fb_ids.clear(),
        fb_rows.assign(n, -1);
        if (n == 0)
            return;
        dev_cnt = prepare_draft_wave(
            reqs, ctx,
            {&result, &draws, &anchors, &positions, &head_order, &fb_ids, &fb_rows, &spans, &used}),
        reserve_wave(n), prop_ids.reserve(rows), probs.reserve(fb_ids.size() * kBlk * vocabulary),
        reserve_ver(dev_cnt);
    }
    FfnRank ffn_rank(int32_t l, int32_t n) const noexcept {
        return {&stages[l].ffn, ffn, dev, stream, n, w_in.data(), w_out.data()};
    }
    void attend_proj(int32_t l) {
        const auto& st = stages[l];
        const auto& ww = wide_w[l];
        auto* const qp = ptr<uint8_t>(w_at);
        auto* const qs = qp + (sz(rows) * hidden_width);
        const auto* fr = ptr<float>(freqs);
        const auto* pos = meta_at<int32_t>(meta_lay.pos);
        const bool wide =
            rows >= prefill_projection_min_rows && rows <= 384 && wide_proj.prepared();
        const auto try_w = [&](Matrix w, const void* in, void* out) {
            return wide && wide_proj.try_project_1sm(w, {in, out, rows, stream});
        };
        if (ww.wkv_qa.data != nullptr && try_w(ww.wkv_qa, w_in.data(), w_q.data()))
            WideAttentionProjection::split_wkv_qa(
                {w_q.data(), w_kv.data(), w_ql.data(), rows, stream});
        else
            ck(linear_pair_mxfp8(w_in.data(), {st.wq_a, w_ql.data()}, {st.wkv, w_kv.data()}, rows,
                                 qp, qs, stream));
        ck(rms_norm(w_ql.data(), st.q_norm.data, w_ql.data(), rows, query_rank, rms_epsilon,
                    stream));
        if (!try_w(ww.query_b, w_ql.data(), w_q.data()))
            ck(linear_prefill_mxfp8(w_ql.data(), st.wq_b, w_q.data(), rows, qp, qs, stream));
        ck(rms_norm(w_kv.data(), st.kv_norm.data, w_kv.data(), rows, head_width, rms_epsilon,
                    stream)),
            ck(rope(w_q.data(), fr, pos, rows, local_heads, head_width, rotary_width, false,
                    stream)),
            ck(rope(w_kv.data(), fr, pos, rows, 1, head_width, rotary_width, false, stream)),
            ck(pack(w_kv.data(), nullptr, ptr<uint8_t>(w_pk), rows, CacheFormat::swa_mxfp8,
                    stream)),
            ck(sparse_attention(w_q.data(), st.sink, meta_at<QuerySpan>(meta_lay.sp),
                                {ptr<uint8_t>(st.ring), ptr<uint8_t>(w_pk), nullptr, nullptr, 0},
                                nullptr, w_at.data(), rows, local_heads, 0, kScale, stream)),
            ck(rope(w_at.data(), fr, pos, rows, local_heads, head_width, rotary_width, true,
                    stream));
        auto* const op = ptr<uint8_t>(w_q);
        if (!wide || !wide_proj.try_project_grouped_bf16_1sm(
                         ww.output_a, {w_at.data(), w_go.data(), rows, stream}))
            ck(linear_prefill_mxfp8(w_at.data(), st.wo_a, w_go.data(), rows, op,
                                    op + (sz(rows) * sz(local_groups) * draft_output_reduction),
                                    stream, local_groups));
        const auto& wb = st.wo_b;
        const bool mxfp8 =
            wb.format == WeightFormat::mxfp8 && wb.rows == hidden_width && wb.cols == local_out_w;
        if (!mxfp8 || !try_w(ww.output_b, w_go.data(), w_out.data()))
            ck(mxfp8 ? linear_prefill_mxfp8(w_go.data(), wb, w_out.data(), rows, op,
                                            op + (sz(rows) * sz(local_out_w)), stream)
                     : linear(w_go.data(), wb, w_out.data(), rows, Scalar::bf16, Scalar::bf16,
                              stream));
    }
    MhcPrenormBatch mhc_batch(bool is_attn, int32_t n) const noexcept {
        return MhcPrenormBatch(w_res.data(), ptr<float>(is_attn ? w_pre : w_mix),
                               ptr<float>(is_attn ? w_mix : w_pre), w_in.data(), n, stream);
    }
    void attend_finish(int32_t l) {
        if (!mhc_shifted_post(stages[l].fmhc, mhc_batch(false, rows), w_out.data(), w_res.data()))
            finish_mhc(w_out.data(), w_res.data(), ptr<float>(w_mix), rows, stream),
                begin_mhc(stages[l].fmhc, w_res.data(), ptr<float>(w_mix), ptr<float>(w_pre),
                          w_in.data(), rows, stream);
    }
    void submit_head() const {
        finish_mhc(w_out.data(), w_res.data(), ptr<float>(w_pre), rows, stream);
        ck(mhc_pre(w_res.data(), ptr<float>(w_pre), w_in.data(), rows, hidden_width, stream)),
            ck(rms_norm(w_in.data(), head_norm.data, w_out.data(), rows, hidden_width, rms_epsilon,
                        stream)),
            ck(gather_rows(w_out.data(), meta_at<int32_t>(meta_lay.ho), w_in.data(), rows,
                           hidden_width, stream)),
            ck(linear_bf16(w_in.data(), head,
                           tp_size > 1 ? ptr<float>(w_pb_shard) : ptr<float>(w_pb), rows,
                           Scalar::fp32, stream));
    }
    DraftSamplingBatch sample_batch(const int32_t* active) const {
        return DraftSamplingBatch(ptr<float>(w_pb), meta_at<int32_t>(meta_lay.an),
                                  meta_at<DraftDraws>(meta_lay.dr), ptr<int32_t>(w_pr),
                                  w_out.data(), active, {mk_embed.data, mk_head.data});
    }
    void read_proposals() const {
        const size_t n = rows / kBlk;
        const size_t rb = sz(vocabulary) * 4;
        for (size_t b = 0, e = 0; b < fb_ids.size(); b = e) {
            for (e = b + 1; e < fb_ids.size() && fb_ids[e] == fb_ids[e - 1] + 1; ++e)
                ;
            ck(cudaMemcpy2DAsync(probs.buf.get() + (b * vocabulary), fb_ids.size() * rb,
                                 ptr<float>(w_pb) + (sz(fb_ids[b]) * vocabulary), n * rb,
                                 (e - b) * rb, kBlk, cudaMemcpyDeviceToHost, stream));
        }
        copy_d2h(prop_ids.buf.get(), sz(rows) * 4, w_pr.data(), stream),
            ck(cudaEventRecord(prop_done, stream));
    }
    void submit_layer_pre_ar(int32_t l, bool fused_prev = false) {
        if (l == 0) {
            ck(dspark_tokens(meta_at<int32_t>(meta_lay.an), kNoise, ptr<int32_t>(w_id), rows / kBlk,
                             kBlk, stream)),
                ck(embedding(embed.data, vocabulary, hidden_width, ptr<int32_t>(w_id), w_in.data(),
                             rows, stream)),
                ck(mhc_expand(w_in.data(), w_res.data(), ptr<float>(w_pre), rows, hidden_width,
                              stream));
            mhc_shifted(stages[0].amhc, mhc_batch(true, rows));
        } else if (!fused_prev && !mhc_shifted_post(stages[l].amhc, mhc_batch(true, rows),
                                                    w_out.data(), w_res.data())) {
            finish_mhc(w_out.data(), w_res.data(), ptr<float>(w_pre), rows, stream),
                begin_mhc(stages[l].amhc, w_res.data(), ptr<float>(w_pre), ptr<float>(w_mix),
                          w_in.data(), rows, stream);
        }
        attend_proj(l);
    }
    void submit_layer(int32_t l) {
        submit_layer_pre_ar(l);
        attend_finish(l);
    }
    const DraftGraphBucket* pick_bucket(int32_t n) const {
        const auto* f = std::ranges::find_if(buckets, [n](const auto& b) { return b.lanes >= n; });
        return f == buckets.end() ? nullptr : &*f;
    }
    bool launch_prop(int32_t seg) const {
        const auto n = rows / kBlk;
        const auto* b = use_graphs ? pick_bucket(n) : nullptr;
        if (b == nullptr || b->proposal[seg] == nullptr ||
            (seg != kSample && !b->switched[seg] && b->lanes != n))
            return false;
        return b->proposal[seg]->launch(), true;
    }
    DeviceVerification ver_batch() const {
        return DeviceVerification(nullptr, ptr<float>(w_pb), ptr<int32_t>(w_pr),
                                  ptr<VerificationDraws>(v_it), ptr<VerificationRow>(v_rw),
                                  ptr<DraftVerificationResult>(v_rs), rows / kBlk);
    }
    void capture_bucket(DraftGraphBucket& b, int32_t first, int32_t lanes,
                        const DraftSamplingBatch& sample, const DeviceVerification& verify) {
        const auto cap_g = [&](const std::function<void()>& fn) {
            auto g = std::make_unique<DecodeGraph>(dev, stream);
            return g->capture(fn) ? std::move(g) : nullptr;
        };
        b.lanes = lanes;
        if (tp_size == 1) {
            for (int32_t seg = 0; seg <= kHead; ++seg) {
                const auto fn = [&](int32_t c) {
                    rows = c * kBlk, seg == kHead ? submit_head() : submit_layer(seg);
                };
                if (auto g = first < lanes ? std::make_unique<DecodeGraph>(dev, stream) : nullptr;
                    g && g->capture_switch(meta_at<int32_t>(meta_lay.act), first, lanes, fn))
                    b.proposal[seg] = std::move(g), b.switched[seg] = true;
                else
                    b.proposal[seg] = cap_g([&] { fn(lanes); });
            }
            b.proposal[kSample] = cap_g([&] { ck(draft_sample_bucket(sample, lanes, stream)); });
        }
        b.verification = cap_g([&] { ck(draft_verify_device(verify, lanes, stream)); });
    }
    void prepare_graphs() {
        const auto cap = i32(ctx.size());
        if (cap == 0 || graphs_ready)
            return;
        reserve_wave(cap), reserve_ver(cap), ver_geom.reserve(dev, sizeof(host_geom)),
            graphs_ready = true;
        if (tp_size > 1 && rank != 0)
            return;
        const auto sample = sample_batch(meta_at<int32_t>(meta_lay.act));
        auto verify = ver_batch();
        verify.geometry = ptr<VerificationGeometry>(ver_geom);
        int32_t lanes = 1;
        int32_t first = 1;
        const auto saved = rows;
        for (auto& b : buckets) {
            capture_bucket(b, first, lanes, sample, verify);
            if (lanes == cap)
                break;
            first = lanes + 1, lanes = std::min(lanes * 2, cap);
        }
        rows = saved;
    }
    struct FusedPropKey {
        int32_t rank, lanes;
    };
    DecodeGraph* get_fused_prop(FusedPropKey k) {
        const int32_t rk = k.rank;
        const size_t idx = fused_bkt_idx(k.lanes);
        if (idx >= kFusedBkts.size())
            return nullptr;
        const int32_t bkt = kFusedBkts[idx];
        const DeviceGuard guard(dev);
        if (bkt > 0)
            reserve_ffn_gate({&stages.front().ffn, ffn, dev, stream, bkt * kBlk, nullptr, nullptr});
        if (fused_logits != ffn->logits.data()) {
            fused_prop = {};
            fused_logits = ffn->logits.data();
        }
        auto& slot = fused_prop.at(idx);
        if (slot != nullptr)
            return slot.get();
        const int32_t cap_rows = bkt * kBlk;
        for (int32_t l = 0; l < kLayers; ++l)
            mega_ffn->prepare_capture(l, rk, ffn_rank(l, cap_rows), MegaMoePass::draft);
        auto g = std::make_unique<DecodeGraph>(dev, stream);
        const auto saved = rows;
        rows = cap_rows;
        const bool ok = g->capture([&] {
            for (int32_t l = 0; l < kLayers; ++l) {
                if (bkt > 0)
                    submit_layer(l);
                mega_ffn->enqueue_rank_capture(l, rk, ffn_rank(l, cap_rows), MegaMoePass::draft);
            }
            if (bkt > 0)
                submit_head(), ck(draft_sample_bucket(sample_batch(meta_at<int32_t>(meta_lay.act)),
                                                      bkt, stream));
        });
        rows = saved;
        if (!ok)
            return nullptr;
        slot = std::move(g);
        return slot.get();
    }
    bool prepare_upload(std::span<const DraftRequest> req, bool cuda_graphs) {
        const DeviceGuard guard(dev);
        prepare(req), use_graphs = cuda_graphs && graphs_ready;
        if (rows <= 0)
            return false;
        uint8_t* h = staging.acquire({dev, meta_lay.total});
        pack_draft_meta(h, meta_lay, {rows / kBlk, draws, anchors, positions, head_order, spans});
        copy_h2d(w_meta.data(), meta_lay.total, h, stream), staging.record(dev, stream);
        return true;
    }
    static void tp_allreduce(std::span<DraftModel* const> ranks, int32_t nrows,
                             const SglangGpuCaptureV2* cap) {
        const auto& r0 = *ranks[0]->state_;
        const int world = i32(ranks.size());
        std::array<void*, max_ranks> bufs{};
        std::array<SglangGpuStreamV2, max_ranks> sts{};
        for (int r = 0; r < world; ++r)
            bufs[r] = ranks[r]->state_->w_out.data(), sts[r] = ranks[r]->state_->stream;
        if (SglangErrorV1 err{}; r0.gpu->comm->allreduce_bf16(
                                     r0.group, bufs.data(), sts.data(), sz(nrows) * hidden_width,
                                     SGLANG_GPU_AR_NONE, cap, nullptr, &err) != 0)
            throw std::runtime_error(err.message);
    }
    static void tp_for_each(std::span<DraftModel* const> ranks, auto&& fn) {
        for (int r = 0; r < i32(ranks.size()); ++r) {
            auto& sr = *ranks[r]->state_;
            const DeviceGuard gr(sr.dev);
            fn(r, sr);
        }
    }
    static void tp_gather_head(std::span<DraftModel* const> ranks, int32_t nrows) {
        const auto& r0 = *ranks[0]->state_;
        const int world = i32(ranks.size());
        VocabShards sh{};
        sh.num_shards = world, sh.ptr[0] = r0.w_pb_shard.data();
        tp_for_each(ranks.subspan(1), [&](int i, auto& sr) {
            sh.ptr[i + 1] = sr.w_pb_shard.data(), ck(cudaEventRecord(sr.ev_vocab, sr.stream));
        });
        const DeviceGuard g0(r0.dev);
        for (int r = 1; r < world; ++r)
            ck(cudaStreamWaitEvent(r0.stream, ranks[r]->state_->ev_vocab, 0));
        ck(gather_vocab_shards(sh, r0.w_pb.data(), nrows, (vocabulary / world) * 4, r0.stream));
    }
    static void tp_fork(std::span<DraftModel* const> ranks) {
        const auto& r0 = *ranks[0]->state_;
        ck(cudaEventRecord(r0.ev_sync, r0.stream));
        tp_for_each(ranks.subspan(1),
                    [&](int, auto& sr) { ck(cudaStreamWaitEvent(sr.stream, r0.ev_sync, 0)); });
    }
    static void tp_wait_on_r0(std::span<DraftModel* const> ranks, bool join) {
        const auto& r0 = *ranks[0]->state_;
        tp_for_each(ranks.subspan(1), [&](int, auto& sr) {
            ck(cudaEventRecord(join ? sr.ev_join : sr.ev_sync, sr.stream));
        });
        const DeviceGuard g0(r0.dev);
        for (size_t r = 1; r < ranks.size(); ++r)
            ck(cudaStreamWaitEvent(
                r0.stream, join ? ranks[r]->state_->ev_join : ranks[r]->state_->ev_sync, 0));
    }
    static void tp_launch_exec(std::span<DraftModel* const> ranks, cudaGraphExec_t exec) {
        tp_wait_on_r0(ranks, false);
        const auto& r0 = *ranks[0]->state_;
        const DeviceGuard g0(r0.dev);
        ck(cudaGraphLaunch(exec, r0.stream)), tp_fork(ranks);
    }
    static bool can_tp_ar_mhc(const DraftModelState& r0, int32_t nrows) noexcept {
        return r0.mnnvl != nullptr && r0.mnnvl->num_ranks == r0.tp_size &&
               mhc_ar_shifted_supported(nrows) &&
               sz(nrows) * sz(r0.tp_size - 1) * hidden_width * 2U <= r0.mnnvl->buffer_size_bytes;
    }
    static bool try_tp_ar_mhc(std::span<DraftModel* const> ranks, int32_t l, bool is_attn,
                              int32_t nrows, const SglangGpuCaptureV2* cap) {
        const auto& r0 = *ranks[0]->state_;
        if (!can_tp_ar_mhc(r0, nrows))
            return false;
        for (int r = 0; r < i32(ranks.size()); ++r) {
            const auto& sr = *ranks[r]->state_;
            const auto& mw = is_attn ? sr.stages[l].amhc : sr.stages[l].fmhc;
            const DeviceGuard gr(sr.dev);
            if (!mhc_ar_shifted_post(mw, sr.mhc_batch(is_attn, nrows), sr.w_out.data(),
                                     sr.w_res.data(), *r0.mnnvl, r))
                return false;
        }
        if (cap != nullptr && cap->record != nullptr)
            cap->record(cap->ctx, 0);
        return true;
    }
    static void enqueue_tp_fused_body(std::span<DraftModel* const> ranks, int32_t cap_rows,
                                      int32_t bkt, const SglangGpuCaptureV2* cap) {
        const auto& r0 = *ranks[0]->state_;
        tp_fork(ranks);
        bool defer = false;
        for (int32_t l = 0; l < kLayers; ++l) {
            if (defer && !try_tp_ar_mhc(ranks, l, true, cap_rows, cap))
                throw std::logic_error("Deferred DSpark fused AR+mHC unavailable");
            tp_for_each(ranks, [&](int, auto& sr) { sr.submit_layer_pre_ar(l, defer); });
            defer = false;
            const bool fused_f = try_tp_ar_mhc(ranks, l, false, cap_rows, cap);
            if (!fused_f)
                tp_allreduce(ranks, cap_rows, cap);
            tp_for_each(ranks, [&](int r, auto& sr) {
                if (!fused_f)
                    sr.attend_finish(l);
                sr.mega_ffn->enqueue_rank_capture(l, r, sr.ffn_rank(l, cap_rows),
                                                  MegaMoePass::draft);
            });
            if (l + 1 < kLayers && can_tp_ar_mhc(r0, cap_rows))
                defer = true;
            else
                tp_allreduce(ranks, cap_rows, cap);
        }
        tp_for_each(ranks, [](int, auto& sr) { sr.submit_head(); });
        tp_gather_head(ranks, cap_rows),
            ck(draft_sample_bucket(r0.sample_batch(r0.meta_at<int32_t>(r0.meta_lay.act)), bkt,
                                   r0.stream)),
            tp_wait_on_r0(ranks, true);
    }
    static TpGraphRec* get_tp_fused_prop(std::span<DraftModel* const> ranks, int32_t n) {
        auto& r0 = *ranks[0]->state_;
        const int world = i32(ranks.size());
        const size_t idx = fused_bkt_idx(n);
        if (idx == 0 || idx >= kFusedBkts.size())
            return nullptr;
        const int32_t bkt = kFusedBkts[idx];
        const int32_t cap_rows = bkt * kBlk;
        tp_for_each(ranks, [&](int, auto& sr) {
            reserve_ffn_gate(
                {&sr.stages.front().ffn, sr.ffn, sr.dev, sr.stream, cap_rows, nullptr, nullptr});
        });
        if (r0.fused_logits != r0.ffn->logits.data()) {
            r0.fused_logits = r0.ffn->logits.data();
            r0.tp_fused_prop = {};
        }
        auto& slot = r0.tp_fused_prop.at(idx);
        if (slot.exec != nullptr)
            return &slot;
        for (int r = 0; r < world; ++r)
            for (int32_t l = 0; l < kLayers; ++l)
                ranks[r]->state_->mega_ffn->prepare_capture(
                    l, r, ranks[r]->state_->ffn_rank(l, cap_rows), MegaMoePass::draft);
        std::array<int32_t, max_ranks> saved{};
        for (int r = 0; r < world; ++r)
            saved[r] = ranks[r]->state_->rows, ranks[r]->state_->rows = cap_rows;
        CaptureCounter cnt{};
        const SglangGpuCaptureV2 cap{cap_rows, &cnt, &record_ar_cb};
        slot.exec = capture_tp_exec(r0.dev, r0.stream,
                                    [&] { enqueue_tp_fused_body(ranks, cap_rows, bkt, &cap); });
        for (int r = 0; r < world; ++r)
            ranks[r]->state_->rows = saved[r];
        if (!slot.exec)
            return nullptr;
        return slot.ar_total = cnt.total, slot.ar_twoshot = cnt.twoshot, &slot;
    }
    static cudaGraphExec_t
    prepare_tp_record_ctx(std::span<DraftModel* const> ranks,
                          std::span<const std::span<const DraftContext>> lists, size_t total) {
        auto& r0 = *ranks[0]->state_;
        const size_t idx = ctx_bkt_idx(i32(total));
        if (idx >= kCtxBkts.size() || lists[0].size() > lane_limit)
            return nullptr;
        const int32_t bkt = kCtxBkts[idx];
        bool reset = false;
        tp_for_each(ranks, [&](int, auto& sr) {
            sr.reserve_ctx(std::max(size_t{draft_window}, sz(bkt)));
            if (sr.ctx_cap_ptr != sr.cj.data()) {
                sr.ctx_cap_ptr = sr.cj.data();
                reset = true;
                sr.ctx_graphs = {};
            }
        });
        if (reset)
            r0.tp_ctx_graphs = {};
        auto& slot = r0.tp_ctx_graphs[idx];
        if (!slot) {
            slot = capture_tp_exec(r0.dev, r0.stream, [&] {
                tp_fork(ranks);
                tp_for_each(ranks, [&](int, auto& sr) {
                    ck(draft_context_inputs_batch_dev(ptr<DraftContextBatch>(sr.d_ctx_batch), bkt,
                                                      sr.cj.data(), ptr<int32_t>(sr.cpos),
                                                      ptr<int64_t>(sr.cslot), sr.stream)),
                        sr.record_ctx_tail(bkt);
                });
                tp_wait_on_r0(ranks, true);
            });
            if (!slot)
                return nullptr;
        }
        tp_for_each(ranks, [&](int r, auto& sr) {
            sr.upload_ctx_batch(make_draft_ctx_batch(lists[r])), sr.update_ctx_ranges(lists[r]);
        });
        return slot.get();
    }
    static bool try_launch_tp_fused(std::span<DraftModel* const> ranks) {
        const auto& r0 = *ranks[0]->state_;
        if (!r0.use_graphs || r0.rows <= 0 || r0.rows > lane_limit * kBlk)
            return false;
        const int32_t n = r0.rows / kBlk;
        const auto* rec = get_tp_fused_prop(ranks, n);
        if (rec == nullptr)
            return false;
        for (int r = 0; r < i32(ranks.size()); ++r)
            r0.mega_ffn->set_req_rows(r, ranks[r]->state_->stream, r0.rows);
        tp_launch_exec(ranks, rec->exec.get());
        if (rec->ar_total > 0) {
            const int64_t args[]{
                int64_t{kFusedBkts[fused_bkt_idx(n)]} * kBlk,
                rec->ar_total,
                rec->ar_twoshot,
            };
            if (SglangErrorV1 err{};
                r0.gpu->control(r0.gpu_ctx, r0.group, SGLANG_GPU_CTRL_RECORD_REPLAY, args, 3,
                                nullptr, nullptr, nullptr, &err) != 0)
                throw std::runtime_error(err.message);
        }
        return r0.read_proposals(), true;
    }
    static void launch_tp_eager(std::span<DraftModel* const> ranks) {
        const auto& r0 = *ranks[0]->state_;
        const int nrows = r0.rows;
        for (int32_t l = 0; l < kLayers; ++l) {
            tp_for_each(ranks, [&](int, auto& sr) { sr.submit_layer_pre_ar(l); });
            tp_allreduce(ranks, nrows, nullptr);
            std::array<FfnRank, max_ranks> subs{};
            tp_for_each(ranks, [&](int r, auto& sr) {
                sr.attend_finish(l), subs[r] = sr.ffn_rank(l, nrows);
            });
            r0.mega_ffn->forward(l, std::span(subs).first(ranks.size()), MegaMoePass::draft),
                tp_allreduce(ranks, nrows, nullptr);
        }
        tp_for_each(ranks, [](int, auto& sr) { sr.submit_head(); });
        tp_gather_head(ranks, nrows);
        const DeviceGuard g0(r0.dev);
        ck(draft_sample_bucket(r0.sample_batch(nullptr), nrows / kBlk, r0.stream)),
            r0.read_proposals();
    }
    std::vector<DraftTokens> collect_proposals() {
        if (rows <= 0)
            return result;
        if (const auto q = cudaEventQuery(prop_done); q == cudaErrorNotReady) {
            const DeviceGuard guard(dev);
            ck(cudaEventSynchronize(prop_done));
        } else {
            ck(q);
        }
        return unpack_draft_proposals(prop_ids.buf.get(), rows / kBlk, result), result;
    }
    static bool try_launch_fused_propose(std::span<DraftModel* const> ranks) {
        std::array<DecodeGraph*, max_ranks> fused{};
        for (size_t r = 0; r < ranks.size(); ++r) {
            auto& s = *ranks[r]->state_;
            const int32_t n = s.rows / kBlk;
            if (!s.use_graphs || n > lane_limit || s.rows != n * kBlk)
                return false;
            fused[r] = s.get_fused_prop({i32(r), n});
            if (fused[r] == nullptr)
                return false;
        }
        par_ranks(ranks.front()->state_->pool, i32(ranks.size()), [&](int r) {
            const auto& s = *ranks[r]->state_;
            s.mega_ffn->set_req_rows(r, s.stream, s.rows), fused[r]->launch();
            if (s.rows > 0) {
                const DeviceGuard guard(s.dev);
                s.read_proposals();
            }
        });
        return true;
    }
    static void finish_eager_propose(std::span<DraftModel* const> ranks) {
        par_ranks(ranks.front()->state_->pool, i32(ranks.size()), [&](int r) {
            if (const auto& s = *ranks[r]->state_; s.rows > 0) {
                const DeviceGuard guard(s.dev);
                if (!s.launch_prop(kHead))
                    s.submit_head();
                if (!s.launch_prop(kSample))
                    ck(draft_sample_bucket(s.sample_batch(nullptr), s.rows / kBlk, s.stream));
                s.read_proposals();
            }
        });
    }
    int32_t rank, dev, tp_size, local_heads, local_groups, local_out_w;
    cudaStream_t stream;
    cudaEvent_t prop_done = nullptr, ev_sync = nullptr, ev_vocab = nullptr, ev_join = nullptr;
    FfnWorkspace* ffn;
    const MegaMoeWorkspace* mega_ffn = nullptr;
    const RankLaunchPool* pool = nullptr;
    const SglangGpuRuntimeV2* gpu = nullptr;
    const SglangGpuMnnvlHandlesV2* mnnvl = nullptr;
    void* gpu_ctx = nullptr;
    SglangGpuCommGroupV2* group = nullptr;
    Matrix embed, head, main_proj, wide_main_proj{}, main_norm, head_norm, mk_embed, mk_head;
    std::array<DraftStage, kLayers> stages;
    WideAttentionProjection wide_proj;
    std::array<WideAttentionWeights, kLayers> wide_w{};
    DeviceBuffer freqs, ver_geom, cj, cp, ckv, cpos, cslot, cq, d_ctx_batch, v_it, v_rw, v_rs,
        w_meta, w_id, w_pr, w_in, w_out, w_res, w_pre, w_mix, w_ql, w_q, w_at, w_kv, w_pk, w_go,
        w_pb, w_pb_shard;
    PinnedStaging staging;
    Pinned<VerificationDraws> vh_it;
    Pinned<DraftVerificationResult> vh_rs;
    Pinned<int32_t> prop_ids;
    Pinned<float> probs;
    std::vector<ContextRange> ctx;
    std::vector<uint8_t> used;
    std::vector<DraftDraws> draws;
    std::vector<int32_t> anchors, positions, head_order, fb_ids, fb_rows;
    std::vector<QuerySpan> spans;
    std::vector<DraftTokens> result;
    DraftMetaLayout meta_lay{};
    size_t dev_cnt = 0, ver_cnt = 0;
    int32_t rows = 0;
    VerificationGeometry host_geom{};
    std::array<DraftGraphBucket, kBkt> buckets{};
    const void *fused_logits = nullptr, *ctx_cap_ptr = nullptr;
    std::array<std::unique_ptr<DecodeGraph>, kFusedBkts.size()> fused_prop{};
    std::array<TpGraphRec, kFusedBkts.size()> tp_fused_prop{};
    std::array<std::unique_ptr<DecodeGraph>, kCtxBkts.size()> ctx_graphs{};
    std::array<std::shared_ptr<CUgraphExec_st>, kCtxBkts.size()> tp_ctx_graphs{};
    bool use_graphs = false, graphs_ready = false;
};
DraftModel::DraftModel(const RankWeights& w, DraftPlacement pl, cudaStream_t s, FfnWorkspace& ffn) {
    const DeviceGuard guard(pl.device);
    state_ = std::make_shared<DraftModelState>(w, ffn, pl, s);
}
void DraftModel::reset(int32_t lane) {
    state_->ctx.at(lane) = {0, -1};
}
bool DraftModel::ready(DraftPosition target) const {
    return ctx_ready(state_->ctx.at(target.lane), target.pos);
}
void DraftModel::record_context(std::span<const DraftContext> list) {
    auto& s = *state_;
    const DeviceGuard guard(s.dev);
    std::array<DraftContext, lane_limit> pending{};
    size_t cnt = 0;
    size_t tot = 0;
    for (const auto& it : list) {
        if (it.count == 0)
            continue;
        const auto& rec = s.ctx.at(it.lane);
        if (it.count < 0 || it.count > draft_window || it.first < 0 ||
            it.first > max_positions - it.count ||
            (rec.second >= 0 && rec.second != it.first && it.count < draft_window))
            throw std::invalid_argument("invalid DSpark committed context range");
        if (it.count >= 8)
            s.record_block({&it, 1}, it.count);
        else
            pending[cnt++] = it, tot += it.count;
    }
    if (cnt != 0)
        s.record_block({pending.data(), cnt}, tot);
}
cudaGraphExec_t
DraftModel::prepare_tp_record_context(std::span<DraftModel* const> ranks,
                                      std::span<const std::span<const DraftContext>> lists,
                                      bool cuda_graphs) {
    if (!cuda_graphs || lists[0].empty())
        return nullptr;
    if (const size_t tot = validate_tp_ctx_rows(lists[0]); tot != 0) {
        for (size_t r = 0; r < ranks.size(); ++r)
            for (const auto& it : lists[r])
                if (const auto& rec = ranks[r]->state_->ctx.at(it.lane);
                    it.count != 0 && rec.second >= 0 && rec.second != it.first &&
                    it.count < draft_window)
                    throw std::invalid_argument("invalid DSpark committed context range");
        return DraftModelState::prepare_tp_record_ctx(ranks, lists, tot);
    }
    return nullptr;
}
void DraftModel::launch_tp_record_context(std::span<DraftModel* const> ranks,
                                          cudaGraphExec_t exec) {
    if (exec != nullptr)
        DraftModelState::tp_launch_exec(ranks, exec);
}
void DraftModel::record_context_tp(std::span<DraftModel* const> ranks,
                                   std::span<const std::span<const DraftContext>> lists,
                                   bool cuda_graphs) {
    if (auto* exec = prepare_tp_record_context(ranks, lists, cuda_graphs); exec != nullptr)
        launch_tp_record_context(ranks, exec);
    else
        for (size_t r = 0; r < ranks.size(); ++r)
            ranks[r]->record_context(lists[r]);
}
void DraftModel::set_mnnvl(const SglangGpuMnnvlHandlesV2* ar) noexcept {
    state_->mnnvl = ar;
}
void DraftModel::set_launch_pool(const RankLaunchPool* pool) const noexcept {
    state_->pool = pool;
}
const int32_t* DraftModel::proposal_tokens_device() const noexcept {
    return ptr<int32_t>(state_->w_pr);
}
void DraftModel::reserve_workspace() {
    auto& s = *state_;
    const DeviceGuard guard(s.dev);
    const size_t lanes = s.ctx.size();
    s.reserve_ctx(std::max(size_t{draft_window}, lanes * 7)), s.reserve_wave(lanes),
        s.reserve_ver(lanes), s.prop_ids.reserve(lanes * kBlk),
        s.staging.reserve({s.dev, std::max(sizeof(DraftContextBatch), s.meta_lay.total)});
    MegaMoeWorkspace::reserve_routes(FfnRank(&s.stages.front().ffn, s.ffn, s.dev, s.stream,
                                             i32(lanes) * kBlk, nullptr, nullptr));
    if (s.wide_proj.supported())
        s.wide_proj.reserve_compact(
            {384, kLayers * hidden_width, s.local_groups * draft_output_reduction}),
            s.wide_proj.prepare(s.wide_w, s.stream, &s.wide_main_proj);
}
void DraftModel::prepare_graphs() {
    const DeviceGuard guard(state_->dev);
    state_->prepare_graphs();
}
size_t DraftModel::device_bytes() const noexcept {
    const auto& s = *state_;
    size_t b = 0;
    for (const auto& st : s.stages)
        b += st.ring.size();
    return b + s.wide_proj.device_bytes() +
           total_bytes(s.freqs, s.ver_geom, s.cj, s.cp, s.ckv, s.cpos, s.cslot, s.cq, s.d_ctx_batch,
                       s.v_it, s.v_rw, s.v_rs, s.w_meta, s.w_id, s.w_pr, s.w_in, s.w_out, s.w_res,
                       s.w_pre, s.w_mix, s.w_ql, s.w_q, s.w_at, s.w_kv, s.w_pk, s.w_go, s.w_pb,
                       s.w_pb_shard);
}
void DraftModel::bind_ffn(MegaMoeWorkspace& ws, std::span<DraftModel* const> ranks) {
    const size_t world = ranks.size();
    std::array<int, max_ranks> devs{};
    for (size_t r = 0; r < world; ++r)
        ranks[r]->state_->mega_ffn = &ws, devs[r] = ranks[r]->state_->dev;
    for (int l = 0; l < kLayers; ++l) {
        std::array<const MegaMoeWeights*, max_ranks> pk{};
        for (size_t r = 0; r < world; ++r)
            pk[r] = ranks[r]->state_->stages[l].ffn.packed;
        ws.bind(l, std::span(pk).first(world), std::span(devs).first(world), MegaMoePass::draft);
    }
}
void DraftModel::launch_propose_wave(std::span<DraftModel* const> ranks,
                                     std::span<const std::span<const DraftRequest>> reqs,
                                     bool cuda_graphs) {
    const size_t world = ranks.size();
    const bool tp = ranks.front()->state_->tp_size > 1;
    const auto* const lp = ranks.front()->state_->pool;
    std::array<uint8_t, max_ranks> act{};
    par_ranks(lp, i32(world), [&](int r) {
        act[r] = uint8_t{ranks[r]->state_->prepare_upload(tp ? reqs[0] : reqs[r], cuda_graphs)};
    });
    if (std::ranges::all_of(std::span(act).first(world), [](uint8_t v) { return v == 0; }))
        return;
    const bool fused = cuda_graphs && ranks.front()->state_->mega_ffn != nullptr;
    if (tp) {
        if (!fused || !DraftModelState::try_launch_tp_fused(ranks))
            DraftModelState::launch_tp_eager(ranks);
        return;
    }
    if (fused && DraftModelState::try_launch_fused_propose(ranks))
        return;
    for (int32_t l = 0; l < kLayers; ++l) {
        std::array<FfnRank, max_ranks> subs{};
        par_ranks(lp, i32(world), [&](int r) {
            auto& s = *ranks[r]->state_;
            const DeviceGuard guard(s.dev);
            if (s.rows > 0 && !s.launch_prop(l))
                s.submit_layer(l);
            subs[r] = s.ffn_rank(l, s.rows);
        });
        ranks[0]->state_->mega_ffn->forward(l, std::span(subs).first(world), MegaMoePass::draft);
    }
    DraftModelState::finish_eager_propose(ranks);
}
std::array<std::vector<DraftTokens>, max_ranks>
DraftModel::finish_propose_wave(std::span<DraftModel* const> ranks) {
    std::array<std::vector<DraftTokens>, max_ranks> out;
    const int n = ranks.front()->state_->tp_size > 1 ? 1 : i32(ranks.size());
    par_ranks(ranks.front()->state_->pool, n,
              [&](int r) { out[r] = ranks[r]->state_->collect_proposals(); });
    return out;
}
std::array<std::vector<DraftTokens>, max_ranks>
DraftModel::propose_wave(std::span<DraftModel* const> ranks,
                         std::span<const std::span<const DraftRequest>> reqs, bool cuda_graphs) {
    return launch_propose_wave(ranks, reqs, cuda_graphs), finish_propose_wave(ranks);
}
DraftCommit DraftModel::verify(size_t row, std::span<const float> target_rows,
                               DraftRandom& random) const {
    const auto& blk = state_->result.at(row);
    const bool greedy = state_->draws[row].temperature == 0.0;
    std::array<std::span<const float>, kBlk> props{};
    if (const auto fb = state_->fb_rows[row]; !greedy) {
        if (fb < 0)
            throw std::logic_error("DSpark verification proposal belongs to the device path");
        for (size_t s = 0; s < kBlk; ++s)
            props[s] = {state_->probs.buf.get() +
                            (((s * state_->fb_ids.size()) + sz(fb)) * vocabulary),
                        vocabulary};
    }
    return verify_draft(blk.tokens, target_rows, props, vocabulary, greedy, random);
}
void DraftModel::launch_verification(float* target_logits, std::span<const DraftVerification> items,
                                     bool cuda_graphs) {
    auto& s = *state_;
    if (s.ver_cnt = 0; items.empty())
        return;
    if (items.size() > s.dev_cnt)
        throw std::logic_error("too many DSpark device verification requests");
    fill_verification_draws(items, s.result, s.draws, s.fb_rows, s.vh_it.buf.get());
    const DeviceGuard guard(s.dev);
    const auto n = i32(items.size());
    copy_h2d(s.v_it.data(), items.size() * sizeof(VerificationDraws), s.vh_it.buf.get(), s.stream);
    if (const auto* b = cuda_graphs ? s.pick_bucket(n) : nullptr;
        b == nullptr || b->verification == nullptr) {
        auto verify = s.ver_batch();
        verify.target_logits = target_logits, ck(draft_verify_device(verify, n, s.stream));
    } else {
        s.host_geom = {target_logits, s.rows / kBlk, n},
        copy_h2d(s.ver_geom.data(), sizeof(s.host_geom), &s.host_geom, s.stream),
        b->verification->launch();
    }
    copy_d2h(s.vh_rs.buf.get(), items.size() * sizeof(DraftVerificationResult), s.v_rs.data(),
             s.stream),
        s.ver_cnt = items.size();
}
std::span<const DraftVerificationResult> DraftModel::verification_results() const {
    return {state_->vh_rs.buf.get(), state_->ver_cnt};
}
}
