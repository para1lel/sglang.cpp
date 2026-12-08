#include "sglang/model_deepseek_v41/runtime.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace sglang::deepseek_v41 {
namespace {
constexpr size_t kBkt = 6;
constexpr int32_t kLayers = detail::draft_layers, kBlk = draft_block_size, kNoise = 128799,
                  kHead = kLayers, kSample = kHead + 1;
constexpr float kScale = 0.0441941738F;
static_assert(draft_output_width + (draft_output_width / 32) <=
                  bf16_bytes * query_heads * head_width &&
              (draft_output_groups * draft_output_reduction) +
                      ((draft_output_groups * draft_output_reduction) / 32) <=
                  bf16_bytes * query_heads * head_width);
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
template <class T> void upload(DeviceBuffer& d, const std::vector<T>& h, cudaStream_t s) {
    copy_h2d(d.data(), h.size() * sizeof(T), h.data(), s);
}
template <class T> struct Pinned {
    void reserve(size_t n) {
        if (n <= cap)
            return;
        T* p = nullptr;
        ck(cudaMallocHost(reinterpret_cast<void**>(&p), n * sizeof(T)));
        buf = {p, [](T* x) { static_cast<void>(cudaFreeHost(x)); }}, cap = n;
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
    }
    Matrix wq_a, wq_b, wkv, wo_a, wo_b, q_norm, kv_norm;
    const float* sink;
    MhcWeights amhc, fmhc;
    FfnWeights ffn;
    DeviceBuffer ring;
};
struct ContextRange {
    int32_t first = 0, end = -1;
};
bool ctx_ready(ContextRange c, int32_t pos) noexcept {
    return pos >= 0 && pos < max_positions &&
           ((pos == 0 && c.end < 0) ||
            (c.end == pos && c.first <= std::max(0, pos - draft_window)));
}
struct DraftGraphBucket {
    int32_t lanes = 0;
    std::array<std::unique_ptr<DecodeGraph>, kSample + 1> proposal;
    std::array<bool, kHead + 1> switched{};
    std::unique_ptr<DecodeGraph> verification;
};
}
struct DraftModelState {
    DraftModelState(const RankWeights& w, FfnWorkspace& ws, int32_t rank, cudaStream_t s,
                    size_t lanes)
        : dev(w.device()), stream(s), ffn(&ws), embed(w.at("embed.weight")),
          head(w.at("head.weight")), main_proj(w.at("mtp.0.main_proj.weight")),
          main_norm(w.at("mtp.0.main_norm.weight")), head_norm(w.at("mtp.2.norm.weight")),
          mk_embed(w.at("mtp.2.markov_head.embed.weight")),
          mk_head(w.at("mtp.2.markov_head.head.weight")),
          stages{
              DraftStage(w, rank, "mtp.0", lanes),
              DraftStage(w, rank, "mtp.1", lanes),
              DraftStage(w, rank, "mtp.2", lanes),
          },
          freqs(dev, sz(rotary_width / 2) * 4), ctx(lanes), used(lanes) {
        std::array<float, rotary_width / 2> h{};
        for (size_t i = 0; i < h.size(); ++i)
            h[i] =
                static_cast<float>(std::pow(10000.0, -2.0 * static_cast<double>(i) / rotary_width));
        ck(cudaMemcpy(freqs.data(), h.data(), sizeof(h), cudaMemcpyHostToDevice));
        ck(cudaEventCreateWithFlags(&prop_done, cudaEventDisableTiming));
    }
    ~DraftModelState() {
        if (prop_done != nullptr) {
            int prev = -1;
            if (cudaGetDevice(&prev) == cudaSuccess && cudaSetDevice(dev) == cudaSuccess)
                static_cast<void>(cudaEventDestroy(prop_done)),
                    static_cast<void>(cudaSetDevice(prev));
        }
    }
    DraftModelState(const DraftModelState&) = delete;
    DraftModelState& operator=(const DraftModelState&) = delete;
    DraftModelState(DraftModelState&&) = delete;
    DraftModelState& operator=(DraftModelState&&) = delete;
    void reserve_ctx(size_t n) {
        constexpr size_t jw = sz(kLayers) * hidden_width;
        cj.reserve(dev, n * jw * 2), cp.reserve(dev, n * hidden_width * 2);
        ckv.reserve(dev, n * head_width * 2), cpos.reserve(dev, n * 4);
        cslot.reserve(dev, n * 8), cq.reserve(dev, n * (jw + (jw / 32) + 64));
    }
    void reserve_wave(size_t reqs) {
        const size_t n = reqs * kBlk;
        const size_t hb = n * hidden_width * 2;
        const auto res = [&](DeviceBuffer& b, size_t bytes) { b.reserve(dev, bytes); };
        res(w_dr, reqs * sizeof(DraftDraws)), res(w_an, reqs * 4), res(w_id, n * 4);
        res(w_pos, n * 4), res(w_sp, n * sizeof(QuerySpan)), res(w_ho, n * 4), res(w_pr, n * 4);
        res(w_in, hb), res(w_out, hb), res(w_res, hb * hc_streams);
        res(w_pre, n * hc_coefficients * 4), res(w_mix, n * hc_coefficients * 4);
        res(w_ql, n * query_rank * 2), res(w_q, n * query_heads * head_width * 2);
        res(w_at, n * query_heads * head_width * 2), res(w_kv, n * head_width * 2);
        res(w_pk, n * swa_row_bytes), res(w_go, n * draft_output_width * 2);
        res(w_pb, n * vocabulary * 4);
    }
    void reserve_ver(size_t n) {
        v_it.reserve(dev, n * sizeof(VerificationDraws));
        v_rw.reserve(dev, n * (kBlk + 1) * sizeof(VerificationRow));
        v_rs.reserve(dev, n * sizeof(DraftVerificationResult)), vh_it.reserve(n), vh_rs.reserve(n);
    }
    void record_block(std::span<const DraftContext> list, size_t total) {
        reserve_ctx(std::max(size_t{draft_window}, total));
        size_t off = 0;
        for (size_t i = 0; i < list.size();) {
            DraftContextBatch batch{};
            const size_t base = off;
            while (i < list.size() && batch.lanes < 24) {
                const auto& it = list[i++];
                if (it.count == 0)
                    continue;
                batch.items[batch.lanes++] = {
                    it.taps, it.lane, it.first, it.count, batch.total_rows,
                };
                batch.total_rows += it.count;
            }
            if (batch.total_rows > 0) {
                ck(draft_context_inputs_batch(
                    batch, ptr<uint16_t>(cj) + (base * kLayers * hidden_width),
                    ptr<int32_t>(cpos) + base, ptr<int64_t>(cslot) + base, stream));
                off += static_cast<size_t>(batch.total_rows);
            }
        }
        const auto n = i32(total);
        auto* const p = ptr<uint8_t>(cq);
        auto* const ks = p + (total * hidden_width);
        ck(linear_prefill_mxfp8(cj.data(), main_proj, cp.data(), n, p,
                                p + (total * kLayers * hidden_width), stream, 1, 2048));
        ck(rms_norm(cp.data(), main_norm.data, cp.data(), n, hidden_width, rms_epsilon, stream));
        const bool fp8 = stages[0].wkv.format == WeightFormat::mxfp8;
        if (fp8)
            ck(quantize_prefill_mxfp8(cp.data(), p, ks, static_cast<int64_t>(n) * hidden_width,
                                      stream));
        for (const auto& st : stages) {
            auto* kv = ptr<uint16_t>(ckv);
            ck(fp8 ? linear_mxfp8(p, ks, st.wkv, kv, n, stream)
                   : linear(cp.data(), st.wkv, kv, n, Scalar::bf16, Scalar::bf16, stream));
            ck(rms_norm(kv, st.kv_norm.data, kv, n, head_width, rms_epsilon, stream));
            ck(rope(kv, ptr<float>(freqs), ptr<int32_t>(cpos), n, 1, head_width, rotary_width,
                    false, stream));
            ck(pack(kv, ptr<int64_t>(cslot), ptr<uint8_t>(st.ring), n, CacheFormat::swa_mxfp8,
                    stream));
        }
        for (const auto& it : list) {
            auto& rec = ctx[it.lane];
            const int32_t end = it.first + it.count;
            rec = {std::max(rec.end == it.first ? rec.first : it.first, end - draft_window), end};
        }
    }
    void prepare(std::span<const DraftRequest> reqs) {
        if (reqs.size() > ctx.size())
            throw std::invalid_argument("too many requests for the DSpark rank");
        const auto n = i32(reqs.size());
        rows = n * kBlk, dev_cnt = ver_cnt = 0;
        result.resize(n), fb_ids.clear(), fb_rows.assign(n, -1);
        if (n == 0)
            return;
        std::ranges::fill(used, uint8_t{0});
        draws.resize(n), anchors.resize(n), positions.resize(rows), spans.resize(rows),
            head_order.resize(rows);
        for (int32_t r = 0; r < n; ++r) {
            const auto& it = reqs[r];
            const auto& av = ctx.at(it.lane);
            if (used[it.lane] != 0 || !std::isfinite(it.temperature) || it.temperature < 0.0 ||
                it.anchor < 0 || it.anchor >= vocabulary ||
                (it.device_verify && it.temperature != 1.0) || !ctx_ready(av, it.anchor_position))
                throw std::invalid_argument("invalid DSpark draft request or missing taps");
            used[it.lane] = 1, anchors[r] = it.anchor, result[r].random = it.random;
            draws[r] = {it.temperature, {}};
            if (it.temperature > 0.0) {
                if (it.device_verify)
                    ++dev_cnt;
                else
                    fb_rows[r] = i32(fb_ids.size()), fb_ids.push_back(r);
                for (auto& u : draws[r].uniform)
                    u = result[r].random.uniform();
            }
            const int32_t blk = r * kBlk;
            const QuerySpan sp(static_cast<int64_t>(it.lane) * draft_window, blk, draft_window,
                               av.first, it.anchor_position + kBlk, it.anchor_position, -1, 0,
                               attention_prefill);
            for (int32_t s = 0; s < kBlk; ++s)
                positions[blk + s] = it.anchor_position + s, spans[blk + s] = sp,
                                head_order[(sz(s) * n) + r] = blk + s;
        }
        reserve_wave(n), prop_ids.reserve(rows);
        probs.reserve(fb_ids.size() * kBlk * vocabulary), reserve_ver(dev_cnt);
    }
    void attend(int32_t l) {
        const auto& st = stages[l];
        begin_mhc(st.amhc, w_res.data(), ptr<float>(w_pre), ptr<float>(w_mix), w_in.data(), rows,
                  stream);
        auto* const qp = ptr<uint8_t>(w_at);
        auto* const qs = qp + (sz(rows) * hidden_width);
        ck(linear_pair_mxfp8(w_in.data(), {st.wq_a, w_ql.data()}, {st.wkv, w_kv.data()}, rows, qp,
                             qs, stream));
        ck(rms_norm(w_ql.data(), st.q_norm.data, w_ql.data(), rows, query_rank, rms_epsilon,
                    stream));
        ck(linear_prefill_mxfp8(w_ql.data(), st.wq_b, w_q.data(), rows, qp, qs, stream));
        ck(rms_norm(w_kv.data(), st.kv_norm.data, w_kv.data(), rows, head_width, rms_epsilon,
                    stream));
        const auto* fr = ptr<float>(freqs);
        const auto* pos = ptr<int32_t>(w_pos);
        ck(rope(w_q.data(), fr, pos, rows, query_heads, head_width, rotary_width, false, stream));
        ck(rope(w_kv.data(), fr, pos, rows, 1, head_width, rotary_width, false, stream));
        ck(pack(w_kv.data(), nullptr, ptr<uint8_t>(w_pk), rows, CacheFormat::swa_mxfp8, stream));
        ck(sparse_attention(w_q.data(), st.sink, ptr<QuerySpan>(w_sp),
                            {ptr<uint8_t>(st.ring), ptr<uint8_t>(w_pk), nullptr, nullptr, 0},
                            nullptr, w_at.data(), rows, query_heads, 0, kScale, stream));
        ck(rope(w_at.data(), fr, pos, rows, query_heads, head_width, rotary_width, true, stream));
        auto* const op = ptr<uint8_t>(w_q);
        auto* const gsc = op + (sz(rows) * draft_output_groups * draft_output_reduction);
        ck(linear_prefill_mxfp8(w_at.data(), st.wo_a, w_go.data(), rows, op, gsc, stream,
                                draft_output_groups));
        const auto& wb = st.wo_b;
        const bool mxfp8 = wb.format == WeightFormat::mxfp8 && wb.rows == hidden_width &&
                           wb.cols == draft_output_width;
        if (mxfp8)
            ck(linear_prefill_mxfp8(w_go.data(), wb, w_out.data(), rows, op,
                                    op + (sz(rows) * draft_output_width), stream));
        else
            ck(linear(w_go.data(), wb, w_out.data(), rows, Scalar::bf16, Scalar::bf16, stream));
        finish_mhc(w_out.data(), w_res.data(), ptr<float>(w_mix), rows, stream);
    }
    void submit_head() const {
        finish_mhc(w_out.data(), w_res.data(), ptr<float>(w_pre), rows, stream);
        ck(mhc_pre(w_res.data(), ptr<float>(w_pre), w_in.data(), rows, hidden_width, stream));
        ck(rms_norm(w_in.data(), head_norm.data, w_out.data(), rows, hidden_width, rms_epsilon,
                    stream));
        ck(gather_rows(w_out.data(), ptr<int32_t>(w_ho), w_in.data(), rows, hidden_width, stream));
        ck(linear_bf16(w_in.data(), head, ptr<float>(w_pb), rows, Scalar::fp32, stream));
    }
    DraftSamplingBatch sample_batch(const int32_t* active) const {
        return {
            ptr<float>(w_pb),
            ptr<int32_t>(w_an),
            ptr<DraftDraws>(w_dr),
            ptr<int32_t>(w_pr),
            w_out.data(),
            active,
            {mk_embed.data, mk_head.data},
        };
    }
    void read_proposals() const {
        const size_t n = rows / kBlk;
        const size_t rb = sz(vocabulary) * 4;
        for (size_t b = 0, e = 0; b < fb_ids.size(); b = e) {
            for (e = b + 1; e < fb_ids.size() && fb_ids[e] == fb_ids[e - 1] + 1; ++e) {
            }
            ck(cudaMemcpy2DAsync(probs.buf.get() + (b * vocabulary), fb_ids.size() * rb,
                                 ptr<float>(w_pb) + (sz(fb_ids[b]) * vocabulary), n * rb,
                                 (e - b) * rb, kBlk, cudaMemcpyDeviceToHost, stream));
        }
        copy_d2h(prop_ids.buf.get(), sz(rows) * 4, w_pr.data(), stream);
        ck(cudaEventRecord(prop_done, stream));
    }
    void submit_layer(int32_t l) {
        if (l == 0)
            ck(dspark_tokens(ptr<int32_t>(w_an), kNoise, ptr<int32_t>(w_id), rows / kBlk, kBlk,
                             stream)),
                ck(embedding(embed.data, vocabulary, hidden_width, ptr<int32_t>(w_id), w_in.data(),
                             rows, stream)),
                ck(mhc_expand(w_in.data(), w_res.data(), ptr<float>(w_pre), rows, hidden_width,
                              stream));
        else
            finish_mhc(w_out.data(), w_res.data(), ptr<float>(w_pre), rows, stream);
        attend(l);
        begin_mhc(stages[l].fmhc, w_res.data(), ptr<float>(w_mix), ptr<float>(w_pre), w_in.data(),
                  rows, stream);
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
        return {
            nullptr,
            ptr<float>(w_pb),
            ptr<int32_t>(w_pr),
            ptr<VerificationDraws>(v_it),
            ptr<VerificationRow>(v_rw),
            ptr<DraftVerificationResult>(v_rs),
            rows / kBlk,
        };
    }
    void prepare_graphs() {
        const auto cap = i32(ctx.size());
        if (cap == 0 || active_lanes.data() != nullptr)
            return;
        reserve_wave(cap), reserve_ver(cap);
        active_lanes.reserve(dev, sizeof(host_active)), ver_geom.reserve(dev, sizeof(host_geom));
        const auto sample = sample_batch(ptr<int32_t>(active_lanes));
        auto verify = ver_batch();
        verify.geometry = ptr<VerificationGeometry>(ver_geom);
        const auto cap_g = [&](const std::function<void()>& fn) {
            auto g = std::make_unique<DecodeGraph>(dev, stream);
            return g->capture(fn) ? std::move(g) : nullptr;
        };
        int32_t lanes = 1;
        int32_t first = 1;
        const auto saved = rows;
        for (auto& b : buckets) {
            b.lanes = lanes;
            for (int32_t seg = 0; seg <= kHead; ++seg) {
                const auto fn = [&](int32_t c) {
                    rows = c * kBlk, seg == kHead ? submit_head() : submit_layer(seg);
                };
                if (first < lanes) {
                    auto g = std::make_unique<DecodeGraph>(dev, stream);
                    if (g->capture_switch(ptr<int32_t>(active_lanes), first, lanes, fn)) {
                        b.proposal[seg] = std::move(g), b.switched[seg] = true;
                        continue;
                    }
                }
                b.proposal[seg] = cap_g([&] { fn(lanes); });
            }
            b.proposal[kSample] = cap_g([&] { ck(draft_sample_bucket(sample, lanes, stream)); });
            b.verification = cap_g([&] { ck(draft_verify_device(verify, lanes, stream)); });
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
        const int32_t rank = k.rank;
        const int32_t n = k.lanes;
        const DeviceGuard guard(dev);
        if (n > 0)
            reserve_ffn_gate({&stages.front().ffn, ffn, dev, stream, n * kBlk, nullptr, nullptr});
        if (fused_logits != ffn->logits.data()) {
            fused_prop = {};
            fused_logits = ffn->logits.data();
        }
        auto& slot = fused_prop.at(sz(n));
        if (slot != nullptr)
            return slot.get();
        const int32_t cap_rows = n * kBlk;
        for (int32_t l = 0; l < kLayers; ++l)
            mega_ffn->prepare_capture(
                l, rank,
                FfnRank(&stages[l].ffn, ffn, dev, stream, cap_rows, w_in.data(), w_out.data()),
                MegaMoePass::draft);
        auto g = std::make_unique<DecodeGraph>(dev, stream);
        const auto saved = rows;
        rows = cap_rows;
        const bool ok = g->capture([&] {
            for (int32_t l = 0; l < kLayers; ++l) {
                if (n > 0)
                    submit_layer(l);
                mega_ffn->enqueue_rank_capture(
                    l, rank,
                    FfnRank(&stages[l].ffn, ffn, dev, stream, cap_rows, w_in.data(), w_out.data()),
                    MegaMoePass::draft);
            }
            if (n > 0) {
                submit_head();
                ck(draft_sample_bucket(sample_batch(nullptr), n, stream));
            }
        });
        rows = saved;
        if (!ok)
            return nullptr;
        slot = std::move(g);
        return slot.get();
    }
    bool prepare_upload(std::span<const DraftRequest> req, bool cuda_graphs) {
        const DeviceGuard guard(dev);
        prepare(req), use_graphs = cuda_graphs && active_lanes.data() != nullptr;
        if (rows <= 0)
            return false;
        if (use_graphs)
            host_active = rows / kBlk,
            copy_h2d(active_lanes.data(), sizeof(host_active), &host_active, stream);
        return upload(w_dr, draws, stream), upload(w_an, anchors, stream),
               upload(w_pos, positions, stream), upload(w_sp, spans, stream),
               upload(w_ho, head_order, stream), true;
    }
    std::vector<DraftTokens> collect_proposals() {
        if (rows <= 0)
            return result;
        const DeviceGuard guard(dev);
        ck(cudaEventSynchronize(prop_done));
        const int32_t n = rows / kBlk;
        for (int32_t k = 0; k < kBlk; ++k)
            for (int32_t i = 0; i < n; ++i) {
                const int32_t t = prop_ids.buf.get()[(sz(k) * n) + i];
                if (t < 0 || t >= vocabulary)
                    throw std::runtime_error("DSpark produced an invalid proposal token");
                result[i].tokens[k] = t;
            }
        return result;
    }
    static bool try_launch_fused_propose(const std::array<DraftModel*, dep_ranks>& ranks) {
        std::array<DecodeGraph*, dep_ranks> fused{};
        for (size_t r = 0; r < dep_ranks; ++r) {
            auto& s = *ranks[r]->state_;
            const int32_t n = s.rows / kBlk;
            if (!s.use_graphs || n > lane_limit || s.rows != n * kBlk)
                return false;
            fused[r] = s.get_fused_prop({i32(r), n});
            if (fused[r] == nullptr)
                return false;
        }
        const auto* const mm = ranks.front()->state_->mega_ffn;
        for (size_t r = 0; r < dep_ranks; ++r)
            mm->set_req_rows(i32(r), ranks[r]->state_->stream, ranks[r]->state_->rows);
        for (size_t r = 0; r < dep_ranks; ++r)
            fused[r]->launch();
        for (const auto* d : ranks) {
            const auto& s = *d->state_;
            if (s.rows > 0) {
                const DeviceGuard guard(s.dev);
                s.read_proposals();
            }
        }
        return true;
    }
    static void finish_eager_propose(const std::array<DraftModel*, dep_ranks>& ranks) {
        for (const auto* d : ranks) {
            const auto& s = *d->state_;
            const DeviceGuard guard(s.dev);
            if (s.rows <= 0)
                continue;
            if (!s.launch_prop(kHead))
                s.submit_head();
            if (!s.launch_prop(kSample))
                ck(draft_sample_bucket(s.sample_batch(nullptr), s.rows / kBlk, s.stream));
            s.read_proposals();
        }
    }
    int32_t dev;
    cudaStream_t stream;
    cudaEvent_t prop_done = nullptr;
    FfnWorkspace* ffn;
    const MegaMoeWorkspace* mega_ffn = nullptr;
    Matrix embed, head, main_proj, main_norm, head_norm, mk_embed, mk_head;
    std::array<DraftStage, kLayers> stages;
    DeviceBuffer freqs, active_lanes, ver_geom, cj, cp, ckv, cpos, cslot, cq, v_it, v_rw, v_rs;
    DeviceBuffer w_dr, w_an, w_id, w_pos, w_sp, w_ho, w_pr, w_in, w_out, w_res, w_pre, w_mix, w_ql,
        w_q, w_at, w_kv, w_pk, w_go, w_pb;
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
    size_t dev_cnt = 0, ver_cnt = 0;
    int32_t rows = 0, host_active = 0;
    VerificationGeometry host_geom{};
    std::array<DraftGraphBucket, kBkt> buckets{};
    const void* fused_logits = nullptr;
    std::array<std::unique_ptr<DecodeGraph>, lane_limit + 1> fused_prop{};
    bool use_graphs = false;
};
DraftModel::DraftModel(const RankWeights& w, DraftPlacement pl, cudaStream_t s, FfnWorkspace& ffn) {
    const DeviceGuard guard(pl.device);
    state_ = std::make_shared<DraftModelState>(w, ffn, pl.rank, s, sz(pl.lanes));
}
void DraftModel::reset(int32_t lane) {
    state_->ctx.at(lane) = {};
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
            (rec.end >= 0 && rec.end != it.first && it.count < draft_window))
            throw std::invalid_argument("invalid DSpark committed context range");
        if (it.count >= 8)
            s.record_block({&it, 1}, it.count);
        else
            pending[cnt++] = it, tot += it.count;
    }
    if (cnt != 0)
        s.record_block({pending.data(), cnt}, tot);
}
void DraftModel::reserve_workspace() {
    auto& s = *state_;
    const DeviceGuard guard(s.dev);
    const size_t lanes = s.ctx.size();
    s.reserve_ctx(std::max(size_t{draft_window}, lanes * 7)), s.reserve_wave(lanes),
        s.reserve_ver(lanes);
    MegaMoeWorkspace::reserve_routes(FfnRank(&s.stages.front().ffn, s.ffn, s.dev, s.stream,
                                             i32(lanes) * kBlk, nullptr, nullptr));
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
    return b + total_bytes(s.freqs, s.active_lanes, s.ver_geom, s.cj, s.cp, s.ckv, s.cpos, s.cslot,
                           s.cq, s.v_it, s.v_rw, s.v_rs, s.w_dr, s.w_an, s.w_id, s.w_pos, s.w_sp,
                           s.w_ho, s.w_pr, s.w_in, s.w_out, s.w_res, s.w_pre, s.w_mix, s.w_ql,
                           s.w_q, s.w_at, s.w_kv, s.w_pk, s.w_go, s.w_pb);
}
void DraftModel::bind_ffn(MegaMoeWorkspace& ws, const std::array<DraftModel*, dep_ranks>& ranks) {
    std::array<int, dep_ranks> devs{};
    for (int r = 0; r < dep_ranks; ++r)
        ranks[r]->state_->mega_ffn = &ws, devs[r] = ranks[r]->state_->dev;
    for (int l = 0; l < kLayers; ++l) {
        std::array<const MegaMoeWeights*, dep_ranks> pk{};
        for (int r = 0; r < dep_ranks; ++r)
            pk[r] = ranks[r]->state_->stages[l].ffn.packed;
        ws.bind(l, pk, devs, MegaMoePass::draft);
    }
}
void DraftModel::launch_propose_wave(
    const std::array<DraftModel*, dep_ranks>& ranks,
    const std::array<std::span<const DraftRequest>, dep_ranks>& reqs, bool cuda_graphs) {
    bool active = false;
    for (size_t r = 0; r < dep_ranks; ++r)
        active |= ranks[r]->state_->prepare_upload(reqs[r], cuda_graphs);
    if (!active)
        return;
    if (cuda_graphs && ranks.front()->state_->mega_ffn != nullptr &&
        DraftModelState::try_launch_fused_propose(ranks))
        return;
    for (int32_t l = 0; l < kLayers; ++l) {
        std::array<FfnRank, dep_ranks> subs{};
        for (size_t r = 0; r < dep_ranks; ++r) {
            auto& s = *ranks[r]->state_;
            const DeviceGuard guard(s.dev);
            if (s.rows > 0 && !s.launch_prop(l))
                s.submit_layer(l);
            subs[r] = FfnRank(&s.stages[l].ffn, s.ffn, s.dev, s.stream, s.rows, s.w_in.data(),
                              s.w_out.data());
        }
        ranks.front()->state_->mega_ffn->forward(l, subs, MegaMoePass::draft);
    }
    DraftModelState::finish_eager_propose(ranks);
}
std::array<std::vector<DraftTokens>, dep_ranks>
DraftModel::finish_propose_wave(const std::array<DraftModel*, dep_ranks>& ranks) {
    std::array<std::vector<DraftTokens>, dep_ranks> out;
    for (size_t r = 0; r < dep_ranks; ++r)
        out[r] = ranks[r]->state_->collect_proposals();
    return out;
}
std::array<std::vector<DraftTokens>, dep_ranks>
DraftModel::propose_wave(const std::array<DraftModel*, dep_ranks>& ranks,
                         const std::array<std::span<const DraftRequest>, dep_ranks>& reqs,
                         bool cuda_graphs) {
    launch_propose_wave(ranks, reqs, cuda_graphs);
    return finish_propose_wave(ranks);
}
DraftCommit DraftModel::verify(size_t row, std::span<const float> target_rows,
                               DraftRandom& random) const {
    const auto& blk = state_->result.at(row);
    const bool greedy = state_->draws[row].temperature == 0.0;
    std::array<std::span<const float>, kBlk> props{};
    if (!greedy) {
        const auto fb = state_->fb_rows[row];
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
    for (size_t i = 0; i < items.size(); ++i) {
        const auto it = items[i];
        const auto& prop = s.result.at(it.proposal_row);
        if (it.score_offset < 0 || s.draws[it.proposal_row].temperature != 1.0 ||
            s.fb_rows[it.proposal_row] >= 0)
            throw std::logic_error("invalid DSpark device verification request");
        auto& in = s.vh_it.buf.get()[i];
        in.item = it, in.random = prop.random;
        for (auto& u : in.uniform)
            u = in.random.uniform();
    }
    const DeviceGuard guard(s.dev);
    const auto n = i32(items.size());
    copy_h2d(s.v_it.data(), items.size() * sizeof(VerificationDraws), s.vh_it.buf.get(), s.stream);
    if (const auto* b = cuda_graphs ? s.pick_bucket(n) : nullptr;
        b == nullptr || b->verification == nullptr) {
        auto verify = s.ver_batch();
        verify.target_logits = target_logits;
        ck(draft_verify_device(verify, n, s.stream));
    } else {
        s.host_geom = {target_logits, s.rows / kBlk, n};
        copy_h2d(s.ver_geom.data(), sizeof(s.host_geom), &s.host_geom, s.stream);
        b->verification->launch();
    }
    copy_d2h(s.vh_rs.buf.get(), items.size() * sizeof(DraftVerificationResult), s.v_rs.data(),
             s.stream);
    s.ver_cnt = items.size();
}
std::span<const DraftVerificationResult> DraftModel::verification_results() const {
    return {state_->vh_rs.buf.get(), state_->ver_cnt};
}
}
