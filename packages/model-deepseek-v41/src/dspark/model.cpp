#include "sglang/model_deepseek_v41/runtime.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace sglang::deepseek_v41 {
namespace {
constexpr size_t draft_buckets = 6;
constexpr int32_t draft_noise = 128799;
constexpr float sm_scale = 0.0441941738F;
constexpr int32_t head_seg = detail::draft_layers;
constexpr int32_t sample_seg = head_seg + 1;
static_assert(draft_output_width + (draft_output_width / 32) <=
              bf16_bytes * query_heads * head_width);
static_assert((draft_output_groups * draft_output_reduction) +
                  ((draft_output_groups * draft_output_reduction) / 32) <=
              bf16_bytes * query_heads * head_width);
template <class T> T* as(const DeviceBuffer& b) {
    return static_cast<T*>(b.data());
}
template <class... Bs> size_t total_bytes(const Bs&... bs) noexcept {
    return (bs.size() + ...);
}
template <class T> void upload(DeviceBuffer& d, const std::vector<T>& h, cudaStream_t s) {
    copy_h2d(d.data(), h.size() * sizeof(T), h.data(), s);
}
void reserve_many(int dev, std::initializer_list<std::pair<DeviceBuffer*, size_t>> list) {
    for (const auto& [b, n] : list)
        b->reserve(dev, n);
}
template <class T> struct Pinned {
    Pinned() = default;
    ~Pinned() {
        if (ptr != nullptr)
            static_cast<void>(cudaFreeHost(ptr));
    }
    Pinned(const Pinned&) = delete;
    Pinned& operator=(const Pinned&) = delete;
    Pinned(Pinned&&) = delete;
    Pinned& operator=(Pinned&&) = delete;
    void reserve(size_t n) {
        if (n <= cap)
            return;
        T* p = nullptr;
        check_cuda(cudaMallocHost(reinterpret_cast<void**>(&p), n * sizeof(T)));
        if (ptr != nullptr)
            static_cast<void>(cudaFreeHost(ptr));
        ptr = p;
        cap = n;
    }
    T* ptr = nullptr;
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
struct DraftGraphBucket {
    int32_t lanes = 0;
    std::array<std::unique_ptr<DraftGraphSwitch>, head_seg + 1> compute;
    std::array<std::unique_ptr<DecodeGraph>, sample_seg + 1> proposal;
    std::unique_ptr<DecodeGraph> verification;
};
}
struct DraftModelState {
    DraftModelState(const RankWeights& w, FfnWorkspace& ws, int32_t rank, cudaStream_t s,
                    size_t lanes)
        : dev(w.device()), stream(s), ffn(ws), embed(w.at("embed.weight")),
          head(w.at("head.weight")), main_proj(w.at("mtp.0.main_proj.weight")),
          main_norm(w.at("mtp.0.main_norm.weight")), head_norm(w.at("mtp.2.norm.weight")),
          mk_embed(w.at("mtp.2.markov_head.embed.weight")),
          mk_head(w.at("mtp.2.markov_head.head.weight")),
          stages{
              DraftStage(w, rank, "mtp.0", lanes),
              DraftStage(w, rank, "mtp.1", lanes),
              DraftStage(w, rank, "mtp.2", lanes),
          },
          freqs(dev, static_cast<size_t>(rotary_width / 2) * 4), ctx(lanes), used(lanes) {
        std::array<float, rotary_width / 2> h{};
        for (size_t i = 0; i < h.size(); ++i)
            h[i] =
                static_cast<float>(std::pow(10000.0, -2.0 * static_cast<double>(i) / rotary_width));
        check_cuda(cudaMemcpy(freqs.data(), h.data(), sizeof(h), cudaMemcpyHostToDevice));
    }
    void reserve_ctx(size_t n) {
        constexpr size_t jw = static_cast<size_t>(detail::draft_layers) * hidden_width;
        reserve_many(dev, {
                              {&cj, n * jw * 2},
                              {&cp, n * hidden_width * 2},
                              {&ckv, n * head_width * 2},
                              {&cpos, n * 4},
                              {&cslot, n * 8},
                              {&cq, n * (jw + (jw / 32) + 64)},
                          });
    }
    void reserve_wave(size_t reqs) {
        const size_t n = reqs * draft_block_size;
        const size_t hb = n * hidden_width * 2;
        reserve_many(dev, {
                              {&w_dr, reqs * sizeof(DraftDraws)},
                              {&w_an, reqs * 4},
                              {&w_id, n * 4},
                              {&w_pos, n * 4},
                              {&w_sp, n * sizeof(QuerySpan)},
                              {&w_ho, n * 4},
                              {&w_pr, n * 4},
                              {&w_in, hb},
                              {&w_out, hb},
                              {&w_res, hb * hc_streams},
                              {&w_pre, n * hc_coefficients * 4},
                              {&w_mix, n * hc_coefficients * 4},
                              {&w_ql, n * query_rank * 2},
                              {&w_q, n * query_heads * head_width * 2},
                              {&w_at, n * query_heads * head_width * 2},
                              {&w_kv, n * head_width * 2},
                              {&w_pk, n * swa_row_bytes},
                              {&w_go, n * draft_output_width * 2},
                              {&w_pb, n * vocabulary * 4},
                          });
    }
    void reserve_ver(size_t n) {
        reserve_many(dev, {
                              {&v_it, n * sizeof(VerificationDraws)},
                              {&v_rw, n * (draft_block_size + 1) * sizeof(VerificationRow)},
                              {&v_rs, n * sizeof(DraftVerificationResult)},
                          });
        vh_it.reserve(n);
        vh_rs.reserve(n);
    }
    void record_block(std::span<const DraftContext> list, size_t total) {
        reserve_ctx(std::max(static_cast<size_t>(draft_window), total));
        size_t off = 0;
        for (const auto& [taps, lane, first, count] : list) {
            check_cuda(draft_context_inputs(
                taps[0], taps[1], taps[2],
                as<uint16_t>(cj) + (off * detail::draft_layers * hidden_width),
                as<int32_t>(cpos) + off, as<int64_t>(cslot) + off, lane, first, count, stream));
            off += count;
        }
        const auto n = static_cast<int32_t>(total);
        auto* const p = as<uint8_t>(cq);
        check_cuda(linear_prefill_mxfp8_wide(cj.data(), main_proj, cp.data(), n, p,
                                             p + (total * detail::draft_layers * hidden_width),
                                             stream));
        check_cuda(
            rms_norm(cp.data(), main_norm.data, cp.data(), n, hidden_width, rms_epsilon, stream));
        auto* const ks = p + (total * hidden_width);
        const bool fp8 = stages[0].wkv.format == WeightFormat::mxfp8;
        if (fp8)
            check_cuda(quantize_prefill_mxfp8(cp.data(), p, ks,
                                              static_cast<int64_t>(n) * hidden_width, stream));
        for (int32_t l = 0; l < detail::draft_layers; ++l) {
            const auto& st = stages[l];
            auto* kv = as<uint16_t>(ckv);
            check_cuda(fp8 ? linear_mxfp8(p, ks, st.wkv, kv, n, stream)
                           : linear(cp.data(), st.wkv, kv, n, Scalar::bf16, Scalar::bf16, stream));
            check_cuda(rms_norm(kv, st.kv_norm.data, kv, n, head_width, rms_epsilon, stream));
            check_cuda(rope(kv, as<float>(freqs), as<int32_t>(cpos), n, 1, head_width, rotary_width,
                            false, stream));
            check_cuda(pack(kv, as<int64_t>(cslot), as<uint8_t>(st.ring), n, CacheFormat::swa_mxfp8,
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
        const auto n = static_cast<int32_t>(reqs.size());
        rows = n * draft_block_size;
        result.resize(n);
        dev_cnt = 0;
        ver_cnt = 0;
        fb_ids.clear();
        fb_rows.assign(n, -1);
        if (n == 0)
            return;
        std::ranges::fill(used, uint8_t{0});
        draws.resize(n);
        anchors.resize(n);
        positions.resize(rows);
        spans.resize(rows);
        head_order.resize(rows);
        for (int32_t r = 0; r < n; ++r) {
            const auto& it = reqs[r];
            const auto& av = ctx.at(it.lane);
            const bool ok = it.anchor_position >= 0 && it.anchor_position < max_positions &&
                            ((it.anchor_position == 0 && av.end < 0) ||
                             (av.end == it.anchor_position &&
                              av.first <= std::max(0, it.anchor_position - draft_window)));
            if (used[it.lane] != 0 || !std::isfinite(it.temperature) || it.temperature < 0.0 ||
                it.anchor < 0 || it.anchor >= vocabulary ||
                (it.device_verify && it.temperature != 1.0) || !ok)
                throw std::invalid_argument("invalid DSpark draft request or missing taps");
            used[it.lane] = 1;
            anchors[r] = it.anchor;
            result[r].random = it.random;
            draws[r] = {it.temperature, {}};
            if (it.temperature > 0.0) {
                if (it.device_verify) {
                    ++dev_cnt;
                } else {
                    fb_rows[r] = static_cast<int32_t>(fb_ids.size());
                    fb_ids.push_back(r);
                }
                for (auto& u : draws[r].uniform)
                    u = result[r].random.uniform();
            }
            const int32_t blk = r * draft_block_size;
            const QuerySpan sp{
                static_cast<int64_t>(it.lane) * draft_window,
                blk,
                draft_window,
                av.first,
                it.anchor_position + draft_block_size,
                it.anchor_position,
                -1,
                0,
                SGLANG_DEEPSEEK_V41_ATTENTION_PREFILL,
            };
            for (int32_t s = 0; s < draft_block_size; ++s) {
                positions[blk + s] = it.anchor_position + s;
                spans[blk + s] = sp;
                head_order[(static_cast<size_t>(s) * n) + r] = blk + s;
            }
        }
        reserve_wave(n);
        prop_ids.reserve(rows);
        probs.reserve(fb_ids.size() * draft_block_size * vocabulary);
        reserve_ver(dev_cnt);
    }
    void attend(int32_t l) {
        const auto& st = stages[l];
        begin_mhc(st.amhc, w_res.data(), as<float>(w_pre), as<float>(w_mix), w_in.data(), rows,
                  stream);
        auto* const qp = as<uint8_t>(w_at);
        auto* const qs = qp + (static_cast<size_t>(rows) * hidden_width);
        check_cuda(linear_pair_mxfp8(w_in.data(), {st.wq_a, w_ql.data()}, {st.wkv, w_kv.data()},
                                     rows, qp, qs, stream));
        check_cuda(rms_norm(w_ql.data(), st.q_norm.data, w_ql.data(), rows, query_rank, rms_epsilon,
                            stream));
        check_cuda(linear_prefill_mxfp8(w_ql.data(), st.wq_b, w_q.data(), rows, qp, qs, stream));
        check_cuda(rms_norm(w_kv.data(), st.kv_norm.data, w_kv.data(), rows, head_width,
                            rms_epsilon, stream));
        const auto* fr = as<float>(freqs);
        const auto* pos = as<int32_t>(w_pos);
        check_cuda(
            rope(w_q.data(), fr, pos, rows, query_heads, head_width, rotary_width, false, stream));
        check_cuda(rope(w_kv.data(), fr, pos, rows, 1, head_width, rotary_width, false, stream));
        check_cuda(
            pack(w_kv.data(), nullptr, as<uint8_t>(w_pk), rows, CacheFormat::swa_mxfp8, stream));
        const CacheView cv{as<uint8_t>(st.ring), as<uint8_t>(w_pk), nullptr, nullptr, 0};
        check_cuda(sparse_attention(w_q.data(), st.sink, as<QuerySpan>(w_sp), cv, nullptr,
                                    w_at.data(), rows, query_heads, 0, sm_scale, stream));
        check_cuda(
            rope(w_at.data(), fr, pos, rows, query_heads, head_width, rotary_width, true, stream));
        auto* const op = as<uint8_t>(w_q);
        auto* const gsc =
            op + (static_cast<size_t>(rows) * draft_output_groups * draft_output_reduction);
        check_cuda(linear_prefill_mxfp8_grouped(w_at.data(), st.wo_a, w_go.data(), rows,
                                                draft_output_groups, op, gsc, stream));
        const auto& wb = st.wo_b;
        const bool ck = wb.format == WeightFormat::mxfp8 && wb.rows == hidden_width &&
                        wb.cols == draft_output_width;
        if (ck && (rows == draft_block_size || rows == 40 || rows == 80))
            check_cuda(linear_prefill_mxfp8(w_go.data(), wb, w_out.data(), rows, op,
                                            op + (static_cast<size_t>(rows) * draft_output_width),
                                            stream));
        else if (ck && rows >= 45 && rows <= 75)
            check_cuda(dspark_output_mxfp8(w_go.data(), wb, w_out.data(), rows, w_q.data(),
                                           w_q.size(), stream));
        else
            check_cuda(
                linear(w_go.data(), wb, w_out.data(), rows, Scalar::bf16, Scalar::bf16, stream));
        finish_mhc(w_out.data(), w_res.data(), as<float>(w_mix), rows, stream);
    }
    void submit_head() const {
        finish_mhc(w_out.data(), w_res.data(), as<float>(w_pre), rows, stream);
        check_cuda(
            mhc_pre(w_res.data(), as<float>(w_pre), w_in.data(), rows, hidden_width, stream));
        check_cuda(rms_norm(w_in.data(), head_norm.data, w_out.data(), rows, hidden_width,
                            rms_epsilon, stream));
        check_cuda(
            gather_rows(w_out.data(), as<int32_t>(w_ho), w_in.data(), rows, hidden_width, stream));
        check_cuda(linear_bf16(w_in.data(), head, as<float>(w_pb), rows, Scalar::fp32, stream));
    }
    void submit_markov() const {
        const int32_t n = rows / draft_block_size;
        const auto* prev = as<int32_t>(w_an);
        for (int32_t s = 0; s < draft_block_size; ++s) {
            const size_t off = static_cast<size_t>(s) * n;
            auto* out = as<float>(w_pb) + (off * vocabulary);
            auto* toks = as<int32_t>(w_pr) + off;
            check_cuda(draft_markov(out, prev, {mk_embed.data, mk_head.data}, n, stream));
            check_cuda(draft_sample(out, n, as<DraftDraws>(w_dr), toks, w_out.data(), s, stream));
            prev = toks;
        }
    }
    void read_proposals() const {
        const auto n = static_cast<size_t>(rows / draft_block_size);
        const size_t rb = static_cast<size_t>(vocabulary) * 4;
        for (size_t b = 0; b < fb_ids.size();) {
            size_t e = b + 1;
            while (e < fb_ids.size() && fb_ids[e] == fb_ids[e - 1] + 1)
                ++e;
            check_cuda(cudaMemcpy2DAsync(
                probs.ptr + (b * vocabulary), fb_ids.size() * rb,
                as<float>(w_pb) + (static_cast<size_t>(fb_ids[b]) * vocabulary), n * rb,
                (e - b) * rb, draft_block_size, cudaMemcpyDeviceToHost, stream));
            b = e;
        }
        copy_d2h(prop_ids.ptr, static_cast<size_t>(rows) * 4, w_pr.data(), stream);
    }
    void submit_layer(int32_t l) {
        if (l == 0) {
            check_cuda(dspark_tokens(as<int32_t>(w_an), draft_noise, as<int32_t>(w_id),
                                     rows / draft_block_size, draft_block_size, stream));
            check_cuda(embedding(embed.data, vocabulary, hidden_width, as<int32_t>(w_id),
                                 w_in.data(), rows, stream));
            check_cuda(mhc_expand(w_in.data(), w_res.data(), as<float>(w_pre), rows, hidden_width,
                                  stream));
        } else {
            finish_mhc(w_out.data(), w_res.data(), as<float>(w_pre), rows, stream);
        }
        attend(l);
        begin_mhc(stages[l].fmhc, w_res.data(), as<float>(w_mix), as<float>(w_pre), w_in.data(),
                  rows, stream);
    }
    const DraftGraphBucket* pick_bucket(int32_t n) const {
        const auto* f = std::ranges::find_if(buckets, [n](const auto& b) { return b.lanes >= n; });
        return f == buckets.end() ? nullptr : &*f;
    }
    bool launch_prop(int32_t seg) const {
        const auto n = rows / draft_block_size;
        const auto* b = use_graphs ? pick_bucket(n) : nullptr;
        if (b == nullptr)
            return false;
        if (seg < sample_seg && b->compute[seg] != nullptr) {
            b->compute[seg]->launch();
            return true;
        }
        const auto& g = b->proposal[seg];
        if (g == nullptr || (seg != sample_seg && b->lanes != n))
            return false;
        g->launch();
        return true;
    }
    DeviceVerification ver_batch(float* target_logits) const {
        return {
            target_logits,
            as<float>(w_pb),
            as<int32_t>(w_pr),
            as<VerificationDraws>(v_it),
            as<VerificationRow>(v_rw),
            as<DraftVerificationResult>(v_rs),
            rows / draft_block_size,
        };
    }
    void prepare_graphs() {
        const auto cap = static_cast<int32_t>(ctx.size());
        if (cap == 0 || active_lanes.data() != nullptr)
            return;
        reserve_wave(cap);
        reserve_ver(cap);
        active_lanes.reserve(dev, sizeof(host_active));
        ver_geom.reserve(dev, sizeof(host_geom));
        const DraftSamplingBatch sample{
            as<float>(w_pb),
            as<int32_t>(w_an),
            as<DraftDraws>(w_dr),
            as<int32_t>(w_pr),
            w_out.data(),
            as<int32_t>(active_lanes),
            {mk_embed.data, mk_head.data},
        };
        auto verify = ver_batch(nullptr);
        verify.geometry = as<VerificationGeometry>(ver_geom);
        const auto cap_g = [&](const std::function<void()>& fn) -> std::unique_ptr<DecodeGraph> {
            auto g = std::make_unique<DecodeGraph>(dev, stream);
            return g->capture(fn) ? std::move(g) : nullptr;
        };
        int32_t lanes = 1;
        int32_t first = 1;
        const auto saved = rows;
        for (auto& b : buckets) {
            b.lanes = lanes;
            for (int32_t seg = 0; seg <= head_seg; ++seg) {
                const auto fn = [&](int32_t c) {
                    rows = c * draft_block_size;
                    seg == head_seg ? submit_head() : submit_layer(seg);
                };
                if (first < lanes) {
                    auto g = std::make_unique<DraftGraphSwitch>(dev, stream);
                    if (g->capture(as<int32_t>(active_lanes), first, lanes, fn)) {
                        b.compute[seg] = std::move(g);
                        continue;
                    }
                }
                b.proposal[seg] = cap_g([&] { fn(lanes); });
            }
            b.proposal[sample_seg] =
                cap_g([&] { check_cuda(draft_sample_bucket(sample, lanes, stream)); });
            b.verification = cap_g([&] { check_cuda(draft_verify_device(verify, lanes, stream)); });
            if (lanes == cap)
                break;
            first = lanes + 1;
            lanes = std::min(lanes * 2, cap);
        }
        rows = saved;
    }
    int32_t dev;
    cudaStream_t stream;
    FfnWorkspace& ffn;
    const MegaMoeWorkspace* mega_ffn = nullptr;
    Matrix embed, head, main_proj, main_norm, head_norm, mk_embed, mk_head;
    std::array<DraftStage, detail::draft_layers> stages;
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
    bool prepare_upload(std::span<const DraftRequest> req, bool cuda_graphs) {
        const DeviceGuard guard(dev);
        prepare(req);
        use_graphs = cuda_graphs && active_lanes.data() != nullptr;
        if (rows <= 0)
            return false;
        if (use_graphs) {
            host_active = rows / draft_block_size;
            copy_h2d(active_lanes.data(), sizeof(host_active), &host_active, stream);
        }
        upload(w_dr, draws, stream);
        upload(w_an, anchors, stream);
        upload(w_pos, positions, stream);
        upload(w_sp, spans, stream);
        upload(w_ho, head_order, stream);
        return true;
    }
    std::vector<DraftTokens> collect_proposals() {
        if (rows <= 0)
            return result;
        const DeviceGuard guard(dev);
        check_cuda(cudaStreamSynchronize(stream));
        const int32_t n = rows / draft_block_size;
        for (int32_t k = 0; k < draft_block_size; ++k)
            for (int32_t i = 0; i < n; ++i) {
                const int32_t t = prop_ids.ptr[(static_cast<size_t>(k) * n) + i];
                if (t < 0 || t >= vocabulary)
                    throw std::runtime_error("DSpark produced an invalid proposal token");
                result[i].tokens[k] = t;
            }
        return result;
    }
    size_t dev_cnt = 0, ver_cnt = 0;
    int32_t rows = 0, host_active = 0;
    VerificationGeometry host_geom{};
    std::array<DraftGraphBucket, draft_buckets> buckets{};
    bool use_graphs = false;
};
DraftModel::DraftModel(const RankWeights& w, DraftPlacement placement, cudaStream_t s,
                       FfnWorkspace& ffn) {
    const DeviceGuard guard(placement.device);
    state_ = std::make_unique<DraftModelState>(w, ffn, placement.rank, s,
                                               static_cast<size_t>(placement.lanes));
}
DraftModel::~DraftModel() = default;
void DraftModel::reset(int32_t lane) {
    state_->ctx.at(lane) = {};
}
bool DraftModel::ready(DraftPosition target) const {
    const auto& c = state_->ctx.at(target.lane);
    return target.pos >= 0 && target.pos < max_positions &&
           ((target.pos == 0 && c.end < 0) ||
            (c.end == target.pos && c.first <= std::max(0, target.pos - draft_window)));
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
        if (it.count >= 8) {
            s.record_block({&it, 1}, it.count);
        } else {
            pending[cnt++] = it;
            tot += it.count;
        }
    }
    if (cnt != 0)
        s.record_block({pending.data(), cnt}, tot);
}
void DraftModel::reserve_workspace() {
    auto& s = *state_;
    const DeviceGuard guard(s.dev);
    const size_t lanes = s.ctx.size();
    s.reserve_ctx(std::max(size_t{draft_window}, lanes * 7));
    s.reserve_wave(lanes);
    s.reserve_ver(lanes);
    MegaMoeWorkspace::reserve_routes({
        &s.stages.front().ffn,
        &s.ffn,
        s.dev,
        s.stream,
        static_cast<int32_t>(lanes) * draft_block_size,
        nullptr,
        nullptr,
    });
}
size_t DraftModel::window_bytes() const noexcept {
    size_t b = 0;
    for (const auto& st : state_->stages)
        b += st.ring.size();
    return b;
}
void DraftModel::prepare_graphs() {
    const DeviceGuard guard(state_->dev);
    state_->prepare_graphs();
}
size_t DraftModel::device_bytes() const noexcept {
    const auto& s = *state_;
    return window_bytes() + total_bytes(s.freqs, s.active_lanes, s.ver_geom, s.cj, s.cp, s.ckv,
                                        s.cpos, s.cslot, s.cq, s.v_it, s.v_rw, s.v_rs, s.w_dr,
                                        s.w_an, s.w_id, s.w_pos, s.w_sp, s.w_ho, s.w_pr, s.w_in,
                                        s.w_out, s.w_res, s.w_pre, s.w_mix, s.w_ql, s.w_q, s.w_at,
                                        s.w_kv, s.w_pk, s.w_go, s.w_pb);
}
void DraftModel::bind_ffn(MegaMoeWorkspace& ws, const std::array<DraftModel*, dep_ranks>& ranks) {
    std::array<int, dep_ranks> devs{};
    for (int r = 0; r < dep_ranks; ++r) {
        ranks[r]->state_->mega_ffn = &ws;
        devs[r] = ranks[r]->state_->dev;
    }
    for (int l = 0; l < detail::draft_layers; ++l) {
        std::array<const MegaMoeWeights*, dep_ranks> packed{};
        for (int r = 0; r < dep_ranks; ++r)
            packed[r] = ranks[r]->state_->stages[l].ffn.packed;
        ws.bind(l, packed, devs, MegaMoePass::draft);
    }
}
std::array<std::vector<DraftTokens>, dep_ranks>
DraftModel::propose_wave(const SglangDepV1& dep, SglangDepGroupV1* group,
                         const std::array<DraftModel*, dep_ranks>& ranks,
                         const std::array<std::span<const DraftRequest>, dep_ranks>& reqs,
                         bool cuda_graphs) {
    static_cast<void>(dep);
    static_cast<void>(group);
    bool active = false;
    for (size_t r = 0; r < dep_ranks; ++r)
        active |= ranks[r]->state_->prepare_upload(reqs[r], cuda_graphs);
    for (int32_t l = 0; active && l < detail::draft_layers; ++l) {
        std::array<FfnRank, dep_ranks> subs{};
        for (size_t r = 0; r < dep_ranks; ++r) {
            auto& s = *ranks[r]->state_;
            const DeviceGuard guard(s.dev);
            if (s.rows > 0 && !s.launch_prop(l))
                s.submit_layer(l);
            subs[r] = {
                &s.stages[l].ffn, &s.ffn, s.dev, s.stream, s.rows, s.w_in.data(), s.w_out.data(),
            };
        }
        ranks.front()->state_->mega_ffn->forward(l, subs, MegaMoePass::draft);
    }
    for (const auto* d : ranks) {
        const auto& s = *d->state_;
        const DeviceGuard guard(s.dev);
        if (s.rows > 0) {
            if (!s.launch_prop(head_seg))
                s.submit_head();
            if (!s.launch_prop(sample_seg))
                s.submit_markov();
            s.read_proposals();
        }
    }
    std::array<std::vector<DraftTokens>, dep_ranks> out;
    for (size_t r = 0; r < dep_ranks; ++r)
        out[r] = ranks[r]->state_->collect_proposals();
    return out;
}
DraftCommit DraftModel::verify(size_t row, std::span<const float> target_rows,
                               DraftRandom& random) const {
    const auto& blk = state_->result.at(row);
    const bool greedy = state_->draws[row].temperature == 0.0;
    std::array<std::span<const float>, draft_block_size> props{};
    if (!greedy) {
        const auto fb = state_->fb_rows[row];
        if (fb < 0)
            throw std::logic_error("DSpark verification proposal belongs to the device path");
        for (size_t s = 0; s < draft_block_size; ++s)
            props[s] = {state_->probs.ptr +
                            (((s * state_->fb_ids.size()) + static_cast<size_t>(fb)) * vocabulary),
                        vocabulary};
    }
    return verify_draft(blk.tokens, target_rows, props, vocabulary, greedy, random);
}
void DraftModel::launch_verification(float* target_logits, std::span<const DraftVerification> items,
                                     bool cuda_graphs) {
    auto& s = *state_;
    s.ver_cnt = 0;
    if (items.empty())
        return;
    if (items.size() > s.dev_cnt)
        throw std::logic_error("too many DSpark device verification requests");
    for (size_t i = 0; i < items.size(); ++i) {
        const auto it = items[i];
        const auto& prop = s.result.at(it.proposal_row);
        if (it.score_offset < 0 || s.draws[it.proposal_row].temperature != 1.0 ||
            s.fb_rows[it.proposal_row] >= 0)
            throw std::logic_error("invalid DSpark device verification request");
        auto& in = s.vh_it.ptr[i];
        in.item = it;
        in.random = prop.random;
        for (auto& u : in.uniform)
            u = in.random.uniform();
    }
    const DeviceGuard guard(s.dev);
    const auto n = static_cast<int32_t>(items.size());
    copy_h2d(s.v_it.data(), items.size() * sizeof(VerificationDraws), s.vh_it.ptr, s.stream);
    const auto* b = cuda_graphs ? s.pick_bucket(n) : nullptr;
    if (b == nullptr || b->verification == nullptr) {
        check_cuda(draft_verify_device(s.ver_batch(target_logits), n, s.stream));
    } else {
        s.host_geom = {target_logits, s.rows / draft_block_size, n};
        copy_h2d(s.ver_geom.data(), sizeof(s.host_geom), &s.host_geom, s.stream);
        b->verification->launch();
    }
    copy_d2h(s.vh_rs.ptr, items.size() * sizeof(DraftVerificationResult), s.v_rs.data(), s.stream);
    s.ver_cnt = items.size();
}
std::span<const DraftVerificationResult> DraftModel::verification_results() const {
    return {state_->vh_rs.ptr, state_->ver_cnt};
}
}
