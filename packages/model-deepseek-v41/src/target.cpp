#include "sglang/model_deepseek_v41/runtime.h"
#include <algorithm>
#include <stdexcept>
#include <utility>
namespace sglang::deepseek_v41 {
namespace {
constexpr int score_lanes = 24;
constexpr int score_decode_width = 6;
constexpr int score_batch_size = score_lanes * score_decode_width;
constexpr size_t row_bytes = size_t{hidden_width} * 2;
constexpr int first_tap = target_layers - 3;
constexpr std::array decode_buckets{1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 72, 96, 144};
struct Layer {
    MhcWeights attention, ffn;
    FfnWeights weights;
};
struct PinnedSamples {
    std::array<OrdinarySample, score_lanes> inputs;
    std::array<int32_t, score_lanes> tokens;
};
void free_pinned(void* p) noexcept {
    static_cast<void>(cudaFreeHost(p));
}
using PinnedPtr = std::unique_ptr<void, decltype(&free_pinned)>;
template <class... B> size_t total_bytes(const B&... b) noexcept {
    return (b.size() + ...);
}
void reserve_many(int dev, std::initializer_list<std::pair<DeviceBuffer*, size_t>> list) {
    for (const auto& [buf, n] : list)
        buf->reserve(dev, n);
}
struct Work {
    explicit Work(int dev) : prenorm(dev) {
    }
    size_t bytes() const noexcept {
        return total_bytes(ids, res, in, out, amix, fmix, taps[0], taps[1], taps[2]) +
               TargetMhcPrenorm::device_bytes();
    }
    TargetMhcPrenorm prenorm;
    DeviceBuffer ids, res, in, out, amix, fmix;
    std::array<DeviceBuffer, 3> taps;
};
struct RankState {
    RankState(const RankWeights& w, int rank, TargetModelConfig cfg)
        : dev(w.device()), embed(w.at("embed.weight")), norm(w.at("norm.weight")),
          head(w.at("head.weight")), stream(dev), rw(w), work(dev), alt(dev),
          attn(w, cfg.lanes, cfg.page_tokens, cfg.page_capacity) {
        if (head.format != WeightFormat::bf16 || head.rows != vocabulary ||
            head.cols != hidden_width)
            throw std::invalid_argument("Invalid DeepSeek target vocabulary weight");
        reserve_scores(static_cast<size_t>(cfg.lanes) * (cfg.draft ? score_decode_width : 1));
        layers.reserve(target_layers);
        for (int l = 0; l < target_layers; ++l) {
            const auto p = "layers." + std::to_string(l);
            layers.push_back({
                load_mhc(w, p, MhcBranch::attention),
                load_mhc(w, p, MhcBranch::ffn),
                load_ffn(w, p, rank),
            });
        }
        if (cfg.draft)
            draft = std::make_unique<DraftModel>(w, DraftPlacement{rank, dev, cfg.lanes},
                                                 stream.get(), ffn);
    }
    void reserve_scores(size_t cap) {
        reserve_many(dev, {
                              {&s_idx, cap * 4},
                              {&s_res, cap * row_bytes * hc_streams},
                              {&s_hid, cap * row_bytes},
                              {&s_mix, cap * hc_coefficients * 4},
                              {&s_bf16, cap * vocabulary * 2},
                              {&s_log, cap * vocabulary * 4},
                          });
    }
    void reserve_compute(int32_t cap, std::span<const int32_t> ret) {
        const auto n = static_cast<size_t>(cap);
        reserve_many(dev, {
                              {&work.ids, n * 4},
                              {&work.res, n * row_bytes * hc_streams},
                              {&work.in, n * row_bytes},
                              {&work.out, n * row_bytes},
                              {&work.amix, n * hc_coefficients * 4},
                              {&work.fmix, n * hc_coefficients * 4},
                          });
        work.prenorm.reserve(cap);
        if (draft) {
            const auto tr = ret.empty() ? n : ret.size();
            for (auto& tap : work.taps)
                tap.reserve(dev, tr * row_bytes);
        }
    }
    void select_work(bool dec) noexcept {
        if (gwork != dec) {
            std::swap(work, alt);
            gwork = dec;
        }
    }
    size_t graph_size() const noexcept {
        return attn.graph_generation() + (gwork ? work : alt).bytes();
    }
    void embed_tokens(int32_t n, std::span<const ImageSlice> imgs) {
        auto* const s = stream.get();
        check_cuda(embedding(embed.data, vocabulary, hidden_width,
                             static_cast<int32_t*>(work.ids.data()), work.in.data(), n, s));
        if (!imgs.empty()) {
            const size_t mb = static_cast<size_t>(rows) * 2;
            img_rows.reserve(dev, mb);
            auto* mask = static_cast<uint16_t*>(img_rows.data());
            fill_async(mask, 0, mb, s);
            auto* dst = static_cast<uint8_t*>(work.in.data());
            for (const auto& sl : imgs) {
                auto& img = *sl.image;
                if (img.embedding.data() == nullptr) {
                    const auto& in = *img.input;
                    img.embedding.reserve(dev, static_cast<size_t>(in.rows) * row_bytes);
                    vision->encode(in.patches, {&in.grid, 1}, img.embedding.data(), s);
                }
                const auto* src = static_cast<const uint8_t*>(img.embedding.data());
                copy_d2d(dst + (static_cast<size_t>(sl.target) * row_bytes),
                         static_cast<size_t>(sl.rows) * row_bytes,
                         src + (static_cast<size_t>(sl.source) * row_bytes), s);
                fill_async(mask + sl.target, 0xff, static_cast<size_t>(sl.rows) * 2, s);
            }
        }
        check_cuda(mhc_expand(work.in.data(), work.res.data(),
                              static_cast<float*>(work.fmix.data()), n, hidden_width, s));
        const auto& w = layers.front().attention;
        check_cuda(mhc_mix(work.res.data(), w.projection, w.scale, w.base,
                           static_cast<float*>(work.amix.data()), n, hidden_width, rms_epsilon,
                           1e-6F, 20, s, MhcPrecision::tf32));
        check_cuda(
            rms_norm(work.in.data(), w.norm, work.in.data(), n, hidden_width, rms_epsilon, s));
    }
    bool prepare(const TargetRankBatch& b, int32_t pad, const DecodeBucket* bkt) {
        const DeviceGuard guard(dev);
        rows = static_cast<int>(b.tokens.size());
        has_img = !b.images.empty();
        select_work(bkt != nullptr);
        attn.prepare(b.lanes, stream.get(), pad, bkt != nullptr);
        if (rows == 0)
            return false;
        const auto n = std::max(rows, pad);
        reserve_compute(n, attn.retained_rows());
        history.reserve(dev, b.history.size_bytes());
        copy_h2d(work.ids.data(), b.tokens.size_bytes(), b.tokens.data(), stream.get());
        copy_h2d(history.data(), b.history.size_bytes(), b.history.data(), stream.get());
        if (n > rows)
            fill_async(static_cast<int32_t*>(work.ids.data()) + rows, 0,
                       static_cast<size_t>(n - rows) * 4, stream.get());
        if (bkt != nullptr && bkt->segments[0] && gstorage == graph_size()) {
            bkt->segments[0]->launch();
            return true;
        }
        embed_tokens(n, b.images);
        return false;
    }
    void prepare_graphs(int32_t max_rows, bool capture) {
        const DeviceGuard guard(dev);
        gcap = max_rows;
        graphs.clear();
        gstorage.reset();
        if (max_rows == 0 || (!capture && !ret_verify))
            return;
        if (capture) {
            select_work(true);
            attn.prepare({}, stream.get(), max_rows, true);
            reserve_compute(max_rows, {});
        }
        for (const auto lim : decode_buckets) {
            const int32_t n = std::min(lim, max_rows);
            DecodeBucket bkt{};
            bkt.rows = n;
            bkt.retained_decode = ret_verify && attn.supports_retained_decode(n);
            if (capture) {
                attn.prepare({}, stream.get(), n, true);
                bkt.capture(dev, stream.get(), kv_owner_layers.front(), [&](int32_t seg, bool ret) {
                    if (seg == 0) {
                        embed_tokens(n, {});
                    } else {
                        forward_attn(seg - 1, n, true, ret);
                        prepare_ffn(seg - 1, n);
                    }
                });
                if (!bkt.segments.back() && !bkt.retained_decode)
                    bkt.segments = {};
            }
            graphs.push_back(std::move(bkt));
            if (n == max_rows)
                break;
        }
        if (capture)
            gstorage = graph_size();
    }
    const DecodeBucket* pick_bucket(const TargetRankBatch& b, bool replay, bool& ret) const {
        if (b.tokens.empty() || !b.images.empty() || (!replay && !b.full_verification))
            return nullptr;
        const auto it = std::ranges::find_if(
            graphs, [&](const auto& g) { return std::cmp_greater_equal(g.rows, b.tokens.size()); });
        if (it == graphs.end())
            return nullptr;
        ret = ret_verify && b.full_verification &&
              attn.can_replay_retained_decode(it->rows, b.tokens.size(), b.lanes);
        if (ret)
            return &*it;
        if (!replay)
            return nullptr;
        const auto ord = std::find_if(it, graphs.end(),
                                      [](const auto& g) { return g.segments.back() != nullptr; });
        return ord == graphs.end() ? nullptr : &*ord;
    }
    void compact_buf(int32_t w, DeviceBuffer& buf, int32_t n, const int32_t* idx) const {
        const size_t bytes = static_cast<size_t>(w) * 2;
        const auto batch = static_cast<int32_t>(work.out.size() / bytes);
        auto* dst = static_cast<uint8_t*>(buf.data());
        for (int32_t f = 0; f < n; f += batch) {
            const auto k = std::min(batch, n - f);
            check_cuda(gather_rows(dst, idx + f, work.out.data(), k, w, stream.get()));
            copy_d2d(dst + (static_cast<size_t>(f) * bytes), static_cast<size_t>(k) * bytes,
                     work.out.data(), stream.get());
        }
    }
    void compact_upper() {
        const auto ret = attn.retained_rows();
        if (ret.empty())
            return;
        auto* const s = stream.get();
        attn.write_upper_prefill_cache(work.in.data(), s);
        const DeviceBuffer* ib = &work.ids;
        if (has_img) {
            ret_idx.reserve(dev, ret.size_bytes());
            ib = &ret_idx;
        }
        auto* idx = static_cast<int32_t*>(ib->data());
        copy_h2d(idx, ret.size_bytes(), ret.data(), s);
        const auto n = static_cast<int32_t>(ret.size());
        compact_buf(hc_streams * hidden_width, work.res, n, idx);
        compact_buf(2 * hc_coefficients, work.amix, n, idx);
        if (has_img) {
            compact_buf(2, work.ids, n, idx);
            compact_buf(8, history, n, idx);
            compact_buf(1, img_rows, n, idx);
        }
        check_cuda(gather_rows(work.in.data(), idx, work.out.data(), n, hidden_width, s));
        copy_d2d(work.in.data(), static_cast<size_t>(n) * row_bytes, work.out.data(), s);
        rows = n;
    }
    void input_mhc(const MhcWeights& w, bool is_attn, bool shifted, int32_t n) {
        const auto* pr = static_cast<const float*>((is_attn ? work.fmix : work.amix).data());
        auto* mx = static_cast<float*>((is_attn ? work.amix : work.fmix).data());
        if (shifted)
            TargetMhcPrenorm::shifted(w,
                                      {work.res.data(), pr, mx, work.in.data(), n, stream.get()});
        else
            begin_mhc(w, work.res.data(), pr, mx, work.in.data(), n, stream.get(),
                      MhcPrecision::tf32);
    }
    void forward_attn(int32_t l, int32_t n, bool pad, bool ret = false) {
        if (draft && l >= first_tap)
            check_cuda(mhc_mean(work.res.data(), work.taps[l - first_tap].data(), n, hidden_width,
                                hidden_width, stream.get()));
        if (l > 0)
            input_mhc(layers[l].attention, true, l != 1 && l != 14, n);
        if (!pad && l == upper_prefill_layer())
            compact_upper();
        attn.forward_layer(l, {work.in.data(), work.out.data()}, stream.get(), ret);
    }
    void prepare_ffn(int32_t l, int32_t n) {
        const auto* am = static_cast<const float*>(work.amix.data());
        if (TargetMhcPrenorm::shifted_post(layers[l].ffn,
                                           {
                                               work.res.data(),
                                               am,
                                               static_cast<float*>(work.fmix.data()),
                                               work.in.data(),
                                               n,
                                               stream.get(),
                                           },
                                           work.out.data(), work.res.data()))
            return;
        check_cuda(mhc_post(work.out.data(), work.res.data(), am, work.res.data(), n, hidden_width,
                            stream.get()));
        input_mhc(layers[l].ffn, false, true, n);
    }
    float* launch_logits(std::span<const int32_t> sel, std::span<const TargetScoreRange> ranges,
                         std::span<const OrdinarySample> ord, bool verify) {
        if (sel.size() > score_batch_size)
            throw std::invalid_argument("Too many target score rows");
        score_count = 0;
        sample_count = ord.size();
        scores_pending = !sel.empty();
        if (!scores_pending)
            return nullptr;
        for (const auto& r : ranges)
            score_count += r.count * vocabulary;
        const DeviceGuard guard(dev);
        const auto n = static_cast<int32_t>(sel.size());
        auto* const s = stream.get();
        constexpr size_t ib = static_cast<size_t>(score_batch_size) * 4;
        const size_t req = score_count / vocabulary;
        if (!host_scores || req > host_cap) {
            const size_t keep =
                req == 0
                    ? 0
                    : std::max(req,
                               std::min(static_cast<size_t>(score_batch_size),
                                        std::max(static_cast<size_t>(score_lanes), 2 * host_cap)));
            void* p = nullptr;
            check_cuda(cudaMallocHost(&p, ib + (keep * vocabulary * 4)));
            host_scores.reset(p);
            host_cap = keep;
        }
        auto* st = static_cast<uint8_t*>(host_scores.get());
        std::ranges::transform(sel, reinterpret_cast<int32_t*>(st),
                               [&](int32_t r) { return attn.retained_row(r); });
        reserve_scores(sel.size());
        copy_h2d(s_idx.data(), sel.size_bytes(), st, s);
        const auto* idx = static_cast<const int32_t*>(s_idx.data());
        check_cuda(
            gather_rows(work.res.data(), idx, s_res.data(), n, hc_streams * hidden_width, s));
        check_cuda(gather_rows(work.fmix.data(), idx, s_mix.data(), n, 2 * hc_coefficients, s));
        check_cuda(mhc_pre(s_res.data(), static_cast<const float*>(s_mix.data()), s_hid.data(), n,
                           hidden_width, s));
        check_cuda(
            rms_norm(s_hid.data(), norm.data, s_hid.data(), n, hidden_width, rms_epsilon, s));
        check_cuda(linear_bf16(s_hid.data(), head, s_bf16.data(), n, Scalar::bf16, s));
        if (!ord.empty()) {
            if (!host_samples) {
                void* p = nullptr;
                check_cuda(cudaMallocHost(&p, sizeof(PinnedSamples)));
                host_samples.reset(p);
            }
            auto* hs = static_cast<PinnedSamples*>(host_samples.get());
            const bool stoch = std::ranges::any_of(ord, [](const auto& x) { return !x.greedy; });
            std::ranges::copy(ord, hs->inputs.begin());
            copy_h2d(samp_in.data(), ord.size_bytes(), hs->inputs.data(), s);
            check_cuda(sample_ordinary(
                {
                    static_cast<const uint16_t*>(s_bf16.data()),
                    static_cast<const OrdinarySample*>(samp_in.data()),
                    static_cast<int32_t*>(samp_tok.data()),
                    samp_tile.data(),
                    stoch ? static_cast<float*>(s_log.data()) : nullptr,
                },
                static_cast<int32_t>(ord.size()), s));
            copy_d2h(hs->tokens.data(), ord.size() * 4, samp_tok.data(), s);
        }
        if (score_count == 0 && !verify)
            return nullptr;
        auto* const logits = static_cast<float*>(s_log.data());
        check_cuda(widen_target_scores(s_bf16.data(), logits, n, s));
        auto* dst = reinterpret_cast<float*>(st + ib);
        for (const auto& r : ranges) {
            const size_t k = r.count * vocabulary;
            copy_d2h(dst, k * 4, logits + (r.offset * vocabulary), s);
            dst += k;
        }
        return logits;
    }
    size_t device_bytes() const noexcept {
        return attn.device_bytes() + work.bytes() + alt.bytes() + ffn.device_bytes() +
               total_bytes(history, img_rows, ret_idx, samp_in, samp_tok, samp_tile, s_idx, s_res,
                           s_hid, s_mix, s_bf16, s_log) +
               (vision ? vision->device_bytes() : 0) + (draft ? draft->device_bytes() : 0);
    }
    int dev, rows = 0;
    bool has_img = false, gwork = false, scores_pending = false, ret_verify = false;
    Matrix embed, norm, head;
    DeviceStream stream;
    const RankWeights& rw;
    std::unique_ptr<VisionEncoder> vision;
    Work work, alt;
    TargetAttention attn;
    FfnWorkspace ffn;
    std::unique_ptr<DraftModel> draft;
    std::vector<Layer> layers;
    DeviceBuffer history, img_rows, ret_idx, samp_in, samp_tok, samp_tile;
    DeviceBuffer s_idx, s_res, s_hid, s_mix, s_bf16, s_log;
    PinnedPtr host_scores{nullptr, &free_pinned}, fb_scores{nullptr, &free_pinned},
        host_samples{nullptr, &free_pinned};
    size_t host_cap = 0, score_count = 0, sample_count = 0;
    std::vector<DecodeBucket> graphs;
    int32_t gcap = 0;
    std::optional<size_t> gstorage;
};
const DecodeGraph* select_layer_graph(const DecodeBucket* bucket, int32_t layer, bool ret) {
    if (bucket == nullptr)
        return nullptr;
    if (ret)
        return bucket->retained[layer].get();
    return bucket->segments[layer + 1].get();
}
void apply_engram_layer(Engram& engram,
                        const std::array<std::unique_ptr<RankState>, dep_ranks>& ranks,
                        int32_t layer) {
    std::array<EngramRankBatch, dep_ranks> eb{};
    for (size_t i = 0; i < dep_ranks; ++i) {
        const auto& r = *ranks[i];
        eb[i] = {
            static_cast<const int32_t*>(r.history.data()),
            r.work.res.data(),
            r.rows,
            r.stream.get(),
            r.has_img ? static_cast<const uint16_t*>(r.img_rows.data()) : nullptr,
        };
    }
    engram.apply(layer, eb);
}
struct LayerStep {
    int32_t layer;
    int32_t bucket_rows;
    bool retained;
};
FfnRank run_layer_attention(RankState& r, const DecodeGraph* seg, LayerStep step) {
    if (r.rows != 0 && seg != nullptr) {
        seg->launch();
    } else if (r.rows != 0) {
        const DeviceGuard guard(r.dev);
        const auto n = std::max(step.bucket_rows, r.rows);
        r.forward_attn(step.layer, n, step.bucket_rows != 0, step.retained);
        r.prepare_ffn(step.layer, n);
    }
    return {
        &r.layers[step.layer].weights,
        &r.ffn,
        r.dev,
        r.stream.get(),
        r.rows,
        r.work.in.data(),
        r.work.out.data(),
        r.has_img ? static_cast<const uint16_t*>(r.img_rows.data()) : nullptr,
        step.layer < upper_prefill_layer() ? static_cast<int>(r.work.out.size() / row_bytes) : 0,
    };
}
void run_layer_post(const std::array<std::unique_ptr<RankState>, dep_ranks>& ranks, int32_t layer) {
    const bool solo = layer + 1 == 1 || layer + 1 == 14 || layer + 1 == target_layers;
    for (const auto& r : ranks)
        if (r->rows != 0) {
            const DeviceGuard guard(r->dev);
            const auto* m = static_cast<const float*>(r->work.fmix.data());
            check_cuda(solo ? mhc_post_standalone(r->work.out.data(), r->work.res.data(), m,
                                                  r->work.res.data(), r->rows, hidden_width,
                                                  r->stream.get())
                            : mhc_post(r->work.out.data(), r->work.res.data(), m,
                                       r->work.res.data(), r->rows, hidden_width, r->stream.get()));
        }
}
}
struct TargetState {
    const SglangDepV1* dep{};
    SglangDepGroupV1* group{};
    std::array<std::unique_ptr<RankState>, dep_ranks> ranks;
    std::unique_ptr<Engram> engram;
    std::unique_ptr<MegaMoeWorkspace> mega_ffn;
};
TargetModel::TargetModel(const Checkpoint& ckpt, const Tokenizer& tok, const SglangDepV1& api,
                         SglangDepGroupV1* group, TargetModelConfig cfg)
    : state_(std::make_unique<TargetState>()) {
    state_->dep = &api;
    state_->group = group;
    std::array<const RankWeights*, dep_ranks> weights{};
    std::array<int, dep_ranks> devs{};
    std::array<cudaStream_t, dep_ranks> st{};
    for (int r = 0; r < dep_ranks; ++r) {
        weights[r] = &ckpt.rank(r);
        devs[r] = weights[r]->device();
        state_->ranks[r] = std::make_unique<RankState>(*weights[r], r, cfg);
        st[r] = state_->ranks[r]->stream.get();
    }
    state_->engram = std::make_unique<Engram>(tok, weights, devs, cfg.max_rows, api, group);
    state_->mega_ffn = std::make_unique<MegaMoeWorkspace>(devs, st, cfg.draft);
    for (int l = 0; l < target_layers; ++l) {
        std::array<const MegaMoeWeights*, dep_ranks> packed{};
        for (int r = 0; r < dep_ranks; ++r)
            packed[r] = state_->ranks[r]->layers[l].weights.packed;
        state_->mega_ffn->bind(l, packed, devs);
    }
    if (cfg.draft) {
        std::array<DraftModel*, dep_ranks> drafts{};
        for (int r = 0; r < dep_ranks; ++r)
            drafts[r] = state_->ranks[r]->draft.get();
        DraftModel::bind_ffn(*state_->mega_ffn, drafts);
    }
}
TargetModel::~TargetModel() = default;
void TargetModel::allocate_pages(int32_t cap) {
    for (const auto& r : state_->ranks)
        r->attn.allocate_pages(cap);
}
void TargetModel::reserve_workspace(int32_t rows) {
    for (const auto& r : state_->ranks) {
        const DeviceGuard guard(r->dev);
        r->select_work(false);
        r->reserve_compute(rows, {});
        const auto n = static_cast<size_t>(rows);
        reserve_many(r->dev, {
                                 {&r->history, n * 16},
                                 {&r->img_rows, n * 2},
                                 {&r->ret_idx, n * 4},
                                 {&r->samp_in, sizeof(PinnedSamples::inputs)},
                                 {&r->samp_tok, sizeof(PinnedSamples::tokens)},
                                 {&r->samp_tile, ordinary_sampling_tile_bytes(score_lanes)},
                             });
        r->vision = std::make_unique<VisionEncoder>(r->rw);
        r->vision->reserve_workspace();
        r->attn.reserve_workspace(rows, r->stream.get());
        r->reserve_scores(target_prompt_score_rows);
        MegaMoeWorkspace::reserve_routes(
            {&r->layers.front().weights, &r->ffn, r->dev, r->stream.get(), rows, nullptr, nullptr});
        if (r->draft)
            r->draft->reserve_workspace();
    }
}
void TargetModel::prepare_transport() {
    std::array<SglangDepRankExchangeV1, dep_ranks> xfer{};
    for (int r = 0; r < dep_ranks; ++r) {
        const auto& s = *state_->ranks[r];
        const DeviceGuard guard(s.dev);
        fill_async(s.work.in.data(), 0, 1, s.stream.get());
        xfer[r].stream = s.stream.get();
        for (int p = 0; p < dep_ranks; ++p)
            if (p != r)
                xfer[r].peers[p] = {
                    s.work.in.data(),
                    1,
                    static_cast<uint8_t*>(s.work.out.data()) + p,
                    1,
                };
    }
    SglangErrorV1 err{};
    if (state_->dep->exchange(state_->group, xfer.data(), &err) != 0 ||
        state_->dep->quiesce(state_->group, &err) != 0)
        throw std::runtime_error(err.message);
}
size_t TargetModel::workspace_reserve(TargetWorkspaceShape s) {
    const auto halo = 2 * static_cast<size_t>(s.lanes) * (vision::max_image_rows - 1);
    return ((static_cast<size_t>(s.rows) + halo) * row_bytes) +
           (static_cast<size_t>(s.lanes) * vision::max_image_rows * row_bytes);
}
void TargetModel::prepare_decode_graphs(int32_t max_rows, bool capture, bool ret_verify) {
    if (max_rows < 0 || max_rows > decode_buckets.back())
        throw std::invalid_argument("Invalid DeepSeek target graph capacity");
    for (const auto& s : state_->ranks) {
        s->ret_verify = ret_verify;
        if (ret_verify)
            s->attn.reserve_retained_decode(max_rows);
        s->prepare_graphs(max_rows, capture);
    }
}
void TargetModel::forward(const std::array<TargetRankBatch, dep_ranks>& batches, bool pure_graph) {
    std::array<const DecodeBucket*, dep_ranks> sel{};
    std::array<bool, dep_ranks> ret_dec{};
    std::array<int32_t, dep_ranks> brows{};
    for (size_t i = 0; i < dep_ranks; ++i) {
        auto& r = *state_->ranks[i];
        const auto& b = batches[i];
        const bool replay = pure_graph && r.gstorage && b.images.empty() && !b.tokens.empty() &&
                            decode_graph_eligible(b.lanes, r.gcap);
        if (replay && r.gstorage != r.graph_size())
            r.prepare_graphs(r.gcap, true);
        const auto* bkt = r.pick_bucket(b, replay, ret_dec[i]);
        brows[i] = bkt != nullptr ? bkt->rows : 0;
        sel[i] = replay && r.prepare(b, brows[i], bkt) ? bkt : nullptr;
        if (!replay)
            r.prepare(b, brows[i], nullptr);
    }
    for (int32_t l = 0; l < target_layers; ++l) {
        if (l == 1 || l == 14)
            apply_engram_layer(*state_->engram, state_->ranks, l);
        std::array<FfnRank, dep_ranks> ffn{};
        for (size_t i = 0; i < dep_ranks; ++i) {
            auto& r = *state_->ranks[i];
            const bool ret = ret_dec[i] && l >= kv_owner_layers.front();
            const DecodeGraph* seg = select_layer_graph(sel[i], l, ret);
            ffn[i] = run_layer_attention(r, seg, {l, brows[i], ret});
        }
        state_->mega_ffn->forward(l, ffn);
        run_layer_post(state_->ranks, l);
    }
}
std::span<const float> TargetModel::logits(int32_t rank, std::span<const int32_t> rows) {
    const TargetScoreRange all{0, rows.size()};
    launch_logits(rank, rows, {&all, 1}, {}, false);
    return read_logits(rank);
}
float* TargetModel::launch_logits(int32_t rank, std::span<const int32_t> rows,
                                  std::span<const TargetScoreRange> ranges,
                                  std::span<const OrdinarySample> ord, bool verify) {
    return state_->ranks[rank]->launch_logits(rows, ranges, ord, verify);
}
std::span<const float> TargetModel::read_logits(int32_t rank) {
    const auto& r = *state_->ranks[rank];
    if (r.scores_pending)
        r.stream.synchronize();
    return r.score_count == 0
               ? std::span<const float>{}
               : std::span<const float>{reinterpret_cast<const float*>(
                                            static_cast<const uint8_t*>(r.host_scores.get()) +
                                            (static_cast<size_t>(score_batch_size) * 4)),
                                        r.score_count};
}
std::span<const int32_t> TargetModel::read_samples(int32_t rank) const {
    const auto& r = *state_->ranks[rank];
    return r.sample_count == 0
               ? std::span<const int32_t>{}
               : std::span<const int32_t>{
                     static_cast<const PinnedSamples*>(r.host_samples.get())->tokens.data(),
                     r.sample_count};
}
std::span<const float> TargetModel::read_sample_logits(SampleLogitSlice slice) {
    auto& r = *state_->ranks[slice.rank];
    constexpr size_t bytes = size_t{vocabulary} * 4;
    const DeviceGuard guard(r.dev);
    if (!r.fb_scores) {
        void* p = nullptr;
        check_cuda(cudaMallocHost(&p, bytes));
        r.fb_scores.reset(p);
    }
    const auto* bf16 = static_cast<const uint16_t*>(r.s_bf16.data()) +
                       (static_cast<size_t>(slice.offset) * vocabulary);
    check_cuda(widen_target_scores(bf16, static_cast<float*>(r.s_log.data()), 1, r.stream.get()));
    copy_d2h(r.fb_scores.get(), bytes, r.s_log.data(), r.stream.get());
    r.stream.synchronize();
    return {static_cast<const float*>(r.fb_scores.get()), vocabulary};
}
void TargetModel::commit(int32_t rank, std::span<const int32_t> ends,
                         std::span<const TargetContext> contexts) {
    auto& r = *state_->ranks[rank];
    const DeviceGuard guard(r.dev);
    r.attn.commit(ends, r.stream.get());
    if (!r.draft)
        return;
    std::array<DraftContext, lane_limit> pending{};
    size_t count = 0;
    for (const auto& c : contexts) {
        if (c.count == 0)
            continue;
        const int32_t skip = std::max(c.count - draft_window, 0);
        const auto ret = r.attn.retained_row(c.row + skip);
        std::array<const void*, 3> views{};
        for (size_t t = 0; t < 3; ++t)
            views[t] = static_cast<const uint8_t*>(r.work.taps[t].data()) +
                       (static_cast<size_t>(ret) * row_bytes);
        pending[count++] = {views, c.lane, c.position + skip, c.count - skip};
    }
    r.draft->record_context({pending.data(), count});
}
void TargetModel::restore_media_root(MediaRootRestore restore) {
    auto& s = *state_->ranks[restore.rank];
    s.attn.restore_media_root(restore.lane, {restore.slot, restore.replay}, restore.hit,
                              s.stream.get());
}
std::array<DraftModel*, dep_ranks> TargetModel::draft() const noexcept {
    std::array<DraftModel*, dep_ranks> out{};
    for (size_t r = 0; r < dep_ranks; ++r)
        out[r] = state_->ranks[r]->draft.get();
    return out;
}
AttentionMemory TargetModel::attention_memory(int32_t rank) const noexcept {
    return state_->ranks[rank]->attn.memory();
}
size_t TargetModel::device_bytes() const noexcept {
    size_t b = state_->engram->device_bytes() + state_->mega_ffn->bytes();
    for (const auto& r : state_->ranks)
        b += r->device_bytes();
    return b;
}
std::array<cudaStream_t, dep_ranks> TargetModel::streams() const noexcept {
    std::array<cudaStream_t, dep_ranks> out{};
    for (size_t r = 0; r < dep_ranks; ++r)
        out[r] = state_->ranks[r]->stream.get();
    return out;
}
void TargetModel::synchronize() const {
    for (const auto& r : state_->ranks)
        r->stream.synchronize();
}
}
