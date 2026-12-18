#pragma once
#include "sglang/model_deepseek_v41/detail/rank_pool.h"
#include "sglang/model_deepseek_v41/detail/target_cleanup.h"
#include "sglang/model_deepseek_v41/runtime.h"
#include <array>
#include <memory>
#include <optional>
#include <span>
#include <type_traits>
#include <vector>
namespace sglang::deepseek_v41 {
struct TargetFfnFuseCtx {
    int32_t layer, rows;
    bool pad, has_draft;
};
bool target_can_fuse_ffn_post(TargetFfnFuseCtx c) noexcept;
struct TargetLayer {
    MhcWeights attention, ffn;
    FfnWeights weights;
};
struct TargetWork {
    size_t bytes() const noexcept;
    int32_t* ids_ptr() const noexcept;
    int32_t* hist_ptr() const noexcept;
    DeviceBuffer tok_hist, res, in, out, amix, fmix, mhc_dots;
    std::array<DeviceBuffer, 3> taps;
    int32_t cap = 0;
    size_t hist_off = 0;
};
struct TpGraphExec {
    std::shared_ptr<std::remove_pointer_t<cudaGraphExec_t>> exec;
    int64_t ar_total = 0, ar_twoshot = 0;
};
struct TpCommitGraph {
    std::shared_ptr<std::remove_pointer_t<cudaGraphExec_t>> exec;
    int32_t rows = 0;
    size_t gen = 0;
};
struct TpDecodeBucket {
    int32_t rows = 0;
    bool retained_decode = false;
    TpGraphExec graph_ret, graph;
};
struct TargetRankState {
    TargetRankState(const RankWeights& w, int rank_id, TargetModelConfig cfg,
                    const SglangGpuRuntimeV2& api, void* gpu_ctx, SglangGpuCommGroupV2* group);
    ~TargetRankState();
    TargetRankState(const TargetRankState&) = delete;
    TargetRankState& operator=(const TargetRankState&) = delete;
    TargetRankState(TargetRankState&&) = delete;
    TargetRankState& operator=(TargetRankState&&) = delete;
    void reserve_scores(size_t cap);
    void reserve_compute(int32_t cap, std::span<const int32_t> ret);
    void select_work(bool dec) noexcept;
    size_t graph_size() const noexcept;
    void prefetch_engram(int32_t n) const;
    void apply_engram(int32_t layer, const uint16_t* image_mask, int32_t n) const;
    void join_engram() const noexcept;
    void embed_tokens(int32_t n, std::span<const ImageSlice> imgs);
    void prepare_tokens(const TargetRankBatch& b, int32_t pad, bool skip_embed);
    FfnRank make_ffn(int32_t l, int32_t n);
    std::unique_ptr<DecodeGraph> capture_full(int32_t n, bool ret);
    void prepare_graphs(int32_t max_rows, bool capture);
    const DecodeBucket* pick_bucket(const TargetAttentionSpec& b, bool replay, bool& ret) const;
    void compact_buf(int32_t w, void* raw, int32_t n, const int32_t* idx) const;
    void compact_upper();
    void input_mhc(const MhcWeights& w, bool is_attn, bool shifted, int32_t n);
    void forward_attn(int32_t l, int32_t n, bool pad, bool ret = false, bool fused_prev = false);
    void prepare_ffn(int32_t l, int32_t n);
    bool prepare_ffn_fp8(int32_t l, int32_t n, MhcFp8Out fp8);
    uint8_t* prepare_host_scores(std::span<const int32_t> sel,
                                 std::span<const TargetScoreRange> ranges, size_t ord_n);
    void project_head(const uint8_t* st, size_t sel_n, void* out_bf16);
    float* finish_logits(uint8_t* st, int32_t n, std::span<const TargetScoreRange> ranges,
                         std::span<const OrdinarySample> ord, bool verify);
    float* launch_logits(std::span<const int32_t> sel, std::span<const TargetScoreRange> ranges,
                         std::span<const OrdinarySample> ord, bool verify);
    size_t device_bytes() const noexcept;
    int rank = 0, dev = 0, tp_size = 1, rows = 0;
    const MegaMoeWorkspace* mega_ffn = nullptr;
    const Engram* engram = nullptr;
    bool has_img = false, gwork = false, scores_pending = false, ret_verify = false,
         l0_preq = false;
    Matrix embed, norm, head;
    DeviceStream stream;
    const RankWeights* rw = nullptr;
    std::unique_ptr<VisionEncoder> vision;
    TargetWork work, alt;
    TargetAttention attn;
    FfnWorkspace ffn;
    std::unique_ptr<DraftModel> draft;
    std::vector<TargetLayer> layers;
    DeviceBuffer img_rows, ret_idx, samp_in, samp_tok, samp_tile, s_idx, s_res, s_hid, s_mix,
        s_bf16, s_bf16_shard, s_log, handoff_anc, tp_commit_dev;
    PinnedStaging tok_staging;
    std::shared_ptr<void> host_scores, fb_scores, host_samples;
    size_t host_cap = 0, score_count = 0, sample_count = 0;
    std::vector<DecodeBucket> graphs;
    std::vector<TpCommitGraph> rank_commit_graphs;
    std::unique_ptr<DecodeGraph> empty_graph;
    int32_t gcap = 0;
    std::optional<size_t> gstorage;
    detail::TargetEventOwner events;
    cudaEvent_t ev_sync = nullptr, ev_fork = nullptr, ev_join = nullptr, ev_done = nullptr,
                ev_vocab = nullptr, ev_vocab_done = nullptr;
};
struct TargetLayerSlot {
    int32_t layer, brow;
    bool ret_dec;
};
struct TargetForwardPrep {
    std::array<const DecodeBucket*, max_ranks> bkts{};
    const TpDecodeBucket* tp_bkt = nullptr;
    std::array<bool, max_ranks> ret_dec{};
    std::array<int32_t, max_ranks> brows{};
    bool all_fused = false;
    bool valid = false;
};
struct RankHandoff {
    std::span<const std::array<int32_t, 4>> anchors;
    std::span<const int32_t> extra_tokens;
    std::span<const std::array<int32_t, 4>> extra_history;
};
struct TargetState {
    TargetState* next_retired = nullptr;
    const SglangGpuRuntimeV2* gpu{};
    void* gpu_ctx{};
    SglangGpuCommGroupV2* group{};
    ParallelConfig parallel{};
    int32_t world_size = 0;
    std::array<std::unique_ptr<TargetRankState>, max_ranks> ranks;
    std::unique_ptr<Engram> engram;
    std::unique_ptr<MegaMoeWorkspace> mega_ffn;
    std::vector<TpDecodeBucket> tp_graphs;
    std::vector<TpCommitGraph> tp_commit_graphs;
    SglangGpuMnnvlHandlesV2 mnnvl{};
    TargetForwardPrep prep{};
    std::shared_ptr<KvTransferPool> kv_xfer;
    std::unique_ptr<RankLaunchPool> pool;
    void synchronize() const;
    void query_mnnvl_handles();
    bool can_fuse_ar_mhc(int32_t n) const noexcept;
    void apply_engram(int32_t l) const;
    static FfnRank run_layer_attn(TargetRankState& r, TargetLayerSlot slot);
    bool try_launch_fused_graph(const TargetForwardPrep& p) const;
    void run_eager_layers(const TargetForwardPrep& p) const;
    void tp_allreduce(int32_t n, const SglangGpuCaptureV2* cap) const;
    bool try_tp_ar_ffn_prep(int32_t l, int32_t n, const SglangGpuCaptureV2* cap) const;
    bool try_tp_ar_attn_prep(int32_t l, int32_t n, const SglangGpuCaptureV2* cap) const;
    void enqueue_tp_body(int32_t n, bool ret, const SglangGpuCaptureV2* cap) const;
    TpGraphExec capture_tp_full(int32_t n, bool ret) const;
    void prepare_tp_graphs(int32_t max_rows, bool capture, bool ret_verify);
    const TpDecodeBucket* pick_tp_bucket(const TargetAttentionSpec& b, bool replay,
                                         bool& ret) const;
    bool try_launch_tp_graph(const TargetForwardPrep& p) const;
    void run_tp_eager_layers(const TargetForwardPrep& p) const;
    float* launch_tp_logits(std::span<const int32_t> sel, std::span<const TargetScoreRange> ranges,
                            std::span<const OrdinarySample> ord, bool verify);
    void prepare_tp_attention(const TargetAttentionSpec& b, bool pure_graph);
    bool can_device_handoff() const noexcept;
    void forward_from_draft(std::span<DraftModel* const> drafts,
                            std::span<const RankHandoff> handoffs);
    bool try_tp_attn_commit_graph(std::span<const int32_t> ends,
                                  cudaGraphExec_t extra_exec = nullptr);
    static bool try_rank_attn_commit_graph(TargetRankState& r, std::span<const int32_t> ends);
};
constexpr std::array target_graph_widths{
    1,  2,  4,  6,   12,  18,  24,  30,  36,  42,  48,  54,  60,  66,  72,
    78, 84, 96, 120, 144, 168, 192, 216, 240, 264, 288, 312, 336, 384,
};
}
