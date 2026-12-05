#pragma once

#include "sglang/model_deepseek_v41/detail/sampling.h"

#include "sglang/model_deepseek_v41/dspark/model.h"
#include "sglang/model_deepseek_v41/target.h"
#include "sglang/model_deepseek_v41/device.h"

#include <atomic>
#include <optional>

namespace sglang::deepseek_v41 {

class Group {
  public:
    explicit Group(const Runtime& runtime);
    ~Group();
    Group(const Group&) = delete;
    Group& operator=(const Group&) = delete;
    Group(Group&&) = delete;
    Group& operator=(Group&&) = delete;
    SglangDepGroupV1* get() const noexcept;
    void quiesce() const;

  private:
    const Runtime& runtime_;
    SglangDepGroupV1* group_ = nullptr;
};

struct WaveLane {
    const SglangModelDepLanePlanV1* plan = nullptr;
    Request* request = nullptr;
    int32_t start_row = 0;
    int32_t end = 0;
    std::optional<size_t> proposal;
    std::optional<size_t> verification;
    std::optional<size_t> ordinary;
    size_t host_score_offset = 0;
    size_t score_count = 0;
    const SglangModelDepMediaReplayV1* media = nullptr;
};

struct RankWave {
    void begin_scores();
    void route_scores(WaveLane& lane, size_t offset, bool device_sampling);

    std::vector<WaveLane> lanes;
    std::vector<DraftRequest> drafts;
    std::vector<DraftTokens> proposals;
    std::vector<AttentionLane> attention;
    std::vector<int32_t> tokens;
    std::vector<std::array<int32_t, 4>> history;
    std::vector<ImageSlice> images;
    std::vector<int32_t> score_indices;
    std::vector<TargetScoreRange> host_ranges;
    std::vector<DraftVerification> verifications;
    std::vector<OrdinarySample> samples;
    size_t host_score_rows = 0;
};

struct Output {
    int32_t committed = 0;
    int32_t drafted = 0;
    int32_t accepted = 0;
    int32_t finish = SGLANG_MODEL_FINISH_NONE;
    bool decode = false;
    bool present = false;
    bool constraint_failed = false;
    bool sampling_failed = false;
    bool prompt_scored = false;
    std::vector<int32_t> tokens;
    std::vector<std::unique_ptr<TokenScore>> scores;
    std::vector<const SglangModelTokenLogprobsV1*> prompt_scores;
    std::vector<double> labels;
};

class Session {
  public:
    Session(Runtime& runtime, const SglangModelDepOptionsV1& options);
    ~Session();
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    Session(Session&&) = delete;
    Session& operator=(Session&&) = delete;

    void admit(int32_t rank, int32_t lane, const SglangModelRequestV1& request, int32_t hit,
               int32_t replay, const SglangModelDepMediaReplayV1* media = nullptr);
    void cancel(int32_t rank, int32_t lane);
    int advance(uint64_t wave_id, std::span<const SglangModelDepRankPlanV1> plans,
                SglangModelDepStepSinkV1 sink, void* context, SglangErrorV1* error);
    int32_t page_capacity() const noexcept;
    size_t device_bytes() const noexcept;
    size_t workspace_available(size_t rank) const;
    bool available() const noexcept;
    void quiesce();

  private:
    void prepare_graphs();
    void report_cache_plan(int32_t requested, const std::array<size_t, dep_ranks>& rank_pages,
                           size_t workspace) const;
    void plan_cache();
    void fit_cache_pages(size_t workspace, bool automatic);
    void prepare_rank(RankWave& wave, const SglangModelDepRankPlanV1& plan, DraftModel* draft);
    static void build_rows(RankWave& wave, bool allow_trim);
    void score_prompt(int32_t rank, const WaveLane& lane);
    void launch_scores(uint64_t wave_id, int32_t rank, RankWave& wave, DraftModel* draft,
                       bool graph_eligible);
    std::vector<Output> consume_rank(int32_t rank, const RankWave& wave, DraftModel* draft);
    void finish_wave();
    void trace_graphs(uint64_t wave_id, bool eligible,
                      const std::array<TargetGraphRun, dep_ranks>& runs,
                      const std::array<DraftModel*, dep_ranks>& drafts,
                      const std::array<std::vector<Output>, dep_ranks>& results);
    Output prefill(const WaveLane& lane, std::span<const float> logits,
                   std::optional<int32_t> sampled);
    Output decode(const WaveLane& lane, const RankWave& wave, DraftModel* draft,
                  std::span<const float> logits, std::span<const DraftVerificationResult> results,
                  std::optional<int32_t> sampled);
    int32_t consume_sample(int32_t rank, int32_t token, const OrdinarySample& sample,
                           Request& request);
    DraftCommit verify_on_host(size_t proposal, Request& request, DraftModel& draft,
                               std::span<const float> logits);
    void commit(int32_t rank, const RankWave& wave, std::span<const Output> outputs);
    static void collect_output(Output& output, Request& request, int32_t token,
                               std::span<const float> logits);

    Runtime& runtime_;
    SglangModelDepOptionsV1 options_;
    Group group_;
    DevicePools pools_;
    TargetModel model_;
    std::array<std::vector<std::optional<Request>>, dep_ranks> requests_;
    std::array<std::array<SglangModelDepMediaReplayV1, lane_limit>, dep_ranks> media_{};
    std::array<RankWave, dep_ranks> waves_;
    std::array<bool, dep_ranks> first_wave_reported_{};
    std::array<bool, dep_ranks> full_width_reported_{};
    bool graph_replay_reported_ = false;
    bool retained_eager_reported_ = false;
    Sampler sampler_;
    std::vector<float> target_probabilities_;
    uint64_t admissions_ = 0;
    uint64_t seed_;
    std::atomic<size_t> bytes_;
    std::atomic<bool> available_{true};
};

}
