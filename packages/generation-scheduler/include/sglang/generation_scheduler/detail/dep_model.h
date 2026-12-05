#pragma once

#include "sglang/generation_scheduler/detail/model_executor.h"
#include "sglang/model_dep_batch_api.h"

namespace sglang::server {

struct DepStep {
    int committed_end = -1;
    int draft_rows = 0;
    DecoderBatchStep output;
    DecoderBatchStep overflow;
};

using DepPlans = std::array<SglangModelDepRankPlanV1, SGLANG_MODEL_DEP_RANKS>;
using DepSteps = std::array<std::array<DepStep, decoder_batch_max_lanes>, SGLANG_MODEL_DEP_RANKS>;

class DepModel {
  public:
    DepModel(SchedulerProviders providers, SglangModelDepOptionsV1& options);
    ~DepModel();
    DepModel(const DepModel&) = delete;
    DepModel& operator=(const DepModel&) = delete;
    DepModel(DepModel&&) = delete;
    DepModel& operator=(DepModel&&) = delete;
    void admit(int rank, int lane, const BatchPrompt& prompt, int hit, int replay_begin,
               const SglangModelDepMediaReplayV1* media);
    void retire(int rank, int lane);
    void advance(std::uint64_t sequence, const DepPlans& plans, DepSteps& steps);

  private:
    struct State;
    std::unique_ptr<State> state_;
};

}
