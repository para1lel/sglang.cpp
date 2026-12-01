#pragma once

#include "sglang/model_deepseek_v41/checkpoint.h"
#include "sglang/model_deepseek_v41/dspark/verifier.h"
#include "sglang/parallel/dep_api.h"

#include <vector>

namespace sglang::deepseek_v41 {

struct FfnWorkspace;
struct DraftModelState;

struct DraftContext {
    std::array<const void*, 3> taps;
    int32_t lane;
    int32_t first;
    int32_t count;
};

struct DraftRequest {
    int32_t lane = 0;
    int32_t anchor = 0;
    int32_t anchor_position = 0;
    double temperature = 0.0;
    DraftRandom random;
    bool device_verify = false;
};

struct DraftTokens {
    std::array<int32_t, draft_block_size> tokens{};
    DraftRandom random;
};

struct DraftVerification {
    int32_t proposal_row;
    int32_t score_offset;
};

struct DraftVerificationResult {
    DraftCommit commit{};
    DraftRandom random;
};

class DraftModel {
  public:
    DraftModel(const RankWeights& weights, int32_t rank, int32_t device, int32_t lanes,
               cudaStream_t stream, FfnWorkspace& ffn);
    ~DraftModel();
    DraftModel(const DraftModel&) = delete;
    DraftModel& operator=(const DraftModel&) = delete;
    DraftModel(DraftModel&&) = delete;
    DraftModel& operator=(DraftModel&&) = delete;

    void reset(int32_t lane);
    bool ready(int32_t lane, int32_t anchor_position) const;
    void record_context(std::span<const DraftContext> contexts);
    static std::array<std::vector<DraftTokens>, dep_ranks>
    propose_wave(const SglangDepV1& dep, SglangDepGroupV1* group,
                 const std::array<DraftModel*, dep_ranks>& ranks,
                 const std::array<std::span<const DraftRequest>, dep_ranks>& requests);
    DraftCommit verify(size_t proposal_row, std::span<const float> target_probabilities,
                       DraftRandom& random) const;
    void launch_verification(float* target_logits, std::span<const DraftVerification> items);
    std::span<const DraftVerificationResult> verification_results() const;
    size_t device_bytes() const noexcept;

  private:
    std::unique_ptr<DraftModelState> state_;
};

}
