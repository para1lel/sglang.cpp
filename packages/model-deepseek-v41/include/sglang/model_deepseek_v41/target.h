#pragma once

#include "sglang/model_deepseek_v41/attention/target_attention.h"
#include "sglang/model_deepseek_v41/detail/ordinary_sampling.h"
#include "sglang/parallel/dep_api.h"

#include <array>
#include <memory>
#include <span>

namespace sglang {
class Tokenizer;
}

namespace sglang::deepseek_v41 {

class DraftModel;
struct RankState;
struct TargetState;

struct TargetRankBatch {
    std::span<const AttentionLane> lanes;
    std::span<const int32_t> tokens;
    std::span<const std::array<int32_t, 4>> history;
};

struct TargetContext {
    int32_t lane;
    int32_t position;
    int32_t row;
    int32_t count;
};

struct TargetScoreRange {
    size_t offset;
    size_t count;
};

class TargetModel {
  public:
    TargetModel(const Checkpoint& checkpoint, const Tokenizer& tokenizer, const SglangDepV1& api,
                SglangDepGroupV1* group, int32_t lanes, int32_t page_tokens, int32_t page_capacity,
                int32_t max_rows, bool draft);
    ~TargetModel();
    TargetModel(const TargetModel&) = delete;
    TargetModel& operator=(const TargetModel&) = delete;
    TargetModel(TargetModel&&) = delete;
    TargetModel& operator=(TargetModel&&) = delete;

    void forward(const std::array<TargetRankBatch, dep_ranks>& batches);
    std::span<const float> logits(int32_t rank, std::span<const int32_t> rows);
    float*
    launch_logits(int32_t rank, std::span<const int32_t> rows,
                  std::span<const TargetScoreRange> host_ranges,
                  std::span<const OrdinarySample> ordinary = std::span<const OrdinarySample>{},
                  bool verify = false);
    std::span<const float> read_logits(int32_t rank);
    std::span<const int32_t> read_samples(int32_t rank) const;
    std::span<const float> read_sample_logits(int32_t rank, int32_t offset);
    void commit(int32_t rank, std::span<const int32_t> ends,
                std::span<const TargetContext> contexts);
    std::array<DraftModel*, dep_ranks> draft() const noexcept;
    AttentionMemory attention_memory(int32_t rank) const noexcept;
    size_t device_bytes() const noexcept;
    void synchronize() const;

  private:
    std::unique_ptr<TargetState> state_;
};

}
