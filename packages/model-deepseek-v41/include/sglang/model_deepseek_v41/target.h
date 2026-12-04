#pragma once

#include "sglang/model_deepseek_v41/attention/target_attention.h"
#include "sglang/model_deepseek_v41/detail/media.h"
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
class Operators;
struct RankState;
struct TargetState;

struct TargetRankBatch {
    std::span<const AttentionLane> lanes;
    std::span<const int32_t> tokens;
    std::span<const std::array<int32_t, 4>> history;
    std::span<const ImageSlice> images;
    bool full_verification = false;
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

struct TargetGraphRun {
    uint32_t replayed_layers = 0;
    uint32_t retained_replayed_layers = 0;
    uint32_t replayed_segments = 0;
    uint32_t captured_segments = 0;
    uint32_t bucket_rows = 0;
    uint32_t resident_segments = 0;
    uint32_t retained_eager_layers = 0;
};

inline constexpr int32_t target_prompt_score_rows = 128;

struct TargetWorkspaceShape {
    int32_t rows;
    int32_t lanes;
};

class TargetModel {
  public:
    TargetModel(const Checkpoint& checkpoint, const Tokenizer& tokenizer,
                const Operators& operators, const SglangDepV1& api, SglangDepGroupV1* group,
                int32_t lanes, int32_t page_tokens, int32_t page_capacity, int32_t max_rows,
                bool draft);
    ~TargetModel();
    TargetModel(const TargetModel&) = delete;
    TargetModel& operator=(const TargetModel&) = delete;
    TargetModel(TargetModel&&) = delete;
    TargetModel& operator=(TargetModel&&) = delete;

    void allocate_pages(int32_t capacity);
    void restore_media_root(int32_t rank, int32_t lane, int32_t slot, int32_t replay, int32_t hit);
    void reserve_workspace(int32_t rows);
    void prepare_transport();
    size_t workspace_reserve(TargetWorkspaceShape shape) const;
    std::array<TargetGraphRun, dep_ranks>
    prepare_decode_graphs(int32_t max_rows, bool capture = true, bool retained_verification = true);
    std::array<TargetGraphRun, dep_ranks>
    forward(const std::array<TargetRankBatch, dep_ranks>& batches, bool pure_decode_graph = false);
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
    std::array<cudaStream_t, dep_ranks> streams() const noexcept;
    void synchronize() const;

  private:
    std::unique_ptr<TargetState> state_;
};

}
