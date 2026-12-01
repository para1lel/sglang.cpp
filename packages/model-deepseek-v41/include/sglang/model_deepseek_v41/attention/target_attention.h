#pragma once

#include "sglang/model_deepseek_v41/checkpoint.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace sglang::deepseek_v41 {

struct AttentionLane {
    int32_t slot;
    int32_t begin;
    int32_t end;
    int32_t prefix_hit;
    int32_t swa_floor;
    std::span<const int32_t> pages;
    int32_t earliest_commit = -1;
    bool prefill = false;
};

struct AttentionMemory {
    size_t swa_ring;
    size_t swa_chunk;
    size_t swa_staged;
    size_t global_index_pages;
};

struct TargetAttentionState;

class TargetAttention {
  public:
    TargetAttention(const RankWeights& weights, int32_t active_slots, int32_t page_tokens,
                    int32_t page_capacity);
    ~TargetAttention();
    TargetAttention(const TargetAttention&) = delete;
    TargetAttention& operator=(const TargetAttention&) = delete;
    TargetAttention(TargetAttention&&) = delete;
    TargetAttention& operator=(TargetAttention&&) = delete;

    void prepare(std::span<const AttentionLane> lanes, cudaStream_t stream);
    const int32_t* positions() const noexcept;
    void forward_layer(int32_t layer, const void* input, void* output, cudaStream_t stream);
    void commit(std::span<const int32_t> committed_ends, cudaStream_t stream);
    size_t device_bytes() const noexcept;
    AttentionMemory memory() const noexcept;

  private:
    std::unique_ptr<TargetAttentionState> state_;
};

}
