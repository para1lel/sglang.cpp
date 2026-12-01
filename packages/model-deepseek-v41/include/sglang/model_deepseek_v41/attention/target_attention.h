#pragma once

#include "sglang/model_deepseek_v41/checkpoint.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

struct cublasContext;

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
    bool allow_upper_trim = false;
};

bool upper_prefill_enabled(int32_t rank_rows) noexcept;
int32_t upper_prefill_begin(const AttentionLane& lane) noexcept;
int32_t upper_prefill_layer() noexcept;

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
                    int32_t page_capacity, cublasContext* projection_handle);
    ~TargetAttention();
    TargetAttention(const TargetAttention&) = delete;
    TargetAttention& operator=(const TargetAttention&) = delete;
    TargetAttention(TargetAttention&&) = delete;
    TargetAttention& operator=(TargetAttention&&) = delete;

    void prepare(std::span<const AttentionLane> lanes, cudaStream_t stream);
    const int32_t* positions() const noexcept;
    std::span<const int32_t> retained_rows() const noexcept;
    int32_t retained_row(int32_t row) const;
    void write_upper_prefill_cache(const void* input, cudaStream_t stream);
    void forward_layer(int32_t layer, const void* input, void* output, cudaStream_t stream);
    void commit(std::span<const int32_t> committed_ends, cudaStream_t stream);
    size_t device_bytes() const noexcept;
    AttentionMemory memory() const noexcept;

  private:
    std::unique_ptr<TargetAttentionState> state_;
};

}
