#pragma once

#include "sglang/model_deepseek_v41/checkpoint.h"
#include "sglang/model_dep_batch_api.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace sglang::deepseek_v41 {

class Operators;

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
    std::span<const SglangModelDepMediaCaptureV1> media_captures;
};

bool upper_prefill_enabled(int32_t rank_rows) noexcept;
int32_t upper_prefill_begin(const AttentionLane& lane) noexcept;
int32_t upper_prefill_layer() noexcept;
bool decode_graph_eligible(std::span<const AttentionLane> lanes, int32_t graph_rows) noexcept;

struct AttentionMemory {
    size_t swa_ring;
    size_t swa_chunk;
    size_t swa_staged;
    size_t global_index_pages;
    size_t media_roots;
};

struct TargetAttentionState;

class TargetAttention {
  public:
    TargetAttention(const RankWeights& weights, const Operators& operators, int32_t active_slots,
                    int32_t page_tokens, int32_t page_capacity);
    ~TargetAttention();
    TargetAttention(const TargetAttention&) = delete;
    TargetAttention& operator=(const TargetAttention&) = delete;
    TargetAttention(TargetAttention&&) = delete;
    TargetAttention& operator=(TargetAttention&&) = delete;

    void allocate_pages(int32_t capacity);
    void restore_media_root(int32_t lane, SglangModelDepMediaCaptureV1 root, int32_t hit,
                            cudaStream_t stream);
    static int32_t media_floor(int32_t replay) noexcept;
    void reserve_workspace(int32_t rows, cudaStream_t stream);
    void reserve_retained_decode(int32_t graph_rows);
    void prepare(std::span<const AttentionLane> lanes, cudaStream_t stream, int32_t padded_rows = 0,
                 bool graph_workspace = false);
    uint64_t graph_generation() const noexcept;
    const int32_t* positions() const noexcept;
    std::span<const int32_t> retained_rows() const noexcept;
    int32_t retained_row(int32_t row) const;
    void write_upper_prefill_cache(const void* input, cudaStream_t stream);
    bool supports_retained_decode(int32_t rows) const noexcept;
    bool can_replay_retained_decode(int32_t rows, size_t active_rows,
                                    std::span<const AttentionLane> lanes) const noexcept;
    void forward_layer(int32_t layer, const void* input, void* output, cudaStream_t stream,
                       bool retained_decode);
    void commit(std::span<const int32_t> committed_ends, cudaStream_t stream);
    size_t device_bytes() const noexcept;
    AttentionMemory memory() const noexcept;

  private:
    std::unique_ptr<TargetAttentionState> state_;
};

}
