#pragma once
#include "sglang/model_deepseek_v41/core.h"
#include "sglang/model_dep_batch_api.h"
#include "sglang/ops/deepseek_v41.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <span>
#include <vector>
namespace sglang::deepseek_v41 {
inline constexpr int32_t attention_window = 128;
inline constexpr int32_t query_heads = 64;
inline constexpr int32_t query_rank = 1280;
inline constexpr int32_t output_groups = 8;
inline constexpr int32_t output_rank = 1024;
inline constexpr int32_t index_heads = 32;
inline constexpr int32_t rotary_width = 64;
inline constexpr int32_t attention_tile_rows = 256;
inline constexpr int32_t prefill_projection_min_rows = 17;
inline constexpr int32_t attention_projection_prefill_rows = 4096;
inline constexpr int32_t attention_projection_wide_rows = 1024;
inline constexpr int32_t wide_projection_threshold = 4096;
inline constexpr int32_t wide_projection_tile = 1024;
inline constexpr int32_t wide_projection_min_rows = 512;
inline constexpr size_t bf16_bytes = 2;
inline constexpr std::array<int32_t, 4> kv_owner_layers = {2, 8, 14, 20};
inline constexpr int32_t candidate_layer = kv_owner_layers.back();
struct WideProjectionBatch {
    const void* input;
    void* output;
    int32_t rows;
    cudaStream_t stream;
};
struct WideAttentionWeights {
    Matrix query_a, query_b, window_kv, output_a, output_b;
};
class WideAttentionProjection {
  public:
    explicit WideAttentionProjection(int device);
    bool enabled(int32_t rows) const noexcept;
    bool prepared() const noexcept;
    void prepare(std::span<WideAttentionWeights> weights, cudaStream_t stream);
    void reserve();
    void project(Matrix weight, const WideProjectionBatch& batch) const;
    bool try_project_packed_output(Matrix weight, const uint8_t* in_scales,
                                   const WideProjectionBatch& batch) const;
    void project_output(const WideAttentionWeights& w, const uint8_t* in_scales,
                        const WideProjectionBatch& batch) const;
    size_t device_bytes() const noexcept;

  private:
    int device_;
    int sm_count_ = 0;
    DeviceBuffer input_, weight_scales_, scales_, intermediate_;
};
struct AttentionLane {
    int32_t slot, begin, end, prefix_hit, swa_floor;
    std::span<const int32_t> pages;
    int32_t earliest_commit = -1;
    bool prefill = false, allow_upper_trim = false;
    std::span<const SglangModelDepMediaCaptureV1> media_captures;
};
struct AttentionMemory {
    size_t swa_ring, swa_chunk, swa_staged, global_index_pages, media_roots;
};
struct AttentionWeights {
    Matrix query_a, query_b, window_kv, output_a, output_b, compressor, gate, index_key,
        index_query, index_weights;
    const void *query_norm, *window_norm, *compressor_norm, *index_norm;
    const float* sink;
};
struct AttentionCursor {
    int32_t end, floor, prefix_hit;
};
struct PlannedLane {
    AttentionLane request;
    int32_t window_first{};
    int32_t window_base{};
    int32_t tail_first{};
    int32_t tail_base{};
};
struct FreshSpan {
    int32_t input_row, output_row, count;
};
struct CandidateRange {
    int32_t end, width;
    size_t end_offset;
};
struct SparsePrefillRun {
    int32_t end;
    bool wide;
};
struct FusedPrefillRun {
    int32_t begin, end;
    std::array<int32_t, 2> kv_rows;
    size_t scratch_offset;
    std::array<bool, 2> compact;
};
struct MediaWindowCopy {
    int32_t slot, lane, begin, end, fresh, row;
};
template <typename T> struct AttentionMetadata {
    std::vector<T> host;
    DeviceBuffer device;
    const T* data() const noexcept;
    void upload(int device, cudaStream_t stream);
};
struct EmissionPlan {
    AttentionMetadata<int64_t> slots;
    AttentionMetadata<int32_t> positions;
};
struct AttentionPlan {
    std::vector<PlannedLane> lanes;
    std::vector<FreshSpan> fresh;
    std::vector<CandidateRange> candidate_ranges;
    std::vector<SparsePrefillRun> sparse_prefill_runs;
    std::vector<FusedPrefillRun> fused_prefill_runs;
    std::vector<int32_t> retained_rows;
    std::vector<MediaWindowCopy> media_copies;
    AttentionMetadata<int32_t> positions, pages, window_sources, tail_sources,
        window_commit_sources, tail_commit_sources;
    AttentionMetadata<int64_t> window_commit_slots, tail_commit_slots;
    AttentionMetadata<PairEmission> pairs;
    std::array<AttentionMetadata<QuerySpan>, 2> spans;
    std::array<EmissionPlan, 2> emissions;
    std::array<int32_t, 2> max_visible{};
    int32_t fresh_rows{};
    int32_t legacy_sparse_rows{};
    size_t candidate_elements{};
    int32_t rows() const noexcept;
    int32_t retained_row(int32_t row) const;
    void upload(int device, cudaStream_t stream);
};
struct AttentionWorkspace {
    DeviceBuffer window, staged_window, query_a, query_b, projection_packed, projection_scales,
        attended, attended_scales, output_a, output_a_scales, latent, compressor_values, pair_gates,
        index_vectors, index_queries, index_weights, selected, candidates;
    std::array<DeviceBuffer, 2> rotary_rows;
    std::array<DeviceBuffer, kv_owner_layers.size() - 1> tails, tail_gates;
};
struct OwnerCache {
    int32_t page_rows{};
    DeviceBuffer global, keys, saved, saved_gates;
};
struct TargetAttention {
    int device;
    int32_t page_tokens;
    int32_t page_capacity;
    int32_t retained_workspace_rows = 0;
    int32_t gathered_prefill_owner = -1;
    int32_t gathered_prefill_layer = -1;
    std::array<AttentionWeights, target_layers> layers{};
    std::array<WideAttentionWeights, target_layers> wide_weights{};
    std::array<OwnerCache, kv_owner_layers.size()> owners;
    std::vector<AttentionCursor> cursors;
    DeviceBuffer ring, media_roots, tile_scratch, fused_kv, rope_frequencies;
    size_t fast_prefill_tile_bytes = 0;
    bool padded_decode = false;
    bool graph_workspace = false;
    bool banked_prefill = false;
    bool retained_decode = false;
    bool compact_prefill_ready = false;
    const FusedPrefillRun* gathered_prefill_run = nullptr;
    AttentionPlan plan, inactive_plan, upper;
    AttentionMetadata<QuerySpan> cut_spans;
    AttentionWorkspace work, inactive_work;
    WideAttentionProjection wide_projection;
    TargetAttention(const RankWeights& weights, int32_t active_slots, int32_t page_tokens,
                    int32_t page_capacity);
    void allocate_pages(int32_t capacity);
    void restore_media_root(int32_t lane, SglangModelDepMediaCaptureV1 root, int32_t prefix_hit,
                            cudaStream_t stream);
    static int32_t media_floor(int32_t replay) noexcept;
    void reserve_workspace(int32_t rows, cudaStream_t stream);
    void reserve_retained_decode(int32_t graph_rows);
    void prepare(std::span<const AttentionLane> lanes, cudaStream_t stream, int32_t padded_rows = 0,
                 bool use_graph_workspace = false);
    void write_upper_prefill_cache(const void* input, cudaStream_t stream);
    struct ForwardIO {
        const void* input = nullptr;
        void* output = nullptr;
    };
    void forward_layer(int32_t layer, ForwardIO io, cudaStream_t stream, bool retained_decode_flag);
    void commit(std::span<const int32_t> ends, cudaStream_t stream);
    AttentionMemory memory() const noexcept;
    size_t device_bytes() const noexcept;
    uint64_t graph_generation() const noexcept;
    const int32_t* positions() const noexcept;
    std::span<const int32_t> retained_rows() const noexcept;
    int32_t retained_row(int32_t row) const;
    bool supports_retained_decode(int32_t rows) const noexcept;
    bool can_replay_retained_decode(int32_t rows, size_t active_rows,
                                    std::span<const AttentionLane> lanes) const noexcept;
    const AttentionPlan& queries(int32_t layer) const noexcept;
    const AttentionMetadata<QuerySpan>& query_spans(int32_t layer, int32_t ratio) const noexcept;
    void prepare_rotary(const AttentionPlan& batch, cudaStream_t stream);
    int32_t output_projection_tile_rows(int32_t rows, int32_t row) const noexcept;
    uint8_t* ring_at(int32_t layer) const noexcept;
    uint8_t* staged_window_at(int32_t layer) const noexcept;
    uint8_t* media_root_at(int32_t slot, int32_t layer) const noexcept;
    const float* frequencies(int32_t owner) const noexcept;
};
int32_t cache_owner(int32_t layer);
int32_t cache_ratio(int32_t owner);
bool indexes_at(int32_t layer);
int32_t attention_projection_tile_rows(int32_t rows) noexcept;
bool upper_prefill_enabled(int32_t rank_rows) noexcept;
int32_t upper_prefill_begin(const AttentionLane& lane) noexcept;
int32_t upper_prefill_layer() noexcept;
bool decode_graph_eligible(std::span<const AttentionLane> lanes, int32_t graph_rows) noexcept;
}
