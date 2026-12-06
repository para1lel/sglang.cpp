#pragma once

#include "sglang/model_deepseek_v41/attention/target_attention.h"
#include "sglang/model_deepseek_v41/detail/attention/wide_projection.h"
#include "sglang/model_deepseek_v41/device.h"

#include "sglang/model_deepseek_v41/detail/operators.h"
#include <array>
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
inline constexpr int32_t attention_projection_prefill_rows = 4096;
inline constexpr int32_t attention_projection_wide_rows = 1024;
inline constexpr int32_t prefill_projection_min_rows = 17;
inline constexpr size_t bf16_bytes = 2;
inline constexpr std::array<int32_t, 4> kv_owner_layers = {2, 8, 14, 20};
inline constexpr int32_t candidate_layer = kv_owner_layers.back();

int32_t attention_projection_tile_rows(int32_t rows) noexcept;

int32_t cache_owner(int32_t layer);
int32_t cache_ratio(int32_t owner);
bool indexes_at(int32_t layer);

struct AttentionWeights {
    Matrix query_a;
    Matrix query_b;
    Matrix window_kv;
    Matrix output_a;
    Matrix output_b;
    const void* query_norm;
    const void* window_norm;
    const float* sink;
    Matrix compressor;
    Matrix gate;
    const void* compressor_norm;
    Matrix index_key;
    const void* index_norm;
    Matrix index_query;
    Matrix index_weights;
};

struct AttentionOwner {
    DeviceBuffer global;
    DeviceBuffer keys;
    DeviceBuffer saved;
    DeviceBuffer saved_gates;
    int32_t page_rows = 0;
};

struct AttentionCursor {
    int32_t end = -1;
    int32_t floor = -1;
    int32_t prefix_hit = -1;
};

struct AttentionBatchLane {
    AttentionLane request;
    int32_t window_first = 0;
    int32_t window_base = 0;
    int32_t tail_first = 0;
    int32_t tail_base = 0;
};

struct AttentionMediaCopy {
    int32_t slot;
    int32_t lane;
    int32_t begin;
    int32_t end;
    int32_t fresh;
    int32_t row;
};

struct FreshRange {
    int32_t input_row;
    int32_t output_row;
    int32_t count;
};

struct CandidateRange {
    int32_t end;
    int32_t width;
    size_t end_offset;
};

struct SparsePrefillRun {
    int32_t end;
    bool wide;
};

struct FusedPrefillRun {
    int32_t begin = 0;
    int32_t end = 0;
    std::array<int32_t, 2> kv_rows = {};
    size_t scratch_offset = 0;
    std::array<bool, 2> compact = {};
};

template <typename T> struct AttentionMetadata {
    std::vector<T> host;
    DeviceBuffer device;

    const T* data() const noexcept;
    void upload(int rank_device, cudaStream_t stream);
};

struct AttentionEmission {
    AttentionMetadata<int64_t> slots;
    AttentionMetadata<int32_t> positions;
};

struct AttentionPlan {
    std::vector<AttentionBatchLane> lanes;
    std::vector<FreshRange> fresh;
    std::vector<CandidateRange> candidate_ranges;
    std::vector<SparsePrefillRun> sparse_prefill_runs;
    std::vector<FusedPrefillRun> fused_prefill_runs;
    std::vector<int32_t> retained_rows;
    std::vector<AttentionMediaCopy> media_copies;
    AttentionMetadata<int32_t> positions;
    AttentionMetadata<int32_t> pages;
    std::array<AttentionMetadata<QuerySpan>, 2> spans;
    std::array<AttentionEmission, 2> emissions;
    AttentionMetadata<PairEmission> pairs;
    AttentionMetadata<int32_t> window_sources;
    AttentionMetadata<int32_t> tail_sources;
    AttentionMetadata<int32_t> window_commit_sources;
    AttentionMetadata<int64_t> window_commit_slots;
    AttentionMetadata<int32_t> tail_commit_sources;
    AttentionMetadata<int64_t> tail_commit_slots;
    std::array<int32_t, 2> max_visible = {};
    int32_t fresh_rows = 0;
    int32_t legacy_sparse_rows = 0;
    size_t candidate_elements = 0;

    int32_t rows() const noexcept;
    int32_t retained_row(int32_t row) const;
    void append_rows(int32_t page_offset, const AttentionLane& lane, int32_t query_ratios);
    void append_retained(const AttentionPlan& full, AttentionMetadata<QuerySpan>& cut_spans);
    void append_candidates(const AttentionLane& lane);
    void plan_sparse_prefill();
    struct FusedPrefillScratch {
        size_t dedicated;
        size_t shared;
        size_t live_prefix;
        int32_t shared_kv_limit;
        bool compact;
    };
    void plan_fused_prefill(FusedPrefillScratch scratch);
    void plan_compact_prefill(const AttentionPlan& full);
    void pad_decode(int32_t rows);
    void reset();
    void upload(int device, cudaStream_t stream);
    size_t device_bytes() const noexcept;
};

struct AttentionWorkspace {
    std::array<DeviceBuffer, kv_owner_layers.size() - 1> tails;
    std::array<DeviceBuffer, kv_owner_layers.size() - 1> tail_gates;
    DeviceBuffer window;
    DeviceBuffer staged_window;
    DeviceBuffer query_a;
    DeviceBuffer query_b;
    DeviceBuffer projection_packed;
    DeviceBuffer projection_scales;
    DeviceBuffer attended;
    DeviceBuffer output_a;
    DeviceBuffer latent;
    DeviceBuffer compressor_values;
    DeviceBuffer pair_gates;
    DeviceBuffer index_vectors;
    DeviceBuffer index_queries;
    DeviceBuffer index_weights;
    DeviceBuffer selected;
    DeviceBuffer candidates;
    std::array<DeviceBuffer, 2> rotary_rows;
    DeviceBuffer attended_scales;
    DeviceBuffer output_a_scales;

    size_t device_bytes() const noexcept;
};

struct AttentionLayer {
    int32_t layer;
    int32_t owner;
    int32_t top_k;
};

struct AttentionRecords {
    CacheView cache;
    const QuerySpan* spans;
    const int32_t* selected;
};

struct AttentionBuffers {
    const void* input;
    void* output;
    bool retained_decode;
};

struct AttentionTile {
    const void* input{};
    void* output{};
    int32_t row{};
    int32_t count{};
    const void* query_rank{};
    const uint8_t* projected_query{};
    bool retained_decode = false;
};

struct TargetAttentionState {
    TargetAttentionState(const RankWeights& weights, const Operators& ops, int32_t active_slots,
                         int32_t page_tokens, int32_t page_capacity);

    void allocate_pages(int32_t capacity);
    void reserve_workspace(int32_t rows, cudaStream_t stream);
    void prepare(std::span<const AttentionLane> lanes, cudaStream_t stream, int32_t padded_rows,
                 bool use_graph_workspace);
    void reserve_decode_metadata(int32_t rows);
    void append(const AttentionLane& lane);
    void append_emissions(const AttentionLane& lane, int32_t row_base);
    void stage_lane(const AttentionLane& lane, int32_t row_base);
    void reserve();
    void write_upper_prefill_cache(const void* input, cudaStream_t stream);
    const AttentionPlan& queries(int32_t layer) const noexcept;
    const AttentionMetadata<QuerySpan>& query_spans(int32_t layer, int32_t ratio) const noexcept;
    void forward(int32_t layer, AttentionBuffers buffers, cudaStream_t stream);
    void build_window(int32_t layer, const AttentionPlan& batch, const void* input,
                      cudaStream_t stream, void* query = nullptr);
    void capture_media_roots(int32_t layer, const AttentionPlan& batch, const uint8_t* packed,
                             cudaStream_t stream) const;
    void append_cache(int32_t owner, const void* input, cudaStream_t stream);
    void project_fresh(const void* input, Matrix weight, float* output, cudaStream_t stream);
    void pool_pairs(const AttentionWeights& weights, int32_t owner, const void* input,
                    int32_t count, cudaStream_t stream);
    cudaError_t project_mxfp8(const void* input, Matrix weight, void* output, int32_t count,
                              cudaStream_t stream) const;
    void project_prefill(Matrix ordinary, const WideProjectionBatch& batch, Matrix packed) const;
    void select(const AttentionLayer& attention, const AttentionTile& batch, cudaStream_t stream);
    void attend(const AttentionLayer& attention, const AttentionTile& batch, cudaStream_t stream);
    AttentionRecords records(const AttentionLayer& attention, int32_t row) const noexcept;
    void gather_fused_prefill(const AttentionLayer& attention, const FusedPrefillRun& run,
                              cudaStream_t stream);
    void* fused_prefill_data(const FusedPrefillRun& run, int32_t ratio) const noexcept;
    bool fast_prefill_fits(const FusedPrefillRun& run, int32_t rows) const noexcept;
    int32_t prefill_attention_tile(const AttentionPlan& wave,
                                   const AttentionLayer& attention) const noexcept;
    int32_t output_projection_tile_rows(int32_t rows, int32_t row) const noexcept;
    void project_output(const AttentionLayer& attention, const AttentionTile& batch,
                        cudaStream_t stream);
    void launch_banked_attention(const AttentionLayer& attention, const FusedPrefillRun& run,
                                 SglangDeepSeekV41PrefillBatchV1 batch, int32_t ratio, bool fast,
                                 cudaStream_t stream);
    void launch_packed_attention(SglangDeepSeekV41RetainedBatchV1 batch, bool retained,
                                 cudaStream_t stream) const;
    void project_output_tile(int32_t layer, const WideProjectionBatch& batch);
    void prepare_rotary(const AttentionPlan& batch, cudaStream_t stream);
    void reserve_attention(size_t rows);
    struct TileScratchShape {
        int32_t rows;
        int32_t max_visible;
        int32_t legacy_sparse_rows;
    };
    TileScratchShape tile_scratch_shape() const noexcept;
    size_t tile_scratch_bytes(TileScratchShape shape) const noexcept;
    void commit(std::span<const int32_t> ends, cudaStream_t stream);
    void plan_commit(std::span<const int32_t> ends);
    size_t device_bytes() const noexcept;
    AttentionMemory memory() const noexcept;

    uint8_t* ring_at(int32_t layer) const noexcept;
    uint8_t* staged_window_at(int32_t layer) const noexcept;
    uint8_t* media_root_at(int32_t slot, int32_t layer) const noexcept;
    const float* frequencies(int32_t owner) const noexcept;

    int device;
    int32_t page_tokens;
    int32_t page_capacity;
    Operators operators;
    bool graph_workspace = false;
    bool padded_decode = false;
    bool banked_prefill = false;
    bool retained_decode = false;
    int32_t retained_workspace_rows = 0;
    size_t fast_prefill_tile_bytes = 0;
    int32_t gathered_prefill_owner = -1;
    int32_t gathered_prefill_layer = -1;
    const FusedPrefillRun* gathered_prefill_run = nullptr;
    std::vector<AttentionCursor> cursors;
    std::array<AttentionWeights, target_layers> layers{};
    std::array<WideAttentionWeights, target_layers> wide_weights{};
    WideAttentionProjection wide_projection;
    std::array<AttentionOwner, kv_owner_layers.size()> owners;
    DeviceBuffer rope_frequencies;
    DeviceBuffer ring;
    DeviceBuffer media_roots;
    DeviceBuffer tile_scratch;
    DeviceBuffer fused_kv;
    AttentionPlan plan;
    AttentionPlan upper;
    AttentionMetadata<QuerySpan> cut_spans;
    AttentionWorkspace work;
    AttentionPlan inactive_plan;
    AttentionWorkspace inactive_work;
};

}
