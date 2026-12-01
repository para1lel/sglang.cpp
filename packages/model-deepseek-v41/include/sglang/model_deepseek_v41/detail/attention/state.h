#pragma once

#include "sglang/model_deepseek_v41/attention/target_attention.h"
#include "sglang/model_deepseek_v41/detail/attention/wide_projection.h"
#include "sglang/model_deepseek_v41/device.h"

#ifdef SGLANG_DEEPSEEK_V41_FUSED_ATTENTION
    #include "sglang/ops/deepseek_v41_flashmla.h"
#endif
#ifdef SGLANG_DEEPSEEK_V41_PAGED_INDEX
    #include "sglang/ops/deepseek_v41_paged_index.h"
#endif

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
inline constexpr int32_t index_score_elements = 4 * 1024 * 1024;
inline constexpr size_t bf16_bytes = 2;
inline constexpr std::array<int32_t, 4> kv_owner_layers = {2, 8, 14, 20};
inline constexpr int32_t candidate_layer = kv_owner_layers.back();

int32_t attention_projection_tile_rows(int32_t rows) noexcept;
#ifdef SGLANG_DEEPSEEK_V41_FUSED_ATTENTION
int32_t attention_output_tile_rows(size_t rows) noexcept;
#endif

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
    DeviceBuffer tail;
    DeviceBuffer tail_gates;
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

#ifdef SGLANG_DEEPSEEK_V41_FUSED_ATTENTION
struct AttentionModeRange {
    int32_t end;
    FlashMlaMode mode;
};

struct AttentionOwnerGather {
    AttentionMetadata<FlashMlaGatherPage> pages;
    AttentionMetadata<int32_t> page_slots;
    AttentionMetadata<int32_t> ring_rows;
};
#endif

struct AttentionPlan {
    std::vector<AttentionBatchLane> lanes;
    std::vector<FreshRange> fresh;
    std::vector<CandidateRange> candidate_ranges;
    std::vector<int32_t> retained_rows;
#ifdef SGLANG_DEEPSEEK_V41_FUSED_ATTENTION
    std::vector<AttentionModeRange> mode_ranges;
#endif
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
    size_t candidate_elements = 0;

    int32_t rows() const noexcept;
    int32_t retained_row(int32_t row) const;
    void append_rows(int32_t page_offset, const AttentionLane& lane, int32_t query_ratios);
    void append_retained(const AttentionPlan& full, AttentionMetadata<QuerySpan>& cut_spans);
    void append_candidates(const AttentionLane& lane);
#ifdef SGLANG_DEEPSEEK_V41_FUSED_ATTENTION
    void append_mode(const AttentionLane& lane);
#endif
    int32_t max_candidate_width() const noexcept;
    void reset();
    void upload(int device, cudaStream_t stream);
    size_t device_bytes() const noexcept;
};

struct AttentionWorkspace {
    DeviceBuffer ring;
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
    DeviceBuffer scores;
    DeviceBuffer selection_scratch;
    DeviceBuffer selected;
    DeviceBuffer candidates;
#ifdef SGLANG_DEEPSEEK_V41_PAGED_INDEX
    DeviceBuffer paged_index_scratch;
#endif
#ifdef SGLANG_DEEPSEEK_V41_FUSED_ATTENTION
    std::array<DeviceBuffer, 2> rotary_rows;
    DeviceBuffer fused_scratch;
    DeviceBuffer attended_scales;
    DeviceBuffer output_a_scales;
#endif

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

struct AttentionTile {
    const void* input;
    void* output;
    int32_t row;
    int32_t count;
    const void* query_rank{};
    const uint8_t* projected_query{};
};

struct TargetAttentionState {
    TargetAttentionState(const RankWeights& weights, int32_t active_slots, int32_t page_tokens,
                         int32_t page_capacity, cublasContext* projection_handle);

    void prepare(std::span<const AttentionLane> lanes, cudaStream_t stream);
    void append(const AttentionLane& lane);
    void append_emissions(const AttentionLane& lane, int32_t row_base);
    void stage_lane(const AttentionLane& lane, int32_t row_base);
    void reserve();
#ifdef SGLANG_DEEPSEEK_V41_PAGED_INDEX
    void reserve_paged_index();
#endif
    void write_upper_prefill_cache(const void* input, cudaStream_t stream);
    const AttentionPlan& queries(int32_t layer) const noexcept;
    const AttentionMetadata<QuerySpan>& query_spans(int32_t layer, int32_t ratio) const noexcept;
    void forward(int32_t layer, const void* input, void* output, cudaStream_t stream);
    void build_window(int32_t layer, const AttentionPlan& batch, const void* input,
                      cudaStream_t stream, void* query = nullptr);
    void append_cache(int32_t owner, const void* input, cudaStream_t stream);
    void project_fresh(const void* input, Matrix weight, float* output, cudaStream_t stream);
    void pool_pairs(const AttentionWeights& weights, AttentionOwner& owner, const void* input,
                    int32_t count, cudaStream_t stream);
    cudaError_t project_mxfp8(const void* input, Matrix weight, void* output, int32_t count,
                              cudaStream_t stream) const;
    void project_prefill(Matrix ordinary, const WideProjectionBatch& batch, Matrix packed) const;
    void select(const AttentionLayer& attention, const AttentionTile& batch, cudaStream_t stream);
    void attend(const AttentionLayer& attention, const AttentionTile& batch, cudaStream_t stream);
    AttentionRecords records(const AttentionLayer& attention, int32_t row) const noexcept;
    void project_output(const AttentionLayer& attention, const AttentionTile& batch,
                        cudaStream_t stream);
#ifdef SGLANG_DEEPSEEK_V41_FUSED_ATTENTION
    void prepare_rotary(const AttentionPlan& batch, cudaStream_t stream);
    void reserve_fused(size_t rows, size_t tile);
    void plan_owner_gather(cudaStream_t stream);
    FlashMlaGatheredCache gather_view(int32_t layer, int32_t owner) const noexcept;
    void gather_cache(const AttentionLayer& attention, cudaStream_t stream);
#endif
    void commit(std::span<const int32_t> ends, cudaStream_t stream);
    void plan_commit(std::span<const int32_t> ends);
    size_t device_bytes() const noexcept;
    AttentionMemory memory() const noexcept;

    uint8_t* ring_at(int32_t layer) const noexcept;
    uint8_t* staged_window_at(int32_t layer) const noexcept;
    const float* frequencies(int32_t owner) const noexcept;

    int device;
    int32_t page_tokens;
    int32_t page_capacity;
    cublasContext* projection_handle;
    std::vector<AttentionCursor> cursors;
    std::array<AttentionWeights, target_layers> layers{};
    std::array<WideAttentionWeights, target_layers> wide_weights{};
    WideAttentionProjection wide_projection;
    std::array<AttentionOwner, kv_owner_layers.size()> owners;
    DeviceBuffer rope_frequencies;
    AttentionPlan plan;
    AttentionPlan upper;
    AttentionMetadata<QuerySpan> cut_spans;
    AttentionWorkspace work;
#ifdef SGLANG_DEEPSEEK_V41_FUSED_ATTENTION
    AttentionOwnerGather gather;
#endif
};

}
