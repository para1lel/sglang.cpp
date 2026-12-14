#pragma once
#include "sglang/model_deepseek_v41/core.h"
#include "sglang/abi/model.h"
namespace sglang::deepseek_v41 {
inline constexpr int32_t attention_window = 128, query_heads = 64, query_rank = 1280,
                         output_groups = 8, output_rank = 1024, index_heads = 32, rotary_width = 64,
                         attention_tile_rows = 384, prefill_projection_min_rows = 17,
                         attention_projection_prefill_rows = 512,
                         attention_projection_wide_rows = 2048, wide_projection_threshold = 512,
                         wide_projection_tile = 2048, wide_projection_min_rows = 512,
                         wide_projection_preq_rows = 16384, compact_prefill_wide_tile = 256;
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
    Matrix query_a, query_b, window_kv, wkv_qa, output_a, output_b, index_query;
};
struct WideProjectionConfig {
    int device = 0;
    int out_groups = output_groups;
};
struct CompactProjectionSpec {
    int32_t max_rows;
    int32_t max_cols;
    int32_t max_grouped_cols;
};
struct WkvQaSplit {
    const void* src;
    void* kv;
    void* qa;
    int32_t rows;
    cudaStream_t stream;
};
struct WideAttentionProjection {
    explicit WideAttentionProjection(WideProjectionConfig cfg);
    bool enabled(int32_t rows) const noexcept;
    bool prepared() const noexcept;
    bool supported() const noexcept;
    void prepare(std::span<WideAttentionWeights> w, cudaStream_t s, Matrix* extra = nullptr);
    void reserve();
    void reserve_compact(CompactProjectionSpec spec);
    MhcFp8Out fp8_stage() const noexcept;
    void pack_bf16(const void* in, int32_t rows, int32_t cols, cudaStream_t s) const;
    static void split_wkv_qa(WkvQaSplit op);
    void project(Matrix w, const WideProjectionBatch& b) const;
    void project_prequant(Matrix w, const WideProjectionBatch& b) const;
    void project_prequant_1sm(Matrix w, const WideProjectionBatch& b) const;
    void project_prequant_input(Matrix w, const WideProjectionBatch& b, int32_t row_offset,
                                bool use_1sm) const;
    bool try_project_1sm(Matrix w, const WideProjectionBatch& b) const;
    bool try_project_grouped_bf16_1sm(Matrix w, const WideProjectionBatch& b) const;
    bool try_project_output_1sm(const WideAttentionWeights& w, const uint8_t* sc,
                                const WideProjectionBatch& b) const;
    void project_output(const WideAttentionWeights& w, const uint8_t* sc,
                        const WideProjectionBatch& b) const;
    size_t device_bytes() const noexcept;
    int device_, sm_count_ = 0, out_groups_ = output_groups;
    DeviceBuffer input_, weight_scales_, scales_, intermediate_, preq_input_, preq_scales_;
};
struct AttentionLane {
    int32_t slot, begin, end, prefix_hit, swa_floor;
    std::span<const int32_t> pages;
    int32_t earliest_commit = -1;
    bool prefill = false, allow_upper_trim = false;
    std::span<const SglangModelDepMediaCaptureV2> media_captures;
};
struct AttentionWeights {
    Matrix query_a, query_b, window_kv, wkv_qa, output_a, output_b, compressor, gate, index_key,
        index_query, index_weights;
    const void *query_norm, *window_norm, *compressor_norm, *index_norm;
    const float* sink;
};
struct AttentionCursor {
    int32_t end, floor, prefix_hit;
};
struct PlannedLane {
    AttentionLane request;
    int32_t window_first{}, window_base{}, tail_first{}, tail_base{};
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
    const T* view = nullptr;
    const T* data() const noexcept;
    void upload(int d, cudaStream_t s);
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
    int32_t fresh_rows{}, legacy_sparse_rows{};
    size_t candidate_elements{}, packed_row_cap{};
    DeviceBuffer packed_dev, commit_dev;
    int32_t rows() const noexcept;
    int32_t retained_row(int32_t r) const;
    void upload(int d, cudaStream_t s);
    void upload_packed(int d, PinnedStaging& stage, size_t row_cap, cudaStream_t s);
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
    int32_t page_tokens, page_capacity, local_heads = query_heads, local_groups = output_groups,
                                        retained_workspace_rows = 0, compact_prefill_limit = 0,
                                        gathered_prefill_owner = -1, gathered_prefill_layer = -1;
    std::array<AttentionWeights, target_layers> layers{};
    std::array<WideAttentionWeights, target_layers> wide_weights{};
    std::array<OwnerCache, kv_owner_layers.size()> owners;
    std::vector<AttentionCursor> cursors;
    DeviceBuffer ring, media_roots, tile_scratch, fused_kv, rope_frequencies;
    size_t fast_prefill_tile_bytes = 0;
    bool padded_decode = false, graph_workspace = false, banked_prefill = false,
         retained_decode = false;
    const FusedPrefillRun* gathered_prefill_run = nullptr;
    AttentionPlan plan, inactive_plan, upper;
    AttentionMetadata<QuerySpan> cut_spans;
    AttentionWorkspace work, inactive_work;
    WideAttentionProjection wide_projection;
    PinnedStaging staging;
    TargetAttention(const RankWeights& w, int32_t sl, int32_t pt, int32_t pc, int32_t tp_size = 1);
    void allocate_pages(int32_t cap);
    void restore_media_root(int32_t lane, SglangModelDepMediaCaptureV2 root, int32_t hit,
                            cudaStream_t s);
    void reserve_workspace(int32_t rows, cudaStream_t s);
    void reserve_retained_decode(int32_t graph_rows);
    void prepare(std::span<const AttentionLane> l, cudaStream_t s, int32_t pad = 0,
                 bool use_graph = false);
    void write_upper_prefill_cache(const void* in, cudaStream_t s);
    struct ForwardIO {
        const void* input = nullptr;
        void* output = nullptr;
        bool prequant = false;
    };
    void forward_layer(int32_t l, ForwardIO io, cudaStream_t s, bool ret);
    void commit(std::span<const int32_t> ends, cudaStream_t s);
    size_t index_page_bytes() const noexcept;
    size_t device_bytes() const noexcept;
    uint64_t graph_generation() const noexcept;
    bool supports_retained_decode(int32_t rows) const noexcept;
    bool can_replay_retained_decode(int32_t rows, size_t act,
                                    std::span<const AttentionLane> l) const noexcept;
    const AttentionPlan& queries(int32_t l) const noexcept;
    const AttentionMetadata<QuerySpan>& query_spans(int32_t l, int32_t r) const noexcept;
    void prepare_rotary(const AttentionPlan& b, cudaStream_t s);
    int32_t output_projection_tile_rows(int32_t rows, int32_t r) const noexcept;
    uint8_t* ring_at(int32_t l) const noexcept;
    uint8_t* staged_window_at(int32_t l) const noexcept;
    uint8_t* media_root_at(int32_t sl, int32_t l) const noexcept;
    const float* frequencies(int32_t o) const noexcept;
};
int32_t cache_owner(int32_t l);
int32_t cache_ratio(int32_t o);
bool indexes_at(int32_t l);
int32_t attention_projection_tile_rows(int32_t rows) noexcept;
bool decode_graph_eligible(std::span<const AttentionLane> l, int32_t rows) noexcept;
}
