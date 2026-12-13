#ifndef SGLANG_OPS_DEEPSEEK_V41_H
#define SGLANG_OPS_DEEPSEEK_V41_H
#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>
namespace sglang::deepseek_v41 {
enum class Scalar : uint8_t { bf16 = 0, fp32 = 1 };
enum class WeightFormat : uint8_t { bf16 = 0, fp32 = 1, mxfp8 = 2, mxfp4 = 3 };
enum class CacheFormat : uint8_t {
    swa_mxfp8 = 0,
    global_nvfp4 = 1,
    index_mxfp4 = 2,
    index_mxfp4_page64 = 3,
};
enum class MhcPrecision : int32_t { fp32 = 0, tf32 = 1 };
inline constexpr int32_t attention_prefill = 0, attention_decode = 1, head_width = 512,
                         index_width = 128, swa_row_bytes = 528, global_row_bytes = 288,
                         index_row_bytes = 68, index_subpage_rows = 64, hc_streams = 4,
                         hc_coefficients = 24, max_index_topk = 512, max_candidate_blocks = 2048,
                         candidate_block_width = 8, expert_tensor_min_rows = 8,
                         expert_tile_rows = 32, compact_projection_pair_rows = 32,
                         retained_projection_pair_min_rows = 33,
                         retained_projection_pair_max_rows = 384, qkv_projection_input_width = 5120,
                         qkv_projection_query_rank = 1280;
struct EngramHashLayout;
struct EngramHostTableView {
    const void* packed_rows;
    uint32_t total_rows;
    uint32_t row_stride_bytes;
};
cudaError_t engram_gather_host(const int32_t* h, const uint32_t* tm, EngramHashLayout l,
                               EngramHostTableView table, void* out, int32_t rows, int32_t max_ctas,
                               cudaStream_t s);
struct Matrix {
    const void* data;
    const uint8_t* scales;
    int32_t rows, cols;
    WeightFormat format;
};
struct QuerySpan {
    int64_t swa_ring_base, swa_chunk_base;
    int32_t swa_ring_rows, swa_first, swa_end, swa_chunk_first, page_offset, global_visible,
        attention_phase;
};
struct CacheView {
    const uint8_t *swa_ring, *swa_chunk, *global;
    const int32_t* pages;
    int32_t page_rows;
};
struct SparseAttentionPlan {
    CacheView cache;
    int32_t rows, top_k, heads;
    float scale;
};
struct SparseAttentionOutput {
    uint8_t *values, *scales;
};
struct RetainedBatch {
    const void* query;
    const float* sink;
    const QuerySpan* spans;
    const int32_t* selected;
    const float* rotary;
    SparseAttentionOutput output;
    SparseAttentionPlan plan;
    int32_t physical_pages;
    void* workspace;
};
struct PrefillCache {
    CacheView source;
    QuerySpan first;
    int32_t physical_pages, global_rows, window_end, page_table_rows, ring_rows, chunk_rows;
};
struct PrefillBatch {
    const void* query;
    const float* sink;
    const QuerySpan* spans;
    const int32_t* selected;
    const float* rotary;
    void* kv;
    SparseAttentionOutput output;
    int32_t rows, top_k, global_rows, window_first, kv_rows;
    CacheView source;
    int32_t physical_pages, heads;
    float scale;
};
struct PairEmission {
    int32_t left, right;
};
struct IndexPlan {
    const uint8_t* keys;
    const int32_t* pages;
    const QuerySpan* spans;
    const int32_t* candidates;
    int32_t *candidate_output, *selected;
    float* scores;
    int32_t page_rows, rows, heads, top_k, candidate_count, score_stride;
    void* selection_scratch;
    uint8_t paged64_keys;
    int32_t physical_page_count, physical_map_offset, max_visible;
};
struct Bf16Projection {
    Matrix weight;
    void* output;
};
struct VocabShards {
    const void* ptr[8];
    int32_t num_shards;
};
cudaError_t linear(const void* in, Matrix w, void* out, int32_t n, Scalar in_t, Scalar out_t,
                   cudaStream_t s);
cudaError_t linear_bf16(const void* in, Matrix w, void* out, int32_t n, Scalar out_t,
                        cudaStream_t s);
cudaError_t grouped_linear_mxfp8(const uint8_t* in, const uint8_t* in_sc, Matrix w, uint8_t* out,
                                 uint8_t* out_sc, int32_t n, int32_t g, cudaStream_t s);
cudaError_t linear_mxfp8(const uint8_t* in, const uint8_t* in_sc, Matrix w, void* out, int32_t n,
                         cudaStream_t s);
cudaError_t quantize_prefill_mxfp8(const void* in, uint8_t* pk, uint8_t* sc, int64_t vals,
                                   cudaStream_t s);
cudaError_t linear_prefill_mxfp8(const void* in, Matrix w, void* out, int32_t n, uint8_t* pk,
                                 uint8_t* sc, cudaStream_t s, int32_t g = 1,
                                 int32_t max_rows = 384);
cudaError_t linear_pair_mxfp8(const void* in, Bf16Projection f, Bf16Projection g, int32_t n,
                              uint8_t* pk, uint8_t* sc, cudaStream_t s);
cudaError_t dspark_output_mxfp8(const void* in, Matrix w, void* out, int32_t n, void* ws,
                                size_t bytes, cudaStream_t s);
cudaError_t embedding(const void* t, int32_t v, int32_t w, const int32_t* tok, void* out, int32_t n,
                      cudaStream_t s);
cudaError_t rms_norm(const void* in, const void* wt, void* out, int32_t n, int32_t w, float eps,
                     cudaStream_t s);
cudaError_t rms_norm_fp32(const float* in, const void* wt, void* out, int32_t n, int32_t w,
                          float eps, cudaStream_t s);
cudaError_t rope(void* in, const float* fq, const int32_t* pos, int32_t r, int32_t h, int32_t w,
                 int32_t rw, bool inv, cudaStream_t s);
cudaError_t gather_rows(const void* in, const int32_t* idx, void* out, int32_t n, int32_t w,
                        cudaStream_t s);
cudaError_t dspark_tokens(const int32_t* a, int32_t noise, int32_t* out, int32_t r, int32_t bs,
                          cudaStream_t s);
cudaError_t pack(const void* in, const int64_t* sl, uint8_t* out, int32_t n, CacheFormat f,
                 cudaStream_t s);
cudaError_t pack_global_nvfp4(const void* in, const float* fq, const int32_t* pos,
                              const int64_t* sl, uint8_t* out, int32_t n, cudaStream_t s);
cudaError_t copy_cache_rows(const void* src, const int32_t* sr, const int64_t* dr, void* dst,
                            int32_t n, int32_t rb, cudaStream_t s);
cudaError_t copy_cache_rows_layers(const void* src, const int32_t* sr, const int64_t* dr, void* dst,
                                   int32_t n, int32_t rb, int32_t layers, int64_t src_layer_bytes,
                                   int64_t dst_layer_bytes, cudaStream_t s);
cudaError_t compress_pairs(const float* p, const float* g, const float* sv, const float* svg,
                           const PairEmission* e, const void* nm, void* lat, int32_t n, float eps,
                           cudaStream_t s);
uint64_t retained_sparse_workspace(int32_t n);
cudaError_t retained_sparse_attention(RetainedBatch b, cudaStream_t s);
cudaError_t sparse_attention(const void* q, const float* sk, const QuerySpan* sp, CacheView c,
                             const int32_t* sel, void* out, int32_t n, int32_t h, int32_t k,
                             float sc, cudaStream_t s);
size_t sparse_attention_workspace(int32_t n, int32_t k);
cudaError_t sparse_attention_mxfp8(const void* q, const float* sk, const QuerySpan* sp,
                                   const int32_t* sel, const float* rot, SparseAttentionOutput out,
                                   SparseAttentionPlan pl, void* ws, cudaStream_t s);
cudaError_t attention_rotary_rows(const int32_t* p, const float* f, float* rot, int32_t n,
                                  cudaStream_t s);
cudaError_t gather_vocab_shards(VocabShards shards, void* out, int32_t rows, int32_t shard_bytes,
                                cudaStream_t s);
size_t index_workspace(int32_t r, int32_t max_visible, bool res);
cudaError_t index_select_bounded(const uint8_t* q, const void* w, IndexPlan pl, float weight_scale,
                                 void* workspace, cudaStream_t s);
inline constexpr int32_t fused_sparse_prefill_kv_limit = 393216,
                         fused_sparse_prefill_tile_limit = 256,
                         compact_sparse_prefill_tile_limit = 128;
int32_t fused_sparse_prefill_shared_kv_limit();
cudaError_t gather_sparse_prefill(PrefillCache c, void* kv, cudaStream_t s);
size_t fast_sparse_prefill_workspace(int32_t n);
cudaError_t fast_sparse_prefill(PrefillBatch b, void* ws, cudaStream_t s);
size_t compact_sparse_prefill_workspace(int32_t n);
cudaError_t compact_sparse_prefill(PrefillBatch b, PrefillCache c, void* ws, cudaStream_t s);
cudaError_t mhc_expand(const void* in, void* res, float* pre, int32_t n, int32_t w, cudaStream_t s);
cudaError_t mhc_mix(const void* res, const float* pr, const float* sc, const float* bs, float* c,
                    int32_t n, int32_t w, float ne, float me, int32_t it, cudaStream_t s,
                    MhcPrecision m = MhcPrecision::fp32);
cudaError_t mhc_pre(const void* res, const float* c, void* out, int32_t n, int32_t w,
                    cudaStream_t s);
cudaError_t mhc_pre_rms_norm(const void* res, const float* c, const void* wt, void* out, int32_t n,
                             int32_t w, float eps, cudaStream_t s);
cudaError_t mhc_post(const void* in, const void* res, const float* c, void* out, int32_t n,
                     int32_t w, cudaStream_t s, bool solo = false);
cudaError_t mhc_mean(const void* res, void* out, int32_t n, int32_t w, int32_t st, cudaStream_t s);
}
using SglangDeepSeekV41QuerySpanV1 = sglang::deepseek_v41::QuerySpan;
inline constexpr int32_t SGLANG_DEEPSEEK_V41_ATTENTION_DECODE =
    sglang::deepseek_v41::attention_decode;
#endif
