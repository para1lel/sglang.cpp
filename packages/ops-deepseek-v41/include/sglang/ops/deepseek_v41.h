#ifndef SGLANG_OPS_DEEPSEEK_V41_H
#define SGLANG_OPS_DEEPSEEK_V41_H

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace sglang::deepseek_v41 {

enum class Scalar : uint8_t { bf16, fp32 };
enum class WeightFormat : uint8_t { bf16, fp32, mxfp8, mxfp4 };
enum class CacheFormat : uint8_t { swa_mxfp8, global_nvfp4, index_mxfp4, index_mxfp4_page64 };

inline constexpr int32_t head_width = 512;
inline constexpr int32_t index_width = 128;
inline constexpr int32_t swa_row_bytes = 528;
inline constexpr int32_t global_row_bytes = 288;
inline constexpr int32_t index_row_bytes = 68;
inline constexpr int32_t index_subpage_rows = 64;
inline constexpr int32_t hc_streams = 4;
inline constexpr int32_t hc_coefficients = 24;
inline constexpr int32_t max_index_topk = 512;
inline constexpr int32_t max_candidate_blocks = 2048;
inline constexpr int32_t candidate_block_width = 8;

struct Matrix {
    const void* data;
    const uint8_t* scales;
    int32_t rows;
    int32_t cols;
    WeightFormat format;
};

inline constexpr int32_t expert_tensor_min_rows = 8;
inline constexpr int32_t expert_tile_rows = 32;

struct ExpertTile {
    int32_t expert;
    int32_t first_row;
    int32_t end_row;
};

struct QuerySpan {
    int64_t swa_ring_base;
    int64_t swa_chunk_base;
    int32_t swa_ring_rows;
    int32_t swa_first;
    int32_t swa_end;
    int32_t swa_chunk_first;
    int32_t page_offset;
    int32_t global_visible;
};

struct CacheView {
    const uint8_t* swa_ring;
    const uint8_t* swa_chunk;
    const uint8_t* global;
    const int32_t* pages;
    int32_t page_rows;
};

struct PairEmission {
    int32_t left;
    int32_t right;
};

struct IndexPlan {
    const uint8_t* keys = nullptr;
    const int32_t* pages = nullptr;
    const QuerySpan* spans = nullptr;
    const int32_t* candidates = nullptr;
    int32_t* candidate_output = nullptr;
    int32_t* selected = nullptr;
    float* scores = nullptr;
    int32_t page_rows = 0;
    int32_t rows = 0;
    int32_t heads = 0;
    int32_t top_k = 0;
    int32_t candidate_count = 0;
    int32_t score_stride = 0;
    void* selection_scratch = nullptr;
    bool paged64_keys = false;
    int32_t physical_page_count = 0;
    int32_t physical_map_offset = -1;
    int32_t max_visible = 0;
};

cudaError_t linear(const void* input, Matrix weight, void* output, int32_t rows, Scalar input_type,
                   Scalar output_type, cudaStream_t stream);
cudaError_t linear_bf16(const void* input, Matrix weight, void* output, int32_t rows,
                        Scalar output_type, cudaStream_t stream);
cudaError_t grouped_linear(const void* input, Matrix weight, void* output, int32_t rows,
                           int32_t groups, cudaStream_t stream);
cudaError_t grouped_linear_compact(const void* input, Matrix weight, void* output, int32_t rows,
                                   int32_t groups, cudaStream_t stream);
cudaError_t grouped_linear_mxfp8(const uint8_t* input, const uint8_t* input_scales, Matrix weight,
                                 uint8_t* output, uint8_t* output_scales, int32_t rows,
                                 int32_t groups, cudaStream_t stream);
cudaError_t linear_mxfp8(const uint8_t* input, const uint8_t* input_scales, Matrix weight,
                         void* output, int32_t rows, cudaStream_t stream);
cudaError_t linear_prefill_mxfp8(const void* input, Matrix weight, void* output, int32_t rows,
                                 uint8_t* packed, uint8_t* scales, cudaStream_t stream);
cudaError_t linear_prefill_mxfp8_wide(const void* input, Matrix weight, void* output, int32_t rows,
                                      uint8_t* packed, uint8_t* scales, cudaStream_t stream);

inline constexpr int32_t compact_projection_pair_rows = 32;

struct Bf16Projection {
    Matrix weight;
    void* output;
};

cudaError_t linear_pair_mxfp8(const void* input, Bf16Projection first, Bf16Projection second,
                              int32_t rows, uint8_t* packed, uint8_t* scales, cudaStream_t stream);

cudaError_t linear_experts(const void* input, const Matrix* weights, void* output,
                           const ExpertTile* jobs, int32_t job_count, int32_t columns, bool tensor,
                           cudaStream_t stream);
cudaError_t embedding(const void* table, int32_t vocabulary, int32_t width, const int32_t* tokens,
                      void* output, int32_t rows, cudaStream_t stream);
cudaError_t rms_norm(const void* input, const void* weight, void* output, int32_t rows,
                     int32_t width, float epsilon, cudaStream_t stream);
cudaError_t rms_norm_fp32(const float* input, const void* weight, void* output, int32_t rows,
                          int32_t width, float epsilon, cudaStream_t stream);
cudaError_t rope(void* input, const float* frequencies, const int32_t* positions, int32_t rows,
                 int32_t heads, int32_t width, int32_t rotary_width, bool inverse,
                 cudaStream_t stream);
cudaError_t quantize_mxfp8(void* input, int32_t rows, int32_t width, cudaStream_t stream);
cudaError_t add(void* destination, const void* source, int64_t elements, cudaStream_t stream);
cudaError_t gather_rows(const void* input, const int32_t* indices, void* output, int32_t rows,
                        int32_t width, cudaStream_t stream);

cudaError_t pack(const void* input, const int64_t* slots, uint8_t* output, int32_t rows,
                 CacheFormat format, cudaStream_t stream);
cudaError_t pack_global_nvfp4(const void* normalized, const float* frequencies,
                              const int32_t* positions, const int64_t* slots, uint8_t* output,
                              int32_t rows, cudaStream_t stream);
cudaError_t commit_swa(const uint8_t* chunk, const int32_t* chunk_rows, const int64_t* ring_slots,
                       uint8_t* ring, int32_t rows, cudaStream_t stream);
cudaError_t copy_cache_rows(const void* source, const int32_t* source_rows,
                            const int64_t* destination_rows, void* destination, int32_t rows,
                            int32_t row_bytes, cudaStream_t stream);
cudaError_t compress_pairs(const float* projected, const float* gates, const float* saved,
                           const float* saved_gates, const PairEmission* emissions,
                           const void* norm, void* latent, int32_t rows, float epsilon,
                           cudaStream_t stream);
cudaError_t sparse_attention(const void* query, const float* sink, const QuerySpan* spans,
                             CacheView cache, const int32_t* selected, void* output, int32_t rows,
                             int32_t heads, int32_t top_k, float scale, cudaStream_t stream);
size_t index_selection_scratch_bytes(int32_t max_rows, int32_t max_score_elements);
cudaError_t index_select(const uint8_t* queries, const void* weights, IndexPlan plan,
                         float weight_scale, cudaStream_t stream);

namespace detail {
void launch_index_mxfp4(const uint8_t* queries, const void* weights, IndexPlan plan, float scale,
                        cudaStream_t stream);
}

enum class MhcPrecision { fp32, tf32 };

cudaError_t mhc_expand(const void* input, void* residual, float* initial_pre, int32_t rows,
                       int32_t width, cudaStream_t stream);
cudaError_t mhc_mix(const void* residual, const float* projection, const float* scale,
                    const float* base, float* coefficients, int32_t rows, int32_t width,
                    float norm_epsilon, float mix_epsilon, int32_t iterations, cudaStream_t stream,
                    MhcPrecision precision = MhcPrecision::fp32);
cudaError_t mhc_pre(const void* residual, const float* coefficients, void* output, int32_t rows,
                    int32_t width, cudaStream_t stream);
cudaError_t mhc_post(const void* input, const void* residual, const float* coefficients,
                     void* output, int32_t rows, int32_t width, cudaStream_t stream);
cudaError_t mhc_post_standalone(const void* input, const void* residual, const float* coefficients,
                                void* output, int32_t rows, int32_t width, cudaStream_t stream);
cudaError_t mhc_mean(const void* residual, void* output, int32_t rows, int32_t width,
                     int32_t output_stride, cudaStream_t stream);

cudaError_t route(const float* logits, const float* bias, int32_t* expert_ids, float* weights,
                  int32_t rows, int32_t experts, int32_t top_k, float temperature,
                  float route_scale, cudaStream_t stream);
cudaError_t swiglu(const void* gate, const void* up, const float* weights, void* output,
                   int32_t rows, int32_t width, float limit, cudaStream_t stream);
cudaError_t dspark_tokens(const int32_t* anchors, int32_t noise_token, int32_t* output,
                          int32_t rows, int32_t block_size, cudaStream_t stream);
cudaError_t dspark_markov(const float* base_logits, const int32_t* previous, const void* embed,
                          const void* head, float* output, int32_t rows, int32_t vocabulary,
                          int32_t rank, cudaStream_t stream);

}

#endif
