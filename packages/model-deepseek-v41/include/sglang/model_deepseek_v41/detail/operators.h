#pragma once

#include "sglang/core/plugin_api.h"
#include "sglang/ops/deepseek_v41.h"

namespace sglang::deepseek_v41 {

class Operators {
  public:
    explicit Operators(SglangCapabilityV1 capability);

    cudaError_t linear(const void* input, Matrix weight, void* output, int32_t rows,
                       Scalar input_type, Scalar output_type, cudaStream_t stream) const noexcept;
    cudaError_t linear_bf16(const void* input, Matrix weight, void* output, int32_t rows,
                            Scalar output_type, cudaStream_t stream) const noexcept;
    cudaError_t grouped_linear(const void* input, Matrix weight, void* output, int32_t rows,
                               int32_t groups, cudaStream_t stream) const noexcept;
    cudaError_t grouped_linear_compact(const void* input, Matrix weight, void* output, int32_t rows,
                                       int32_t groups, cudaStream_t stream) const noexcept;
    cudaError_t grouped_linear_mxfp8(const uint8_t* input, const uint8_t* input_scales,
                                     Matrix weight, uint8_t* output, uint8_t* output_scales,
                                     int32_t rows, int32_t groups,
                                     cudaStream_t stream) const noexcept;
    cudaError_t linear_mxfp8(const uint8_t* input, const uint8_t* input_scales, Matrix weight,
                             void* output, int32_t rows, cudaStream_t stream) const noexcept;
    cudaError_t linear_prefill_mxfp8(const void* input, Matrix weight, void* output, int32_t rows,
                                     uint8_t* packed, uint8_t* scales,
                                     cudaStream_t stream) const noexcept;
    cudaError_t linear_prefill_mxfp8_wide(const void* input, Matrix weight, void* output,
                                          int32_t rows, uint8_t* packed, uint8_t* scales,
                                          cudaStream_t stream) const noexcept;
    cudaError_t linear_pair_mxfp8(const void* input, Bf16Projection first, Bf16Projection second,
                                  int32_t rows, uint8_t* packed, uint8_t* scales,
                                  cudaStream_t stream) const noexcept;
    cudaError_t linear_experts(const void* input, const Matrix* weights, void* output,
                               const ExpertTile* jobs, int32_t job_count, int32_t columns,
                               bool tensor, cudaStream_t stream) const noexcept;
    cudaError_t linear_expert_mxfp8(ExpertFp8Input input, Matrix weight, const Matrix* weights,
                                    void* output, ExpertFp8Jobs jobs,
                                    cudaStream_t stream) const noexcept;
    bool supports_routed_tma() const noexcept;
    cudaError_t encode_routed_mxfp4_map(Matrix weight, RoutedTensorMap* map) const noexcept;
    cudaError_t linear_expert_mxfp8_tma(ExpertFp8Input input, RoutedExpertBank bank, void* output,
                                        ExpertFp8Jobs jobs, const int32_t* active_jobs,
                                        cudaStream_t stream) const noexcept;
    cudaError_t embedding(const void* table, int32_t vocabulary, int32_t width,
                          const int32_t* tokens, void* output, int32_t rows,
                          cudaStream_t stream) const noexcept;
    cudaError_t rms_norm(const void* input, const void* weight, void* output, int32_t rows,
                         int32_t width, float epsilon, cudaStream_t stream) const noexcept;
    cudaError_t rms_norm_fp32(const float* input, const void* weight, void* output, int32_t rows,
                              int32_t width, float epsilon, cudaStream_t stream) const noexcept;
    cudaError_t rope(void* input, const float* frequencies, const int32_t* positions, int32_t rows,
                     int32_t heads, int32_t width, int32_t rotary_width, bool inverse,
                     cudaStream_t stream) const noexcept;
    cudaError_t quantize_mxfp8(void* input, int32_t rows, int32_t width,
                               cudaStream_t stream) const noexcept;
    cudaError_t add(void* destination, const void* source, int64_t elements,
                    cudaStream_t stream) const noexcept;
    cudaError_t gather_rows(const void* input, const int32_t* indices, void* output, int32_t rows,
                            int32_t width, cudaStream_t stream) const noexcept;
    cudaError_t pack(const void* input, const int64_t* slots, uint8_t* output, int32_t rows,
                     CacheFormat format, cudaStream_t stream) const noexcept;
    cudaError_t pack_global_nvfp4(const void* normalized, const float* frequencies,
                                  const int32_t* positions, const int64_t* slots, uint8_t* output,
                                  int32_t rows, cudaStream_t stream) const noexcept;
    cudaError_t commit_swa(const uint8_t* chunk, const int32_t* chunk_rows,
                           const int64_t* ring_slots, uint8_t* ring, int32_t rows,
                           cudaStream_t stream) const noexcept;
    cudaError_t copy_cache_rows(const void* source, const int32_t* source_rows,
                                const int64_t* destination_rows, void* destination, int32_t rows,
                                int32_t row_bytes, cudaStream_t stream) const noexcept;
    cudaError_t compress_pairs(const float* projected, const float* gates, const float* saved,
                               const float* saved_gates, const PairEmission* emissions,
                               const void* norm, void* latent, int32_t rows, float epsilon,
                               cudaStream_t stream) const noexcept;
    cudaError_t sparse_attention(const void* query, const float* sink, const QuerySpan* spans,
                                 CacheView cache, const int32_t* selected, void* output,
                                 int32_t rows, int32_t heads, int32_t top_k, float scale,
                                 cudaStream_t stream) const noexcept;
    size_t sparse_attention_workspace(int32_t rows, int32_t top_k) const noexcept;
    cudaError_t sparse_attention_mxfp8(const void* query, const float* sink, const QuerySpan* spans,
                                       const int32_t* selected, const float* rotary,
                                       SparseAttentionOutput output, SparseAttentionPlan plan,
                                       void* workspace, cudaStream_t stream) const noexcept;
    bool supports_wide_sparse_prefill() const noexcept;
    cudaError_t wide_sparse_prefill_initialize() const noexcept;
    cudaError_t wide_sparse_prefill(const void* query, const float* sink, const QuerySpan* spans,
                                    const int32_t* selected, const float* rotary,
                                    SparseAttentionOutput output, SparseAttentionPlan plan,
                                    int32_t physical_pages, cudaStream_t stream) const noexcept;
    bool supports_fused_sparse_prefill() const noexcept;
    int32_t fused_sparse_prefill_shared_kv_limit() const noexcept;
    cudaError_t gather_sparse_prefill(SglangDeepSeekV41PrefillCacheV1 cache, void* kv,
                                      cudaStream_t stream) const noexcept;
    cudaError_t fused_sparse_prefill(SglangDeepSeekV41PrefillBatchV1 batch,
                                     cudaStream_t stream) const noexcept;
    size_t fast_sparse_prefill_workspace(int32_t rows) const noexcept;
    cudaError_t fast_sparse_prefill(SglangDeepSeekV41PrefillBatchV1 batch, void* workspace,
                                    cudaStream_t stream) const noexcept;
    size_t compact_sparse_prefill_workspace(int32_t rows) const noexcept;
    cudaError_t compact_sparse_prefill(SglangDeepSeekV41PrefillBatchV1 batch,
                                       SglangDeepSeekV41PrefillCacheV1 cache, void* workspace,
                                       cudaStream_t stream) const noexcept;
    size_t retained_sparse_workspace(int32_t rows) const;
    cudaError_t retained_sparse_attention(SglangDeepSeekV41RetainedBatchV1 batch,
                                          cudaStream_t stream) const noexcept;
    cudaError_t attention_rotary_rows(const int32_t* positions, const float* inv_freq,
                                      float* rotary, int32_t rows,
                                      cudaStream_t stream) const noexcept;
    size_t index_selection_scratch_bytes(int32_t max_rows,
                                         int32_t max_score_elements) const noexcept;
    cudaError_t index_select(const uint8_t* queries, const void* weights, IndexPlan plan,
                             float weight_scale, cudaStream_t stream) const noexcept;
    size_t index_workspace(int32_t rows, int32_t max_visible, bool restricted) const noexcept;
    cudaError_t index_select_bounded(const uint8_t* queries, const void* weights, IndexPlan plan,
                                     float weight_scale, void* workspace,
                                     cudaStream_t stream) const noexcept;
    cudaError_t mhc_expand(const void* input, void* residual, float* initial_pre, int32_t rows,
                           int32_t width, cudaStream_t stream) const noexcept;
    cudaError_t mhc_mix(const void* residual, const float* projection, const float* scale,
                        const float* base, float* coefficients, int32_t rows, int32_t width,
                        float norm_epsilon, float mix_epsilon, int32_t iterations,
                        cudaStream_t stream,
                        MhcPrecision precision = MhcPrecision::fp32) const noexcept;
    cudaError_t mhc_pre(const void* residual, const float* coefficients, void* output, int32_t rows,
                        int32_t width, cudaStream_t stream) const noexcept;
    cudaError_t mhc_post(const void* input, const void* residual, const float* coefficients,
                         void* output, int32_t rows, int32_t width,
                         cudaStream_t stream) const noexcept;
    cudaError_t mhc_post_standalone(const void* input, const void* residual,
                                    const float* coefficients, void* output, int32_t rows,
                                    int32_t width, cudaStream_t stream) const noexcept;
    cudaError_t mhc_mean(const void* residual, void* output, int32_t rows, int32_t width,
                         int32_t output_stride, cudaStream_t stream) const noexcept;
    cudaError_t swiglu(const void* gate, const void* up, const float* weights, void* output,
                       int32_t rows, int32_t width, float limit,
                       cudaStream_t stream) const noexcept;
    cudaError_t dspark_tokens(const int32_t* anchors, int32_t noise_token, int32_t* output,
                              int32_t rows, int32_t block_size, cudaStream_t stream) const noexcept;
    cudaError_t dspark_output_mxfp8(const void* input, Matrix weight, void* output, int32_t rows,
                                    void* scratch, size_t scratch_bytes,
                                    cudaStream_t stream) const noexcept;

  private:
    const SglangOpsDeepSeekV41V1* api_;
    const SglangDeepSeekV41ContextV1* context_;
};

}
