#ifndef SGLANG_OPS_DEEPSEEK_V41_API_H
#define SGLANG_OPS_DEEPSEEK_V41_API_H

#include <stddef.h>
#include <stdint.h>

#define SGLANG_OPS_DEEPSEEK_V41_CAPABILITY "sglang.ops.cuda.deepseek.v41"
#define SGLANG_OPS_DEEPSEEK_V41_VERSION "3.0.0"

#define SGLANG_DEEPSEEK_V41_SCALAR_BF16 UINT8_C(0)
#define SGLANG_DEEPSEEK_V41_SCALAR_FP32 UINT8_C(1)

#define SGLANG_DEEPSEEK_V41_WEIGHT_BF16 UINT8_C(0)
#define SGLANG_DEEPSEEK_V41_WEIGHT_FP32 UINT8_C(1)
#define SGLANG_DEEPSEEK_V41_WEIGHT_MXFP8 UINT8_C(2)
#define SGLANG_DEEPSEEK_V41_WEIGHT_MXFP4 UINT8_C(3)

#define SGLANG_DEEPSEEK_V41_CACHE_SWA_MXFP8 UINT8_C(0)
#define SGLANG_DEEPSEEK_V41_CACHE_GLOBAL_NVFP4 UINT8_C(1)
#define SGLANG_DEEPSEEK_V41_CACHE_INDEX_MXFP4 UINT8_C(2)
#define SGLANG_DEEPSEEK_V41_CACHE_INDEX_MXFP4_PAGE64 UINT8_C(3)

#define SGLANG_DEEPSEEK_V41_MHC_FP32 INT32_C(0)
#define SGLANG_DEEPSEEK_V41_MHC_TF32 INT32_C(1)

#define SGLANG_DEEPSEEK_V41_ATTENTION_PREFILL INT32_C(0)
#define SGLANG_DEEPSEEK_V41_ATTENTION_DECODE INT32_C(1)

#ifdef __cplusplus
enum class SglangDeepSeekV41WeightFormatV1 : uint8_t {
    bf16 = SGLANG_DEEPSEEK_V41_WEIGHT_BF16,
    fp32 = SGLANG_DEEPSEEK_V41_WEIGHT_FP32,
    mxfp8 = SGLANG_DEEPSEEK_V41_WEIGHT_MXFP8,
    mxfp4 = SGLANG_DEEPSEEK_V41_WEIGHT_MXFP4,
};
#else
typedef uint8_t SglangDeepSeekV41WeightFormatV1;
typedef struct SglangDeepSeekV41ContextV1 SglangDeepSeekV41ContextV1;
typedef struct SglangDeepSeekV41MatrixV1 SglangDeepSeekV41MatrixV1;
typedef struct SglangDeepSeekV41ExpertTileV1 SglangDeepSeekV41ExpertTileV1;
typedef struct SglangDeepSeekV41QuerySpanV1 SglangDeepSeekV41QuerySpanV1;
typedef struct SglangDeepSeekV41CacheViewV1 SglangDeepSeekV41CacheViewV1;
typedef struct SglangDeepSeekV41SparseAttentionPlanV1 SglangDeepSeekV41SparseAttentionPlanV1;
typedef struct SglangDeepSeekV41SparseAttentionOutputV1 SglangDeepSeekV41SparseAttentionOutputV1;
typedef struct SglangDeepSeekV41RetainedBatchV1 SglangDeepSeekV41RetainedBatchV1;
typedef struct SglangDeepSeekV41PairEmissionV1 SglangDeepSeekV41PairEmissionV1;
typedef struct SglangDeepSeekV41PrefillCacheV1 SglangDeepSeekV41PrefillCacheV1;
typedef struct SglangDeepSeekV41PrefillBatchV1 SglangDeepSeekV41PrefillBatchV1;
typedef struct SglangDeepSeekV41IndexPlanV1 SglangDeepSeekV41IndexPlanV1;
typedef struct SglangDeepSeekV41Bf16ProjectionV1 SglangDeepSeekV41Bf16ProjectionV1;
typedef struct SglangDeepSeekV41ExpertFp8InputV1 SglangDeepSeekV41ExpertFp8InputV1;
typedef struct SglangDeepSeekV41ExpertFp8JobsV1 SglangDeepSeekV41ExpertFp8JobsV1;
typedef struct SglangDeepSeekV41RoutedTensorMapV1 SglangDeepSeekV41RoutedTensorMapV1;
typedef struct SglangDeepSeekV41RoutedExpertBankV1 SglangDeepSeekV41RoutedExpertBankV1;
typedef struct SglangOpsDeepSeekV41V1 SglangOpsDeepSeekV41V1;
#endif

struct SglangDeepSeekV41ContextV1;

struct SglangDeepSeekV41MatrixV1 {
    const void* data;
    const uint8_t* scales;
    int32_t rows;
    int32_t cols;
    SglangDeepSeekV41WeightFormatV1 format;
};

struct SglangDeepSeekV41ExpertTileV1 {
    int32_t expert;
    int32_t first_row;
    int32_t end_row;
};

struct SglangDeepSeekV41QuerySpanV1 {
    int64_t swa_ring_base;
    int64_t swa_chunk_base;
    int32_t swa_ring_rows;
    int32_t swa_first;
    int32_t swa_end;
    int32_t swa_chunk_first;
    int32_t page_offset;
    int32_t global_visible;
    int32_t attention_phase;
};

struct SglangDeepSeekV41CacheViewV1 {
    const uint8_t* swa_ring;
    const uint8_t* swa_chunk;
    const uint8_t* global;
    const int32_t* pages;
    int32_t page_rows;
};

struct SglangDeepSeekV41SparseAttentionPlanV1 {
    SglangDeepSeekV41CacheViewV1 cache;
    int32_t rows;
    int32_t top_k;
    float scale;
};

struct SglangDeepSeekV41SparseAttentionOutputV1 {
    uint8_t* values;
    uint8_t* scales;
};

struct SglangDeepSeekV41RetainedBatchV1 {
    const void* query;
    const float* sink;
    const SglangDeepSeekV41QuerySpanV1* spans;
    const int32_t* selected;
    const float* rotary;
    SglangDeepSeekV41SparseAttentionOutputV1 output;
    SglangDeepSeekV41SparseAttentionPlanV1 plan;
    int32_t physical_pages;
    void* workspace;
};

struct SglangDeepSeekV41PrefillCacheV1 {
    SglangDeepSeekV41CacheViewV1 source;
    SglangDeepSeekV41QuerySpanV1 first;
    int32_t physical_pages;
    int32_t global_rows;
    int32_t window_end;
    int32_t page_table_rows;
    int32_t ring_rows;
    int32_t chunk_rows;
};

struct SglangDeepSeekV41PrefillBatchV1 {
    const void* query;
    const float* sink;
    const SglangDeepSeekV41QuerySpanV1* spans;
    const int32_t* selected;
    const float* rotary;
    void* kv;
    SglangDeepSeekV41SparseAttentionOutputV1 output;
    int32_t rows;
    int32_t top_k;
    int32_t global_rows;
    int32_t window_first;
    int32_t kv_rows;
    SglangDeepSeekV41CacheViewV1 source;
    int32_t physical_pages;
    float scale;
};

struct SglangDeepSeekV41PairEmissionV1 {
    int32_t left;
    int32_t right;
};

struct SglangDeepSeekV41IndexPlanV1 {
    const uint8_t* keys;
    const int32_t* pages;
    const SglangDeepSeekV41QuerySpanV1* spans;
    const int32_t* candidates;
    int32_t* candidate_output;
    int32_t* selected;
    float* scores;
    int32_t page_rows;
    int32_t rows;
    int32_t heads;
    int32_t top_k;
    int32_t candidate_count;
    int32_t score_stride;
    void* selection_scratch;
    uint8_t paged64_keys;
    int32_t physical_page_count;
    int32_t physical_map_offset;
    int32_t max_visible;
};

struct SglangDeepSeekV41Bf16ProjectionV1 {
    SglangDeepSeekV41MatrixV1 weight;
    void* output;
};

struct SglangDeepSeekV41ExpertFp8InputV1 {
    const uint8_t* values;
    const uint8_t* scales;
    int32_t width;
};

struct SglangDeepSeekV41ExpertFp8JobsV1 {
    const SglangDeepSeekV41ExpertTileV1* tiles;
    int32_t count;
    int32_t output_width;
};

struct SglangDeepSeekV41RoutedTensorMapV1 {
    uint64_t words[16];
};

struct SglangDeepSeekV41RoutedExpertBankV1 {
    const SglangDeepSeekV41MatrixV1* weights;
    const SglangDeepSeekV41RoutedTensorMapV1* maps;
};

struct SglangOpsDeepSeekV41V1 {
    uint32_t struct_size;
    int32_t (*linear)(const SglangDeepSeekV41ContextV1* context, const void* input,
                      SglangDeepSeekV41MatrixV1 weight, void* output, int32_t rows,
                      uint8_t input_type, uint8_t output_type, void* stream);
    int32_t (*linear_bf16)(const SglangDeepSeekV41ContextV1* context, const void* input,
                           SglangDeepSeekV41MatrixV1 weight, void* output, int32_t rows,
                           uint8_t output_type, void* stream);
    int32_t (*grouped_linear)(const SglangDeepSeekV41ContextV1* context, const void* input,
                              SglangDeepSeekV41MatrixV1 weight, void* output, int32_t rows,
                              int32_t groups, void* stream);
    int32_t (*grouped_linear_compact)(const SglangDeepSeekV41ContextV1* context, const void* input,
                                      SglangDeepSeekV41MatrixV1 weight, void* output, int32_t rows,
                                      int32_t groups, void* stream);
    int32_t (*grouped_linear_mxfp8)(const SglangDeepSeekV41ContextV1* context, const uint8_t* input,
                                    const uint8_t* input_scales, SglangDeepSeekV41MatrixV1 weight,
                                    uint8_t* output, uint8_t* output_scales, int32_t rows,
                                    int32_t groups, void* stream);
    int32_t (*linear_mxfp8)(const SglangDeepSeekV41ContextV1* context, const uint8_t* input,
                            const uint8_t* input_scales, SglangDeepSeekV41MatrixV1 weight,
                            void* output, int32_t rows, void* stream);
    int32_t (*linear_prefill_mxfp8)(const SglangDeepSeekV41ContextV1* context, const void* input,
                                    SglangDeepSeekV41MatrixV1 weight, void* output, int32_t rows,
                                    uint8_t* packed, uint8_t* scales, void* stream);
    int32_t (*linear_prefill_mxfp8_wide)(const SglangDeepSeekV41ContextV1* context,
                                         const void* input, SglangDeepSeekV41MatrixV1 weight,
                                         void* output, int32_t rows, uint8_t* packed,
                                         uint8_t* scales, void* stream);
    int32_t (*linear_pair_mxfp8)(const SglangDeepSeekV41ContextV1* context, const void* input,
                                 SglangDeepSeekV41Bf16ProjectionV1 first,
                                 SglangDeepSeekV41Bf16ProjectionV1 second, int32_t rows,
                                 uint8_t* packed, uint8_t* scales, void* stream);
    int32_t (*linear_experts)(const SglangDeepSeekV41ContextV1* context, const void* input,
                              const SglangDeepSeekV41MatrixV1* weights, void* output,
                              const SglangDeepSeekV41ExpertTileV1* jobs, int32_t job_count,
                              int32_t columns, uint8_t tensor, void* stream);
    int32_t (*linear_expert_mxfp8)(const SglangDeepSeekV41ContextV1* context,
                                   SglangDeepSeekV41ExpertFp8InputV1 input,
                                   SglangDeepSeekV41MatrixV1 weight,
                                   const SglangDeepSeekV41MatrixV1* weights, void* output,
                                   SglangDeepSeekV41ExpertFp8JobsV1 jobs, void* stream);
    int32_t (*embedding)(const SglangDeepSeekV41ContextV1* context, const void* table,
                         int32_t vocabulary, int32_t width, const int32_t* tokens, void* output,
                         int32_t rows, void* stream);
    int32_t (*rms_norm)(const SglangDeepSeekV41ContextV1* context, const void* input,
                        const void* weight, void* output, int32_t rows, int32_t width,
                        float epsilon, void* stream);
    int32_t (*rms_norm_fp32)(const SglangDeepSeekV41ContextV1* context, const float* input,
                             const void* weight, void* output, int32_t rows, int32_t width,
                             float epsilon, void* stream);
    int32_t (*rope)(const SglangDeepSeekV41ContextV1* context, void* input,
                    const float* frequencies, const int32_t* positions, int32_t rows, int32_t heads,
                    int32_t width, int32_t rotary_width, uint8_t inverse, void* stream);
    int32_t (*quantize_mxfp8)(const SglangDeepSeekV41ContextV1* context, void* input, int32_t rows,
                              int32_t width, void* stream);
    int32_t (*add)(const SglangDeepSeekV41ContextV1* context, void* destination, const void* source,
                   int64_t elements, void* stream);
    int32_t (*gather_rows)(const SglangDeepSeekV41ContextV1* context, const void* input,
                           const int32_t* indices, void* output, int32_t rows, int32_t width,
                           void* stream);
    int32_t (*pack)(const SglangDeepSeekV41ContextV1* context, const void* input,
                    const int64_t* slots, uint8_t* output, int32_t rows, uint8_t format,
                    void* stream);
    int32_t (*pack_global_nvfp4)(const SglangDeepSeekV41ContextV1* context, const void* normalized,
                                 const float* frequencies, const int32_t* positions,
                                 const int64_t* slots, uint8_t* output, int32_t rows, void* stream);
    int32_t (*commit_swa)(const SglangDeepSeekV41ContextV1* context, const uint8_t* chunk,
                          const int32_t* chunk_rows, const int64_t* ring_slots, uint8_t* ring,
                          int32_t rows, void* stream);
    int32_t (*copy_cache_rows)(const SglangDeepSeekV41ContextV1* context, const void* source,
                               const int32_t* source_rows, const int64_t* destination_rows,
                               void* destination, int32_t rows, int32_t row_bytes, void* stream);
    int32_t (*compress_pairs)(const SglangDeepSeekV41ContextV1* context, const float* projected,
                              const float* gates, const float* saved, const float* saved_gates,
                              const SglangDeepSeekV41PairEmissionV1* emissions, const void* norm,
                              void* latent, int32_t rows, float epsilon, void* stream);
    int32_t (*sparse_attention)(const SglangDeepSeekV41ContextV1* context, const void* query,
                                const float* sink, const SglangDeepSeekV41QuerySpanV1* spans,
                                SglangDeepSeekV41CacheViewV1 cache, const int32_t* selected,
                                void* output, int32_t rows, int32_t heads, int32_t top_k,
                                float scale, void* stream);
    size_t (*sparse_attention_workspace)(const SglangDeepSeekV41ContextV1* context, int32_t rows,
                                         int32_t top_k);
    int32_t (*sparse_attention_mxfp8)(const SglangDeepSeekV41ContextV1* context, const void* query,
                                      const float* sink, const SglangDeepSeekV41QuerySpanV1* spans,
                                      const int32_t* selected, const float* rotary,
                                      SglangDeepSeekV41SparseAttentionOutputV1 output,
                                      SglangDeepSeekV41SparseAttentionPlanV1 plan, void* workspace,
                                      void* stream);
    int32_t (*attention_rotary_rows)(const SglangDeepSeekV41ContextV1* context,
                                     const int32_t* positions, const float* inv_freq, float* rotary,
                                     int32_t rows, void* stream);
    size_t (*index_selection_scratch_bytes)(const SglangDeepSeekV41ContextV1* context,
                                            int32_t max_rows, int32_t max_score_elements);
    int32_t (*index_select)(const SglangDeepSeekV41ContextV1* context, const uint8_t* queries,
                            const void* weights, SglangDeepSeekV41IndexPlanV1 plan,
                            float weight_scale, void* stream);
    size_t (*index_workspace)(const SglangDeepSeekV41ContextV1* context, int32_t rows,
                              int32_t max_visible, uint8_t restricted);
    int32_t (*index_select_bounded)(const SglangDeepSeekV41ContextV1* context,
                                    const uint8_t* queries, const void* weights,
                                    SglangDeepSeekV41IndexPlanV1 plan, float weight_scale,
                                    void* workspace, void* stream);
    int32_t (*mhc_expand)(const SglangDeepSeekV41ContextV1* context, const void* input,
                          void* residual, float* initial_pre, int32_t rows, int32_t width,
                          void* stream);
    int32_t (*mhc_mix)(const SglangDeepSeekV41ContextV1* context, const void* residual,
                       const float* projection, const float* scale, const float* base,
                       float* coefficients, int32_t rows, int32_t width, float norm_epsilon,
                       float mix_epsilon, int32_t iterations, void* stream, int32_t precision);
    int32_t (*mhc_pre)(const SglangDeepSeekV41ContextV1* context, const void* residual,
                       const float* coefficients, void* output, int32_t rows, int32_t width,
                       void* stream);
    int32_t (*mhc_post)(const SglangDeepSeekV41ContextV1* context, const void* input,
                        const void* residual, const float* coefficients, void* output, int32_t rows,
                        int32_t width, void* stream);
    int32_t (*mhc_post_standalone)(const SglangDeepSeekV41ContextV1* context, const void* input,
                                   const void* residual, const float* coefficients, void* output,
                                   int32_t rows, int32_t width, void* stream);
    int32_t (*mhc_mean)(const SglangDeepSeekV41ContextV1* context, const void* residual,
                        void* output, int32_t rows, int32_t width, int32_t output_stride,
                        void* stream);
    int32_t (*route)(const SglangDeepSeekV41ContextV1* context, const float* logits,
                     const float* bias, int32_t* expert_ids, float* weights, int32_t rows,
                     int32_t experts, int32_t top_k, float temperature, float route_scale,
                     void* stream);
    int32_t (*swiglu)(const SglangDeepSeekV41ContextV1* context, const void* gate, const void* up,
                      const float* weights, void* output, int32_t rows, int32_t width, float limit,
                      void* stream);
    int32_t (*dspark_tokens)(const SglangDeepSeekV41ContextV1* context, const int32_t* anchors,
                             int32_t noise_token, int32_t* output, int32_t rows, int32_t block_size,
                             void* stream);
    void (*reserved_markov)(const SglangDeepSeekV41ContextV1*);
    int32_t (*linear_expert_mxfp8_bounded)(const SglangDeepSeekV41ContextV1* context,
                                           SglangDeepSeekV41ExpertFp8InputV1 input,
                                           const SglangDeepSeekV41MatrixV1* weights, void* output,
                                           SglangDeepSeekV41ExpertFp8JobsV1 jobs,
                                           const int32_t* active_jobs, void* stream);
    int32_t (*encode_routed_mxfp4_map)(const SglangDeepSeekV41ContextV1* context,
                                       SglangDeepSeekV41MatrixV1 weight,
                                       SglangDeepSeekV41RoutedTensorMapV1* map);
    int32_t (*linear_expert_mxfp8_tma)(const SglangDeepSeekV41ContextV1* context,
                                       SglangDeepSeekV41ExpertFp8InputV1 input,
                                       SglangDeepSeekV41RoutedExpertBankV1 bank, void* output,
                                       SglangDeepSeekV41ExpertFp8JobsV1 jobs,
                                       const int32_t* active_jobs, void* stream);
    int32_t (*wide_sparse_prefill_initialize)(const SglangDeepSeekV41ContextV1* context);
    int32_t (*wide_sparse_prefill)(const SglangDeepSeekV41ContextV1* context, const void* query,
                                   const float* sink, const SglangDeepSeekV41QuerySpanV1* spans,
                                   const int32_t* selected, const float* rotary,
                                   SglangDeepSeekV41SparseAttentionOutputV1 output,
                                   SglangDeepSeekV41SparseAttentionPlanV1 plan,
                                   int32_t physical_pages, void* stream);
    int32_t (*gather_sparse_prefill)(const SglangDeepSeekV41ContextV1* context,
                                     SglangDeepSeekV41PrefillCacheV1 cache, void* kv, void* stream);
    int32_t (*fused_sparse_prefill)(const SglangDeepSeekV41ContextV1* context,
                                    SglangDeepSeekV41PrefillBatchV1 batch, void* stream);
    int32_t (*fused_sparse_prefill_shared_kv_limit)(const SglangDeepSeekV41ContextV1* context);
    size_t (*fast_sparse_prefill_workspace)(const SglangDeepSeekV41ContextV1* context,
                                            int32_t rows);
    int32_t (*fast_sparse_prefill)(const SglangDeepSeekV41ContextV1* context,
                                   SglangDeepSeekV41PrefillBatchV1 batch, void* workspace,
                                   void* stream);
    uint64_t (*retained_sparse_workspace)(const SglangDeepSeekV41ContextV1* context, int32_t rows);
    int32_t (*retained_sparse_attention)(const SglangDeepSeekV41ContextV1* context,
                                         SglangDeepSeekV41RetainedBatchV1 batch, void* stream);
    int32_t (*dspark_output_mxfp8)(const SglangDeepSeekV41ContextV1* context, const void* input,
                                   SglangDeepSeekV41MatrixV1 weight, void* output, int32_t rows,
                                   void* scratch, size_t scratch_bytes, void* stream);
    size_t (*compact_sparse_prefill_workspace)(const SglangDeepSeekV41ContextV1* context,
                                               int32_t rows);
    int32_t (*compact_sparse_prefill)(const SglangDeepSeekV41ContextV1* context,
                                      SglangDeepSeekV41PrefillBatchV1 batch,
                                      SglangDeepSeekV41PrefillCacheV1 cache, void* workspace,
                                      void* stream);
};

#endif
