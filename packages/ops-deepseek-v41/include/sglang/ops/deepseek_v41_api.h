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
#endif
struct SglangDeepSeekV41MatrixV1 {
    const void* data;
    const uint8_t* scales;
    int32_t rows, cols;
    SglangDeepSeekV41WeightFormatV1 format;
};
struct SglangDeepSeekV41QuerySpanV1 {
    int64_t swa_ring_base, swa_chunk_base;
    int32_t swa_ring_rows, swa_first, swa_end, swa_chunk_first, page_offset, global_visible,
        attention_phase;
};
struct SglangDeepSeekV41CacheViewV1 {
    const uint8_t *swa_ring, *swa_chunk, *global;
    const int32_t* pages;
    int32_t page_rows;
};
struct SglangDeepSeekV41SparseAttentionPlanV1 {
    SglangDeepSeekV41CacheViewV1 cache;
    int32_t rows, top_k;
    float scale;
};
struct SglangDeepSeekV41SparseAttentionOutputV1 {
    uint8_t *values, *scales;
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
    int32_t physical_pages, global_rows, window_end, page_table_rows, ring_rows, chunk_rows;
};
struct SglangDeepSeekV41PrefillBatchV1 {
    const void* query;
    const float* sink;
    const SglangDeepSeekV41QuerySpanV1* spans;
    const int32_t* selected;
    const float* rotary;
    void* kv;
    SglangDeepSeekV41SparseAttentionOutputV1 output;
    int32_t rows, top_k, global_rows, window_first, kv_rows;
    SglangDeepSeekV41CacheViewV1 source;
    int32_t physical_pages;
    float scale;
};
struct SglangDeepSeekV41PairEmissionV1 {
    int32_t left, right;
};
struct SglangDeepSeekV41IndexPlanV1 {
    const uint8_t* keys;
    const int32_t* pages;
    const SglangDeepSeekV41QuerySpanV1* spans;
    const int32_t* candidates;
    int32_t *candidate_output, *selected;
    float* scores;
    int32_t page_rows, rows, heads, top_k, candidate_count, score_stride;
    void* selection_scratch;
    uint8_t paged64_keys;
    int32_t physical_page_count, physical_map_offset, max_visible;
};
struct SglangDeepSeekV41Bf16ProjectionV1 {
    SglangDeepSeekV41MatrixV1 weight;
    void* output;
};
struct SglangOpsDeepSeekV41V1 {
    uint32_t struct_size;
};
#endif
