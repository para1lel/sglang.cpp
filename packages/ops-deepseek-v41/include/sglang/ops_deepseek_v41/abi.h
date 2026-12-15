#ifndef SGLANG_OPS_DEEPSEEK_V41_ABI_H
#define SGLANG_OPS_DEEPSEEK_V41_ABI_H
#include "sglang/core/plugin_api.h"
#include <cuda_runtime_api.h>
#include <stddef.h>
#include <stdint.h>
#define SGLANG_OPS_DEEPSEEK_V41_CAPABILITY "sglang.ops.deepseek_v41"
#define SGLANG_OPS_DEEPSEEK_V41_VERSION "1.0.0"
#define SGLANG_OPS_DEEPSEEK_V41_ABI_V4 UINT32_C(4)
#define SGLANG_OPS_DEEPSEEK_V41_ABI_V5 UINT32_C(5)
#define SGLANG_OPS_DEEPSEEK_V41_ABI_V6 UINT32_C(6)
#ifdef __cplusplus
    #define SGLANG_OPS_DS_VOID
#else
    #define SGLANG_OPS_DS_VOID void
typedef struct SglangOpsDeepSeekGemmCacheV1 SglangOpsDeepSeekGemmCacheV1;
typedef struct SglangOpsDeepSeekMatrixV1 SglangOpsDeepSeekMatrixV1;
typedef struct SglangOpsDeepSeekQuerySpanV1 SglangOpsDeepSeekQuerySpanV1;
typedef struct SglangOpsDeepSeekCacheViewV1 SglangOpsDeepSeekCacheViewV1;
typedef struct SglangOpsDeepSeekSparseAttentionPlanV1 SglangOpsDeepSeekSparseAttentionPlanV1;
typedef struct SglangOpsDeepSeekSparseAttentionOutputV1 SglangOpsDeepSeekSparseAttentionOutputV1;
typedef struct SglangOpsDeepSeekRetainedBatchV1 SglangOpsDeepSeekRetainedBatchV1;
typedef struct SglangOpsDeepSeekPrefillCacheV1 SglangOpsDeepSeekPrefillCacheV1;
typedef struct SglangOpsDeepSeekPrefillBatchV1 SglangOpsDeepSeekPrefillBatchV1;
typedef struct SglangOpsDeepSeekPairEmissionV1 SglangOpsDeepSeekPairEmissionV1;
typedef struct SglangOpsDeepSeekIndexPlanV1 SglangOpsDeepSeekIndexPlanV1;
typedef struct SglangOpsDeepSeekBf16ProjectionV1 SglangOpsDeepSeekBf16ProjectionV1;
typedef struct SglangOpsDeepSeekWideProjV1 SglangOpsDeepSeekWideProjV1;
typedef struct SglangOpsDeepSeekMhcShiftedV1 SglangOpsDeepSeekMhcShiftedV1;
typedef struct SglangOpsDeepSeekMhcFp8OutV1 SglangOpsDeepSeekMhcFp8OutV1;
typedef struct SglangOpsDeepSeekArPeersV1 SglangOpsDeepSeekArPeersV1;
typedef struct SglangOpsDeepSeekOrdinarySampleV1 SglangOpsDeepSeekOrdinarySampleV1;
typedef struct SglangOpsDeepSeekOrdinarySamplingV1 SglangOpsDeepSeekOrdinarySamplingV1;
typedef struct SglangOpsDeepSeekEngramHashColumnV1 SglangOpsDeepSeekEngramHashColumnV1;
typedef struct SglangOpsDeepSeekEngramHashLayoutV1 SglangOpsDeepSeekEngramHashLayoutV1;
typedef struct SglangOpsDeepSeekEngramPackedRowV1 SglangOpsDeepSeekEngramPackedRowV1;
typedef struct SglangOpsDeepSeekEngramOffsetsV1 SglangOpsDeepSeekEngramOffsetsV1;
typedef struct SglangOpsDeepSeekEngramRoutesV1 SglangOpsDeepSeekEngramRoutesV1;
typedef struct SglangOpsDeepSeekEngramPeerTablesV1 SglangOpsDeepSeekEngramPeerTablesV1;
typedef struct SglangOpsDeepSeekEngramHostTableV1 SglangOpsDeepSeekEngramHostTableV1;
typedef struct SglangOpsDeepSeekSlotMetaV1 SglangOpsDeepSeekSlotMetaV1;
typedef struct SglangOpsDeepSeekRankArenaV1 SglangOpsDeepSeekRankArenaV1;
typedef struct SglangOpsDeepSeekPeerTableV1 SglangOpsDeepSeekPeerTableV1;
typedef struct SglangOpsDeepSeekRoutedGemmOpV1 SglangOpsDeepSeekRoutedGemmOpV1;
typedef struct SglangOpsDeepSeekSharedGemmOpV1 SglangOpsDeepSeekSharedGemmOpV1;
typedef struct SglangOpsDeepSeekRoutedWorkspaceSpecV1 SglangOpsDeepSeekRoutedWorkspaceSpecV1;
typedef struct SglangOpsDeepSeekStageSliceV1 SglangOpsDeepSeekStageSliceV1;
typedef struct SglangOpsDeepSeekBarrierSpecV1 SglangOpsDeepSeekBarrierSpecV1;
typedef struct SglangOpsDeepSeekDispatchConfigV1 SglangOpsDeepSeekDispatchConfigV1;
typedef struct SglangOpsDeepSeekScatterConfigV1 SglangOpsDeepSeekScatterConfigV1;
typedef struct SglangOpsDeepSeekCombineConfigV1 SglangOpsDeepSeekCombineConfigV1;
typedef struct SglangOpsDeepSeekGateLaunchV1 SglangOpsDeepSeekGateLaunchV1;
typedef struct SglangOpsDeepSeekDraftRandomV1 SglangOpsDeepSeekDraftRandomV1;
typedef struct SglangOpsDeepSeekDraftCommitV1 SglangOpsDeepSeekDraftCommitV1;
typedef struct SglangOpsDeepSeekDraftDrawsV1 SglangOpsDeepSeekDraftDrawsV1;
typedef struct SglangOpsDeepSeekDraftMarkovWeightsV1 SglangOpsDeepSeekDraftMarkovWeightsV1;
typedef struct SglangOpsDeepSeekDraftSamplingBatchV1 SglangOpsDeepSeekDraftSamplingBatchV1;
typedef struct SglangOpsDeepSeekDraftContextV1 SglangOpsDeepSeekDraftContextV1;
typedef struct SglangOpsDeepSeekDraftContextEntryV1 SglangOpsDeepSeekDraftContextEntryV1;
typedef struct SglangOpsDeepSeekDraftContextBatchV1 SglangOpsDeepSeekDraftContextBatchV1;
typedef struct SglangOpsDeepSeekDraftVerificationV1 SglangOpsDeepSeekDraftVerificationV1;
typedef struct SglangOpsDeepSeekDraftVerificationResultV1
    SglangOpsDeepSeekDraftVerificationResultV1;
typedef struct SglangOpsDeepSeekVerificationDrawsV1 SglangOpsDeepSeekVerificationDrawsV1;
typedef struct SglangOpsDeepSeekVerificationRowV1 SglangOpsDeepSeekVerificationRowV1;
typedef struct SglangOpsDeepSeekVerificationGeometryV1 SglangOpsDeepSeekVerificationGeometryV1;
typedef struct SglangOpsDeepSeekDeviceVerificationV1 SglangOpsDeepSeekDeviceVerificationV1;
typedef struct SglangOpsDeepSeekDraftHandoffV1 SglangOpsDeepSeekDraftHandoffV1;
typedef struct SglangOpsDeepSeekVisionBoundsV1 SglangOpsDeepSeekVisionBoundsV1;
typedef struct SglangOpsDeepSeekVocabShardsV1 SglangOpsDeepSeekVocabShardsV1;
typedef struct SglangOpsDeepSeekLinearV1 SglangOpsDeepSeekLinearV1;
typedef struct SglangOpsDeepSeekElementwiseV1 SglangOpsDeepSeekElementwiseV1;
typedef struct SglangOpsDeepSeekAttentionV1 SglangOpsDeepSeekAttentionV1;
typedef struct SglangOpsDeepSeekMhcV1 SglangOpsDeepSeekMhcV1;
typedef struct SglangOpsDeepSeekSamplingEngramV1 SglangOpsDeepSeekSamplingEngramV1;
typedef struct SglangOpsDeepSeekMegaMoeV1 SglangOpsDeepSeekMegaMoeV1;
typedef struct SglangOpsDeepSeekDsparkV1 SglangOpsDeepSeekDsparkV1;
typedef struct SglangOpsDeepSeekVisionV1 SglangOpsDeepSeekVisionV1;
typedef struct SglangOpsDeepSeekKvPageIds SglangOpsDeepSeekKvPageIds;
typedef struct SglangOpsDeepSeekKvGatherV1 SglangOpsDeepSeekKvGatherV1;
typedef struct SglangOpsDeepSeekKvScatterV1 SglangOpsDeepSeekKvScatterV1;
typedef struct SglangOpsDeepSeekV41V1 SglangOpsDeepSeekV41V1;
#endif
#define SGLANG_OPS_DEEPSEEK_DEP_RANKS INT32_C(8)
#define SGLANG_OPS_DEEPSEEK_ENGRAM_LOOKBACKS INT32_C(4)
#define SGLANG_OPS_DEEPSEEK_ENGRAM_COLUMNS INT32_C(24)
#define SGLANG_OPS_DEEPSEEK_ENGRAM_ROW_U64 INT32_C(32)
#define SGLANG_OPS_DEEPSEEK_DRAFT_BLOCK_SIZE INT32_C(5)
#define SGLANG_OPS_DEEPSEEK_DRAFT_CTX_MAX_LANES INT32_C(64)
#define SGLANG_OPS_DEEPSEEK_KV_OWNERS INT32_C(4)
#define SGLANG_OPS_DEEPSEEK_KV_MAX_PAGES UINT32_C(64)
#define SGLANG_OPS_DEEPSEEK_KV_PAGE_BYTES UINT32_C(227840)
#define SGLANG_OPS_DEEPSEEK_UNIQUE_TOK_BYTES UINT32_C(36)
struct SglangOpsDeepSeekGemmCacheV1;
struct SglangOpsDeepSeekMatrixV1 {
    const void* data;
    const uint8_t* scales;
    int32_t rows;
    int32_t cols;
    uint8_t format;
};
struct SglangOpsDeepSeekQuerySpanV1 {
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
struct SglangOpsDeepSeekCacheViewV1 {
    const uint8_t* swa_ring;
    const uint8_t* swa_chunk;
    const uint8_t* global;
    const int32_t* pages;
    int32_t page_rows;
};
struct SglangOpsDeepSeekSparseAttentionPlanV1 {
    SglangOpsDeepSeekCacheViewV1 cache;
    int32_t rows;
    int32_t top_k;
    int32_t heads;
    float scale;
};
struct SglangOpsDeepSeekSparseAttentionOutputV1 {
    uint8_t* values;
    uint8_t* scales;
};
struct SglangOpsDeepSeekRetainedBatchV1 {
    const void* query;
    const float* sink;
    const SglangOpsDeepSeekQuerySpanV1* spans;
    const int32_t* selected;
    const float* rotary;
    SglangOpsDeepSeekSparseAttentionOutputV1 output;
    SglangOpsDeepSeekSparseAttentionPlanV1 plan;
    int32_t physical_pages;
    void* workspace;
};
struct SglangOpsDeepSeekPrefillCacheV1 {
    SglangOpsDeepSeekCacheViewV1 source;
    SglangOpsDeepSeekQuerySpanV1 first;
    int32_t physical_pages;
    int32_t global_rows;
    int32_t window_end;
    int32_t page_table_rows;
    int32_t ring_rows;
    int32_t chunk_rows;
};
struct SglangOpsDeepSeekPrefillBatchV1 {
    const void* query;
    const float* sink;
    const SglangOpsDeepSeekQuerySpanV1* spans;
    const int32_t* selected;
    const float* rotary;
    void* kv;
    SglangOpsDeepSeekSparseAttentionOutputV1 output;
    int32_t rows;
    int32_t top_k;
    int32_t global_rows;
    int32_t window_first;
    int32_t kv_rows;
    SglangOpsDeepSeekCacheViewV1 source;
    int32_t physical_pages;
    int32_t heads;
    float scale;
};
struct SglangOpsDeepSeekPairEmissionV1 {
    int32_t left;
    int32_t right;
};
struct SglangOpsDeepSeekIndexPlanV1 {
    const uint8_t* keys;
    const int32_t* pages;
    const SglangOpsDeepSeekQuerySpanV1* spans;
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
struct SglangOpsDeepSeekBf16ProjectionV1 {
    SglangOpsDeepSeekMatrixV1 weight;
    void* output;
};
struct SglangOpsDeepSeekWideProjV1 {
    const uint8_t* in;
    const uint8_t* sc;
    SglangOpsDeepSeekMatrixV1 w;
    void* out;
    int32_t rows;
    int32_t groups;
    int32_t sms;
    int32_t device;
};
struct SglangOpsDeepSeekMhcShiftedV1 {
    const float* scale;
    const float* base;
    const void* norm;
    const void* packed;
    const void* residual;
    const float* previous;
    float* current;
    void* input;
    const void* branch_out;
    void* post_out;
    int32_t rows;
};
struct SglangOpsDeepSeekMhcFp8OutV1 {
    uint8_t* values;
    uint8_t* row_scales;
    uint8_t* swizzled_scales;
    const int32_t* req_rows;
};
struct SglangOpsDeepSeekArPeersV1 {
    uint64_t uc_ptrs[SGLANG_OPS_DEEPSEEK_DEP_RANKS];
    void* flags[SGLANG_OPS_DEEPSEEK_DEP_RANKS];
    int32_t num_ranks;
    int32_t rank;
    uint32_t buffer_size_bytes;
};
struct SglangOpsDeepSeekOrdinarySampleV1 {
    double uniform;
    int32_t score_offset;
    uint8_t greedy;
};
struct SglangOpsDeepSeekOrdinarySamplingV1 {
    const uint16_t* logits;
    const SglangOpsDeepSeekOrdinarySampleV1* inputs;
    int32_t* tokens;
    void* tiles;
    float* weights;
};
struct SglangOpsDeepSeekEngramHashColumnV1 {
    uint64_t reciprocal;
    uint32_t prime;
    uint32_t offset;
};
struct SglangOpsDeepSeekEngramHashLayoutV1 {
    uint64_t multipliers[SGLANG_OPS_DEEPSEEK_ENGRAM_LOOKBACKS];
    SglangOpsDeepSeekEngramHashColumnV1 columns[SGLANG_OPS_DEEPSEEK_ENGRAM_COLUMNS];
    uint32_t shard_end[SGLANG_OPS_DEEPSEEK_DEP_RANKS];
    int32_t num_shards;
};
struct SglangOpsDeepSeekEngramPackedRowV1 {
    uint64_t values[SGLANG_OPS_DEEPSEEK_ENGRAM_ROW_U64];
    uint64_t scales;
};
struct SglangOpsDeepSeekEngramOffsetsV1 {
    int32_t start[SGLANG_OPS_DEEPSEEK_DEP_RANKS];
};
struct SglangOpsDeepSeekEngramRoutesV1 {
    uint32_t* requests;
    uint32_t* rows;
    uint32_t* counts;
};
struct SglangOpsDeepSeekEngramPeerTablesV1 {
    const uint64_t* values[SGLANG_OPS_DEEPSEEK_DEP_RANKS];
    const uint64_t* scales[SGLANG_OPS_DEEPSEEK_DEP_RANKS];
};
struct SglangOpsDeepSeekEngramHostTableV1 {
    const void* packed_rows;
    uint32_t total_rows;
    uint32_t row_stride_bytes;
};
struct SglangOpsDeepSeekSlotMetaV1 {
#ifdef __cplusplus
    alignas(16) uint16_t src_rank;
#else
    _Alignas(16) uint16_t src_rank;
#endif
    uint16_t src_row;
    uint16_t src_k;
    uint16_t expert;
    uint32_t local_row;
    uint32_t sf_blk_off;
};
struct SglangOpsDeepSeekRankArenaV1 {
    uint8_t* peer_x_fp8;
    uint8_t* peer_x_sf;
    int32_t* peer_topk_idx;
    float* peer_topk_w;
    void* peer_combine_buf;
    uint64_t* barrier_flags;
    uint64_t* local_epoch;
    int32_t* req_rows;
    int32_t* staged_rows;
    uint8_t* shared_x_sf;
    void* shared_l1_out;
    uint8_t* shared_act_fp8;
    uint8_t* shared_act_sf;
    void* shared_l2_out;
    uint8_t* grouped_x_fp8;
    void* grouped_l1_out;
    void* grouped_l2_out;
    uint8_t* grouped_x_sf;
    size_t grouped_x_sf_bytes;
    uint8_t* grouped_act_fp8;
    uint8_t* grouped_act_sf;
    size_t grouped_act_sf_bytes;
    int32_t* tokens_per_expert;
    uint32_t* expert_sf_off;
    uint32_t* total_assigned;
    SglangOpsDeepSeekSlotMetaV1* slot_meta;
    const uint8_t** ptr_b_l1;
    const uint8_t** ptr_sfb_l1;
    void** ptr_d_l1;
    const uint8_t** ptr_b_l2;
    const uint8_t** ptr_sfb_l2;
    void** ptr_d_l2;
    void* cutlass_ws;
    size_t cutlass_ws_bytes;
    size_t total_bytes;
    void* unique_toks;
    uint32_t* total_unique;
};
struct SglangOpsDeepSeekPeerTableV1 {
    const uint8_t* x_fp8[SGLANG_OPS_DEEPSEEK_DEP_RANKS];
    const uint8_t* x_sf[SGLANG_OPS_DEEPSEEK_DEP_RANKS];
    const int32_t* topk_idx[SGLANG_OPS_DEEPSEEK_DEP_RANKS];
    const float* topk_w[SGLANG_OPS_DEEPSEEK_DEP_RANKS];
    void* combine_buf[SGLANG_OPS_DEEPSEEK_DEP_RANKS];
    uint64_t* barrier_flags[SGLANG_OPS_DEEPSEEK_DEP_RANKS];
    const int32_t* staged_rows[SGLANG_OPS_DEEPSEEK_DEP_RANKS];
    int32_t ep_ranks;
};
struct SglangOpsDeepSeekRoutedGemmOpV1 {
    int32_t m;
    int32_t max_n;
    int32_t k;
    int32_t experts;
    int32_t global_experts;
    int32_t top_k;
    int32_t device;
    int32_t sm_count;
    int32_t use_2sm;
    int32_t* tokens_per_expert;
    const uint8_t* weight;
    const uint8_t* weight_scales;
    const uint8_t** act_ptrs;
    const uint8_t** act_scale_ptrs;
    void** out_ptrs;
    void* workspace;
    size_t workspace_bytes;
};
struct SglangOpsDeepSeekSharedGemmOpV1 {
    int32_t rows;
    int32_t n;
    int32_t k;
    int32_t device;
    int32_t sm_count;
    const uint8_t* act;
    const uint8_t* act_scales;
    const uint8_t* weight;
    const uint8_t* weight_scales;
    void* output;
};
struct SglangOpsDeepSeekRoutedWorkspaceSpecV1 {
    int32_t max_experts;
    int32_t max_n;
    int32_t device;
    int32_t sm_count;
};
struct SglangOpsDeepSeekStageSliceV1 {
    int32_t rows;
    int32_t start;
    int32_t top_k;
    int32_t dynamic_rows;
    int32_t copy_routes;
};
struct SglangOpsDeepSeekBarrierSpecV1 {
    int32_t publish_req_rows;
    int32_t static_rows;
};
struct SglangOpsDeepSeekDispatchConfigV1 {
    int32_t self;
    int32_t local_experts;
    int32_t top_k;
    int32_t base_expert;
    int32_t routed_inter;
    int32_t local_only;
};
struct SglangOpsDeepSeekScatterConfigV1 {
    int32_t top_k;
    int32_t small_batch;
    int32_t dedup_ep_ranks;
    int32_t self;
};
struct SglangOpsDeepSeekCombineConfigV1 {
    int32_t out_offset;
    int32_t top_k;
    int32_t expert_begin;
    int32_t expert_end;
    int32_t dynamic_rows;
    int32_t dedup_ep_ranks;
};
struct SglangOpsDeepSeekGateLaunchV1 {
    const void* input;
    const void* router_data;
    const float* bias;
    const float* image_bias;
    const uint16_t* image_mask;
    float* scores;
    int32_t* ids;
    float* weights;
    int32_t rows;
    int32_t experts;
    int32_t splits;
};
struct SglangOpsDeepSeekDraftRandomV1 {
    uint64_t seed;
    uint64_t counter;
};
struct SglangOpsDeepSeekDraftCommitV1 {
    int32_t accepted;
    int32_t next_token;
};
struct SglangOpsDeepSeekDraftDrawsV1 {
    double temperature;
    double uniform[SGLANG_OPS_DEEPSEEK_DRAFT_BLOCK_SIZE];
};
struct SglangOpsDeepSeekDraftMarkovWeightsV1 {
    const void* embed;
    const void* head;
};
struct SglangOpsDeepSeekDraftSamplingBatchV1 {
    float* logits;
    const int32_t* anchors;
    const SglangOpsDeepSeekDraftDrawsV1* draws;
    int32_t* tokens;
    void* scratch;
    const int32_t* active;
    SglangOpsDeepSeekDraftMarkovWeightsV1 weights;
};
struct SglangOpsDeepSeekDraftContextV1 {
    const void* taps[3];
    int32_t lane;
    int32_t first;
    int32_t count;
};
struct SglangOpsDeepSeekDraftContextEntryV1 {
    const void* taps[3];
    int32_t lane;
    int32_t first;
    int32_t count;
    int32_t offset;
};
struct SglangOpsDeepSeekDraftContextBatchV1 {
    SglangOpsDeepSeekDraftContextEntryV1 items[SGLANG_OPS_DEEPSEEK_DRAFT_CTX_MAX_LANES];
    int32_t lanes;
    int32_t total_rows;
};
struct SglangOpsDeepSeekDraftVerificationV1 {
    int32_t proposal_row;
    int32_t score_offset;
};
struct SglangOpsDeepSeekDraftVerificationResultV1 {
    SglangOpsDeepSeekDraftCommitV1 commit;
    SglangOpsDeepSeekDraftRandomV1 random;
};
struct SglangOpsDeepSeekVerificationDrawsV1 {
    SglangOpsDeepSeekDraftVerificationV1 item;
    double uniform[SGLANG_OPS_DEEPSEEK_DRAFT_BLOCK_SIZE + 1];
    SglangOpsDeepSeekDraftRandomV1 random;
    uint8_t greedy;
};
struct SglangOpsDeepSeekVerificationRowV1 {
    double target_mass;
    double proposal_inverse_mass;
    double prefix;
    uint8_t accepted;
    int32_t greedy_token;
};
struct SglangOpsDeepSeekVerificationGeometryV1 {
    float* target_logits;
    int32_t proposal_count;
    int32_t active;
};
struct SglangOpsDeepSeekDeviceVerificationV1 {
    float* target_logits;
    const float* proposal_weights;
    const int32_t* tokens;
    const SglangOpsDeepSeekVerificationDrawsV1* items;
    SglangOpsDeepSeekVerificationRowV1* rows;
    SglangOpsDeepSeekDraftVerificationResultV1* results;
    int32_t proposal_count;
    const SglangOpsDeepSeekVerificationGeometryV1* geometry;
};
struct SglangOpsDeepSeekDraftHandoffV1 {
    const int32_t* anchors4;
    const int32_t* draft_tokens;
    void* dst_tok_hist[SGLANG_OPS_DEEPSEEK_DEP_RANKS];
    size_t hist_off;
    int32_t lanes;
    int32_t padded_rows;
    int32_t num_dsts;
};
struct SglangOpsDeepSeekVisionBoundsV1 {
    const void* start;
    const void* nl;
    const void* end;
};
struct SglangOpsDeepSeekVocabShardsV1 {
    const void* ptr[SGLANG_OPS_DEEPSEEK_DEP_RANKS];
    int32_t num_shards;
};
struct SglangOpsDeepSeekKvPageIds {
    uint32_t ids[SGLANG_OPS_DEEPSEEK_KV_MAX_PAGES];
};
struct SglangOpsDeepSeekKvGatherV1 {
    const void* global_ptrs[SGLANG_OPS_DEEPSEEK_KV_OWNERS];
    const void* key_ptrs[SGLANG_OPS_DEEPSEEK_KV_OWNERS];
    SglangOpsDeepSeekKvPageIds page_ids;
    void* flat_buf;
    uint32_t num_pages;
    uint32_t page_capacity;
};
struct SglangOpsDeepSeekKvScatterV1 {
    void* global_ptrs[SGLANG_OPS_DEEPSEEK_KV_OWNERS];
    void* key_ptrs[SGLANG_OPS_DEEPSEEK_KV_OWNERS];
    SglangOpsDeepSeekKvPageIds page_ids;
    const void* flat_buf;
    uint32_t num_pages;
    uint32_t page_capacity;
};
struct SglangOpsDeepSeekLinearV1 {
    cudaError_t (*linear)(const void* in, SglangOpsDeepSeekMatrixV1 w, void* out, int32_t n,
                          uint8_t in_t, uint8_t out_t, cudaStream_t s);
    cudaError_t (*linear_bf16)(const void* in, SglangOpsDeepSeekMatrixV1 w, void* out, int32_t n,
                               uint8_t out_t, cudaStream_t s);
    cudaError_t (*grouped_linear_mxfp8)(const uint8_t* in, const uint8_t* in_sc,
                                        SglangOpsDeepSeekMatrixV1 w, uint8_t* out, uint8_t* out_sc,
                                        int32_t n, int32_t g, cudaStream_t s);
    cudaError_t (*linear_mxfp8)(const uint8_t* in, const uint8_t* in_sc,
                                SglangOpsDeepSeekMatrixV1 w, void* out, int32_t n, cudaStream_t s);
    cudaError_t (*quantize_prefill_mxfp8)(const void* in, uint8_t* pk, uint8_t* sc, int64_t vals,
                                          cudaStream_t s);
    cudaError_t (*linear_prefill_mxfp8)(const void* in, SglangOpsDeepSeekMatrixV1 w, void* out,
                                        int32_t n, uint8_t* pk, uint8_t* sc, cudaStream_t s,
                                        int32_t g, int32_t max_rows);
    cudaError_t (*linear_pair_mxfp8)(const void* in, SglangOpsDeepSeekBf16ProjectionV1 f,
                                     SglangOpsDeepSeekBf16ProjectionV1 g, int32_t n, uint8_t* pk,
                                     uint8_t* sc, cudaStream_t s);
    cudaError_t (*dspark_output_mxfp8)(const void* in, SglangOpsDeepSeekMatrixV1 w, void* out,
                                       int32_t n, void* ws, size_t bytes, cudaStream_t s);
    cudaError_t (*wide_swizzle_scales)(const uint8_t* in, uint8_t* out, int32_t rows, int32_t cols,
                                       int32_t groups, int32_t weight, cudaStream_t s);
    cudaError_t (*wide_pack_bf16)(const void* in, uint8_t* out, uint8_t* sc, int32_t rows,
                                  int32_t cols, cudaStream_t s);
    int32_t (*wide_gemm)(const SglangOpsDeepSeekWideProjV1* op, int32_t use_1sm, cudaStream_t s,
                         SglangErrorV1* err);
};
struct SglangOpsDeepSeekElementwiseV1 {
    cudaError_t (*embedding)(const void* t, int32_t v, int32_t w, const int32_t* tok, void* out,
                             int32_t n, cudaStream_t s);
    cudaError_t (*rms_norm)(const void* in, const void* wt, void* out, int32_t n, int32_t w,
                            float eps, cudaStream_t s);
    cudaError_t (*rms_norm_fp32)(const float* in, const void* wt, void* out, int32_t n, int32_t w,
                                 float eps, cudaStream_t s);
    cudaError_t (*rope)(void* in, const float* fq, const int32_t* pos, int32_t r, int32_t h,
                        int32_t w, int32_t rw, int32_t inv, cudaStream_t s);
    cudaError_t (*gather_rows)(const void* in, const int32_t* idx, void* out, int32_t n, int32_t w,
                               cudaStream_t s);
    cudaError_t (*dspark_tokens)(const int32_t* a, int32_t noise, int32_t* out, int32_t r,
                                 int32_t bs, cudaStream_t s);
    cudaError_t (*pack)(const void* in, const int64_t* sl, uint8_t* out, int32_t n, uint8_t fmt,
                        cudaStream_t s);
    cudaError_t (*pack_global_nvfp4)(const void* in, const float* fq, const int32_t* pos,
                                     const int64_t* sl, uint8_t* out, int32_t n, cudaStream_t s);
    cudaError_t (*copy_cache_rows)(const void* src, const int32_t* sr, const int64_t* dr, void* dst,
                                   int32_t n, int32_t rb, cudaStream_t s);
    cudaError_t (*copy_cache_rows_layers)(const void* src, const int32_t* sr, const int64_t* dr,
                                          void* dst, int32_t n, int32_t rb, int32_t layers,
                                          int64_t src_layer_bytes, int64_t dst_layer_bytes,
                                          cudaStream_t s);
    cudaError_t (*compress_pairs)(const float* p, const float* g, const float* sv, const float* svg,
                                  const SglangOpsDeepSeekPairEmissionV1* e, const void* nm,
                                  void* lat, int32_t n, float eps, cudaStream_t s);
    cudaError_t (*attention_rotary_rows)(const int32_t* p, const float* f, float* rot, int32_t n,
                                         cudaStream_t s);
    cudaError_t (*gather_vocab_shards)(SglangOpsDeepSeekVocabShardsV1 shards, void* out,
                                       int32_t rows, int32_t shard_bytes, cudaStream_t s);
};
struct SglangOpsDeepSeekAttentionV1 {
    uint64_t (*retained_sparse_workspace)(int32_t n);
    cudaError_t (*retained_sparse_attention)(SglangOpsDeepSeekRetainedBatchV1 b, cudaStream_t s);
    cudaError_t (*sparse_attention)(const void* q, const float* sk,
                                    const SglangOpsDeepSeekQuerySpanV1* sp,
                                    SglangOpsDeepSeekCacheViewV1 c, const int32_t* sel, void* out,
                                    int32_t n, int32_t h, int32_t k, float sc, cudaStream_t s);
    size_t (*sparse_attention_workspace)(int32_t n, int32_t k);
    cudaError_t (*sparse_attention_mxfp8)(const void* q, const float* sk,
                                          const SglangOpsDeepSeekQuerySpanV1* sp,
                                          const int32_t* sel, const float* rot,
                                          SglangOpsDeepSeekSparseAttentionOutputV1 out,
                                          SglangOpsDeepSeekSparseAttentionPlanV1 pl, void* ws,
                                          cudaStream_t s);
    int32_t (*fused_sparse_prefill_shared_kv_limit)(SGLANG_OPS_DS_VOID);
    cudaError_t (*gather_sparse_prefill)(SglangOpsDeepSeekPrefillCacheV1 c, void* kv,
                                         cudaStream_t s);
    size_t (*fast_sparse_prefill_workspace)(int32_t n);
    cudaError_t (*fast_sparse_prefill)(SglangOpsDeepSeekPrefillBatchV1 b, void* ws, cudaStream_t s);
    size_t (*compact_sparse_prefill_workspace)(int32_t n);
    cudaError_t (*compact_sparse_prefill)(SglangOpsDeepSeekPrefillBatchV1 b,
                                          SglangOpsDeepSeekPrefillCacheV1 c, void* ws,
                                          cudaStream_t s);
    size_t (*index_workspace)(int32_t r, int32_t max_visible, int32_t res);
    cudaError_t (*index_select_bounded)(const uint8_t* q, const void* w,
                                        SglangOpsDeepSeekIndexPlanV1 pl, float weight_scale,
                                        void* workspace, cudaStream_t s);
};
struct SglangOpsDeepSeekMhcV1 {
    cudaError_t (*mhc_expand)(const void* in, void* res, float* pre, int32_t n, int32_t w,
                              cudaStream_t s);
    cudaError_t (*mhc_mix)(const void* res, const float* pr, const float* sc, const float* bs,
                           float* c, int32_t n, int32_t w, float ne, float me, int32_t it,
                           cudaStream_t s, int32_t prec);
    cudaError_t (*mhc_pre)(const void* res, const float* c, void* out, int32_t n, int32_t w,
                           cudaStream_t s);
    cudaError_t (*mhc_pre_rms_norm)(const void* res, const float* c, const void* wt, void* out,
                                    int32_t n, int32_t w, float eps, cudaStream_t s);
    cudaError_t (*mhc_post)(const void* in, const void* res, const float* c, void* out, int32_t n,
                            int32_t w, cudaStream_t s, int32_t solo);
    cudaError_t (*mhc_mean)(const void* res, void* out, int32_t n, int32_t w, int32_t st,
                            cudaStream_t s);
    size_t (*mhc_tf32_scratch_bytes)(int32_t rows);
    cudaError_t (*mhc_mix_tf32)(const float* proj, const float* scale, const float* base,
                                const void* res, float* cur, float* dots, int32_t rows,
                                cudaStream_t s);
    size_t (*mhc_packed_proj_bytes)(SGLANG_OPS_DS_VOID);
    cudaError_t (*mhc_prepare_shifted)(int32_t dev);
    cudaError_t (*mhc_pack_proj)(const float* proj, void* packed, cudaStream_t s);
    int32_t (*mhc_shifted_supported)(int32_t rows);
    cudaError_t (*mhc_launch_shifted)(const SglangOpsDeepSeekMhcShiftedV1* req, int32_t with_post,
                                      cudaStream_t s);
    cudaError_t (*mhc_launch_shifted_fp8)(const SglangOpsDeepSeekMhcShiftedV1* req,
                                          const SglangOpsDeepSeekMhcFp8OutV1* fp8,
                                          int32_t with_post, cudaStream_t s);
    int32_t (*mhc_ar_shifted_supported)(int32_t rows);
    cudaError_t (*mhc_launch_ar_shifted)(const SglangOpsDeepSeekMhcShiftedV1* req,
                                         const SglangOpsDeepSeekArPeersV1* ar, cudaStream_t s);
};
struct SglangOpsDeepSeekSamplingEngramV1 {
    cudaError_t (*widen_target_scores)(const void* in, float* out, int32_t rows, cudaStream_t s);
    size_t (*ordinary_sampling_tile_bytes)(int32_t rows);
    cudaError_t (*sample_ordinary)(const SglangOpsDeepSeekOrdinarySamplingV1* b, int32_t rows,
                                   cudaStream_t s);
    cudaError_t (*engram_pack_requests)(const int32_t* h, const uint32_t* tm,
                                        SglangOpsDeepSeekEngramHashLayoutV1 l, int32_t n,
                                        int32_t rank, SglangOpsDeepSeekEngramRoutesV1 r,
                                        cudaStream_t s);
    cudaError_t (*engram_pack_responses)(const uint32_t* req, SglangOpsDeepSeekMatrixV1 sh,
                                         SglangOpsDeepSeekEngramPackedRowV1* res, int32_t n,
                                         cudaStream_t s);
    cudaError_t (*engram_unpack)(const uint32_t* r, int32_t stride,
                                 SglangOpsDeepSeekEngramOffsetsV1 offs,
                                 SglangOpsDeepSeekMatrixV1 sh,
                                 const SglangOpsDeepSeekEngramPackedRowV1* res, void* out,
                                 int32_t rows, cudaStream_t s);
    cudaError_t (*engram_gather_p2p)(const int32_t* h, const uint32_t* tm,
                                     SglangOpsDeepSeekEngramHashLayoutV1 l,
                                     SglangOpsDeepSeekEngramPeerTablesV1 peers, void* out,
                                     int32_t rows, cudaStream_t s);
    cudaError_t (*engram_gate)(void* res, const void* qw, const void* proj, const void* kw,
                               const uint16_t* imask, int32_t rows, cudaStream_t s);
    cudaError_t (*engram_gather_host)(const int32_t* h, const uint32_t* tm,
                                      SglangOpsDeepSeekEngramHashLayoutV1 l,
                                      SglangOpsDeepSeekEngramHostTableV1 table, void* out,
                                      int32_t rows, int32_t max_ctas, cudaStream_t s);
};
struct SglangOpsDeepSeekMegaMoeV1 {
    SglangOpsDeepSeekGemmCacheV1* (*create_gemm_cache)(SGLANG_OPS_DS_VOID);
    void (*destroy_gemm_cache)(SglangOpsDeepSeekGemmCacheV1* cache);
    size_t (*routed_gemm_workspace_bytes)(const SglangOpsDeepSeekRoutedWorkspaceSpecV1* spec);
    int32_t (*prepare_routed_grouped_gemm)(SglangOpsDeepSeekGemmCacheV1* cache,
                                           const SglangOpsDeepSeekRoutedGemmOpV1* op,
                                           SglangErrorV1* err);
    int32_t (*launch_routed_grouped_gemm)(SglangOpsDeepSeekGemmCacheV1* cache,
                                          const SglangOpsDeepSeekRoutedGemmOpV1* op, cudaStream_t s,
                                          SglangErrorV1* err);
    int32_t (*prepare_shared_dense_gemm)(SglangOpsDeepSeekGemmCacheV1* cache,
                                         const SglangOpsDeepSeekSharedGemmOpV1* op,
                                         SglangErrorV1* err);
    int32_t (*launch_shared_dense_gemm)(SglangOpsDeepSeekGemmCacheV1* cache,
                                        const SglangOpsDeepSeekSharedGemmOpV1* op, cudaStream_t s,
                                        SglangErrorV1* err);
    cudaError_t (*launch_pack_projection)(const uint8_t* in_v, const uint8_t* in_s, uint8_t* out_v,
                                          uint8_t* out_s, int32_t proj, int32_t shared,
                                          int32_t inter);
    cudaError_t (*launch_stage_quantize)(const void* input, const int32_t* ids,
                                         const float* weights,
                                         const SglangOpsDeepSeekRankArenaV1* arena,
                                         SglangOpsDeepSeekStageSliceV1 slice, cudaStream_t s);
    cudaError_t (*launch_p2p_barrier)(const SglangOpsDeepSeekPeerTableV1* peers, int32_t self,
                                      const SglangOpsDeepSeekRankArenaV1* arena,
                                      int32_t publish_req_rows, int32_t static_rows,
                                      cudaStream_t s);
    cudaError_t (*launch_barrier_plan_gather)(const SglangOpsDeepSeekPeerTableV1* peers,
                                              const SglangOpsDeepSeekRankArenaV1* arena,
                                              SglangOpsDeepSeekBarrierSpecV1 bar,
                                              SglangOpsDeepSeekDispatchConfigV1 cfg,
                                              int32_t small_batch, cudaStream_t s);
    cudaError_t (*launch_swiglu_requant_routed)(const SglangOpsDeepSeekRankArenaV1* arena,
                                                int32_t inter, int32_t small_batch, cudaStream_t s);
    cudaError_t (*launch_swiglu_requant_shared)(const SglangOpsDeepSeekRankArenaV1* arena,
                                                int32_t rows, int32_t inter, int32_t dynamic_rows,
                                                cudaStream_t s);
    cudaError_t (*launch_scatter_routed)(const SglangOpsDeepSeekPeerTableV1* peers,
                                         const SglangOpsDeepSeekRankArenaV1* arena,
                                         SglangOpsDeepSeekScatterConfigV1 cfg, cudaStream_t s);
    cudaError_t (*launch_combine_reduce)(const SglangOpsDeepSeekRankArenaV1* arena, void* out,
                                         int32_t rows, SglangOpsDeepSeekCombineConfigV1 cfg,
                                         cudaStream_t s);
    int32_t (*gate_split_count)(int32_t rows, int32_t is_target);
    cudaError_t (*gate_launch)(const SglangOpsDeepSeekGateLaunchV1* req, cudaStream_t s);
};
struct SglangOpsDeepSeekDsparkV1 {
    cudaError_t (*add_graph_switch_branch)(cudaGraph_t graph, const int32_t* active, int32_t target,
                                           cudaGraph_t* body_graph_out);
    cudaError_t (*draft_sample_bucket)(const SglangOpsDeepSeekDraftSamplingBatchV1* b,
                                       int32_t bucket, cudaStream_t s);
    cudaError_t (*draft_context_inputs)(const SglangOpsDeepSeekDraftContextV1* c, void* context,
                                        int32_t* pos, int64_t* sl, cudaStream_t s);
    cudaError_t (*draft_context_inputs_batch)(const SglangOpsDeepSeekDraftContextBatchV1* b,
                                              void* context, int32_t* pos, int64_t* sl,
                                              cudaStream_t s);
    cudaError_t (*draft_context_inputs_batch_dev)(const SglangOpsDeepSeekDraftContextBatchV1* b_dev,
                                                  int32_t bucket, void* context, int32_t* pos,
                                                  int64_t* sl, cudaStream_t s);
    cudaError_t (*draft_verify_device)(const SglangOpsDeepSeekDeviceVerificationV1* w,
                                       int32_t count, cudaStream_t s);
    cudaError_t (*draft_handoff_tokens)(const SglangOpsDeepSeekDraftHandoffV1* h, cudaStream_t s);
};
struct SglangOpsDeepSeekVisionV1 {
    cudaError_t (*cast_patches)(const float* in, void* out, int32_t n, cudaStream_t s);
    int32_t (*project)(const void* in, SglangOpsDeepSeekMatrixV1 w, const void* bias, void* out,
                       int32_t rows, cudaStream_t s, SglangErrorV1* err);
    cudaError_t (*rms_norm)(const void* in, const void* w, void* out, int32_t rows, cudaStream_t s);
    cudaError_t (*make_rotary)(void* coeff, int32_t height, int32_t width, int32_t n,
                               cudaStream_t s);
    cudaError_t (*rotate)(void* qkv, const void* coeff, int32_t n, cudaStream_t s);
    cudaError_t (*attend)(const void* qkv, void* out, int32_t rows, cudaStream_t s);
    cudaError_t (*add)(void* r, const void* b, int32_t n, cudaStream_t s);
    cudaError_t (*gate)(const void* gu, void* out, int32_t n, cudaStream_t s);
    cudaError_t (*merge)(const void* in, void* out, int32_t gh, int32_t gw, int32_t mh, int32_t mw,
                         int32_t n, cudaStream_t s);
    cudaError_t (*gelu)(void* in, int32_t n, cudaStream_t s);
    cudaError_t (*pack)(const void* in, SglangOpsDeepSeekVisionBoundsV1 bounds, int32_t mw,
                        void* out, int32_t n, cudaStream_t s);
};
struct SglangOpsDeepSeekV41V1 {
    uint32_t abi_version;
    uint32_t struct_size;
    SglangOpsDeepSeekLinearV1 linear;
    SglangOpsDeepSeekElementwiseV1 elementwise;
    SglangOpsDeepSeekAttentionV1 attention;
    SglangOpsDeepSeekMhcV1 mhc;
    SglangOpsDeepSeekSamplingEngramV1 sampling_engram;
    SglangOpsDeepSeekMegaMoeV1 megamoe;
    SglangOpsDeepSeekDsparkV1 dspark;
    SglangOpsDeepSeekVisionV1 vision;
    cudaError_t (*gather_kv_pages_256)(const SglangOpsDeepSeekKvGatherV1* req, cudaStream_t s);
    cudaError_t (*scatter_kv_pages_256)(const SglangOpsDeepSeekKvScatterV1* req, cudaStream_t s);
};
#undef SGLANG_OPS_DS_VOID
#endif
