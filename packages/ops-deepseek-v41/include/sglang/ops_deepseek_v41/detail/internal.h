#pragma once
#include "sglang/ops_deepseek_v41/detail/ops.h"
namespace sglang::deepseek_v41 {
struct MegaPrefill {
    PrefillBatch b;
    const int32_t *indices, *lengths;
    int32_t top_k;
    cudaStream_t stream;
};
cudaError_t launch_mega_prefill(const MegaPrefill& launch) noexcept;
struct RetainedMla {
    RetainedBatch b;
    const void* win_rec;
    const int32_t *win_ids, *glob_ids;
    int32_t lane_count, lane_records;
    cudaStream_t stream;
};
cudaError_t launch_retained_mla(const RetainedMla& launch) noexcept;
inline constexpr int32_t fused_sparse_prefill_kv_limit = 393216;
inline constexpr int32_t fused_sparse_prefill_tile_limit = 256;
inline constexpr int32_t compact_sparse_prefill_tile_limit = 1024;
int32_t fused_sparse_prefill_shared_kv_limit();
cudaError_t gather_sparse_prefill(PrefillCache c, void* kv, cudaStream_t s);
size_t fast_sparse_prefill_workspace(int32_t n);
cudaError_t fast_sparse_prefill(PrefillBatch b, void* ws, cudaStream_t s);
size_t compact_sparse_prefill_workspace(int32_t n);
cudaError_t compact_sparse_prefill(PrefillBatch b, PrefillCache c, void* ws, cudaStream_t s);
namespace detail {
size_t restricted_index_workspace(int32_t r);
bool restricted_index_supported();
cudaError_t launch_restricted_index(const uint8_t* q, const void* w, IndexPlan p, cudaStream_t s);
bool paged_index_score_supported();
cudaError_t launch_paged_index_score(const uint8_t* q, const void* w, IndexPlan p,
                                     float weight_scale, cudaStream_t s);
cudaError_t launch_stream_select(IndexPlan p, bool blk, cudaStream_t s);
cudaError_t launch_bf16_skinny_mma(const void* in, Matrix w, void* out, int32_t n, Scalar out_t,
                                   cudaStream_t s);
void launch_mxfp4_score(const uint8_t* q, const void* w, IndexPlan p, float sc, cudaStream_t s);
struct MlaCombineArgs {
    const SglangDeepSeekV41QuerySpanV1* spans;
    const float *sink, *rotary, *part_o, *part_lse;
    uint8_t* output;
    uint32_t* scales;
    uint32_t num_splits;
};
struct MlaTmaSpec {
    const void* ptr;
    uint64_t rows;
    uint32_t width;
    uint32_t tile;
    bool bf16;
};
cudaError_t mla_split_buf(int dev, float*& po, float*& pl);
cudaError_t mla_encode_tma(void* dst, MlaTmaSpec spec);
cudaError_t launch_mla_combine(const MlaCombineArgs& args, int32_t rows, uint32_t heads,
                               cudaStream_t s);
}
}
