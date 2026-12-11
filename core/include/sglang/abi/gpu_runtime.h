#ifndef SGLANG_ABI_GPU_RUNTIME_H
#define SGLANG_ABI_GPU_RUNTIME_H
#include "sglang/core/plugin_api.h"
#define SGLANG_GPU_RUNTIME_CAPABILITY "sglang.runtime.gpu"
#define SGLANG_GPU_RUNTIME_VERSION "1.0.0"
#define SGLANG_GPU_ARENA_OPEN_START UINT32_C(0)
#define SGLANG_GPU_ARENA_OPEN_CURRENT UINT32_C(1)
#define SGLANG_GPU_ARENA_OPEN_ISOLATED UINT32_C(2)
#define SGLANG_GPU_ARENA_BUDGET_CHARGE INT32_C(0)
#define SGLANG_GPU_ARENA_BUDGET_COMMIT INT32_C(1)
#define SGLANG_GPU_ARENA_BUDGET_COMMIT_WORKSPACE INT32_C(2)
#define SGLANG_GPU_ALLOC_GENERAL UINT32_C(0)
#define SGLANG_GPU_ALLOC_CACHE UINT32_C(1)
#define SGLANG_GPU_ALLOC_LOAN UINT32_C(2)
#define SGLANG_GPU_RECLAIM_NORMAL UINT32_C(0)
#define SGLANG_GPU_RECLAIM_QUARANTINE UINT32_C(1)
#define SGLANG_GPU_LOAN_OP_SET_HOOKS INT32_C(0)
#define SGLANG_GPU_LOAN_OP_ALLOC INT32_C(1)
#define SGLANG_GPU_LOAN_OP_RELEASE INT32_C(2)
#define SGLANG_GPU_LOAN_OP_COPY_AND_WAIT INT32_C(3)
#define SGLANG_GPU_LOAN_OP_QUARANTINE INT32_C(4)
#define SGLANG_GPU_COMM_TP INT32_C(0)
#define SGLANG_GPU_COMM_DEP INT32_C(1)
#define SGLANG_GPU_AR_NONE UINT32_C(0)
#define SGLANG_GPU_AR_FORCE_NCCL UINT32_C(1)
#define SGLANG_GPU_COMM_ROUTE_NCCL INT32_C(0)
#define SGLANG_GPU_COMM_ROUTE_MNNVL_ONESHOT INT32_C(1)
#define SGLANG_GPU_COMM_ROUTE_MNNVL_TWOSHOT INT32_C(2)
#define SGLANG_GPU_COMM_DTYPE_BF16 INT32_C(0)
#define SGLANG_GPU_COMM_DTYPE_FP32 INT32_C(1)
#define SGLANG_GPU_COMM_DTYPE_INT32 INT32_C(2)
#define SGLANG_GPU_COMM_DTYPE_UINT8 INT32_C(3)
#define SGLANG_GPU_GRAPH_FLAG_GRAPH UINT32_C(1)
#define SGLANG_GPU_GRAPH_FLAG_FUSED UINT32_C(2)
#define SGLANG_GPU_GRAPH_FLAG_ONESHOT UINT32_C(4)
#define SGLANG_GPU_GRAPH_FLAG_TWOSHOT UINT32_C(8)
#define SGLANG_GPU_CTRL_QUIESCE_DEVICE INT32_C(0)
#define SGLANG_GPU_CTRL_QUIESCE_GROUP INT32_C(1)
#define SGLANG_GPU_CTRL_GRAPH_FLAGS INT32_C(2)
#define SGLANG_GPU_CTRL_RECORD_REPLAY INT32_C(3)
#define SGLANG_GPU_CTRL_FAIL_REPLAY INT32_C(4)
#define SGLANG_GPU_CTRL_COUNTERS_JSON INT32_C(5)
#define SGLANG_GPU_CTRL_MNNVL_HANDLES INT32_C(6)
#define SGLANG_GPU_DEP_MAX_RANKS INT32_C(4)
#define SGLANG_GPU_TP_MAX_RANKS INT32_C(4)
#define SGLANG_GPU_ARENA_ALIGNMENT UINT64_C(2097152)
struct CUstream_st;
struct SglangGpuArenaHandleV2;
struct SglangGpuCommGroupV2;
#ifndef __cplusplus
typedef struct CUstream_st* SglangGpuStreamV2;
typedef struct SglangGpuArenaHandleV2 SglangGpuArenaHandleV2;
typedef struct SglangGpuCommGroupV2 SglangGpuCommGroupV2;
typedef struct SglangGpuArenaStatsV2 SglangGpuArenaStatsV2;
typedef struct SglangGpuLoanHooksV2 SglangGpuLoanHooksV2;
typedef struct SglangGpuLoanCopyRankV2 SglangGpuLoanCopyRankV2;
typedef struct SglangGpuLoanRequestV2 SglangGpuLoanRequestV2;
typedef struct SglangGpuArenaV2 SglangGpuArenaV2;
typedef struct SglangGpuCaptureV2 SglangGpuCaptureV2;
typedef struct SglangGpuRmsRowV2 SglangGpuRmsRowV2;
typedef struct SglangGpuDepPeerExchangeV2 SglangGpuDepPeerExchangeV2;
typedef struct SglangGpuDepRankExchangeV2 SglangGpuDepRankExchangeV2;
typedef struct SglangGpuMnnvlHandlesV2 SglangGpuMnnvlHandlesV2;
typedef struct SglangGpuCommV2 SglangGpuCommV2;
typedef struct SglangGpuRuntimeV2 SglangGpuRuntimeV2;
#else
using SglangGpuStreamV2 = struct CUstream_st*;
#endif
struct SglangGpuArenaStatsV2 {
    size_t capacity;
    size_t budget;
    size_t available;
    size_t cache_capacity;
    size_t cache_available;
    size_t startup_remaining;
    uint64_t storage_owner;
    int32_t committed;
    int32_t active;
};
struct SglangGpuLoanHooksV2 {
    void* ctx;
    void (*enter)(void* ctx);
    void (*leave)(void* ctx);
    void (*evict)(void* ctx, size_t rank, const void* address, size_t bytes);
};
struct SglangGpuLoanCopyRankV2 {
    void* destinations[4];
    const void* sources[4];
    size_t bytes[4];
    SglangGpuStreamV2 stream;
};
struct SglangGpuLoanRequestV2 {
    int32_t op;
    SglangGpuLoanHooksV2 hooks;
    const size_t* sizes;
    void** pointers;
    const SglangGpuLoanCopyRankV2* copies;
    int32_t* complete;
};
struct SglangGpuArenaV2 {
    uint32_t struct_size;
    int32_t (*open)(void* ctx, int32_t device, double utilization, uint32_t flags,
                    SglangGpuArenaHandleV2** out, SglangErrorV1* error);
    void (*close)(SglangGpuArenaHandleV2* arena);
    int32_t (*budget_op)(SglangGpuArenaHandleV2* arena, int32_t op, int64_t bytes,
                         SglangErrorV1* error);
    int32_t (*peer)(SglangGpuArenaHandleV2* arena, int32_t peer_device, int32_t query_only,
                    int32_t* allowed, SglangErrorV1* error);
    int32_t (*allocate)(SglangGpuArenaHandleV2* arena, size_t bytes, uint32_t kind, void** ptr,
                        SglangErrorV1* error);
    int32_t (*release)(SglangGpuArenaHandleV2* arena, void* ptr, SglangGpuStreamV2 stream);
    int32_t (*reclaim)(SglangGpuArenaHandleV2* arena, uint32_t flags, SglangErrorV1* error);
    int32_t (*stats)(SglangGpuArenaHandleV2* arena, SglangGpuArenaStatsV2* out,
                     SglangErrorV1* error);
    int32_t (*loan_control)(SglangGpuArenaHandleV2* const* arenas, size_t rank_count,
                            const SglangGpuLoanRequestV2* request, SglangErrorV1* error);
};
struct SglangGpuCaptureV2 {
    int32_t rows;
    const void* ctx;
    void (*record)(const void* ctx, int32_t two_shot);
};
struct SglangGpuRmsRowV2 {
    void* residual;
    void* normalized;
    uint8_t* fp8_values;
    float* fp8_scales;
};
struct SglangGpuDepPeerExchangeV2 {
    const void* send;
    size_t send_bytes;
    void* receive;
    size_t receive_bytes;
};
struct SglangGpuDepRankExchangeV2 {
    SglangGpuStreamV2 stream;
    SglangGpuDepPeerExchangeV2 peers[SGLANG_GPU_DEP_MAX_RANKS];
};
struct SglangGpuMnnvlHandlesV2 {
    uint32_t struct_size;
    int32_t num_ranks;
    uint32_t buffer_size_bytes;
    uint32_t max_oneshot_rows;
    uint32_t max_twoshot_rows;
    uint32_t reserved;
    uint64_t allocation_size;
    uint64_t mc_va;
    uint64_t uc_ptrs[SGLANG_GPU_TP_MAX_RANKS];
    void* flags[SGLANG_GPU_TP_MAX_RANKS];
};
struct SglangGpuCommV2 {
    uint32_t struct_size;
    int32_t (*place)(void* ctx, int32_t kind, int32_t primary_device, int32_t ranks,
                     int32_t* devices, SglangErrorV1* error);
    int32_t (*create)(void* ctx, int32_t kind, const int32_t* devices, int32_t ranks,
                      const size_t* workspace_limits, SglangGpuCommGroupV2** group,
                      SglangErrorV1* error);
    int32_t (*destroy)(void* ctx, SglangGpuCommGroupV2* group, SglangErrorV1* error);
    int32_t (*allreduce_bf16)(SglangGpuCommGroupV2* group, void* const* buffers,
                              const SglangGpuStreamV2* streams, size_t count, uint32_t flags,
                              const SglangGpuCaptureV2* capture, int32_t* route_out,
                              SglangErrorV1* error);
    int32_t (*allreduce_rms_quantize)(SglangGpuCommGroupV2* group, void* const* buffers,
                                      const SglangGpuRmsRowV2* const* rows,
                                      const void* const* gains, const SglangGpuStreamV2* streams,
                                      size_t row_count, int32_t hidden_size,
                                      const SglangGpuCaptureV2* capture, int32_t* fused_out,
                                      SglangErrorV1* error);
    int32_t (*allgather)(SglangGpuCommGroupV2* group, const void* const* inputs,
                         void* const* outputs, const SglangGpuStreamV2* streams,
                         size_t rank_elements, int32_t dtype, SglangErrorV1* error);
    int32_t (*dep_exchange)(SglangGpuCommGroupV2* group, const SglangGpuDepRankExchangeV2* ranks,
                            size_t rank_count, SglangErrorV1* error);
};
struct SglangGpuRuntimeV2 {
    uint32_t struct_size;
    const SglangGpuArenaV2* arena;
    const SglangGpuCommV2* comm;
    int32_t (*control)(void* ctx, SglangGpuCommGroupV2* group, int32_t op, const int64_t* args,
                       size_t arg_count, SglangByteSinkV2 sink, void* sink_ctx, int32_t* out,
                       SglangErrorV1* error);
};
#endif
