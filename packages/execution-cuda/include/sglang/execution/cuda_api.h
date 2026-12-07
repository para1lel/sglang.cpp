#ifndef SGLANG_EXECUTION_CUDA_API_H
#define SGLANG_EXECUTION_CUDA_API_H
#include "sglang/core/plugin_api.h"
#define SGLANG_CUDA_EXECUTION_CAPABILITY "sglang.execution.cuda"
#define SGLANG_CUDA_EXECUTION_VERSION "2.0.0"
struct SglangCudaExecutionV1;
struct SglangCudaStreamV1;
struct SglangCudaGraphV1;
struct SglangCudaGraphExecV1;
struct SglangCudaArenaV1;
struct SglangCacheMemoryV1;
struct SglangCudaArenaApiV1;
struct SglangCacheLoanMemoryV1;
struct SglangCudaRowsV1;
struct SglangCudaRowPairV1;
struct SglangCudaArenaStatsV1 {
    size_t capacity, budget, available, cache_capacity, cache_available, startup_remaining;
    int32_t committed;
};
struct SglangCudaArenaApiV1 {
    uint32_t struct_size;
    int32_t (*start)(void*, int32_t, double, SglangCudaArenaV1**, SglangErrorV1*);
    int32_t (*current)(void*, int32_t, SglangCudaArenaV1**, SglangErrorV1*);
    int32_t (*active)(void*, int32_t);
    void (*release_owner)(SglangCudaArenaV1*);
    int32_t (*charge_startup)(SglangCudaArenaV1*, size_t, SglangErrorV1*);
    void (*refund_startup)(SglangCudaArenaV1*, size_t);
    int32_t (*commit)(SglangCudaArenaV1*, size_t, SglangErrorV1*);
    int32_t (*enable_peer)(SglangCudaArenaV1*, int32_t, SglangErrorV1*);
    int32_t (*allows_peer)(SglangCudaArenaV1*, int32_t);
    int32_t (*allocate)(SglangCudaArenaV1*, size_t, int32_t, void**, SglangErrorV1*);
    void (*release)(SglangCudaArenaV1*, void*);
    int32_t (*release_after)(SglangCudaArenaV1*, void*, void*);
    void (*quarantine)(SglangCudaArenaV1*);
    int32_t (*reclaim)(SglangCudaArenaV1*, SglangErrorV1*);
    int32_t (*available)(SglangCudaArenaV1*, size_t*, SglangErrorV1*);
    int32_t (*stats)(SglangCudaArenaV1*, SglangCudaArenaStatsV1*, SglangErrorV1*);
    void (*cache_memory)(SglangCudaArenaV1*, SglangCacheMemoryV1*, uint64_t*);
    int32_t (*checkpoint_loan_memory)(SglangCudaArenaV1* const*, size_t, SglangCacheLoanMemoryV1*,
                                      SglangErrorV1*);
    int32_t (*start_isolated)(void*, int32_t, double, SglangCudaArenaV1**, SglangErrorV1*);
    int32_t (*commit_workspace)(SglangCudaArenaV1*, size_t, SglangErrorV1*);
};
#ifdef __cplusplus
inline constexpr int SGLANG_CUDA_ROW_CAPACITY = 160;
inline constexpr size_t SGLANG_CUDA_ARENA_BACKING_ALIGNMENT = 2097152;
#else
enum { SGLANG_CUDA_ROW_CAPACITY = 160 };
#endif
struct SglangCudaRowPairV1 {
    void *first, *second;
};
struct SglangCudaRowsV1 {
    uint32_t struct_size;
    int32_t (*gather)(const void*, int32_t, const int32_t*, void* const*, int32_t, size_t, void*);
    int32_t (*gather_device)(const void*, const int32_t*, void* const*, int32_t, size_t, void*);
    int32_t (*scatter)(const void*, void* const*, int32_t, size_t, void*);
    int32_t (*copy_paired_device)(const SglangCudaRowPairV1*, const SglangCudaRowPairV1*, int32_t,
                                  size_t, int32_t, void*);
};
struct SglangCudaExecutionV1 {
    uint32_t struct_size;
    int32_t (*create_stream)(void*, uint32_t, SglangCudaStreamV1**, void**);
    int32_t (*destroy_stream)(void*, SglangCudaStreamV1*);
    int32_t (*synchronize_stream)(void*, void*);
    int32_t (*begin_capture)(void*, void*);
    int32_t (*end_capture)(void*, void*, SglangCudaGraphV1**);
    int32_t (*instantiate_graph)(void*, SglangCudaGraphV1*, SglangCudaGraphExecV1**);
    int32_t (*launch_graph)(void*, SglangCudaGraphExecV1*, void*);
    int32_t (*destroy_graph)(void*, SglangCudaGraphV1*);
    int32_t (*destroy_graph_exec)(void*, SglangCudaGraphExecV1*);
    int32_t (*quiesce_device)(void*, int32_t);
    const SglangCudaArenaApiV1* arena;
    const SglangCudaRowsV1* rows;
};
#endif
