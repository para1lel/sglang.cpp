#ifndef SGLANG_EXECUTION_CUDA_API_H
#define SGLANG_EXECUTION_CUDA_API_H

#include "sglang/core/plugin_api.h"

#define SGLANG_CUDA_EXECUTION_CAPABILITY "sglang.execution.cuda"
#define SGLANG_CUDA_EXECUTION_VERSION "1.0.0"

struct SglangCudaExecutionV1;
struct SglangCudaStreamV1;
struct SglangCudaWorkspaceV1;
struct SglangCudaGraphV1;
struct SglangCudaGraphExecV1;
struct SglangCudaArenaV1;
struct SglangCacheMemoryV1;
struct SglangCudaArenaAddressV1;
struct SglangCudaArenaApiV1;
struct SglangCacheLoanMemoryV1;
struct SglangCudaArenaLoanStatsV1;
struct SglangCudaRowsV1;
struct SglangCudaRowPairV1;

#ifndef __cplusplus
typedef struct SglangCudaExecutionV1 SglangCudaExecutionV1;

typedef struct SglangCudaStreamV1 SglangCudaStreamV1;
typedef struct SglangCudaWorkspaceV1 SglangCudaWorkspaceV1;
typedef struct SglangCudaGraphV1 SglangCudaGraphV1;
typedef struct SglangCudaGraphExecV1 SglangCudaGraphExecV1;
typedef struct SglangCudaArenaV1 SglangCudaArenaV1;
typedef struct SglangCacheMemoryV1 SglangCacheMemoryV1;
typedef struct SglangCudaArenaAddressV1 SglangCudaArenaAddressV1;
typedef struct SglangCudaArenaApiV1 SglangCudaArenaApiV1;
typedef struct SglangCacheLoanMemoryV1 SglangCacheLoanMemoryV1;
typedef struct SglangCudaArenaLoanStatsV1 SglangCudaArenaLoanStatsV1;
typedef struct SglangCudaRowsV1 SglangCudaRowsV1;
typedef struct SglangCudaRowPairV1 SglangCudaRowPairV1;
#endif

struct SglangCudaArenaAddressV1 {
    void* base;
    size_t bytes;
    size_t offset;
};

struct SglangCudaArenaLoanStatsV1 {
    size_t available_bytes;
    size_t largest_free_bytes;
    size_t physical_available_bytes;
    size_t largest_physical_free_bytes;
    size_t loan_bytes;
    size_t peak_loan_bytes;
    size_t ordinary_general_bytes;
    size_t peak_ordinary_general_bytes;
};

struct SglangCudaArenaApiV1 {
    uint32_t struct_size;
    int32_t (*start)(void* context, int32_t device, double utilization, SglangCudaArenaV1** arena,
                     SglangErrorV1* error);
    int32_t (*current)(void* context, int32_t device, SglangCudaArenaV1** arena,
                       SglangErrorV1* error);
    int32_t (*active)(void* context, int32_t device);
    void (*release_owner)(SglangCudaArenaV1* arena);
    int32_t (*charge_startup)(SglangCudaArenaV1* arena, size_t bytes, SglangErrorV1* error);
    void (*refund_startup)(SglangCudaArenaV1* arena, size_t bytes);
    int32_t (*startup_remaining)(SglangCudaArenaV1* arena, size_t* bytes, SglangErrorV1* error);
    int32_t (*committed)(SglangCudaArenaV1* arena);
    int32_t (*commit)(SglangCudaArenaV1* arena, size_t cache_bytes, SglangErrorV1* error);
    int32_t (*enable_peer)(SglangCudaArenaV1* arena, int32_t reader, SglangErrorV1* error);
    int32_t (*allows_peer)(SglangCudaArenaV1* arena, int32_t reader);
    int32_t (*allocate)(SglangCudaArenaV1* arena, size_t bytes, int32_t cache_storage,
                        void** pointer, SglangErrorV1* error);
    void (*release)(SglangCudaArenaV1* arena, void* pointer);
    int32_t (*release_after)(SglangCudaArenaV1* arena, void* pointer, void* native_stream);
    void (*quarantine)(SglangCudaArenaV1* arena);
    int32_t (*reclaim)(SglangCudaArenaV1* arena, SglangErrorV1* error);
    size_t (*capacity)(SglangCudaArenaV1* arena);
    size_t (*budget)(SglangCudaArenaV1* arena);
    int32_t (*available)(SglangCudaArenaV1* arena, size_t* bytes, SglangErrorV1* error);
    size_t (*cache_capacity)(SglangCudaArenaV1* arena);
    int32_t (*cache_available)(SglangCudaArenaV1* arena, size_t* bytes, SglangErrorV1* error);
    int32_t (*export_address)(SglangCudaArenaV1* arena, const void* pointer, size_t bytes,
                              SglangCudaArenaAddressV1* address, SglangErrorV1* error);
    void (*cache_memory)(SglangCudaArenaV1* arena, SglangCacheMemoryV1* memory, uint64_t* identity);
    int32_t (*checkpoint_loan_memory)(SglangCudaArenaV1* const* arenas, size_t count,
                                      SglangCacheLoanMemoryV1* out, SglangErrorV1* error);
    int32_t (*loan_stats)(SglangCudaArenaV1* arena, SglangCudaArenaLoanStatsV1* stats,
                          SglangErrorV1* error);
};

#ifdef __cplusplus
inline constexpr int SGLANG_CUDA_ROW_CAPACITY = 160;
#else
enum { SGLANG_CUDA_ROW_CAPACITY = 160 };
#endif

struct SglangCudaRowPairV1 {
    void* first;
    void* second;
};

struct SglangCudaRowsV1 {
    uint32_t struct_size;
    int32_t (*gather)(const void* weights, int32_t vocabulary, const int32_t* tokens,
                      void* const* destinations, int32_t count, size_t row_bytes, void* stream);
    int32_t (*gather_device)(const void* weights, const int32_t* tokens, void* const* destinations,
                             int32_t count, size_t row_bytes, void* stream);
    int32_t (*scatter)(const void* source, void* const* destinations, int32_t count,
                       size_t row_bytes, void* stream);
    int32_t (*copy_paired_device)(const SglangCudaRowPairV1* source,
                                  const SglangCudaRowPairV1* destination, int32_t count,
                                  size_t row_bytes, int32_t copy_first, void* stream);
};

struct SglangCudaExecutionV1 {
    uint32_t struct_size;
    int32_t (*create_stream)(void* context, uint32_t flags, SglangCudaStreamV1** stream,
                             void** native_stream);
    int32_t (*synchronize_stream)(const void* context, void* native_stream);
    int32_t (*destroy_stream)(void* context, SglangCudaStreamV1* stream);
    int32_t (*allocate_workspace)(void* context, size_t bytes, SglangCudaWorkspaceV1** workspace,
                                  void** device_address);
    int32_t (*release_workspace)(void* context, SglangCudaWorkspaceV1* workspace);
    int32_t (*begin_capture)(void* context, void* native_stream);
    int32_t (*end_capture)(void* context, void* native_stream, SglangCudaGraphV1** graph);
    int32_t (*instantiate_graph)(void* context, SglangCudaGraphV1* graph,
                                 SglangCudaGraphExecV1** executable);
    int32_t (*launch_graph)(const void* context, SglangCudaGraphExecV1* executable,
                            void* native_stream);
    int32_t (*destroy_graph)(void* context, SglangCudaGraphV1* graph);
    int32_t (*destroy_graph_exec)(void* context, SglangCudaGraphExecV1* executable);
    int32_t (*quiesce_device)(const void* context, int32_t device);
    const SglangCudaArenaApiV1* arena;
    const SglangCudaRowsV1* rows;
};

#endif
