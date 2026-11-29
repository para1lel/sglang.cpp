#ifndef SGLANG_PARALLEL_API_H
#define SGLANG_PARALLEL_API_H

#include "sglang/core/plugin_api.h"

#define SGLANG_PARALLEL_CAPABILITY "sglang.parallel"
#define SGLANG_PARALLEL_VERSION "1.0.0"

#ifdef __cplusplus
using SglangParallelStreamV1 = struct CUstream_st*;
struct SglangParallelGroupV1;

inline constexpr int SGLANG_PARALLEL_MAX_RANKS = 2;
inline constexpr int SGLANG_PARALLEL_ERROR = -1;
inline constexpr int SGLANG_PARALLEL_INVALID_ARGUMENT = -2;
inline constexpr int32_t SGLANG_PARALLEL_NCCL = 0;
inline constexpr int32_t SGLANG_PARALLEL_MNNVL_ONESHOT = 1;
inline constexpr int32_t SGLANG_PARALLEL_MNNVL_TWOSHOT = 2;
inline constexpr uint32_t SGLANG_PARALLEL_GRAPH = 1;
inline constexpr uint32_t SGLANG_PARALLEL_FUSED_GRAPH = 2;
inline constexpr uint32_t SGLANG_PARALLEL_ONESHOT = 4;
inline constexpr uint32_t SGLANG_PARALLEL_TWOSHOT = 8;
#else
typedef struct SglangParallelGroupV1 SglangParallelGroupV1;
typedef struct CUstream_st* SglangParallelStreamV1;
typedef struct SglangParallelRmsRowV1 SglangParallelRmsRowV1;
typedef struct SglangParallelFp8ActivationV1 SglangParallelFp8ActivationV1;
typedef struct SglangParallelRankCountersV1 SglangParallelRankCountersV1;
typedef struct SglangParallelWidthCountersV1 SglangParallelWidthCountersV1;
typedef struct SglangParallelCaptureV1 SglangParallelCaptureV1;
typedef struct SglangParallelCounterSinkV1 SglangParallelCounterSinkV1;
typedef struct SglangParallelInfoV1 SglangParallelInfoV1;
typedef struct SglangParallelCounterInfoV1 SglangParallelCounterInfoV1;
typedef struct SglangParallelV1 SglangParallelV1;
enum {
    SGLANG_PARALLEL_MAX_RANKS = 2,
    SGLANG_PARALLEL_ERROR = -1,
    SGLANG_PARALLEL_INVALID_ARGUMENT = -2,
};

enum {
    SGLANG_PARALLEL_NCCL = 0,
    SGLANG_PARALLEL_MNNVL_ONESHOT = 1,
    SGLANG_PARALLEL_MNNVL_TWOSHOT = 2,
};

enum {
    SGLANG_PARALLEL_GRAPH = 1,
    SGLANG_PARALLEL_FUSED_GRAPH = 2,
    SGLANG_PARALLEL_ONESHOT = 4,
    SGLANG_PARALLEL_TWOSHOT = 8,
};
#endif

struct SglangParallelFp8ActivationV1 {
    uint8_t* values;
    float* scales;
};

struct SglangParallelRmsRowV1 {
    void* residual;
    void* normalized;
    SglangParallelFp8ActivationV1 activation;
};

struct SglangParallelRankCountersV1 {
    uint64_t ar_calls_total;
    uint64_t ar_mnnvl_oneshot_total;
    uint64_t ar_mnnvl_twoshot_total;
    uint64_t ar_nccl_total;
    uint64_t ar_fallback_disabled_total;
    uint64_t ar_fallback_setup_unavailable_total;
    uint64_t ar_fallback_oversize_total;
    uint64_t ar_fallback_capture_mismatch_total;
    uint64_t ar_fallback_unaligned_total;
    uint64_t ar_fallback_after_error_total;
    uint64_t ar_vendor_failed_total;
    uint64_t ar_bytes_payload_total;
    uint64_t ar_bytes_aggregated_total;
};

struct SglangParallelWidthCountersV1 {
    uint64_t width;
    uint64_t mnnvl_calls_total[SGLANG_PARALLEL_MAX_RANKS];
    uint64_t nccl_calls_total[SGLANG_PARALLEL_MAX_RANKS];
    uint64_t bytes_payload_total[SGLANG_PARALLEL_MAX_RANKS];
};

struct SglangParallelInfoV1 {
    int32_t ranks;
    int32_t devices[SGLANG_PARALLEL_MAX_RANKS];
    size_t workspace_bytes;
};

struct SglangParallelCounterInfoV1 {
    int32_t ranks;
    int32_t mnnvl_built;
    int32_t mnnvl_active;
    size_t widths;
};

struct SglangParallelCounterSinkV1 {
    void* context;
    int (*begin)(void* context, const SglangParallelCounterInfoV1* info,
                 const SglangParallelRankCountersV1* counters);
    int (*width)(void* context, const SglangParallelWidthCountersV1* counters);
};

struct SglangParallelCaptureV1 {
    int32_t rows;
    const void* context;
    void (*record)(const void* context, int32_t two_shot);
};

struct SglangParallelV1 {
    uint32_t struct_size;
    int (*place)(void* context, int32_t primary, int32_t ranks, int32_t* devices,
                 SglangErrorV1* error);
    int (*create)(void* context, const int32_t* devices, int32_t ranks,
                  const size_t* workspace_limits, SglangParallelGroupV1** group,
                  SglangParallelInfoV1* info, SglangErrorV1* error);
    int (*quiesce)(SglangParallelGroupV1* group, SglangErrorV1* error);
    int (*destroy)(void* context, SglangParallelGroupV1* group, SglangErrorV1* error);
    int (*warm_nccl)(SglangParallelGroupV1* group, void* const* buffers,
                     const SglangParallelStreamV1* streams, size_t count, SglangErrorV1* error);
    int (*allreduce_bf16)(SglangParallelGroupV1* group, void* const* buffers,
                          const SglangParallelStreamV1* streams, size_t count,
                          const SglangParallelCaptureV1* capture, int32_t* route,
                          SglangErrorV1* error);
    int (*allgather_bf16)(SglangParallelGroupV1* group, const void* const* input,
                          void* const* output, const SglangParallelStreamV1* streams,
                          size_t rank_elements, SglangErrorV1* error);
    int (*broadcast_int32)(SglangParallelGroupV1* group, int32_t* const* buffers,
                           const SglangParallelStreamV1* streams, size_t count, int32_t root,
                           SglangErrorV1* error);
    int (*try_allreduce_rms_quantize)(SglangParallelGroupV1* group, void* const* buffers,
                                      const SglangParallelStreamV1* streams,
                                      const SglangParallelRmsRowV1* const* rows,
                                      const void* const* gains, int32_t row_count,
                                      const SglangParallelCaptureV1* capture, int32_t* submitted,
                                      SglangErrorV1* error);
    uint32_t (*graph_flags)(SglangParallelGroupV1* group, size_t count);
    int (*record_fused_graph_replay)(SglangParallelGroupV1* group, int32_t rows,
                                     int32_t collectives, int32_t two_shot, SglangErrorV1* error);
    void (*fail_fused_graph_replay)(SglangParallelGroupV1* group);
    int (*snapshot_transport)(SglangParallelGroupV1* group, const SglangParallelCounterSinkV1* sink,
                              SglangErrorV1* error);
};

#endif
