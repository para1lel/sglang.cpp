#pragma once

#include "sglang/core/plugin_api.h"

#include <stddef.h>
#include <stdint.h>

#define SGLANG_PARALLEL_CAPABILITY "sglang.parallel"
#define SGLANG_PARALLEL_VERSION "1.0.1"

using SglangParallelStreamV1 = struct CUstream_st*;
struct SglangParallelGroupV1;

inline constexpr int SGLANG_PARALLEL_MAX_RANKS = 2, SGLANG_PARALLEL_ERROR = -1,
                     SGLANG_PARALLEL_INVALID_ARGUMENT = -2;
inline constexpr int32_t SGLANG_PARALLEL_NCCL = 0, SGLANG_PARALLEL_MNNVL_ONESHOT = 1,
                         SGLANG_PARALLEL_MNNVL_TWOSHOT = 2;
inline constexpr uint32_t SGLANG_PARALLEL_GRAPH = 1, SGLANG_PARALLEL_FUSED_GRAPH = 2,
                          SGLANG_PARALLEL_ONESHOT = 4, SGLANG_PARALLEL_TWOSHOT = 8;
inline constexpr int32_t SGLANG_PAR_OP_QUIESCE = 0, SGLANG_PAR_OP_WARM_NCCL = 1,
                         SGLANG_PAR_OP_ALLREDUCE = 2, SGLANG_PAR_OP_ALLGATHER = 3,
                         SGLANG_PAR_OP_RMS_QUANTIZE = 4, SGLANG_PAR_OP_GRAPH_FLAGS = 5,
                         SGLANG_PAR_OP_RECORD_REPLAY = 6, SGLANG_PAR_OP_FAIL_REPLAY = 7,
                         SGLANG_PAR_OP_SNAPSHOT = 8;

extern "C" {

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
    uint64_t ar_calls_total, ar_mnnvl_oneshot_total, ar_mnnvl_twoshot_total, ar_nccl_total;
    uint64_t ar_fallback_disabled_total, ar_fallback_setup_unavailable_total;
    uint64_t ar_fallback_oversize_total, ar_fallback_capture_mismatch_total;
    uint64_t ar_fallback_unaligned_total, ar_fallback_after_error_total, ar_vendor_failed_total;
    uint64_t ar_bytes_payload_total, ar_bytes_aggregated_total;
};
struct SglangParallelCaptureV1 {
    int32_t rows;
    const void* context;
    void (*record)(const void* context, int32_t two_shot);
};
struct SglangParallelInfoV1 {
    int32_t ranks;
    int32_t devices[SGLANG_PARALLEL_MAX_RANKS];
};
struct SglangParallelCounterInfoV1 {
    int32_t ranks, mnnvl_built, mnnvl_active;
};
struct SglangParallelOpV1 {
    int32_t kind;
    size_t count;
    int32_t arg1, arg2;
    void* const* buffers;
    const void* const* inputs;
    const SglangParallelStreamV1* streams;
    const SglangParallelRmsRowV1* const* rows;
    const void* const* gains;
    const SglangParallelCaptureV1* capture;
    SglangParallelCounterInfoV1* info;
    SglangParallelRankCountersV1* ranks;
};
struct SglangParallelV1 {
    size_t struct_size;
    int (*place)(void* context, int32_t primary_device, int32_t ranks, int32_t* devices,
                 SglangErrorV1* error);
    int (*create)(void* context, const int32_t* devices, int32_t ranks,
                  const size_t* workspace_limits, SglangParallelGroupV1** group,
                  SglangParallelInfoV1* info, SglangErrorV1* error);
    int (*destroy)(void* context, SglangParallelGroupV1* group, SglangErrorV1* error);
    int (*exec)(SglangParallelGroupV1* group, const SglangParallelOpV1* op, int32_t* out,
                SglangErrorV1* error);
};
}
