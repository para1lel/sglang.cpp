#ifndef SGLANG_TELEMETRY_H
#define SGLANG_TELEMETRY_H

#include "sglang/core/plugin_api.h"

#define SGLANG_TELEMETRY_CAPABILITY "sglang.telemetry"
#define SGLANG_TELEMETRY_VERSION "1.0.0"

#ifndef __cplusplus
typedef struct SglangTelemetryWindowV1 SglangTelemetryWindowV1;
typedef struct SglangTelemetryEpochStatsV1 SglangTelemetryEpochStatsV1;
typedef struct SglangTelemetrySnapshotV1 SglangTelemetrySnapshotV1;
typedef struct SglangTelemetryTicketV1 SglangTelemetryTicketV1;
typedef struct SglangTelemetryV1 SglangTelemetryV1;
#endif

struct SglangTelemetryWindowV1 {
    uint64_t requests;
    uint64_t errors;
    uint64_t active_requests;
    uint64_t rejected_requests;
    double duration_seconds;
    double requests_per_second;
    double mean_latency_ms;
};

struct SglangTelemetryEpochStatsV1 {
    uint64_t generation;
    const SglangPackageVersionV1* packages;
    size_t package_count;
    SglangTelemetryWindowV1 total;
    SglangTelemetryWindowV1 steady;
    SglangTelemetryWindowV1 update;
    SglangTelemetryWindowV1 warm;
};

struct SglangTelemetrySnapshotV1 {
    void* context;
    const SglangTelemetryEpochStatsV1* epochs;
    size_t epoch_count;
    void (*release)(void* context);
};

struct SglangTelemetryTicketV1 {
    uint64_t generation;
    uint64_t admitted_ns;
    uint32_t window;
};

struct SglangTelemetryV1 {
    uint32_t struct_size;
    int (*snapshot)(void* context, SglangTelemetrySnapshotV1* snapshot, SglangErrorV1* error);
    int (*publish)(void* context, const SglangCompositionV1* composition, uint32_t warm_seconds,
                   SglangErrorV1* error);
    void (*begin_update)(void* context, uint64_t generation);
    int (*admit)(void* context, uint64_t generation, SglangTelemetryTicketV1* ticket,
                 SglangErrorV1* error);
    void (*complete)(void* context, const SglangTelemetryTicketV1* ticket, int failed,
                     int discarded);
    void (*record_rejection)(void* context, uint64_t generation);
};

#endif
