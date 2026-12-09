#ifndef SGLANG_CORE_PLUGIN_API_H
#define SGLANG_CORE_PLUGIN_API_H
#include <stddef.h>
#include <stdint.h>
#define SGLANG_PLUGIN_ABI_V1 UINT32_C(1)
#define SGLANG_PLUGIN_ABI_V2 UINT32_C(2)
#define SGLANG_RESOLVE_FOUND INT32_C(0)
#define SGLANG_RESOLVE_NOT_FOUND INT32_C(1)
#define SGLANG_RESOLVE_ERROR (-INT32_C(1))
#define SGLANG_PLUGIN_FLAG_NONE UINT32_C(0)
#define SGLANG_PLUGIN_FLAG_NO_DLCLOSE UINT32_C(1)
#define SGLANG_PLUGIN_FLAG_PIN_CUDA UINT32_C(2)
#define SGLANG_DEP_REQUIRED UINT32_C(0)
#define SGLANG_DEP_OPTIONAL UINT32_C(1)
#define SGLANG_HOST_STATE_STARTING INT32_C(0)
#define SGLANG_HOST_STATE_ACTIVE INT32_C(1)
#define SGLANG_HOST_STATE_RELOADING INT32_C(2)
#define SGLANG_HOST_STATE_DRAINING INT32_C(3)
#define SGLANG_HOST_STATE_STOPPING INT32_C(4)
#define SGLANG_CONTROL_OK INT32_C(0)
#define SGLANG_CONTROL_ERROR (-INT32_C(1))
#define SGLANG_CONTROL_BUSY (-INT32_C(2))
#define SGLANG_CONTROL_INVALID (-INT32_C(3))
#define SGLANG_CONTROL_NOT_FOUND (-INT32_C(4))
#if defined(__GNUC__) || defined(__clang__)
    #define SGLANG_PLUGIN_EXPORT __attribute__((visibility("default")))
#else
    #define SGLANG_PLUGIN_EXPORT
#endif
#ifndef __cplusplus
typedef struct SglangErrorV1 SglangErrorV1;
typedef struct SglangStringV1 SglangStringV1;
typedef struct SglangPluginArgsV1 SglangPluginArgsV1;
typedef struct SglangCapabilitySpecV1 SglangCapabilitySpecV1;
typedef struct SglangDependencyV1 SglangDependencyV1;
typedef struct SglangCapabilityV1 SglangCapabilityV1;
typedef struct SglangHostV1 SglangHostV1;
typedef struct SglangPluginV1 SglangPluginV1;
typedef struct SglangCompositionV1 SglangCompositionV1;
typedef struct SglangDepV2 SglangDepV2;
typedef struct SglangHostV2 SglangHostV2;
typedef struct SglangPluginV2 SglangPluginV2;
#else
struct SglangCompositionV1;
#endif
struct SglangErrorV1 {
    char message[512];
};
struct SglangStringV1 {
    const char* data;
    size_t size;
};
struct SglangPluginArgsV1 {
    int argc;
    const char* const* argv;
};
struct SglangCapabilitySpecV1 {
    const char* name;
    const char* version;
};
struct SglangDependencyV1 {
    const char* name;
    const char* version_range;
};
struct SglangCapabilityV1 {
    const void* api;
    void* context;
};
struct SglangDepV2 {
    const char* name;
    const char* version_range;
    uint32_t flags;
};
#ifdef __cplusplus
extern "C" {
using SglangCleanupV1 = int (*)(void* context, SglangErrorV1* error);
using SglangByteSinkV2 = int (*)(void* context, SglangStringV1 data);
}
#else
typedef int (*SglangCleanupV1)(void* context, SglangErrorV1* error);
typedef int (*SglangByteSinkV2)(void* context, SglangStringV1 data);
#endif
struct SglangHostV1 {
    uint32_t abi_version;
    uint32_t struct_size;
    void* context;
    int (*resolve)(void* context, const char* name, SglangCapabilityV1* capability,
                   SglangErrorV1* error);
    int (*track_cleanup)(void* context, SglangCleanupV1 cleanup, void* cleanup_context,
                         SglangErrorV1* error);
    void (*report_fatal)(void* context, const char* message);
};
struct SglangPluginV1 {
    uint32_t abi_version;
    uint32_t struct_size;
    const char* name;
    const char* version;
    const SglangCapabilitySpecV1* capabilities;
    size_t capability_count;
    const SglangDependencyV1* dependencies;
    size_t dependency_count;
    int (*start)(const SglangHostV1* host, const SglangPluginArgsV1* args, void** instance,
                 SglangErrorV1* error);
    int (*stop)(void* instance, SglangErrorV1* error);
    int (*get_capability)(void* instance, const char* name, SglangCapabilityV1* capability,
                          SglangErrorV1* error);
    int (*validate_args)(const SglangPluginArgsV1* args, SglangErrorV1* error);
    const char* usage;
};
struct SglangHostV2 {
    uint32_t abi_version;
    uint32_t struct_size;
    void* ctx;
    int (*resolve)(void* ctx, const char* name, SglangCapabilityV1* capability,
                   SglangErrorV1* error);
    void (*report_fatal)(void* ctx, const char* message);
    int (*control)(void* ctx, const char* op, SglangStringV1 payload, SglangByteSinkV2 sink,
                   void* sink_ctx, SglangErrorV1* error);
    int32_t (*state)(void* ctx);
};
struct SglangPluginV2 {
    uint32_t abi_version;
    uint32_t struct_size;
    const char* name;
    const char* version;
    uint32_t flags;
    const SglangDepV2* deps;
    size_t dep_count;
    const SglangCapabilitySpecV1* provides;
    size_t provide_count;
    const char* usage;
    int (*validate_args)(const SglangPluginArgsV1* args, SglangErrorV1* error);
    int (*start)(const SglangHostV2* host, const SglangPluginArgsV1* args, void** instance,
                 SglangErrorV1* error);
    int (*activate)(void* instance, SglangErrorV1* error);
    int (*quiesce)(void* instance, SglangErrorV1* error);
    int (*stop)(void* instance, SglangErrorV1* error);
    int (*ready)(void* instance);
    int (*get_capability)(void* instance, const char* name, SglangCapabilityV1* capability,
                          SglangErrorV1* error);
};
#if defined(__GNUC__) || defined(__clang__)
    #pragma GCC visibility push(default)
#endif
#ifdef __cplusplus
extern "C" {
typedef const SglangPluginV1* (*SglangPluginEntryV1)();
const SglangPluginV1* sglang_plugin_v1();
typedef const SglangPluginV2* (*SglangPluginEntryV2)();
const SglangPluginV2* sglang_plugin_v2();
}
#else
typedef const SglangPluginV1* (*SglangPluginEntryV1)(void);
const SglangPluginV1* sglang_plugin_v1(void);
typedef const SglangPluginV2* (*SglangPluginEntryV2)(void);
const SglangPluginV2* sglang_plugin_v2(void);
#endif
#if defined(__GNUC__) || defined(__clang__)
    #pragma GCC visibility pop
#endif
#endif
