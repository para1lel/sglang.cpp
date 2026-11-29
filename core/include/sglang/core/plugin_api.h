#ifndef SGLANG_CORE_PLUGIN_API_H
#define SGLANG_CORE_PLUGIN_API_H

#include <stddef.h>
#include <stdint.h>

#define SGLANG_PLUGIN_ABI_V1 UINT32_C(1)
#define SGLANG_LIFECYCLE_CAPABILITY "sglang.lifecycle"
#define SGLANG_LIFECYCLE_VERSION "1.0.0"

#define SGLANG_RESOLVE_FOUND INT32_C(0)
#define SGLANG_RESOLVE_NOT_FOUND INT32_C(1)
#define SGLANG_RESOLVE_ERROR (-INT32_C(1))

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
typedef struct SglangPackageVersionV1 SglangPackageVersionV1;
typedef struct SglangCompositionV1 SglangCompositionV1;
typedef struct SglangLifecycleV1 SglangLifecycleV1;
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

#ifdef __cplusplus
extern "C" {
using SglangCleanupV1 = int (*)(void* context, SglangErrorV1* error);
}
#else
typedef int (*SglangCleanupV1)(void* context, SglangErrorV1* error);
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

#if defined(__GNUC__) || defined(__clang__)
    #pragma GCC visibility push(default)
#endif
#ifdef __cplusplus
extern "C" {
typedef const SglangPluginV1* (*SglangPluginEntryV1)();
const SglangPluginV1* sglang_plugin_v1();
}
#else
typedef const SglangPluginV1* (*SglangPluginEntryV1)(void);
const SglangPluginV1* sglang_plugin_v1(void);
#endif
#if defined(__GNUC__) || defined(__clang__)
    #pragma GCC visibility pop
#endif

struct SglangPackageVersionV1 {
    const char* name;
    const char* version;
};

struct SglangCompositionV1 {
    uint64_t generation;
    const SglangPackageVersionV1* packages;
    size_t package_count;
    void* context;
    int (*resolve)(void* context, const char* name, const char* version_range,
                   SglangCapabilityV1* capability, SglangErrorV1* error);
};

struct SglangLifecycleV1 {
    uint32_t struct_size;
    int (*before_change)(void* context, int shutting_down, SglangErrorV1* error);
    int (*after_change)(void* context, const SglangCompositionV1* composition,
                        SglangErrorV1* error);
};

#endif
