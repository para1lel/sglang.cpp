#ifndef SGLANG_CORE_PLUGIN_API_H
#define SGLANG_CORE_PLUGIN_API_H

#include <stddef.h>
#include <stdint.h>

#define SGLANG_PLUGIN_ABI_V1 UINT32_C(1)
#define SGLANG_HTTP_CAPABILITY "sglang.http"
#define SGLANG_HTTP_VERSION "1.0.0"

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
typedef struct SglangHttpReceiptV1 SglangHttpReceiptV1;
typedef struct SglangHttpRequestV1 SglangHttpRequestV1;
typedef struct SglangHttpV1 SglangHttpV1;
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

struct SglangHttpReceiptV1 {
    void* context;
    void (*retain)(void* context);
    void (*release)(void* context);
    void (*record_response)(void* context, int status, int failed);
};

struct SglangHttpRequestV1 {
    SglangStringV1 method;
    SglangStringV1 path;
    SglangStringV1 body;
    SglangStringV1 host;
    SglangStringV1 query;
    SglangStringV1 content_type;
    size_t content_length;
    int content_type_present;
    int content_length_present;
    int socket_fd;
    SglangHttpReceiptV1 receipt;
};

struct SglangHttpV1 {
    uint32_t struct_size;
    int (*validate_headers)(void* context, const SglangHttpRequestV1* request);
    void (*dispatch)(void* context, const SglangHttpRequestV1* request);
    int (*ready)(void* context);
    int (*reader_capacity)(void* context);
    void (*shutdown)(void* context);
    void (*usage)(void* context);
    void (*write_framing_error)(void* context, const SglangHttpRequestV1* request,
                                const char* status, const char* message);
};

#endif
