#ifndef SGLANG_ABI_KVCACHE_H
#define SGLANG_ABI_KVCACHE_H
#include "sglang/core/plugin_api.h"
#define SGLANG_KVCACHE_EXTERNAL_CAPABILITY "sglang.kvcache.external"
#define SGLANG_KVCACHE_EXTERNAL_VERSION "1.0.0"
#define SGLANG_KVCACHE_KEY_BYTES UINT32_C(32)
#define SGLANG_KVCACHE_OK INT32_C(0)
#define SGLANG_KVCACHE_ERROR INT32_C(1)
#define SGLANG_KVCACHE_INVALID INT32_C(2)
#define SGLANG_KVCACHE_DISABLED INT32_C(3)
#define SGLANG_KVCACHE_BUSY INT32_C(4)
#define SGLANG_KVCACHE_TIMEOUT INT32_C(5)
#define SGLANG_KVCACHE_NOT_FOUND INT32_C(6)
#ifndef __cplusplus
typedef struct SglangKvKeyV1 SglangKvKeyV1;
typedef struct SglangKvCacheInfoV1 SglangKvCacheInfoV1;
typedef struct SglangKvStoreReqV1 SglangKvStoreReqV1;
typedef struct SglangKvLoadReqV1 SglangKvLoadReqV1;
typedef struct SglangKvCacheExternalV1 SglangKvCacheExternalV1;
#endif
struct SglangKvKeyV1 {
    uint8_t bytes[SGLANG_KVCACHE_KEY_BYTES];
};
struct SglangKvCacheInfoV1 {
    int32_t enabled;
    int32_t ready;
    uint32_t page_bytes;
    uint32_t min_load_pages;
    uint32_t io_threads;
    uint32_t reserved;
    uint64_t disk_capacity_bytes;
    uint64_t staging_capacity_bytes;
};
#ifdef __cplusplus
extern "C" {
using SglangKvWaitFnV1 = int32_t (*)(void* wait_ctx, SglangErrorV1* error);
using SglangKvDoneFnV1 = void (*)(void* user_ctx, int32_t status, uint32_t completed_pages);
}
#else
typedef int32_t (*SglangKvWaitFnV1)(void* wait_ctx, SglangErrorV1* error);
typedef void (*SglangKvDoneFnV1)(void* user_ctx, int32_t status, uint32_t completed_pages);
#endif
struct SglangKvStoreReqV1 {
    const SglangKvKeyV1* keys;
    const void* host_pages;
    uint32_t page_count;
    uint32_t page_bytes;
    SglangKvWaitFnV1 wait_ready;
    void* wait_ctx;
};
struct SglangKvLoadReqV1 {
    const SglangKvKeyV1* keys;
    void* host_pages;
    uint32_t page_count;
    uint32_t page_bytes;
    uint32_t timeout_ms;
    uint32_t reserved;
};
struct SglangKvCacheExternalV1 {
    uint32_t struct_size;
    int32_t (*info)(void* ctx, SglangKvCacheInfoV1* out);
    int32_t (*ready)(void* ctx);
    int32_t (*lookup_prefix_hint)(void* ctx, const SglangKvKeyV1* keys, uint32_t key_count,
                                  uint32_t* matched_pages_out);
    int32_t (*store_async)(void* ctx, const SglangKvStoreReqV1* req, SglangKvDoneFnV1 on_done,
                           void* user_ctx, SglangErrorV1* error);
    int32_t (*load_sync)(void* ctx, const SglangKvLoadReqV1* req, uint32_t* loaded_pages_out,
                         SglangErrorV1* error);
    int32_t (*load_async)(void* ctx, const SglangKvLoadReqV1* req, SglangKvDoneFnV1 on_done,
                          void* user_ctx, SglangErrorV1* error);
    int32_t (*drain)(void* ctx, uint32_t timeout_ms, SglangErrorV1* error);
    int32_t (*clear)(void* ctx, SglangErrorV1* error);
    int32_t (*query_json)(void* ctx, const char* topic, SglangByteSinkV2 sink, void* sink_ctx,
                          SglangErrorV1* error);
};
#endif
