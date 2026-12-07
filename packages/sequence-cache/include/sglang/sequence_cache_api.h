#ifndef SGLANG_SEQUENCE_CACHE_API_H
#define SGLANG_SEQUENCE_CACHE_API_H
#include "sglang/core/plugin_api.h"
#ifdef __cplusplus
inline constexpr char SGLANG_SEQUENCE_CACHE_CAPABILITY[] = "sglang.sequence-cache";
inline constexpr char SGLANG_SEQUENCE_CACHE_VERSION[] = "2.0.0";
inline constexpr int SGLANG_SEQUENCE_CACHE_MAX_RANKS = 2;
inline constexpr int SGLANG_SEQUENCE_CACHE_RETENTION_LIMIT = 12;
inline constexpr int SGLANG_SEQUENCE_CACHE_GDN_CHECKPOINT_TOKENS = 64;
#else
    #define SGLANG_SEQUENCE_CACHE_CAPABILITY "sglang.sequence-cache"
    #define SGLANG_SEQUENCE_CACHE_VERSION "2.0.0"
    #define SGLANG_SEQUENCE_CACHE_MAX_RANKS 2
    #define SGLANG_SEQUENCE_CACHE_RETENTION_LIMIT 12
    #define SGLANG_SEQUENCE_CACHE_GDN_CHECKPOINT_TOKENS 64
#endif
struct SglangCacheKeysV1;
struct SglangCachePoolV1;
struct SglangCacheSlabV1;
struct SglangCacheLeaseV1;
#ifndef __cplusplus
typedef struct SglangCacheKeysV1 SglangCacheKeysV1;
typedef struct SglangCachePoolV1 SglangCachePoolV1;
typedef struct SglangCacheSlabV1 SglangCacheSlabV1;
typedef struct SglangCacheLeaseV1 SglangCacheLeaseV1;
typedef struct SglangCacheRefV1 SglangCacheRefV1;
typedef struct SglangCacheIdentityV1 SglangCacheIdentityV1;
typedef struct SglangCacheKeyRowV1 SglangCacheKeyRowV1;
typedef struct SglangCacheKeysInitV1 SglangCacheKeysInitV1;
typedef struct SglangCacheMemoryV1 SglangCacheMemoryV1;
typedef struct SglangCacheLoanMemoryV1 SglangCacheLoanMemoryV1;
typedef struct SglangCacheLoanCopyRankV1 SglangCacheLoanCopyRankV1;
typedef struct SglangCacheLoanRestoreRankV1 SglangCacheLoanRestoreRankV1;
typedef struct SglangCachePoolRankV1 SglangCachePoolRankV1;
typedef struct SglangCachePoolOptionsV1 SglangCachePoolOptionsV1;
typedef struct SglangCachePageV1 SglangCachePageV1;
typedef struct SglangCacheCheckpointV1 SglangCacheCheckpointV1;
typedef struct SglangCacheResidentV1 SglangCacheResidentV1;
typedef struct SglangCachePageRangeV1 SglangCachePageRangeV1;
typedef struct SglangCacheSlabViewV1 SglangCacheSlabViewV1;
typedef struct SglangCachePoolStatsV1 SglangCachePoolStatsV1;
typedef struct SglangSequenceCacheV1 SglangSequenceCacheV1;
#endif
#ifdef __cplusplus
inline constexpr int SGLANG_CACHE_ERROR = -1;
inline constexpr int SGLANG_CACHE_CAPACITY = -2;
inline constexpr int SGLANG_CACHE_BUSY = -3;
inline constexpr int SGLANG_CACHE_LOAN_ERROR = -4;
#else
enum {
    SGLANG_CACHE_ERROR = -1,
    SGLANG_CACHE_CAPACITY = -2,
    SGLANG_CACHE_BUSY = -3,
    SGLANG_CACHE_LOAN_ERROR = -4,
};
#endif
struct SglangCacheRefV1 {
    void* context;
    void (*retain)(void* context);
    void (*release)(void* context);
};
struct SglangCacheIdentityV1 {
    SglangStringV1 semantics;
    SglangStringV1 layout;
    uint64_t storage_owner;
};
#ifdef __cplusplus
using SglangCacheCompatibilityV1 = int32_t;
inline constexpr SglangCacheCompatibilityV1 SGLANG_CACHE_REBUILD = 0;
inline constexpr SglangCacheCompatibilityV1 SGLANG_CACHE_PRESERVE = 1;
inline constexpr int SGLANG_CACHE_MISS = 1;
inline constexpr int SGLANG_CACHE_DECLINED = 2;
#else
typedef int32_t SglangCacheCompatibilityV1;
enum {
    SGLANG_CACHE_REBUILD = 0,
    SGLANG_CACHE_PRESERVE = 1,
    SGLANG_CACHE_MISS = 1,
    SGLANG_CACHE_DECLINED = 2,
};
#endif
struct SglangCacheKeyRowV1 {
    int32_t token;
    int32_t position[3];
    int32_t feature_row;
    SglangStringV1 media_identity;
};
struct SglangCacheKeysInitV1 {
    SglangStringV1 domain;
    int32_t world_size;
    int32_t rank;
    int32_t kv_heads;
    int32_t target_layers;
    int32_t max_tokens;
    const int32_t* tokens;
    const SglangCacheKeyRowV1* rows;
    size_t row_count;
    int32_t token_count;
    int32_t next_position;
};
struct SglangCacheMemoryV1 {
    SglangCacheRefV1 owner;
    int (*available)(void* context, uint64_t* bytes, SglangErrorV1* error);
    int (*allocate)(void* context, size_t bytes, void** pointer, SglangErrorV1* error);
    void (*deallocate)(void* context, void* pointer);
    void (*quarantine)(void* context);
    int (*copy)(void* context, void* to, size_t to_pitch, const void* from, size_t from_pitch,
                size_t width, size_t height, void* stream, SglangErrorV1* error);
};
#ifdef __cplusplus
using SglangCacheLoanEvictV1 = void (*)(void* cache, size_t rank, const void* address,
                                        size_t bytes);
#else
typedef void (*SglangCacheLoanEvictV1)(void* cache, size_t rank, const void* address, size_t bytes);
#endif
struct SglangCacheLoanCopyRankV1 {
    void* destinations[4];
    const void* sources[4];
    size_t bytes[4];
    void* stream;
};
struct SglangCacheLoanMemoryV1 {
    uint32_t struct_size;
    SglangCacheRefV1 owner;
    void (*enter)(void* context);
    void (*leave)(void* context);
    void (*set_reclaimer)(void* context, void* cache, SglangCacheLoanEvictV1 evict);
    int (*try_allocate)(void* context, const size_t* bytes, void** pointers, SglangErrorV1* error);
    void (*release)(void* context, void* const* pointers);
    int (*copy_and_wait)(void* context, const SglangCacheLoanCopyRankV1* ranks, int32_t* complete,
                         SglangErrorV1* error);
    void (*quarantine)(void* context, void* const* pointers);
    uint64_t storage_owners[SGLANG_SEQUENCE_CACHE_MAX_RANKS];
    size_t rank_count;
};
struct SglangCacheLoanRestoreRankV1 {
    void* planes[4];
    void* stream;
};
struct SglangCachePoolRankV1 {
    SglangCacheMemoryV1 memory;
    size_t checkpoint_bytes[4];
    uint64_t storage_owner;
    int32_t device;
    int32_t kv_heads;
};
struct SglangCachePoolOptionsV1 {
    SglangCacheIdentityV1 identity;
    const SglangCachePoolRankV1* ranks;
    size_t rank_count;
    int32_t enabled;
    int32_t draft;
    int32_t lanes;
    int32_t max_pages;
    int32_t max_checkpoints;
    int32_t max_tokens;
    int32_t target_layers;
};
struct SglangCachePageV1 {
    const int32_t* id;
    SglangCacheLeaseV1* lease;
};
struct SglangCacheCheckpointV1 {
    void* data;
    size_t bytes[4];
    SglangCacheLeaseV1* lease;
};
struct SglangCacheResidentV1 {
    const SglangCachePageV1* gqa;
    size_t gqa_count;
    const SglangCachePageV1* draft;
    size_t draft_count;
    SglangCacheCheckpointV1 gdn[SGLANG_SEQUENCE_CACHE_MAX_RANKS];
    int32_t gqa_tokens;
    int32_t draft_rows;
    int32_t gdn_tokens;
    int32_t matched_gdn;
    int32_t gqa_private_from;
    int32_t draft_private_from;
};
struct SglangCachePageRangeV1 {
    const SglangCachePageV1* pages;
    size_t page_count;
    int32_t begin;
    int32_t end;
};
struct SglangCacheSlabViewV1 {
    uint8_t* key_payload;
    uint8_t* value_payload;
    uint8_t* key_scales;
    uint8_t* value_scales;
    int32_t page_count;
    int32_t kv_heads;
};
struct SglangCachePoolStatsV1 {
    size_t device_bytes;
    size_t draft_device_bytes;
    int32_t entries;
    int32_t pages;
    int32_t draft_pages;
    int32_t gqa_page_capacity;
    int32_t gdn_slot_capacity;
    uint64_t gqa_resident_hits;
    uint64_t gqa_resident_tokens;
    uint64_t gdn_resident_hits;
    uint64_t gdn_resident_tokens;
    uint64_t evictions;
};
#ifdef __cplusplus
using SglangCacheResidentResultV1 = void (*)(void* context, const SglangCacheResidentV1* result);
#else
typedef void (*SglangCacheResidentResultV1)(void* context, const SglangCacheResidentV1* result);
#endif
#ifndef __cplusplus
typedef struct SglangCacheCheckpointQueryV1 SglangCacheCheckpointQueryV1;
typedef struct SglangCacheHitV1 SglangCacheHitV1;
typedef struct SglangCachePageRequestV1 SglangCachePageRequestV1;
#endif
struct SglangCacheCheckpointQueryV1 {
    const SglangCacheKeysV1* const* keys;
    size_t count;
    int32_t maximum;
    int32_t exact;
};
struct SglangCacheHitV1 {
    int32_t gqa;
    int32_t matched_gdn;
    int32_t resident_gdn;
};
struct SglangCachePageRequestV1 {
    int32_t capacity;
    int32_t draft;
};
struct SglangSequenceCacheV1 {
    uint32_t struct_size;
    SglangCacheCompatibilityV1 (*compatibility)(const SglangCacheIdentityV1* previous,
                                                const SglangCacheIdentityV1* next);
    int (*create_keys)(void* context, const SglangCacheKeysInitV1* init, SglangCacheKeysV1** keys,
                       SglangErrorV1* error);
    int (*fork_keys)(const SglangCacheKeysV1* keys, SglangCacheKeysV1** copy, SglangErrorV1* error);
    void (*retain_keys)(const SglangCacheKeysV1* keys);
    void (*release_keys)(const SglangCacheKeysV1* keys);
    int (*append_key)(const SglangCacheKeysV1* keys, int32_t token, SglangErrorV1* error);
    int32_t (*tokens)(const SglangCacheKeysV1* keys, int32_t cacheable);
    int (*key)(const SglangCacheKeysV1* keys, int32_t end, char output[64], SglangErrorV1* error);
    int32_t (*matches_rank)(const SglangCacheKeysV1* keys, int32_t world_size, int32_t rank);
    int32_t (*same_prefix)(const SglangCacheKeysV1* first, const SglangCacheKeysV1* second,
                           int32_t end);
    int (*create_pool)(void* context, const SglangCachePoolOptionsV1* options,
                       SglangCachePoolV1** pool, SglangErrorV1* error);
    void (*release_pool)(SglangCachePoolV1* pool);
    int (*pool_identity)(const SglangCachePoolV1* pool, SglangCacheIdentityV1* identity);
    const SglangCacheSlabV1* (*pool_slab)(const SglangCachePoolV1* pool, int32_t draft);
    int (*pool_lookup)(const SglangCachePoolV1* pool, const SglangCacheKeysV1* const* keys,
                       size_t count, int32_t maximum, int32_t draft, void* result,
                       SglangCacheResidentResultV1 receive, SglangErrorV1* error);
    int (*pool_lookup_checkpoint)(const SglangCachePoolV1* pool, SglangCacheCheckpointQueryV1 query,
                                  void* result, SglangCacheResidentResultV1 receive,
                                  SglangErrorV1* error);
    int (*pool_commit_lookup)(const SglangCachePoolV1* pool, const SglangCacheKeysV1* const* keys,
                              size_t count, SglangCacheHitV1 hit, SglangErrorV1* error);
    int (*pool_reserve_pages)(const SglangCachePoolV1* pool, const SglangCacheResidentV1* hit,
                              SglangCachePageRequestV1 request, void* result,
                              SglangCacheResidentResultV1 receive, SglangErrorV1* error);
    int (*pool_reserve_checkpoint)(const SglangCachePoolV1* pool, void* result,
                                   SglangCacheResidentResultV1 receive, SglangErrorV1* error);
    int (*pool_publish_pages)(const SglangCachePoolV1* pool, const SglangCacheKeysV1* const* keys,
                              size_t count, const SglangCachePageRangeV1* range, int32_t draft,
                              SglangErrorV1* error);
    int (*pool_publish_checkpoint)(const SglangCachePoolV1* pool,
                                   const SglangCacheKeysV1* const* keys, size_t count, int32_t end,
                                   const SglangCacheCheckpointV1* checkpoints,
                                   SglangErrorV1* error);
    void (*pool_stats)(const SglangCachePoolV1* pool, SglangCachePoolStatsV1* result);
    int (*pool_reset)(const SglangCachePoolV1* pool, SglangErrorV1* error);
    void (*pool_quarantine)(const SglangCachePoolV1* pool);
    int (*slab_view)(const SglangCacheSlabV1* slab, int32_t rank, int32_t layer,
                     SglangCacheSlabViewV1* view, SglangErrorV1* error);
    int (*slab_copy_tail)(const SglangCacheSlabV1* slab, int32_t rank, int32_t destination,
                          int32_t source, int32_t rows, void* stream, SglangErrorV1* error);
    void (*retain_lease)(SglangCacheLeaseV1* lease);
    void (*release_lease)(SglangCacheLeaseV1* lease);
    int (*pool_set_checkpoint_loans)(const SglangCachePoolV1* pool,
                                     const SglangCacheLoanMemoryV1* memory, SglangErrorV1* error);
    int (*pool_restore_checkpoint_loan)(const SglangCachePoolV1* pool,
                                        SglangCacheCheckpointQueryV1 query, int32_t minimum,
                                        const SglangCacheLoanRestoreRankV1* ranks, int32_t* end,
                                        SglangErrorV1* error);
};
#ifdef __cplusplus
namespace sglang::cache {
SglangCapabilityV1 builtin();
}
#endif
#endif
