#pragma once

#include "sglang/sequence_cache_api.h"

namespace sglang::cache {

SglangCacheCompatibilityV1 compatibility(const SglangCacheIdentityV1* previous,
                                         const SglangCacheIdentityV1* next);
int create_keys(void* context, const SglangCacheKeysInitV1* init, SglangCacheKeysV1** result,
                SglangErrorV1* error);
int fork_keys(const SglangCacheKeysV1* keys, SglangCacheKeysV1** result, SglangErrorV1* error);
void retain_keys(const SglangCacheKeysV1* keys);
void release_keys(const SglangCacheKeysV1* keys);
int append_key(const SglangCacheKeysV1* keys, int32_t token, SglangErrorV1* error);
int32_t tokens(const SglangCacheKeysV1* keys, int32_t cacheable);
int key(const SglangCacheKeysV1* keys, int32_t end, char output[64], SglangErrorV1* error);
int32_t matches_rank(const SglangCacheKeysV1* keys, int32_t world_size, int32_t rank);
int32_t same_prefix(const SglangCacheKeysV1* first, const SglangCacheKeysV1* second, int32_t end);
int create_lmcache(void* context, const SglangLmCacheConfigV1* config, SglangLmCacheV1** result,
                   SglangErrorV1* error);
void retain_lmcache(const SglangLmCacheV1* cache);
void release_lmcache(const SglangLmCacheV1* cache);
int lmcache_ready(const SglangLmCacheV1* cache, const SglangCacheDeviceV1* devices, size_t count,
                  int32_t* ready, SglangErrorV1* error);
int lmcache_lookup(const SglangLmCacheV1* cache, const SglangLmCacheKeyV1* keys, size_t count,
                   uint8_t* found, SglangErrorV1* error);
int lmcache_lookup_prefix(const SglangLmCacheV1* cache, SglangCacheLookupV1 query, void* result,
                          SglangCacheReadResultV1 receive, SglangErrorV1* error);
int lmcache_prepare(const SglangLmCacheV1* cache, SglangCacheRankV1 rank, int32_t rank_index,
                    void* result, SglangCacheBytesV1 receive, SglangErrorV1* error);
int lmcache_store_prepared(const SglangLmCacheV1* cache, SglangStringV1 metadata, int stop_fd,
                           SglangCacheStatusV1* status, SglangCacheReceiptV1* receipt,
                           SglangErrorV1* error);
int lmcache_transfer(const SglangLmCacheV1* cache, SglangCacheRankedTransferV1 request,
                     SglangCacheTransferResultV1 result, SglangErrorV1* error);
void lmcache_metrics(const SglangLmCacheV1* cache, SglangLmCacheMetricsV1* metrics);
int lmcache_reset(const SglangLmCacheV1* cache, SglangErrorV1* error);
int32_t lmcache_world_size(const SglangLmCacheV1* cache);
int create_pool(void* context, const SglangCachePoolOptionsV1* options, SglangCachePoolV1** result,
                SglangErrorV1* error);
void release_pool(SglangCachePoolV1* pool);
int pool_identity(const SglangCachePoolV1* pool, SglangCacheIdentityV1* identity);
const SglangCacheSlabV1* pool_slab(const SglangCachePoolV1* pool, int32_t draft);
int pool_lookup(const SglangCachePoolV1* pool, const SglangCacheKeysV1* const* keys, size_t count,
                int32_t maximum, int32_t draft, void* result, SglangCacheResidentResultV1 receive,
                SglangErrorV1* error);
int pool_lookup_checkpoint(const SglangCachePoolV1* pool, SglangCacheCheckpointQueryV1 query,
                           void* result, SglangCacheResidentResultV1 receive, SglangErrorV1* error);
int pool_commit_lookup(const SglangCachePoolV1* pool, const SglangCacheKeysV1* const* keys,
                       size_t count, SglangCacheHitV1 hit, SglangErrorV1* error);
int pool_reserve_pages(const SglangCachePoolV1* pool, const SglangCacheResidentV1* hit,
                       SglangCachePageRequestV1 request, void* result,
                       SglangCacheResidentResultV1 receive, SglangErrorV1* error);
int pool_reserve_checkpoint(const SglangCachePoolV1* pool, int32_t* pending, void* result,
                            SglangCacheResidentResultV1 receive, SglangErrorV1* error);
void pool_notify(const SglangCachePoolV1* pool);
void pool_wait_checkpoint(const SglangCachePoolV1* pool);
int pool_publish_pages(const SglangCachePoolV1* pool, const SglangCacheKeysV1* const* keys,
                       size_t count, const SglangLmCacheV1* cache,
                       const SglangCachePageRangeV1* range, int32_t draft, int32_t backed,
                       SglangErrorV1* error);
int pool_publish_checkpoint(const SglangCachePoolV1* pool, const SglangCacheKeysV1* const* keys,
                            size_t count, const SglangLmCacheV1* cache, int32_t end,
                            const SglangCacheCheckpointV1* checkpoints, int32_t backed,
                            SglangErrorV1* error);
void pool_stats(const SglangCachePoolV1* pool, SglangCachePoolStatsV1* result);
int pool_reset(const SglangCachePoolV1* pool, SglangErrorV1* error);
void pool_quarantine(const SglangCachePoolV1* pool);
int slab_view(const SglangCacheSlabV1* slab, int32_t rank, int32_t layer,
              SglangCacheSlabViewV1* result, SglangErrorV1* error);
int slab_copy_tail(const SglangCacheSlabV1* slab, int32_t rank, int32_t destination, int32_t source,
                   int32_t rows, void* stream, SglangErrorV1* error);
void retain_lease(SglangCacheLeaseV1* lease);
void release_lease(SglangCacheLeaseV1* lease);
int pool_set_checkpoint_loans(const SglangCachePoolV1* pool, const SglangCacheLoanMemoryV1* memory,
                              SglangErrorV1* error);
int pool_restore_checkpoint_loan(const SglangCachePoolV1* pool, SglangCacheCheckpointQueryV1 query,
                                 int32_t minimum, const SglangCacheLoanRestoreRankV1* ranks,
                                 int32_t* end, SglangErrorV1* error);
}
