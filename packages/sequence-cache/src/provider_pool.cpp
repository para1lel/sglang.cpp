#include "sglang/sequence_cache/detail/provider_pool.h"

#include "sglang/sequence_cache/detail/provider_methods.h"

#include <algorithm>
#include <limits>

SglangCachePoolV1::SglangCachePoolV1(sglang::cache::Provider& provider,
                                     std::shared_ptr<sglang::cache::PoolStorage> storage)
    : ProviderRef(provider), storage(std::move(storage)) {
}

SglangCacheLeaseV1::SglangCacheLeaseV1(const SglangCachePoolV1& pool, Value value)
    : ProviderRef(pool.provider), storage(pool.storage), value(std::move(value)) {
}

namespace sglang::cache {
namespace {

bool equal(SglangStringV1 first, SglangStringV1 second) {
    return first.data != nullptr && second.data != nullptr && first.size != 0 &&
           first.size == second.size &&
           std::string_view(first.data, first.size) == std::string_view(second.data, second.size);
}

const PrefixSlab& slab_for(const SglangCacheSlabV1* slab) {
    return *reinterpret_cast<const PrefixSlab*>(slab);
}

}

SglangCacheCompatibilityV1 compatibility(const SglangCacheIdentityV1* previous,
                                         const SglangCacheIdentityV1* next) {
    const bool compatible =
        previous != nullptr && next != nullptr && previous->storage_owner != 0 &&
        previous->storage_owner == next->storage_owner && equal(previous->layout, next->layout) &&
        equal(previous->semantics, next->semantics);
    return compatible ? SGLANG_CACHE_PRESERVE : SGLANG_CACHE_REBUILD;
}

bool RankIdentity::operator==(const RankIdentity& other) const = default;

PoolIdentity::PoolIdentity(const SglangCachePoolOptionsV1& init)
    : semantics(string_view(init.identity.semantics)), layout(string_view(init.identity.layout)),
      storage_owner(init.identity.storage_owner),
      options{
          init.enabled,         init.draft,      init.lanes,         init.max_pages,
          init.max_checkpoints, init.max_tokens, init.target_layers,
      } {
    if (init.ranks == nullptr || init.rank_count == 0 ||
        init.rank_count > SGLANG_SEQUENCE_CACHE_MAX_RANKS)
        throw std::invalid_argument("Invalid sequence-cache rank count");
    ranks.reserve(init.rank_count);
    for (std::size_t index = 0; index < init.rank_count; ++index) {
        const auto& rank = init.ranks[index];
        RankIdentity identity{{}, rank.storage_owner, rank.device, rank.kv_heads};
        std::ranges::copy(rank.checkpoint_bytes, identity.checkpoint_bytes.begin());
        ranks.push_back(identity);
    }
}

SglangCacheIdentityV1 PoolIdentity::view() const {
    return {cache::view(semantics), cache::view(layout), storage_owner};
}

bool PoolIdentity::compatible(const PoolIdentity& other) const {
    const auto known = [](const auto& rank) { return rank.storage_owner != 0; };
    const auto first = view();
    const auto second = other.view();
    return compatibility(&first, &second) == SGLANG_CACHE_PRESERVE && options == other.options &&
           ranks == other.ranks && std::ranges::all_of(ranks, known);
}

PoolStorage::PoolStorage(PoolIdentity identity, const SglangCachePoolOptionsV1& options)
    : identity(std::move(identity)), residency(options) {
}

int create_pool(void* context, const SglangCachePoolOptionsV1* options, SglangCachePoolV1** result,
                SglangErrorV1* error) try {
    if (context == nullptr || options == nullptr || result == nullptr)
        throw std::invalid_argument("Missing sequence-cache pool arguments");
    auto& provider = *static_cast<Provider*>(context);
    PoolIdentity identity(*options);
    const std::scoped_lock lock(provider.mutex);
    auto& parked = provider.parked;
    if (parked && parked.use_count() == 1 && parked->identity.compatible(identity)) {
        auto pool = std::make_unique<SglangCachePoolV1>(provider, parked);
        parked->residency.resume();
        parked.reset();
        *result = pool.release();
        return 0;
    }
    parked.reset();
    *result = new SglangCachePoolV1(provider,
                                    std::make_shared<PoolStorage>(std::move(identity), *options));
    return 0;
} catch (...) {
    return current_failure(error);
}

void release_pool(SglangCachePoolV1* pool) {
    if (pool == nullptr)
        return;
    const std::unique_ptr<SglangCachePoolV1> owner(pool);
    const std::scoped_lock lock(owner->provider.mutex);
    auto& storage = owner->storage;
    if (storage->residency.pause() && !storage->quarantined &&
        storage->identity.compatible(storage->identity))
        owner->provider.parked = std::move(storage);
}

int pool_identity(const SglangCachePoolV1* pool, SglangCacheIdentityV1* identity) {
    if (pool == nullptr || identity == nullptr)
        return SGLANG_CACHE_ERROR;
    *identity = pool->storage->identity.view();
    return 0;
}

const SglangCacheSlabV1* pool_slab(const SglangCachePoolV1* pool, int32_t draft) {
    const auto& residency = pool->storage->residency;
    return reinterpret_cast<const SglangCacheSlabV1*>(
        (draft != 0 ? residency.draft() : residency.target()).get());
}

void pool_notify(const SglangCachePoolV1* pool) {
    pool->storage->residency.notify_released();
}

void pool_wait_checkpoint(const SglangCachePoolV1* pool) {
    pool->storage->residency.wait_for_checkpoint();
}

void pool_stats(const SglangCachePoolV1* pool, SglangCachePoolStatsV1* result) {
    pool->storage->residency.stats(*result);
}

int pool_reset(const SglangCachePoolV1* pool, SglangErrorV1* error) try {
    pool->storage->residency.reset();
    return 0;
} catch (...) {
    return current_failure(error);
}

void pool_quarantine(const SglangCachePoolV1* pool) {
    pool->storage->residency.quarantine();
    pool->storage->quarantined = true;
}

int slab_view(const SglangCacheSlabV1* slab, int32_t rank, int32_t layer,
              SglangCacheSlabViewV1* result, SglangErrorV1* error) try {
    if (slab == nullptr || result == nullptr)
        throw std::invalid_argument("Missing sequence-cache slab view arguments");
    *result = slab_for(slab).cache({rank, layer});
    return 0;
} catch (...) {
    return current_failure(error);
}

int slab_copy_tail(const SglangCacheSlabV1* slab, int32_t rank, int32_t destination, int32_t source,
                   int32_t rows, void* stream, SglangErrorV1* error) try {
    if (slab == nullptr)
        throw std::invalid_argument("Missing sequence-cache slab");
    slab_for(slab).copy_tail(rank, {destination, source, rows}, stream);
    return 0;
} catch (...) {
    return current_failure(error);
}

void retain_lease(SglangCacheLeaseV1* lease) {
    lease->refs.fetch_add(1, std::memory_order_relaxed);
}

void release_lease(SglangCacheLeaseV1* lease) {
    if (lease != nullptr && lease->refs.fetch_sub(1, std::memory_order_acq_rel) == 1)
        delete lease;
}

}
