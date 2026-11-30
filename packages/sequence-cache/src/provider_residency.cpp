#include "sglang/sequence_cache/detail/provider_pool.h"

#include "sglang/sequence_cache/detail/provider_methods.h"

#include <algorithm>
#include <limits>

namespace sglang::cache {
namespace {

struct ReleaseLease {
    void operator()(SglangCacheLeaseV1* lease) const;
};

void ReleaseLease::operator()(SglangCacheLeaseV1* lease) const {
    release_lease(lease);
}

using Lease = std::unique_ptr<SglangCacheLeaseV1, ReleaseLease>;

PrefixRankKeys rank_keys(const SglangCachePoolV1& pool, const SglangCacheKeysV1* const* keys,
                         std::size_t count) {
    if (keys == nullptr || count != pool.storage->identity.ranks.size())
        throw std::invalid_argument("Missing resident prefix rank keys");
    PrefixRankKeys result;
    result.reserve(count);
    for (std::size_t rank = 0; rank < count; ++rank) {
        if (keys[rank] == nullptr || &keys[rank]->provider != &pool.provider)
            throw std::invalid_argument("Resident prefix keys belong to a different provider");
        result.push_back(keys[rank]->keys);
    }
    return result;
}

std::shared_ptr<const LmCacheGroup> cache_io(const SglangCachePoolV1& pool,
                                             const SglangLmCacheV1* cache) {
    if (cache == nullptr)
        return {};
    require(&cache->provider == &pool.provider, "Resident LMCache belongs to a different provider");
    return cache->cache;
}

std::vector<SglangCachePageV1> export_pages(const SglangCachePoolV1& pool, const PrefixPages& pages,
                                            std::vector<Lease>& leases) {
    std::vector<SglangCachePageV1> result;
    result.reserve(pages.size());
    for (const auto& page : pages) {
        Lease lease(new SglangCacheLeaseV1(pool, page));
        result.push_back({page.get(), lease.get()});
        leases.push_back(std::move(lease));
    }
    return result;
}

void receive_read(const SglangCachePoolV1& pool, const ResidentPrefixRead& read, void* result,
                  SglangCacheResidentResultV1 receive) {
    if (receive == nullptr)
        throw std::invalid_argument("Missing resident prefix result receiver");
    std::vector<Lease> leases;
    leases.reserve(read.gqa.size() + read.draft.size() + read.gdn.size());
    const auto gqa = export_pages(pool, read.gqa, leases);
    const auto draft = export_pages(pool, read.draft, leases);
    SglangCacheResidentV1 view{
        gqa.data(),
        gqa.size(),
        draft.data(),
        draft.size(),
        {},
        read.gqa_tokens,
        read.draft_rows,
        read.gdn_tokens,
        read.matched_gdn,
        read.gqa_private_from,
        read.draft_private_from,
    };
    for (std::size_t rank = 0; rank < read.gdn.size(); ++rank) {
        const auto& checkpoint = read.gdn[rank];
        if (checkpoint == nullptr)
            continue;
        Lease lease(new SglangCacheLeaseV1(pool, checkpoint));
        view.gdn[rank].data = checkpoint->data;
        std::ranges::copy(checkpoint->bytes, view.gdn[rank].bytes);
        view.gdn[rank].lease = lease.get();
        leases.push_back(std::move(lease));
    }
    receive(result, &view);
}

const SglangCacheLeaseV1& local_lease(const SglangCachePoolV1& pool,
                                      const SglangCacheLeaseV1* lease) {
    if (lease == nullptr || lease->storage != pool.storage)
        throw std::invalid_argument("Resident allocation belongs to a different pool");
    return *lease;
}

PrefixPages import_pages(const SglangCachePoolV1& pool, const SglangCachePageV1* pages,
                         std::size_t count) {
    if (count != 0 && pages == nullptr)
        throw std::invalid_argument("Missing resident prefix pages");
    PrefixPages result;
    result.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
        const auto& lease = local_lease(pool, pages[index].lease);
        const auto* page = std::get_if<PrefixPage>(&lease.value);
        if (page == nullptr || page->get() != pages[index].id)
            throw std::invalid_argument("Invalid resident prefix page lease");
        result.push_back(*page);
    }
    return result;
}

PrefixSnapshots import_snapshots(const SglangCachePoolV1& pool,
                                 const SglangCacheCheckpointV1* checkpoints) {
    if (checkpoints == nullptr)
        throw std::invalid_argument("Missing resident prefix checkpoints");
    PrefixSnapshots result;
    for (std::size_t rank = 0; rank < pool.storage->identity.ranks.size(); ++rank) {
        const auto& lease = local_lease(pool, checkpoints[rank].lease);
        const auto* checkpoint = std::get_if<std::shared_ptr<Checkpoint>>(&lease.value);
        if (checkpoint == nullptr || (*checkpoint)->data != checkpoints[rank].data)
            throw std::invalid_argument("Invalid resident prefix checkpoint lease");
        result[rank] = *checkpoint;
    }
    return result;
}

int pages_for(int tokens) {
    return ((tokens - 1) / mxfp8_page_size) + 1;
}

}

int pool_lookup(const SglangCachePoolV1* pool, const SglangCacheKeysV1* const* keys, size_t count,
                int32_t maximum, int32_t draft, void* result, SglangCacheResidentResultV1 receive,
                SglangErrorV1* error) try {
    if (pool == nullptr)
        throw std::invalid_argument("Missing resident prefix pool");
    const auto native =
        pool->storage->residency.lookup(rank_keys(*pool, keys, count), maximum, draft != 0);
    receive_read(*pool, native, result, receive);
    return 0;
} catch (...) {
    return current_failure(error);
}

int pool_lookup_checkpoint(const SglangCachePoolV1* pool, SglangCacheCheckpointQueryV1 query,
                           void* result, SglangCacheResidentResultV1 receive,
                           SglangErrorV1* error) try {
    const auto [keys, count, maximum, exact] = query;
    if (pool == nullptr)
        throw std::invalid_argument("Missing resident prefix pool");
    auto& residency = pool->storage->residency;
    const auto ranked = rank_keys(*pool, keys, count);
    ResidentPrefixRead native;
    if (exact != 0) {
        native.gdn = residency.find_checkpoint(ranked, maximum);
        native.gdn_tokens = native.gdn.front() ? maximum : 0;
    } else {
        native.gdn = residency.lookup_checkpoint(ranked, maximum, native.gdn_tokens);
    }
    receive_read(*pool, native, result, receive);
    return 0;
} catch (...) {
    return current_failure(error);
}

int pool_commit_lookup(const SglangCachePoolV1* pool, const SglangCacheKeysV1* const* keys,
                       size_t count, SglangCacheHitV1 hit, SglangErrorV1* error) try {
    const auto [gqa, matched_gdn, resident_gdn] = hit;
    if (pool == nullptr || gqa < 0 || matched_gdn < 0)
        throw std::invalid_argument("Invalid resident prefix hit");
    ResidentPrefixRead native;
    native.gqa_tokens = gqa;
    native.matched_gdn = matched_gdn;
    pool->storage->residency.commit_lookup(native, rank_keys(*pool, keys, count), resident_gdn);
    return 0;
} catch (...) {
    return current_failure(error);
}

int pool_reserve_pages(const SglangCachePoolV1* pool, const SglangCacheResidentV1* hit,
                       SglangCachePageRequestV1 request, void* result,
                       SglangCacheResidentResultV1 receive, SglangErrorV1* error) try {
    const auto [capacity, draft] = request;
    if (pool == nullptr || hit == nullptr || capacity <= 0 ||
        capacity > std::numeric_limits<int>::max() - mxfp8_page_size)
        throw std::invalid_argument("Invalid resident page reservation");
    const auto draft_wanted = draft != 0;
    const auto* page_views = draft_wanted ? hit->draft : hit->gqa;
    const auto count = draft_wanted ? hit->draft_count : hit->gqa_count;
    const auto rows = draft_wanted ? hit->draft_private_from : hit->gqa_private_from;
    const auto shared = std::min(rows / mxfp8_page_size, pages_for(capacity));
    require(rows >= 0 && static_cast<std::size_t>(shared) <= count,
            "Resident prefix hit requires more pages than supplied");
    ResidentPrefixRead native;
    auto& pages = draft_wanted ? native.draft : native.gqa;
    auto& restored = draft_wanted ? native.draft_private_from : native.gqa_private_from;
    pages = import_pages(*pool, page_views, shared);
    restored = rows;
    pages = pool->storage->residency.reserve_pages(native, capacity, draft_wanted);
    receive_read(*pool, native, result, receive);
    return 0;
} catch (...) {
    return current_failure(error);
}

int pool_reserve_checkpoint(const SglangCachePoolV1* pool, int32_t* pending, void* result,
                            SglangCacheResidentResultV1 receive, SglangErrorV1* error) try {
    if (pool == nullptr)
        throw std::invalid_argument("Missing resident prefix pool");
    ResidentPrefixRead native;
    bool transfer_pending = false;
    native.gdn = pool->storage->residency.reserve_checkpoint(pending != nullptr ? &transfer_pending
                                                                                : nullptr);
    if (pending != nullptr)
        *pending = static_cast<int32_t>(transfer_pending);
    receive_read(*pool, native, result, receive);
    return 0;
} catch (...) {
    return current_failure(error);
}

int pool_publish_pages(const SglangCachePoolV1* pool, const SglangCacheKeysV1* const* keys,
                       size_t count, const SglangLmCacheV1* cache,
                       const SglangCachePageRangeV1* range, int32_t draft, int32_t backed,
                       SglangErrorV1* error) try {
    if (pool == nullptr || range == nullptr || range->begin < 0 || range->end <= range->begin ||
        range->end > std::numeric_limits<int>::max() - mxfp8_page_size)
        throw std::invalid_argument("Invalid resident prefix page range");
    const auto page_count = pages_for(range->end) - (range->begin / mxfp8_page_size);
    require(static_cast<std::size_t>(page_count) == range->page_count,
            "Wrong resident prefix page range size");
    auto pages = import_pages(*pool, range->pages, page_count);
    pool->storage->residency.publish_pages(rank_keys(*pool, keys, count), cache_io(*pool, cache),
                                           {pages.data(), range->begin, range->end}, draft != 0,
                                           backed != 0);
    return 0;
} catch (...) {
    return current_failure(error);
}

int pool_publish_checkpoint(const SglangCachePoolV1* pool, const SglangCacheKeysV1* const* keys,
                            size_t count, const SglangLmCacheV1* cache, int32_t end,
                            const SglangCacheCheckpointV1* checkpoints, int32_t backed,
                            SglangErrorV1* error) try {
    if (pool == nullptr)
        throw std::invalid_argument("Missing resident prefix pool");
    pool->storage->residency.publish_checkpoint(rank_keys(*pool, keys, count),
                                                cache_io(*pool, cache), end,
                                                import_snapshots(*pool, checkpoints), backed != 0);
    return 0;
} catch (...) {
    return current_failure(error);
}

int pool_set_checkpoint_loans(const SglangCachePoolV1* pool, const SglangCacheLoanMemoryV1* memory,
                              SglangErrorV1* error) try {
    if (pool == nullptr)
        throw std::invalid_argument("Missing resident prefix pool");
    if (memory != nullptr) {
        const auto& ranks = pool->storage->identity.ranks;
        if (memory->struct_size < sizeof(SglangCacheLoanMemoryV1) ||
            memory->rank_count != ranks.size())
            return SGLANG_CACHE_DECLINED;
        for (std::size_t rank = 0; rank < ranks.size(); ++rank) {
            if (ranks[rank].storage_owner == 0 ||
                memory->storage_owners[rank] != ranks[rank].storage_owner)
                return SGLANG_CACHE_DECLINED;
        }
    }
    return pool->storage->residency.set_checkpoint_loans(memory) ? 0 : SGLANG_CACHE_DECLINED;
} catch (...) {
    return current_failure(error);
}

int pool_restore_checkpoint_loan(const SglangCachePoolV1* pool, SglangCacheCheckpointQueryV1 query,
                                 int32_t minimum, const SglangCacheLoanRestoreRankV1* ranks,
                                 int32_t* end, SglangErrorV1* error) try {
    if (end == nullptr)
        throw std::invalid_argument("Missing checkpoint loan endpoint output");
    *end = 0;
    if (pool == nullptr || ranks == nullptr || minimum < 0 || query.exact != 0)
        throw std::invalid_argument("Invalid checkpoint loan restore arguments");
    *end = pool->storage->residency.restore_checkpoint_loan(
        rank_keys(*pool, query.keys, query.count), query.maximum, minimum, ranks);
    return 0;
} catch (...) {
    return current_failure(error);
}
}
