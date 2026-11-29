#include "sglang/sequence_cache/detail/provider.h"

#include "sglang/sequence_cache/detail/provider_methods.h"

#include <algorithm>
#include <limits>

SglangLmCacheV1::SglangLmCacheV1(sglang::cache::Provider& provider,
                                 std::shared_ptr<sglang::cache::LmCacheGroup> cache)
    : ProviderRef(provider), cache(std::move(cache)) {
}

namespace sglang::cache {
namespace {

const LmCacheGroup& group_for(const SglangLmCacheV1* cache) {
    if (cache == nullptr)
        throw std::invalid_argument("Missing LMCache handle");
    return *cache->cache;
}

const PrefixCacheKeys* key_for(const SglangLmCacheV1* cache, const SglangCacheKeysV1* keys) {
    if (keys == nullptr || &keys->provider != &cache->provider)
        throw std::invalid_argument("LMCache keys belong to a different provider");
    return keys->keys.get();
}

void receive_read(void* result, SglangCacheReadResultV1 receive, const PrefixCacheRead& read) {
    std::vector<SglangCacheEndpointV1> endpoints;
    endpoints.reserve(read.matched_gdn_endpoints.size());
    for (const auto end : read.matched_gdn_endpoints) {
        const auto draft = std::ranges::binary_search(read.draft_ready_gdn_endpoints, end);
        endpoints.push_back({end, static_cast<int32_t>(draft)});
    }
    const SglangCacheReadV1 view{
        read.matched_gqa,  read.matched_gdn,   read.usable_gqa,  read.usable_gdn,
        read.usable_draft, read.matched_draft, endpoints.data(), endpoints.size(),
    };
    receive(result, &view);
}

void receive_detail(void* result, SglangCacheReadResultV1 receive,
                    const LmCachePrefixDetail& detail) {
    std::vector<SglangCacheEndpointV1> endpoints;
    endpoints.reserve(detail.endpoints.size());
    for (const auto& endpoint : detail.endpoints)
        endpoints.push_back({endpoint.end, static_cast<int32_t>(endpoint.draft)});
    const SglangCacheReadV1 view{
        .matched_gqa = detail.gqa,
        .matched_gdn = 0,
        .usable_gqa = 0,
        .usable_gdn = 0,
        .usable_draft = 0,
        .matched_draft = detail.draft,
        .endpoints = endpoints.data(),
        .endpoint_count = endpoints.size(),
    };
    receive(result, &view);
}

void copy_receipt(SglangCacheReceiptV1* output, const LmCacheReceipt& receipt) {
    if (output == nullptr)
        return;
    std::ranges::copy(receipt.bytes, output->bytes);
    output->gqa_written_tokens = receipt.gqa_written_tokens;
}

const PrefixDeviceTransfer* transfer_view(const PrefixDeviceTransfer* transfer) {
    require(
        transfer != nullptr &&
            (transfer->allocation_count == 0 || (transfer->allocations != nullptr)) &&
            (transfer->retention_endpoint_count == 0 ||
             (transfer->retention_endpoints != nullptr)) &&
            (transfer->gqa.physical_page_count == 0 || (transfer->gqa.physical_pages != nullptr)) &&
            (transfer->draft.physical_page_count == 0 ||
             (transfer->draft.physical_pages != nullptr)),
        "Incomplete LMCache transfer");
    return transfer;
}

}

int create_lmcache(void* context, const SglangLmCacheConfigV1* config, SglangLmCacheV1** result,
                   SglangErrorV1* error) try {
    if (context == nullptr || config == nullptr || result == nullptr)
        throw std::invalid_argument("Missing LMCache construction arguments");
    require(config->world_size > 0 && config->world_size <= SGLANG_SEQUENCE_CACHE_MAX_RANKS,
            "Invalid LMCache world size");
    LmCacheConfig native{
        std::string(string_view(config->endpoint)),
        std::string(string_view(config->name_space)),
        config->timeout_ms,
    };
    *result =
        new SglangLmCacheV1(*static_cast<Provider*>(context),
                            std::make_shared<LmCacheGroup>(std::move(native), config->world_size));
    return 0;
} catch (...) {
    return current_failure(error);
}

void retain_lmcache(const SglangLmCacheV1* cache) {
    cache->refs.fetch_add(1, std::memory_order_relaxed);
}

void release_lmcache(const SglangLmCacheV1* cache) {
    if (cache != nullptr && cache->refs.fetch_sub(1, std::memory_order_acq_rel) == 1)
        delete cache;
}

int32_t lmcache_world_size(const SglangLmCacheV1* cache) {
    return cache->cache->world_size();
}

int lmcache_ready(const SglangLmCacheV1* cache, const SglangCacheDeviceV1* devices, size_t count,
                  int32_t* ready, SglangErrorV1* error) try {
    const auto& client = group_for(cache).client();
    require(ready != nullptr && (count == 0 || devices != nullptr), "Missing LMCache devices");
    std::vector<std::array<std::uint8_t, 16>> uuids(count);
    for (std::size_t rank = 0; rank < count; ++rank)
        std::ranges::copy(devices[rank].uuid, uuids[rank].begin());
    *ready = static_cast<int32_t>(client.ready(uuids));
    return 0;
} catch (...) {
    return current_failure(error);
}

int lmcache_lookup(const SglangLmCacheV1* cache, const SglangLmCacheKeyV1* keys, size_t count,
                   uint8_t* found, SglangErrorV1* error) try {
    const auto& client = group_for(cache).client();
    require(count == 0 || (keys != nullptr && found != nullptr), "Missing LMCache lookup keys");
    std::vector<LmCacheKey> native;
    native.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
        native.push_back({
            static_cast<LmCacheFamily>(keys[index].family),
            std::string(string_view(keys[index].identity)),
        });
    }
    const auto hits = client.lookup(native);
    std::ranges::copy(hits, found);
    return 0;
} catch (...) {
    return current_failure(error);
}

int lmcache_lookup_prefix(const SglangLmCacheV1* cache, SglangCacheLookupV1 query, void* result,
                          SglangCacheReadResultV1 receive, SglangErrorV1* error) try {
    const auto [keys, count, maximum, draft, group] = query;
    const auto& io = group_for(cache);
    require(keys != nullptr && receive != nullptr && count > 0 &&
                count <= SGLANG_SEQUENCE_CACHE_MAX_RANKS && (group != 0 || count == 1),
            "Invalid LMCache prefix lookup arguments");
    if (group == 0) {
        receive_detail(result, receive,
                       io.client().lookup_prefix(*key_for(cache, keys[0]), draft != 0));
        return 0;
    }
    std::vector<const PrefixCacheKeys*> native;
    native.reserve(count);
    for (std::size_t rank = 0; rank < count; ++rank)
        native.push_back(key_for(cache, keys[rank]));
    receive_read(result, receive, io.lookup_prefix(native, maximum, draft != 0));
    return 0;
} catch (...) {
    return current_failure(error);
}

int lmcache_prepare(const SglangLmCacheV1* cache, SglangCacheRankV1 rank, int32_t rank_index,
                    void* result, SglangCacheBytesV1 receive, SglangErrorV1* error) try {
    const auto& group = group_for(cache);
    require(receive != nullptr, "Missing LMCache metadata receiver");
    const auto& keys = *key_for(cache, rank.keys);
    const auto& transfer = *transfer_view(rank.transfer);
    const auto metadata = rank_index < 0 ? group.client().prepare_store(keys, transfer)
                                         : group.prepare_store(rank_index, keys, transfer);
    receive(result, view(metadata));
    return 0;
} catch (...) {
    return current_failure(error);
}

int lmcache_store_prepared(const SglangLmCacheV1* cache, SglangStringV1 metadata, int stop_fd,
                           SglangCacheStatusV1* status, SglangCacheReceiptV1* receipt,
                           SglangErrorV1* error) try {
    require(status != nullptr, "Missing LMCache store status output");
    LmCacheReceipt native;
    *status = static_cast<SglangCacheStatusV1>(group_for(cache).client().store_prepared(
        string_view(metadata), receipt != nullptr ? &native : nullptr, stop_fd));
    copy_receipt(receipt, native);
    return 0;
} catch (...) {
    return current_failure(error);
}

int lmcache_transfer(const SglangLmCacheV1* cache, SglangCacheRankedTransferV1 request,
                     SglangCacheTransferResultV1 result, SglangErrorV1* error) try {
    const auto [ranks, count, store, group, stop_fd] = request;
    const auto [status, receipt, per_rank] = result;
    const auto& io = group_for(cache);
    require(status != nullptr && ranks != nullptr && count > 0 &&
                count <= SGLANG_SEQUENCE_CACHE_MAX_RANKS && (group != 0 || count == 1),
            "Invalid LMCache rank transfer arguments");
    LmCacheReceipt total;
    if (group == 0) {
        const auto& keys = *key_for(cache, ranks[0].keys);
        const auto& view = *transfer_view(ranks[0].transfer);
        const auto& client = io.client();
        *status = static_cast<SglangCacheStatusV1>(
            store != 0 ? client.store_prepared(client.prepare_store(keys, view), &total, stop_fd)
                       : client.retrieve(keys, view, &total, stop_fd));
    } else {
        std::vector<const PrefixCacheKeys*> keys;
        std::vector<const PrefixDeviceTransfer*> views;
        keys.reserve(count);
        views.reserve(count);
        for (std::size_t rank = 0; rank < count; ++rank) {
            keys.push_back(key_for(cache, ranks[rank].keys));
            views.push_back(transfer_view(ranks[rank].transfer));
        }
        std::vector<LmCacheReceipt> receipts;
        auto* each = per_rank != nullptr ? &receipts : nullptr;
        *status = static_cast<SglangCacheStatusV1>(
            store != 0 ? io.store(keys, views, &total, each, stop_fd)
                       : io.retrieve(keys, views, &total, each, stop_fd));
        for (std::size_t rank = 0; rank < receipts.size(); ++rank)
            copy_receipt(&per_rank[rank], receipts[rank]);
    }
    copy_receipt(receipt, total);
    return 0;
} catch (...) {
    return current_failure(error);
}

void lmcache_metrics(const SglangLmCacheV1* cache, SglangLmCacheMetricsV1* metrics) {
    if (cache == nullptr || metrics == nullptr)
        return;
    *metrics = {};
    try {
        const auto native = cache->cache->store_metrics();
        metrics->pending = native.pending;
        metrics->stores = native.stores;
        metrics->declined = native.declined;
        metrics->errors = native.errors;
        metrics->elapsed_ns = native.elapsed_ns;
        metrics->gqa_written_tokens = native.gqa_written_tokens;
        std::ranges::copy(native.bytes, metrics->bytes);
        std::ranges::copy(native.rank_stores, metrics->rank_stores);
        for (std::size_t rank = 0; rank < native.rank_bytes.size(); ++rank)
            std::ranges::copy(native.rank_bytes[rank], metrics->rank_bytes[rank]);
    } catch (const std::bad_alloc&) {
        metrics->errors = 1;
    }
}

int lmcache_reset(const SglangLmCacheV1* cache, SglangErrorV1* error) try {
    group_for(cache).client().reset();
    return 0;
} catch (...) {
    return current_failure(error);
}

}
