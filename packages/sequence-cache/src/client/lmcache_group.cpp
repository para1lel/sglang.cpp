#include "sglang/runtime/cache/lmcache_group.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <utility>

namespace sglang::decoder {
namespace {

void receive_bytes(void* result, SglangStringV1 value) {
    static_cast<std::string*>(result)->assign(value.data, value.size);
}

void receive_read(void* result, const SglangCacheReadV1* value) {
    auto& read = *static_cast<PrefixCacheRead*>(result);
    read.matched_gqa = value->matched_gqa;
    read.matched_gdn = value->matched_gdn;
    read.usable_gqa = value->usable_gqa;
    read.usable_gdn = value->usable_gdn;
    read.usable_draft = value->usable_draft;
    read.matched_draft = value->matched_draft;
    read.matched_gdn_endpoints.reserve(value->endpoint_count);
    for (std::size_t index = 0; index < value->endpoint_count; ++index) {
        const auto& endpoint = value->endpoints[index];
        read.matched_gdn_endpoints.push_back(endpoint.end);
        if (endpoint.draft != 0)
            read.draft_ready_gdn_endpoints.push_back(endpoint.end);
    }
}

const SglangCacheKeysV1* key_handle(const PrefixCacheKeys* keys, SglangCapabilityV1 binding) {
    if (keys == nullptr || keys->binding().api != binding.api ||
        keys->binding().context != binding.context) {
        throw std::invalid_argument("Missing or invalid LMCache rank key provider");
    }
    return keys->handle();
}

using RankHandles = std::array<const SglangCacheKeysV1*, SGLANG_SEQUENCE_CACHE_MAX_RANKS>;

RankHandles rank_keys(const std::vector<const PrefixCacheKeys*>& keys, int world,
                      SglangCapabilityV1 binding) {
    if (keys.size() != static_cast<std::size_t>(world))
        throw std::invalid_argument("LMCache rank key count mismatch");
    RankHandles result{};
    for (std::size_t rank = 0; rank < keys.size(); ++rank)
        result[rank] = key_handle(keys[rank], binding);
    return result;
}

void copy_receipt(LmCacheReceipt& receipt, const SglangCacheReceiptV1& value) {
    std::ranges::copy(value.bytes, receipt.bytes.begin());
    receipt.gqa_written_tokens = value.gqa_written_tokens;
}

}

LmCacheGroup::LmCacheGroup(LmCacheClient client) : client_(std::move(client)), world_size_(1) {
}

LmCacheGroup::LmCacheGroup(LmCacheConfig config, int world_size, SglangCapabilityV1 binding)
    : client_(std::move(config), world_size, binding), world_size_(world_size) {
}

LmCacheGroup::LmCacheGroup(const SglangLmCacheV1* cache, SglangCapabilityV1 binding)
    : client_(cache, binding),
      world_size_(sequence_cache_api(client_.binding_).lmcache_world_size(cache)) {
}

int LmCacheGroup::world_size() const {
    return world_size_;
}

const SglangLmCacheV1* LmCacheGroup::handle() const noexcept {
    return client_.cache_.get();
}

bool LmCacheGroup::ready() const {
    return client_.ready();
}

bool LmCacheGroup::ready(const std::vector<std::array<std::uint8_t, 16>>& devices) const {
    return client_.ready(devices);
}

PrefixCacheRead LmCacheGroup::lookup_prefix(const std::vector<const PrefixCacheKeys*>& keys,
                                            int maximum, bool draft) const {
    const auto handles = rank_keys(keys, world_size_, client_.binding_);
    PrefixCacheRead result;
    SglangErrorV1 error{};
    const auto& api = sequence_cache_api(client_.binding_);
    const auto status = api.lmcache_lookup_prefix(
        handle(), {handles.data(), keys.size(), maximum, static_cast<int32_t>(draft), 1}, &result,
        receive_read, &error);
    check_cache_status(status, error);
    return result;
}

std::string LmCacheGroup::prepare_store(int rank, const PrefixCacheKeys& keys,
                                        const PrefixDeviceTransfer& transfer) const {
    const SequenceCacheTransfer view(transfer);
    std::string result;
    SglangErrorV1 error{};
    const auto& api = sequence_cache_api(client_.binding_);
    const SglangCacheRankV1 input{key_handle(&keys, client_.binding_), &view.view()};
    if (rank < 0)
        throw std::invalid_argument("Invalid LMCache rank store");
    const auto status = api.lmcache_prepare(handle(), input, rank, &result, receive_bytes, &error);
    check_cache_status(status, error);
    return result;
}

LmCacheStatus LmCacheGroup::store(int rank, const PrefixCacheKeys& keys,
                                  const PrefixDeviceTransfer& transfer,
                                  LmCacheReceipt* receipt) const {
    return store_prepared(prepare_store(rank, keys, transfer), receipt);
}

LmCacheStatus LmCacheGroup::store_prepared(std::string_view metadata,
                                           LmCacheReceipt* receipt) const {
    return client_.store_prepared(metadata, receipt);
}

LmCacheStatus LmCacheGroup::store(const std::vector<const PrefixCacheKeys*>& keys,
                                  const std::vector<const PrefixDeviceTransfer*>& transfers,
                                  LmCacheReceipt* receipt, std::vector<LmCacheReceipt>* per_rank,
                                  int stop_fd) const {
    return transfer_ranked(keys, transfers, receipt, per_rank, stop_fd, true);
}

LmCacheGroupStoreMetrics LmCacheGroup::store_metrics() const {
    SglangLmCacheMetricsV1 value{};
    sequence_cache_api(client_.binding_).lmcache_metrics(handle(), &value);
    LmCacheGroupStoreMetrics result;
    result.pending = value.pending;
    result.stores = value.stores;
    result.declined = value.declined;
    result.errors = value.errors;
    result.elapsed_ns = value.elapsed_ns;
    result.gqa_written_tokens = value.gqa_written_tokens;
    std::ranges::copy(value.bytes, result.bytes.begin());
    result.rank_stores.assign(value.rank_stores, value.rank_stores + world_size_);
    result.rank_bytes.resize(world_size_);
    for (int rank = 0; rank < world_size_; ++rank)
        std::ranges::copy(value.rank_bytes[rank], result.rank_bytes[rank].begin());
    return result;
}

LmCacheStatus LmCacheGroup::retrieve(const std::vector<const PrefixCacheKeys*>& keys,
                                     const std::vector<const PrefixDeviceTransfer*>& transfers,
                                     LmCacheReceipt* receipt, std::vector<LmCacheReceipt>* per_rank,
                                     int stop_fd) const {
    return transfer_ranked(keys, transfers, receipt, per_rank, stop_fd, false);
}

LmCacheStatus
LmCacheGroup::transfer_ranked(const std::vector<const PrefixCacheKeys*>& keys,
                              const std::vector<const PrefixDeviceTransfer*>& transfers,
                              LmCacheReceipt* receipt, std::vector<LmCacheReceipt>* per_rank,
                              int stop_fd, bool store) const {
    const auto handles = rank_keys(keys, world_size_, client_.binding_);
    if (transfers.size() != keys.size())
        throw std::invalid_argument("LMCache rank transfer count mismatch");
    std::vector<SequenceCacheTransfer> views;
    views.reserve(transfers.size());
    std::array<SglangCacheRankV1, SGLANG_SEQUENCE_CACHE_MAX_RANKS> ranks{};
    for (std::size_t rank = 0; rank < transfers.size(); ++rank) {
        if (transfers[rank] == nullptr)
            throw std::invalid_argument("Missing LMCache rank transfer");
        views.emplace_back(*transfers[rank]);
        ranks[rank] = {handles[rank], &views.back().view()};
    }
    SglangCacheReceiptV1 total{};
    std::array<SglangCacheReceiptV1, SGLANG_SEQUENCE_CACHE_MAX_RANKS> each{};
    SglangCacheStatusV1 status{};
    SglangErrorV1 error{};
    const auto& api = sequence_cache_api(client_.binding_);
    const auto code = api.lmcache_transfer(
        handle(), {ranks.data(), transfers.size(), static_cast<int32_t>(store), 1, stop_fd},
        {&status, &total, per_rank != nullptr ? each.data() : nullptr}, &error);
    check_cache_status(code, error);
    if (receipt != nullptr)
        copy_receipt(*receipt, total);
    if (per_rank != nullptr) {
        per_rank->resize(transfers.size());
        for (std::size_t rank = 0; rank < transfers.size(); ++rank)
            copy_receipt((*per_rank)[rank], each[rank]);
    }
    return static_cast<LmCacheStatus>(status);
}

void LmCacheGroup::reset() const {
    client_.reset();
}

}
