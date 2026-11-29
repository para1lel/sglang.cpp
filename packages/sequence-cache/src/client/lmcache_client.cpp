#include "sglang/runtime/cache/lmcache_client.h"

#include "sglang/runtime/cache/prefix_payload.h"

#include <algorithm>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <unistd.h>
#include <utility>

namespace sglang::decoder {
namespace {

void receive_bytes(void* result, SglangStringV1 value) {
    static_cast<std::string*>(result)->assign(value.data, value.size);
}

void receive_detail(void* result, const SglangCacheReadV1* value) {
    auto& detail = *static_cast<LmCachePrefixDetail*>(result);
    detail.gqa = value->matched_gqa;
    detail.draft = value->matched_draft;
    detail.endpoints.reserve(value->endpoint_count);
    for (std::size_t index = 0; index < value->endpoint_count; ++index) {
        const auto& endpoint = value->endpoints[index];
        detail.endpoints.push_back({endpoint.end, endpoint.draft != 0});
    }
}

void check_binding(SglangCapabilityV1 keys, SglangCapabilityV1 client) {
    if (keys.api != client.api || keys.context != client.context)
        throw std::invalid_argument("LMCache keys belong to a different provider");
}

void copy_receipt(LmCacheReceipt* receipt, const SglangCacheReceiptV1& value) {
    if (receipt != nullptr) {
        std::ranges::copy(value.bytes, receipt->bytes.begin());
        receipt->gqa_written_tokens = value.gqa_written_tokens;
    }
}

}

std::string default_lmcache_endpoint() {
    const char* runtime_dir = std::getenv("XDG_RUNTIME_DIR");
    if (runtime_dir != nullptr && runtime_dir[0] == '/') {
        std::string endpoint(runtime_dir);
        if (endpoint.back() != '/')
            endpoint += '/';
        return endpoint + "sglang-lmcache.sock";
    }
    return "/tmp/sglang-lmcache-" + std::to_string(geteuid()) + ".sock";
}

LmCacheClient::LmCacheClient(LmCacheConfig config, SglangCapabilityV1 binding)
    : LmCacheClient(std::move(config), 1, binding) {
}

LmCacheClient::LmCacheClient(LmCacheConfig config, int world, SglangCapabilityV1 binding)
    : config_(std::move(config)), binding_(sequence_cache_binding(binding)) {
    const SglangLmCacheConfigV1 input{
        cache_string(config_.endpoint),
        cache_string(config_.name_space),
        config_.timeout_ms,
        world,
    };
    auto* cache = static_cast<SglangLmCacheV1*>(nullptr);
    SglangErrorV1 error{};
    const auto& api = sequence_cache_api(binding_);
    check_cache_status(api.create_lmcache(binding_.context, &input, &cache, &error), error);
    cache_ = {cache, api.release_lmcache};
}

LmCacheClient::LmCacheClient(const SglangLmCacheV1* cache, SglangCapabilityV1 binding)
    : binding_(sequence_cache_binding(binding)) {
    if (cache == nullptr)
        throw std::invalid_argument("Missing LMCache handle");
    const auto& api = sequence_cache_api(binding_);
    api.retain_lmcache(cache);
    cache_ = {cache, api.release_lmcache};
}

LmCacheClient::LmCacheClient(const LmCacheClient&) = default;
LmCacheClient& LmCacheClient::operator=(const LmCacheClient&) = default;
LmCacheClient::LmCacheClient(LmCacheClient&&) noexcept = default;
LmCacheClient& LmCacheClient::operator=(LmCacheClient&&) noexcept = default;
LmCacheClient::~LmCacheClient() = default;

const LmCacheConfig& LmCacheClient::config() const {
    return config_;
}

bool LmCacheClient::ready() const {
    return ready({});
}

bool LmCacheClient::ready(const std::vector<std::array<std::uint8_t, 16>>& devices) const {
    std::vector<SglangCacheDeviceV1> uuids(devices.size());
    for (std::size_t index = 0; index < devices.size(); ++index)
        std::ranges::copy(devices[index], uuids[index].uuid);
    int32_t result = 0;
    SglangErrorV1 error{};
    const auto& api = sequence_cache_api(binding_);
    const auto status =
        api.lmcache_ready(cache_.get(), uuids.data(), uuids.size(), &result, &error);
    check_cache_status(status, error);
    return result != 0;
}

std::vector<bool> LmCacheClient::lookup(const std::vector<LmCacheKey>& keys) const {
    std::vector<SglangLmCacheKeyV1> input;
    input.reserve(keys.size());
    for (const auto& key : keys)
        input.push_back({static_cast<int32_t>(key.family), cache_string(key.identity)});
    std::vector<std::uint8_t> found(keys.size());
    SglangErrorV1 error{};
    const auto& api = sequence_cache_api(binding_);
    check_cache_status(
        api.lmcache_lookup(cache_.get(), input.data(), input.size(), found.data(), &error), error);
    return {found.begin(), found.end()};
}

LmCachePrefixDetail LmCacheClient::lookup_prefix(const PrefixCacheKeys& keys, bool draft) const {
    check_binding(keys.binding(), binding_);
    const auto* key = keys.handle();
    LmCachePrefixDetail result;
    SglangErrorV1 error{};
    const auto& api = sequence_cache_api(binding_);
    const auto status =
        api.lmcache_lookup_prefix(cache_.get(), {&key, 1, 0, static_cast<int32_t>(draft), 0},
                                  &result, receive_detail, &error);
    check_cache_status(status, error);
    return result;
}

std::string LmCacheClient::prepare_store(const PrefixCacheKeys& keys,
                                         const PrefixDeviceTransfer& transfer) const {
    check_binding(keys.binding(), binding_);
    const SequenceCacheTransfer view(transfer);
    std::string result;
    SglangErrorV1 error{};
    const auto& api = sequence_cache_api(binding_);
    const auto status = api.lmcache_prepare(cache_.get(), {keys.handle(), &view.view()}, -1,
                                            &result, receive_bytes, &error);
    check_cache_status(status, error);
    return result;
}

LmCacheStatus LmCacheClient::store(const PrefixCacheKeys& keys, const PrefixDeviceTransfer& view,
                                   LmCacheReceipt* receipt) const {
    return transfer(keys, view, receipt, true, -1);
}

LmCacheStatus LmCacheClient::store_prepared(std::string_view metadata, LmCacheReceipt* receipt,
                                            int stop_fd) const {
    SglangCacheReceiptV1 copied{};
    SglangCacheStatusV1 status{};
    SglangErrorV1 error{};
    const auto& api = sequence_cache_api(binding_);
    check_cache_status(api.lmcache_store_prepared(cache_.get(), cache_string(metadata), stop_fd,
                                                  &status, &copied, &error),
                       error);
    copy_receipt(receipt, copied);
    return static_cast<LmCacheStatus>(status);
}

LmCacheStatus LmCacheClient::retrieve(const PrefixCacheKeys& keys, const PrefixDeviceTransfer& view,
                                      LmCacheReceipt* receipt, int stop_fd) const {
    return transfer(keys, view, receipt, false, stop_fd);
}

LmCacheStatus LmCacheClient::transfer(const PrefixCacheKeys& keys,
                                      const PrefixDeviceTransfer& transfer, LmCacheReceipt* receipt,
                                      bool store, int stop_fd) const {
    check_binding(keys.binding(), binding_);
    const SequenceCacheTransfer view(transfer);
    const SglangCacheRankV1 rank{keys.handle(), &view.view()};
    SglangCacheReceiptV1 copied{};
    SglangCacheStatusV1 status{};
    SglangErrorV1 error{};
    const auto& api = sequence_cache_api(binding_);
    check_cache_status(api.lmcache_transfer(cache_.get(),
                                            {&rank, 1, static_cast<int32_t>(store), 0, stop_fd},
                                            {&status, &copied, nullptr}, &error),
                       error);
    copy_receipt(receipt, copied);
    return static_cast<LmCacheStatus>(status);
}

void LmCacheClient::reset() const {
    SglangErrorV1 error{};
    check_cache_status(sequence_cache_api(binding_).lmcache_reset(cache_.get(), &error), error);
}

}
