#pragma once

#include "sglang/runtime/cache/sequence_cache_binding.h"

#include <array>
#include <memory>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace sglang::decoder {

enum class LmCacheFamily { gqa = 1, gdn = 2, draft = 3 };
enum class LmCacheStatus { complete, miss, declined };

struct LmCacheKey {
    LmCacheFamily family = LmCacheFamily::gqa;
    std::string identity;
};

struct LmCacheGpuAllocation {
    std::array<std::uint8_t, 64> handle{};
    std::uint64_t bytes = 0;
};

struct LmCacheGpuTransfer {
    std::array<std::uint8_t, 16> device{};
    std::array<std::uint8_t, 64> ready_event{};
    std::vector<LmCacheGpuAllocation> allocations;
};

class PrefixCacheKeys;
struct PrefixDeviceTransfer;

struct LmCacheEndpointCoverage {
    int end = 0;
    bool draft = false;
};

struct LmCachePrefixDetail {
    int gqa = 0;
    std::vector<LmCacheEndpointCoverage> endpoints;
    int draft = 0;
};

struct LmCacheReceipt {
    std::array<std::uint64_t, 3> bytes{};
    std::uint32_t gqa_written_tokens = 0;
};

std::string default_lmcache_endpoint();

struct LmCacheConfig {
    std::string endpoint = default_lmcache_endpoint();
    std::string name_space = "sglang";
    int timeout_ms = 1000;
};

class LmCacheClient {
  public:
    explicit LmCacheClient(LmCacheConfig config, SglangCapabilityV1 binding = SglangCapabilityV1{});
    LmCacheClient(const LmCacheClient&);
    LmCacheClient& operator=(const LmCacheClient&);
    LmCacheClient(LmCacheClient&&) noexcept;
    LmCacheClient& operator=(LmCacheClient&&) noexcept;
    ~LmCacheClient();

    const LmCacheConfig& config() const;
    bool ready() const;
    bool ready(const std::vector<std::array<std::uint8_t, 16>>& devices) const;
    std::vector<bool> lookup(const std::vector<LmCacheKey>& keys) const;
    LmCachePrefixDetail lookup_prefix(const PrefixCacheKeys& keys, bool draft) const;

    std::string prepare_store(const PrefixCacheKeys& keys,
                              const PrefixDeviceTransfer& transfer) const;

    LmCacheStatus store(const PrefixCacheKeys& keys, const PrefixDeviceTransfer& view,
                        LmCacheReceipt* receipt = nullptr) const;
    LmCacheStatus store_prepared(std::string_view metadata, LmCacheReceipt* receipt = nullptr,
                                 int stop_fd = -1) const;
    LmCacheStatus retrieve(const PrefixCacheKeys& keys, const PrefixDeviceTransfer& view,
                           LmCacheReceipt* receipt = nullptr, int stop_fd = -1) const;
    void reset() const;

  private:
    friend class LmCacheGroup;
    LmCacheClient(LmCacheConfig config, int world, SglangCapabilityV1 binding);
    LmCacheClient(const SglangLmCacheV1* cache, SglangCapabilityV1 binding);
    LmCacheStatus transfer(const PrefixCacheKeys& keys, const PrefixDeviceTransfer& transfer,
                           LmCacheReceipt* receipt, bool store, int stop_fd) const;
    LmCacheConfig config_;
    SglangCapabilityV1 binding_;
    std::shared_ptr<const SglangLmCacheV1> cache_;
};

}
