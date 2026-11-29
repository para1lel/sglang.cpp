#pragma once

#include "sglang/sequence_cache/detail/wire_types.h"

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace sglang::cache {

enum class LmCacheFamily { gqa = 1, gdn = 2, draft = 3 };
enum class LmCacheStatus { complete, miss, declined };

struct LmCacheKey {
    LmCacheFamily family = LmCacheFamily::gqa;
    std::string identity;
};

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

struct LmCacheConfig {
    std::string endpoint;
    std::string name_space;
    int timeout_ms;
};

class LmCacheClient {
  public:
    explicit LmCacheClient(LmCacheConfig config);

    bool ready() const;
    bool ready(const std::vector<std::array<std::uint8_t, 16>>& devices) const;
    std::vector<bool> lookup(const std::vector<LmCacheKey>& keys) const;
    LmCachePrefixDetail lookup_prefix(const PrefixCacheKeys& keys, bool draft) const;
    std::string prepare_store(const PrefixCacheKeys& keys,
                              const PrefixDeviceTransfer& transfer) const;
    LmCacheStatus store(const PrefixCacheKeys& keys, const PrefixDeviceTransfer& transfer,
                        LmCacheReceipt* receipt = nullptr) const;
    LmCacheStatus store_prepared(std::string_view metadata, LmCacheReceipt* receipt = nullptr,
                                 int stop_fd = -1) const;
    LmCacheStatus retrieve(const PrefixCacheKeys& keys, const PrefixDeviceTransfer& transfer,
                           LmCacheReceipt* receipt = nullptr, int stop_fd = -1) const;
    void reset() const;

  private:
    LmCacheConfig config_;
};

}
