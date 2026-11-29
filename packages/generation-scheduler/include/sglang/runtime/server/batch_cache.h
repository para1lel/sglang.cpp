#pragma once

#include "sglang/runtime/cache/lmcache_client.h"
#include "sglang/runtime/cache/prefix_payload.h"
#include "sglang/core/plugin_api.h"
#include "sglang/server/batch_runtime.h"

#include <array>
#include <atomic>
#include <functional>
#include <future>
#include <memory>
#include <stdexcept>
#include <vector>

namespace sglang::decoder {
class LmCacheGroup;
}

namespace sglang::server {

struct BatchCacheRead {
    std::vector<std::shared_ptr<decoder::PrefixCacheKeys>> keys;
    decoder::PrefixCacheRead match;
};

class BatchRestoreJoin {
  public:
    ~BatchRestoreJoin();
    BatchRestoreJoin(const BatchRestoreJoin&) = delete;
    BatchRestoreJoin& operator=(const BatchRestoreJoin&) = delete;
    BatchRestoreJoin(BatchRestoreJoin&&) = delete;
    BatchRestoreJoin& operator=(BatchRestoreJoin&&) = delete;

    void fail() noexcept;

  private:
    friend class BatchCache;
    struct State;
    std::shared_ptr<State> state_;
    explicit BatchRestoreJoin(std::shared_ptr<State> state);
    void abandon() noexcept;
};

class BatchStorePairing {
  public:
    BatchStorePairing();
    ~BatchStorePairing();
    BatchStorePairing(const BatchStorePairing&) = delete;
    BatchStorePairing& operator=(const BatchStorePairing&) = delete;
    BatchStorePairing(BatchStorePairing&&) = delete;
    BatchStorePairing& operator=(BatchStorePairing&&) = delete;

  private:
    friend class BatchCache;
    struct State;
    std::shared_ptr<State> state_;
};

class BatchCache {
  public:
    using Cancel = std::shared_ptr<std::atomic_bool>;
    using Keys =
        std::function<std::vector<std::shared_ptr<decoder::PrefixCacheKeys>>(std::string_view)>;
    using ReadDone = std::function<void(BatchCacheRead)>;

    BatchCache(std::unique_ptr<decoder::LmCacheClient> client, std::string identity, int lanes);
    BatchCache(const decoder::LmCacheConfig& base,
               std::vector<std::array<std::uint8_t, 16>> devices, std::string identity, int lanes,
               SglangCapabilityV1 binding = SglangCapabilityV1());
    ~BatchCache();
    BatchCache(const BatchCache&) = delete;
    BatchCache& operator=(const BatchCache&) = delete;
    BatchCache(BatchCache&&) = delete;
    BatchCache& operator=(BatchCache&&) = delete;

    int world_size() const;
    std::shared_ptr<const decoder::LmCacheGroup> backing() const;

    void lookup(Keys keys, int score_start, bool draft, const Cancel& cancelled, ReadDone done);

    std::shared_future<bool>
    restore(const std::shared_ptr<BatchRestoreJoin>& join,
            const std::vector<std::shared_ptr<decoder::PrefixCacheKeys>>& keys,
            const decoder::PrefixDeviceTransfer& view, std::function<void()> done);
    std::shared_ptr<BatchRestoreJoin> begin_restore();

    bool reserve_store(std::shared_ptr<void>& reservation);
    bool store_capacity() const;
    bool stores_pending() const;

    void store(const std::shared_ptr<BatchStorePairing>& pairing,
               const std::vector<std::shared_ptr<decoder::PrefixCacheKeys>>& keys,
               const int* generated, int count, decoder::PrefixDeviceTransfer&& view,
               std::shared_ptr<void> reservation, std::shared_ptr<std::atomic_uint64_t> stores,
               std::function<void()> done);
    void wake_readers();
    void stop_restores() noexcept;
    void drain_transfers();
    void reset();
    LmCacheMetrics metrics() const;

  private:
    struct State;
    std::unique_ptr<State> state_;
};

}
