#pragma once
#include "sglang/abi/kvcache.h"
#include "sglang/kvcache_lmcache/config.h"
#include <cstdint>
#include <memory>
#include <string>
namespace sglang::kvcache_lmcache {
class LmcacheService {
  public:
    explicit LmcacheService(LmcacheConfig cfg);
    ~LmcacheService();
    LmcacheService(const LmcacheService&) = delete;
    LmcacheService& operator=(const LmcacheService&) = delete;
    LmcacheService(LmcacheService&&) = delete;
    LmcacheService& operator=(LmcacheService&&) = delete;
    bool start(std::string& err);
    void activate() noexcept;
    void quiesce() noexcept;
    void stop() noexcept;
    void info(SglangKvCacheInfoV1* out) const noexcept;
    bool ready() const noexcept;
    uint32_t lookup_prefix_hint(const SglangKvKeyV1* keys, uint32_t key_count) const noexcept;
    int32_t store_async(const SglangKvStoreReqV1* req, SglangKvDoneFnV1 on_done, void* user_ctx,
                        std::string& err);
    int32_t load_sync(const SglangKvLoadReqV1* req, uint32_t* loaded_pages_out, std::string& err);
    int32_t load_async(const SglangKvLoadReqV1* req, SglangKvDoneFnV1 on_done, void* user_ctx,
                       std::string& err);
    int32_t drain(uint32_t timeout_ms, std::string& err);
    int32_t clear(std::string& err);
    std::string query_json(const char* topic) const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
