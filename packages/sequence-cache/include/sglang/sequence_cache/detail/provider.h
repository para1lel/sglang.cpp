#pragma once

#include "sglang/sequence_cache/detail/lmcache_group.h"
#include "sglang/sequence_cache/detail/residency.h"

#include <atomic>
#include <cstdio>
#include <memory>
#include <mutex>
#include <utility>

namespace sglang::cache {

struct PoolStorage;

struct Provider {
    std::mutex mutex;
    std::shared_ptr<PoolStorage> parked;
    std::atomic_size_t live{0};
};

class ProviderRef {
  public:
    explicit ProviderRef(Provider& provider);
    ~ProviderRef();
    ProviderRef(const ProviderRef&) = delete;
    ProviderRef& operator=(const ProviderRef&) = delete;
    ProviderRef(ProviderRef&&) = delete;
    ProviderRef& operator=(ProviderRef&&) = delete;
    Provider& provider;
    mutable std::atomic_size_t refs{1};
};

int failure(SglangErrorV1* error, const char* message, int code = SGLANG_CACHE_ERROR) noexcept;
int current_failure(SglangErrorV1* error) noexcept;

void require(bool valid, const char* message);
SglangStringV1 view(std::string_view text) noexcept;

extern const SglangSequenceCacheV1 api;

}

struct SglangCacheKeysV1 : sglang::cache::ProviderRef {
    SglangCacheKeysV1(sglang::cache::Provider& provider,
                      std::shared_ptr<sglang::cache::PrefixCacheKeys> keys);
    std::shared_ptr<sglang::cache::PrefixCacheKeys> keys;
};

struct SglangLmCacheV1 : sglang::cache::ProviderRef {
    SglangLmCacheV1(sglang::cache::Provider& provider,
                    std::shared_ptr<sglang::cache::LmCacheGroup> cache);
    std::shared_ptr<sglang::cache::LmCacheGroup> cache;
};
