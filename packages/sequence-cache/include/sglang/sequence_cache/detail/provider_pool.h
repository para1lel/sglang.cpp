#pragma once

#include "sglang/sequence_cache/detail/provider.h"

#include <variant>

namespace sglang::cache {

struct RankIdentity {
    std::array<std::size_t, 4> checkpoint_bytes;
    std::uint64_t storage_owner;
    int device;
    int kv_heads;
    bool operator==(const RankIdentity& other) const;
};

struct PoolIdentity {
    explicit PoolIdentity(const SglangCachePoolOptionsV1& init);
    SglangCacheIdentityV1 view() const;
    bool compatible(const PoolIdentity& other) const;
    std::string semantics;
    std::string layout;
    std::uint64_t storage_owner;
    std::vector<RankIdentity> ranks;
    std::array<int, 7> options;
};

struct PoolStorage {
    PoolStorage(PoolIdentity identity, const SglangCachePoolOptionsV1& options);
    const PoolIdentity identity;
    PrefixResidency residency;
    bool quarantined = false;
};

}

struct SglangCachePoolV1 : sglang::cache::ProviderRef {
    SglangCachePoolV1(sglang::cache::Provider& provider,
                      std::shared_ptr<sglang::cache::PoolStorage> storage);
    std::shared_ptr<sglang::cache::PoolStorage> storage;
};

struct SglangCacheLeaseV1 : sglang::cache::ProviderRef {
    using Value =
        std::variant<sglang::cache::PrefixPage, std::shared_ptr<sglang::cache::Checkpoint>>;
    SglangCacheLeaseV1(const SglangCachePoolV1& pool, Value value);
    std::shared_ptr<sglang::cache::PoolStorage> storage;
    Value value;
};
