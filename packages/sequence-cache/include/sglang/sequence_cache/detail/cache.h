#pragma once
#include "sglang/sequence_cache_api.h"
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
namespace sglang::cache {
inline constexpr std::size_t kMaxRanks = SGLANG_SEQUENCE_CACHE_MAX_RANKS;
struct PoolStorage;
struct Provider {
    std::atomic<std::size_t> live{0};
    std::mutex mutex;
    std::shared_ptr<PoolStorage> parked;
};
struct ProviderRef {
    Provider& provider;
    mutable std::atomic<std::size_t> refs{1};
    explicit ProviderRef(Provider& p);
    ~ProviderRef();
    ProviderRef(const ProviderRef&) = delete;
    ProviderRef& operator=(const ProviderRef&) = delete;
    ProviderRef(ProviderRef&&) = delete;
    ProviderRef& operator=(ProviderRef&&) = delete;
};
struct PrefixCacheKeys {
    PrefixCacheKeys();
    virtual ~PrefixCacheKeys();
    PrefixCacheKeys(const PrefixCacheKeys&) = delete;
    PrefixCacheKeys& operator=(const PrefixCacheKeys&) = delete;
    PrefixCacheKeys(PrefixCacheKeys&&) = delete;
    PrefixCacheKeys& operator=(PrefixCacheKeys&&) = delete;
    virtual int cacheable() const = 0;
    virtual bool matches_rank(int w, int r) const = 0;
    virtual bool same_prefix(const PrefixCacheKeys& o, int end) const = 0;
    virtual std::string key(int end) const = 0;
};
struct Memory {
    SglangCacheMemoryV1 api{};
    std::shared_ptr<void> owner;
    explicit Memory(const SglangCacheMemoryV1& m);
    std::size_t available() const;
    void* allocate(std::size_t bytes) const;
    void copy(void* to, const void* from, std::size_t pitch, std::size_t w, std::size_t h,
              void* stream) const;
};
struct PoolRank {
    Memory memory;
    int kv_heads = 0;
    std::array<std::size_t, 4> ckpt_bytes{};
    explicit PoolRank(const SglangCachePoolRankV1& r);
    std::size_t ckpt_stride() const;
};
struct Checkpoint {
    std::byte* data = nullptr;
    std::array<std::size_t, 4> bytes{};
    std::shared_ptr<void> storage;
};
using PrefixPage = std::shared_ptr<const int>;
using PrefixSnapshots = std::array<std::shared_ptr<Checkpoint>, kMaxRanks>;
struct CheckpointSlab : std::enable_shared_from_this<CheckpointSlab> {
    struct Rank {
        const PoolRank* arena = nullptr;
        std::byte* base = nullptr;
        std::size_t stride = 0;
    };
    std::array<Rank, kMaxRanks> ranks{};
    std::vector<int> free;
    std::vector<PoolRank> devices;
    int world = 0;
    bool quarantined = false;
    std::mutex mutex;
    CheckpointSlab(std::vector<PoolRank> devs, int count);
    ~CheckpointSlab();
    CheckpointSlab(const CheckpointSlab&) = delete;
    CheckpointSlab& operator=(const CheckpointSlab&) = delete;
    CheckpointSlab(CheckpointSlab&&) = delete;
    CheckpointSlab& operator=(CheckpointSlab&&) = delete;
    PrefixSnapshots take();
};
struct PrefixSlab : std::enable_shared_from_this<PrefixSlab> {
    struct Device {
        Memory memory;
        std::uint8_t* base = nullptr;
        int heads = 0;
    };
    std::vector<Device> ranks;
    std::vector<int> free;
    int slots = 0;
    int layers = 0;
    bool quarantined = false;
    mutable std::mutex mutex;
    PrefixSlab(const std::vector<PoolRank>& devs, int sc, int lc);
    ~PrefixSlab();
    PrefixSlab(const PrefixSlab&) = delete;
    PrefixSlab& operator=(const PrefixSlab&) = delete;
    PrefixSlab(PrefixSlab&&) = delete;
    PrefixSlab& operator=(PrefixSlab&&) = delete;
    std::size_t bpp(int r) const;
    struct TailCopy {
        int rank = 0;
        int dst = 0;
        int src = 0;
        int rows = 0;
    };
    struct SlabPos {
        int rank = 0;
        int layer = 0;
    };
    SglangCacheSlabViewV1 cache(SlabPos pos) const;
    void copy_tail(TailCopy op, void* st) const;
    PrefixPage acquire();
    void quarantine() noexcept;
};
void req(bool ok, const char* msg);
std::string_view sv(SglangStringV1 s);
int failure(SglangErrorV1* err, const char* msg, int code = SGLANG_CACHE_ERROR) noexcept;
SglangCacheCompatibilityV1 pool_compat(const SglangCacheIdentityV1* a,
                                       const SglangCacheIdentityV1* b);
const SglangSequenceCacheV1* make_api(const SglangSequenceCacheV1& k);
}
struct SglangCacheKeysV1 : sglang::cache::ProviderRef {
    std::shared_ptr<sglang::cache::PrefixCacheKeys> keys;
    SglangCacheKeysV1(sglang::cache::Provider& p,
                      std::shared_ptr<sglang::cache::PrefixCacheKeys> k);
};
