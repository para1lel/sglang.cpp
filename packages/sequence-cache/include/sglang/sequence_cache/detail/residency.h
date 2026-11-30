#pragma once

#include "sglang/sequence_cache/detail/wire_types.h"

#include <array>
#include <memory>
#include <stdexcept>
#include <vector>

namespace sglang::cache {

class LmCacheGroup;
using PrefixRankKeys = std::vector<std::shared_ptr<const PrefixCacheKeys>>;
using PrefixPage = std::shared_ptr<const int>;
using PrefixPages = std::vector<PrefixPage>;

struct Checkpoint {
    Checkpoint(std::byte* pointer, const std::array<std::size_t, 4>& parts,
               std::shared_ptr<void> storage);
    std::byte* data;
    std::array<std::size_t, 4> bytes;
    std::shared_ptr<void> storage;
};

using PrefixSnapshots = std::array<std::shared_ptr<Checkpoint>, SGLANG_SEQUENCE_CACHE_MAX_RANKS>;

struct ResidentPrefixRead {
    PrefixPages gqa;
    PrefixPages draft;
    PrefixSnapshots gdn;
    int gqa_tokens = 0;
    int draft_rows = 0;
    int gdn_tokens = 0;
    int matched_gdn = 0;
    int gqa_private_from = 0;
    int draft_private_from = 0;
};

struct ResidentPrefixPageRange {
    const PrefixPage* pages = nullptr;
    int begin = 0;
    int end = 0;
};

class CapacityError : public std::runtime_error {
  public:
    CapacityError(const char* message, bool retryable);
    bool retryable;
};

class CheckpointLoanError : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};

class Memory {
  public:
    explicit Memory(const SglangCacheMemoryV1& api);
    std::size_t available() const;
    void* allocate(std::size_t bytes) const;
    void deallocate(void* pointer) const noexcept;
    void quarantine() const noexcept;
    SglangCacheExportV1 export_allocation(const void* pointer, std::size_t bytes) const;
    void copy(void* to, const void* from, std::size_t pitch, std::size_t width, std::size_t height,
              void* stream) const;
    std::shared_ptr<void> record_ready(PrefixDeviceTransfer& transfer) const;

  private:
    SglangCacheMemoryV1 api_;
    std::shared_ptr<void> owner_;
};

struct PoolRank {
    explicit PoolRank(const SglangCachePoolRankV1& rank);
    Memory memory;
    std::array<std::size_t, 4> checkpoint_bytes{};
    int kv_heads;
};

class PrefixSlab {
  public:
    struct CacheLocation {
        int rank = 0;
        int layer = 0;
    };

    struct TailCopy {
        int destination;
        int source;
        int rows;
    };

    PrefixSlab(const std::vector<PoolRank>& devices, int slots, int layers);
    ~PrefixSlab();
    PrefixSlab(const PrefixSlab&) = delete;
    PrefixSlab& operator=(const PrefixSlab&) = delete;
    PrefixSlab(PrefixSlab&&) = delete;
    PrefixSlab& operator=(PrefixSlab&&) = delete;
    int capacity() const;
    int available() const;
    int layers() const;
    int devices() const;
    std::size_t bytes_per_page(int rank) const;
    SglangCacheSlabViewV1 cache(CacheLocation location) const;
    PrefixPage acquire();
    void copy_tail(int rank, TailCopy tail, void* stream) const;
    void quarantine() noexcept;

  private:
    struct State;
    std::shared_ptr<State> state_;
};

class PrefixResidency {
  public:
    explicit PrefixResidency(const SglangCachePoolOptionsV1& options);
    ~PrefixResidency();
    PrefixResidency(const PrefixResidency&) = delete;
    PrefixResidency& operator=(const PrefixResidency&) = delete;
    PrefixResidency(PrefixResidency&&) = delete;
    PrefixResidency& operator=(PrefixResidency&&) = delete;
    const std::shared_ptr<PrefixSlab>& target() const;
    const std::shared_ptr<PrefixSlab>& draft() const;
    ResidentPrefixRead lookup(const PrefixRankKeys& keys, int max_restore, bool draft);
    PrefixPages reserve_pages(const ResidentPrefixRead& read, int capacity, bool draft);
    PrefixSnapshots lookup_checkpoint(const PrefixRankKeys& keys, int maximum, int& end);
    PrefixSnapshots find_checkpoint(const PrefixRankKeys& keys, int end);
    bool set_checkpoint_loans(const SglangCacheLoanMemoryV1* memory);
    int restore_checkpoint_loan(const PrefixRankKeys& keys, int maximum, int minimum,
                                const SglangCacheLoanRestoreRankV1* ranks);
    void commit_lookup(const ResidentPrefixRead& result, const PrefixRankKeys& keys,
                       int resident_gdn);
    void notify_released();
    PrefixSnapshots reserve_checkpoint(bool* transfer_pending = nullptr);
    void wait_for_checkpoint();
    void publish_pages(const PrefixRankKeys& keys, const std::shared_ptr<const LmCacheGroup>& io,
                       ResidentPrefixPageRange range, bool draft, bool backed = false);
    void publish_checkpoint(const PrefixRankKeys& keys,
                            const std::shared_ptr<const LmCacheGroup>& io, int end,
                            const PrefixSnapshots& snapshots, bool backed = false);
    void stats(SglangCachePoolStatsV1& result) const;
    bool pause();
    void resume();
    void reset();
    void quarantine() noexcept;

  private:
    struct State;
    std::unique_ptr<State> state_;
};

struct TransferStorage {
    PrefixDeviceTransfer view{};
    std::array<SglangCacheAllocationV1, 4> allocations{};
    std::array<int, prefix_gqa_chunk_tokens / mxfp8_page_size> page_map{};
    std::shared_ptr<void> ready;
};

void pooled_prefix_view(TransferStorage& transfer, const Memory& memory, const PrefixSlab* slab,
                        int rank, ResidentPrefixPageRange range, bool draft,
                        const std::shared_ptr<Checkpoint>& snapshot, int endpoint);

}
