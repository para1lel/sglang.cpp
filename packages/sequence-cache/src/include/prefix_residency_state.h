#pragma once

#include "sglang/sequence_cache/detail/residency.h"

#include <condition_variable>
#include <list>
#include <map>
#include <mutex>
#include <thread>
#include <unordered_map>

namespace sglang::cache {

enum class LmCacheStatus;

namespace residency {

constexpr int ranks_max = 2;
constexpr int families = 3;
constexpr auto target_family = std::size_t{0};
constexpr auto state_family = std::size_t{1};
constexpr auto draft_family = std::size_t{2};

struct CheckpointSlab {
    struct Rank {
        const PoolRank* arena = nullptr;
        std::byte* base = nullptr;
        std::size_t stride = 0;
    };
    CheckpointSlab(std::vector<PoolRank> devices, int count);
    ~CheckpointSlab();
    CheckpointSlab(const CheckpointSlab&) = delete;
    CheckpointSlab& operator=(const CheckpointSlab&) = delete;
    CheckpointSlab(CheckpointSlab&&) = delete;
    CheckpointSlab& operator=(CheckpointSlab&&) = delete;
    std::mutex mutex;
    std::array<Rank, ranks_max> ranks;
    std::vector<int> free;
    std::vector<PoolRank> devices;
    int world;
    bool quarantined = false;
};

struct PoolLimits {
    int target = 0;
    int draft = 0;
    int checkpoints = 0;
};

struct Entry {
    std::string key;
    PrefixRankKeys keys;
    std::shared_ptr<const LmCacheGroup> io;
    PrefixPages pages;
    PrefixSnapshots snapshots;
    std::array<void*, ranks_max> loan{};
    int begin = 0;
    int end = 0;
    bool backed = false;
    bool attempted = false;
};

using EntryHandle = std::shared_ptr<Entry>;
using EntryQueue = std::list<EntryHandle>;

enum class Reclaim { reclaimed, backup_pending, exhausted };

enum class CheckpointStorage { any, primary, loan };

class LoanLock {
  public:
    explicit LoanLock(const SglangCacheLoanMemoryV1& memory);
    ~LoanLock();
    LoanLock(const LoanLock&) = delete;
    LoanLock& operator=(const LoanLock&) = delete;
    LoanLock(LoanLock&&) = delete;
    LoanLock& operator=(LoanLock&&) = delete;

  private:
    const SglangCacheLoanMemoryV1& memory_;
};

struct Family {
    EntryQueue lru;
    std::unordered_map<std::string, EntryQueue::iterator> index;
    std::map<int, int, std::greater<>> endpoints;
    std::unordered_map<int, int> page_references;
    std::size_t backed_entries = 0;
    std::size_t transport_entries = 0;
    bool unpinned(const Entry& entry) const;
    const Entry* get(const PrefixRankKeys& keys, int end, bool touch = false);
    const Entry* deepest(const PrefixRankKeys& keys, int maximum,
                         CheckpointStorage storage = CheckpointStorage::any);
    EntryHandle backup_candidate(bool checkpoint, const Entry* active = nullptr) const;
    void insert(EntryHandle entry, int key_end);
    void mark_backed(Entry& entry);
    void erase(EntryQueue::iterator position);
};

struct PrefixBackup {
    std::size_t family = families;
    EntryHandle entry;
};

int ranked_key_tokens(const PrefixRankKeys& keys, int world);

}

struct PrefixResidency::State {
    explicit State(const SglangCachePoolOptionsV1& options);
    ~State();
    State(const State&) = delete;
    State& operator=(const State&) = delete;
    State(State&&) = delete;
    State& operator=(State&&) = delete;

    void run(bool checkpoint_only);
    void stop_workers();
    residency::PrefixBackup backup_candidate() const;
    bool transferring() const;
    bool backup_pending() const;
    bool should_back_up(std::size_t family) const;
    LmCacheStatus backup(std::size_t family, const residency::Entry& entry) const;
    bool schedule_checkpoint(residency::Family& entries);
    residency::Reclaim reclaim(std::size_t family, bool blocking = false);
    bool evict(residency::Family& family, bool backed);
    int free_slots(std::size_t family) const;
    bool attach_loans(const SglangCacheLoanMemoryV1& memory);
    void detach_loans();
    void clear_loans(residency::Family& entries) const;
    void evict_checkpoint(residency::Family& entries, residency::EntryQueue::iterator victim);
    static void reclaim_loans(void* cache, size_t rank, const void* address, size_t bytes);
    residency::Reclaim reclaim_checkpoint();
    void copy_checkpoint(const SglangCacheLoanCopyRankV1* ranks,
                         const std::array<void*, residency::ranks_max>& pointers, bool migration);
    void quarantine_storage() noexcept;

    const std::vector<PoolRank> devices;
    const residency::PoolLimits limits;
    const bool automatic_checkpoints;
    const std::shared_ptr<PrefixSlab> target;
    const std::shared_ptr<PrefixSlab> draft;
    const std::shared_ptr<residency::CheckpointSlab> checkpoints;
    std::mutex loan_operations;
    SglangCacheLoanMemoryV1 loan{};
    mutable std::mutex mutex;
    std::condition_variable changed;
    std::condition_variable checkpoint_requested;
    std::array<residency::Family, residency::families> resident;
    std::array<bool, residency::families> pressure{};
    residency::PrefixBackup primary;
    residency::PrefixBackup checkpoint;
    SglangCachePoolStatsV1 counters{};
    bool stopping = false;
    bool resetting = false;
    std::thread worker;
    std::thread checkpoint_worker;
};

}
