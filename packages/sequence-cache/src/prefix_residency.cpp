#include "sglang/sequence_cache/detail/prefix_residency_state.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <utility>

namespace sglang::cache {
namespace residency {

constexpr int default_pages_per_rank = 16384;
constexpr int default_checkpoints = 128;

int pages_for(int rows) {
    return rows > 0 ? ((rows - 1) / mxfp8_page_size) + 1 : 0;
}

std::size_t checkpoint_stride(const PoolRank& rank) {
    const auto bytes =
        std::accumulate(rank.checkpoint_bytes.begin(), rank.checkpoint_bytes.end(), std::size_t{0});
    return (bytes + 255) / 256 * 256;
}

CheckpointSlab::CheckpointSlab(std::vector<PoolRank> devices, int count)
    : free(count), devices(std::move(devices)), world(static_cast<int>(this->devices.size())) {
    std::iota(free.rbegin(), free.rend(), 0);
    try {
        for (int rank = 0; rank < world; ++rank) {
            auto& slot = ranks[rank];
            slot.arena = &this->devices[rank];
            slot.stride = checkpoint_stride(*slot.arena);
            slot.base = static_cast<std::byte*>(slot.arena->memory.allocate(slot.stride * count));
        }
    } catch (...) {
        for (const auto& rank : ranks) {
            if (rank.base != nullptr)
                rank.arena->memory.deallocate(rank.base);
        }
        throw;
    }
}

CheckpointSlab::~CheckpointSlab() {
    for (const auto& rank : ranks) {
        if (rank.base != nullptr && !quarantined)
            rank.arena->memory.deallocate(rank.base);
    }
}

struct CheckpointLease {
    CheckpointLease(std::shared_ptr<CheckpointSlab> owner, int index);
    ~CheckpointLease();
    CheckpointLease(const CheckpointLease&) = delete;
    CheckpointLease& operator=(const CheckpointLease&) = delete;
    CheckpointLease(CheckpointLease&&) = delete;
    CheckpointLease& operator=(CheckpointLease&&) = delete;
    std::shared_ptr<CheckpointSlab> slab;
    int slot;
};

CheckpointLease::CheckpointLease(std::shared_ptr<CheckpointSlab> owner, int index)
    : slab(std::move(owner)), slot(index) {
}

CheckpointLease::~CheckpointLease() {
    const std::scoped_lock lock(slab->mutex);
    slab->free.push_back(slot);
}

PrefixSnapshots take_checkpoint(const std::shared_ptr<CheckpointSlab>& slab) {
    if (!slab)
        return {};
    std::shared_ptr<CheckpointLease> lease;
    {
        const std::scoped_lock lock(slab->mutex);
        if (slab->free.empty())
            return {};
        lease = std::make_shared<CheckpointLease>(slab, slab->free.back());
        slab->free.pop_back();
    }
    PrefixSnapshots result;
    for (int rank = 0; rank < slab->world; ++rank) {
        const auto& storage = slab->ranks[rank];
        result[rank] = std::make_shared<Checkpoint>(storage.base + (lease->slot * storage.stride),
                                                    storage.arena->checkpoint_bytes, lease);
    }
    return result;
}

PoolLimits pool_limits(const std::vector<PoolRank>& devices, const SglangCachePoolOptionsV1& opts) {
    std::array<std::size_t, ranks_max> bytes{};
    std::array<std::size_t, ranks_max> checkpoint{};
    int checkpoints = opts.max_checkpoints > 0 ? opts.max_checkpoints : default_checkpoints;
    std::array<std::size_t, ranks_max> page_cost{};
    for (std::size_t rank = 0; rank < devices.size(); ++rank) {
        bytes[rank] = devices[rank].memory.available();
        checkpoint[rank] = checkpoint_stride(devices[rank]);
        const auto budget = opts.max_checkpoints != 0 ? bytes[rank] / 2 : bytes[rank] / 12;
        checkpoints =
            static_cast<int>(std::min<std::size_t>(checkpoints, budget / checkpoint[rank]));
        page_cost[rank] =
            std::size_t{2} * (opts.target_layers + static_cast<int>(opts.draft != 0)) *
            devices[rank].kv_heads * mxfp8_page_size * (mxfp8_head_dim + mxfp8_groups);
    }
    if (opts.enabled == 0)
        checkpoints = 0;
    const auto capacity = default_pages_per_rank * static_cast<int>(devices.size());
    int pages = opts.max_pages > 0 ? opts.max_pages : capacity;
    for (std::size_t rank = 0; rank < devices.size(); ++rank) {
        const auto available = bytes[rank] - (checkpoint[rank] * checkpoints);
        pages = static_cast<int>(std::min<std::size_t>(pages, available / page_cost[rank]));
    }
    if (pages < 1 || (opts.enabled != 0 && checkpoints < 1)) {
        throw CapacityError("Device cache arena cannot hold resident prefix pools", false);
    }
    if (opts.enabled != 0 && opts.max_checkpoints == 0) {
        auto fit = static_cast<std::size_t>(std::numeric_limits<int>::max());
        for (std::size_t rank = 0; rank < devices.size(); ++rank) {
            const auto remaining = (bytes[rank] - (pages * page_cost[rank])) / checkpoint[rank];
            fit = std::min(fit, remaining);
        }
        checkpoints = std::max(checkpoints, static_cast<int>(fit) - opts.lanes);
    }
    return {pages, opts.draft != 0 ? pages : 0, checkpoints};
}

int ranked_key_tokens(const PrefixRankKeys& keys, int world) {
    if (keys.size() != static_cast<std::size_t>(world))
        return -1;
    int tokens = std::numeric_limits<int>::max();
    for (int rank = 0; rank < world; ++rank) {
        if (!keys[rank] || !keys[rank]->matches_rank(world, rank))
            return -1;
        tokens = std::min(tokens, keys[rank]->cacheable_tokens());
    }
    return tokens;
}

bool matches_peers(const Entry& entry, const PrefixRankKeys& keys, int end) {
    for (std::size_t rank = 1; rank < keys.size(); ++rank) {
        if (!keys[rank]->same_prefix(*entry.keys[rank], end))
            return false;
    }
    return true;
}

bool Family::unpinned(const Entry& entry) const {
    return std::all_of(entry.pages.begin(), entry.pages.end(),
                       [&](const PrefixPage& page) {
                           return page.use_count() == page_references.at(*page);
                       }) &&
           std::all_of(entry.snapshots.begin(), entry.snapshots.end(),
                       [](const auto& snapshot) { return !snapshot || snapshot.use_count() == 1; });
}

const Entry* Family::get(const PrefixRankKeys& keys, int end, bool touch) {
    const auto found = index.find(keys.front()->key(end));
    if (found == index.end() || !matches_peers(*found->second, keys, end))
        return nullptr;
    if (touch)
        lru.splice(lru.end(), lru, found->second);
    return &*found->second;
}

const Entry* Family::deepest(const PrefixRankKeys& keys, int maximum, CheckpointStorage storage) {
    for (auto at = endpoints.lower_bound(maximum); at != endpoints.end(); ++at) {
        const auto* entry = get(keys, at->first);
        if (entry == nullptr)
            continue;
        if (storage == CheckpointStorage::any ||
            (entry->loan.front() != nullptr) == (storage == CheckpointStorage::loan))
            return entry;
    }
    return nullptr;
}

void Family::insert(Entry&& entry, int key_end) {
    if (const auto duplicate = index.find(entry.key); duplicate != index.end()) {
        if (!matches_peers(*duplicate->second, entry.keys, key_end))
            return;
        if (!entry.pages.empty())
            lru.splice(lru.end(), lru, duplicate->second);
        return;
    }
    const auto inserted = lru.insert(lru.end(), std::move(entry));
    const auto& item = *inserted;
    std::size_t referenced = 0;
    bool counted = false;
    try {
        index.emplace(item.key, inserted);
        ++endpoints[item.end];
        counted = true;
        for (const auto& page : item.pages) {
            ++page_references[*page];
            ++referenced;
        }
    } catch (...) {
        index.erase(item.key);
        if (counted) {
            const auto end = endpoints.find(item.end);
            if (--end->second == 0)
                endpoints.erase(end);
        }
        while (referenced != 0) {
            const auto page = page_references.find(*item.pages[--referenced]);
            if (--page->second == 0)
                page_references.erase(page);
        }
        lru.erase(inserted);
        throw;
    }
}

void Family::erase(EntryQueue::iterator position) {
    index.erase(position->key);
    if (const auto end = endpoints.find(position->end); --end->second == 0)
        endpoints.erase(end);
    for (const auto& page : position->pages) {
        if (const auto ref = page_references.find(*page); --ref->second == 0) {
            page_references.erase(ref);
        }
    }
    lru.erase(position);
}

bool load_chunk(Family& family, const PrefixRankKeys& keys, PrefixPages& output,
                ResidentPrefixPageRange range, bool draft, int& coverage) {
    for (auto at = family.endpoints.lower_bound(range.end);
         at != family.endpoints.end() && at->first > range.begin; ++at) {
        const int end = at->first;
        const auto* entry = family.get(keys, end + static_cast<int>(draft), true);
        if (entry == nullptr || entry->begin != range.begin)
            continue;
        output.insert(output.end(), entry->pages.begin(), entry->pages.end());
        coverage = end;
        return end - range.begin == prefix_gqa_chunk_tokens;
    }
    return false;
}

void lookup_pages(Family& family, const PrefixRankKeys& keys, PrefixPages& output, int maximum,
                  bool draft, int& coverage) {
    for (int begin = 0; begin < maximum; begin += prefix_gqa_chunk_tokens) {
        const int end = std::min(maximum, begin + prefix_gqa_chunk_tokens);
        if (!load_chunk(family, keys, output, {nullptr, begin, end}, draft, coverage))
            break;
    }
}

}

using residency::CheckpointSlab;
using residency::CheckpointStorage;
using residency::draft_family;
using residency::Entry;
using residency::Family;
using residency::LoanLock;
using residency::lookup_pages;
using residency::pages_for;
using residency::pool_limits;
using residency::ranked_key_tokens;
using residency::ranks_max;
using residency::state_family;
using residency::take_checkpoint;
using residency::target_family;

namespace {
std::vector<PoolRank> make_ranks(const SglangCachePoolOptionsV1& options) {
    const auto count = options.rank_count;
    if (options.ranks == nullptr || count == 0 || count > ranks_max || options.lanes <= 0 ||
        options.max_tokens < mxfp8_page_size || options.target_layers <= 0 ||
        options.target_layers > 1024 || options.max_pages < 0 || options.max_checkpoints < 0 ||
        options.lanes > std::numeric_limits<int>::max() / options.max_tokens) {
        throw std::invalid_argument("Invalid resident sequence-cache options");
    }
    std::vector<PoolRank> ranks;
    ranks.reserve(count);
    for (std::size_t index = 0; index < count; ++index)
        ranks.emplace_back(options.ranks[index]);
    return ranks;
}
}

PrefixResidency::State::State(const SglangCachePoolOptionsV1& options)
    : devices(make_ranks(options)), limits(pool_limits(devices, options)),
      automatic_checkpoints(options.max_checkpoints == 0),
      target(std::make_shared<PrefixSlab>(devices, limits.target, options.target_layers)),
      draft(options.draft != 0 ? std::make_shared<PrefixSlab>(devices, limits.draft, 1) : nullptr),
      checkpoints(options.enabled != 0
                      ? std::make_shared<CheckpointSlab>(devices, limits.checkpoints)
                      : nullptr) {
}

PrefixResidency::State::~State() {
    detach_loans();
}

bool PrefixResidency::State::evict(Family& family) {
    for (auto entry = family.lru.begin(); entry != family.lru.end(); ++entry) {
        if (family.unpinned(*entry)) {
            family.erase(entry);
            ++counters.evictions;
            return true;
        }
    }
    return false;
}

PrefixResidency::PrefixResidency(const SglangCachePoolOptionsV1& options)
    : state_(std::make_unique<State>(options)) {
}

PrefixResidency::~PrefixResidency() = default;

const std::shared_ptr<PrefixSlab>& PrefixResidency::target() const {
    return state_->target;
}

const std::shared_ptr<PrefixSlab>& PrefixResidency::draft() const {
    return state_->draft;
}

ResidentPrefixRead PrefixResidency::lookup(const PrefixRankKeys& keys, int max_restore,
                                           bool draft_wanted) {
    ResidentPrefixRead result;
    const int maximum = ranked_key_tokens(keys, static_cast<int>(state_->devices.size()));
    if (maximum <= 0)
        return result;
    const int max_checkpoint = std::min(maximum, max_restore);
    const std::scoped_lock lock(state_->mutex);
    if (state_->loan.owner.context != nullptr && state_->quarantined)
        return result;
    auto& resident = state_->resident;
    lookup_pages(resident[target_family], keys, result.gqa, maximum, false, result.gqa_tokens);
    if (draft_wanted && maximum > 1) {
        lookup_pages(resident[draft_family], keys, result.draft, maximum - 1, true,
                     result.draft_rows);
    }
    result.gqa_private_from = result.gqa_tokens;
    result.draft_private_from = result.draft_rows;
    int usable = std::min(result.gqa_tokens, max_checkpoint);
    if (draft_wanted)
        usable = std::min(usable, result.draft_rows + 1);
    auto& checkpoints = resident[state_family];
    const auto* matched = checkpoints.deepest(keys, max_checkpoint);
    if (matched != nullptr) {
        result.matched_gdn = matched->end;
        const auto* hit = matched->end <= usable && matched->loan.front() == nullptr
                              ? matched
                              : checkpoints.deepest(keys, usable, CheckpointStorage::primary);
        if (hit != nullptr) {
            result.gdn = hit->snapshots;
            result.gdn_tokens = hit->end;
        }
    }
    return result;
}

PrefixSnapshots PrefixResidency::lookup_checkpoint(const PrefixRankKeys& keys, int maximum,
                                                   int& end) {
    end = 0;
    maximum = std::min(maximum, ranked_key_tokens(keys, static_cast<int>(state_->devices.size())));
    if (maximum <= 0)
        return {};
    const std::scoped_lock lock(state_->mutex);
    if (state_->loan.owner.context != nullptr && state_->quarantined)
        return {};
    const auto* entry =
        state_->resident[state_family].deepest(keys, maximum, CheckpointStorage::primary);
    if (entry != nullptr) {
        end = entry->end;
        return entry->snapshots;
    }
    return {};
}

PrefixSnapshots PrefixResidency::find_checkpoint(const PrefixRankKeys& keys, int end) {
    if (end <= 0 || end % prefix_gdn_checkpoint_tokens != 0 ||
        end > ranked_key_tokens(keys, static_cast<int>(state_->devices.size())))
        return {};
    const std::scoped_lock lock(state_->mutex);
    if (state_->loan.owner.context != nullptr && state_->quarantined)
        return {};
    if (const auto* entry = state_->resident[state_family].get(keys, end);
        entry != nullptr && entry->loan.front() == nullptr)
        return entry->snapshots;
    return {};
}

void PrefixResidency::commit_lookup(const ResidentPrefixRead& result, const PrefixRankKeys& keys,
                                    int resident_gdn) {
    const std::scoped_lock lock(state_->mutex);
    if (resident_gdn > 0 && resident_gdn % prefix_gdn_checkpoint_tokens == 0 &&
        resident_gdn <= ranked_key_tokens(keys, static_cast<int>(state_->devices.size()))) {
        state_->resident[state_family].get(keys, resident_gdn, true);
    }
    auto& stats = state_->counters;
    stats.gqa_resident_hits += result.gqa_tokens > 0 ? 1 : 0;
    stats.gqa_resident_tokens += result.gqa_tokens;
    stats.gdn_resident_hits += result.matched_gdn > 0 ? 1 : 0;
    stats.gdn_resident_tokens += result.matched_gdn;
}

PrefixPages PrefixResidency::reserve_pages(const ResidentPrefixRead& read, int capacity,
                                           bool draft_wanted) {
    const auto& slab = draft_wanted ? state_->draft : state_->target;
    const auto& hits = draft_wanted ? read.draft : read.gqa;
    const int hit_rows = draft_wanted ? read.draft_private_from : read.gqa_private_from;
    const int count = pages_for(capacity);
    if (!slab || count > slab->capacity()) {
        throw CapacityError("Request exceeds resident KV page capacity", false);
    }
    const int shared = std::min(hit_rows / mxfp8_page_size, count);
    PrefixPages result;
    result.reserve(count);
    result.insert(result.end(), hits.begin(), hits.begin() + shared);
    const auto family = draft_wanted ? draft_family : target_family;
    const std::scoped_lock lock(state_->mutex);
    while (static_cast<int>(result.size()) < count) {
        auto page = slab->acquire();
        if (page) {
            result.push_back(std::move(page));
        } else if (!state_->evict(state_->resident[family])) {
            throw CapacityError("Resident KV pages are busy", true);
        }
    }
    return result;
}

PrefixSnapshots PrefixResidency::reserve_checkpoint() {
    if (!state_->checkpoints)
        return {};
    const std::scoped_lock operation(state_->loan_operations);
    const LoanLock coordinator(state_->loan);
    const std::scoped_lock lock(state_->mutex);
    if (state_->loan.owner.context != nullptr && state_->quarantined)
        throw CheckpointLoanError("Resident checkpoint storage is unavailable");
    for (;;) {
        auto snapshots = take_checkpoint(state_->checkpoints);
        if (snapshots.front())
            return snapshots;
        const bool reclaimed = state_->loan.owner.context != nullptr
                                   ? state_->reclaim_checkpoint()
                                   : state_->evict(state_->resident[state_family]);
        if (!reclaimed)
            return {};
    }
}

void PrefixResidency::publish_pages(const PrefixRankKeys& keys, ResidentPrefixPageRange range,
                                    bool draft_wanted) {
    const int key_end = range.end + static_cast<int>(draft_wanted);
    if (range.pages == nullptr || range.end <= range.begin ||
        key_end > ranked_key_tokens(keys, static_cast<int>(state_->devices.size())))
        return;
    const auto family = draft_wanted ? draft_family : target_family;
    auto key = keys.front()->key(key_end);
    if (key.empty())
        return;
    Entry entry;
    entry.key = std::move(key);
    entry.keys = keys;
    const auto count = pages_for(range.end) - (range.begin / mxfp8_page_size);
    entry.pages.assign(range.pages, range.pages + count);
    entry.begin = range.begin;
    entry.end = range.end;
    const std::scoped_lock lock(state_->mutex);
    state_->resident[family].insert(std::move(entry), key_end);
}

void PrefixResidency::publish_checkpoint(const PrefixRankKeys& keys, int end,
                                         const PrefixSnapshots& snapshots) {
    const auto world = state_->devices.size();
    if (end <= 0 || end % prefix_gdn_checkpoint_tokens != 0 ||
        end > ranked_key_tokens(keys, static_cast<int>(world)) ||
        std::any_of(snapshots.begin(), snapshots.begin() + world,
                    [](const auto& snapshot) { return !snapshot; }))
        return;
    Entry entry;
    entry.key = keys.front()->key(end);
    entry.keys = keys;
    entry.snapshots = snapshots;
    entry.end = end;
    const std::scoped_lock lock(state_->mutex);
    state_->resident[state_family].insert(std::move(entry), end);
}

void PrefixResidency::stats(SglangCachePoolStatsV1& result) const {
    const std::scoped_lock lock(state_->mutex);
    const auto& stats = state_->counters;
    result.gqa_page_capacity = state_->limits.target;
    result.gdn_slot_capacity = state_->limits.checkpoints;
    result.entries = static_cast<int>(state_->resident[state_family].lru.size());
    result.pages = static_cast<int>(state_->resident[target_family].page_references.size());
    result.draft_pages = static_cast<int>(state_->resident[draft_family].page_references.size());
    result.device_bytes = 0;
    result.draft_device_bytes = 0;
    for (int rank = 0; rank < target()->devices(); ++rank) {
        result.device_bytes += result.pages * target()->bytes_per_page(rank);
        if (draft())
            result.draft_device_bytes += result.draft_pages * draft()->bytes_per_page(rank);
    }
    if (state_->checkpoints) {
        for (const auto& rank : state_->checkpoints->ranks) {
            result.device_bytes += result.entries * rank.stride;
        }
    }
    result.gqa_resident_hits = stats.gqa_resident_hits;
    result.gqa_resident_tokens = stats.gqa_resident_tokens;
    result.gdn_resident_hits = stats.gdn_resident_hits;
    result.gdn_resident_tokens = stats.gdn_resident_tokens;
    result.evictions = stats.evictions;
}

bool PrefixResidency::park() {
    state_->detach_loans();
    const std::scoped_lock lock(state_->mutex);
    return !state_->quarantined;
}

void PrefixResidency::reset() {
    const std::scoped_lock operation(state_->loan_operations);
    const LoanLock coordinator(state_->loan);
    const std::scoped_lock lock(state_->mutex);
    if (state_->loan.owner.context != nullptr)
        state_->clear_loans(state_->resident[state_family]);
    state_->resident = {};
}

void PrefixResidency::quarantine() noexcept {
    const std::scoped_lock lock(state_->mutex);
    state_->quarantine_storage();
}

void PrefixResidency::State::quarantine_storage() noexcept {
    quarantined = true;
    target->quarantine();
    if (draft)
        draft->quarantine();
    if (checkpoints) {
        checkpoints->quarantined = true;
        for (const auto& rank : checkpoints->ranks) {
            if (rank.arena != nullptr)
                rank.arena->memory.quarantine();
        }
    }
}
}