#include "sglang/runtime/cache/prefix_residency.h"

#include "sglang/runtime/backend/device_arena.h"
#include "sglang/runtime/cache/lmcache_group.h"
#include "sglang/runtime/cache/prefix_cache_layout.h"
#include "sglang/runtime/cache/prefix_snapshot.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace sglang::decoder {
namespace {

struct LeaseRelease {
    SglangCacheLeaseV1* lease;
    void (*release)(SglangCacheLeaseV1*);

    void operator()(const void* data) const;
};

void LeaseRelease::operator()([[maybe_unused]] const void* data) const {
    release(lease);
}

using RankKeys = std::array<const SglangCacheKeysV1*, SGLANG_SEQUENCE_CACHE_MAX_RANKS>;

RankKeys cache_keys(const PrefixRankKeys& keys) {
    if (keys.size() > SGLANG_SEQUENCE_CACHE_MAX_RANKS)
        throw std::invalid_argument("Too many resident prefix ranks");
    RankKeys result{};
    for (std::size_t rank = 0; rank < keys.size(); ++rank) {
        if (!keys[rank])
            throw std::invalid_argument("Missing resident prefix rank keys");
        result[rank] = keys[rank]->handle();
    }
    return result;
}

SglangCacheLeaseV1* cache_lease(const auto& owner) {
    const auto* release = std::get_deleter<LeaseRelease>(owner);
    if (release == nullptr)
        throw std::invalid_argument("Missing resident prefix storage lease");
    return release->lease;
}

std::vector<SglangCachePageV1> export_pages(const PrefixPage* pages, std::size_t count) {
    std::vector<SglangCachePageV1> result;
    result.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
        const auto& page = pages[index];
        result.push_back({page.get(), cache_lease(page)});
    }
    return result;
}

PrefixPages import_pages(const SglangSequenceCacheV1& api, const SglangCachePageV1* pages,
                         std::size_t count) {
    PrefixPages result;
    result.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
        const auto& page = pages[index];
        api.retain_lease(page.lease);
        result.emplace_back(page.id, LeaseRelease{page.lease, api.release_lease});
    }
    return result;
}

std::shared_ptr<PrefixPrefillSnapshot> import_checkpoint(const SglangSequenceCacheV1& api,
                                                         const SglangCacheCheckpointV1& slot) {
    if (slot.lease == nullptr)
        return {};
    api.retain_lease(slot.lease);
    std::shared_ptr<void> storage(slot.data, LeaseRelease{slot.lease, api.release_lease});
    std::array<std::size_t, 4> sizes{};
    std::ranges::copy(slot.bytes, sizes.begin());
    return std::make_shared<PrefixPrefillSnapshot>(sizes, std::move(storage),
                                                   static_cast<std::byte*>(slot.data));
}

struct ResidentResult {
    const SglangSequenceCacheV1* api = nullptr;
    ResidentPrefixRead read;

    static void receive(void* context, const SglangCacheResidentV1* value);
};

void ResidentResult::receive(void* context, const SglangCacheResidentV1* value) {
    auto& result = *static_cast<ResidentResult*>(context);
    auto& read = result.read;
    read.gqa = import_pages(*result.api, value->gqa, value->gqa_count);
    read.draft = import_pages(*result.api, value->draft, value->draft_count);
    for (std::size_t rank = 0; rank < read.gdn.size(); ++rank)
        read.gdn[rank] = import_checkpoint(*result.api, value->gdn[rank]);
    read.gqa_tokens = value->gqa_tokens;
    read.draft_rows = value->draft_rows;
    read.gdn_tokens = value->gdn_tokens;
    read.matched_gdn = value->matched_gdn;
    read.gqa_private_from = value->gqa_private_from;
    read.draft_private_from = value->draft_private_from;
}

struct PoolInputs {
    explicit PoolInputs(const std::vector<int>& devices);

    std::array<std::shared_ptr<DeviceArena>, SGLANG_SEQUENCE_CACHE_MAX_RANKS> arenas{};
    std::array<SglangCachePoolRankV1, SGLANG_SEQUENCE_CACHE_MAX_RANKS> ranks{};
    std::string layout;
};

PoolInputs::PoolInputs(const std::vector<int>& devices) {
    if (devices.empty() || devices.size() > ranks.size())
        throw std::invalid_argument("Invalid resident prefix device count");
    for (std::size_t index = 0; index < devices.size(); ++index) {
        auto& rank = ranks[index];
        rank.device = devices[index];
        auto& arena = arenas[index];
        arena = DeviceArena::current(rank.device);
        const auto geometry = devices.size() == 1
                                  ? tp1_prefix_cache_layout
                                  : tp2_prefix_cache_layout(static_cast<int>(index));
        const auto sizes = prefix_gdn_state_bytes(geometry);
        std::ranges::copy(sizes, rank.checkpoint_bytes);
        rank.kv_heads = geometry.kv_heads;
        rank.memory = arena->cache_memory();
        rank.storage_owner = arena->identity();
        layout += prefix_cache_domain(geometry);
        layout += '\n';
    }
}

}

PrefixCapacityError::PrefixCapacityError(const char* message, bool retryable)
    : std::runtime_error(message), retryable(retryable) {
}

struct PrefixResidency::State {
    explicit State(SglangCapabilityV1 binding);

    SglangCapabilityV1 binding;
    const SglangSequenceCacheV1* api;
    std::shared_ptr<SglangCachePoolV1> pool;
    std::shared_ptr<PrefixSlab> target;
    std::shared_ptr<PrefixSlab> draft;
    bool loans_enabled = false;
};

PrefixResidency::State::State(SglangCapabilityV1 binding)
    : binding(binding), api(&sequence_cache_api(binding)) {
}

PrefixSlab::PrefixSlab(std::shared_ptr<SglangCachePoolV1> pool, const SglangSequenceCacheV1& api,
                       bool draft)
    : pool_(std::move(pool)), api_(&api),
      slab_(api_->pool_slab(pool_.get(), static_cast<int32_t>(draft))) {
}

PrefixSlab::~PrefixSlab() = default;

Mxfp8KvCache PrefixSlab::cache(CacheLocation location) const {
    SglangCacheSlabViewV1 result{};
    SglangErrorV1 error{};
    check_cache_status(api_->slab_view(slab_, location.rank, location.layer, &result, &error),
                       error);
    return {
        result.key_payload,  result.value_payload, result.key_scales,
        result.value_scales, result.page_count,    result.kv_heads,
    };
}

void PrefixSlab::copy_tail(int rank, TailCopy tail, cudaStream_t stream) const {
    SglangErrorV1 error{};
    check_cache_status(
        api_->slab_copy_tail(slab_, rank, tail.destination, tail.source, tail.rows, stream, &error),
        error);
}

PrefixResidency::PrefixResidency(const std::vector<int>& devices, bool enabled, bool draft,
                                 PrefixResidencyCapacity capacity)
    : state_(std::make_unique<State>(sequence_cache_binding())) {
    const PoolInputs input(devices);
    const SglangCacheIdentityV1 identity{
        cache_string(sequence_cache_semantics()),
        cache_string(input.layout),
        input.ranks.front().storage_owner,
    };
    const SglangCachePoolOptionsV1 options{
        identity,
        input.ranks.data(),
        devices.size(),
        static_cast<int32_t>(enabled),
        static_cast<int32_t>(draft),
        capacity.lanes,
        capacity.max_pages,
        capacity.max_checkpoints,
        QwenTextModel::max_position_embeddings,
        qwen_text_model.layer_count / qwen_text_model.full_attention_interval,
    };
    SglangErrorV1 error{};
    SglangCachePoolV1* pool = nullptr;
    auto& state = *state_;
    check_cache_status(state.api->create_pool(state.binding.context, &options, &pool, &error),
                       error);
    state.pool = {pool, state.api->release_pool};
    if (state.api->pool_slab(pool, 0) != nullptr)
        state.target = std::make_shared<PrefixSlab>(state.pool, *state.api, false);
    if (state.api->pool_slab(pool, 1) != nullptr)
        state.draft = std::make_shared<PrefixSlab>(state.pool, *state.api, true);
}

PrefixResidency::~PrefixResidency() = default;

const std::shared_ptr<PrefixSlab>& PrefixResidency::target() const {
    return state_->target;
}

const std::shared_ptr<PrefixSlab>& PrefixResidency::draft() const {
    return state_->draft;
}

ResidentPrefixRead PrefixResidency::lookup(const PrefixRankKeys& keys, int max_restore,
                                           bool draft) {
    const auto handles = cache_keys(keys);
    ResidentResult result{state_->api, {}};
    SglangErrorV1 error{};
    check_cache_status(state_->api->pool_lookup(state_->pool.get(), handles.data(), keys.size(),
                                                max_restore, static_cast<int32_t>(draft), &result,
                                                ResidentResult::receive, &error),
                       error);
    return std::move(result.read);
}

PrefixPages PrefixResidency::reserve_pages(const ResidentPrefixRead& read, int capacity,
                                           bool draft) {
    const auto& pages = draft ? read.draft : read.gqa;
    const auto shared = export_pages(pages.data(), pages.size());
    SglangCacheResidentV1 hit{};
    hit.gqa_private_from = read.gqa_private_from;
    hit.draft_private_from = read.draft_private_from;
    if (draft) {
        hit.draft = shared.data();
        hit.draft_count = shared.size();
    } else {
        hit.gqa = shared.data();
        hit.gqa_count = shared.size();
    }
    ResidentResult result{state_->api, {}};
    SglangErrorV1 error{};
    const auto status = state_->api->pool_reserve_pages(state_->pool.get(), &hit,
                                                        {capacity, static_cast<int32_t>(draft)},
                                                        &result, ResidentResult::receive, &error);
    if (status == SGLANG_CACHE_BUSY || status == SGLANG_CACHE_CAPACITY)
        throw PrefixCapacityError(error.message, status == SGLANG_CACHE_BUSY);
    check_cache_status(status, error);
    return draft ? std::move(result.read.draft) : std::move(result.read.gqa);
}

PrefixSnapshots PrefixResidency::lookup_checkpoint(const PrefixRankKeys& keys, int maximum,
                                                   int& end) {
    const auto handles = cache_keys(keys);
    ResidentResult result{state_->api, {}};
    SglangErrorV1 error{};
    check_cache_status(state_->api->pool_lookup_checkpoint(
                           state_->pool.get(), {handles.data(), keys.size(), maximum, 0}, &result,
                           ResidentResult::receive, &error),
                       error);
    end = result.read.gdn_tokens;
    return std::move(result.read.gdn);
}

PrefixSnapshots PrefixResidency::find_checkpoint(const PrefixRankKeys& keys, int end) {
    const auto handles = cache_keys(keys);
    ResidentResult result{state_->api, {}};
    SglangErrorV1 error{};
    check_cache_status(state_->api->pool_lookup_checkpoint(
                           state_->pool.get(), {handles.data(), keys.size(), end, 1}, &result,
                           ResidentResult::receive, &error),
                       error);
    return std::move(result.read.gdn);
}

bool PrefixResidency::enable_checkpoint_loans(std::span<const int> devices) {
    auto& state = *state_;
    if (state.loans_enabled)
        return true;
    if (devices.empty() || devices.size() > SGLANG_SEQUENCE_CACHE_MAX_RANKS ||
        state.api->struct_size < sizeof(SglangSequenceCacheV1) ||
        state.api->pool_set_checkpoint_loans == nullptr ||
        state.api->pool_restore_checkpoint_loan == nullptr)
        return false;
    std::array<std::shared_ptr<DeviceArena>, SGLANG_SEQUENCE_CACHE_MAX_RANKS> arenas;
    for (std::size_t rank = 0; rank < devices.size(); ++rank) {
        if (!DeviceArena::active(devices[rank]))
            return false;
        arenas[rank] = DeviceArena::current(devices[rank]);
    }
    SglangCacheLoanMemoryV1 memory{};
    if (!DeviceArena::checkpoint_loan_memory({arenas.data(), devices.size()}, memory))
        return false;
    const std::unique_ptr<void, void (*)(void*)> owner(memory.owner.context, memory.owner.release);
    SglangErrorV1 error{};
    const auto status = state.api->pool_set_checkpoint_loans(state.pool.get(), &memory, &error);
    if (status == SGLANG_CACHE_DECLINED)
        return false;
    check_cache_status(status, error);
    state.loans_enabled = true;
    return true;
}

void PrefixResidency::disable_checkpoint_loans() {
    auto& state = *state_;
    if (!state.loans_enabled)
        return;
    SglangErrorV1 error{};
    check_cache_status(state.api->pool_set_checkpoint_loans(state.pool.get(), nullptr, &error),
                       error);
    state.loans_enabled = false;
}

int PrefixResidency::restore_checkpoint(
    const PrefixRankKeys& keys, int maximum, int minimum,
    const std::array<CacheLoanRestoreRank, SGLANG_SEQUENCE_CACHE_MAX_RANKS>& ranks) {
    const auto& state = *state_;
    if (!state.loans_enabled || maximum <= minimum)
        return 0;
    const auto handles = cache_keys(keys);
    int32_t end = 0;
    SglangErrorV1 error{};
    const auto status = state.api->pool_restore_checkpoint_loan(
        state.pool.get(), {handles.data(), keys.size(), maximum, 0}, minimum, ranks.data(), &end,
        &error);
    if (status == SGLANG_CACHE_LOAN_ERROR)
        throw CheckpointLoanError(error.message);
    check_cache_status(status, error);
    return end;
}

void PrefixResidency::commit_lookup(const ResidentPrefixRead& result, const PrefixRankKeys& keys,
                                    int resident_gdn) {
    const auto handles = cache_keys(keys);
    SglangErrorV1 error{};
    check_cache_status(state_->api->pool_commit_lookup(
                           state_->pool.get(), handles.data(), keys.size(),
                           {result.gqa_tokens, result.matched_gdn, resident_gdn}, &error),
                       error);
}

void PrefixResidency::notify_released() {
    state_->api->pool_notify(state_->pool.get());
}

PrefixSnapshots PrefixResidency::reserve_checkpoint(bool* transfer_pending) {
    ResidentResult result{state_->api, {}};
    int32_t pending = 0;
    SglangErrorV1 error{};
    const auto status = state_->api->pool_reserve_checkpoint(
        state_->pool.get(), transfer_pending != nullptr ? &pending : nullptr, &result,
        ResidentResult::receive, &error);
    if (status == SGLANG_CACHE_LOAN_ERROR)
        throw CheckpointLoanError(error.message);
    check_cache_status(status, error);
    if (transfer_pending != nullptr)
        *transfer_pending = pending != 0;
    return std::move(result.read.gdn);
}

void PrefixResidency::wait_for_checkpoint() {
    state_->api->pool_wait_checkpoint(state_->pool.get());
}

void PrefixResidency::publish_pages(const PrefixRankKeys& keys,
                                    const std::shared_ptr<const LmCacheGroup>& io,
                                    ResidentPrefixPageRange range, bool draft, bool backed) {
    if (range.pages == nullptr || range.end <= range.begin)
        return;
    const auto count = ((range.end - 1) / mxfp8_page_size) + 1 - (range.begin / mxfp8_page_size);
    const auto handles = cache_keys(keys);
    const auto pages = export_pages(range.pages, count);
    const SglangCachePageRangeV1 input{pages.data(), pages.size(), range.begin, range.end};
    SglangErrorV1 error{};
    check_cache_status(state_->api->pool_publish_pages(state_->pool.get(), handles.data(),
                                                       keys.size(), io ? io->handle() : nullptr,
                                                       &input, static_cast<int32_t>(draft),
                                                       static_cast<int32_t>(backed), &error),
                       error);
}

void PrefixResidency::publish_checkpoint(const PrefixRankKeys& keys,
                                         const std::shared_ptr<const LmCacheGroup>& io, int end,
                                         const PrefixSnapshots& snapshots, bool backed) {
    if (!snapshots.front())
        return;
    const auto handles = cache_keys(keys);
    std::array<SglangCacheCheckpointV1, SGLANG_SEQUENCE_CACHE_MAX_RANKS> slots{};
    for (std::size_t rank = 0; rank < keys.size(); ++rank) {
        const auto& snapshot = snapshots[rank];
        if (!snapshot)
            throw std::invalid_argument("Missing resident prefix checkpoint rank");
        auto& slot = slots[rank];
        slot.data = snapshot->data();
        slot.lease = cache_lease(snapshot->storage_);
        std::ranges::copy(snapshot->sizes(), slot.bytes);
    }
    SglangErrorV1 error{};
    check_cache_status(
        state_->api->pool_publish_checkpoint(state_->pool.get(), handles.data(), keys.size(),
                                             io ? io->handle() : nullptr, end, slots.data(),
                                             static_cast<int32_t>(backed), &error),
        error);
}

SglangCachePoolStatsV1 PrefixResidency::stats() const {
    SglangCachePoolStatsV1 values{};
    state_->api->pool_stats(state_->pool.get(), &values);
    return values;
}

bool PrefixResidency::backup_pending() const {
    return stats().pending_backups != 0;
}

void PrefixResidency::reset() {
    SglangErrorV1 error{};
    check_cache_status(state_->api->pool_reset(state_->pool.get(), &error), error);
}

void PrefixResidency::quarantine() noexcept {
    state_->api->pool_quarantine(state_->pool.get());
}

}
