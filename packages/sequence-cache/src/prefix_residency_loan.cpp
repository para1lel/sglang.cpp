#include "include/prefix_residency_state.h"

#include <algorithm>

namespace sglang::cache {

using residency::CheckpointStorage;
using residency::EntryQueue;
using residency::Family;
using residency::LoanLock;
using residency::ranked_key_tokens;
using residency::ranks_max;
using residency::Reclaim;
using residency::state_family;

LoanLock::LoanLock(const SglangCacheLoanMemoryV1& memory) : memory_(memory) {
    if (memory_.enter != nullptr)
        memory_.enter(memory_.owner.context);
}

LoanLock::~LoanLock() {
    if (memory_.leave != nullptr)
        memory_.leave(memory_.owner.context);
}

bool PrefixResidency::State::attach_loans(const SglangCacheLoanMemoryV1& memory) {
    const auto& owner = memory.owner;
    if (!automatic_checkpoints || !checkpoints || limits.checkpoints == 0 ||
        owner.context == nullptr || owner.retain == nullptr || owner.release == nullptr ||
        memory.enter == nullptr || memory.leave == nullptr || memory.set_reclaimer == nullptr ||
        memory.try_allocate == nullptr || memory.release == nullptr ||
        memory.copy_and_wait == nullptr || memory.quarantine == nullptr)
        return false;
    const std::scoped_lock operation(loan_operations);
    if (loan.owner.context != nullptr)
        return loan.owner.context == owner.context;

    const LoanLock coordinator(memory);
    const std::scoped_lock lock(mutex);
    if (stopping || resetting || transferring() ||
        std::ranges::any_of(resident, [](const Family& family) {
            return family.transport_entries != 0 || family.backed_entries != 0;
        }))
        return false;
    owner.retain(owner.context);
    loan = memory;
    memory.set_reclaimer(owner.context, this, reclaim_loans);
    return true;
}

void PrefixResidency::State::detach_loans() {
    const std::scoped_lock operation(loan_operations);
    if (loan.owner.context == nullptr)
        return;
    const auto memory = loan;
    {
        const LoanLock coordinator(memory);
        const std::scoped_lock lock(mutex);
        clear_loans(resident[state_family]);
        memory.set_reclaimer(memory.owner.context, nullptr, nullptr);
        loan = {};
    }
    memory.owner.release(memory.owner.context);
}

void PrefixResidency::State::clear_loans(Family& entries) const {
    for (auto at = entries.lru.begin(); at != entries.lru.end();) {
        const auto item = at++;
        if ((*item)->loan.front() != nullptr) {
            loan.release(loan.owner.context, (*item)->loan.data());
            entries.erase(item);
        }
    }
}

void PrefixResidency::State::evict_checkpoint(Family& entries, EntryQueue::iterator victim) {
    if ((*victim)->loan.front() != nullptr)
        loan.release(loan.owner.context, (*victim)->loan.data());
    entries.erase(victim);
    ++counters.unbacked_evictions;
}

void PrefixResidency::State::reclaim_loans(void* cache, size_t rank, const void* address,
                                           size_t bytes) {
    auto& state = *static_cast<State*>(cache);
    const std::scoped_lock lock(state.mutex);
    auto& entries = state.resident[state_family];
    const auto begin = reinterpret_cast<uintptr_t>(address);
    const auto stride = state.checkpoints->ranks[rank].stride;
    const auto newest =
        std::find_if(entries.lru.rbegin(), entries.lru.rend(), [&](const auto& item) {
            const auto pointer = reinterpret_cast<uintptr_t>(item->loan[rank]);
            return pointer != 0 &&
                   (pointer <= begin ? begin - pointer < stride : pointer - begin < bytes);
        });
    const auto stop = newest.base();
    for (auto at = entries.lru.begin(); at != stop;) {
        const auto item = at++;
        if (entries.unpinned(**item))
            state.evict_checkpoint(entries, item);
    }
}

void PrefixResidency::State::copy_checkpoint(const SglangCacheLoanCopyRankV1* ranks,
                                             const std::array<void*, ranks_max>& pointers,
                                             bool migration) {
    SglangErrorV1 error{};
    int32_t complete = 0;
    const int status = loan.copy_and_wait(loan.owner.context, ranks, &complete, &error);
    if (status == 0 && complete != 0)
        return;
    if (complete == 0) {
        loan.quarantine(loan.owner.context, pointers.data());
        quarantine_storage();
    } else if (migration) {
        loan.release(loan.owner.context, pointers.data());
    }
    throw CheckpointLoanError(error.message[0] != '\0' ? error.message
                                                       : "Checkpoint loan copy did not complete");
}

Reclaim PrefixResidency::State::reclaim_checkpoint() {
    auto& entries = resident[state_family];
    auto first = std::find_if(entries.lru.begin(), entries.lru.end(),
                              [&](const auto& entry) { return entries.unpinned(*entry); });
    if (first == entries.lru.end())
        return Reclaim::exhausted;
    const auto primary_victim = std::find_if(first, entries.lru.end(), [&](const auto& entry) {
        return entry->loan.front() == nullptr && entries.unpinned(*entry);
    });
    if (primary_victim == entries.lru.end())
        return Reclaim::exhausted;

    std::array<std::size_t, ranks_max> bytes{};
    for (std::size_t rank = 0; rank < devices.size(); ++rank)
        bytes[rank] = checkpoints->ranks[rank].stride;
    std::array<void*, ranks_max> pointers{};
    for (;;) {
        SglangErrorV1 error{};
        const int status =
            loan.try_allocate(loan.owner.context, bytes.data(), pointers.data(), &error);
        if (status < 0)
            throw CheckpointLoanError(error.message);
        if (status != 0)
            break;
        if (first == primary_victim) {
            evict_checkpoint(entries, primary_victim);
            return Reclaim::reclaimed;
        }
        const auto victim = first++;
        evict_checkpoint(entries, victim);
        first = std::find_if(first, primary_victim,
                             [&](const auto& entry) { return entries.unpinned(*entry); });
    }

    auto& entry = **primary_victim;
    std::array<SglangCacheLoanCopyRankV1, ranks_max> copy{};
    for (std::size_t rank = 0; rank < devices.size(); ++rank) {
        const auto& source = *entry.snapshots[rank];
        auto* to = static_cast<std::byte*>(pointers[rank]);
        const auto* from = source.data;
        for (std::size_t plane = 0; plane < source.bytes.size(); ++plane) {
            copy[rank].destinations[plane] = to;
            copy[rank].sources[plane] = from;
            copy[rank].bytes[plane] = source.bytes[plane];
            to += source.bytes[plane];
            from += source.bytes[plane];
        }
    }
    copy_checkpoint(copy.data(), pointers, true);
    entry.loan = pointers;
    entry.snapshots = {};
    return Reclaim::reclaimed;
}

bool PrefixResidency::set_checkpoint_loans(const SglangCacheLoanMemoryV1* memory) {
    if (memory != nullptr)
        return state_->attach_loans(*memory);
    state_->detach_loans();
    return true;
}

int PrefixResidency::restore_checkpoint_loan(const PrefixRankKeys& keys, int maximum, int minimum,
                                             const SglangCacheLoanRestoreRankV1* ranks) {
    auto& state = *state_;
    maximum = std::min(maximum, ranked_key_tokens(keys, static_cast<int>(state.devices.size())));
    if (maximum <= minimum)
        return 0;
    const std::scoped_lock operation(state.loan_operations);
    if (state.loan.owner.context == nullptr)
        return 0;
    const LoanLock coordinator(state.loan);
    const std::scoped_lock lock(state.mutex);
    if (state.stopping || state.resetting)
        return 0;
    auto& entries = state.resident[state_family];
    const auto* entry = entries.deepest(keys, maximum, CheckpointStorage::loan);
    if (entry == nullptr || entry->end <= minimum)
        return 0;

    std::array<SglangCacheLoanCopyRankV1, ranks_max> copy{};
    for (std::size_t rank = 0; rank < state.devices.size(); ++rank) {
        const auto* from = static_cast<const std::byte*>(entry->loan[rank]);
        const auto& sizes = state.checkpoints->devices[rank].checkpoint_bytes;
        if (ranks[rank].stream == nullptr)
            throw std::invalid_argument("Missing checkpoint loan restore stream");
        copy[rank].stream = ranks[rank].stream;
        for (std::size_t plane = 0; plane < sizes.size(); ++plane) {
            if (sizes[plane] != 0 && ranks[rank].planes[plane] == nullptr)
                throw std::invalid_argument("Missing checkpoint loan restore plane");
            copy[rank].sources[plane] = from;
            copy[rank].destinations[plane] = ranks[rank].planes[plane];
            copy[rank].bytes[plane] = sizes[plane];
            from += sizes[plane];
        }
    }
    try {
        state.copy_checkpoint(copy.data(), entry->loan, false);
    } catch (...) {
        if (state.stopping)
            entries.erase(entries.index.find(entry->key)->second);
        throw;
    }
    const auto item = entries.index.find(entry->key)->second;
    entries.lru.splice(entries.lru.end(), entries.lru, item);
    return entry->end;
}

}
