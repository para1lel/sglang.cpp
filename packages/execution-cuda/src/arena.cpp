#include "sglang/execution_cuda/detail/arena.h"
#include "sglang/sequence_cache_api.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <ranges>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace sglang::execution {

ArenaError::ArenaError(cudaError_t status, const char* operation)
    : std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status)),
      status(status) {
}

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw ArenaError(status, operation);
}

namespace {

constexpr std::size_t block_alignment = 256;
constexpr std::size_t backing_alignment = SGLANG_CUDA_ARENA_BACKING_ALIGNMENT;
constexpr std::size_t startup_backing = std::size_t{1024} * 1024 * 1024;
constexpr std::size_t driver_headroom = std::size_t{2} * 1024 * 1024 * 1024;

std::size_t align_up(std::size_t bytes, std::size_t alignment) {
    if (bytes > std::numeric_limits<std::size_t>::max() - alignment + 1) {
        throw std::overflow_error("CUDA arena allocation size overflow");
    }
    return (bytes + alignment - 1) / alignment * alignment;
}

std::size_t align_down(std::size_t bytes, std::size_t alignment) {
    return bytes / alignment * alignment;
}

struct ReleaseBacking {
    ArenaRegistry* registry = nullptr;
    void operator()(void* pointer) const noexcept {
        const auto status = cudaFree(pointer);
        if (status != cudaSuccess)
            registry->cleanup_error.store(status);
        report(status, "Destroy CUDA arena backing");
    }
};

struct Regions {
    std::unique_ptr<void, ReleaseBacking> backing;
    std::size_t bytes = 0;
    std::size_t available = 0;
    std::map<std::size_t, std::size_t> free;
    std::map<std::size_t, std::size_t> occupied;

    explicit Regions(ArenaRegistry* registry = nullptr, std::size_t size = 0)
        : backing(nullptr, ReleaseBacking{registry}) {
        if (size == 0)
            return;
        free.emplace(0, size);
        void* base = nullptr;
        check(cudaMalloc(&base, size), "Create CUDA arena backing");
        backing.reset(base);
        bytes = available = size;
    }

    bool contains(const void* pointer) const {
        const auto address = reinterpret_cast<std::uintptr_t>(pointer);
        const auto first = reinterpret_cast<std::uintptr_t>(backing.get());
        return address >= first && address - first < bytes;
    }

    std::size_t offset(const void* pointer) const {
        return reinterpret_cast<std::uintptr_t>(pointer) -
               reinterpret_cast<std::uintptr_t>(backing.get());
    }

    void* take(std::size_t count) {
        const auto block = std::find_if(
            free.begin(), free.end(), [count](const auto& entry) { return count <= entry.second; });
        if (block == free.end())
            return nullptr;
        const auto [start, size] = *block;
        occupied.emplace(start, count);
        auto remainder = free.extract(block);
        if (size > count) {
            remainder.key() += count;
            remainder.mapped() -= count;
            free.insert(std::move(remainder));
        }
        available -= count;
        return static_cast<std::byte*>(backing.get()) + start;
    }

    std::size_t largest_free() const noexcept {
        std::size_t largest = 0;
        for (const auto& [start, size] : free)
            largest = std::max(largest, size);
        return largest;
    }

    void give(void* pointer) noexcept {
        auto block = occupied.extract(offset(pointer));
        if (block.empty())
            return;
        available += block.mapped();
        auto next = free.lower_bound(block.key());
        if (next != free.end() && block.key() + block.mapped() == next->first) {
            block.mapped() += next->second;
            next = free.erase(next);
        }
        if (next != free.begin()) {
            const auto previous = std::prev(next);
            if (previous->first + previous->second == block.key()) {
                previous->second += block.mapped();
                return;
            }
        }
        free.insert(next, std::move(block));
    }
};

}

struct Arena::State {
    struct Access;

    struct Deferred {
        void* pointer;
        cudaEvent_t event;
    };

    struct Config {
        int device;
        double utilization;
        ArenaRegistry* registry;
        bool isolated = false;
    };

    explicit State(Config config)
        : device(config.device), utilization(config.utilization), registry(*config.registry),
          isolated(config.isolated) {
        if (!std::isfinite(utilization) || utilization <= 0.0 || utilization > 1.0) {
            throw std::invalid_argument("GPU memory utilization must be in (0, 1]");
        }
        const ArenaDevice selected(device);
        check(selected.status, "Select device for CUDA arena startup");
        std::size_t free = 0;
        std::size_t total = 0;
        check(cudaMemGetInfo(&free, &total), "Measure CUDA arena budget");
        budget = std::min(static_cast<std::size_t>(static_cast<double>(total) * utilization),
                          free - std::min(free, driver_headroom));
        if (isolated) {
            const auto used = total - free;
            const auto limit = static_cast<std::size_t>(static_cast<double>(total) * utilization);
            budget = std::min(limit - std::min(limit, used), budget);
        }
    }

    State(const State&) = delete;
    State& operator=(const State&) = delete;
    State(State&&) = delete;
    State& operator=(State&&) = delete;

    ~State() {
        const ArenaDevice selected(device);
        auto status = selected.status;
        if (status != cudaSuccess) {
            report(status, "Select device to destroy CUDA arena");
        } else if (!deferred.empty() || unsafe_release) {
            status = cudaDeviceSynchronize();
            report(status, "Drain CUDA arena before teardown");
        }
        if (status == cudaSuccess) {
            for (const auto& entry : deferred) {
                const auto destroyed = cudaEventDestroy(entry.event);
                if (destroyed != cudaSuccess)
                    registry.cleanup_error.store(destroyed);
                report(destroyed, "Destroy arena event");
            }
        } else {
            registry.cleanup_error.store(status);
        }
        const auto dispose = [status](Regions& region) {
            if (status == cudaSuccess)
                region.backing.reset();
            else
                std::ignore = region.backing.release();
        };
        dispose(cache);
        dispose(general);
        for (auto& region : startup)
            dispose(region);
    }

    std::size_t remaining() const {
        std::size_t free = 0;
        std::size_t total = 0;
        check(cudaMemGetInfo(&free, &total), "Measure remaining CUDA arena budget");
        return std::min(budget - charged, free - std::min(free, driver_headroom));
    }

    void charge(std::size_t bytes) {
        if (committed) {
            if (bytes > external_reserved - external_in_use)
                throw ArenaError(cudaErrorMemoryAllocation, "Recharge CUDA arena reservation");
            external_in_use += bytes;
            return;
        }
        if (bytes > remaining()) {
            throw ArenaError(cudaErrorMemoryAllocation, "Charge CUDA arena startup allocation");
        }
        charged += bytes;
        external_in_use += bytes;
        external_reserved += bytes;
    }

    void* allocate_isolated_startup(std::size_t bytes) {
        if (bytes > remaining())
            throw ArenaError(cudaErrorMemoryAllocation, "Reserve isolated CUDA startup storage");
        Regions region(&registry, bytes);
        auto* pointer = region.take(bytes);
        startup.push_back(std::move(region));
        charged += bytes;
        return pointer;
    }

    void* allocate_startup(std::size_t bytes) {
        if (auto* pointer = take_startup(bytes))
            return pointer;
        const auto minimum = align_up(bytes, backing_alignment);
        const auto limit = align_down(remaining(), backing_alignment);
        if (minimum > limit) {
            throw ArenaError(cudaErrorMemoryAllocation, "Lease startup CUDA model storage");
        }
        const auto backing = std::min(limit, std::max(minimum, startup_backing));
        startup.emplace_back(&registry, backing);
        charged += backing;
        return startup.back().take(bytes);
    }

    void* take_startup(std::size_t count) {
        for (auto& region : startup) {
            if (auto* pointer = region.take(count))
                return pointer;
        }
        return nullptr;
    }

    void give(void* pointer) noexcept {
        if (general.contains(pointer)) {
            general.give(pointer);
        } else if (cache.contains(pointer)) {
            cache.give(pointer);
        } else {
            give_startup(pointer);
        }
    }

    void give_startup(void* pointer) noexcept {
        const auto region = std::ranges::find_if(
            startup, [pointer](const auto& entry) { return entry.contains(pointer); });
        if (region == startup.end())
            return;

        region->give(pointer);
        if (!isolated || committed || region->available != region->bytes)
            return;
        const ArenaDevice selected(device);
        if (selected.status != cudaSuccess) {
            unsafe_release = true;
            registry.cleanup_error.store(selected.status);
            return;
        }
        charged -= region->bytes;
        startup.erase(region);
    }

    void reclaim() {
        if (deferred.empty())
            return;
        const ArenaDevice selected(device);
        check(selected.status, "Select device to reclaim CUDA arena leases");
        for (std::size_t i = 0; i < deferred.size();) {
            const auto entry = deferred[i];
            const auto status = cudaEventQuery(entry.event);
            if (status == cudaErrorNotReady) {
                ++i;
                continue;
            }
            check(status, "Query CUDA arena lease completion");
            check(cudaEventDestroy(entry.event), "Destroy completed CUDA arena event");
            give(entry.pointer);
            deferred[i] = deferred.back();
            deferred.pop_back();
        }
    }

    void* allocate(Regions& region, std::size_t bytes) {
        reclaim();
        const auto count = align_up(bytes, block_alignment);
        if (auto* pointer = region.take(count))
            return pointer;
        if (&region == &general) {
            if (auto* pointer = take_startup(count))
                return pointer;
        }
        throw ArenaError(cudaErrorMemoryAllocation, "Lease CUDA arena storage");
    }

    int device;
    const double utilization;
    ArenaRegistry& registry;
    const bool isolated;
    mutable std::mutex mutex;
    std::weak_ptr<ArenaLoanGroup> loans;
    std::size_t loan_rank = 0;
    bool loan_fault = false;
    std::size_t budget = 0;
    std::size_t charged = 0;
    std::size_t external_reserved = 0;
    std::size_t external_in_use = 0;
    bool committed = false;
    bool unsafe_release = false;
    void check_loan_fault() const {
        if (loan_fault)
            throw ArenaError(cudaErrorUnknown,
                             "Use CUDA arena after an incomplete checkpoint copy");
    }

    std::vector<int> peer_readers;
    Regions general;
    Regions cache;
    std::vector<Regions> startup;
    std::vector<Deferred> deferred;
};

struct ArenaLoanGroup {
    using State = Arena::State;

    struct Loan {
        std::size_t bytes;
        std::size_t pair;
    };

    struct Rank {
        std::shared_ptr<Arena> arena;
        std::map<std::size_t, Loan> loans;
        std::size_t start = 0;
        std::size_t count = 0;
        std::size_t live = 0;
        std::size_t peak = 0;
        std::size_t ordinary_peak = 0;
    };

    struct Registration {
        explicit Registration(const std::shared_ptr<ArenaLoanGroup>& owner) : group(owner) {
        }
        ~Registration() {
            group->detach();
        }
        Registration(const Registration&) = delete;
        Registration& operator=(const Registration&) = delete;
        Registration(Registration&&) = delete;
        Registration& operator=(Registration&&) = delete;

        static void retain_owner(void* context) noexcept {
            static_cast<Registration*>(context)->references.fetch_add(1, std::memory_order_relaxed);
        }

        static void release_owner(void* context) noexcept {
            auto* owner = static_cast<Registration*>(context);
            if (owner->references.fetch_sub(1, std::memory_order_acq_rel) == 1)
                delete owner;
        }

        static void set_reclaimer(void* context, void* cache_context,
                                  SglangCacheLoanEvictV1 callback) noexcept {
            get(context).set_reclaimer(cache_context, callback);
        }

        static int try_allocate(void* context, const size_t* bytes, void** pointers,
                                SglangErrorV1* error) {
            try {
                if (bytes == nullptr || pointers == nullptr)
                    throw std::invalid_argument(
                        "CUDA checkpoint loan sizes and output are required");
                return static_cast<int>(get(context).try_allocate(bytes, pointers));
            } catch (const std::exception& failure) {
                set_error(error, failure.what(), "");
                return -1;
            }
        }

        static int copy_and_wait(void* context, const SglangCacheLoanCopyRankV1* copies,
                                 int32_t* complete, SglangErrorV1* error) {
            const auto status = copies != nullptr && complete != nullptr
                                    ? get(context).copy_and_wait(copies, *complete)
                                    : cudaErrorInvalidValue;
            if (status == cudaSuccess)
                return 0;
            set_error(error, "Copy CUDA checkpoint loan: ", cudaGetErrorString(status));
            return -1;
        }

        static void set_error(SglangErrorV1* error, std::string_view message,
                              std::string_view detail) noexcept {
            if (error == nullptr)
                return;
            const auto capacity = sizeof(error->message) - 1;
            const auto size = message.copy(error->message, capacity);
            const auto extra = detail.copy(error->message + size, capacity - size);
            error->message[size + extra] = '\0';
        }

        static ArenaLoanGroup& get(void* context) {
            return *static_cast<Registration*>(context)->group;
        }

        std::shared_ptr<ArenaLoanGroup> group;
        std::atomic_size_t references{1};
    };

    explicit ArenaLoanGroup(std::span<const std::shared_ptr<Arena>> arenas)
        : ranks(rank_storage.data(), arenas.size()) {
        for (std::size_t i = 0; i < arenas.size(); ++i) {
            ranks[i].arena = arenas[i];
            streams[i].arena = arenas[i].get();
        }
    }

    bool attach(const std::shared_ptr<ArenaLoanGroup>& group) {
        auto& registry = ranks.front().arena->state_->registry;
        const std::scoped_lock registry_lock(registry.mutex);
        std::array<std::unique_lock<std::mutex>, SGLANG_SEQUENCE_CACHE_MAX_RANKS> locks;
        for (std::size_t i = 0; i < ranks.size(); ++i) {
            const auto& rank = ranks[i];
            auto& state = *rank.arena->state_;
            if (&state.registry != &registry ||
                std::any_of(locks.begin(), locks.end(),
                            [&state](const auto& lock) { return lock.mutex() == &state.mutex; }))
                return false;
            locks[i] = std::unique_lock(state.mutex);
            if (!state.committed || !state.loans.expired() || state.loan_fault)
                return false;
        }
        for (std::size_t i = 0; i < ranks.size(); ++i) {
            auto& state = *ranks[i].arena->state_;
            state.loans = group;
            state.loan_rank = i;
            ranks[i].ordinary_peak = state.general.bytes - state.general.available;
        }
        attached = true;
        return true;
    }

    void detach() noexcept {
        const std::scoped_lock lock(mutex);
        if (!attached)
            return;
        set_reclaimer(nullptr, nullptr);
        for (const auto& rank : ranks) {
            auto& state = *rank.arena->state_;
            const std::scoped_lock arena_lock(state.mutex);
            state.loans.reset();
        }
        attached = false;
    }

    void set_reclaimer(void* owner, SglangCacheLoanEvictV1 callback) noexcept {
        if (evict != nullptr && (owner != cache || callback != evict) && ranks.front().live != 0)
            fail_closed();
        cache = owner;
        evict = callback;
    }

    void fail_closed() noexcept {
        for (const auto& rank : ranks) {
            auto& state = *rank.arena->state_;
            const std::scoped_lock lock(state.mutex);
            state.unsafe_release = true;
            state.loan_fault = true;
        }
    }

    static bool intersects(const Rank& rank, std::size_t start, std::size_t count) {
        if (rank.loans.empty() || start + count <= rank.loans.begin()->first)
            return false;
        auto next = rank.loans.lower_bound(start);
        if (next != rank.loans.end() && next->first < start + count)
            return true;
        if (next == rank.loans.begin())
            return false;
        --next;
        return next->first + next->second.bytes > start;
    }

    void* allocate(State& state, std::size_t bytes,
                   std::unique_lock<std::mutex>& arena_lock) const {
        state.reclaim();
        const auto count = align_up(bytes, block_alignment);
        auto* pointer = state.general.take(count);
        if (pointer == nullptr) {
            if (auto* startup = state.take_startup(count))
                return startup;
            throw ArenaError(cudaErrorMemoryAllocation, "Lease CUDA arena storage");
        }
        const auto start = state.general.offset(pointer);
        const auto& rank = ranks[state.loan_rank];
        if (intersects(rank, start, count)) {
            try {
                arena_lock.unlock();
                evict(cache, state.loan_rank, pointer, count);
                arena_lock.lock();
                state.check_loan_fault();
                if (intersects(rank, start, count)) {
                    throw ArenaError(cudaErrorUnknown,
                                     "Checkpoint cache did not release CUDA arena loan blockers");
                }
            } catch (...) {
                if (!arena_lock.owns_lock())
                    arena_lock.lock();
                state.general.give(pointer);
                throw;
            }
        }
        auto& peak = ranks[state.loan_rank].ordinary_peak;
        peak = std::max(peak, state.general.bytes - state.general.available);
        return pointer;
    }

    static bool find_high(const Regions& general, Rank& rank) {
        for (const auto& [start, bytes] : general.free | std::views::reverse) {
            auto end = start + bytes;
            auto loan = rank.loans.lower_bound(end);
            while (loan != rank.loans.begin()) {
                --loan;
                if (loan->first < start)
                    break;
                if (end - loan->first - loan->second.bytes >= rank.count) {
                    rank.start = end - rank.count;
                    return true;
                }
                end = loan->first;
            }
            if (end - start >= rank.count) {
                rank.start = end - rank.count;
                return true;
            }
        }
        return false;
    }

    bool try_allocate(const std::size_t* bytes, void** pointers) {
        std::fill_n(pointers, ranks.size(), nullptr);
        if (evict == nullptr)
            return false;
        for (std::size_t i = 0; i < ranks.size(); ++i) {
            auto& rank = ranks[i];
            if (bytes[i] == 0)
                throw std::invalid_argument("Lease empty CUDA checkpoint loan");
            rank.count = align_up(bytes[i], block_alignment);
            auto& state = *rank.arena->state_;
            const std::scoped_lock lock(state.mutex);
            state.check_loan_fault();
            if (!find_high(state.general, rank))
                return false;
        }

        const auto pair = ranks.front().start;
        std::size_t claimed = 0;
        try {
            for (auto& rank : ranks) {
                rank.loans.emplace(rank.start, Loan{rank.count, pair});
                ++claimed;
            }
        } catch (...) {
            for (std::size_t i = 0; i < claimed; ++i)
                ranks[i].loans.erase(ranks[i].start);
            throw;
        }
        for (std::size_t i = 0; i < ranks.size(); ++i) {
            auto& rank = ranks[i];
            rank.live += rank.count;
            rank.peak = std::max(rank.peak, rank.live);
            pointers[i] =
                static_cast<std::byte*>(rank.arena->state_->general.backing.get()) + rank.start;
        }
        return true;
    }

    void release(void* const* pointers) const noexcept {
        const auto pair = ranks.front().arena->state_->general.offset(pointers[0]);
        for (std::size_t i = 0; i < ranks.size(); ++i) {
            const auto& rank = ranks[i];
            const auto offset = rank.arena->state_->general.offset(pointers[i]);
            const auto loan = rank.loans.find(offset);
            if (loan == rank.loans.end() || loan->second.pair != pair)
                return;
        }
        for (std::size_t i = 0; i < ranks.size(); ++i) {
            auto& rank = ranks[i];
            const auto offset = rank.arena->state_->general.offset(pointers[i]);
            rank.live -= rank.loans.extract(offset).mapped().bytes;
        }
    }

    static std::size_t largest_physical(const Regions& general, const Rank& rank) {
        std::size_t largest = 0;
        auto loan = rank.loans.begin();
        for (const auto& [start, bytes] : general.free) {
            auto next = start;
            while (loan != rank.loans.end() && loan->first < start + bytes) {
                largest = std::max(largest, loan->first - next);
                next = loan->first + loan->second.bytes;
                ++loan;
            }
            largest = std::max(largest, start + bytes - next);
        }
        return largest;
    }

    cudaError_t copy_and_wait(const SglangCacheLoanCopyRankV1* copies, int32_t& complete) {
        return copy_checkpoint_ranks(std::span(streams).first(ranks.size()), copies, complete);
    }

    std::mutex mutex;
    std::array<Rank, SGLANG_SEQUENCE_CACHE_MAX_RANKS> rank_storage;
    std::span<Rank> ranks;
    std::array<ArenaLoanStream, SGLANG_SEQUENCE_CACHE_MAX_RANKS> streams;
    void* cache = nullptr;
    SglangCacheLoanEvictV1 evict = nullptr;
    bool attached = false;
};

struct Arena::State::Access {
    explicit Access(State& state) : arena(state.mutex) {
        while ((group = state.loans.lock())) {
            arena.unlock();
            coordination = std::unique_lock(group->mutex);
            arena.lock();
            if (state.loans.lock() == group)
                break;
            arena.unlock();
            coordination.unlock();
            group.reset();
            arena.lock();
        }
    }

    std::shared_ptr<ArenaLoanGroup> group;
    std::unique_lock<std::mutex> coordination;
    std::unique_lock<std::mutex> arena;
};

bool Arena::checkpoint_loan_memory(std::span<const std::shared_ptr<Arena>> arenas,
                                   SglangCacheLoanMemoryV1& memory) {
    memory = {};
    if (arenas.empty() || arenas.size() > SGLANG_SEQUENCE_CACHE_MAX_RANKS)
        return false;
    const auto group = std::make_shared<ArenaLoanGroup>(arenas);
    using Registration = ArenaLoanGroup::Registration;
    auto registration = std::make_unique<Registration>(group);
    if (!group->attach(group))
        return false;
    memory = {
        sizeof(SglangCacheLoanMemoryV1),
        {
            registration.get(),
            Registration::retain_owner,
            Registration::release_owner,
        },
        [](void* context) { Registration::get(context).mutex.lock(); },
        [](void* context) { Registration::get(context).mutex.unlock(); },
        Registration::set_reclaimer,
        Registration::try_allocate,
        [](void* context, void* const* pointers) {
            if (pointers != nullptr)
                Registration::get(context).release(pointers);
        },
        Registration::copy_and_wait,
        [](void* context, void* const* pointers) {
            auto& group = Registration::get(context);
            group.fail_closed();
            if (pointers != nullptr)
                group.release(pointers);
        },
        {},
        arenas.size(),
    };
    for (std::size_t i = 0; i < arenas.size(); ++i)
        memory.storage_owners[i] = reinterpret_cast<std::uintptr_t>(arenas[i].get());
    std::ignore = registration.release();
    return true;
}

std::shared_ptr<Arena> Arena::start(ArenaRegistry& entries, int device, double utilization) {
    const std::scoped_lock lock(entries.mutex);
    auto& slot = entries.devices[device];
    if (auto arena = slot.lock()) {
        if (arena->state_->utilization != utilization) {
            throw std::invalid_argument(
                "CUDA arena already has a different GPU memory utilization");
        }
        if (!arena->committed())
            throw std::logic_error("CUDA arena startup is still in progress");
        return arena;
    }
    auto arena = std::shared_ptr<Arena>(
        new Arena(std::make_unique<State>(State::Config{device, utilization, &entries})));
    slot = arena;
    return arena;
}

std::shared_ptr<Arena> Arena::start_isolated(ArenaRegistry& entries, int device,
                                             double utilization) {
    return std::shared_ptr<Arena>(
        new Arena(std::make_unique<State>(State::Config{device, utilization, &entries, true})));
}

std::shared_ptr<Arena> Arena::current(ArenaRegistry& entries, int device) {
    const std::scoped_lock lock(entries.mutex);
    const auto slot = entries.devices.find(device);
    if (slot != entries.devices.end()) {
        if (auto arena = slot->second.lock())
            return arena;
    }
    throw std::logic_error("CUDA device has no startup arena");
}

bool Arena::active(ArenaRegistry& entries, int device) {
    const std::scoped_lock lock(entries.mutex);
    const auto slot = entries.devices.find(device);
    return slot != entries.devices.end() && !slot->second.expired();
}

Arena::Arena(std::unique_ptr<State> state) : state_(std::move(state)) {
    if (state_->isolated)
        ++state_->registry.isolated_owners;
}

Arena::~Arena() {
    if (!state_->isolated)
        return;
    auto& registry = state_->registry;
    state_.reset();
    --registry.isolated_owners;
}

void Arena::charge_startup_bytes(std::size_t bytes) {
    const std::scoped_lock lock(state_->mutex);
    const ArenaDevice selected(state_->device);
    check(selected.status, "Select device for CUDA arena startup charge");
    state_->charge(bytes);
}

void Arena::refund_startup_bytes(std::size_t bytes) noexcept {
    const std::scoped_lock lock(state_->mutex);
    const auto refund = std::min(state_->external_in_use, bytes);
    state_->external_in_use -= refund;
    if (!state_->committed) {
        state_->external_reserved -= refund;
        state_->charged -= refund;
    }
}

std::size_t Arena::startup_remaining_bytes() const {
    const std::scoped_lock lock(state_->mutex);
    if (state_->committed)
        throw std::logic_error("CUDA arena has already started");
    const ArenaDevice selected(state_->device);
    check(selected.status, "Select device to measure CUDA arena budget");
    return state_->remaining();
}

bool Arena::committed() const {
    const std::scoped_lock lock(state_->mutex);
    return state_->committed;
}

void Arena::commit(std::size_t cache_bytes) {
    const std::scoped_lock lock(state_->mutex);
    if (state_->committed)
        throw std::logic_error("CUDA arena has already started");
    const ArenaDevice selected(state_->device);
    check(selected.status, "Select device to reserve CUDA arena backing");
    const auto amount = align_down(state_->remaining(), backing_alignment);
    const auto cache_amount = align_down(std::min(cache_bytes, amount), backing_alignment);
    Regions general(&state_->registry, amount - cache_amount);
    Regions cache(&state_->registry, cache_amount);
    state_->general = std::move(general);
    state_->cache = std::move(cache);
    state_->committed = true;
}

void Arena::commit_workspace(std::size_t bytes) {
    const std::scoped_lock lock(state_->mutex);
    if (!state_->isolated || state_->committed)
        throw std::logic_error("Expected an isolated CUDA arena in startup");
    const ArenaDevice selected(state_->device);
    check(selected.status, "Select device to reserve CUDA workspace backing");
    const auto amount = align_up(bytes, backing_alignment);
    if (amount > state_->remaining())
        throw ArenaError(cudaErrorMemoryAllocation, "Reserve committed CUDA workspace backing");
    state_->general = Regions(&state_->registry, amount);
    state_->committed = true;
}

void Arena::enable_peer_access(int reader) {
    const std::scoped_lock lock(state_->mutex);
    const auto& readers = state_->peer_readers;
    if (std::find(readers.begin(), readers.end(), reader) != readers.end())
        return;
    if (reader == state_->device)
        return;
    int access = 0;
    check(cudaDeviceCanAccessPeer(&access, reader, state_->device), "Check CUDA arena peer access");
    if (access == 0)
        return;
    const ArenaDevice selected(reader);
    check(selected.status, "Select reader for CUDA arena peer access");
    const auto status = cudaDeviceEnablePeerAccess(state_->device, 0);
    if (status == cudaErrorPeerAccessAlreadyEnabled || status == cudaErrorTooManyPeers ||
        status == cudaErrorPeerAccessUnsupported || status == cudaErrorMemoryAllocation) {
        const auto recorded = cudaGetLastError();
        if (recorded != status)
            check(recorded, "Check state after CUDA arena peer setup");
        if (status != cudaErrorPeerAccessAlreadyEnabled)
            return;
    } else {
        check(status, "Enable CUDA arena peer access");
    }
    state_->peer_readers.push_back(reader);
}

bool Arena::allows_peer_access(int reader) const {
    const std::scoped_lock lock(state_->mutex);
    const auto& readers = state_->peer_readers;
    return std::find(readers.begin(), readers.end(), reader) != readers.end();
}

std::size_t Arena::budget_bytes() const {
    return state_->budget;
}

void* Arena::allocate(std::size_t bytes) {
    if (bytes == 0)
        throw ArenaError(cudaErrorInvalidValue, "Lease empty CUDA arena storage");
    State::Access access(*state_);
    state_->check_loan_fault();
    if (access.group)
        return access.group->allocate(*state_, bytes, access.arena);
    if (state_->committed)
        return state_->allocate(state_->general, bytes);
    const ArenaDevice selected(state_->device);
    check(selected.status, "Select device to allocate startup CUDA storage");
    const auto count = align_up(bytes, block_alignment);
    if (state_->isolated)
        return state_->allocate_isolated_startup(count);
    return state_->allocate_startup(count);
}

void* Arena::allocate_cache(std::size_t bytes) {
    if (bytes == 0)
        throw ArenaError(cudaErrorInvalidValue, "Lease empty CUDA cache storage");
    const std::scoped_lock lock(state_->mutex);
    state_->check_loan_fault();
    if (!state_->committed)
        throw std::logic_error("CUDA arena cache backing is not initialized");
    return state_->allocate(state_->cache, bytes);
}

void Arena::release(void* pointer) noexcept {
    if (pointer == nullptr)
        return;
    const std::scoped_lock lock(state_->mutex);
    state_->give(pointer);
}

cudaError_t Arena::release_after(void* pointer, cudaStream_t stream) noexcept {
    if (pointer == nullptr)
        return cudaSuccess;
    const std::scoped_lock lock(state_->mutex);
    const ArenaDevice selected(state_->device);
    if (selected.status != cudaSuccess) {
        state_->unsafe_release = true;
        return selected.status;
    }
    cudaEvent_t event = nullptr;
    auto status = cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
    if (status == cudaSuccess)
        status = cudaEventRecord(event, stream);
    if (status == cudaSuccess) {
        try {
            state_->deferred.push_back({pointer, event});
            return cudaSuccess;
        } catch (...) {
            status = cudaErrorMemoryAllocation;
        }
    }
    if (event != nullptr)
        report(cudaEventDestroy(event), "Destroy unqueued CUDA arena event");
    if (cudaStreamSynchronize(stream) == cudaSuccess)
        state_->give(pointer);
    else
        state_->unsafe_release = true;
    return status;
}

void Arena::quarantine() noexcept {
    const std::scoped_lock lock(state_->mutex);
    state_->unsafe_release = true;
}

void Arena::reclaim() {
    const std::scoped_lock lock(state_->mutex);
    state_->reclaim();
}

std::size_t Arena::capacity() const {
    const std::scoped_lock lock(state_->mutex);
    return state_->charged + state_->general.bytes + state_->cache.bytes;
}

std::size_t Arena::available_bytes() {
    const State::Access access(*state_);
    state_->check_loan_fault();
    state_->reclaim();
    auto available = state_->general.available;
    for (const auto& region : state_->startup)
        available += region.available;
    return available;
}

SglangCudaArenaLoanStatsV1 Arena::loan_stats() {
    const State::Access access(*state_);
    state_->check_loan_fault();
    state_->reclaim();
    const auto& general = state_->general;
    const auto used = general.bytes - general.available;
    const auto largest = general.largest_free();
    SglangCudaArenaLoanStatsV1 stats{
        general.available, largest, general.available, largest, 0, 0, used, used,
    };
    if (access.group) {
        const auto& rank = access.group->ranks[state_->loan_rank];
        stats.physical_available_bytes -= rank.live;
        stats.largest_physical_free_bytes = ArenaLoanGroup::largest_physical(general, rank);
        stats.loan_bytes = rank.live;
        stats.peak_loan_bytes = rank.peak;
        stats.peak_ordinary_general_bytes = rank.ordinary_peak;
    }
    for (const auto& region : state_->startup) {
        const auto free = region.largest_free();
        stats.available_bytes += region.available;
        stats.physical_available_bytes += region.available;
        stats.largest_free_bytes = std::max(stats.largest_free_bytes, free);
        stats.largest_physical_free_bytes = std::max(stats.largest_physical_free_bytes, free);
    }
    return stats;
}

std::size_t Arena::cache_capacity() const {
    const std::scoped_lock lock(state_->mutex);
    return state_->cache.bytes;
}

std::size_t Arena::cache_available_bytes() {
    const std::scoped_lock lock(state_->mutex);
    state_->check_loan_fault();
    state_->reclaim();
    return state_->cache.available;
}

int Arena::device() const noexcept {
    return state_->device;
}

void Arena::report_cleanup_error(cudaError_t status) const noexcept {
    if (status != cudaSuccess)
        state_->registry.cleanup_error.store(status);
}

}
