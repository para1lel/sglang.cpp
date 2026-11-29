#include "sglang/sequence_cache/detail/residency.h"

#include <limits>
#include <mutex>
#include <numeric>
#include <utility>

namespace sglang::cache {
namespace {

std::size_t payload_bytes(int heads) {
    return static_cast<std::size_t>(heads) * mxfp8_head_dim * mxfp8_page_size;
}

std::size_t scale_bytes(int heads) {
    return static_cast<std::size_t>(heads) * mxfp8_groups * mxfp8_page_size;
}

void copy_tail_scales(const Memory& memory, std::uint8_t* plane, int heads,
                      PrefixSlab::TailCopy tail, void* stream) {
    const auto stride = scale_bytes(heads);
    auto* to = plane + (tail.destination * stride);
    const auto* from = plane + (tail.source * stride);
    constexpr auto pitch = (mxfp8_page_size / mxfp8_group_size) * mxfp8_groups;
    const int lanes = tail.rows % mxfp8_group_size;
    const auto width = (tail.rows / mxfp8_group_size) * mxfp8_groups;
    if (lanes == 0) {
        memory.copy(to, from, pitch, width, static_cast<std::size_t>(heads) * mxfp8_group_size,
                    stream);
        return;
    }
    for (int head = 0; head < heads; ++head) {
        const int offset = head * mxfp8_group_size * pitch;
        memory.copy(to + offset, from + offset, pitch, width + mxfp8_groups, lanes, stream);
        const auto rest = offset + (lanes * pitch);
        if (width > 0) {
            memory.copy(to + rest, from + rest, pitch, width, mxfp8_group_size - lanes, stream);
        }
    }
}

}

struct PrefixSlab::State {
    State() = default;
    State(const State&) = delete;
    State& operator=(const State&) = delete;
    State(State&&) = delete;
    State& operator=(State&&) = delete;
    struct Rank {
        Memory memory;
        std::uint8_t* base;
        int heads;
    };

    ~State() {
        for (const auto& rank : ranks) {
            if (!quarantined)
                rank.memory.deallocate(rank.base);
        }
    }

    std::mutex mutex;
    std::vector<Rank> ranks;
    std::vector<int> free;
    int slots = 0;
    int layers = 0;
    bool quarantined = false;
};

PrefixSlab::PrefixSlab(const std::vector<PoolRank>& devices, int slots, int layers)
    : state_(std::make_shared<State>()) {
    if (devices.empty() || devices.size() > SGLANG_SEQUENCE_CACHE_MAX_RANKS || slots < 1 ||
        layers < 1) {
        throw std::invalid_argument("Invalid resident prefix slab geometry");
    }
    state_->slots = slots;
    state_->layers = layers;
    state_->free.resize(slots);
    std::iota(state_->free.rbegin(), state_->free.rend(), 0);
    state_->ranks.reserve(devices.size());
    for (const auto& device : devices) {
        const auto heads = device.kv_heads;
        const auto bytes = std::size_t{2} * layers * (payload_bytes(heads) + scale_bytes(heads));
        if (static_cast<std::size_t>(slots) > std::numeric_limits<std::size_t>::max() / bytes)
            throw std::invalid_argument("Resident prefix slab exceeds address space");
        auto* base = static_cast<std::uint8_t*>(device.memory.allocate(bytes * slots));
        state_->ranks.push_back({device.memory, base, heads});
    }
}

PrefixSlab::~PrefixSlab() = default;

void PrefixSlab::quarantine() noexcept {
    const std::scoped_lock lock(state_->mutex);
    state_->quarantined = true;
    for (const auto& rank : state_->ranks)
        rank.memory.quarantine();
}

int PrefixSlab::capacity() const {
    return state_->slots;
}

int PrefixSlab::available() const {
    const std::scoped_lock lock(state_->mutex);
    return static_cast<int>(state_->free.size());
}

int PrefixSlab::layers() const {
    return state_->layers;
}

int PrefixSlab::devices() const {
    return static_cast<int>(state_->ranks.size());
}

std::size_t PrefixSlab::bytes_per_page(int rank) const {
    const auto heads = state_->ranks.at(rank).heads;
    return std::size_t{2} * state_->layers * (payload_bytes(heads) + scale_bytes(heads));
}

SglangCacheSlabViewV1 PrefixSlab::cache(CacheLocation location) const {
    const auto [rank, layer] = location;
    if (layer < 0 || layer >= state_->layers)
        throw std::invalid_argument("Invalid resident prefix layer");
    const auto& device = state_->ranks.at(rank);
    const auto payload_pitch = payload_bytes(device.heads) * state_->slots;
    const auto scales_pitch = scale_bytes(device.heads) * state_->slots;
    const auto payload = payload_pitch * state_->layers;
    const auto scales = scales_pitch * state_->layers;
    auto* keys = device.base + (layer * payload_pitch);
    auto* key_scales = device.base + (2 * payload) + (layer * scales_pitch);
    return {keys, keys + payload, key_scales, key_scales + scales, state_->slots, device.heads};
}

PrefixPage PrefixSlab::acquire() {
    const std::scoped_lock lock(state_->mutex);
    if (state_->free.empty())
        return {};
    struct Lease {
        Lease(std::shared_ptr<State> state, int id) : state(std::move(state)), id(id) {
        }
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        Lease(Lease&&) = delete;
        Lease& operator=(Lease&&) = delete;
        ~Lease() {
            const std::scoped_lock lock(state->mutex);
            state->free.push_back(id);
        }
        std::shared_ptr<State> state;
        int id;
    };
    const auto lease = std::make_shared<Lease>(state_, state_->free.back());
    state_->free.pop_back();
    return {lease, &lease->id};
}

void PrefixSlab::copy_tail(int rank, TailCopy tail, void* stream) const {
    const auto& device = state_->ranks.at(rank);
    if (tail.rows <= 0 || tail.rows > mxfp8_page_size || tail.destination == tail.source ||
        tail.destination < 0 || tail.destination >= state_->slots || tail.source < 0 ||
        tail.source >= state_->slots) {
        throw std::invalid_argument("Invalid resident MXFP8 tail copy");
    }
    const auto payload = payload_bytes(device.heads);
    const auto width = (payload / mxfp8_page_size) * tail.rows;
    for (int layer = 0; layer < state_->layers; ++layer) {
        const auto data = cache({rank, layer});
        for (auto* plane : {data.key_payload, data.value_payload}) {
            device.memory.copy(plane + (tail.destination * payload),
                               plane + (tail.source * payload), width, width, 1, stream);
        }
        for (auto* plane : {data.key_scales, data.value_scales})
            copy_tail_scales(device.memory, plane, device.heads, tail, stream);
    }
}

}
