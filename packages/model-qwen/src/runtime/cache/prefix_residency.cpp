#include "sglang/runtime/backend/cuda_resources.h"
#include "sglang/runtime/backend/device_arena.h"
#include "sglang/runtime/cache/prefix_cache_layout.h"
#include "sglang/runtime/cache/prefix_residency.h"
#include "sglang/runtime/cache/prefix_snapshot.h"
#include "sglang/runtime/model/qwen_text_model.h"

#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <list>
#include <map>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sglang::decoder {
namespace {

using Sz = std::size_t;
using Lk = std::scoped_lock<std::mutex>;
constexpr int kGqaChunk = prefix_gqa_chunk_tokens;
constexpr int kCkptChunk = prefix_gdn_checkpoint_tokens;
constexpr int kDefaultPages = 16384;
constexpr int kDefaultCkpts = 128;
constexpr int kTgtLayers = qwen_text_model.layer_count / qwen_text_model.full_attention_interval;
constexpr Sz kTarget = 0;
constexpr Sz kDraft = 1;
constexpr Sz kState = 2;

enum class CkptStore { any, primary, loan };

void chk(bool ok, const char* msg) {
    if (!ok)
        throw std::invalid_argument(msg);
}

constexpr Sz pbytes(int h) noexcept {
    return static_cast<Sz>(h) * mxfp8_head_dim * mxfp8_page_size;
}

constexpr Sz sbytes(int h) noexcept {
    return static_cast<Sz>(h) * mxfp8_groups * mxfp8_page_size;
}

constexpr int pages_for(int r) noexcept {
    return r > 0 ? ((r - 1) / mxfp8_page_size) + 1 : 0;
}

struct PoolRank {
    std::shared_ptr<DeviceArena> arena;
    int kv_heads = 0;
    std::array<Sz, 4> ckpt_bytes{};

    Sz ckpt_stride() const noexcept {
        return ((std::accumulate(ckpt_bytes.begin(), ckpt_bytes.end(), Sz{0}) + 255) / 256) * 256;
    }
};

struct CheckpointSlab : std::enable_shared_from_this<CheckpointSlab> {
    struct Rank {
        const PoolRank* rank = nullptr;
        std::byte* base = nullptr;
        Sz stride = 0;
    };
    std::array<Rank, prefix_max_ranks> ranks{};
    std::vector<int> free;
    std::vector<PoolRank> devices;
    int world = 0;
    bool quarantined = false;
    std::mutex mutex;

    CheckpointSlab(std::vector<PoolRank> devs, int count)
        : free(static_cast<Sz>(count)), devices(std::move(devs)),
          world(static_cast<int>(devices.size())) {
        std::iota(free.rbegin(), free.rend(), 0);
        try {
            for (int r = 0; r < world; ++r) {
                ranks[r] = {&devices[r], nullptr, devices[r].ckpt_stride()};
                ranks[r].base = static_cast<std::byte*>(
                    devices[r].arena->allocate_cache(ranks[r].stride * count));
            }
        } catch (...) {
            for (const auto& r : ranks)
                if (r.base != nullptr)
                    r.rank->arena->release(r.base);
            throw;
        }
    }

    ~CheckpointSlab() {
        for (const auto& r : ranks)
            if ((r.base != nullptr) && !quarantined)
                r.rank->arena->release(r.base);
    }

    CheckpointSlab(const CheckpointSlab&) = delete;
    CheckpointSlab& operator=(const CheckpointSlab&) = delete;
    CheckpointSlab(CheckpointSlab&&) = delete;
    CheckpointSlab& operator=(CheckpointSlab&&) = delete;

    PrefixSnapshots take() {
        int slot = -1;
        {
            const Lk lk(mutex);
            if (free.empty())
                return {};
            slot = free.back();
            free.pop_back();
        }
        std::shared_ptr<void> const lease(nullptr, [s = shared_from_this(), slot](const void*) {
            const Lk lk(s->mutex);
            s->free.push_back(slot);
        });
        PrefixSnapshots out;
        for (int r = 0; r < world; ++r)
            out[r] = std::make_shared<PrefixPrefillSnapshot>(
                ranks[r].rank->ckpt_bytes, lease, ranks[r].base + (slot * ranks[r].stride));
        return out;
    }
};

struct Entry {
    std::string key;
    PrefixRankKeys keys;
    PrefixPages pages;
    PrefixSnapshots snapshots;
    std::array<void*, prefix_max_ranks> loan{};
    int begin = 0;
    int end = 0;
};

using EntryQ = std::list<Entry>;

int ranked_tokens(const PrefixRankKeys& keys, int w) {
    if (keys.size() != static_cast<Sz>(w))
        return -1;
    int tok = INT_MAX;
    for (int r = 0; r < w; ++r) {
        if (!keys[r] || !keys[r]->matches_rank(w, r))
            return -1;
        tok = std::min(tok, keys[r]->cacheable_tokens());
    }
    return tok;
}

bool peers_match(const Entry& e, const PrefixRankKeys& keys, int end) {
    for (Sz r = 1; r < keys.size(); ++r)
        if (!keys[r]->same_prefix(*e.keys[r], end))
            return false;
    return true;
}

struct Family {
    EntryQ lru;
    std::unordered_map<std::string, EntryQ::iterator> index;
    std::map<int, int, std::greater<>> endpoints;
    std::unordered_map<int, int> page_refs;

    bool unpinned(const Entry& e) const {
        return std::ranges::all_of(
                   e.pages, [&](const auto& p) { return p.use_count() == page_refs.at(*p); }) &&
               std::ranges::all_of(e.snapshots,
                                   [](const auto& s) { return !s || s.use_count() == 1; });
    }

    const Entry* get(const PrefixRankKeys& keys, int end, bool touch = false) {
        const auto it = index.find(keys.front()->key(end));
        if (it == index.end() || !peers_match(*it->second, keys, end))
            return nullptr;
        if (touch)
            lru.splice(lru.end(), lru, it->second);
        return &*it->second;
    }

    const Entry* deepest(const PrefixRankKeys& keys, int mx, CkptStore st = CkptStore::any) {
        for (auto at = endpoints.lower_bound(mx); at != endpoints.end(); ++at)
            if (const auto* e = get(keys, at->first);
                (e != nullptr) &&
                (st == CkptStore::any || (e->loan.front() != nullptr) == (st == CkptStore::loan)))
                return e;
        return nullptr;
    }

    void insert(Entry&& entry, int kend) {
        if (const auto dup = index.find(entry.key); dup != index.end()) {
            if (peers_match(*dup->second, entry.keys, kend) && !entry.pages.empty())
                lru.splice(lru.end(), lru, dup->second);
            return;
        }
        const auto pos = lru.insert(lru.end(), std::move(entry));
        const auto& item = *pos;
        Sz refs = 0;
        bool counted = false;
        try {
            index.emplace(item.key, pos);
            ++endpoints[item.end];
            counted = true;
            for (const auto& p : item.pages) {
                ++page_refs[*p];
                ++refs;
            }
        } catch (...) {
            index.erase(item.key);
            if (counted)
                if (const auto e = endpoints.find(item.end); --e->second == 0)
                    endpoints.erase(e);
            while (refs != 0)
                if (const auto p = page_refs.find(*item.pages[--refs]); --p->second == 0)
                    page_refs.erase(p);
            lru.erase(pos);
            throw;
        }
    }

    void erase(EntryQ::iterator pos) {
        index.erase(pos->key);
        if (const auto e = endpoints.find(pos->end); --e->second == 0)
            endpoints.erase(e);
        for (const auto& p : pos->pages)
            if (const auto r = page_refs.find(*p); --r->second == 0)
                page_refs.erase(r);
        lru.erase(pos);
    }

    void lookup_pages(const PrefixRankKeys& keys, PrefixPages& out, int mx, bool dr, int& cov) {
        for (int beg = 0; beg < mx; beg += kGqaChunk) {
            const int lim = std::min(mx, beg + kGqaChunk);
            bool full = false;
            for (auto at = endpoints.lower_bound(lim); at != endpoints.end() && at->first > beg;
                 ++at)
                if (const auto* e = get(keys, at->first + static_cast<int>(dr), true);
                    (e != nullptr) && e->begin == beg) {
                    out.insert(out.end(), e->pages.begin(), e->pages.end());
                    cov = at->first;
                    full = (at->first - beg == kGqaChunk);
                    break;
                }
            if (!full)
                break;
        }
    }
};

std::vector<PoolRank> make_ranks(const std::vector<int>& devs) {
    chk(!devs.empty() && devs.size() <= prefix_max_ranks, "Invalid resident prefix device count");
    std::vector<PoolRank> out;
    out.reserve(devs.size());
    for (Sz i = 0; i < devs.size(); ++i) {
        const auto g = devs.size() == 1 ? tp1_prefix_cache_layout
                                        : tp2_prefix_cache_layout(static_cast<int>(i));
        out.push_back({DeviceArena::current(devs[i]), g.kv_heads, prefix_gdn_state_bytes(g)});
    }
    return out;
}

std::array<int, 3> compute_limits(const std::vector<PoolRank>& devs, bool enabled, bool draft,
                                  PrefixResidencyCapacity cap) {
    chk(cap.lanes > 0 && cap.max_pages >= 0 && cap.max_checkpoints >= 0,
        "Invalid resident prefix capacity");
    std::array<Sz, prefix_max_ranks> avail{};
    std::array<Sz, prefix_max_ranks> ckpt{};
    std::array<Sz, prefix_max_ranks> pcost{};
    int ckpts = cap.max_checkpoints > 0 ? cap.max_checkpoints : kDefaultCkpts;
    for (Sz r = 0; r < devs.size(); ++r) {
        avail[r] = devs[r].arena->cache_available_bytes();
        ckpt[r] = devs[r].ckpt_stride();
        ckpts = static_cast<int>(std::min<Sz>(
            ckpts, (cap.max_checkpoints != 0 ? avail[r] / 2 : avail[r] / 12) / ckpt[r]));
        pcost[r] = Sz{2} * (kTgtLayers + static_cast<int>(draft)) * devs[r].kv_heads *
                   mxfp8_page_size * (mxfp8_head_dim + mxfp8_groups);
    }
    if (!enabled)
        ckpts = 0;
    int pages = cap.max_pages > 0 ? cap.max_pages : kDefaultPages * static_cast<int>(devs.size());
    for (Sz r = 0; r < devs.size(); ++r)
        pages = static_cast<int>(std::min<Sz>(pages, (avail[r] - (ckpt[r] * ckpts)) / pcost[r]));
    if (pages < 1 || (enabled && ckpts < 1))
        throw PrefixCapacityError("Device cache arena cannot hold resident prefix pools", false);
    if (enabled && cap.max_checkpoints == 0) {
        auto fit = static_cast<Sz>(INT_MAX);
        for (Sz r = 0; r < devs.size(); ++r)
            fit = std::min(fit, (avail[r] - (pages * pcost[r])) / ckpt[r]);
        ckpts = std::max(ckpts, static_cast<int>(fit) - cap.lanes);
    }
    return {pages, draft ? pages : 0, ckpts};
}

}

struct PrefixSlab::Storage : std::enable_shared_from_this<Storage> {
    struct Device {
        std::shared_ptr<DeviceArena> arena;
        std::uint8_t* base = nullptr;
        int heads = 0;
    };
    std::vector<Device> ranks;
    std::vector<int> free;
    int slots = 0;
    int layers = 0;
    bool quarantined = false;
    mutable std::mutex mutex;

    Storage(const std::vector<PoolRank>& devs, int sc, int lc)
        : free(static_cast<Sz>(sc)), slots(sc), layers(lc) {
        chk(!devs.empty() && devs.size() <= prefix_max_ranks && slots >= 1 && layers >= 1,
            "Invalid resident prefix slab geometry");
        std::iota(free.rbegin(), free.rend(), 0);
        ranks.reserve(devs.size());
        try {
            for (const auto& d : devs) {
                const auto b = Sz{2} * layers * (pbytes(d.kv_heads) + sbytes(d.kv_heads));
                chk(static_cast<Sz>(slots) <= SIZE_MAX / b,
                    "Resident prefix slab exceeds address space");
                ranks.push_back({
                    d.arena,
                    static_cast<std::uint8_t*>(d.arena->allocate_cache(b * slots)),
                    d.kv_heads,
                });
            }
        } catch (...) {
            for (const auto& r : ranks)
                if (r.base != nullptr)
                    r.arena->release(r.base);
            throw;
        }
    }

    ~Storage() {
        for (const auto& r : ranks)
            if ((r.base != nullptr) && !quarantined)
                r.arena->release(r.base);
    }

    Storage(const Storage&) = delete;
    Storage& operator=(const Storage&) = delete;
    Storage(Storage&&) = delete;
    Storage& operator=(Storage&&) = delete;

    Sz bpp(int r) const {
        const auto h = ranks.at(static_cast<Sz>(r)).heads;
        return Sz{2} * layers * (pbytes(h) + sbytes(h));
    }

    Mxfp8KvCache cache(CacheLocation loc) const {
        chk(loc.layer >= 0 && loc.layer < layers, "Invalid resident prefix layer");
        const auto& dev = ranks.at(static_cast<Sz>(loc.rank));
        const auto pp = pbytes(dev.heads) * slots;
        const auto sp = sbytes(dev.heads) * slots;
        auto* k = dev.base + (loc.layer * pp);
        auto* ks = dev.base + (2 * pp * layers) + (loc.layer * sp);
        return {k, k + (pp * layers), ks, ks + (sp * layers), slots, dev.heads};
    }

    void copy_tail(int rank, TailCopy t, cudaStream_t st) const {
        const auto& dev = ranks.at(static_cast<Sz>(rank));
        chk(t.rows > 0 && t.rows <= mxfp8_page_size && t.destination != t.source &&
                t.destination >= 0 && t.destination < slots && t.source >= 0 && t.source < slots,
            "Invalid resident MXFP8 tail copy");
        const auto pb = pbytes(dev.heads);
        const auto w = (pb / mxfp8_page_size) * t.rows;
        const auto sb = sbytes(dev.heads);
        constexpr auto pitch = (mxfp8_page_size / mxfp8_group_size) * mxfp8_groups;
        const int lanes = t.rows % mxfp8_group_size;
        const auto sw = (t.rows / mxfp8_group_size) * mxfp8_groups;
        for (int l = 0; l < layers; ++l) {
            const auto d = cache({rank, l});
            for (auto* p : {d.key_payload, d.value_payload})
                dev.arena->copy_cache_2d(p + (t.destination * pb), w, p + (t.source * pb), w, w, 1,
                                         st);
            for (auto* p : {d.key_scales, d.value_scales}) {
                auto* to = p + (t.destination * sb);
                const auto* fr = p + (t.source * sb);
                if (lanes == 0) {
                    dev.arena->copy_cache_2d(to, pitch, fr, pitch, sw,
                                             static_cast<Sz>(dev.heads) * mxfp8_group_size, st);
                } else {
                    for (int h = 0; h < dev.heads; ++h) {
                        const Sz off = static_cast<Sz>(h) * mxfp8_group_size * pitch;
                        dev.arena->copy_cache_2d(to + off, pitch, fr + off, pitch,
                                                 sw + mxfp8_groups, lanes, st);
                        if (sw > 0)
                            dev.arena->copy_cache_2d(to + off + (static_cast<Sz>(lanes) * pitch),
                                                     pitch,
                                                     fr + off + (static_cast<Sz>(lanes) * pitch),
                                                     pitch, sw, mxfp8_group_size - lanes, st);
                    }
                }
            }
        }
    }

    PrefixPage acquire() {
        const Lk lk(mutex);
        if (free.empty())
            return {};
        const int id = free.back();
        free.pop_back();
        return {new int(id), [s = shared_from_this()](const int* p) {
                    {
                        const Lk lk(s->mutex);
                        s->free.push_back(*p);
                    }
                    delete p;
                }};
    }

    void quarantine() noexcept {
        const Lk lk(mutex);
        quarantined = true;
        for (const auto& r : ranks)
            r.arena->quarantine();
    }
};

PrefixSlab::PrefixSlab(std::shared_ptr<Storage> storage) : storage_(std::move(storage)) {
}

PrefixSlab::~PrefixSlab() = default;

Mxfp8KvCache PrefixSlab::cache(CacheLocation loc) const {
    return storage_->cache(loc);
}

void PrefixSlab::copy_tail(int rank, TailCopy t, cudaStream_t s) const {
    storage_->copy_tail(rank, t, s);
}

struct PrefixResidency::State {
    std::vector<PoolRank> devices;
    std::array<int, 3> limits;
    bool auto_ckpts = false;
    std::shared_ptr<PrefixSlab::Storage> target_storage;
    std::shared_ptr<PrefixSlab::Storage> draft_storage;
    std::shared_ptr<PrefixSlab> target;
    std::shared_ptr<PrefixSlab> draft;
    std::shared_ptr<CheckpointSlab> checkpoints;
    std::mutex loan_ops;
    std::mutex loan_coord;
    mutable std::mutex mutex;
    std::array<Family, 3> fam;
    PrefixCachePoolStats counters{};
    const SglangGpuArenaV2* loan_api = nullptr;
    std::array<SglangGpuArenaHandleV2*, prefix_max_ranks> loan_handles{};
    bool loans_active = false;
    bool quarantined = false;

    State(const std::vector<int>& devs, bool enabled, bool draft_on, PrefixResidencyCapacity cap)
        : devices(make_ranks(devs)), limits(compute_limits(devices, enabled, draft_on, cap)),
          auto_ckpts(cap.max_checkpoints == 0),
          target_storage(std::make_shared<PrefixSlab::Storage>(devices, limits[0], kTgtLayers)),
          draft_storage(draft_on ? std::make_shared<PrefixSlab::Storage>(devices, limits[1], 1)
                                 : nullptr),
          target(std::make_shared<PrefixSlab>(target_storage)),
          draft(draft_storage ? std::make_shared<PrefixSlab>(draft_storage) : nullptr),
          checkpoints(enabled ? std::make_shared<CheckpointSlab>(devices, limits[2]) : nullptr) {
    }

    ~State() {
        detach_loans();
    }

    State(const State&) = delete;
    State& operator=(const State&) = delete;
    State(State&&) = delete;
    State& operator=(State&&) = delete;

    static void hook_enter(void* c) noexcept {
        static_cast<State*>(c)->loan_coord.lock();
    }

    static void hook_leave(void* c) noexcept {
        static_cast<State*>(c)->loan_coord.unlock();
    }

    static void hook_evict(void* c, size_t rank, const void* addr, size_t bytes) noexcept {
        auto& st = *static_cast<State*>(c);
        const Lk lk(st.mutex);
        if (!st.loans_active)
            return;
        auto& f = st.fam[kState];
        const auto beg = reinterpret_cast<uintptr_t>(addr);
        const auto stride = st.checkpoints->ranks[rank].stride;
        const auto newest = std::find_if(f.lru.rbegin(), f.lru.rend(), [&](const auto& it) {
            const auto p = reinterpret_cast<uintptr_t>(it.loan[rank]);
            return p != 0 && (p <= beg ? beg - p < stride : p - beg < bytes);
        });
        for (auto at = f.lru.begin(); at != newest.base();)
            if (const auto it = at++; f.unpinned(*it))
                st.evict_ckpt(f, it);
    }

    void release_loan_ptrs(void* const* ptrs) const noexcept {
        SglangGpuLoanRequestV2 req{};
        req.op = SGLANG_GPU_LOAN_OP_RELEASE;
        req.pointers = const_cast<void**>(ptrs);
        SglangErrorV1 e{};
        (void)loan_api->loan_control(loan_handles.data(), devices.size(), &req, &e);
    }

    void quarantine_loan_ptrs(void* const* ptrs) const noexcept {
        SglangGpuLoanRequestV2 req{};
        req.op = SGLANG_GPU_LOAN_OP_QUARANTINE;
        req.pointers = const_cast<void**>(ptrs);
        SglangErrorV1 e{};
        (void)loan_api->loan_control(loan_handles.data(), devices.size(), &req, &e);
    }

    bool evict(Family& f) {
        for (auto it = f.lru.begin(); it != f.lru.end(); ++it)
            if (f.unpinned(*it)) {
                f.erase(it);
                ++counters.evictions;
                return true;
            }
        return false;
    }

    void quarantine_all() noexcept {
        quarantined = true;
        target_storage->quarantine();
        if (draft_storage)
            draft_storage->quarantine();
        if (checkpoints) {
            checkpoints->quarantined = true;
            for (const auto& r : checkpoints->ranks)
                if (r.rank != nullptr)
                    r.rank->arena->quarantine();
        }
    }

    void clear_loans(Family& f) const {
        for (auto at = f.lru.begin(); at != f.lru.end();)
            if (const auto it = at++; it->loan.front() != nullptr) {
                release_loan_ptrs(it->loan.data());
                f.erase(it);
            }
    }

    void evict_ckpt(Family& f, EntryQ::iterator v) {
        if (v->loan.front() != nullptr)
            release_loan_ptrs(v->loan.data());
        f.erase(v);
        ++counters.evictions;
    }

    void detach_loans() noexcept {
        const Lk op(loan_ops);
        const SglangGpuArenaV2* api = nullptr;
        std::array<SglangGpuArenaHandleV2*, prefix_max_ranks> handles{};
        {
            const std::scoped_lock lk(loan_coord, mutex);
            if (!loans_active)
                return;
            clear_loans(fam[kState]);
            api = loan_api;
            handles = loan_handles;
            SglangGpuLoanRequestV2 req{};
            req.op = SGLANG_GPU_LOAN_OP_SET_HOOKS;
            SglangErrorV1 e{};
            (void)api->loan_control(handles.data(), devices.size(), &req, &e);
            loans_active = false;
            loan_api = nullptr;
            loan_handles = {};
        }
        SglangGpuLoanRequestV2 req{};
        int32_t done = 0;
        req.op = SGLANG_GPU_LOAN_OP_SET_HOOKS;
        req.complete = &done;
        SglangErrorV1 e{};
        (void)api->loan_control(handles.data(), devices.size(), &req, &e);
    }

    void copy_ckpt(const SglangGpuLoanCopyRankV2* rks,
                   const std::array<void*, prefix_max_ranks>& ptrs, bool mig) {
        SglangGpuLoanRequestV2 req{};
        int32_t ok = 0;
        req.op = SGLANG_GPU_LOAN_OP_COPY_AND_WAIT;
        req.copies = rks;
        req.complete = &ok;
        SglangErrorV1 e{};
        if (loan_api->loan_control(loan_handles.data(), devices.size(), &req, &e) == 0 && ok != 0)
            return;
        if (ok == 0) {
            quarantine_loan_ptrs(ptrs.data());
            quarantine_all();
        } else if (mig) {
            release_loan_ptrs(ptrs.data());
        }
        throw CheckpointLoanError(e.message[0] != '\0' ? e.message
                                                       : "Checkpoint loan copy did not complete");
    }

    bool reclaim_ckpt() {
        auto& f = fam[kState];
        auto first =
            std::find_if(f.lru.begin(), f.lru.end(), [&](const auto& e) { return f.unpinned(e); });
        if (first == f.lru.end())
            return false;
        const auto victim = std::find_if(
            first, f.lru.end(), [&](const auto& e) { return !e.loan.front() && f.unpinned(e); });
        if (victim == f.lru.end())
            return false;
        std::array<Sz, prefix_max_ranks> bytes{};
        for (Sz r = 0; r < devices.size(); ++r)
            bytes[r] = checkpoints->ranks[r].stride;
        std::array<void*, prefix_max_ranks> ptrs{};
        for (;;) {
            SglangGpuLoanRequestV2 req{};
            int32_t ok_flag = 0;
            req.op = SGLANG_GPU_LOAN_OP_ALLOC;
            req.sizes = bytes.data();
            req.pointers = ptrs.data();
            req.complete = &ok_flag;
            SglangErrorV1 e{};
            if (loan_api->loan_control(loan_handles.data(), devices.size(), &req, &e) != 0)
                throw CheckpointLoanError(e.message);
            if (ok_flag != 0)
                break;
            if (first == victim) {
                evict_ckpt(f, victim);
                return true;
            }
            evict_ckpt(f, first++);
            first = std::find_if(first, victim, [&](const auto& e) { return f.unpinned(e); });
        }
        std::array<SglangGpuLoanCopyRankV2, prefix_max_ranks> copy{};
        for (Sz r = 0; r < devices.size(); ++r) {
            const auto& src = *victim->snapshots[r];
            auto* to = static_cast<std::byte*>(ptrs[r]);
            const auto* fr = src.data();
            const auto& sz = src.sizes();
            for (Sz p = 0; p < 4; ++p) {
                copy[r].destinations[p] = to;
                copy[r].sources[p] = fr;
                copy[r].bytes[p] = sz[p];
                to += sz[p];
                fr += sz[p];
            }
        }
        copy_ckpt(copy.data(), ptrs, true);
        victim->loan = ptrs;
        victim->snapshots = {};
        return true;
    }
};

PrefixResidency::PrefixResidency(const std::vector<int>& devices, bool enabled, bool draft,
                                 PrefixResidencyCapacity capacity)
    : state_(std::make_unique<State>(devices, enabled, draft, capacity)) {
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
    auto& st = *state_;
    ResidentPrefixRead r{};
    if (const int mx = ranked_tokens(keys, static_cast<int>(st.devices.size())); mx > 0) {
        const int mc = std::min(mx, max_restore);
        const Lk lk(st.mutex);
        if (!st.loans_active || !st.quarantined) {
            st.fam[kTarget].lookup_pages(keys, r.gqa, mx, false, r.gqa_tokens);
            if (draft && mx > 1)
                st.fam[kDraft].lookup_pages(keys, r.draft, mx - 1, true, r.draft_rows);
            r.gqa_private_from = r.gqa_tokens;
            r.draft_private_from = r.draft_rows;
            const int use =
                draft ? std::min({r.gqa_tokens, mc, r.draft_rows + 1}) : std::min(r.gqa_tokens, mc);
            if (const auto* m = st.fam[kState].deepest(keys, mc)) {
                r.matched_gdn = m->end;
                if (const auto* h = m->end <= use && (m->loan.front() == nullptr)
                                        ? m
                                        : st.fam[kState].deepest(keys, use, CkptStore::primary)) {
                    r.gdn = h->snapshots;
                    r.gdn_tokens = h->end;
                }
            }
        }
    }
    return r;
}

PrefixPages PrefixResidency::reserve_pages(const ResidentPrefixRead& read, int capacity,
                                           bool draft) {
    chk(capacity > 0 && capacity <= INT_MAX - mxfp8_page_size, "Invalid resident page reservation");
    const int rows = draft ? read.draft_private_from : read.gqa_private_from;
    const int need = pages_for(capacity);
    const int sh = std::min(rows / mxfp8_page_size, need);
    const auto& src = draft ? read.draft : read.gqa;
    chk(rows >= 0 && static_cast<Sz>(sh) <= src.size(),
        "Resident prefix hit requires more pages than supplied");
    auto& st = *state_;
    const auto& slab = draft ? st.draft_storage : st.target_storage;
    if (!slab || need > slab->slots)
        throw PrefixCapacityError("Request exceeds resident KV page capacity", false);
    PrefixPages pages(src.begin(), src.begin() + sh);
    pages.reserve(static_cast<Sz>(need));
    const Lk lk(st.mutex);
    while (static_cast<int>(pages.size()) < need) {
        if (auto pg = slab->acquire())
            pages.push_back(std::move(pg));
        else if (!st.evict(st.fam[draft ? kDraft : kTarget]))
            throw PrefixCapacityError("Resident KV pages are busy", true);
    }
    return pages;
}

PrefixSnapshots PrefixResidency::lookup_checkpoint(const PrefixRankKeys& keys, int maximum,
                                                   int& end) {
    auto& st = *state_;
    end = 0;
    const int lim = ranked_tokens(keys, static_cast<int>(st.devices.size()));
    const int m = std::min(maximum, lim);
    if (m <= 0)
        return {};
    const Lk lk(st.mutex);
    if (st.loans_active && st.quarantined)
        return {};
    const auto* e = st.fam[kState].deepest(keys, m, CkptStore::primary);
    if (e == nullptr)
        return {};
    end = e->end;
    return e->snapshots;
}

PrefixSnapshots PrefixResidency::find_checkpoint(const PrefixRankKeys& keys, int end) {
    auto& st = *state_;
    const int lim = ranked_tokens(keys, static_cast<int>(st.devices.size()));
    if (end <= 0 || end % kCkptChunk != 0 || end > lim)
        return {};
    const Lk lk(st.mutex);
    if (st.loans_active && st.quarantined)
        return {};
    const auto* h = st.fam[kState].get(keys, end);
    return (h != nullptr && h->loan.front() == nullptr) ? h->snapshots : PrefixSnapshots{};
}

bool PrefixResidency::enable_checkpoint_loans(std::span<const int> devices) {
    auto& st = *state_;
    if (devices.size() != st.devices.size() || !st.auto_ckpts || !st.checkpoints ||
        st.limits[2] == 0)
        return false;
    const auto& api = st.devices[0].arena->arena_api();
    std::array<SglangGpuArenaHandleV2*, prefix_max_ranks> handles{};
    for (Sz r = 0; r < devices.size(); ++r) {
        if (st.devices[r].arena->device() != devices[r] ||
            &st.devices[r].arena->arena_api() != &api)
            return false;
        handles[r] = st.devices[r].arena->arena_handle();
    }
    const Lk op(st.loan_ops);
    if (st.loans_active)
        return true;
    const std::scoped_lock lk(st.loan_coord, st.mutex);
    if (st.quarantined)
        return false;
    SglangGpuLoanRequestV2 req{};
    req.op = SGLANG_GPU_LOAN_OP_SET_HOOKS;
    req.hooks = {&st, State::hook_enter, State::hook_leave, State::hook_evict};
    SglangErrorV1 e{};
    const auto rc = api.loan_control(handles.data(), devices.size(), &req, &e);
    if (rc == cudaErrorNotSupported)
        return false;
    check(static_cast<cudaError_t>(rc),
          e.message[0] != '\0' ? e.message : "Enable checkpoint loans");
    st.loan_api = &api;
    st.loan_handles = handles;
    st.loans_active = true;
    return true;
}

void PrefixResidency::disable_checkpoint_loans() {
    state_->detach_loans();
}

int PrefixResidency::restore_checkpoint(
    const PrefixRankKeys& keys, int maximum, int minimum,
    const std::array<CacheLoanRestoreRank, prefix_max_ranks>& ranks) {
    auto& st = *state_;
    if (maximum <= minimum)
        return 0;
    const int lim = std::min(maximum, ranked_tokens(keys, static_cast<int>(st.devices.size())));
    if (lim <= minimum)
        return 0;
    const Lk op(st.loan_ops);
    if (!st.loans_active)
        return 0;
    const std::scoped_lock lk(st.loan_coord, st.mutex);
    if (st.quarantined)
        return 0;
    auto& f = st.fam[kState];
    const auto* e = f.deepest(keys, lim, CkptStore::loan);
    if (e == nullptr || e->end <= minimum)
        return 0;
    std::array<SglangGpuLoanCopyRankV2, prefix_max_ranks> copy{};
    for (Sz r = 0; r < st.devices.size(); ++r) {
        const auto* fr = static_cast<const std::byte*>(e->loan[r]);
        const auto& sz = st.checkpoints->devices[r].ckpt_bytes;
        chk(ranks[r].stream != nullptr, "Missing checkpoint loan restore stream");
        copy[r].stream = static_cast<SglangGpuStreamV2>(ranks[r].stream);
        for (Sz i = 0; i < 4; ++i) {
            chk(sz[i] == 0 || ranks[r].planes[i] != nullptr,
                "Missing checkpoint loan restore plane");
            copy[r].sources[i] = fr;
            copy[r].destinations[i] = ranks[r].planes[i];
            copy[r].bytes[i] = sz[i];
            fr += sz[i];
        }
    }
    try {
        st.copy_ckpt(copy.data(), e->loan, false);
    } catch (...) {
        if (st.quarantined)
            f.erase(f.index.find(e->key)->second);
        throw;
    }
    f.lru.splice(f.lru.end(), f.lru, f.index.find(e->key)->second);
    return e->end;
}

void PrefixResidency::commit_lookup(const ResidentPrefixRead& result, const PrefixRankKeys& keys,
                                    int resident_gdn) {
    auto& st = *state_;
    const Lk lk(st.mutex);
    if (resident_gdn > 0 && resident_gdn % kCkptChunk == 0 &&
        resident_gdn <= ranked_tokens(keys, static_cast<int>(st.devices.size())))
        st.fam[kState].get(keys, resident_gdn, true);
    st.counters.gqa_resident_hits += static_cast<std::uint64_t>(result.gqa_tokens > 0);
    st.counters.gqa_resident_tokens += static_cast<std::uint64_t>(result.gqa_tokens);
    st.counters.gdn_resident_hits += static_cast<std::uint64_t>(result.matched_gdn > 0);
    st.counters.gdn_resident_tokens += static_cast<std::uint64_t>(result.matched_gdn);
}

PrefixSnapshots PrefixResidency::reserve_checkpoint() {
    auto& st = *state_;
    PrefixSnapshots out{};
    if (!st.checkpoints)
        return out;
    const std::scoped_lock lk(st.loan_ops, st.loan_coord, st.mutex);
    if (st.loans_active && st.quarantined)
        throw CheckpointLoanError("Resident checkpoint storage is unavailable");
    while (!(out = st.checkpoints->take()).front() &&
           (st.loans_active ? st.reclaim_ckpt() : st.evict(st.fam[kState]))) {
    }
    return out;
}

void PrefixResidency::publish_pages(const PrefixRankKeys& keys, ResidentPrefixPageRange range,
                                    bool draft) {
    if ((range.pages == nullptr) || range.end <= range.begin)
        return;
    chk(range.begin >= 0 && range.end <= INT_MAX - mxfp8_page_size,
        "Invalid resident prefix page range");
    const int cnt = pages_for(range.end) - (range.begin / mxfp8_page_size);
    auto& st = *state_;
    const int kend = range.end + static_cast<int>(draft);
    if (kend > ranked_tokens(keys, static_cast<int>(st.devices.size())))
        return;
    auto k = keys.front()->key(kend);
    if (k.empty())
        return;
    Entry e{};
    e.key = std::move(k);
    e.keys = keys;
    e.pages = PrefixPages(range.pages, range.pages + cnt);
    e.begin = range.begin;
    e.end = range.end;
    const Lk lk(st.mutex);
    st.fam[draft ? kDraft : kTarget].insert(std::move(e), kend);
}

void PrefixResidency::publish_checkpoint(const PrefixRankKeys& keys, int end,
                                         const PrefixSnapshots& snapshots) {
    if (!snapshots.front())
        return;
    auto& st = *state_;
    if (end <= 0 || end % kCkptChunk != 0 ||
        end > ranked_tokens(keys, static_cast<int>(st.devices.size())))
        return;
    for (Sz r = 0; r < st.devices.size(); ++r)
        chk(snapshots[r] != nullptr, "Missing resident prefix checkpoint rank");
    Entry e{keys.front()->key(end), keys, {}, snapshots, {}, 0, end};
    const Lk lk(st.mutex);
    st.fam[kState].insert(std::move(e), end);
}

PrefixCachePoolStats PrefixResidency::stats() const {
    const auto& st = *state_;
    const Lk lk(st.mutex);
    auto out = st.counters;
    out.gqa_page_capacity = st.limits[0];
    out.gdn_slot_capacity = st.limits[2];
    out.entries = static_cast<std::int32_t>(st.fam[kState].lru.size());
    out.pages = static_cast<std::int32_t>(st.fam[kTarget].page_refs.size());
    out.draft_pages = static_cast<std::int32_t>(st.fam[kDraft].page_refs.size());
    out.device_bytes = 0;
    out.draft_device_bytes = 0;
    for (int r = 0; r < static_cast<int>(st.target_storage->ranks.size()); ++r) {
        out.device_bytes += static_cast<Sz>(out.pages) * st.target_storage->bpp(r);
        if (st.draft_storage)
            out.draft_device_bytes += static_cast<Sz>(out.draft_pages) * st.draft_storage->bpp(r);
    }
    if (st.checkpoints)
        for (const auto& r : st.checkpoints->ranks)
            out.device_bytes += static_cast<Sz>(out.entries) * r.stride;
    return out;
}

void PrefixResidency::reset() {
    auto& st = *state_;
    const std::scoped_lock lk(st.loan_ops, st.loan_coord, st.mutex);
    if (st.loans_active)
        st.clear_loans(st.fam[kState]);
    st.fam = {};
}

void PrefixResidency::quarantine() noexcept {
    const Lk lk(state_->mutex);
    state_->quarantine_all();
}

}
