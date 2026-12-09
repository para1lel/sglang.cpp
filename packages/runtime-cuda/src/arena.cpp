#include "sglang/runtime_cuda/detail/runtime.h"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <iostream>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
struct SglangGpuArenaHandleV2 {
    std::shared_ptr<sglang::runtime_cuda::ArenaState> state;
    sglang::runtime_cuda::ArenaState& get() noexcept {
        return *state;
    }
};
namespace sglang::runtime_cuda {
struct ArenaLoanGroup;
namespace {
constexpr std::size_t kBlk = 256;
constexpr std::size_t kBack = SGLANG_GPU_ARENA_ALIGNMENT;
constexpr std::size_t kChunk = std::size_t{1} << 30;
constexpr std::size_t kHead = std::size_t{2} << 30;
constexpr std::size_t kMaxLoanRanks = 2;
struct ArenaError : std::runtime_error {
    cudaError_t status;
    ArenaError(cudaError_t s, const char* op)
        : std::runtime_error(std::string(op) + ": " + cudaGetErrorString(s)), status(s) {
    }
};
ArenaRegistry& reg_of(void* c) noexcept {
    return static_cast<RuntimeState*>(c)->arena;
}
void check_a(cudaError_t s, const char* op) {
    if (s != cudaSuccess)
        throw ArenaError(s, op);
}
void report_a(cudaError_t s, const char* op) noexcept {
    if (s != cudaSuccess)
        std::cerr << op << ": " << cudaGetErrorString(s) << '\n';
}
int set_err(SglangErrorV1* e, const char* m, cudaError_t s = cudaSuccess) noexcept {
    if (e != nullptr) {
        std::string t(m);
        if (s != cudaSuccess)
            t += ": ", t += cudaGetErrorString(s);
        const auto n = std::min(t.size(), sizeof(e->message) - 1);
        std::memcpy(e->message, t.data(), n), e->message[n] = '\0';
    }
    return 1;
}
template <typename Fn> int32_t invoke(SglangErrorV1* e, const Fn& fn) noexcept {
    try {
        return fn(), cudaSuccess;
    } catch (const ArenaError& f) {
        return set_err(e, f.what()), f.status;
    } catch (const std::bad_alloc& f) {
        return set_err(e, f.what()), cudaErrorMemoryAllocation;
    } catch (const std::logic_error& f) {
        return set_err(e, f.what()), cudaErrorInvalidValue;
    } catch (const std::exception& f) {
        return set_err(e, f.what()), cudaErrorUnknown;
    } catch (...) {
        return set_err(e, "CUDA arena failure"), cudaErrorUnknown;
    }
}
std::size_t align_up(std::size_t n, std::size_t a) {
    if (n > std::numeric_limits<std::size_t>::max() - a + 1)
        throw std::overflow_error("CUDA arena size overflow");
    return (n + a - 1) / a * a;
}
cudaError_t track_dev(ArenaRegistry& reg, int d) noexcept {
    int n = 0;
    if (const auto s = cudaGetDeviceCount(&n); s != cudaSuccess)
        return s;
    if (d < 0 || d >= n)
        return cudaErrorInvalidDevice;
    try {
        const std::scoped_lock l(reg.mutex);
        if (!std::ranges::contains(reg.devices, d))
            reg.devices.push_back(d);
        return cudaSuccess;
    } catch (...) {
        return cudaErrorMemoryAllocation;
    }
}
struct DevSel {
    cudaError_t status = cudaSuccess;
    int prev = -1;
    explicit DevSel(int d) noexcept {
        int cur = 0;
        if (status = cudaGetDevice(&cur); status == cudaSuccess && cur != d)
            if (status = cudaSetDevice(d); status == cudaSuccess)
                prev = cur;
    }
    DevSel(int d, const char* op) : DevSel(d) {
        check_a(status, op);
    }
    ~DevSel() {
        if (prev >= 0)
            report_a(cudaSetDevice(prev), "Restore device");
    }
    DevSel(const DevSel&) = delete;
    DevSel& operator=(const DevSel&) = delete;
    DevSel(DevSel&&) = delete;
    DevSel& operator=(DevSel&&) = delete;
};
struct Regions {
    ArenaRegistry* reg = nullptr;
    void* base = nullptr;
    std::size_t bytes = 0;
    std::size_t available = 0;
    std::map<std::size_t, std::size_t> free;
    std::map<std::size_t, std::size_t> occupied;
    Regions() = default;
    ~Regions() {
        drop(true);
    }
    Regions(const Regions&) = delete;
    Regions& operator=(const Regions&) = delete;
    Regions(Regions&&) = delete;
    Regions& operator=(Regions&&) = delete;
    void init(ArenaRegistry* r, std::size_t sz) {
        if (sz != 0)
            reg = r, free.emplace(0, sz), check_a(cudaMalloc(&base, sz), "Alloc arena"),
            bytes = available = sz;
    }
    void drop(bool ok) noexcept {
        if (void* p = std::exchange(base, nullptr); p != nullptr && ok)
            if (const auto s = cudaFree(p); s != cudaSuccess)
                reg->cleanup_error.store(s), report_a(s, "Free arena");
    }
    std::size_t off(const void* p) const {
        return reinterpret_cast<std::uintptr_t>(p) - reinterpret_cast<std::uintptr_t>(base);
    }
    bool has(const void* p) const {
        return base != nullptr && p >= base && off(p) < bytes;
    }
    void* take(std::size_t n) {
        for (auto it = free.begin(); it != free.end(); ++it)
            if (n <= it->second) {
                const auto [start, sz] = *it;
                occupied.emplace(start, n);
                auto rem = free.extract(it);
                if (sz > n)
                    rem.key() += n, rem.mapped() -= n, free.insert(std::move(rem));
                return available -= n, static_cast<std::byte*>(base) + start;
            }
        return nullptr;
    }
    void give(void* p) noexcept {
        auto blk = occupied.extract(off(p));
        if (blk.empty())
            return;
        available += blk.mapped();
        auto nx = free.lower_bound(blk.key());
        if (nx != free.end() && blk.key() + blk.mapped() == nx->first)
            blk.mapped() += nx->second, nx = free.erase(nx);
        if (nx != free.begin())
            if (const auto pv = std::prev(nx); pv->first + pv->second == blk.key()) {
                pv->second += blk.mapped();
                return;
            }
        free.insert(nx, std::move(blk));
    }
};
}
struct ArenaState {
    ArenaState(ArenaRegistry& reg, int dev, bool iso, double util)
        : device(dev), utilization(util), registry(reg), isolated(iso) {
        if (!std::isfinite(util) || util <= 0.0 || util > 1.0)
            throw std::invalid_argument("GPU memory utilization must be in (0, 1]");
        const DevSel sel(dev, "Select arena");
        std::size_t fb = 0;
        std::size_t tb = 0;
        check_a(cudaMemGetInfo(&fb, &tb), "Measure arena");
        const auto lim = static_cast<std::size_t>(static_cast<double>(tb) * util);
        budget = std::min(lim, fb - std::min(fb, kHead));
        if (iso)
            budget = std::min(lim - std::min(lim, tb - fb), budget), ++registry.isolated_owners;
    }
    ~ArenaState() {
        const DevSel sel(device);
        auto s = sel.status;
        if (s == cudaSuccess && (!deferred.empty() || unsafe_release))
            s = cudaDeviceSynchronize();
        if (s != cudaSuccess)
            registry.cleanup_error.store(s), report_a(s, "Drain arena");
        else
            for (const auto& [ptr, ev] : deferred)
                if (const auto d = cudaEventDestroy(ev); d != cudaSuccess)
                    registry.cleanup_error.store(d);
        const bool ok = s == cudaSuccess;
        cache.drop(ok), general.drop(ok);
        for (auto& r : startup)
            r.drop(ok);
        if (isolated)
            --registry.isolated_owners;
    }
    ArenaState(const ArenaState&) = delete;
    ArenaState& operator=(const ArenaState&) = delete;
    ArenaState(ArenaState&&) = delete;
    ArenaState& operator=(ArenaState&&) = delete;
    std::size_t remaining() const {
        std::size_t fb = 0;
        std::size_t tb = 0;
        check_a(cudaMemGetInfo(&fb, &tb), "Measure arena");
        return std::min(budget - charged, fb - std::min(fb, kHead));
    }
    void give(void* p) noexcept {
        if (general.has(p) || cache.has(p)) {
            (general.has(p) ? general : cache).give(p);
            return;
        }
        for (auto it = startup.begin(); it != startup.end(); ++it)
            if (it->has(p)) {
                if (it->give(p); !isolated || committed || it->available != it->bytes)
                    return;
                if (const DevSel sel(device); sel.status != cudaSuccess)
                    unsafe_release = true, registry.cleanup_error.store(sel.status);
                else
                    charged -= it->bytes, startup.erase(it);
                return;
            }
    }
    void reclaim_locked() {
        if (deferred.empty())
            return;
        const DevSel sel(device, "Select arena");
        for (std::size_t i = 0; i < deferred.size();)
            if (const auto [ptr, ev] = deferred[i]; cudaEventQuery(ev) == cudaErrorNotReady)
                ++i;
            else
                check_a(cudaEventQuery(ev), "Query event"),
                    check_a(cudaEventDestroy(ev), "Destroy"), give(ptr),
                    deferred[i] = deferred.back(), deferred.pop_back();
    }
    int device;
    const double utilization;
    ArenaRegistry& registry;
    const bool isolated;
    mutable std::mutex mutex;
    std::weak_ptr<ArenaLoanGroup> loans;
    std::shared_ptr<ArenaLoanGroup> loan_owner;
    std::size_t loan_rank = 0;
    std::size_t budget = 0;
    std::size_t charged = 0;
    std::size_t ext_reserved = 0;
    std::size_t ext_in_use = 0;
    bool loan_fault = false;
    bool committed = false;
    bool unsafe_release = false;
    std::vector<int> peer_readers;
    Regions general;
    Regions cache;
    std::list<Regions> startup;
    std::vector<std::pair<void*, cudaEvent_t>> deferred;
};
struct ArenaLoanGroup {
    struct Rank {
        std::shared_ptr<ArenaState> st;
        std::map<std::size_t, std::pair<std::size_t, std::size_t>> loans;
        std::size_t start = 0;
        std::size_t count = 0;
        std::size_t live = 0;
        cudaStream_t maint = nullptr;
        cudaStream_t copy = nullptr;
        bool pending = false;
    };
    ArenaLoanGroup() = default;
    ~ArenaLoanGroup() {
        for (const auto& r : ranks)
            if (r.maint != nullptr) {
                const DevSel sel(r.st->device);
                if (const auto s =
                        sel.status != cudaSuccess ? sel.status : cudaStreamDestroy(r.maint);
                    s != cudaSuccess)
                    r.st->registry.cleanup_error.store(s), report_a(s, "Destroy loan stream");
            }
    }
    ArenaLoanGroup(const ArenaLoanGroup&) = delete;
    ArenaLoanGroup& operator=(const ArenaLoanGroup&) = delete;
    ArenaLoanGroup(ArenaLoanGroup&&) = delete;
    ArenaLoanGroup& operator=(ArenaLoanGroup&&) = delete;
    void fail_closed() const noexcept {
        for (const auto& r : ranks) {
            const std::scoped_lock l(r.st->mutex);
            r.st->unsafe_release = r.st->loan_fault = true;
        }
    }
    static bool find_gap(Rank& r) {
        const std::scoped_lock l(r.st->mutex);
        if (r.st->loan_fault)
            throw ArenaError(cudaErrorUnknown, "Incomplete loan copy");
        for (auto it = r.st->general.free.rbegin(); it != r.st->general.free.rend(); ++it) {
            auto end = it->first + it->second;
            for (auto ln = r.loans.lower_bound(end); ln != r.loans.begin(); end = ln->first) {
                if ((--ln)->first < it->first)
                    break;
                if (end - ln->first - ln->second.first >= r.count)
                    return r.start = end - r.count, true;
            }
            if (end - it->first >= r.count)
                return r.start = end - r.count, true;
        }
        return false;
    }
    bool try_allocate(const std::size_t* bytes, void** ptrs) {
        std::fill_n(ptrs, ranks.size(), nullptr);
        {
            const std::scoped_lock hl(mu);
            if (detaching || hooks.evict == nullptr)
                return false;
        }
        for (std::size_t i = 0; i < ranks.size(); ++i) {
            if (bytes[i] == 0)
                throw std::invalid_argument("Empty loan");
            if (ranks[i].count = align_up(bytes[i], kBlk); !find_gap(ranks[i]))
                return false;
        }
        std::size_t claimed = 0;
        try {
            for (auto& r : ranks)
                r.loans.emplace(r.start, std::pair{r.count, ranks[0].start}), ++claimed;
        } catch (...) {
            while (claimed > 0)
                --claimed, ranks[claimed].loans.erase(ranks[claimed].start);
            throw;
        }
        for (std::size_t i = 0; i < ranks.size(); ++i)
            ranks[i].live += ranks[i].count,
                ptrs[i] = static_cast<std::byte*>(ranks[i].st->general.base) + ranks[i].start;
        return true;
    }
    void release(void* const* ptrs) const noexcept {
        if (ptrs == nullptr)
            return;
        const auto pair = ranks[0].st->general.off(ptrs[0]);
        for (std::size_t i = 0; i < ranks.size(); ++i)
            if (const auto it = ranks[i].loans.find(ranks[i].st->general.off(ptrs[i]));
                it == ranks[i].loans.end() || it->second.second != pair)
                return;
        for (std::size_t i = 0; i < ranks.size(); ++i)
            ranks[i].live -=
                ranks[i].loans.extract(ranks[i].st->general.off(ptrs[i])).mapped().first;
    }
    static cudaError_t prep_stream(Rank& r, SglangGpuStreamV2 raw) {
        const DevSel sel(r.st->device);
        auto s = sel.status;
        r.copy = raw;
        if (s == cudaSuccess && r.copy == nullptr && r.maint == nullptr)
            s = cudaStreamCreateWithFlags(&r.maint, cudaStreamNonBlocking);
        r.copy = r.copy != nullptr ? r.copy : r.maint;
        cudaStreamCaptureStatus cap{};
        s = s == cudaSuccess ? cudaStreamIsCapturing(r.copy, &cap) : s;
        if (s != cudaSuccess)
            return s;
        return cap == cudaStreamCaptureStatusNone ? cudaSuccess : cudaErrorStreamCaptureUnsupported;
    }
    cudaError_t copy_ranks(const SglangGpuLoanCopyRankV2* cp, int32_t& done) const {
        done = 1;
        for (std::size_t i = 0; i < ranks.size(); ++i)
            if (const auto s = prep_stream(ranks[i], cp[i].stream); s != cudaSuccess)
                return s;
        auto res = cudaSuccess;
        for (std::size_t i = 0; i < ranks.size() && res == cudaSuccess; ++i) {
            const DevSel sel(ranks[i].st->device);
            res = sel.status;
            for (std::size_t p = 0; p < std::size(cp[i].bytes) && res == cudaSuccess; ++p)
                if (cp[i].bytes[p] != 0)
                    ranks[i].pending = true,
                    res = cudaMemcpyAsync(cp[i].destinations[p], cp[i].sources[p], cp[i].bytes[p],
                                          cudaMemcpyDeviceToDevice, ranks[i].copy);
        }
        const auto fence = [](const Rank& r) {
            const DevSel sel(r.st->device);
            return sel.status != cudaSuccess ? sel.status : cudaStreamSynchronize(r.copy);
        };
        for (auto& r : ranks)
            if (r.pending) {
                const auto st = fence(r);
                r.pending = st != cudaSuccess;
                res = r.pending && res == cudaSuccess ? st : res;
            }
        for (auto& r : ranks)
            if (std::exchange(r.pending, false) && fence(r) != cudaSuccess)
                done = 0;
        return res;
    }
    std::mutex mu;
    std::condition_variable cv;
    std::size_t hook_users = 0;
    bool detaching = false;
    SglangGpuLoanHooksV2 hooks{};
    std::array<Rank, kMaxLoanRanks> rank_buf;
    std::span<Rank> ranks;
};
namespace {
struct HookGuard {
    std::shared_ptr<ArenaLoanGroup> grp;
    SglangGpuLoanHooksV2 hooks{};
    bool entered = false;
    bool active = false;
    void leave_and_release() noexcept {
        if (entered && hooks.leave != nullptr)
            hooks.leave(hooks.ctx);
        entered = false;
        if (active && grp) {
            const std::scoped_lock l(grp->mu);
            if (--grp->hook_users == 0)
                grp->cv.notify_all();
        }
        active = false;
        grp.reset();
    }
    ~HookGuard() {
        leave_and_release();
    }
    HookGuard() = default;
    HookGuard(const HookGuard&) = delete;
    HookGuard& operator=(const HookGuard&) = delete;
    HookGuard(HookGuard&&) = delete;
    HookGuard& operator=(HookGuard&&) = delete;
};
void evict_blockers(ArenaState& st, const ArenaLoanGroup& grp, const SglangGpuLoanHooksV2& hooks,
                    std::unique_lock<std::mutex>& arena, void* p, std::size_t c) {
    const auto off = st.general.off(p);
    const auto& ln = grp.ranks[st.loan_rank].loans;
    const auto hit = [&] {
        const auto nx = ln.lower_bound(off);
        return (nx != ln.end() && nx->first < off + c) ||
               (nx != ln.begin() && std::prev(nx)->first + std::prev(nx)->second.first > off);
    };
    if (!hit())
        return;
    try {
        arena.unlock();
        hooks.evict(hooks.ctx, st.loan_rank, p, c);
        arena.lock();
        if (st.loan_fault || hit())
            throw ArenaError(cudaErrorUnknown, "Loan eviction failed");
    } catch (...) {
        if (!arena.owns_lock())
            arena.lock();
        st.general.give(p);
        throw;
    }
}
void* alloc_startup(ArenaState& st, std::size_t c) {
    const DevSel sel(st.device, "Select arena");
    if (!st.isolated)
        for (auto& r : st.startup)
            if (auto* p = r.take(c); p != nullptr)
                return p;
    const auto lim = st.isolated ? st.remaining() : st.remaining() / kBack * kBack;
    const auto need = st.isolated ? c : align_up(c, kBack);
    if (need > lim)
        throw ArenaError(cudaErrorMemoryAllocation, "Lease startup");
    const auto b = st.isolated ? c : std::min(lim, std::max(need, kChunk));
    st.startup.emplace_back().init(&st.registry, b);
    return st.charged += b, st.startup.back().take(c);
}
void acquire_loan_guard(const ArenaState& st, std::unique_lock<std::mutex>& arena,
                        HookGuard& guard) {
    for (;;) {
        const auto g = st.loans.lock();
        if (!g)
            return;
        {
            const std::scoped_lock hl(g->mu);
            if (g->detaching || g->hooks.evict == nullptr)
                return;
            ++g->hook_users;
            guard.hooks = g->hooks;
            guard.grp = g;
            guard.active = true;
        }
        arena.unlock();
        if (guard.hooks.enter != nullptr)
            guard.hooks.enter(guard.hooks.ctx), guard.entered = true;
        arena.lock();
        bool still_valid = false;
        if (st.loans.lock() == guard.grp) {
            const std::scoped_lock hl(guard.grp->mu);
            still_valid = !guard.grp->detaching && guard.grp->hooks.evict != nullptr;
        }
        if (still_valid)
            return;
        arena.unlock();
        guard.leave_and_release();
        arena.lock();
    }
}
void* alloc_committed(ArenaState& st, std::unique_lock<std::mutex>& arena, const HookGuard& guard,
                      std::size_t c, bool cache) {
    st.reclaim_locked();
    if (auto* p = (cache ? st.cache : st.general).take(c); p != nullptr) {
        if (!cache && guard.active)
            evict_blockers(st, *guard.grp, guard.hooks, arena, p, c);
        return p;
    }
    if (!cache)
        for (auto& r : st.startup)
            if (auto* s = r.take(c); s != nullptr)
                return s;
    throw ArenaError(cudaErrorMemoryAllocation, "Lease arena");
}
void* alloc_mem(ArenaState& st, std::size_t n, bool cache) {
    if (n == 0)
        throw ArenaError(cudaErrorInvalidValue, "Empty storage");
    const auto c = align_up(n, kBlk);
    HookGuard guard;
    std::unique_lock<std::mutex> arena(st.mutex);
    acquire_loan_guard(st, arena, guard);
    void* out = nullptr;
    try {
        if (st.loan_fault)
            throw ArenaError(cudaErrorUnknown, "Incomplete loan copy");
        if (!st.committed) {
            if (cache)
                throw std::logic_error("Cache backing uninitialized");
            out = alloc_startup(st, c);
        } else {
            out = alloc_committed(st, arena, guard, c, cache);
        }
    } catch (...) {
        if (arena.owns_lock())
            arena.unlock();
        guard.leave_and_release();
        throw;
    }
    arena.unlock();
    guard.leave_and_release();
    return out;
}
int32_t do_rel_after(ArenaState& st, void* const pointer, SglangGpuStreamV2 stream) noexcept {
    if (pointer == nullptr)
        return cudaSuccess;
    const std::scoped_lock l(st.mutex);
    if (const DevSel sel(st.device); sel.status != cudaSuccess)
        return st.unsafe_release = true, sel.status;
    cudaEvent_t ev = nullptr;
    auto rc = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
    rc = rc == cudaSuccess ? cudaEventRecord(ev, stream) : rc;
    if (rc == cudaSuccess) {
        try {
            return st.deferred.emplace_back(pointer, ev), cudaSuccess;
        } catch (...) {
            rc = cudaErrorMemoryAllocation;
        }
    }
    if (ev != nullptr)
        report_a(cudaEventDestroy(ev), "Destroy event");
    cudaStreamSynchronize(stream) != cudaSuccess ? void(st.unsafe_release = true)
                                                 : st.give(pointer);
    return rc;
}
std::shared_ptr<ArenaState> open_current_state(ArenaRegistry& reg, int32_t dev) {
    const std::scoped_lock l(reg.mutex);
    const auto it = reg.arenas.find(dev);
    auto st = it != reg.arenas.end() ? it->second.lock() : nullptr;
    if (!st)
        throw std::logic_error("No startup arena");
    return st;
}
std::shared_ptr<ArenaState> open_start_state(ArenaRegistry& reg, int32_t dev, double util) {
    const std::scoped_lock l(reg.mutex);
    auto& slot = reg.arenas[dev];
    if (auto cur = slot.lock()) {
        if (cur->utilization != util)
            throw std::invalid_argument("Arena utilization mismatch");
        const std::scoped_lock sl(cur->mutex);
        if (!cur->committed)
            throw std::logic_error("Arena startup in progress");
        return cur;
    }
    auto created = std::make_shared<ArenaState>(reg, dev, false, util);
    slot = created;
    return created;
}
int32_t c_open(void* ctx, const int32_t dev, double util, const uint32_t flags,
               SglangGpuArenaHandleV2** out, SglangErrorV1* e) noexcept {
    if (ctx == nullptr)
        return set_err(e, "Missing arena context"), cudaErrorInvalidValue;
    auto& reg = reg_of(ctx);
    if (flags == SGLANG_GPU_ARENA_OPEN_CURRENT && out == nullptr) {
        const std::scoped_lock l(reg.mutex);
        const auto it = reg.arenas.find(dev);
        return it != reg.arenas.end() && !it->second.expired() ? 0 : 1;
    }
    return invoke(e, [&] {
        if (out == nullptr)
            throw std::invalid_argument("Missing arena output");
        if (flags == SGLANG_GPU_ARENA_OPEN_CURRENT) {
            *out = std::make_unique<SglangGpuArenaHandleV2>(open_current_state(reg, dev)).release();
            return;
        }
        check_a(track_dev(reg, dev), "Track device");
        auto o = std::make_unique<SglangGpuArenaHandleV2>();
        if (flags == SGLANG_GPU_ARENA_OPEN_ISOLATED)
            o->state = std::make_shared<ArenaState>(reg, dev, true, util);
        else if (flags == SGLANG_GPU_ARENA_OPEN_START)
            o->state = open_start_state(reg, dev, util);
        else
            throw std::invalid_argument("Unknown arena open flag");
        *out = o.release();
    });
}
void c_close(SglangGpuArenaHandleV2* a) noexcept {
    if (a != nullptr)
        a->state.reset();
    delete a;
}
void charge_arena(ArenaState& st, int64_t bytes) {
    if (bytes < 0) {
        const auto amt = static_cast<std::size_t>(-bytes);
        const auto r = std::min(st.ext_in_use, amt);
        if (st.ext_in_use -= r; !st.committed)
            st.ext_reserved -= r, st.charged -= r;
        return;
    }
    const auto n = static_cast<std::size_t>(bytes);
    const DevSel sel(st.device, "Select arena");
    if (st.committed) {
        if (n > st.ext_reserved - st.ext_in_use)
            throw ArenaError(cudaErrorMemoryAllocation, "Recharge arena");
        st.ext_in_use += n;
        return;
    }
    if (n > st.remaining())
        throw ArenaError(cudaErrorMemoryAllocation, "Charge startup");
    st.charged += n, st.ext_in_use += n, st.ext_reserved += n;
}
void commit_arena(ArenaState& st, int64_t bytes, bool ws) {
    if (bytes < 0)
        throw std::invalid_argument("Negative arena commit bytes");
    if (st.committed || (ws && !st.isolated))
        throw std::logic_error("Invalid commit state");
    const DevSel sel(st.device, "Select arena");
    const auto n = static_cast<std::size_t>(bytes);
    if (ws) {
        const auto amt = align_up(n, kBack);
        if (amt > st.remaining())
            throw ArenaError(cudaErrorMemoryAllocation, "Reserve workspace");
        st.general.init(&st.registry, amt);
    } else {
        const auto tot = st.remaining() / kBack * kBack;
        const auto cb = std::min(n, tot) / kBack * kBack;
        st.general.init(&st.registry, tot - cb), st.cache.init(&st.registry, cb);
    }
    st.committed = true;
}
int32_t c_budget_op(SglangGpuArenaHandleV2* a, const int32_t op, int64_t bytes,
                    SglangErrorV1* e) noexcept {
    return invoke(e, [&] {
        if (a == nullptr)
            throw std::invalid_argument("Missing arena handle");
        auto& st = a->get();
        const std::scoped_lock l(st.mutex);
        if (op == SGLANG_GPU_ARENA_BUDGET_CHARGE)
            charge_arena(st, bytes);
        else if (op == SGLANG_GPU_ARENA_BUDGET_COMMIT)
            commit_arena(st, bytes, false);
        else if (op == SGLANG_GPU_ARENA_BUDGET_COMMIT_WORKSPACE)
            commit_arena(st, bytes, true);
        else
            throw std::invalid_argument("Unknown arena budget op");
    });
}
int32_t enable_peer_reader(ArenaState& st, int32_t peer_dev) {
    int ok = 0;
    if (peer_dev == st.device || std::ranges::contains(st.peer_readers, peer_dev) ||
        (check_a(cudaDeviceCanAccessPeer(&ok, peer_dev, st.device), "Check peer"), ok == 0))
        return static_cast<int32_t>(std::ranges::contains(st.peer_readers, peer_dev));
    const DevSel sel(peer_dev, "Select peer");
    const auto s = cudaDeviceEnablePeerAccess(st.device, 0);
    if (s == cudaErrorPeerAccessAlreadyEnabled || s == cudaErrorTooManyPeers ||
        s == cudaErrorPeerAccessUnsupported || s == cudaErrorMemoryAllocation) {
        if (const auto rec = cudaGetLastError(); rec != s)
            check_a(rec, "Check peer");
        if (s != cudaErrorPeerAccessAlreadyEnabled)
            return 0;
    } else {
        check_a(s, "Enable peer");
    }
    st.peer_readers.push_back(peer_dev);
    return 1;
}
int32_t c_peer(SglangGpuArenaHandleV2* a, const int32_t peer_dev, int32_t query_only,
               int32_t* allowed, SglangErrorV1* e) noexcept {
    return invoke(e, [&] {
        if (a == nullptr)
            throw std::invalid_argument("Missing arena handle");
        auto& st = a->get();
        const std::scoped_lock l(st.mutex);
        const int32_t res =
            query_only != 0 ? static_cast<int32_t>(std::ranges::contains(st.peer_readers, peer_dev))
                            : enable_peer_reader(st, peer_dev);
        if (allowed != nullptr)
            *allowed = res;
    });
}
int32_t c_allocate(SglangGpuArenaHandleV2* a, size_t bytes, uint32_t kind, void** ptr,
                   SglangErrorV1* e) noexcept {
    return invoke(e, [&] {
        if (a == nullptr || ptr == nullptr)
            throw std::invalid_argument("Missing arena allocate argument");
        if (kind != SGLANG_GPU_ALLOC_GENERAL && kind != SGLANG_GPU_ALLOC_CACHE)
            throw std::invalid_argument("Unsupported arena allocation kind");
        *ptr = alloc_mem(a->get(), bytes, kind == SGLANG_GPU_ALLOC_CACHE);
    });
}
int32_t c_release(SglangGpuArenaHandleV2* a, void* ptr, SglangGpuStreamV2 stream) noexcept {
    if (a == nullptr)
        return cudaErrorInvalidValue;
    if (ptr == nullptr)
        return cudaSuccess;
    auto& st = a->get();
    if (stream != nullptr)
        return do_rel_after(st, ptr, stream);
    const std::scoped_lock l(st.mutex);
    st.give(ptr);
    return cudaSuccess;
}
int32_t c_reclaim(SglangGpuArenaHandleV2* a, uint32_t flags, SglangErrorV1* e) noexcept {
    return invoke(e, [&] {
        if (a == nullptr)
            throw std::invalid_argument("Missing arena handle");
        auto& st = *a->state;
        const std::scoped_lock l(st.mutex);
        if ((flags & SGLANG_GPU_RECLAIM_QUARANTINE) != 0U) {
            st.unsafe_release = true;
            return;
        }
        st.reclaim_locked();
    });
}
int32_t c_stats(SglangGpuArenaHandleV2* a, SglangGpuArenaStatsV2* out, SglangErrorV1* e) noexcept {
    return invoke(e, [&] {
        if (a == nullptr || out == nullptr)
            throw std::invalid_argument("Missing arena stats argument");
        auto& st = *a->state;
        const std::scoped_lock l(st.mutex);
        if (st.loan_fault)
            throw ArenaError(cudaErrorUnknown, "Incomplete loan copy");
        st.reclaim_locked();
        std::size_t av = st.general.available;
        for (const auto& r : st.startup)
            av += r.available;
        const auto rem = st.committed ? 0 : (DevSel(st.device, "Select arena"), st.remaining());
        out->capacity = st.charged + st.general.bytes + st.cache.bytes;
        out->budget = st.budget;
        out->available = av;
        out->cache_capacity = st.cache.bytes;
        out->cache_available = st.cache.available;
        out->startup_remaining = rem;
        out->storage_owner = reinterpret_cast<std::uintptr_t>(&st);
        out->committed = static_cast<int32_t>(st.committed);
        out->active = 1;
    });
}
bool attach_loan_group(const std::shared_ptr<ArenaLoanGroup>& g, std::size_t n) {
    auto& reg = g->ranks[0].st->registry;
    const std::scoped_lock rl(reg.mutex);
    std::array<std::unique_lock<std::mutex>, kMaxLoanRanks> lk;
    for (std::size_t i = 0; i < n; ++i) {
        auto& s = *g->ranks[i].st;
        if (&s.registry != &reg)
            return false;
        for (std::size_t j = 0; j < i; ++j)
            if (lk[j].mutex() == &s.mutex)
                return false;
        if (lk[i] = std::unique_lock(s.mutex); !s.committed || !s.loans.expired() || s.loan_fault)
            return false;
    }
    for (std::size_t i = 0; i < n; ++i)
        g->ranks[i].st->loans = g, g->ranks[i].st->loan_rank = i;
    g->ranks[0].st->loan_owner = g;
    return true;
}
std::shared_ptr<ArenaLoanGroup> find_loan_group(SglangGpuArenaHandleV2* const* arenas,
                                                std::size_t n) {
    std::shared_ptr<ArenaLoanGroup> grp;
    {
        const std::scoped_lock l(arenas[0]->state->mutex);
        grp = arenas[0]->state->loans.lock();
    }
    if (!grp || grp->ranks.size() != n)
        return nullptr;
    for (std::size_t i = 0; i < n; ++i)
        if (grp->ranks[i].st != arenas[i]->state)
            return nullptr;
    return grp;
}
int32_t handle_loan_set_hooks(SglangGpuArenaHandleV2* const* arenas, std::size_t n,
                              const SglangGpuLoanRequestV2& req) {
    if (req.hooks.evict != nullptr) {
        const auto g = std::make_shared<ArenaLoanGroup>();
        g->ranks = std::span(g->rank_buf.data(), n);
        for (std::size_t i = 0; i < n; ++i)
            g->ranks[i].st = arenas[i]->state;
        g->hooks = req.hooks;
        return attach_loan_group(g, n) ? cudaSuccess : cudaErrorNotSupported;
    }
    const auto grp = find_loan_group(arenas, n);
    if (!grp) {
        if (req.complete != nullptr)
            *req.complete = 1;
        return cudaSuccess;
    }
    if (req.complete == nullptr) {
        bool had_live = false;
        {
            const std::scoped_lock hl(grp->mu);
            grp->detaching = true;
            had_live = grp->hooks.evict != nullptr && grp->ranks[0].live != 0;
            grp->hooks = {};
        }
        if (had_live)
            grp->fail_closed();
        return cudaSuccess;
    }
    bool had_evict = false;
    {
        std::unique_lock hl(grp->mu);
        grp->detaching = true;
        had_evict = grp->hooks.evict != nullptr;
        grp->hooks = {};
        grp->cv.wait(hl, [&] { return grp->hook_users == 0; });
    }
    if (had_evict && grp->ranks[0].live != 0)
        grp->fail_closed();
    for (const auto& r : grp->ranks) {
        const std::scoped_lock al(r.st->mutex);
        r.st->loans.reset();
        r.st->loan_owner.reset();
    }
    *req.complete = 1;
    return cudaSuccess;
}
int32_t dispatch_loan_op(ArenaLoanGroup& grp, const SglangGpuLoanRequestV2& req, SglangErrorV1* e) {
    if (req.op == SGLANG_GPU_LOAN_OP_ALLOC) {
        if (req.sizes == nullptr || req.pointers == nullptr || req.complete == nullptr)
            throw std::invalid_argument("Missing loan allocate arguments");
        *req.complete = grp.try_allocate(req.sizes, req.pointers) ? 1 : 0;
        return cudaSuccess;
    }
    if (req.op == SGLANG_GPU_LOAN_OP_RELEASE)
        return grp.release(req.pointers), cudaSuccess;
    if (req.op == SGLANG_GPU_LOAN_OP_COPY_AND_WAIT) {
        if (req.copies == nullptr || req.complete == nullptr)
            throw std::invalid_argument("Missing loan copy arguments");
        const auto st = grp.copy_ranks(req.copies, *req.complete);
        if (st != cudaSuccess)
            set_err(e, "Copy loan", static_cast<cudaError_t>(st));
        return st;
    }
    if (req.op == SGLANG_GPU_LOAN_OP_QUARANTINE)
        return grp.fail_closed(), grp.release(req.pointers), cudaSuccess;
    throw std::invalid_argument("Unknown loan control op");
}
int32_t c_loan_control(SglangGpuArenaHandleV2* const* arenas, size_t n,
                       const SglangGpuLoanRequestV2* req, SglangErrorV1* e) noexcept {
    if (arenas == nullptr || req == nullptr || n == 0 || n > kMaxLoanRanks)
        return set_err(e, "Invalid loan control arguments"), cudaErrorInvalidValue;
    for (size_t i = 0; i < n; ++i)
        if (arenas[i] == nullptr)
            return set_err(e, "Missing loan arena"), cudaErrorInvalidValue;
    int32_t status = cudaSuccess;
    const auto inv = invoke(e, [&] {
        if (req->op == SGLANG_GPU_LOAN_OP_SET_HOOKS) {
            status = handle_loan_set_hooks(arenas, n, *req);
            return;
        }
        const auto grp = find_loan_group(arenas, n);
        status = grp ? dispatch_loan_op(*grp, *req, e) : cudaErrorNotSupported;
    });
    return inv != 0 ? inv : status;
}
}
constinit const SglangGpuArenaV2 kArenaV2Api{
    sizeof(SglangGpuArenaV2),
    c_open,
    c_close,
    c_budget_op,
    c_peer,
    c_allocate,
    c_release,
    c_reclaim,
    c_stats,
    c_loan_control,
};
int32_t quiesce_cuda_device(RuntimeState& rt, int32_t device) noexcept {
    if (const auto s = track_dev(rt.arena, device); s != cudaSuccess)
        return s;
    const DevSel sel(device);
    return sel.status != cudaSuccess ? sel.status : cudaDeviceSynchronize();
}
int32_t quiesce_tracked_devices(RuntimeState& rt, SglangErrorV1* error) noexcept {
    std::vector<int> devs;
    {
        const std::scoped_lock l(rt.arena.mutex);
        devs = rt.arena.devices;
    }
    int32_t qerr = cudaSuccess;
    for (const int d : devs)
        if (const auto s = quiesce_cuda_device(rt, d); s != cudaSuccess && qerr == cudaSuccess)
            qerr = s;
    if (qerr != cudaSuccess)
        return set_err(error, "Quiesce device", static_cast<cudaError_t>(qerr)), qerr;
    return 0;
}
int32_t verify_arenas_stopped(RuntimeState& rt, SglangErrorV1* error) noexcept {
    if (rt.arena.isolated_owners.load() != 0)
        return set_err(error, "Active CUDA resources remain");
    if (const auto s = rt.arena.cleanup_error.load(); s != cudaSuccess)
        return set_err(error, "Release CUDA arena", s);
    const std::scoped_lock l(rt.arena.mutex);
    for (const auto& [dev, a] : rt.arena.arenas)
        if (!a.expired())
            return set_err(error, "Active CUDA arena remains");
    return 0;
}
bool arena_charge_if_active(RuntimeState& rt, ArenaCharge charge, SglangGpuArenaHandleV2** out,
                            SglangErrorV1* error) noexcept {
    *out = nullptr;
    if (c_open(&rt, charge.device, 0.0, SGLANG_GPU_ARENA_OPEN_CURRENT, nullptr, error) != 0)
        return true;
    SglangGpuArenaHandleV2* h = nullptr;
    if (c_open(&rt, charge.device, 0.0, SGLANG_GPU_ARENA_OPEN_CURRENT, &h, error) != 0)
        return false;
    if (c_budget_op(h, SGLANG_GPU_ARENA_BUDGET_CHARGE, static_cast<int64_t>(charge.bytes), error) !=
        0) {
        c_close(h);
        return false;
    }
    *out = h;
    return true;
}
void arena_refund_and_close(SglangGpuArenaHandleV2* handle, std::size_t bytes,
                            bool refund) noexcept {
    if (handle == nullptr)
        return;
    if (refund) {
        SglangErrorV1 e{};
        (void)c_budget_op(handle, SGLANG_GPU_ARENA_BUDGET_CHARGE, -static_cast<int64_t>(bytes), &e);
    }
    c_close(handle);
}
}
