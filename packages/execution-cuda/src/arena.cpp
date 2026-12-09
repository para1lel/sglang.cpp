#include "sglang/execution/cuda_api.h"
#include "sglang/sequence_cache_api.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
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
#include <unordered_map>
#include <utility>
#include <vector>

namespace sglang::execution {
struct ArenaState;
struct ArenaLoanGroup;
extern "C" const SglangCudaRowsV1 sglang_row_copy_api_v1;
}
struct SglangCudaArenaV1 {
    std::shared_ptr<sglang::execution::ArenaState> state;
    std::atomic_size_t refs{1};
};
namespace sglang::execution {
namespace {
struct ExecState {
    std::mutex mutex;
    std::vector<int> devices;
    std::atomic_size_t resources{0}, captures{0}, isolated_owners{0};
    std::atomic<cudaError_t> cleanup_error{cudaSuccess};
    std::unordered_map<int, std::weak_ptr<ArenaState>> arenas;
};
constexpr std::size_t kBlk = 256, kBack = SGLANG_CUDA_ARENA_BACKING_ALIGNMENT;
constexpr std::size_t kChunk = std::size_t{1} << 30, kHead = std::size_t{2} << 30;
struct ArenaError : std::runtime_error {
    cudaError_t status;
    ArenaError(cudaError_t s, const char* op)
        : std::runtime_error(std::string(op) + ": " + cudaGetErrorString(s)), status(s) {
    }
};
ExecState& ex(void* c) noexcept {
    return *static_cast<ExecState*>(c);
}
void check(cudaError_t s, const char* op) {
    if (s != cudaSuccess)
        throw ArenaError(s, op);
}
void report(cudaError_t s, const char* op) noexcept {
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
cudaError_t track_dev(void* c, int d) noexcept {
    int n = 0;
    if (const auto s = cudaGetDeviceCount(&n); s != cudaSuccess)
        return s;
    if (d < 0 || d >= n)
        return cudaErrorInvalidDevice;
    try {
        const std::scoped_lock l(ex(c).mutex);
        if (!std::ranges::contains(ex(c).devices, d))
            ex(c).devices.push_back(d);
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
        check(status, op);
    }
    ~DevSel() {
        if (prev >= 0)
            report(cudaSetDevice(prev), "Restore device");
    }
    DevSel(const DevSel&) = delete;
    DevSel& operator=(const DevSel&) = delete;
    DevSel(DevSel&&) = delete;
    DevSel& operator=(DevSel&&) = delete;
};
struct Regions {
    ExecState* reg = nullptr;
    void* base = nullptr;
    std::size_t bytes = 0, available = 0;
    std::map<std::size_t, std::size_t> free, occupied;
    Regions() = default;
    ~Regions() {
        drop(true);
    }
    Regions(const Regions&) = delete;
    Regions& operator=(const Regions&) = delete;
    Regions(Regions&&) = delete;
    Regions& operator=(Regions&&) = delete;
    void init(ExecState* r, std::size_t sz) {
        if (sz != 0)
            reg = r, free.emplace(0, sz), check(cudaMalloc(&base, sz), "Alloc arena"),
            bytes = available = sz;
    }
    void drop(bool ok) noexcept {
        if (void* p = std::exchange(base, nullptr); p != nullptr && ok)
            if (const auto s = cudaFree(p); s != cudaSuccess)
                reg->cleanup_error.store(s), report(s, "Free arena");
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
    ArenaState(ExecState& reg, int dev, bool iso, double util)
        : device(dev), utilization(util), registry(reg), isolated(iso) {
        if (!std::isfinite(util) || util <= 0.0 || util > 1.0)
            throw std::invalid_argument("GPU memory utilization must be in (0, 1]");
        const DevSel sel(dev, "Select arena");
        std::size_t fb = 0;
        std::size_t tb = 0;
        check(cudaMemGetInfo(&fb, &tb), "Measure arena");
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
            registry.cleanup_error.store(s), report(s, "Drain arena");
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
        check(cudaMemGetInfo(&fb, &tb), "Measure arena");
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
                check(cudaEventQuery(ev), "Query event"), check(cudaEventDestroy(ev), "Destroy"),
                    give(ptr), deferred[i] = deferred.back(), deferred.pop_back();
    }
    int device;
    const double utilization;
    ExecState& registry;
    const bool isolated;
    mutable std::mutex mutex;
    std::weak_ptr<ArenaLoanGroup> loans;
    std::size_t loan_rank = 0, budget = 0, charged = 0, ext_reserved = 0, ext_in_use = 0;
    bool loan_fault = false, committed = false, unsafe_release = false;
    std::vector<int> peer_readers;
    Regions general, cache;
    std::list<Regions> startup;
    std::vector<std::pair<void*, cudaEvent_t>> deferred;
};
struct ArenaLoanGroup {
    struct Rank {
        std::shared_ptr<ArenaState> st;
        std::map<std::size_t, std::pair<std::size_t, std::size_t>> loans;
        std::size_t start = 0, count = 0, live = 0;
        cudaStream_t maint = nullptr, copy = nullptr;
        bool pending = false;
    };
    struct Reg {
        std::shared_ptr<ArenaLoanGroup> group;
        std::atomic_size_t refs{1};
    };
    ArenaLoanGroup() = default;
    ~ArenaLoanGroup() {
        for (const auto& r : ranks)
            if (r.maint != nullptr) {
                const DevSel sel(r.st->device);
                if (const auto s =
                        sel.status != cudaSuccess ? sel.status : cudaStreamDestroy(r.maint);
                    s != cudaSuccess)
                    r.st->registry.cleanup_error.store(s), report(s, "Destroy loan stream");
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
        if (evict == nullptr)
            return false;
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
    static cudaError_t prep_stream(Rank& r, void* raw) {
        const DevSel sel(r.st->device);
        auto s = sel.status;
        r.copy = static_cast<cudaStream_t>(raw);
        if (s == cudaSuccess && r.copy == nullptr && r.maint == nullptr)
            s = cudaStreamCreateWithFlags(&r.maint, cudaStreamNonBlocking);
        r.copy = r.copy != nullptr ? r.copy : r.maint;
        cudaStreamCaptureStatus cap{};
        s = s == cudaSuccess ? cudaStreamIsCapturing(r.copy, &cap) : s;
        if (s != cudaSuccess)
            return s;
        return cap == cudaStreamCaptureStatusNone ? cudaSuccess : cudaErrorStreamCaptureUnsupported;
    }
    cudaError_t copy_ranks(const SglangCacheLoanCopyRankV1* cp, int32_t& done) const {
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
    std::mutex mutex;
    std::array<Rank, SGLANG_SEQUENCE_CACHE_MAX_RANKS> rank_buf;
    std::span<Rank> ranks;
    void* cache = nullptr;
    SglangCacheLoanEvictV1 evict = nullptr;
    bool attached = false;
};
namespace {
template <typename T> void retain_rc(void* c) noexcept {
    ++static_cast<T*>(c)->refs;
}
void release_arena(void* c) noexcept {
    if (auto* p = static_cast<SglangCudaArenaV1*>(c); p != nullptr && --p->refs == 0)
        delete p;
}
void release_reg(void* c) noexcept {
    auto* p = static_cast<ArenaLoanGroup::Reg*>(c);
    if (p == nullptr || --p->refs != 0)
        return;
    {
        const std::scoped_lock l(p->group->mutex);
        if (std::exchange(p->group->attached, false)) {
            if (p->group->evict != nullptr && p->group->ranks[0].live != 0)
                p->group->fail_closed();
            p->group->cache = nullptr, p->group->evict = nullptr;
            for (const auto& r : p->group->ranks) {
                const std::scoped_lock al(r.st->mutex);
                r.st->loans.reset();
            }
        }
    }
    delete p;
}
ArenaLoanGroup& lg_of(void* c) noexcept {
    return *static_cast<ArenaLoanGroup::Reg*>(c)->group;
}
void evict_blockers(ArenaState& st, const ArenaLoanGroup& grp, std::unique_lock<std::mutex>& arena,
                    void* p, std::size_t c) {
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
        arena.unlock(), grp.evict(grp.cache, st.loan_rank, p, c), arena.lock();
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
void* alloc_mem(ArenaState& st, std::size_t n, bool cache) {
    if (n == 0)
        throw ArenaError(cudaErrorInvalidValue, "Empty storage");
    const auto c = align_up(n, kBlk);
    std::shared_ptr<ArenaLoanGroup> grp;
    std::unique_lock<std::mutex> coord;
    std::unique_lock<std::mutex> arena(st.mutex);
    while ((grp = st.loans.lock()) != nullptr) {
        arena.unlock(), coord = std::unique_lock(grp->mutex), arena.lock();
        if (st.loans.lock() == grp)
            break;
        arena.unlock(), coord.unlock(), grp.reset(), arena.lock();
    }
    if (st.loan_fault)
        throw ArenaError(cudaErrorUnknown, "Incomplete loan copy");
    if (!st.committed) {
        if (cache)
            throw std::logic_error("Cache backing uninitialized");
        return alloc_startup(st, c);
    }
    st.reclaim_locked();
    if (auto* p = (cache ? st.cache : st.general).take(c); p != nullptr) {
        if (!cache && grp)
            evict_blockers(st, *grp, arena, p, c);
        return p;
    }
    if (!cache)
        for (auto& r : st.startup)
            if (auto* s = r.take(c); s != nullptr)
                return s;
    throw ArenaError(cudaErrorMemoryAllocation, "Lease arena");
}
std::size_t avail_mem(ArenaState& st, bool cache) {
    const std::scoped_lock l(st.mutex);
    if (st.loan_fault)
        throw ArenaError(cudaErrorUnknown, "Incomplete loan copy");
    st.reclaim_locked();
    auto n = (cache ? st.cache : st.general).available;
    if (!cache)
        for (const auto& r : st.startup)
            n += r.available;
    return n;
}
template <bool iso>
int32_t c_start(void* c, int32_t d, double u, SglangCudaArenaV1** out, SglangErrorV1* e) noexcept {
    return invoke(e, [&] {
        if (out == nullptr)
            throw std::invalid_argument("Missing arena output");
        check(track_dev(c, d), "Track device");
        auto& reg = ex(c);
        auto o = std::make_unique<SglangCudaArenaV1>();
        if constexpr (iso) {
            o->state = std::make_shared<ArenaState>(reg, d, true, u);
        } else {
            const std::scoped_lock l(reg.mutex);
            auto& slot = reg.arenas[d];
            if (auto cur = slot.lock()) {
                if (cur->utilization != u)
                    throw std::invalid_argument("Arena utilization mismatch");
                const std::scoped_lock sl(cur->mutex);
                if (!cur->committed)
                    throw std::logic_error("Arena startup in progress");
                o->state = std::move(cur);
            } else {
                slot = o->state = std::make_shared<ArenaState>(reg, d, false, u);
            }
        }
        *out = o.release();
    });
}
template <bool ws> int32_t c_commit(SglangCudaArenaV1* a, size_t n, SglangErrorV1* e) noexcept {
    return invoke(e, [&] {
        auto& st = *a->state;
        const std::scoped_lock l(st.mutex);
        if (st.committed || (ws && !st.isolated))
            throw std::logic_error("Invalid commit state");
        const DevSel sel(st.device, "Select arena");
        if constexpr (ws) {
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
    });
}
void c_rel(void* const context, void* pointer) noexcept {
    if (pointer != nullptr) {
        auto& st = *static_cast<SglangCudaArenaV1*>(context)->state;
        const std::scoped_lock l(st.mutex);
        st.give(pointer);
    }
}
void c_quar(void* context) noexcept {
    auto& st = *static_cast<SglangCudaArenaV1*>(context)->state;
    const std::scoped_lock l(st.mutex);
    st.unsafe_release = true;
}
int32_t c_alloc(SglangCudaArenaV1* a, size_t n, int32_t c, void** p, SglangErrorV1* e) noexcept {
    return invoke(e, [&] { *p = alloc_mem(*a->state, n, c != 0); });
}
int32_t do_rel_after(ArenaState& st, void* const pointer, void* stream) noexcept {
    if (pointer == nullptr)
        return cudaSuccess;
    auto* const strm = static_cast<cudaStream_t>(stream);
    const std::scoped_lock l(st.mutex);
    if (const DevSel sel(st.device); sel.status != cudaSuccess)
        return st.unsafe_release = true, sel.status;
    cudaEvent_t ev = nullptr;
    auto rc = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
    rc = rc == cudaSuccess ? cudaEventRecord(ev, strm) : rc;
    if (rc == cudaSuccess) {
        try {
            return st.deferred.emplace_back(pointer, ev), cudaSuccess;
        } catch (...) {
            rc = cudaErrorMemoryAllocation;
        }
    }
    if (ev != nullptr)
        report(cudaEventDestroy(ev), "Destroy event");
    cudaStreamSynchronize(strm) != cudaSuccess ? void(st.unsafe_release = true) : st.give(pointer);
    return rc;
}
int32_t c_copy2d(void* const context, void* to, size_t tp, const void* fr, size_t fp, size_t w,
                 size_t h, void* s, SglangErrorV1* e) noexcept {
    return invoke(e, [&] {
        const DevSel sel(static_cast<SglangCudaArenaV1*>(context)->state->device, "Select arena");
        check(cudaMemcpy2DAsync(to, tp, fr, fp, w, h, cudaMemcpyDeviceToDevice,
                                static_cast<cudaStream_t>(s)),
              "Copy cache");
    });
}
bool attach_loans(const std::shared_ptr<ArenaLoanGroup>& g, size_t n) {
    auto& reg = g->ranks[0].st->registry;
    const std::scoped_lock rl(reg.mutex);
    std::array<std::unique_lock<std::mutex>, SGLANG_SEQUENCE_CACHE_MAX_RANKS> lk;
    for (size_t i = 0; i < n; ++i) {
        auto& s = *g->ranks[i].st;
        if (&s.registry != &reg)
            return false;
        for (size_t j = 0; j < i; ++j)
            if (lk[j].mutex() == &s.mutex)
                return false;
        if (lk[i] = std::unique_lock(s.mutex); !s.committed || !s.loans.expired() || s.loan_fault)
            return false;
    }
    for (size_t i = 0; i < n; ++i)
        g->ranks[i].st->loans = g, g->ranks[i].st->loan_rank = i;
    return g->attached = true;
}
void c_loan_reclaim(void* const context, void* cache, SglangCacheLoanEvictV1 cb) noexcept {
    auto& gr = lg_of(context);
    if (gr.evict != nullptr && (cache != gr.cache || cb != gr.evict) && gr.ranks[0].live != 0)
        gr.fail_closed();
    gr.cache = cache, gr.evict = cb;
}
int c_loan_alloc(void* c, const size_t* b, void** p, SglangErrorV1* er) noexcept {
    try {
        return b != nullptr && p != nullptr ? static_cast<int>(lg_of(c).try_allocate(b, p))
                                            : (set_err(er, "Loan args required"), -1);
    } catch (const std::exception& f) {
        return set_err(er, f.what()), -1;
    }
}
int c_loan_copy(void* c, const SglangCacheLoanCopyRankV1* cp, int32_t* d,
                SglangErrorV1* er) noexcept {
    const auto s =
        cp != nullptr && d != nullptr ? lg_of(c).copy_ranks(cp, *d) : cudaErrorInvalidValue;
    return s == cudaSuccess ? 0 : (set_err(er, "Copy loan", s), -1);
}
int32_t c_loan_mem(SglangCudaArenaV1* const* owners, size_t n, SglangCacheLoanMemoryV1* out,
                   SglangErrorV1* e) noexcept {
    if (out == nullptr || owners == nullptr || n == 0 || n > SGLANG_SEQUENCE_CACHE_MAX_RANKS)
        return cudaErrorInvalidValue;
    int32_t st = cudaSuccess;
    const auto inv = invoke(e, [&] {
        *out = {};
        const auto g = std::make_shared<ArenaLoanGroup>();
        g->ranks = std::span(g->rank_buf.data(), n);
        for (size_t i = 0; i < n; ++i) {
            if (owners[i] == nullptr)
                throw std::invalid_argument("Missing loan arena");
            g->ranks[i].st = owners[i]->state;
        }
        if (!attach_loans(g, n)) {
            st = cudaErrorNotSupported;
            return;
        }
        auto* raw = std::make_unique<ArenaLoanGroup::Reg>(g).release();
        *out = {
            sizeof(*out),
            {raw, retain_rc<ArenaLoanGroup::Reg>, release_reg},
            [](void* c) { lg_of(c).mutex.lock(); },
            [](void* c) { lg_of(c).mutex.unlock(); },
            c_loan_reclaim,
            c_loan_alloc,
            [](void* c, void* const* p) { lg_of(c).release(p); },
            c_loan_copy,
            [](void* c, void* const* p) { lg_of(c).fail_closed(), lg_of(c).release(p); },
            {},
            n,
        };
        for (size_t i = 0; i < n; ++i)
            out->storage_owners[i] = reinterpret_cast<uintptr_t>(g->ranks[i].st.get());
    });
    return inv != 0 ? inv : st;
}
constexpr SglangCudaArenaApiV1 kArenaApi{
    sizeof(SglangCudaArenaApiV1),
    c_start<false>,
    [](void* c, int32_t d, SglangCudaArenaV1** out, SglangErrorV1* e) noexcept {
        return invoke(e, [&] {
            if (out == nullptr)
                throw std::invalid_argument("Missing arena output");
            const std::scoped_lock l(ex(c).mutex);
            const auto it = ex(c).arenas.find(d);
            auto st = it != ex(c).arenas.end() ? it->second.lock() : nullptr;
            if (!st)
                throw std::logic_error("No startup arena");
            *out = std::make_unique<SglangCudaArenaV1>(std::move(st)).release();
        });
    },
    [](void* c, int32_t d) noexcept -> int32_t {
        const std::scoped_lock l(ex(c).mutex);
        const auto it = ex(c).arenas.find(d);
        return static_cast<int32_t>(it != ex(c).arenas.end() && !it->second.expired());
    },
    [](SglangCudaArenaV1* a) noexcept { release_arena(a); },
    [](SglangCudaArenaV1* a, size_t n, SglangErrorV1* e) noexcept {
        return invoke(e, [&] {
            auto& st = *a->state;
            const std::scoped_lock l(st.mutex);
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
        });
    },
    [](SglangCudaArenaV1* a, size_t n) noexcept {
        auto& st = *a->state;
        const std::scoped_lock l(st.mutex);
        const auto r = std::min(st.ext_in_use, n);
        if (st.ext_in_use -= r; !st.committed)
            st.ext_reserved -= r, st.charged -= r;
    },
    c_commit<false>,
    [](SglangCudaArenaV1* a, int32_t r, SglangErrorV1* e) noexcept {
        return invoke(e, [&] {
            auto& st = *a->state;
            const std::scoped_lock l(st.mutex);
            int ok = 0;
            if (r == st.device || std::ranges::contains(st.peer_readers, r) ||
                (check(cudaDeviceCanAccessPeer(&ok, r, st.device), "Check peer"), ok == 0))
                return;
            const DevSel sel(r, "Select peer");
            const auto s = cudaDeviceEnablePeerAccess(st.device, 0);
            if (s == cudaErrorPeerAccessAlreadyEnabled || s == cudaErrorTooManyPeers ||
                s == cudaErrorPeerAccessUnsupported || s == cudaErrorMemoryAllocation) {
                if (const auto rec = cudaGetLastError(); rec != s)
                    check(rec, "Check peer");
                if (s != cudaErrorPeerAccessAlreadyEnabled)
                    return;
            } else {
                check(s, "Enable peer");
            }
            st.peer_readers.push_back(r);
        });
    },
    [](SglangCudaArenaV1* a, int32_t r) noexcept -> int32_t {
        const std::scoped_lock l(a->state->mutex);
        return static_cast<int32_t>(std::ranges::contains(a->state->peer_readers, r));
    },
    c_alloc,
    [](SglangCudaArenaV1* a, void* p) noexcept { c_rel(a, p); },
    [](SglangCudaArenaV1* a, void* const pointer, void* stream) noexcept {
        return do_rel_after(*a->state, pointer, stream);
    },
    [](SglangCudaArenaV1* a) noexcept { c_quar(a); },
    [](SglangCudaArenaV1* a, SglangErrorV1* e) noexcept {
        return invoke(e, [&] {
            const std::scoped_lock l(a->state->mutex);
            a->state->reclaim_locked();
        });
    },
    [](SglangCudaArenaV1* a, size_t* n, SglangErrorV1* e) noexcept {
        return invoke(e, [&] { *n = avail_mem(*a->state, false); });
    },
    [](SglangCudaArenaV1* a, SglangCudaArenaStatsV1* out, SglangErrorV1* e) noexcept {
        return invoke(e, [&] {
            auto& st = *a->state;
            const std::scoped_lock l(st.mutex);
            if (st.loan_fault)
                throw ArenaError(cudaErrorUnknown, "Incomplete loan copy");
            st.reclaim_locked();
            std::size_t av = st.general.available;
            for (const auto& r : st.startup)
                av += r.available;
            const auto rem = st.committed ? 0 : (DevSel(st.device, "Select arena"), st.remaining());
            out->capacity = st.charged + st.general.bytes + st.cache.bytes, out->budget = st.budget,
            out->available = av, out->cache_capacity = st.cache.bytes,
            out->cache_available = st.cache.available, out->startup_remaining = rem,
            out->committed = static_cast<int32_t>(st.committed);
        });
    },
    [](SglangCudaArenaV1* a, SglangCacheMemoryV1* m, uint64_t* id) noexcept {
        if (m != nullptr) {
            m->owner = {a, retain_rc<SglangCudaArenaV1>, release_arena};
            m->available = [](void* c, uint64_t* b, SglangErrorV1* e) noexcept {
                return invoke(
                    e, [&] { *b = avail_mem(*static_cast<SglangCudaArenaV1*>(c)->state, true); });
            };
            m->allocate = [](void* c, size_t b, void** p, SglangErrorV1* e) noexcept {
                return invoke(e, [&] {
                    *p = alloc_mem(*static_cast<SglangCudaArenaV1*>(c)->state, b, true);
                });
            };
            m->deallocate = c_rel, m->quarantine = c_quar, m->copy = c_copy2d;
        }
        if (id != nullptr)
            *id = reinterpret_cast<uintptr_t>(a->state.get());
    },
    c_loan_mem,
    c_start<true>,
    c_commit<true>,
};
template <typename H, typename Raw, auto Fn> int32_t drop_h(void* c, H* h) noexcept {
    if (h == nullptr)
        return cudaSuccess;
    const auto s = Fn(reinterpret_cast<Raw>(h));
    return s == cudaSuccess ? (--ex(c).resources, s) : s;
}
int32_t quiesce_dev(void* c, int32_t d) noexcept {
    if (const auto s = track_dev(c, d); s != cudaSuccess)
        return s;
    const DevSel sel(d);
    return sel.status != cudaSuccess ? sel.status : cudaDeviceSynchronize();
}
template <bool cap> int32_t do_stream_op(ExecState& r, cudaStream_t st) noexcept {
    if constexpr (!cap)
        return static_cast<void>(r), cudaStreamSynchronize(st);
    const auto rc = cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
    return rc != cudaSuccess ? rc : (++r.captures, 0);
}
template <bool cap> int32_t c_stream_op(void* c, void* s) noexcept {
    return do_stream_op<cap>(ex(c), static_cast<cudaStream_t>(s));
}
int32_t do_end_cap(ExecState& r, cudaStream_t st, SglangCudaGraphV1** out) noexcept {
    if (out == nullptr)
        return cudaErrorInvalidValue;
    cudaGraph_t g = nullptr;
    const auto rc = cudaStreamEndCapture(st, &g);
    --r.captures;
    return rc != cudaSuccess ? rc
                             : (++r.resources, *out = reinterpret_cast<SglangCudaGraphV1*>(g), 0);
}
int32_t c_end_cap(void* c, void* s, SglangCudaGraphV1** out) noexcept {
    return do_end_cap(ex(c), static_cast<cudaStream_t>(s), out);
}
constexpr SglangCudaExecutionV1 kExecApi{
    sizeof(SglangCudaExecutionV1),
    [](void* c, unsigned int f, SglangCudaStreamV1** out, void** raw) noexcept -> int32_t {
        int d = 0;
        cudaStream_t st = nullptr;
        if (out == nullptr || raw == nullptr)
            return cudaErrorInvalidValue;
        auto s = cudaGetDevice(&d);
        s = s == cudaSuccess ? track_dev(c, d) : s;
        s = s == cudaSuccess ? cudaStreamCreateWithFlags(&st, f) : s;
        return s != cudaSuccess ? s
                                : (++ex(c).resources,
                                   *out = reinterpret_cast<SglangCudaStreamV1*>(st), *raw = st, 0);
    },
    drop_h<SglangCudaStreamV1, cudaStream_t, cudaStreamDestroy>,
    c_stream_op<false>,
    c_stream_op<true>,
    c_end_cap,
    [](void* c, SglangCudaGraphV1* g, SglangCudaGraphExecV1** out) noexcept -> int32_t {
        if (g == nullptr || out == nullptr)
            return cudaErrorInvalidValue;
        cudaGraphExec_t e = nullptr;
        const auto r = cudaGraphInstantiate(&e, reinterpret_cast<cudaGraph_t>(g), 0);
        return r != cudaSuccess
                   ? r
                   : (++ex(c).resources, *out = reinterpret_cast<SglangCudaGraphExecV1*>(e), 0);
    },
    [](void* c, SglangCudaGraphExecV1* e, void* s) noexcept -> int32_t {
        return static_cast<void>(c), e != nullptr
                                         ? cudaGraphLaunch(reinterpret_cast<cudaGraphExec_t>(e),
                                                           static_cast<cudaStream_t>(s))
                                         : cudaErrorInvalidValue;
    },
    drop_h<SglangCudaGraphV1, cudaGraph_t, cudaGraphDestroy>,
    drop_h<SglangCudaGraphExecV1, cudaGraphExec_t, cudaGraphExecDestroy>,
    quiesce_dev,
    &kArenaApi,
    &sglang_row_copy_api_v1,
};
constexpr SglangCapabilitySpecV1 kCaps[]{
    {SGLANG_CUDA_EXECUTION_CAPABILITY, SGLANG_CUDA_EXECUTION_VERSION},
};
int exec_start(const SglangHostV1* h, const SglangPluginArgsV1* args, void** out,
               SglangErrorV1* e) noexcept {
    static_cast<void>(h), static_cast<void>(args);
    if (out == nullptr)
        return set_err(e, "Missing execution output");
    auto* st = new (std::nothrow) ExecState;
    if (st == nullptr)
        return set_err(e, "Allocate execution");
    return *out = st, 0;
}
int exec_stop(void* c, SglangErrorV1* e) noexcept {
    auto& st = ex(c);
    if (st.captures.load() != 0)
        return set_err(e, "Active CUDA captures remain");
    int32_t qerr = cudaSuccess;
    for (const int d : st.devices)
        if (const auto s = quiesce_dev(c, d); s != cudaSuccess && qerr == cudaSuccess)
            qerr = s;
    if (qerr != cudaSuccess)
        return set_err(e, "Quiesce device", static_cast<cudaError_t>(qerr));
    if (st.resources.load() != 0 || st.isolated_owners.load() != 0)
        return set_err(e, "Active CUDA resources remain");
    if (const auto s = st.cleanup_error.load(); s != cudaSuccess)
        return set_err(e, "Release CUDA arena", s);
    for (const auto& [dev, a] : st.arenas)
        if (!a.expired())
            return set_err(e, "Active CUDA arena remains");
    return delete &st, 0;
}
int exec_cap(void* c, const char* n, SglangCapabilityV1* cap, SglangErrorV1* e) noexcept {
    if (n == nullptr || std::strcmp(n, SGLANG_CUDA_EXECUTION_CAPABILITY) != 0 || cap == nullptr)
        return set_err(e, "Unknown CUDA execution capability");
    return *cap = {&kExecApi, c}, 0;
}
constexpr SglangPluginV1 kPlugin{
    SGLANG_PLUGIN_ABI_V1,
    sizeof(SglangPluginV1),
    "execution-cuda",
    SGLANG_CUDA_EXECUTION_VERSION,
    kCaps,
    1,
    nullptr,
    0,
    exec_start,
    exec_stop,
    exec_cap,
    nullptr,
    nullptr,
};
}
}
extern "C" [[gnu::visibility("default")]] const SglangPluginV1* sglang_plugin_v1() {
    return &sglang::execution::kPlugin;
}
