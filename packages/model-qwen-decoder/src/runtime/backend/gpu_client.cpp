#include "sglang/runtime/backend/cuda_resources.h"
#include "sglang/runtime/backend/device_arena.h"
#include "sglang/sequence_cache_api.h"
#include <cuda_bf16.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <iostream>
#include <limits>
#include <mutex>
#include <new>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
namespace sglang::decoder {
namespace {
constexpr std::size_t kCacheBytes = std::size_t{3} << 30;
constexpr std::size_t kCacheBlocks = 1024;
struct Block {
    void* ptr;
    std::size_t bytes;
    bool cache = false;
};
struct Err {
    cudaError_t s = cudaSuccess;
    const char* op = "";
    bool restore = false;
};
cudaError_t rt(int32_t s) noexcept {
    return static_cast<cudaError_t>(s);
}
void ok(Err e) {
    check(e.s, e.op);
}
bool cap_rej(cudaError_t s) {
    return s == cudaErrorNotSupported || s == cudaErrorMemoryAllocation ||
           s == cudaErrorStreamCaptureUnsupported || s == cudaErrorStreamCaptureInvalidated;
}
void report(cudaError_t s, const char* op) {
    if (s != cudaSuccess)
        std::cerr << "sglang decoder: " << op << ": " << cudaGetErrorString(s) << '\n';
}
template <typename Fn> void arena_call(const char* op, const Fn& fn) {
    SglangErrorV1 e{};
    const auto s = fn(&e);
    if (s == cudaErrorInvalidValue && e.message[0] != '\0')
        throw std::invalid_argument(e.message);
    check(rt(s), e.message[0] != '\0' ? e.message : op);
}
SglangGpuArenaStatsV2 arena_stats(const SglangGpuArenaV2& api, SglangGpuArenaHandleV2* o) {
    SglangGpuArenaStatsV2 st{};
    arena_call("Arena stats", [&](SglangErrorV1* e) { return api.stats(o, &st, e); });
    return st;
}
void finish_retired(Err e) {
    if (e.s == cudaSuccess)
        return;
    if (e.restore || CudaError::terminal(e.s))
        check(e.s, e.op);
    const auto p = cudaGetLastError();
    report(e.s, e.op);
    if (CudaError::terminal(p))
        check(p, "Retirement CUDA error");
    if (p != e.s)
        report(p, "Retirement CUDA error");
}
int cur_device() {
    int prev = 0;
    return check(cudaGetDevice(&prev), "Get CUDA device"), prev;
}
struct ArenaRegistry {
    std::mutex mutex;
    std::unordered_map<int, std::weak_ptr<DeviceArena>> by_device;
};
ArenaRegistry& arena_registry() {
    static auto& r = *new ArenaRegistry;
    return r;
}
struct CacheMemOwner {
    const SglangGpuArenaV2* api;
    std::shared_ptr<SglangGpuArenaHandleV2> handle;
    int device;
    std::atomic_size_t refs{1};
};
void retain_cm(void* c) noexcept {
    ++static_cast<CacheMemOwner*>(c)->refs;
}
void release_cm(void* c) noexcept {
    if (auto* p = static_cast<CacheMemOwner*>(c); p != nullptr && --p->refs == 0)
        delete p;
}
int set_cm_err(SglangErrorV1* e, const char* m, cudaError_t s) noexcept {
    if (e != nullptr) {
        std::string t(m);
        if (s != cudaSuccess)
            t += ": ", t += cudaGetErrorString(s);
        const auto n = std::min(t.size(), sizeof(e->message) - 1);
        std::memcpy(e->message, t.data(), n), e->message[n] = '\0';
    }
    return static_cast<int>(s);
}
struct LoanAdapter {
    std::mutex coord;
    const SglangGpuArenaV2* api = nullptr;
    std::array<std::shared_ptr<DeviceArena>, SGLANG_SEQUENCE_CACHE_MAX_RANKS> keep;
    std::array<SglangGpuArenaHandleV2*, SGLANG_SEQUENCE_CACHE_MAX_RANKS> handles{};
    std::size_t rank_count = 0;
    void* cache_ctx = nullptr;
    SglangCacheLoanEvictV1 cache_evict = nullptr;
    std::atomic_size_t refs{1};
};
LoanAdapter& la_of(void* c) noexcept {
    return *static_cast<LoanAdapter*>(c);
}
void la_enter(void* c) noexcept {
    la_of(c).coord.lock();
}
void la_leave(void* c) noexcept {
    la_of(c).coord.unlock();
}
void la_evict(void* c, size_t rank, const void* addr, size_t bytes) noexcept {
    const auto& a = la_of(c);
    if (a.cache_evict != nullptr)
        a.cache_evict(a.cache_ctx, rank, addr, bytes);
}
void la_retain(void* c) noexcept {
    ++la_of(c).refs;
}
void la_release(void* c) noexcept {
    auto* a = static_cast<LoanAdapter*>(c);
    if (a == nullptr || --a->refs != 0)
        return;
    int32_t done = 0;
    SglangGpuLoanRequestV2 req{};
    req.op = SGLANG_GPU_LOAN_OP_SET_HOOKS;
    req.complete = &done;
    SglangErrorV1 e{};
    (void)a->api->loan_control(a->handles.data(), a->rank_count, &req, &e);
    delete a;
}
void la_set_reclaimer(void* const c, void* cache, SglangCacheLoanEvictV1 evict) noexcept {
    auto& a = la_of(c);
    a.cache_ctx = cache;
    a.cache_evict = evict;
    if (evict == nullptr) {
        SglangGpuLoanRequestV2 req{};
        req.op = SGLANG_GPU_LOAN_OP_SET_HOOKS;
        SglangErrorV1 e{};
        (void)a.api->loan_control(a.handles.data(), a.rank_count, &req, &e);
    }
}
int la_try_alloc(void* c, const size_t* bytes, void** ptrs, SglangErrorV1* e) noexcept {
    auto& a = la_of(c);
    int32_t ok_flag = 0;
    SglangGpuLoanRequestV2 req{};
    req.op = SGLANG_GPU_LOAN_OP_ALLOC;
    req.sizes = bytes;
    req.pointers = ptrs;
    req.complete = &ok_flag;
    const auto st = a.api->loan_control(a.handles.data(), a.rank_count, &req, e);
    return st == 0 ? static_cast<int>(ok_flag) : -1;
}
void la_rel_loan(void* c, void* const* ptrs) noexcept {
    auto& a = la_of(c);
    SglangGpuLoanRequestV2 req{};
    req.op = SGLANG_GPU_LOAN_OP_RELEASE;
    req.pointers = const_cast<void**>(ptrs);
    SglangErrorV1 e{};
    (void)a.api->loan_control(a.handles.data(), a.rank_count, &req, &e);
}
int la_copy_wait(void* c, const SglangCacheLoanCopyRankV1* cp, int32_t* done,
                 SglangErrorV1* e) noexcept {
    auto& a = la_of(c);
    if (cp == nullptr || done == nullptr)
        return -1;
    std::array<SglangGpuLoanCopyRankV2, SGLANG_SEQUENCE_CACHE_MAX_RANKS> v2{};
    for (std::size_t r = 0; r < a.rank_count; ++r) {
        for (std::size_t p = 0; p < 4; ++p) {
            v2[r].destinations[p] = cp[r].destinations[p];
            v2[r].sources[p] = cp[r].sources[p];
            v2[r].bytes[p] = cp[r].bytes[p];
        }
        v2[r].stream = static_cast<SglangGpuStreamV2>(cp[r].stream);
    }
    SglangGpuLoanRequestV2 req{};
    req.op = SGLANG_GPU_LOAN_OP_COPY_AND_WAIT;
    req.copies = v2.data();
    req.complete = done;
    return a.api->loan_control(a.handles.data(), a.rank_count, &req, e) == 0 ? 0 : -1;
}
void la_quarantine(void* c, void* const* ptrs) noexcept {
    auto& a = la_of(c);
    SglangGpuLoanRequestV2 req{};
    req.op = SGLANG_GPU_LOAN_OP_QUARANTINE;
    req.pointers = const_cast<void**>(ptrs);
    SglangErrorV1 e{};
    (void)a.api->loan_control(a.handles.data(), a.rank_count, &req, &e);
}
}
const SglangGpuRuntimeV2& gpu_runtime_api(const SglangCapabilityV1& b) {
    const auto* a = static_cast<const SglangGpuRuntimeV2*>(b.api);
    if (a == nullptr || a->struct_size < sizeof(*a) || a->arena == nullptr ||
        a->arena->struct_size < sizeof(*a->arena) || a->comm == nullptr ||
        a->comm->struct_size < sizeof(*a->comm) || a->control == nullptr)
        throw std::invalid_argument("GPU runtime provider unavailable");
    return *a;
}
void quiesce_cuda_device(const SglangCapabilityV1& gpu, int dev) {
    const auto& api = gpu_runtime_api(gpu);
    const std::int64_t arg = dev;
    SglangErrorV1 e{};
    const auto s = api.control(gpu.context, nullptr, SGLANG_GPU_CTRL_QUIESCE_DEVICE, &arg, 1,
                               nullptr, nullptr, nullptr, &e);
    check(rt(s), e.message[0] != '\0' ? e.message : "Quiesce CUDA device");
}
void check(cudaError_t s, const char* op) {
    if (s != cudaSuccess)
        throw CudaError(s, op);
}
CudaError::CudaError(cudaError_t s, const char* op)
    : std::runtime_error(std::string(op) + ": " + cudaGetErrorString(s)), status(s) {
}
cudaError_t CudaError::from_driver(CUresult s) noexcept {
    if (s == CUDA_ERROR_INVALID_CONTEXT)
        return cudaErrorIncompatibleDriverContext;
    const auto n = static_cast<int>(s);
    const bool same = n == 0 || (n >= 1 && n <= 4) || n == 214 || n == 400 || n == 700 ||
                      n == 702 || n == 709 || n == 710 || (n >= 714 && n <= 719) || n == 801;
    return same ? static_cast<cudaError_t>(n) : cudaErrorUnknown;
}
bool CudaError::terminal(cudaError_t e) {
    constexpr cudaError_t kErrs[]{
        cudaErrorCudartUnloading,     cudaErrorECCUncorrectable,   cudaErrorIllegalAddress,
        cudaErrorLaunchTimeout,       cudaErrorContextIsDestroyed, cudaErrorAssert,
        cudaErrorHardwareStackError,  cudaErrorIllegalInstruction, cudaErrorMisalignedAddress,
        cudaErrorInvalidAddressSpace, cudaErrorInvalidPc,          cudaErrorLaunchFailure,
    };
    return std::ranges::find(kErrs, e) != std::end(kErrs);
}
DeviceArena::DeviceArena(const SglangCapabilityV1& gpu, const SglangGpuArenaV2& api, int dev,
                         SglangGpuArenaHandleV2* o)
    : gpu_(gpu), api_(api), device_(dev),
      owner_(o, [&api](SglangGpuArenaHandleV2* h) noexcept { api.close(h); }) {
}
DeviceArena::~DeviceArena() = default;
std::shared_ptr<DeviceArena> DeviceArena::start(const SglangCapabilityV1& gpu, int dev,
                                                double util) {
    const auto& api = *gpu_runtime_api(gpu).arena;
    SglangGpuArenaHandleV2* h = nullptr;
    arena_call("Start arena", [&](SglangErrorV1* e) {
        return api.open(gpu.context, dev, util, SGLANG_GPU_ARENA_OPEN_START, &h, e);
    });
    auto& reg = arena_registry();
    const std::scoped_lock l(reg.mutex);
    if (auto existing = reg.by_device[dev].lock();
        existing && existing->gpu_.api == gpu.api && existing->gpu_.context == gpu.context) {
        api.close(h);
        return existing;
    }
    std::shared_ptr<DeviceArena> created(new DeviceArena(gpu, api, dev, h));
    reg.by_device[dev] = created;
    return created;
}
std::shared_ptr<DeviceArena> DeviceArena::current(int dev) {
    auto& reg = arena_registry();
    const std::scoped_lock l(reg.mutex);
    const auto it = reg.by_device.find(dev);
    if (auto st = it != reg.by_device.end() ? it->second.lock() : nullptr)
        return st;
    throw std::logic_error("No startup arena");
}
bool DeviceArena::active(int dev) {
    auto& reg = arena_registry();
    const std::scoped_lock l(reg.mutex);
    const auto it = reg.by_device.find(dev);
    return it != reg.by_device.end() && !it->second.expired();
}
bool DeviceArena::checkpoint_loan_memory(std::span<const std::shared_ptr<DeviceArena>> arenas,
                                         SglangCacheLoanMemoryV1& mem) {
    mem = {};
    if (arenas.empty() || arenas.size() > SGLANG_SEQUENCE_CACHE_MAX_RANKS)
        return false;
    const auto& api = arenas[0]->api_;
    auto adapter = std::make_unique<LoanAdapter>();
    adapter->api = &api;
    adapter->rank_count = arenas.size();
    for (std::size_t i = 0; i < arenas.size(); ++i) {
        if (!arenas[i] || &arenas[i]->api_ != &api)
            return false;
        adapter->keep[i] = arenas[i];
        adapter->handles[i] = arenas[i]->owner_.get();
    }
    SglangGpuLoanRequestV2 req{};
    req.op = SGLANG_GPU_LOAN_OP_SET_HOOKS;
    req.hooks = {adapter.get(), la_enter, la_leave, la_evict};
    bool ok_loan = false;
    arena_call("Loan memory", [&](SglangErrorV1* e) {
        const auto s = api.loan_control(adapter->handles.data(), adapter->rank_count, &req, e);
        return ok_loan = s == 0, s == cudaErrorNotSupported ? 0 : s;
    });
    if (!ok_loan)
        return false;
    auto* raw = adapter.release();
    mem = {
        sizeof(mem),      {raw, la_retain, la_release},
        la_enter,         la_leave,
        la_set_reclaimer, la_try_alloc,
        la_rel_loan,      la_copy_wait,
        la_quarantine,    {},
        arenas.size(),
    };
    for (std::size_t i = 0; i < arenas.size(); ++i)
        mem.storage_owners[i] = arenas[i]->identity();
    return true;
}
std::size_t DeviceArena::startup_remaining_bytes() const {
    return arena_stats(api_, owner_.get()).startup_remaining;
}
bool DeviceArena::committed() const {
    return arena_stats(api_, owner_.get()).committed != 0;
}
void DeviceArena::commit(std::size_t n) {
    arena_call("Commit arena", [&](SglangErrorV1* e) {
        return api_.budget_op(owner_.get(), SGLANG_GPU_ARENA_BUDGET_COMMIT, static_cast<int64_t>(n),
                              e);
    });
}
void DeviceArena::enable_peer_access(int r) {
    arena_call("Enable peer",
               [&](SglangErrorV1* e) { return api_.peer(owner_.get(), r, 0, nullptr, e); });
}
bool DeviceArena::allows_peer_access(int r) const {
    int32_t allowed = 0;
    SglangErrorV1 e{};
    return api_.peer(owner_.get(), r, 1, &allowed, &e) == 0 && allowed != 0;
}
void* DeviceArena::allocate(std::size_t n) {
    void* p = nullptr;
    arena_call("Alloc", [&](SglangErrorV1* e) {
        return api_.allocate(owner_.get(), n, SGLANG_GPU_ALLOC_GENERAL, &p, e);
    });
    return p;
}
void* DeviceArena::allocate_cache(std::size_t n) {
    void* p = nullptr;
    arena_call("Cache", [&](SglangErrorV1* e) {
        return api_.allocate(owner_.get(), n, SGLANG_GPU_ALLOC_CACHE, &p, e);
    });
    return p;
}
void DeviceArena::release(void* p) noexcept {
    (void)api_.release(owner_.get(), p, nullptr);
}
cudaError_t DeviceArena::release_after(void* p, cudaStream_t s) noexcept {
    return rt(api_.release(owner_.get(), p, s));
}
void DeviceArena::quarantine() noexcept {
    SglangErrorV1 e{};
    (void)api_.reclaim(owner_.get(), SGLANG_GPU_RECLAIM_QUARANTINE, &e);
}
void DeviceArena::reclaim() {
    arena_call("Reclaim arena", [&](SglangErrorV1* e) {
        return api_.reclaim(owner_.get(), SGLANG_GPU_RECLAIM_NORMAL, e);
    });
}
std::size_t DeviceArena::capacity() const {
    return arena_stats(api_, owner_.get()).capacity;
}
std::size_t DeviceArena::budget_bytes() const {
    return arena_stats(api_, owner_.get()).budget;
}
std::size_t DeviceArena::available_bytes() {
    return arena_stats(api_, owner_.get()).available;
}
std::size_t DeviceArena::cache_capacity() const {
    return arena_stats(api_, owner_.get()).cache_capacity;
}
std::size_t DeviceArena::cache_available_bytes() {
    return arena_stats(api_, owner_.get()).cache_available;
}
SglangCacheMemoryV1 DeviceArena::cache_memory() const {
    auto* own = new CacheMemOwner{&api_, owner_, device_};
    SglangCacheMemoryV1 m{};
    m.owner = {own, retain_cm, release_cm};
    m.available = [](void* c, uint64_t* b, SglangErrorV1* e) noexcept -> int {
        const auto& o = *static_cast<CacheMemOwner*>(c);
        SglangGpuArenaStatsV2 st{};
        const auto s = o.api->stats(o.handle.get(), &st, e);
        if (s == 0 && b != nullptr)
            *b = st.cache_available;
        return static_cast<int>(s);
    };
    m.allocate = [](void* c, size_t b, void** p, SglangErrorV1* e) noexcept -> int {
        const auto& o = *static_cast<CacheMemOwner*>(c);
        return static_cast<int>(o.api->allocate(o.handle.get(), b, SGLANG_GPU_ALLOC_CACHE, p, e));
    };
    m.deallocate = [](void* const c, void* p) noexcept {
        const auto& o = *static_cast<CacheMemOwner*>(c);
        (void)o.api->release(o.handle.get(), p, nullptr);
    };
    m.quarantine = [](void* c) noexcept {
        const auto& o = *static_cast<CacheMemOwner*>(c);
        SglangErrorV1 e{};
        (void)o.api->reclaim(o.handle.get(), SGLANG_GPU_RECLAIM_QUARANTINE, &e);
    };
    m.copy = [](void* const c, void* to, size_t tp, const void* fr, const size_t fp, size_t w,
                const size_t h, void* s, SglangErrorV1* e) noexcept -> int {
        const auto& o = *static_cast<CacheMemOwner*>(c);
        int prev = -1;
        auto rc = cudaGetDevice(&prev);
        if (rc == cudaSuccess && prev != o.device)
            rc = cudaSetDevice(o.device);
        else
            prev = -1;
        if (rc == cudaSuccess)
            rc = cudaMemcpy2DAsync(to, tp, fr, fp, w, h, cudaMemcpyDeviceToDevice,
                                   static_cast<cudaStream_t>(s));
        if (prev >= 0)
            (void)cudaSetDevice(prev);
        return rc == cudaSuccess ? 0 : set_cm_err(e, "Copy cache", rc);
    };
    return m;
}
std::uint64_t DeviceArena::identity() const {
    return arena_stats(api_, owner_.get()).storage_owner;
}
struct Allocations::State {
    struct Graph {
        cudaGraph_t cap = nullptr;
        cudaGraphExec_t exec = nullptr;
        bool disabled = false;
    };
    struct ReplayArgs {
        int idx;
        int w;
        bool v;
        const Fn* prep;
        const Fn* cap;
        const Pred* bind;
    };
    static auto& deferred() {
        static auto& q = *new std::pair<std::mutex, std::vector<std::unique_ptr<State>>>;
        return q;
    }
    static void reclaim(std::span<const int> devs, bool fence = false) {
        auto& [m, list] = deferred();
        for (;;) {
            std::shared_ptr<const void> drained;
            std::unique_ptr<State> done;
            Err err;
            {
                const std::scoped_lock l(m);
                const auto it = std::ranges::find_if(list, [&](const auto& p) {
                    return !p->quarantined && std::ranges::find(devs, p->device) != devs.end();
                });
                if (it == list.end())
                    return;
                err = (*it)->release(&drained, fence);
                if (!(*it)->owns_cuda())
                    done = std::move(*it), *it = std::move(list.back()), list.pop_back();
            }
            drained.reset(), ok(err);
        }
    }
    static void retain(std::unique_ptr<State> e) {
        const std::scoped_lock l(deferred().first);
        deferred().second.push_back(std::move(e));
    }
    explicit State(int dev, RequestBlockCache* c = nullptr, bool retired = false,
                   const StreamStorage* stor = nullptr)
        : device(dev), cache(c), arena(DeviceArena::current(dev)), storage(stor) {
        if (cache != nullptr && cache->state_->device != dev)
            throw std::invalid_argument("Decoder request cache device mismatch");
        if (!retired)
            reclaim(std::span{&dev, 1});
        if (storage != nullptr)
            storage_buf = ::operator new(storage->size), storage->construct(storage_buf);
    }
    ~State() {
        if (storage != nullptr)
            storage->destroy(storage_buf), ::operator delete(storage_buf);
    }
    State(const State&) = delete;
    State& operator=(const State&) = delete;
    State(State&&) = delete;
    State& operator=(State&&) = delete;
    bool owns_cuda() const {
        return stream != nullptr || pinned != nullptr || !blocks.empty();
    }
    Err fail(Err e) {
        if (CudaError::terminal(e.s))
            terminal = e, failed_fence = false;
        return e;
    }
    template <typename H, typename D> Err drop_h(H& h, D fn, const char* op) {
        if (h == nullptr)
            return {};
        if (const auto s = fn(h); s != cudaSuccess)
            return fail(uncertain = {s, op});
        return h = nullptr, Err{};
    }
    Err drop_graph(Graph& g) {
        const auto e = drop_h(g.exec, cudaGraphExecDestroy, "Destroy graph exec");
        return e.s != cudaSuccess ? e : drop_h(g.cap, cudaGraphDestroy, "Destroy capture graph");
    }
    Err capture(Graph& g, const Fn& fn) const {
        if (const auto s = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
            s != cudaSuccess)
            return {s, "Begin graph capture"};
        cudaError_t enq = cudaSuccess;
        try {
            fn();
        } catch (const CudaError& e) {
            if (enq = e.status; !cap_rej(enq)) {
                report(cudaStreamEndCapture(stream, &g.cap), "End graph capture");
                throw;
            }
        } catch (...) {
            report(cudaStreamEndCapture(stream, &g.cap), "End graph capture");
            throw;
        }
        const auto s = cudaStreamEndCapture(stream, &g.cap);
        return s != cudaSuccess ? Err{s, "End graph capture"} : Err{enq, "Record graph"};
    }
    bool decline(Graph& g, int w, bool v, Err rej) {
        if (const auto prev = cudaGetLastError(); prev != rej.s && !cap_rej(prev))
            check(prev, "Check CUDA error before eager fallback");
        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        check(cudaStreamIsCapturing(stream, &st), "Check capture ended");
        if (st != cudaStreamCaptureStatusNone)
            ok(rej);
        check(cudaStreamSynchronize(stream), "Drain stream for fallback");
        ok(drop_graph(g)), g.disabled = true, verify_incomplete = v ? false : verify_incomplete;
        std::cerr << "sglang decoder: " << rej.op << " at width " << w << ": "
                  << cudaGetErrorString(rej.s) << ", using eager "
                  << (v ? "target verification" : "batch decode") << '\n';
        return false;
    }
    bool build_slot(Graph& g, const ReplayArgs& r) {
        check(cudaGetLastError(), "Check CUDA error before graph capture");
        try {
            (*r.prep)();
        } catch (const CudaError& e) {
            if (e.status == cudaErrorMemoryAllocation)
                return decline(g, r.w, r.v, {e.status, "Allocate graph scratch"});
            throw;
        }
        if (r.v) {
            if (!(*r.bind)())
                return false;
            verify_incomplete = true;
        }
        if (const auto rec = capture(g, *r.cap); rec.s != cudaSuccess)
            return cap_rej(rec.s) ? decline(g, r.w, r.v, rec) : (ok(rec), false);
        const auto s = cudaGraphInstantiate(&g.exec, g.cap, 0);
        if (cap_rej(s) || s == cudaErrorInvalidValue)
            return decline(g, r.w, r.v, {s, "Instantiate graph"});
        check(s, "Instantiate graph");
        ok(drop_h(g.cap, cudaGraphDestroy, "Destroy capture graph"));
        return verify_incomplete = r.v ? false : verify_incomplete, true;
    }
    bool replay(const ReplayArgs& r) {
        if (r.idx < 0 || r.idx >= static_cast<int>(slots.size()) || slots[r.idx].disabled)
            return false;
        auto& g = slots[r.idx];
        const bool needs_capture = g.exec == nullptr;
        if (needs_capture && !build_slot(g, r))
            return false;
        if ((!needs_capture || !r.v) && !(*r.bind)())
            return false;
        check(cudaGetLastError(), "Check CUDA error before batch graph launch");
        const auto s = cudaGraphLaunch(g.exec, stream);
        if (r.v && s != cudaSuccess)
            verify_incomplete = true;
        else if (s == cudaErrorInvalidValue || s == cudaErrorInvalidResourceHandle ||
                 s == cudaErrorNotSupported)
            return decline(g, r.w, false, {s, "Launch batch graph"});
        return check(s, r.v ? "Launch verification graph" : "Launch batch graph"), true;
    }
    Err close_stream(std::shared_ptr<const void>* drained, bool fence) {
        if ((terminal.s != cudaSuccess && (!fence || !failed_fence)) ||
            uncertain.s != cudaSuccess || stream == nullptr)
            return terminal.s != cudaSuccess ? terminal : uncertain;
        if (!fence)
            if (const auto s = cudaStreamSynchronize(stream); s != cudaSuccess)
                return failed_fence =
                           fail({s, "Sync stream"}).s != cudaSuccess && terminal.s != cudaSuccess,
                       Err{s, "Sync stream"};
        if (failed_fence)
            failed_fence = false, terminal = {};
        if (const auto e = drop_graph(graph); e.s != cudaSuccess)
            return e;
        for (auto& g : slots)
            if (const auto e = drop_graph(g); e.s != cudaSuccess)
                return e;
        if (storage != nullptr)
            storage->reset(storage_buf);
        drained != nullptr ? void(*drained = std::move(owners)) : owners.reset();
        if (const auto s = cudaStreamDestroy(stream); s != cudaSuccess)
            return fail(uncertain = {s, "Destroy decoder stream"});
        return stream = nullptr, Err{};
    }
    void quarantine_cache() {
        if (storage != nullptr)
            storage->reset(storage_buf);
        cache->quarantined_bytes_ += bytes, quarantined = true, arena->quarantine(),
                                            cache->state_->arena->quarantine(), cache = nullptr;
    }
    void release_mem(Err& err) {
        if (pinned != nullptr) {
            if (const auto s = cudaFreeHost(pinned); s != cudaSuccess)
                fail({s, release_pinned_op}),
                    err = err.s == cudaSuccess ? Err{s, release_pinned_op} : err;
            else
                pinned = nullptr;
        }
        for (; terminal.s == cudaSuccess && !blocks.empty(); blocks.pop_back())
            arena->release(blocks.back().ptr), bytes -= blocks.back().bytes;
    }
    Err release(std::shared_ptr<const void>* drained = nullptr, bool fence = false) {
        if ((terminal.s != cudaSuccess && (!fence || !failed_fence)) || !owns_cuda())
            return terminal;
        int prev = 0;
        if (const auto s = cudaGetDevice(&prev); s != cudaSuccess)
            return fail({s, "Get CUDA device"});
        if (prev != device)
            if (const auto s = cudaSetDevice(device); s != cudaSuccess)
                return fail({s, "Select CUDA device"});
        auto err = close_stream(drained, fence);
        if (terminal.s == cudaSuccess && (stream == nullptr || uncertain.s != cudaSuccess))
            release_mem(err);
        if (prev != device)
            if (const auto s = cudaSetDevice(prev); s != cudaSuccess)
                return report(err.s, err.op), fail({s, "Restore CUDA device", true});
        if (terminal.s != cudaSuccess)
            return terminal;
        return uncertain.s != cudaSuccess ? uncertain : err;
    }
    void* alloc(std::size_t count, std::size_t elem, bool c) {
        if (count > std::numeric_limits<std::size_t>::max() / elem)
            throw std::overflow_error("CUDA allocation size overflow");
        const auto n = count * elem;
        blocks.reserve(blocks.size() + 1);
        void* ptr = nullptr;
        try {
            if (cache != nullptr && cache->reusable_)
                for (auto& b : cache->state_->blocks)
                    if (b.bytes == n && b.cache == c) {
                        ptr = b.ptr, b = cache->state_->blocks.back();
                        cache->state_->blocks.pop_back(), cache->state_->bytes -= n;
                        break;
                    }
            if (ptr == nullptr)
                try {
                    ptr = c ? arena->allocate_cache(n) : arena->allocate(n);
                } catch (const CudaError& e) {
                    if (e.status != cudaErrorMemoryAllocation || cache == nullptr ||
                        cache->bytes() == 0)
                        throw;
                    cache->clear(), ptr = c ? arena->allocate_cache(n) : arena->allocate(n);
                }
            return blocks.push_back({ptr, n, c}), bytes += n, ptr;
        } catch (...) {
            if (ptr != nullptr)
                arena->release(ptr);
            throw;
        }
    }
    int device;
    RequestBlockCache* cache;
    std::shared_ptr<DeviceArena> arena;
    cudaStream_t stream = nullptr;
    Graph graph;
    std::array<Graph, batch_graph_slots + verification_graph_slots> slots{};
    bool verify_incomplete = false;
    bool failed_fence = false;
    bool quarantined = false;
    std::vector<Block> blocks;
    std::size_t bytes = 0;
    Err uncertain;
    Err terminal;
    const StreamStorage* storage;
    void* storage_buf = nullptr;
    void* pinned = nullptr;
    const char* release_pinned_op = nullptr;
    std::shared_ptr<const void> owners;
};
std::size_t available_device_bytes() {
    return DeviceArena::current(cur_device())->available_bytes();
}
DeviceScope::DeviceScope(int dev) : previous_(cur_device()), changed_(dev != previous_) {
    if (changed_)
        check(cudaSetDevice(dev), "Select CUDA device");
}
DeviceScope::~DeviceScope() {
    if (changed_)
        report(cudaSetDevice(previous_), "Restore CUDA device");
}
void DeviceScope::restore() {
    if (changed_)
        changed_ = false, check(cudaSetDevice(previous_), "Restore CUDA device");
}
RequestBlockCache::RequestBlockCache(int dev, bool resident)
    : state_(std::make_unique<Allocations::State>(dev, nullptr, true)), reusable_(resident) {
}
RequestBlockCache::~RequestBlockCache() {
    try {
        clear();
    } catch (const CudaError& e) {
        report(e.status, "Release cached decoder buffers");
    } catch (...) {
        report(cudaErrorUnknown, "Release cached decoder buffers");
    }
    if (state_->owns_cuda())
        state_->quarantined = true, Allocations::State::retain(std::move(state_));
}
std::size_t RequestBlockCache::bytes() const {
    return state_->bytes;
}
std::size_t RequestBlockCache::unavailable_bytes() const {
    return state_->bytes + quarantined_bytes_;
}
std::size_t RequestBlockCache::pending_bytes() const {
    return static_cast<void>(state_), 0;
}
std::size_t RequestBlockCache::failed_release_bytes() const {
    return quarantined_bytes_;
}
void RequestBlockCache::check_releases() const {
    ok(state_->terminal);
}
void RequestBlockCache::clear() {
    finish_retired(state_->release());
}
Allocations::Allocations(int dev, RequestBlockCache* cache)
    : state_(std::make_unique<State>(dev, cache)) {
}
Allocations::Allocations(int dev, RequestBlockCache* cache, const StreamStorage& s)
    : state_(std::make_unique<State>(dev, cache, false, &s)) {
}
Allocations::~Allocations() {
    if (!state_->quarantined) {
        const auto err = state_->release();
        if (err.s != cudaSuccess && state_->cache != nullptr && state_->stream == nullptr &&
            state_->owns_cuda())
            state_->quarantine_cache();
        report(err.s, err.op);
    }
    if (state_->owns_cuda())
        State::retain(std::move(state_));
}
std::size_t Allocations::bytes() const {
    return state_->bytes;
}
cudaStream_t Allocations::stream() const {
    return state_->stream;
}
void* Allocations::stream_storage() noexcept {
    return state_->storage_buf;
}
cudaGraphExec_t Allocations::graph() const {
    return state_->graph.exec;
}
void* Allocations::prepare_pinned_readback(std::size_t n, const PinnedReadbackOperations& ops) {
    if (state_->pinned == nullptr) {
        const DeviceScope s(state_->device);
        check(cudaHostAlloc(&state_->pinned, n, cudaHostAllocDefault), ops.allocate);
        state_->release_pinned_op = ops.release;
    }
    return state_->pinned;
}
void Allocations::capture_graph(const Fn& enqueue) {
    discard_graph();
    auto& st = *state_;
    ok(st.capture(st.graph, enqueue));
    check(cudaGraphInstantiate(&st.graph.exec, st.graph.cap, 0), "Instantiate decode graph");
    ok(st.drop_h(st.graph.cap, cudaGraphDestroy, "Destroy capture graph"));
}
void Allocations::launch_graph(cudaStream_t s) const {
    check(cudaGraphLaunch(state_->graph.exec, s), "Launch decode graph");
}
void Allocations::discard_graph() {
    ok(state_->drop_graph(state_->graph));
}
bool Allocations::replay_batch_graph(int w, const Fn& prep, const Fn& cap, const Pred& bind,
                                     int slot) {
    return state_->replay({slot < 0 ? w - 1 : slot, w, false, &prep, &cap, &bind});
}
void Allocations::reset_batch_graph(int slot) {
    if (slot >= 0 && slot < static_cast<int>(state_->slots.size()))
        ok(state_->drop_graph(state_->slots[slot])), state_->slots[slot].disabled = false;
}
bool Allocations::replay_verification_graph(int slot, int rows, const Fn& prep, const Fn& cap,
                                            const Pred& bind) {
    return state_->replay({batch_graph_slots + slot, rows, true, &prep, &cap, &bind});
}
void Allocations::reset_verification_graph(int slot) {
    reset_batch_graph(batch_graph_slots + slot);
}
bool Allocations::verification_graph_failed() const {
    return state_->verify_incomplete || state_->uncertain.s != cudaSuccess;
}
void Allocations::reclaim_deferred() {
    State::reclaim(std::span{&state_->device, 1});
}
void reclaim_deferred_after_quiesce(std::span<const int> devs) {
    Allocations::State::reclaim(devs, true);
}
void Allocations::open_stream(std::shared_ptr<const void> owners, unsigned int flags) {
    auto& st = *state_;
    if (st.stream != nullptr)
        return;
    const DeviceScope s(st.device);
    check(cudaStreamCreateWithFlags(&st.stream, flags), "Create decoder CUDA stream");
    st.owners = std::move(owners);
}
void Allocations::retain_stream_owner(std::shared_ptr<const void> owner) {
    state_->owners = std::move(owner);
}
void Allocations::close_stream() {
    ok(state_->close_stream(nullptr, false));
}
void Allocations::close_stream_after_quiesce() {
    ok(state_->close_stream(nullptr, true));
}
void Allocations::close() {
    ok(state_->release());
}
void Allocations::recycle_after_completion() {
    auto& st = *state_;
    if (st.cache == nullptr || st.stream != nullptr) {
        close();
        return;
    }
    if (st.uncertain.s == cudaSuccess && st.terminal.s == cudaSuccess) {
        auto& dst = *st.cache->state_;
        for (; !st.blocks.empty(); st.blocks.pop_back()) {
            const auto b = st.blocks.back();
            if (st.cache->reusable_ && dst.blocks.size() < kCacheBlocks &&
                b.bytes <= kCacheBytes - dst.bytes)
                dst.blocks.push_back(b), dst.bytes += b.bytes;
            else
                st.arena->release(b.ptr);
            st.bytes -= b.bytes;
        }
    }
    const auto err = st.release();
    if (err.s != cudaSuccess && st.owns_cuda())
        st.quarantine_cache();
    finish_retired(err);
}
void Allocations::free_block(void* ptr, std::size_t n) {
    auto& st = *state_;
    const auto it = std::ranges::find_if(st.blocks, [ptr](const auto& b) { return b.ptr == ptr; });
    if (it == st.blocks.end() || it->bytes != n)
        throw std::invalid_argument("Unknown CUDA allocation release");
    st.arena->release(ptr), st.bytes -= it->bytes, *it = st.blocks.back(), st.blocks.pop_back();
}
void copy_cuda_async(void* dst, const void* src, std::size_t n, cudaMemcpyKind k, cudaStream_t s,
                     const char* op) {
    check(cudaMemcpyAsync(dst, src, n, k, s), op);
}
void zero_cuda_async(void* dst, std::size_t n, cudaStream_t s, const char* op) {
    check(cudaMemsetAsync(dst, 0, n, s), op);
}
void synchronize_cuda(cudaStream_t s, const char* op) {
    check(cudaStreamSynchronize(s), op);
}
void* Allocations::allocate_elements(std::size_t count, std::size_t elem) {
    return state_->alloc(count, elem, false);
}
template <typename T> T* Allocations::allocate(std::size_t count) {
    return static_cast<T*>(allocate_elements(count, sizeof(T)));
}
template __nv_bfloat16* Allocations::allocate<__nv_bfloat16>(std::size_t);
template float* Allocations::allocate<float>(std::size_t);
template int* Allocations::allocate<int>(std::size_t);
template std::uint8_t* Allocations::allocate<std::uint8_t>(std::size_t);
template std::uint32_t* Allocations::allocate<std::uint32_t>(std::size_t);
template std::byte* Allocations::allocate<std::byte>(std::size_t);
template <typename T> T* Allocations::allocate_cache(std::size_t count) {
    return static_cast<T*>(state_->alloc(count, sizeof(T), true));
}
template __nv_bfloat16* Allocations::allocate_cache<__nv_bfloat16>(std::size_t);
template float* Allocations::allocate_cache<float>(std::size_t);
template std::uint8_t* Allocations::allocate_cache<std::uint8_t>(std::size_t);
template std::byte* Allocations::allocate_cache<std::byte>(std::size_t);
}
