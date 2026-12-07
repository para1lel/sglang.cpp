#include "sglang/execution/cuda_api.h"
#include "sglang/parallel/api.h"
#include "sglang/parallel/dep_api.h"
#include "sglang/parallel/detail/runtime.h"
#include "sglang/service_control.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
using namespace sglang::decoder::parallel;
constexpr bool kNcclGraphs = NCCL_VERSION_CODE >= NCCL_VERSION(2, 23, 0);
enum class ArMode { nccl, one, two };
void req(bool ok, const char* msg) {
    if (!ok)
        throw std::invalid_argument(msg);
}
}

struct SglangParallelGroupV1 {
    std::mutex mutex;
    bool retiring = false, failed = false;
    std::vector<int> devices;
    std::vector<ncclComm_t> comms;
    std::vector<SglangParallelRankCountersV1> counters;
    std::unique_ptr<MnnvlAllReduce> mnnvl;
    SglangParallelGroupV1(const int* devs, std::size_t n, const SglangCapabilityV1& execution,
                          const std::size_t* limits) {
        req(devs != nullptr && (n == 1 || n == kRanks), "TP requires 1 or 2 devices.");
        devices = validate_devices(devs, n, "Tensor parallel"), counters.resize(n);
        if (n <= 1)
            return;
        comms.assign(n, nullptr);
        const CallerDevice scope;
        if (const auto s = ncclCommInitAll(comms.data(), static_cast<int>(n), devices.data());
            s != ncclSuccess)
            comms.clear(), check_nccl(s, "Init NCCL comms");
        const char* v = std::getenv("SGLANG_TP_ENABLE_MNNVL");
        if (v == nullptr || *v == '\0' ||
            (std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0))
            if (auto m = std::make_unique<MnnvlAllReduce>(devices);
                m->initialize(execution, limits))
                mnnvl = std::move(m);
    }
    ~SglangParallelGroupV1() {
        close();
    }
    SglangParallelGroupV1(const SglangParallelGroupV1&) = delete;
    SglangParallelGroupV1& operator=(const SglangParallelGroupV1&) = delete;
    SglangParallelGroupV1(SglangParallelGroupV1&&) = delete;
    SglangParallelGroupV1& operator=(SglangParallelGroupV1&&) = delete;
    void quiesce() const {
        if (failed)
            return;
        const CallerDevice scope;
        for (const int dev : devices)
            select_device(dev, "Select TP rank"),
                check(cudaDeviceSynchronize(), "Synchronize TP rank");
    }
    void close() noexcept {
        mnnvl.reset();
        if (const std::size_t n = comms.size(); n != 0)
            destroy_comms(devices.data(), comms.data(), n, failed, true), comms.clear();
    }
};

namespace {
struct Provider {
    SglangCapabilityV1 execution{}, service{};
    std::uint64_t reg = 0;
    std::mutex mutex;
    bool stopping = false;
    std::vector<std::unique_ptr<SglangParallelGroupV1>> groups;
    std::vector<std::unique_ptr<SglangDepGroupV1>> dep_groups;
};
template <typename F> void nccl_group(SglangParallelGroupV1& g, const char* op, const F& body) {
    if (g.failed)
        throw std::runtime_error("Parallel rank group failed earlier.");
    const CallerDevice scope;
    bool in = false;
    try {
        check_nccl(ncclGroupStart(), "Start NCCL group"), in = true;
        for (std::size_t r = 0; r < g.devices.size(); ++r)
            select_device(g.devices[r], op), body(r);
        in = false, check_nccl(ncclGroupEnd(), "End NCCL group");
    } catch (...) {
        if (in)
            (void)ncclGroupEnd();
        g.failed = true;
        throw;
    }
}
void check_streams(const SglangParallelGroupV1& g, const cudaStream_t* s) {
    if (s == nullptr)
        throw std::invalid_argument("Stream list is null.");
    for (std::size_t r = 0; r < g.devices.size(); ++r) {
        int dev = -1;
        req(s[r] != nullptr, "Rank stream is null.");
        check(cudaStreamGetDevice(s[r], &dev), "Query stream device");
        req(dev == g.devices[r], "Stream belongs to another CUDA device.");
    }
}
void record_ar(SglangParallelGroupV1& g, std::size_t n, ArMode mode, std::uint64_t calls = 1) {
    const auto bytes = n * kElementSize * calls;
    for (auto& c : g.counters) {
        c.ar_calls_total += calls, c.ar_bytes_payload_total += bytes,
            c.ar_bytes_aggregated_total += bytes;
        if (mode == ArMode::nccl)
            c.ar_nccl_total += calls;
        else
            (mode == ArMode::one ? c.ar_mnnvl_oneshot_total : c.ar_mnnvl_twoshot_total) += calls;
    }
}
int try_mnnvl_ar(SglangParallelGroupV1& g, const SglangParallelOpV1& op, bool live) {
    if (!g.mnnvl || g.mnnvl->failed || op.count % kTokenDim != 0)
        return -1;
    const bool os = op.count <= g.mnnvl->max_elements;
    const bool ts = !os && g.mnnvl->supports_twoshot(op.count);
    if (!os && !ts)
        return -1;
    g.mnnvl->allreduce_bf16(op.buffers, op.streams, op.count, ts);
    if (op.capture != nullptr && op.capture->record != nullptr)
        op.capture->record(op.capture->context, ts ? 1 : 0);
    if (live)
        record_ar(g, op.count, ts ? ArMode::two : ArMode::one);
    return ts ? SGLANG_PARALLEL_MNNVL_TWOSHOT : SGLANG_PARALLEL_MNNVL_ONESHOT;
}
std::int32_t run_ar(SglangParallelGroupV1& g, const SglangParallelOpV1& op, bool sync) {
    if (g.devices.size() <= 1 || op.count == 0)
        return SGLANG_PARALLEL_NCCL;
    req(op.buffers != nullptr, "Allreduce buffers are null."), check_streams(g, op.streams);
    const bool live = op.capture == nullptr || op.capture->rows == 0;
    if (!sync)
        if (const int r = try_mnnvl_ar(g, op, live); r >= 0)
            return r;
    nccl_group(g, "Select TP rank for NCCL allreduce", [&](std::size_t r) {
        req(op.buffers[r] != nullptr, "Allreduce buffer is null.");
        check_nccl(ncclAllReduce(op.buffers[r], op.buffers[r], op.count, ncclBfloat16, ncclSum,
                                 g.comms[r], op.streams[r]),
                   "Enqueue NCCL allreduce");
    });
    if (sync) {
        const CallerDevice scope;
        for (std::size_t r = 0; r < g.devices.size(); ++r)
            select_device(g.devices[r], "Select TP rank"),
                check(cudaStreamSynchronize(op.streams[r]), "Sync NCCL warmup");
    } else if (live) {
        record_ar(g, op.count, ArMode::nccl);
    }
    return SGLANG_PARALLEL_NCCL;
}
std::int32_t graph_flags(const SglangParallelGroupV1& g, std::size_t n) noexcept {
    unsigned f = (g.devices.size() <= 1 || kNcclGraphs) ? SGLANG_PARALLEL_GRAPH : 0U;
    if (!g.failed && g.mnnvl && !g.mnnvl->failed) {
        f |= SGLANG_PARALLEL_FUSED_GRAPH;
        f |= (n != 0 && n % kTokenDim == 0 && n <= g.mnnvl->max_elements) ? SGLANG_PARALLEL_ONESHOT
                                                                          : 0U;
        f |= g.mnnvl->supports_twoshot(n) ? SGLANG_PARALLEL_TWOSHOT : 0U;
    }
    return static_cast<std::int32_t>(f);
}
std::int32_t run_rms(SglangParallelGroupV1& g, const SglangParallelOpV1& op) {
    if (g.devices.size() != kRanks || !g.mnnvl || g.mnnvl->failed || op.buffers == nullptr ||
        op.streams == nullptr || op.rows == nullptr || op.gains == nullptr ||
        !g.mnnvl->try_rms_quantize(op.buffers, op.streams, op.rows, op.gains,
                                   static_cast<int>(op.count)))
        return 0;
    if (op.capture != nullptr && op.capture->record != nullptr)
        op.capture->record(op.capture->context, 0);
    if (op.capture == nullptr || op.capture->rows == 0)
        record_ar(g, op.count * kTokenDim, ArMode::one);
    return 1;
}
std::int32_t exec_op(SglangParallelGroupV1& g, const SglangParallelOpV1& op) {
    switch (op.kind) {
    case SGLANG_PAR_OP_QUIESCE:
        return g.quiesce(), 0;
    case SGLANG_PAR_OP_WARM_NCCL:
    case SGLANG_PAR_OP_ALLREDUCE:
        return run_ar(g, op, op.kind == SGLANG_PAR_OP_WARM_NCCL);
    case SGLANG_PAR_OP_ALLGATHER:
        if (g.devices.size() <= 1 || op.count == 0)
            return 0;
        req(op.inputs != nullptr && op.buffers != nullptr, "Allgather buffers are null.");
        check_streams(g, op.streams);
        nccl_group(g, "Select TP rank for NCCL allgather", [&](std::size_t r) {
            req(op.inputs[r] != nullptr && op.buffers[r] != nullptr, "Allgather buffer is null.");
            check_nccl(ncclAllGather(op.inputs[r], op.buffers[r], op.count, ncclBfloat16,
                                     g.comms[r], op.streams[r]),
                       "Enqueue NCCL allgather");
        });
        return 0;
    case SGLANG_PAR_OP_RMS_QUANTIZE:
        return run_rms(g, op);
    case SGLANG_PAR_OP_GRAPH_FLAGS:
        return graph_flags(g, op.count);
    case SGLANG_PAR_OP_RECORD_REPLAY:
        req(static_cast<int>(op.count) > 0 && op.arg1 >= 0 && op.arg2 >= 0 && op.arg2 <= op.arg1,
            "Invalid TP replay stats.");
        if (const auto os = static_cast<std::uint64_t>(op.arg1 - op.arg2); os != 0)
            record_ar(g, op.count * kTokenDim, ArMode::one, os);
        if (op.arg2 != 0)
            record_ar(g, op.count * kTokenDim, ArMode::two, static_cast<std::uint64_t>(op.arg2));
        return 0;
    case SGLANG_PAR_OP_FAIL_REPLAY:
        return g.failed = true, g.mnnvl ? void(g.mnnvl->failed = true) : void(), 0;
    case SGLANG_PAR_OP_SNAPSHOT:
        req(op.info != nullptr, "Missing snapshot output");
        op.info->ranks = static_cast<std::int32_t>(g.devices.size()), op.info->mnnvl_built = 1,
        op.info->mnnvl_active = g.mnnvl && !g.mnnvl->failed ? 1 : 0;
        if (op.ranks != nullptr && !g.counters.empty())
            std::memcpy(op.ranks, g.counters.data(), g.counters.size() * sizeof(*op.ranks));
        return 0;
    default:
        throw std::invalid_argument("Unknown parallel op");
    }
}
int fail(SglangErrorV1* e, const char* msg, int st = SGLANG_PARALLEL_ERROR) noexcept {
    if (e != nullptr) {
        const auto n = std::min(std::strlen(msg), sizeof(e->message) - 1);
        std::memcpy(e->message, msg, n), e->message[n] = '\0';
    }
    return st;
}
template <typename F> int run(SglangErrorV1* e, const F& op) noexcept {
    try {
        return op(), 0;
    } catch (const CudaError& ex) {
        return fail(e, ex.what(), ex.status);
    } catch (const std::invalid_argument& ex) {
        return fail(e, ex.what(), SGLANG_PARALLEL_INVALID_ARGUMENT);
    } catch (const std::exception& ex) {
        return fail(e, ex.what());
    } catch (...) {
        return fail(e, "Unexpected tensor-parallel failure");
    }
}
template <typename T, typename F> int use(T* g, SglangErrorV1* e, const F& op) noexcept {
    return run(e, [&] {
        req(g != nullptr, "Missing rank group");
        const std::scoped_lock l(g->mutex);
        if (g->retiring)
            throw std::runtime_error("The rank group is closing.");
        op(*g);
    });
}
template <typename T, typename Make>
int add_grp(void* c, auto Provider::* m, T** out, SglangErrorV1* e, const Make& make) noexcept {
    if (out != nullptr)
        *out = nullptr;
    return run(e, [&] {
        req(c != nullptr && out != nullptr, "Missing group owner or output");
        auto& p = *static_cast<Provider*>(c);
        {
            const std::scoped_lock l(p.mutex);
            if (p.stopping)
                throw std::runtime_error("Parallel runtime is stopping.");
        }
        auto g = make(p);
        const std::scoped_lock l(p.mutex);
        if (p.stopping)
            throw std::runtime_error("Parallel runtime is stopping.");
        *out = g.get(), (p.*m).push_back(std::move(g));
    });
}
template <typename T> int del_grp(void* c, auto Provider::* m, T* g, SglangErrorV1* e) noexcept {
    return run(e, [&] {
        req(c != nullptr && g != nullptr, "Missing rank group owner");
        auto& p = *static_cast<Provider*>(c);
        const std::scoped_lock l(p.mutex);
        auto& v = p.*m;
        const auto it = std::ranges::find(v, g, &std::unique_ptr<T>::get);
        req(it != v.end(), "Rank group has another owner");
        {
            const std::scoped_lock gl((*it)->mutex);
            (*it)->retiring = true, (*it)->close();
        }
        v.erase(it);
    });
}
int place_ranks(void* c, int32_t pri, int32_t n, int32_t* d, SglangErrorV1* e) noexcept {
    return run(e, [&] {
        req(c != nullptr && d != nullptr, "Missing placement arguments");
        int cnt = 0;
        check(cudaGetDeviceCount(&cnt), "Query CUDA placement devices");
        req(pri >= 0 && pri <= cnt - n, "Need consecutive visible CUDA devices.");
        for (int r = 0; r < n; ++r)
            d[r] = pri + r;
    });
}
int place_tp(void* c, int32_t pri, int32_t n, int32_t* d, SglangErrorV1* e) noexcept {
    if (n != 1 && n != 2)
        return fail(e, "Placement requires 1 or 2 ranks.", SGLANG_PARALLEL_INVALID_ARGUMENT);
    return place_ranks(c, pri, n, d, e);
}
template <typename V> void quiesce_all(V& v) {
    for (auto& g : v) {
        const std::scoped_lock gl(g->mutex);
        g->quiesce();
    }
}
bool valid_deps(const SglangServiceControlV1* s, const SglangCudaExecutionV1* x) noexcept {
    const auto* a = x != nullptr ? x->arena : nullptr;
    return s != nullptr && s->struct_size >= sizeof(*s) && s->add_hooks != nullptr &&
           s->remove_hooks != nullptr && x != nullptr && x->struct_size >= sizeof(*x) &&
           a != nullptr && a->struct_size >= sizeof(*a) && a->active != nullptr &&
           a->current != nullptr && a->stats != nullptr && a->charge_startup != nullptr &&
           a->refund_startup != nullptr && a->release_owner != nullptr;
}
constexpr SglangParallelV1 kApi{
    sizeof(SglangParallelV1),
    place_tp,
    [](void* c, const int32_t* d, int32_t n, const size_t* lim, SglangParallelGroupV1** out,
       SglangParallelInfoV1* info, SglangErrorV1* e) noexcept {
        return add_grp(c, &Provider::groups, out, e, [&](Provider& p) {
            req(d != nullptr && info != nullptr, "Missing group arguments");
            auto g = std::make_unique<SglangParallelGroupV1>(d, static_cast<std::size_t>(n),
                                                             p.execution, lim);
            *info = {n, {d[0], n > 1 ? d[1] : -1}};
            return g;
        });
    },
    [](void* c, SglangParallelGroupV1* g, SglangErrorV1* e) noexcept {
        return del_grp(c, &Provider::groups, g, e);
    },
    [](SglangParallelGroupV1* g, const SglangParallelOpV1* op, int32_t* out,
       SglangErrorV1* e) noexcept {
        return use(g, e, [&](SglangParallelGroupV1& r) {
            req(op != nullptr, "Missing parallel op");
            const auto res = exec_op(r, *op);
            if (out != nullptr)
                *out = res;
        });
    },
};
constexpr SglangDepV1 kDepApi{
    sizeof(SglangDepV1),
    [](void* c, int32_t pri, int32_t* d, SglangErrorV1* e) noexcept {
        return place_ranks(c, pri, SGLANG_DEP_RANKS, d, e);
    },
    [](void* c, const int32_t* d, SglangDepGroupV1** out, SglangErrorV1* e) noexcept {
        return add_grp(c, &Provider::dep_groups, out, e, [&](Provider& p) {
            return (void)p, std::make_unique<SglangDepGroupV1>(d, SGLANG_DEP_RANKS);
        });
    },
    [](SglangDepGroupV1* g, const SglangDepRankExchangeV1* r, SglangErrorV1* e) noexcept {
        return use(g, e, [&](SglangDepGroupV1& d) { d.exchange(r); });
    },
    [](SglangDepGroupV1* g, SglangErrorV1* e) noexcept {
        return use(g, e, [&](SglangDepGroupV1& d) { d.quiesce(); });
    },
    [](void* c, SglangDepGroupV1* g, SglangErrorV1* e) noexcept {
        return del_grp(c, &Provider::dep_groups, g, e);
    },
};
constexpr SglangServiceHooksV1 kHooks{
    sizeof(SglangServiceHooksV1),
    nullptr,
    nullptr,
    [](void* c, SglangErrorV1* e) noexcept {
        return run(e, [&] {
            auto& p = *static_cast<Provider*>(c);
            const std::scoped_lock l(p.mutex);
            quiesce_all(p.groups), quiesce_all(p.dep_groups);
        });
    },
    nullptr,
};
constexpr SglangCapabilitySpecV1 kCaps[]{
    {SGLANG_PARALLEL_CAPABILITY, SGLANG_PARALLEL_VERSION},
    {SGLANG_DEP_CAPABILITY, SGLANG_DEP_VERSION},
};
constexpr SglangDependencyV1 kDeps[]{
    {SGLANG_SERVICE_CONTROL_CAPABILITY, "^1.0.0"},
    {SGLANG_CUDA_EXECUTION_CAPABILITY, "^2.0.0"},
};
constexpr SglangPluginV1 kPlugin{
    SGLANG_PLUGIN_ABI_V1,
    sizeof(SglangPluginV1),
    "parallel-runtime",
    "2.0.0",
    kCaps,
    2,
    kDeps,
    2,
    [](const SglangHostV1* h, const SglangPluginArgsV1* args, void** out,
       SglangErrorV1* e) noexcept {
        return (void)args, run(e, [&] {
                   req(h != nullptr && h->resolve != nullptr && out != nullptr, "Missing host");
                   *out = nullptr;
                   auto p = std::make_unique<Provider>();
                   SglangErrorV1 r{};
                   if (h->resolve(h->context, SGLANG_SERVICE_CONTROL_CAPABILITY, &p->service, &r) !=
                           0 ||
                       h->resolve(h->context, SGLANG_CUDA_EXECUTION_CAPABILITY, &p->execution,
                                  &r) != 0)
                       throw std::runtime_error(r.message);
                   const auto* s = static_cast<const SglangServiceControlV1*>(p->service.api);
                   req(valid_deps(s, static_cast<const SglangCudaExecutionV1*>(p->execution.api)),
                       "Invalid parallel dependency");
                   if (s->add_hooks(p->service.context, &kHooks, p.get(), &p->reg, &r) != 0)
                       throw std::runtime_error(r.message);
                   *out = p.release();
               });
    },
    [](void* inst, SglangErrorV1* e) noexcept {
        auto* p = static_cast<Provider*>(inst);
        if (p == nullptr)
            return 0;
        {
            const std::scoped_lock l(p->mutex);
            if (!p->groups.empty() || !p->dep_groups.empty())
                return fail(e, "Live rank groups remain.");
            p->stopping = true;
        }
        const auto* s = static_cast<const SglangServiceControlV1*>(p->service.api);
        if (const int r = s->remove_hooks(p->service.context, p->reg, e); r != 0)
            return r;
        return delete p, 0;
    },
    [](void* inst, const char* n, SglangCapabilityV1* cap, SglangErrorV1* e) noexcept {
        if (inst != nullptr && n != nullptr && cap != nullptr) {
            if (std::strcmp(n, SGLANG_PARALLEL_CAPABILITY) == 0)
                return *cap = {&kApi, inst}, 0;
            if (std::strcmp(n, SGLANG_DEP_CAPABILITY) == 0)
                return *cap = {&kDepApi, inst}, 0;
        }
        return fail(e, "Unknown tensor-parallel capability");
    },
    nullptr,
    nullptr,
};
}

extern "C" [[gnu::visibility("default")]] const SglangPluginV1* sglang_plugin_v1() {
    return &kPlugin;
}
