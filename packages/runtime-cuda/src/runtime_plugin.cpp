#include "sglang/runtime_cuda/detail/runtime.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sglang::runtime_cuda {
namespace {

constexpr bool kNcclGraphs = NCCL_VERSION_CODE >= NCCL_VERSION(2, 23, 0);
enum class ArMode { nccl, one, two };

void req(bool ok, const char* msg) {
    if (!ok)
        throw std::invalid_argument(msg);
}

struct TpGroup {
    std::vector<int> devices;
    std::vector<ncclComm_t> comms;
    std::vector<RankCounters> counters;
    std::unique_ptr<MnnvlAllReduce> mnnvl;
    bool failed = false;

    TpGroup(const int* devs, std::size_t n, RuntimeState& rt, const std::size_t* limits) {
        req(devs != nullptr && (n == 1 || n == kTp2Ranks || n == kMaxTpRanks),
            "TP requires 1, 2, or 4 devices.");
        devices = validate_devices(devs, n, "Tensor parallel");
        counters.resize(n);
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
            if (auto m = std::make_unique<MnnvlAllReduce>(devices); m->initialize(rt, limits))
                mnnvl = std::move(m);
    }
    ~TpGroup() {
        close();
    }
    TpGroup(const TpGroup&) = delete;
    TpGroup& operator=(const TpGroup&) = delete;
    TpGroup(TpGroup&&) = delete;
    TpGroup& operator=(TpGroup&&) = delete;

    void quiesce() const {
        if (failed)
            return;
        const CallerDevice scope;
        for (const int dev : devices)
            select_device(dev, "Select TP rank"),
                check_cuda(cudaDeviceSynchronize(), "Synchronize TP rank");
    }
    void close() noexcept {
        mnnvl.reset();
        if (const std::size_t n = comms.size(); n != 0)
            destroy_comms(devices.data(), comms.data(), n, failed, true), comms.clear();
    }
};

}
}

struct SglangGpuCommGroupV2 {
    std::mutex mutex;
    int32_t kind = SGLANG_GPU_COMM_TP;
    bool retiring = false;
    std::unique_ptr<sglang::runtime_cuda::TpGroup> tp;
    std::unique_ptr<sglang::runtime_cuda::DepGroup> dep;

    void quiesce() const {
        if (tp)
            tp->quiesce();
        else if (dep)
            dep->quiesce();
    }
    void close() const noexcept {
        if (tp)
            tp->close();
        else if (dep)
            dep->close();
    }
};

namespace sglang::runtime_cuda {
namespace {

int32_t fail(SglangErrorV1* e, const char* msg, int32_t st = kRuntimeError) noexcept {
    if (e != nullptr) {
        const auto n = std::min(std::strlen(msg), sizeof(e->message) - 1);
        std::memcpy(e->message, msg, n), e->message[n] = '\0';
    }
    return st;
}

template <typename F> int32_t run(SglangErrorV1* e, const F& op) noexcept {
    try {
        return op(), 0;
    } catch (const CudaError& ex) {
        return fail(e, ex.what(), ex.status);
    } catch (const std::invalid_argument& ex) {
        return fail(e, ex.what(), kInvalidArgument);
    } catch (const std::exception& ex) {
        return fail(e, ex.what());
    } catch (...) {
        return fail(e, "Unexpected GPU runtime failure");
    }
}

template <typename F> int32_t use_group(SglangGpuCommGroupV2* g, SglangErrorV1* e, const F& op) {
    return run(e, [&] {
        req(g != nullptr, "Missing comm group");
        const std::scoped_lock l(g->mutex);
        if (g->retiring)
            throw std::runtime_error("The rank group is closing.");
        op(*g);
    });
}

template <typename F> void nccl_group(TpGroup& g, const char* op, const F& body) {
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

void check_streams(const TpGroup& g, const SglangGpuStreamV2* s) {
    req(s != nullptr, "Stream list is null.");
    for (std::size_t r = 0; r < g.devices.size(); ++r) {
        int dev = -1;
        req(s[r] != nullptr, "Rank stream is null.");
        check_cuda(cudaStreamGetDevice(s[r], &dev), "Query stream device");
        req(dev == g.devices[r], "Stream belongs to another CUDA device.");
    }
}

void record_ar(TpGroup& g, std::size_t n, ArMode mode, std::uint64_t calls = 1) {
    const auto bytes = n * kElementSize * calls;
    for (auto& c : g.counters) {
        c.ar_calls_total += calls;
        c.ar_bytes_payload_total += bytes;
        c.ar_bytes_aggregated_total += bytes;
        if (mode == ArMode::nccl)
            c.ar_nccl_total += calls;
        else
            (mode == ArMode::one ? c.ar_mnnvl_oneshot_total : c.ar_mnnvl_twoshot_total) += calls;
    }
}

ncclDataType_t nccl_dtype(int32_t dtype) {
    switch (dtype) {
    case SGLANG_GPU_COMM_DTYPE_BF16:
        return ncclBfloat16;
    case SGLANG_GPU_COMM_DTYPE_FP32:
        return ncclFloat32;
    case SGLANG_GPU_COMM_DTYPE_INT32:
        return ncclInt32;
    case SGLANG_GPU_COMM_DTYPE_UINT8:
        return ncclUint8;
    default:
        throw std::invalid_argument("Unsupported allgather dtype");
    }
}

int try_mnnvl_ar(TpGroup& g, void* const* buffers, const SglangGpuStreamV2* streams, size_t count,
                 const SglangGpuCaptureV2* capture, bool live) {
    if (!g.mnnvl || g.mnnvl->failed || count % kTokenDim != 0)
        return -1;
    const bool os = count <= g.mnnvl->max_elements;
    const bool ts = !os && g.mnnvl->supports_twoshot(count);
    if (!os && !ts)
        return -1;
    g.mnnvl->allreduce_bf16(buffers, streams, count, ts);
    if (capture != nullptr && capture->record != nullptr)
        capture->record(capture->ctx, ts ? 1 : 0);
    if (live)
        record_ar(g, count, ts ? ArMode::two : ArMode::one);
    return ts ? SGLANG_GPU_COMM_ROUTE_MNNVL_TWOSHOT : SGLANG_GPU_COMM_ROUTE_MNNVL_ONESHOT;
}

int32_t graph_flags(const TpGroup& g, std::size_t n) noexcept {
    unsigned f = (g.devices.size() <= 1 || kNcclGraphs) ? SGLANG_GPU_GRAPH_FLAG_GRAPH : 0U;
    if (!g.failed && g.mnnvl && !g.mnnvl->failed) {
        if (g.devices.size() == kTp2Ranks)
            f |= SGLANG_GPU_GRAPH_FLAG_FUSED;
        f |= (n != 0 && n % kTokenDim == 0 && n <= g.mnnvl->max_elements)
                 ? SGLANG_GPU_GRAPH_FLAG_ONESHOT
                 : 0U;
        f |= g.mnnvl->supports_twoshot(n) ? SGLANG_GPU_GRAPH_FLAG_TWOSHOT : 0U;
    }
    return static_cast<int32_t>(f);
}

std::string serialize_counters(const TpGroup& g) {
    std::string out = R"({"ranks":)";
    out += std::to_string(g.devices.size());
    out += R"(,"mnnvl_built":true,"mnnvl_active":)";
    out += (g.mnnvl && !g.mnnvl->failed) ? "true" : "false";
    out += R"(,"per_rank":[)";
    for (std::size_t i = 0; i < g.counters.size(); ++i) {
        const auto& c = g.counters[i];
        if (i != 0)
            out += ',';
        out += R"({"ar_calls_total":)" + std::to_string(c.ar_calls_total);
        out += R"(,"ar_mnnvl_oneshot_total":)" + std::to_string(c.ar_mnnvl_oneshot_total);
        out += R"(,"ar_mnnvl_twoshot_total":)" + std::to_string(c.ar_mnnvl_twoshot_total);
        out += R"(,"ar_nccl_total":)" + std::to_string(c.ar_nccl_total);
        out += R"(,"ar_fallback_disabled_total":)" + std::to_string(c.ar_fallback_disabled_total);
        out += R"(,"ar_fallback_setup_unavailable_total":)" +
               std::to_string(c.ar_fallback_setup_unavailable_total);
        out += R"(,"ar_fallback_oversize_total":)" + std::to_string(c.ar_fallback_oversize_total);
        out += R"(,"ar_fallback_capture_mismatch_total":)" +
               std::to_string(c.ar_fallback_capture_mismatch_total);
        out += R"(,"ar_fallback_unaligned_total":)" + std::to_string(c.ar_fallback_unaligned_total);
        out += R"(,"ar_fallback_after_error_total":)" +
               std::to_string(c.ar_fallback_after_error_total);
        out += R"(,"ar_vendor_failed_total":)" + std::to_string(c.ar_vendor_failed_total);
        out += R"(,"ar_bytes_payload_total":)" + std::to_string(c.ar_bytes_payload_total);
        out += R"(,"ar_bytes_aggregated_total":)" + std::to_string(c.ar_bytes_aggregated_total);
        out += '}';
    }
    out += "]}";
    return out;
}

int32_t comm_place(void* ctx, const int32_t kind, int32_t primary, const int32_t ranks,
                   int32_t* devices, SglangErrorV1* e) noexcept {
    return run(e, [&] {
        req(ctx != nullptr && devices != nullptr, "Missing placement arguments");
        if (kind == SGLANG_GPU_COMM_TP)
            req(ranks == 1 || ranks == kTp2Ranks || ranks == kMaxTpRanks,
                "Placement requires 1, 2, or 4 ranks.");
        else if (kind == SGLANG_GPU_COMM_DEP)
            req(ranks == 2 || ranks == 4 || ranks == 8, "DEP placement requires 2, 4, or 8 ranks.");
        else
            throw std::invalid_argument("Unknown comm kind");
        int cnt = 0;
        check_cuda(cudaGetDeviceCount(&cnt), "Query CUDA placement devices");
        req(primary >= 0 && primary <= cnt - ranks, "Need consecutive visible CUDA devices.");
        for (int r = 0; r < ranks; ++r)
            devices[r] = primary + r;
    });
}

int32_t comm_create(void* ctx, int32_t kind, const int32_t* devices, int32_t ranks,
                    const size_t* workspace_limits, SglangGpuCommGroupV2** out,
                    SglangErrorV1* e) noexcept {
    if (out != nullptr)
        *out = nullptr;
    return run(e, [&] {
        req(ctx != nullptr && out != nullptr && devices != nullptr, "Missing group arguments");
        auto& rt = *static_cast<RuntimeState*>(ctx);
        {
            const std::scoped_lock l(rt.comm_mutex);
            if (rt.stopping)
                throw std::runtime_error("GPU runtime is stopping.");
        }
        auto grp = std::make_unique<SglangGpuCommGroupV2>();
        grp->kind = kind;
        if (kind == SGLANG_GPU_COMM_TP)
            grp->tp = std::make_unique<TpGroup>(devices, static_cast<std::size_t>(ranks), rt,
                                                workspace_limits);
        else if (kind == SGLANG_GPU_COMM_DEP)
            grp->dep = std::make_unique<DepGroup>(devices, static_cast<std::size_t>(ranks));
        else
            throw std::invalid_argument("Unknown comm kind");
        const std::scoped_lock l(rt.comm_mutex);
        if (rt.stopping)
            throw std::runtime_error("GPU runtime is stopping.");
        *out = grp.get();
        rt.groups.push_back(std::move(grp));
    });
}

int32_t comm_destroy(void* ctx, SglangGpuCommGroupV2* g, SglangErrorV1* e) noexcept {
    return run(e, [&] {
        req(ctx != nullptr && g != nullptr, "Missing comm group owner");
        auto& rt = *static_cast<RuntimeState*>(ctx);
        const std::scoped_lock l(rt.comm_mutex);
        const auto it =
            std::ranges::find(rt.groups, g, &std::unique_ptr<SglangGpuCommGroupV2>::get);
        req(it != rt.groups.end(), "Comm group has another owner");
        {
            const std::scoped_lock gl((*it)->mutex);
            (*it)->retiring = true;
            (*it)->close();
        }
        rt.groups.erase(it);
    });
}

int32_t comm_allreduce_bf16(SglangGpuCommGroupV2* group, void* const* buffers,
                            const SglangGpuStreamV2* streams, const size_t count, uint32_t flags,
                            const SglangGpuCaptureV2* capture, int32_t* route_out,
                            SglangErrorV1* e) noexcept {
    return use_group(group, e, [&](SglangGpuCommGroupV2& grp) {
        req(grp.tp != nullptr, "Allreduce requires TP group");
        auto& g = *grp.tp;
        if (g.devices.size() <= 1 || count == 0) {
            if (route_out != nullptr)
                *route_out = SGLANG_GPU_COMM_ROUTE_NCCL;
            return;
        }
        req(buffers != nullptr, "Allreduce buffers are null.");
        check_streams(g, streams);
        const bool force_nccl = (flags & SGLANG_GPU_AR_FORCE_NCCL) != 0U;
        const bool live = capture == nullptr || capture->rows == 0;
        if (!force_nccl) {
            if (const int r = try_mnnvl_ar(g, buffers, streams, count, capture, live); r >= 0) {
                if (route_out != nullptr)
                    *route_out = r;
                return;
            }
        }
        nccl_group(g, "Select TP rank for NCCL allreduce", [&](std::size_t r) {
            req(buffers[r] != nullptr, "Allreduce buffer is null.");
            check_nccl(ncclAllReduce(buffers[r], buffers[r], count, ncclBfloat16, ncclSum,
                                     g.comms[r], streams[r]),
                       "Enqueue NCCL allreduce");
        });
        if (force_nccl) {
            const CallerDevice scope;
            for (std::size_t r = 0; r < g.devices.size(); ++r)
                select_device(g.devices[r], "Select TP rank"),
                    check_cuda(cudaStreamSynchronize(streams[r]), "Sync NCCL warmup");
        } else if (live) {
            record_ar(g, count, ArMode::nccl);
        }
        if (route_out != nullptr)
            *route_out = SGLANG_GPU_COMM_ROUTE_NCCL;
    });
}

int32_t comm_allreduce_rms_quantize(SglangGpuCommGroupV2* group, void* const* buffers,
                                    const SglangGpuRmsRowV2* const* rows, const void* const* gains,
                                    const SglangGpuStreamV2* streams, size_t row_count,
                                    int32_t hidden_size, const SglangGpuCaptureV2* capture,
                                    int32_t* fused_out, SglangErrorV1* e) noexcept {
    return use_group(group, e, [&](SglangGpuCommGroupV2& grp) {
        req(grp.tp != nullptr, "Fused RMS quantize requires TP group");
        auto& g = *grp.tp;
        int32_t fused = 0;
        if (hidden_size == static_cast<int32_t>(kTokenDim) && row_count > 0 &&
            row_count <= kRnMaxRows && g.devices.size() == kTp2Ranks && g.mnnvl &&
            !g.mnnvl->failed && buffers != nullptr && streams != nullptr && rows != nullptr &&
            gains != nullptr &&
            g.mnnvl->try_rms_quantize(buffers, streams, rows, gains, static_cast<int>(row_count))) {
            if (capture != nullptr && capture->record != nullptr)
                capture->record(capture->ctx, 0);
            if (capture == nullptr || capture->rows == 0)
                record_ar(g, row_count * kTokenDim, ArMode::one);
            fused = 1;
        }
        if (fused_out != nullptr)
            *fused_out = fused;
    });
}

int32_t comm_allgather(SglangGpuCommGroupV2* group, const void* const* inputs, void* const* outputs,
                       const SglangGpuStreamV2* streams, const size_t rank_elements, int32_t dtype,
                       SglangErrorV1* e) noexcept {
    return use_group(group, e, [&](SglangGpuCommGroupV2& grp) {
        req(grp.tp != nullptr, "Allgather requires TP group");
        auto& g = *grp.tp;
        if (g.devices.size() <= 1 || rank_elements == 0)
            return;
        req(inputs != nullptr && outputs != nullptr, "Allgather buffers are null.");
        check_streams(g, streams);
        const auto dt = nccl_dtype(dtype);
        nccl_group(g, "Select TP rank for NCCL allgather", [&](std::size_t r) {
            req(inputs[r] != nullptr && outputs[r] != nullptr, "Allgather buffer is null.");
            check_nccl(
                ncclAllGather(inputs[r], outputs[r], rank_elements, dt, g.comms[r], streams[r]),
                "Enqueue NCCL allgather");
        });
    });
}

int32_t comm_dep_exchange(SglangGpuCommGroupV2* group, const SglangGpuDepRankExchangeV2* ranks,
                          size_t rank_count, SglangErrorV1* e) noexcept {
    return use_group(group, e, [&](SglangGpuCommGroupV2& grp) {
        if (grp.dep != nullptr) {
            grp.dep->exchange(ranks, rank_count);
            return;
        }
        req(grp.tp != nullptr && (grp.tp->devices.size() == 2 || grp.tp->devices.size() == 4 ||
                                  grp.tp->devices.size() == 8),
            "DEP exchange requires a 2-, 4-, or 8-rank DEP or TP group");
        dep_exchange_comms(grp.tp->devices.data(), grp.tp->comms.data(), grp.tp->devices.size(),
                           grp.tp->failed, ranks, rank_count);
    });
}

void record_replay_stats(TpGroup& g, const int64_t* args, size_t arg_count) {
    req(args != nullptr && arg_count >= 3 && args[0] > 0 && args[1] >= 0 && args[2] >= 0 &&
            args[2] <= args[1],
        "Invalid TP replay stats.");
    const auto rows = static_cast<std::size_t>(args[0]);
    const auto total = static_cast<std::uint64_t>(args[1]);
    const auto ts = static_cast<std::uint64_t>(args[2]);
    if (const auto os = total - ts; os != 0)
        record_ar(g, rows * kTokenDim, ArMode::one, os);
    if (ts != 0)
        record_ar(g, rows * kTokenDim, ArMode::two, ts);
}

void tp_control(TpGroup& g, int32_t op, const int64_t* args, size_t arg_count,
                SglangByteSinkV2 sink, void* sink_ctx, int32_t* out) {
    if (op == SGLANG_GPU_CTRL_GRAPH_FLAGS) {
        const std::size_t n =
            (args != nullptr && arg_count >= 1 && args[0] > 0) ? static_cast<size_t>(args[0]) : 0U;
        if (out != nullptr)
            *out = graph_flags(g, n);
        return;
    }
    if (op == SGLANG_GPU_CTRL_RECORD_REPLAY) {
        record_replay_stats(g, args, arg_count);
        return;
    }
    if (op == SGLANG_GPU_CTRL_FAIL_REPLAY) {
        g.failed = true;
        if (g.mnnvl)
            g.mnnvl->failed = true;
        return;
    }
    if (op == SGLANG_GPU_CTRL_COUNTERS_JSON) {
        req(sink != nullptr, "Missing counters sink");
        const auto payload = serialize_counters(g);
        if (sink(sink_ctx, {payload.data(), payload.size()}) != 0)
            throw std::runtime_error("Counters sink failed");
        return;
    }
    if (op == SGLANG_GPU_CTRL_MNNVL_HANDLES) {
        req(sink != nullptr, "Missing MNNVL handles sink");
        SglangGpuMnnvlHandlesV2 h{};
        h.struct_size = sizeof(SglangGpuMnnvlHandlesV2);
        if (!g.failed && g.mnnvl && !g.mnnvl->failed) {
            h.num_ranks = g.mnnvl->num_ranks;
            h.buffer_size_bytes = g.mnnvl->buffer_size_bytes;
            h.max_oneshot_rows = static_cast<uint32_t>(g.mnnvl->max_elements / kTokenDim);
            h.max_twoshot_rows =
                g.mnnvl->twoshot_supported
                    ? static_cast<uint32_t>(g.mnnvl->twoshot_max_elements / kTokenDim)
                    : 0U;
            h.allocation_size = g.mnnvl->allocation_size;
            h.mc_va = static_cast<uint64_t>(g.mnnvl->mc_va);
            for (int r = 0; r < g.mnnvl->num_ranks; ++r) {
                h.uc_ptrs[r] = static_cast<uint64_t>(g.mnnvl->uc_ptrs[r]);
                h.flags[r] = g.mnnvl->flags[r];
            }
        }
        if (sink(sink_ctx, {reinterpret_cast<const char*>(&h), sizeof(h)}) != 0)
            throw std::runtime_error("MNNVL handles sink failed");
        if (out != nullptr)
            *out = h.num_ranks > 0 ? 1 : 0;
        return;
    }
    throw std::invalid_argument("Unknown GPU runtime control op");
}

int32_t runtime_control(void* ctx, SglangGpuCommGroupV2* group, int32_t op, const int64_t* args,
                        size_t arg_count, SglangByteSinkV2 sink, void* sink_ctx, int32_t* out,
                        SglangErrorV1* e) noexcept {
    if (op == SGLANG_GPU_CTRL_QUIESCE_DEVICE) {
        if (ctx == nullptr || args == nullptr || arg_count < 1)
            return fail(e, "Missing quiesce device argument", kInvalidArgument);
        const auto st =
            quiesce_cuda_device(*static_cast<RuntimeState*>(ctx), static_cast<int32_t>(args[0]));
        if (st != cudaSuccess)
            return fail(e, cudaGetErrorString(static_cast<cudaError_t>(st)), st);
        return 0;
    }
    return use_group(group, e, [&](SglangGpuCommGroupV2& grp) {
        if (op == SGLANG_GPU_CTRL_QUIESCE_GROUP) {
            grp.quiesce();
            return;
        }
        req(grp.tp != nullptr, "Control op requires TP group");
        tp_control(*grp.tp, op, args, arg_count, sink, sink_ctx, out);
    });
}

constexpr SglangGpuCommV2 kCommApi{
    sizeof(SglangGpuCommV2),
    comm_place,
    comm_create,
    comm_destroy,
    comm_allreduce_bf16,
    comm_allreduce_rms_quantize,
    comm_allgather,
    comm_dep_exchange,
};

constexpr SglangGpuRuntimeV2 kRuntimeApi{
    sizeof(SglangGpuRuntimeV2),
    &kArenaV2Api,
    &kCommApi,
    runtime_control,
};

int plugin_start(const SglangHostV2* host, const SglangPluginArgsV1* args, void** out,
                 SglangErrorV1* e) noexcept {
    static_cast<void>(host), static_cast<void>(args);
    if (out == nullptr)
        return fail(e, "Missing GPU runtime output", kInvalidArgument);
    *out = nullptr;
    auto* st = new (std::nothrow) RuntimeState();
    if (st == nullptr)
        return fail(e, "Allocate GPU runtime state");
    *out = st;
    return 0;
}

int plugin_activate(void* inst, SglangErrorV1* e) noexcept {
    if (inst == nullptr)
        return fail(e, "Missing GPU runtime instance", kInvalidArgument);
    static_cast<RuntimeState*>(inst)->ready.store(true);
    return 0;
}

int plugin_quiesce(void* inst, SglangErrorV1* e) noexcept {
    if (inst == nullptr)
        return 0;
    auto& rt = *static_cast<RuntimeState*>(inst);
    rt.ready.store(false);
    const auto cr = run(e, [&] {
        const std::scoped_lock l(rt.comm_mutex);
        for (auto& g : rt.groups) {
            const std::scoped_lock gl(g->mutex);
            g->quiesce();
        }
    });
    if (cr != 0)
        return cr;
    return quiesce_tracked_devices(rt, e);
}

int plugin_stop(void* inst, SglangErrorV1* e) noexcept {
    auto* rt = static_cast<RuntimeState*>(inst);
    if (rt == nullptr)
        return 0;
    rt->ready.store(false);
    {
        const std::scoped_lock l(rt->comm_mutex);
        if (!rt->groups.empty())
            return fail(e, "Live rank groups remain.");
        rt->stopping = true;
    }
    if (const auto q = quiesce_tracked_devices(*rt, e); q != 0)
        return q;
    if (const auto v = verify_arenas_stopped(*rt, e); v != 0)
        return v;
    delete rt;
    return 0;
}

int plugin_ready(void* inst) noexcept {
    return inst != nullptr && static_cast<RuntimeState*>(inst)->ready.load() ? 1 : 0;
}

int plugin_get_capability(void* inst, const char* name, SglangCapabilityV1* cap,
                          SglangErrorV1* e) noexcept {
    if (inst == nullptr || name == nullptr || cap == nullptr ||
        std::strcmp(name, SGLANG_GPU_RUNTIME_CAPABILITY) != 0)
        return fail(e, "Unknown GPU runtime capability", kInvalidArgument);
    *cap = {&kRuntimeApi, inst};
    return 0;
}

constexpr SglangCapabilitySpecV1 kProvides[]{
    {SGLANG_GPU_RUNTIME_CAPABILITY, SGLANG_GPU_RUNTIME_VERSION},
};

constexpr SglangPluginV2 kPlugin{
    SGLANG_PLUGIN_ABI_V2,
    sizeof(SglangPluginV2),
    "runtime-cuda",
    "1.0.0",
    SGLANG_PLUGIN_FLAG_PIN_CUDA,
    nullptr,
    0,
    kProvides,
    1,
    nullptr,
    nullptr,
    plugin_start,
    plugin_activate,
    plugin_quiesce,
    plugin_stop,
    plugin_ready,
    plugin_get_capability,
};

}
}

extern "C" [[gnu::visibility("default")]] const SglangPluginV2* sglang_plugin_v2() {
    return &sglang::runtime_cuda::kPlugin;
}
