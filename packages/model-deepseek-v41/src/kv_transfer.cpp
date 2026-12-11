#include "sglang/model_deepseek_v41/detail/kv_transfer.h"
#include "sglang/model_deepseek_v41/detail/ops_client.h"
#include "sglang/model_deepseek_v41/detail/target_state.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>
namespace sglang::deepseek_v41 {
namespace {
constexpr size_t kPageBytes = static_cast<size_t>(SGLANG_MODEL_DEP_PAGE_BYTES_V2);
constexpr size_t kPageIdBytes = static_cast<size_t>(kv_staging_max_pages) * sizeof(uint32_t);
constexpr int32_t kOk = SGLANG_MODEL_V2_OK;
constexpr int32_t kErr = SGLANG_MODEL_V2_ERROR;
constexpr int32_t kInv = SGLANG_MODEL_V2_INVALID;
constexpr int32_t kRetry = SGLANG_MODEL_V2_RETRY;
constexpr uint64_t kSlotMask = UINT64_C(0xFFFF);
int32_t set_err(SglangErrorV1* err, int32_t code, std::string_view msg) noexcept {
    if (err != nullptr) {
        const size_t n = std::min(msg.size(), sizeof(err->message) - 1U);
        if (n != 0U)
            std::memcpy(err->message, msg.data(), n);
        err->message[n] = '\0';
    }
    return code;
}
template <class Fn> void on_device_noexcept(int dev, const Fn& fn) noexcept {
    int prev = -1;
    const bool sw = cudaGetDevice(&prev) == cudaSuccess && cudaSetDevice(dev) == cudaSuccess;
    if (sw || prev == dev)
        fn();
    if (sw && prev != dev)
        static_cast<void>(cudaSetDevice(prev));
}
struct PinnedHostBuffer {
    void* data = nullptr;
    size_t bytes = 0;
    PinnedHostBuffer() = default;
    explicit PinnedHostBuffer(size_t n) : bytes(n) {
        check_cuda(cudaHostAlloc(&data, n, cudaHostAllocPortable), "cudaHostAlloc");
    }
    ~PinnedHostBuffer() {
        if (data != nullptr)
            static_cast<void>(cudaFreeHost(data));
    }
    PinnedHostBuffer(const PinnedHostBuffer&) = delete;
    PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;
    PinnedHostBuffer(PinnedHostBuffer&& o) noexcept : data(o.data), bytes(o.bytes) {
        o.data = nullptr;
        o.bytes = 0;
    }
    PinnedHostBuffer& operator=(PinnedHostBuffer&& o) noexcept {
        if (this != &o) {
            if (data != nullptr)
                static_cast<void>(cudaFreeHost(data));
            data = o.data;
            bytes = o.bytes;
            o.data = nullptr;
            o.bytes = 0;
        }
        return *this;
    }
};
struct DeviceEvent {
    int dev = -1;
    cudaEvent_t ev = nullptr;
    DeviceEvent() = default;
    explicit DeviceEvent(int device) : dev(device) {
        const DeviceGuard guard(dev);
        check_cuda(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming),
                   "cudaEventCreateWithFlags");
    }
    ~DeviceEvent() {
        if (ev != nullptr) {
            cudaEvent_t raw = ev;
            ev = nullptr;
            on_device_noexcept(dev, [raw] { static_cast<void>(cudaEventDestroy(raw)); });
        }
    }
    DeviceEvent(const DeviceEvent&) = delete;
    DeviceEvent& operator=(const DeviceEvent&) = delete;
    DeviceEvent(DeviceEvent&& o) noexcept : dev(o.dev), ev(o.ev) {
        o.dev = -1;
        o.ev = nullptr;
    }
    DeviceEvent& operator=(DeviceEvent&& o) noexcept {
        if (this != &o) {
            if (ev != nullptr) {
                cudaEvent_t raw = ev;
                on_device_noexcept(dev, [raw] { static_cast<void>(cudaEventDestroy(raw)); });
            }
            dev = o.dev;
            ev = o.ev;
            o.dev = -1;
            o.ev = nullptr;
        }
        return *this;
    }
};
struct GpuXferChannel {
    int dev = 0;
    std::mutex enqueue_mu;
    DeviceStream xfer_stream;
    DeviceEvent compute_done;
    DeviceBuffer dev_flat;
    DeviceBuffer dev_page_ids;
    explicit GpuXferChannel(int device)
        : dev(device), xfer_stream(device), compute_done(device),
          dev_flat(device, kv_staging_slot_bytes), dev_page_ids(device, kPageIdBytes) {
    }
};
struct StagingSlot {
    int32_t dp_rank = 0;
    uint64_t generation = 1;
    bool acquired = false;
    bool releasing = false;
    bool submitting = false;
    bool in_flight = false;
    int32_t active_gpus = 0;
    std::array<int32_t, dep_ranks> active_gpu_idx{};
    PinnedHostBuffer host_pages;
    PinnedHostBuffer host_page_ids;
    std::array<DeviceEvent, dep_ranks> xfer_done;
};
struct SubmitResult {
    int32_t active_gpus = 0;
    std::array<int32_t, dep_ranks> gpu_idx{};
};
struct WaitSnapshot {
    uint64_t handle = 0;
    uint64_t generation = 0;
    int32_t active_gpus = 0;
    std::array<int, dep_ranks> devs{};
    std::array<cudaEvent_t, dep_ranks> events{};
    bool in_flight = false;
};
bool check_page_ids(std::span<const uint32_t> page_ids, int32_t page_capacity) noexcept {
    if (page_capacity <= 0)
        return false;
    const auto cap = static_cast<uint32_t>(page_capacity);
    return std::ranges::all_of(page_ids, [cap](uint32_t id) { return id < cap; });
}
bool query_snapshot_once(const WaitSnapshot& snap, std::array<bool, dep_ranks>& done) {
    bool all_done = true;
    for (int32_t i = 0; i < snap.active_gpus; ++i) {
        if (done[i])
            continue;
        const DeviceGuard guard(snap.devs[i]);
        const cudaError_t q = cudaEventQuery(snap.events[i]);
        if (q == cudaSuccess)
            done[i] = true;
        else if (q == cudaErrorNotReady)
            all_done = false;
        else
            check_cuda(q, "cudaEventQuery");
    }
    return all_done;
}
bool wait_snapshot_events(const WaitSnapshot& snap, int64_t timeout_ns) {
    if (timeout_ns < 0) {
        for (int32_t i = 0; i < snap.active_gpus; ++i) {
            const DeviceGuard guard(snap.devs[i]);
            check_cuda(cudaEventSynchronize(snap.events[i]), "cudaEventSynchronize");
        }
        return true;
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::nanoseconds(timeout_ns);
    std::array<bool, dep_ranks> done{};
    for (;;) {
        if (query_snapshot_once(snap, done))
            return true;
        if (timeout_ns == 0)
            return false;
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline)
            return false;
        const auto rem = std::chrono::duration_cast<std::chrono::microseconds>(deadline - now);
        std::this_thread::sleep_for(std::min(rem, std::chrono::microseconds(50)));
    }
}
}
struct KvTransferImpl {
    TargetState& target;
    int32_t dp_ranks = dep_ranks;
    bool tp_replicated = false;
    std::array<std::unique_ptr<GpuXferChannel>, dep_ranks> channels;
    std::mutex pool_mu;
    std::condition_variable submit_cv;
    std::vector<StagingSlot> slots;
    explicit KvTransferImpl(TargetState& st)
        : target(st), dp_ranks(st.parallel.dp), tp_replicated(st.parallel.tp > 1) {
        for (int g = 0; g < dep_ranks; ++g)
            channels[g] = std::make_unique<GpuXferChannel>(st.ranks[g]->dev);
        const size_t total = static_cast<size_t>(dp_ranks) * kv_staging_slots_per_rank;
        slots.resize(total);
        for (int32_t r = 0; r < dp_ranks; ++r) {
            for (uint32_t s = 0; s < kv_staging_slots_per_rank; ++s) {
                auto& sl = slots[(static_cast<size_t>(r) * kv_staging_slots_per_rank) + s];
                sl.dp_rank = r;
                sl.host_pages = PinnedHostBuffer(kv_staging_slot_bytes);
                sl.host_page_ids = PinnedHostBuffer(kPageIdBytes);
                if (tp_replicated) {
                    for (int g = 0; g < dep_ranks; ++g)
                        sl.xfer_done[g] = DeviceEvent(st.ranks[g]->dev);
                } else {
                    sl.xfer_done[0] = DeviceEvent(st.ranks[r]->dev);
                }
            }
        }
    }
    StagingSlot* lookup_locked(uint64_t handle) noexcept {
        if (handle == 0U)
            return nullptr;
        const auto idx = static_cast<size_t>(handle & kSlotMask);
        const uint64_t gen = handle >> 16U;
        if (idx >= slots.size())
            return nullptr;
        auto& sl = slots[idx];
        if (!sl.acquired || sl.releasing || sl.generation != gen)
            return nullptr;
        return &sl;
    }
    void sync_channel_noexcept(int32_t gpu_idx) noexcept {
        auto& ch = *channels[gpu_idx];
        on_device_noexcept(
            ch.dev, [&ch] { static_cast<void>(cudaStreamSynchronize(ch.xfer_stream.get())); });
    }
    void clear_submitting(uint64_t handle, const SubmitResult& res) {
        {
            const std::scoped_lock lock(pool_mu);
            const auto idx = static_cast<size_t>(handle & kSlotMask);
            auto& sl = slots[idx];
            sl.submitting = false;
            sl.in_flight = res.active_gpus > 0;
            sl.active_gpus = res.active_gpus;
            sl.active_gpu_idx = res.gpu_idx;
        }
        submit_cv.notify_all();
    }
    int32_t enqueue_export(StagingSlot& sl, KvTransferSpec spec, SglangErrorV1* err) {
        const int32_t gpu_idx = tp_replicated ? 0 : spec.rank;
        const auto& rk = *target.ranks[gpu_idx];
        if (rk.attn.page_tokens != SGLANG_MODEL_DEP_PAGE_TOKENS_V2 ||
            !check_page_ids({spec.page_ids, spec.page_count}, rk.attn.page_capacity)) {
            clear_submitting(spec.handle, {});
            return set_err(err, kInv, "Invalid DeepSeek KV export page geometry or page ID");
        }
        const auto& ops = ops_deepseek_v41();
        if (ops.gather_kv_pages_256 == nullptr) {
            clear_submitting(spec.handle, {});
            return set_err(err, kErr, "Missing ops-deepseek-v41 gather_kv_pages_256");
        }
        std::memcpy(sl.host_page_ids.data, spec.page_ids,
                    static_cast<size_t>(spec.page_count) * sizeof(uint32_t));
        auto& ch = *channels[gpu_idx];
        try {
            const std::scoped_lock enq_lock(ch.enqueue_mu);
            const DeviceGuard guard(ch.dev);
            cudaStream_t xs = ch.xfer_stream.get();
            check_cuda(cudaEventRecord(ch.compute_done.ev, rk.stream.get()), "cudaEventRecord");
            check_cuda(cudaStreamWaitEvent(xs, ch.compute_done.ev, 0), "cudaStreamWaitEvent");
            check_cuda(cudaMemcpyAsync(ch.dev_page_ids.data(), sl.host_page_ids.data,
                                       static_cast<size_t>(spec.page_count) * sizeof(uint32_t),
                                       cudaMemcpyHostToDevice, xs),
                       "cudaMemcpyAsync(page_ids)");
            SglangOpsDeepSeekKvGatherV1 req{};
            for (int o = 0; o < SGLANG_OPS_DEEPSEEK_KV_OWNERS; ++o) {
                req.global_ptrs[o] = rk.attn.owners[o].global.data();
                req.key_ptrs[o] = rk.attn.owners[o].keys.data();
            }
            req.d_page_ids = static_cast<const uint32_t*>(ch.dev_page_ids.data());
            req.flat_buf = ch.dev_flat.data();
            req.num_pages = spec.page_count;
            req.page_capacity = static_cast<uint32_t>(rk.attn.page_capacity);
            check_cuda(ops.gather_kv_pages_256(&req, xs), "gather_kv_pages_256");
            check_cuda(cudaMemcpyAsync(sl.host_pages.data, ch.dev_flat.data(),
                                       static_cast<size_t>(spec.page_count) * kPageBytes,
                                       cudaMemcpyDeviceToHost, xs),
                       "cudaMemcpyAsync(D2H)");
            check_cuda(cudaEventRecord(sl.xfer_done[0].ev, xs), "cudaEventRecord(xfer_done)");
        } catch (const std::exception& e) {
            sync_channel_noexcept(gpu_idx);
            clear_submitting(spec.handle, {});
            return set_err(err, kErr, e.what());
        }
        SubmitResult res{};
        res.active_gpus = 1;
        res.gpu_idx[0] = gpu_idx;
        clear_submitting(spec.handle, res);
        return set_err(err, kOk, {});
    }
    int32_t enqueue_import(StagingSlot& sl, KvTransferSpec spec, SglangErrorV1* err) {
        const int32_t gpu_begin = tp_replicated ? 0 : spec.rank;
        const int32_t gpu_end = tp_replicated ? dep_ranks : (spec.rank + 1);
        const auto& ops = ops_deepseek_v41();
        if (ops.scatter_kv_pages_256 == nullptr) {
            clear_submitting(spec.handle, {});
            return set_err(err, kErr, "Missing ops-deepseek-v41 scatter_kv_pages_256");
        }
        for (int32_t g = gpu_begin; g < gpu_end; ++g) {
            const auto& rk = *target.ranks[g];
            if (rk.attn.page_tokens != SGLANG_MODEL_DEP_PAGE_TOKENS_V2 ||
                !check_page_ids({spec.page_ids, spec.page_count}, rk.attn.page_capacity)) {
                clear_submitting(spec.handle, {});
                return set_err(err, kInv, "Invalid DeepSeek KV import page geometry or page ID");
            }
        }
        std::memcpy(sl.host_page_ids.data, spec.page_ids,
                    static_cast<size_t>(spec.page_count) * sizeof(uint32_t));
        SubmitResult res{};
        int32_t started = 0;
        try {
            for (int32_t g = gpu_begin; g < gpu_end; ++g) {
                const int32_t ev_i = g - gpu_begin;
                res.gpu_idx[ev_i] = g;
                started = ev_i + 1;
                const auto& rk = *target.ranks[g];
                auto& ch = *channels[g];
                const std::scoped_lock enq_lock(ch.enqueue_mu);
                const DeviceGuard guard(ch.dev);
                cudaStream_t xs = ch.xfer_stream.get();
                check_cuda(cudaMemcpyAsync(ch.dev_page_ids.data(), sl.host_page_ids.data,
                                           static_cast<size_t>(spec.page_count) * sizeof(uint32_t),
                                           cudaMemcpyHostToDevice, xs),
                           "cudaMemcpyAsync(page_ids)");
                check_cuda(cudaMemcpyAsync(ch.dev_flat.data(), sl.host_pages.data,
                                           static_cast<size_t>(spec.page_count) * kPageBytes,
                                           cudaMemcpyHostToDevice, xs),
                           "cudaMemcpyAsync(H2D)");
                SglangOpsDeepSeekKvScatterV1 req{};
                for (int o = 0; o < SGLANG_OPS_DEEPSEEK_KV_OWNERS; ++o) {
                    req.global_ptrs[o] = rk.attn.owners[o].global.data();
                    req.key_ptrs[o] = rk.attn.owners[o].keys.data();
                }
                req.d_page_ids = static_cast<const uint32_t*>(ch.dev_page_ids.data());
                req.flat_buf = ch.dev_flat.data();
                req.num_pages = spec.page_count;
                req.page_capacity = static_cast<uint32_t>(rk.attn.page_capacity);
                check_cuda(ops.scatter_kv_pages_256(&req, xs), "scatter_kv_pages_256");
                check_cuda(cudaEventRecord(sl.xfer_done[ev_i].ev, xs),
                           "cudaEventRecord(xfer_done)");
            }
        } catch (const std::exception& e) {
            for (int32_t i = 0; i < started; ++i)
                sync_channel_noexcept(res.gpu_idx[i]);
            clear_submitting(spec.handle, {});
            return set_err(err, kErr, e.what());
        }
        res.active_gpus = gpu_end - gpu_begin;
        clear_submitting(spec.handle, res);
        return set_err(err, kOk, {});
    }
    void mark_done_if_same(const WaitSnapshot& snap) noexcept {
        const std::scoped_lock lock(pool_mu);
        const auto idx = static_cast<size_t>(snap.handle & kSlotMask);
        if (idx < slots.size() && slots[idx].generation == snap.generation &&
            !slots[idx].submitting) {
            slots[idx].in_flight = false;
            slots[idx].active_gpus = 0;
        }
    }
    int32_t acquire(KvAcquireSpec spec, SglangModelKvStagingV2* out, SglangErrorV1* err) {
        if (out == nullptr || spec.rank < 0 || spec.rank >= dp_ranks || spec.page_count == 0U)
            return set_err(err, kInv, "Invalid DeepSeek KV staging acquire arguments");
        const std::scoped_lock lock(pool_mu);
        const size_t base = static_cast<size_t>(spec.rank) * kv_staging_slots_per_rank;
        for (uint32_t s = 0; s < kv_staging_slots_per_rank; ++s) {
            const size_t idx = base + s;
            auto& sl = slots[idx];
            if (sl.acquired)
                continue;
            sl.acquired = true;
            sl.releasing = false;
            sl.submitting = false;
            sl.in_flight = false;
            sl.active_gpus = 0;
            out->handle = (sl.generation << 16U) | static_cast<uint64_t>(idx);
            out->host_ptr = sl.host_pages.data;
            out->byte_capacity = kv_staging_slot_bytes;
            out->max_pages = kv_staging_max_pages;
            out->rank = spec.rank;
            return set_err(err, kOk, {});
        }
        return set_err(err, kRetry, "DeepSeek KV staging pool busy");
    }
    void release(uint64_t handle) noexcept {
        WaitSnapshot snap{};
        size_t idx = 0;
        {
            std::unique_lock lock(pool_mu);
            auto* sl = lookup_locked(handle);
            if (sl == nullptr)
                return;
            sl->releasing = true;
            submit_cv.wait(lock, [sl] { return !sl->submitting; });
            idx = static_cast<size_t>(handle & kSlotMask);
            snap.in_flight = sl->in_flight;
            snap.active_gpus = sl->active_gpus;
            for (int32_t i = 0; i < sl->active_gpus; ++i) {
                snap.devs[i] = channels[sl->active_gpu_idx[i]]->dev;
                snap.events[i] = sl->xfer_done[i].ev;
            }
        }
        if (snap.in_flight) {
            for (int32_t i = 0; i < snap.active_gpus; ++i) {
                cudaEvent_t ev = snap.events[i];
                on_device_noexcept(snap.devs[i],
                                   [ev] { static_cast<void>(cudaEventSynchronize(ev)); });
            }
        }
        const std::scoped_lock lock(pool_mu);
        auto& sl = slots[idx];
        sl.in_flight = false;
        sl.active_gpus = 0;
        sl.acquired = false;
        sl.releasing = false;
        if (++sl.generation == 0U)
            sl.generation = 1U;
    }
    int32_t export_async(KvTransferSpec spec, SglangErrorV1* err) {
        if (spec.page_ids == nullptr || spec.rank < 0 || spec.rank >= dp_ranks ||
            spec.page_count == 0U || spec.page_count > kv_staging_max_pages || spec.handle == 0U)
            return set_err(err, kInv, "Invalid DeepSeek KV export arguments");
        StagingSlot* sl = nullptr;
        {
            const std::scoped_lock lock(pool_mu);
            sl = lookup_locked(spec.handle);
            if (sl == nullptr || sl->dp_rank != spec.rank)
                return set_err(err, kInv, "Invalid DeepSeek KV staging handle");
            if (sl->submitting || sl->in_flight)
                return set_err(err, kRetry, "DeepSeek KV staging slot already in flight");
            sl->submitting = true;
        }
        return enqueue_export(*sl, spec, err);
    }
    int32_t import_async(KvTransferSpec spec, SglangErrorV1* err) {
        if (spec.page_ids == nullptr || spec.rank < 0 || spec.rank >= dp_ranks ||
            spec.page_count == 0U || spec.page_count > kv_staging_max_pages || spec.handle == 0U)
            return set_err(err, kInv, "Invalid DeepSeek KV import arguments");
        StagingSlot* sl = nullptr;
        {
            const std::scoped_lock lock(pool_mu);
            sl = lookup_locked(spec.handle);
            if (sl == nullptr || sl->dp_rank != spec.rank)
                return set_err(err, kInv, "Invalid DeepSeek KV staging handle");
            if (sl->submitting || sl->in_flight)
                return set_err(err, kRetry, "DeepSeek KV staging slot already in flight");
            sl->submitting = true;
        }
        return enqueue_import(*sl, spec, err);
    }
    bool wait_for_submit_locked(std::unique_lock<std::mutex>& lock, const StagingSlot* sl,
                                int64_t& timeout_ns) {
        if (!sl->submitting)
            return true;
        if (timeout_ns == 0)
            return false;
        if (timeout_ns < 0) {
            submit_cv.wait(lock, [sl] { return !sl->submitting; });
            return true;
        }
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::nanoseconds(timeout_ns);
        if (!submit_cv.wait_until(lock, deadline, [sl] { return !sl->submitting; }))
            return false;
        const auto now = std::chrono::steady_clock::now();
        timeout_ns =
            now >= deadline
                ? 0
                : std::chrono::duration_cast<std::chrono::nanoseconds>(deadline - now).count();
        return true;
    }
    int32_t wait(KvWaitSpec spec, int32_t* ready_out, SglangErrorV1* err) {
        if (ready_out == nullptr || spec.handle == 0U)
            return set_err(err, kInv, "Invalid DeepSeek KV transfer wait arguments");
        *ready_out = 0;
        int64_t remaining_ns = spec.timeout_ns;
        WaitSnapshot snap{};
        {
            std::unique_lock lock(pool_mu);
            auto* sl = lookup_locked(spec.handle);
            if (sl == nullptr)
                return set_err(err, kInv, "Invalid DeepSeek KV staging handle");
            if (sl->submitting) {
                if (!wait_for_submit_locked(lock, sl, remaining_ns))
                    return set_err(err, kOk, {});
                sl = lookup_locked(spec.handle);
                if (sl == nullptr)
                    return set_err(err, kInv, "Invalid DeepSeek KV staging handle");
            }
            snap.handle = spec.handle;
            snap.generation = sl->generation;
            snap.in_flight = sl->in_flight;
            snap.active_gpus = sl->active_gpus;
            for (int32_t i = 0; i < sl->active_gpus; ++i) {
                snap.devs[i] = channels[sl->active_gpu_idx[i]]->dev;
                snap.events[i] = sl->xfer_done[i].ev;
            }
        }
        if (!snap.in_flight) {
            *ready_out = 1;
            return set_err(err, kOk, {});
        }
        try {
            if (wait_snapshot_events(snap, remaining_ns)) {
                mark_done_if_same(snap);
                *ready_out = 1;
            }
            return set_err(err, kOk, {});
        } catch (const std::exception& e) {
            return set_err(err, kErr, e.what());
        }
    }
    void quiesce() {
        for (int g = 0; g < dep_ranks; ++g)
            if (channels[g])
                channels[g]->xfer_stream.synchronize();
    }
};
KvTransferPool::KvTransferPool(TargetState& target)
    : impl_(std::make_shared<KvTransferImpl>(target)) {
}
KvTransferPool::~KvTransferPool() {
    if (!impl_)
        return;
    for (int g = 0; g < dep_ranks; ++g)
        if (impl_->channels[g])
            impl_->sync_channel_noexcept(g);
}
int32_t KvTransferPool::acquire(KvAcquireSpec spec, SglangModelKvStagingV2* out,
                                SglangErrorV1* err) {
    return impl_->acquire(spec, out, err);
}
void KvTransferPool::release(uint64_t handle) noexcept {
    impl_->release(handle);
}
int32_t KvTransferPool::export_async(KvTransferSpec spec, SglangErrorV1* err) {
    return impl_->export_async(spec, err);
}
int32_t KvTransferPool::import_async(KvTransferSpec spec, SglangErrorV1* err) {
    return impl_->import_async(spec, err);
}
int32_t KvTransferPool::wait(KvWaitSpec spec, int32_t* ready_out, SglangErrorV1* err) {
    return impl_->wait(spec, ready_out, err);
}
void KvTransferPool::quiesce() {
    impl_->quiesce();
}
size_t KvTransferPool::device_bytes() const noexcept {
    size_t total = 0;
    for (const auto& ch : impl_->channels)
        if (ch)
            total += ch->dev_flat.size() + ch->dev_page_ids.size();
    return total;
}
int32_t Session::kv_staging_acquire(KvAcquireSpec spec, SglangModelKvStagingV2* out,
                                    SglangErrorV1* err) {
    if (!available() || !kv_xfer_)
        return set_err(err, kErr, "DeepSeek execution session unavailable");
    return kv_xfer_->acquire(spec, out, err);
}
void Session::kv_staging_release(uint64_t handle) noexcept {
    if (kv_xfer_)
        kv_xfer_->release(handle);
}
int32_t Session::kv_pages_export_async(KvTransferSpec spec, SglangErrorV1* err) {
    if (!available() || !kv_xfer_)
        return set_err(err, kErr, "DeepSeek execution session unavailable");
    return kv_xfer_->export_async(spec, err);
}
int32_t Session::kv_pages_import_async(KvTransferSpec spec, SglangErrorV1* err) {
    if (!available() || !kv_xfer_)
        return set_err(err, kErr, "DeepSeek execution session unavailable");
    return kv_xfer_->import_async(spec, err);
}
int32_t Session::kv_transfer_wait(KvWaitSpec spec, int32_t* ready_out, SglangErrorV1* err) {
    if (!kv_xfer_)
        return set_err(err, kErr, "DeepSeek execution session unavailable");
    return kv_xfer_->wait(spec, ready_out, err);
}
}
