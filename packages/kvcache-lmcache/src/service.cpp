#include "sglang/kvcache_lmcache/service.h"
#include "sglang/json.h"
#include "sglang/kvcache_lmcache/protocol.h"
#include "sglang/kvcache_lmcache/supervisor.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
#include <shared_mutex>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>
namespace sglang::kvcache_lmcache {
namespace {
using KeyArray = std::array<uint8_t, SGLANG_KVCACHE_KEY_BYTES>;
using SteadyClock = std::chrono::steady_clock;

struct KeyHash {
    size_t operator()(const KeyArray& k) const noexcept {
        uint64_t a = 0;
        uint64_t b = 0;
        std::memcpy(&a, k.data(), sizeof(a));
        std::memcpy(&b, k.data() + 8, sizeof(b));
        return static_cast<size_t>(a ^ (b * 0x9E3779B97F4A7C15ULL));
    }
};

KeyArray to_key_array(const SglangKvKeyV1& k) noexcept {
    KeyArray out{};
    std::memcpy(out.data(), k.bytes, SGLANG_KVCACHE_KEY_BYTES);
    return out;
}

uint64_t elapsed_ns(SteadyClock::time_point start) noexcept {
    const auto d = SteadyClock::now() - start;
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(d).count());
}

enum class TaskKind { store, load };

struct AsyncTask {
    TaskKind kind = TaskKind::store;
    std::vector<SglangKvKeyV1> keys;
    const void* src_pages = nullptr;
    void* dst_pages = nullptr;
    uint32_t page_bytes = 0;
    uint32_t timeout_ms = 0;
    SglangKvWaitFnV1 wait_ready = nullptr;
    void* wait_ctx = nullptr;
    SglangKvDoneFnV1 on_done = nullptr;
    void* user_ctx = nullptr;
};

struct Telemetry {
    std::atomic_uint64_t stores_ok{0};
    std::atomic_uint64_t stores_err{0};
    std::atomic_uint64_t stores_dropped{0};
    std::atomic_uint64_t stores_deduped{0};
    std::atomic_uint64_t loads_ok{0};
    std::atomic_uint64_t loads_miss{0};
    std::atomic_uint64_t loads_err{0};
    std::atomic_uint64_t pages_stored{0};
    std::atomic_uint64_t pages_loaded{0};
    std::atomic_uint64_t hint_hits{0};
    std::atomic_uint64_t hint_misses{0};
    std::atomic_uint64_t clears{0};
    std::atomic_uint64_t store_total_ns{0};
    std::atomic_uint64_t load_total_ns{0};
};
}

struct LmcacheService::Impl {
    explicit Impl(LmcacheConfig c) : cfg(std::move(c)) {
    }

    LmcacheConfig cfg;
    DaemonSupervisor supervisor;
    mutable std::shared_mutex dir_mu;
    std::unordered_set<KeyArray, KeyHash> directory;
    mutable std::mutex q_mu;
    std::condition_variable q_cv;
    std::condition_variable drain_cv;
    std::deque<AsyncTask> queue;
    size_t active_tasks = 0;
    bool stopping = false;
    bool started = false;
    std::atomic_bool active{false};
    std::atomic_bool healthy{false};
    std::atomic_uint64_t salt_gen{0};
    std::atomic_uint64_t clear_epoch{0};
    std::vector<std::thread> workers;
    Telemetry stats;

    bool ensure_connected(UnixClient& client, std::string& err) {
        if (client.connected())
            return true;
        if (!supervisor.alive()) {
            healthy.store(false, std::memory_order_release);
            err = "LMCache daemon process is not alive";
            return false;
        }
        if (!client.connect(supervisor.socket_path(), cfg.rpc_timeout_ms, err)) {
            healthy.store(false, std::memory_order_release);
            return false;
        }
        healthy.store(true, std::memory_order_release);
        return true;
    }

    bool copy_into_shm(const void* src, uint32_t page_bytes, const ShmSlot& slot) const noexcept {
        uint8_t* base = supervisor.shm_data();
        const size_t total = supervisor.shm_size();
        if (base == nullptr || slot.length < page_bytes || slot.offset > total ||
            page_bytes > total - slot.offset)
            return false;
        std::memcpy(base + slot.offset, src, page_bytes);
        return true;
    }

    bool copy_from_shm(void* dst, uint32_t page_bytes, const ShmSlot& slot) const noexcept {
        const uint8_t* base = supervisor.shm_data();
        const size_t total = supervisor.shm_size();
        if (base == nullptr || slot.length < page_bytes || slot.offset > total ||
            page_bytes > total - slot.offset)
            return false;
        std::memcpy(dst, base + slot.offset, page_bytes);
        return true;
    }

    void filter_unsent(const std::vector<SglangKvKeyV1>& keys, std::vector<SglangKvKeyV1>& missing,
                       std::vector<uint32_t>& indices) const {
        const std::shared_lock lk(dir_mu);
        std::unordered_set<KeyArray, KeyHash> seen;
        seen.reserve(keys.size());
        missing.reserve(keys.size());
        indices.reserve(keys.size());
        for (uint32_t i = 0; i < keys.size(); ++i) {
            const KeyArray arr = to_key_array(keys[i]);
            if (!directory.contains(arr) && seen.insert(arr).second) {
                missing.push_back(keys[i]);
                indices.push_back(i);
            }
        }
    }

    int32_t execute_store_rpc(UnixClient& client, const AsyncTask& task,
                              const std::vector<SglangKvKeyV1>& missing,
                              const std::vector<uint32_t>& indices, uint32_t& committed_out) {
        committed_out = 0;
        const uint64_t epoch_before = clear_epoch.load(std::memory_order_acquire);
        std::string err;
        StorePrepareReply prep;
        if (!ensure_connected(client, err) ||
            !client.store_prepare(task.page_bytes, missing.data(),
                                  static_cast<uint32_t>(missing.size()), prep, err))
            return SGLANG_KVCACHE_ERROR;
        bool copy_ok = (prep.slots.size() == missing.size());
        uint32_t reserved_count = 0;
        const auto* src_base = static_cast<const uint8_t*>(task.src_pages);
        for (size_t i = 0; copy_ok && i < prep.slots.size(); ++i) {
            if ((prep.slots[i].flags & kProtoSlotReserved) == 0U)
                continue;
            const size_t page_off = static_cast<size_t>(indices[i]) * task.page_bytes;
            copy_ok = copy_into_shm(src_base + page_off, task.page_bytes, prep.slots[i]);
            reserved_count += static_cast<uint32_t>(copy_ok);
        }
        bool ok = copy_ok;
        if (prep.txn_id != 0)
            ok = client.store_commit(prep.txn_id, copy_ok, committed_out, err) && copy_ok;
        if (!ok)
            return SGLANG_KVCACHE_ERROR;
        {
            const std::unique_lock lk(dir_mu);
            if (clear_epoch.load(std::memory_order_acquire) == epoch_before) {
                for (size_t i = 0; i < prep.slots.size(); ++i) {
                    if ((prep.slots[i].flags & kProtoSlotReserved) != 0U)
                        directory.insert(to_key_array(missing[i]));
                }
            }
        }
        stats.pages_stored.fetch_add(reserved_count, std::memory_order_relaxed);
        return SGLANG_KVCACHE_OK;
    }

    static void notify_done(const AsyncTask& task, int32_t status, uint32_t pages) noexcept {
        if (task.on_done != nullptr)
            task.on_done(task.user_ctx, status, pages);
    }

    void execute_store(UnixClient& client, const AsyncTask& task) {
        const auto t0 = SteadyClock::now();
        if (task.wait_ready != nullptr) {
            SglangErrorV1 werr{};
            if (task.wait_ready(task.wait_ctx, &werr) != SGLANG_KVCACHE_OK) {
                stats.stores_err.fetch_add(1, std::memory_order_relaxed);
                notify_done(task, SGLANG_KVCACHE_ERROR, 0);
                return;
            }
        }
        std::vector<SglangKvKeyV1> missing;
        std::vector<uint32_t> indices;
        filter_unsent(task.keys, missing, indices);
        if (missing.empty()) {
            stats.stores_deduped.fetch_add(1, std::memory_order_relaxed);
            notify_done(task, SGLANG_KVCACHE_OK, static_cast<uint32_t>(task.keys.size()));
            return;
        }
        uint32_t committed = 0;
        const int32_t rc = execute_store_rpc(client, task, missing, indices, committed);
        if (rc == SGLANG_KVCACHE_OK) {
            stats.stores_ok.fetch_add(1, std::memory_order_relaxed);
            stats.store_total_ns.fetch_add(elapsed_ns(t0), std::memory_order_relaxed);
            const uint32_t done =
                static_cast<uint32_t>(task.keys.size() - missing.size()) + committed;
            notify_done(task, SGLANG_KVCACHE_OK, done);
            return;
        }
        stats.stores_err.fetch_add(1, std::memory_order_relaxed);
        notify_done(task, SGLANG_KVCACHE_ERROR, 0);
    }

    int32_t execute_load(UnixClient& client, const SglangKvLoadReqV1& req, uint32_t& loaded_out,
                         std::string& err) {
        const auto t0 = SteadyClock::now();
        loaded_out = 0;
        if (!ensure_connected(client, err)) {
            stats.loads_err.fetch_add(1, std::memory_order_relaxed);
            return SGLANG_KVCACHE_ERROR;
        }
        const uint32_t eff_timeout = req.timeout_ms > 0 ? req.timeout_ms : cfg.rpc_timeout_ms;
        LoadPrepareReply prep;
        int32_t rpc_status = SGLANG_KVCACHE_OK;
        if (!client.load_prepare(req.page_bytes, eff_timeout, req.keys, req.page_count, prep,
                                 rpc_status, err)) {
            stats.loads_err.fetch_add(1, std::memory_order_relaxed);
            return rpc_status == SGLANG_KVCACHE_TIMEOUT ? SGLANG_KVCACHE_TIMEOUT
                                                        : SGLANG_KVCACHE_ERROR;
        }
        if (prep.slots.size() > req.page_count) {
            uint32_t released = 0;
            std::string commit_err;
            if (prep.txn_id != 0)
                (void)client.load_commit(prep.txn_id, released, commit_err);
            err = "LMCache daemon returned more slots than requested";
            stats.loads_err.fetch_add(1, std::memory_order_relaxed);
            return SGLANG_KVCACHE_ERROR;
        }
        const auto hit_count = static_cast<uint32_t>(prep.slots.size());
        if (hit_count < req.page_count) {
            const std::unique_lock lk(dir_mu);
            directory.erase(to_key_array(req.keys[hit_count]));
        }
        if (hit_count == 0) {
            stats.loads_miss.fetch_add(1, std::memory_order_relaxed);
            return SGLANG_KVCACHE_NOT_FOUND;
        }
        auto* dst_base = static_cast<uint8_t*>(req.host_pages);
        bool copy_ok = true;
        for (uint32_t i = 0; i < hit_count; ++i) {
            if (!copy_from_shm(dst_base + (static_cast<size_t>(i) * req.page_bytes), req.page_bytes,
                               prep.slots[i])) {
                copy_ok = false;
                err = "SHM load slot out of mapped bounds";
                break;
            }
        }
        uint32_t released = 0;
        std::string commit_err;
        if (prep.txn_id != 0 && !client.load_commit(prep.txn_id, released, commit_err) && copy_ok) {
            copy_ok = false;
            err = commit_err;
        }
        if (!copy_ok) {
            stats.loads_err.fetch_add(1, std::memory_order_relaxed);
            return SGLANG_KVCACHE_ERROR;
        }
        loaded_out = hit_count;
        stats.loads_ok.fetch_add(1, std::memory_order_relaxed);
        stats.pages_loaded.fetch_add(hit_count, std::memory_order_relaxed);
        stats.load_total_ns.fetch_add(elapsed_ns(t0), std::memory_order_relaxed);
        return SGLANG_KVCACHE_OK;
    }

    void worker_loop() {
        UnixClient client;
        for (;;) {
            AsyncTask task;
            {
                std::unique_lock lk(q_mu);
                q_cv.wait(lk, [this] { return stopping || !queue.empty(); });
                if (queue.empty() && stopping)
                    return;
                task = std::move(queue.front());
                queue.pop_front();
                ++active_tasks;
            }
            if (task.kind == TaskKind::store) {
                execute_store(client, task);
            } else {
                uint32_t loaded = 0;
                std::string err;
                const SglangKvLoadReqV1 lreq{
                    task.keys.data(), task.dst_pages,  static_cast<uint32_t>(task.keys.size()),
                    task.page_bytes,  task.timeout_ms, 0,
                };
                const int32_t rc = execute_load(client, lreq, loaded, err);
                notify_done(task, rc, loaded);
            }
            {
                const std::scoped_lock lk(q_mu);
                --active_tasks;
                if (queue.empty() && active_tasks == 0)
                    drain_cv.notify_all();
            }
        }
    }
};

LmcacheService::LmcacheService(LmcacheConfig cfg) : impl_(std::make_unique<Impl>(std::move(cfg))) {
}

LmcacheService::~LmcacheService() {
    stop();
}

bool LmcacheService::start(std::string& err) {
    if (impl_->cfg.disabled) {
        impl_->started = true;
        impl_->healthy.store(false, std::memory_order_release);
        return true;
    }
    if (!impl_->supervisor.start(impl_->cfg, err))
        return false;
    impl_->stopping = false;
    impl_->healthy.store(true, std::memory_order_release);
    impl_->workers.reserve(impl_->cfg.io_threads);
    for (uint32_t i = 0; i < impl_->cfg.io_threads; ++i)
        impl_->workers.emplace_back([this] { impl_->worker_loop(); });
    impl_->started = true;
    return true;
}

void LmcacheService::activate() noexcept {
    impl_->active.store(true, std::memory_order_release);
}

void LmcacheService::quiesce() noexcept {
    impl_->active.store(false, std::memory_order_release);
    {
        const std::scoped_lock lk(impl_->q_mu);
        impl_->stopping = true;
    }
    impl_->q_cv.notify_all();
    for (auto& w : impl_->workers) {
        if (w.joinable())
            w.join();
    }
    impl_->workers.clear();
}

void LmcacheService::stop() noexcept {
    quiesce();
    impl_->healthy.store(false, std::memory_order_release);
    impl_->supervisor.stop();
    const std::unique_lock lk(impl_->dir_mu);
    impl_->directory.clear();
    impl_->started = false;
}

void LmcacheService::info(SglangKvCacheInfoV1* out) const noexcept {
    if (out == nullptr)
        return;
    out->enabled = impl_->cfg.disabled ? 0 : 1;
    out->ready = ready() ? 1 : 0;
    out->page_bytes = impl_->cfg.page_bytes;
    out->min_load_pages = impl_->cfg.min_load_pages;
    out->io_threads = impl_->cfg.io_threads;
    out->reserved = 0;
    out->disk_capacity_bytes = impl_->supervisor.disk_capacity_bytes();
    out->staging_capacity_bytes = impl_->supervisor.staging_capacity_bytes();
}

bool LmcacheService::ready() const noexcept {
    if (impl_->cfg.disabled)
        return false;
    return impl_->started && impl_->healthy.load(std::memory_order_acquire) &&
           impl_->supervisor.alive();
}

uint32_t LmcacheService::lookup_prefix_hint(const SglangKvKeyV1* keys,
                                            uint32_t key_count) const noexcept {
    if (keys == nullptr || key_count == 0 || !ready())
        return 0;
    uint32_t matched = 0;
    {
        const std::shared_lock lk(impl_->dir_mu);
        for (uint32_t i = 0; i < key_count; ++i) {
            if (!impl_->directory.contains(to_key_array(keys[i])))
                break;
            ++matched;
        }
    }
    if (matched > 0)
        impl_->stats.hint_hits.fetch_add(1, std::memory_order_relaxed);
    else
        impl_->stats.hint_misses.fetch_add(1, std::memory_order_relaxed);
    return matched;
}

int32_t LmcacheService::store_async(const SglangKvStoreReqV1* req, SglangKvDoneFnV1 on_done,
                                    void* user_ctx, std::string& err) {
    if (impl_->cfg.disabled)
        return err = "LMCache is disabled", SGLANG_KVCACHE_DISABLED;
    if (req == nullptr || req->keys == nullptr || req->host_pages == nullptr ||
        req->page_count == 0 || req->page_bytes == 0)
        return err = "Invalid store_async request", SGLANG_KVCACHE_INVALID;
    if (!ready())
        return err = "LMCache daemon is unavailable", SGLANG_KVCACHE_ERROR;
    AsyncTask task;
    task.kind = TaskKind::store;
    task.keys.assign(req->keys, req->keys + req->page_count);
    task.src_pages = req->host_pages;
    task.page_bytes = req->page_bytes;
    task.wait_ready = req->wait_ready;
    task.wait_ctx = req->wait_ctx;
    task.on_done = on_done;
    task.user_ctx = user_ctx;
    {
        const std::scoped_lock lk(impl_->q_mu);
        if (impl_->stopping)
            return err = "LMCache service is stopping", SGLANG_KVCACHE_DISABLED;
        if (impl_->queue.size() >= impl_->cfg.max_queue_depth) {
            impl_->stats.stores_dropped.fetch_add(1, std::memory_order_relaxed);
            return err = "LMCache async store queue is full", SGLANG_KVCACHE_BUSY;
        }
        impl_->queue.push_back(std::move(task));
    }
    impl_->q_cv.notify_one();
    return SGLANG_KVCACHE_OK;
}

int32_t LmcacheService::load_sync(const SglangKvLoadReqV1* req, uint32_t* loaded_pages_out,
                                  std::string& err) {
    if (loaded_pages_out != nullptr)
        *loaded_pages_out = 0;
    if (impl_->cfg.disabled)
        return err = "LMCache is disabled", SGLANG_KVCACHE_DISABLED;
    if (req == nullptr || req->keys == nullptr || req->host_pages == nullptr ||
        req->page_count == 0 || req->page_bytes == 0)
        return err = "Invalid load_sync request", SGLANG_KVCACHE_INVALID;
    if (!ready())
        return err = "LMCache daemon is unavailable", SGLANG_KVCACHE_ERROR;
    UnixClient client;
    uint32_t loaded = 0;
    const int32_t rc = impl_->execute_load(client, *req, loaded, err);
    if (loaded_pages_out != nullptr)
        *loaded_pages_out = loaded;
    return rc;
}

int32_t LmcacheService::load_async(const SglangKvLoadReqV1* req, SglangKvDoneFnV1 on_done,
                                   void* user_ctx, std::string& err) {
    if (impl_->cfg.disabled)
        return err = "LMCache is disabled", SGLANG_KVCACHE_DISABLED;
    if (req == nullptr || req->keys == nullptr || req->host_pages == nullptr ||
        req->page_count == 0 || req->page_bytes == 0)
        return err = "Invalid load_async request", SGLANG_KVCACHE_INVALID;
    if (!ready())
        return err = "LMCache daemon is unavailable", SGLANG_KVCACHE_ERROR;
    AsyncTask task;
    task.kind = TaskKind::load;
    task.keys.assign(req->keys, req->keys + req->page_count);
    task.dst_pages = req->host_pages;
    task.page_bytes = req->page_bytes;
    task.timeout_ms = req->timeout_ms;
    task.on_done = on_done;
    task.user_ctx = user_ctx;
    {
        const std::scoped_lock lk(impl_->q_mu);
        if (impl_->stopping)
            return err = "LMCache service is stopping", SGLANG_KVCACHE_DISABLED;
        if (impl_->queue.size() >= impl_->cfg.max_queue_depth)
            return err = "LMCache async load queue is full", SGLANG_KVCACHE_BUSY;
        impl_->queue.push_back(std::move(task));
    }
    impl_->q_cv.notify_one();
    return SGLANG_KVCACHE_OK;
}

int32_t LmcacheService::drain(uint32_t timeout_ms, std::string& err) {
    std::unique_lock lk(impl_->q_mu);
    const auto idle = [this] { return impl_->queue.empty() && impl_->active_tasks == 0; };
    if (timeout_ms == 0) {
        impl_->drain_cv.wait(lk, idle);
        return SGLANG_KVCACHE_OK;
    }
    if (!impl_->drain_cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), idle)) {
        err = "Timed out draining LMCache async queue";
        return SGLANG_KVCACHE_TIMEOUT;
    }
    return SGLANG_KVCACHE_OK;
}

int32_t LmcacheService::clear(std::string& err) {
    if (impl_->cfg.disabled)
        return SGLANG_KVCACHE_OK;
    impl_->clear_epoch.fetch_add(1, std::memory_order_acq_rel);
    (void)drain(impl_->cfg.rpc_timeout_ms, err);
    {
        const std::unique_lock lk(impl_->dir_mu);
        impl_->directory.clear();
    }
    if (!ready())
        return err = "LMCache daemon is unavailable", SGLANG_KVCACHE_ERROR;
    UnixClient client;
    if (!impl_->ensure_connected(client, err))
        return SGLANG_KVCACHE_ERROR;
    uint64_t new_gen = 0;
    if (!client.clear(new_gen, err))
        return SGLANG_KVCACHE_ERROR;
    impl_->clear_epoch.fetch_add(1, std::memory_order_acq_rel);
    {
        const std::unique_lock lk(impl_->dir_mu);
        impl_->directory.clear();
    }
    impl_->salt_gen.store(new_gen, std::memory_order_release);
    impl_->stats.clears.fetch_add(1, std::memory_order_relaxed);
    return SGLANG_KVCACHE_OK;
}

std::string LmcacheService::query_json(const char* topic) const {
    (void)topic;
    size_t dir_entries = 0;
    {
        const std::shared_lock lk(impl_->dir_mu);
        dir_entries = impl_->directory.size();
    }
    size_t queued = 0;
    size_t active = 0;
    {
        const std::scoped_lock lk(impl_->q_mu);
        queued = impl_->queue.size();
        active = impl_->active_tasks;
    }
    std::string daemon_stats = "null";
    if (ready()) {
        UnixClient probe;
        std::string perr;
        if (probe.connect(impl_->supervisor.socket_path(), 1000, perr)) {
            if (auto raw = probe.stats_json(perr); raw && !raw->empty())
                daemon_stats = std::move(*raw);
        }
    }
    const auto& s = impl_->stats;
    std::string out = "{\"enabled\":";
    out += impl_->cfg.disabled ? "false" : "true";
    out += ",\"ready\":";
    out += ready() ? "true" : "false";
    out += ",\"daemon_pid\":";
    out += std::to_string(impl_->supervisor.child_pid());
    out += ",\"session_dir\":";
    json::append_quoted(out, impl_->supervisor.session_dir());
    out += ",\"disk_dir\":";
    json::append_quoted(out, impl_->supervisor.disk_data_dir());
    out += ",\"disk_capacity_bytes\":";
    out += std::to_string(impl_->supervisor.disk_capacity_bytes());
    out += ",\"staging_capacity_bytes\":";
    out += std::to_string(impl_->supervisor.staging_capacity_bytes());
    out += ",\"min_load_pages\":";
    out += std::to_string(impl_->cfg.min_load_pages);
    out += ",\"io_threads\":";
    out += std::to_string(impl_->cfg.io_threads);
    out += ",\"salt_gen\":";
    out += std::to_string(impl_->salt_gen.load(std::memory_order_acquire));
    out += ",\"directory_entries\":";
    out += std::to_string(dir_entries);
    out += ",\"queue_depth\":";
    out += std::to_string(queued);
    out += ",\"active_tasks\":";
    out += std::to_string(active);
    out += ",\"stores_ok\":";
    out += std::to_string(s.stores_ok.load(std::memory_order_relaxed));
    out += ",\"stores_err\":";
    out += std::to_string(s.stores_err.load(std::memory_order_relaxed));
    out += ",\"stores_dropped\":";
    out += std::to_string(s.stores_dropped.load(std::memory_order_relaxed));
    out += ",\"stores_deduped\":";
    out += std::to_string(s.stores_deduped.load(std::memory_order_relaxed));
    out += ",\"loads_ok\":";
    out += std::to_string(s.loads_ok.load(std::memory_order_relaxed));
    out += ",\"loads_miss\":";
    out += std::to_string(s.loads_miss.load(std::memory_order_relaxed));
    out += ",\"loads_err\":";
    out += std::to_string(s.loads_err.load(std::memory_order_relaxed));
    out += ",\"pages_stored\":";
    out += std::to_string(s.pages_stored.load(std::memory_order_relaxed));
    out += ",\"pages_loaded\":";
    out += std::to_string(s.pages_loaded.load(std::memory_order_relaxed));
    out += ",\"hint_hits\":";
    out += std::to_string(s.hint_hits.load(std::memory_order_relaxed));
    out += ",\"hint_misses\":";
    out += std::to_string(s.hint_misses.load(std::memory_order_relaxed));
    out += ",\"clears\":";
    out += std::to_string(s.clears.load(std::memory_order_relaxed));
    out += ",\"store_total_ns\":";
    out += std::to_string(s.store_total_ns.load(std::memory_order_relaxed));
    out += ",\"load_total_ns\":";
    out += std::to_string(s.load_total_ns.load(std::memory_order_relaxed));
    out += ",\"daemon\":";
    out += daemon_stats;
    out += '}';
    return out;
}
}
