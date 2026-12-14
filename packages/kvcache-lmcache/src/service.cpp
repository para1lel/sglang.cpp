#include "sglang/kvcache_lmcache/service.h"
#include "sglang/kvcache_lmcache/protocol.h"
#include "sglang/kvcache_lmcache/supervisor.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
#include <shared_mutex>
#include <sys/mman.h>
#include <thread>
#include <unordered_map>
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

class HintDirectory {
    struct Entry {
        uint64_t logical_id;
        uint64_t revision;
        bool published;
    };
    mutable std::shared_mutex mu_;
    std::unordered_map<KeyArray, Entry, KeyHash> keys_;
    std::unordered_map<uint64_t, KeyArray> slots_;
    std::atomic_uint64_t revision_{0};
    size_t published_ = 0;

    void forget(const KeyArray& key) {
        const auto it = keys_.find(key);
        if (it == keys_.end())
            return;
        if (it->second.published)
            --published_;
        slots_.erase(it->second.logical_id);
        keys_.erase(it);
    }

  public:
    uint32_t prefix(const SglangKvKeyV1* keys, uint32_t count) const noexcept {
        const std::shared_lock lk(mu_);
        uint32_t matched = 0;
        while (matched < count) {
            const auto entry = keys_.find(to_key_array(keys[matched]));
            if (entry == keys_.end() || !entry->second.published)
                break;
            ++matched;
        }
        return matched;
    }

    size_t size() const noexcept {
        const std::shared_lock lk(mu_);
        return published_;
    }

    uint64_t revision() const noexcept {
        return revision_.load(std::memory_order_acquire);
    }

    void miss(const SglangKvKeyV1& key, uint64_t before) {
        const std::unique_lock lk(mu_);
        const auto it = keys_.find(to_key_array(key));
        if (it != keys_.end() && it->second.published && it->second.revision <= before) {
            it->second.published = false;
            it->second.revision = revision_.fetch_add(1, std::memory_order_release) + 1;
            --published_;
        }
    }

    uint64_t reserve(const SglangKvKeyV1* keys, const std::vector<StoreSlot>& slots) {
        const std::unique_lock lk(mu_);
        const auto claim = revision_.fetch_add(1, std::memory_order_release) + 1;
        for (size_t i = 0; i < slots.size(); ++i) {
            if (slots[i].flags != kProtoSlotReserved)
                continue;
            const auto id = slots[i].logical_id;
            const auto key = to_key_array(keys[i]);
            if (const auto old = slots_.find(id); old != slots_.end())
                forget(old->second);
            forget(key);
            slots_.insert_or_assign(id, key);
            keys_.emplace(key, Entry{id, claim, false});
        }
        return claim;
    }

    uint32_t abort(const SglangKvKeyV1* keys, const std::vector<StoreSlot>& slots, uint64_t claim) {
        const std::unique_lock lk(mu_);
        uint32_t resident = 0;
        for (size_t i = 0; i < slots.size(); ++i) {
            if (slots[i].flags == kProtoSlotPresentL2) {
                ++resident;
                continue;
            }
            if (slots[i].flags != kProtoSlotPresent)
                continue;
            const auto it = keys_.find(to_key_array(keys[i]));
            if (it == keys_.end() || it->second.revision != claim)
                ++resident;
        }
        for (size_t i = 0; i < slots.size(); ++i) {
            if (slots[i].flags != kProtoSlotReserved)
                continue;
            const auto key = to_key_array(keys[i]);
            const auto it = keys_.find(key);
            if (it != keys_.end() && it->second.revision == claim)
                forget(key);
        }
        return resident;
    }

    void publish(const SglangKvKeyV1* keys, const std::vector<StoreSlot>& slots, uint64_t before,
                 uint64_t claim) {
        const std::unique_lock lk(mu_);
        const auto published_at = revision_.fetch_add(1, std::memory_order_release) + 1;
        for (size_t i = 0; i < slots.size(); ++i) {
            const auto& slot = slots[i];
            if (slot.flags == 0)
                continue;
            const auto it = keys_.find(to_key_array(keys[i]));
            if (it == keys_.end() || it->second.logical_id != slot.logical_id)
                continue;
            auto& entry = it->second;
            if (entry.revision > (slot.flags == kProtoSlotReserved ? claim : before))
                continue;
            if (!entry.published)
                ++published_;
            entry = {slot.logical_id, published_at, true};
        }
    }

    void unpublish_all() {
        const std::unique_lock lk(mu_);
        for (auto& item : keys_)
            item.second.published = false;
        published_ = 0;
    }

    void clear() {
        const std::unique_lock lk(mu_);
        keys_.clear();
        slots_.clear();
        published_ = 0;
    }
};

struct Connection {
    UnixClient client;
    uint32_t timeout_ms = 0;

    bool connect(const DaemonSupervisor& supervisor, uint32_t timeout, std::string& err) {
        if (client.connected() && timeout_ms == timeout)
            return true;
        timeout_ms = timeout;
        return client.connect(supervisor.socket_path(), timeout_ms, err);
    }
};

enum class TaskKind { store, load };

struct AsyncTask {
    TaskKind kind = TaskKind::store;
    std::vector<SglangKvKeyV1> keys;
    const void* src_pages = nullptr;
    void* dst_pages = nullptr;
    uint32_t page_bytes = 0;
    uint32_t timeout_ms = 0;
    SteadyClock::time_point submitted;
    SglangKvWaitFnV1 wait_ready = nullptr;
    void* wait_ctx = nullptr;
    SglangKvDoneFnV1 on_done = nullptr;
    void* user_ctx = nullptr;
};

struct StoreCounts {
    uint32_t reserved = 0;
    uint32_t present = 0;
};

void append_daemon(std::string& out, const std::string& socket_path) {
    UnixClient probe;
    std::string err;
    if (!socket_path.empty() && probe.connect(socket_path, 1000, err)) {
        const auto raw = probe.stats_json(err);
        if (raw && !raw->empty()) {
            out += *raw;
            return;
        }
    }
    out += "null";
}

struct Telemetry {
    std::atomic_uint64_t stores_ok{0};
    std::atomic_uint64_t stores_err{0};
    std::atomic_uint64_t stores_dropped{0};
    std::atomic_uint64_t stores_partial{0};
    std::atomic_uint64_t pages_present{0};
    std::atomic_uint64_t pages_not_admitted{0};
    std::atomic_uint64_t shm_population_failures{0};
    std::atomic_int last_shm_errno{0};
    std::atomic_uint64_t load_prepares{0};
    std::atomic_uint64_t loads_ok{0};
    std::atomic_uint64_t loads_miss{0};
    std::atomic_uint64_t loads_busy{0};
    std::atomic_uint64_t loads_err{0};
    std::atomic_uint64_t pages_stored{0};
    std::atomic_uint64_t pages_loaded{0};
    std::atomic_uint64_t hint_hits{0};
    std::atomic_uint64_t hint_misses{0};
    uint64_t clears = 0;
    std::atomic_uint64_t store_total_ns{0};
    std::atomic_uint64_t load_total_ns{0};
};
}

struct LmcacheService::Impl {
    explicit Impl(LmcacheConfig c) : cfg(std::move(c)) {
    }

    const LmcacheConfig cfg;
    const size_t slot_bytes = lmcache_slot_bytes(cfg.page_bytes);
    DaemonSupervisor supervisor;
    DaemonStatus session;
    HintDirectory directory;
    std::mutex lifecycle_mu;
    bool activated = false;
    mutable std::mutex q_mu;
    std::condition_variable q_cv;
    std::condition_variable drain_cv;
    std::deque<AsyncTask> stores;
    std::deque<AsyncTask> loads;
    bool prefer_load = true;
    size_t active_tasks = 0;
    std::atomic_bool stopping{true};
    std::atomic_bool clearing{false};
    std::atomic_bool healthy{false};
    std::unique_ptr<std::atomic_uint8_t[]> populated_slots;
    size_t populated_slot_count = 0;
    uint64_t salt_gen = 0;
    std::vector<std::jthread> workers;
    std::vector<Connection> load_clients;
    Telemetry stats;

    void reset_populated_slots(size_t count) {
        if (count != populated_slot_count) {
            populated_slots = count != 0 ? std::make_unique<std::atomic_uint8_t[]>(count) : nullptr;
            populated_slot_count = count;
        }
        for (size_t i = 0; i < populated_slot_count; ++i)
            populated_slots[i].store(0, std::memory_order_relaxed);
    }

    bool daemon_healthy() const noexcept {
        return healthy.load(std::memory_order_acquire) && supervisor.alive();
    }

    bool ready_locked() const noexcept {
        return !stopping.load(std::memory_order_acquire) &&
               !clearing.load(std::memory_order_acquire) && daemon_healthy();
    }

    bool connect(Connection& conn, uint32_t timeout, std::string& err) {
        if (conn.connect(supervisor, timeout, err))
            return true;
        if (!conn.client.timed_out())
            healthy.store(false, std::memory_order_release);
        return false;
    }

    bool valid_slot(const ShmSlot& slot) const noexcept {
        const size_t total = supervisor.shm_size();
        return slot.length == cfg.page_bytes && slot.offset % kLmcacheAlignment == 0 &&
               slot.offset <= total && slot_bytes <= total - slot.offset;
    }

    bool valid_store(const StorePrepareReply& prep, uint32_t count, StoreCounts& counts) const {
        if (prep.slots.size() != count)
            return false;
        const auto capacity =
            (supervisor.shm_size() / slot_bytes) + (supervisor.disk_capacity_bytes() / slot_bytes);
        for (const auto& slot : prep.slots) {
            if (slot.logical_id > capacity || (slot.logical_id == 0) != (slot.flags == 0))
                return false;
            if (slot.flags == 0)
                continue;
            if (slot.flags == kProtoSlotPresentL2) {
                if (slot.offset != 0 || slot.length != cfg.page_bytes)
                    return false;
                ++counts.present;
                continue;
            }
            if (!valid_slot(slot))
                return false;
            if (slot.flags == kProtoSlotReserved)
                ++counts.reserved;
            else if (slot.flags == kProtoSlotPresent)
                ++counts.present;
            else
                return false;
        }
        return (counts.reserved != 0) == (prep.txn_id != 0);
    }

    int populate_reserved(const std::vector<StoreSlot>& slots) const noexcept {
#ifdef MADV_POPULATE_WRITE
        constexpr int populate_write = MADV_POPULATE_WRITE;
#else
        constexpr int populate_write = 23;
#endif
        auto* base = supervisor.shm_data();
        size_t begin = 0;
        size_t end = 0;
        for (const auto& slot : slots) {
            if (slot.flags != kProtoSlotReserved)
                continue;
            const size_t idx = slot.offset / slot_bytes;
            if (idx < populated_slot_count &&
                populated_slots[idx].load(std::memory_order_acquire) != 0)
                continue;
            if (slot.offset == end && begin != end) {
                end += slot_bytes;
            } else if (slot.offset + slot_bytes == begin && begin != end) {
                begin = slot.offset;
            } else {
                if (begin != end && ::madvise(base + begin, end - begin, populate_write) != 0)
                    return errno;
                begin = slot.offset;
                end = begin + slot_bytes;
            }
        }
        if (begin != end && ::madvise(base + begin, end - begin, populate_write) != 0)
            return errno;
        for (const auto& slot : slots) {
            if (slot.flags != kProtoSlotReserved)
                continue;
            const size_t idx = slot.offset / slot_bytes;
            if (idx < populated_slot_count)
                populated_slots[idx].store(1, std::memory_order_release);
        }
        return 0;
    }

    void copy_reserved(const AsyncTask& task, const std::vector<StoreSlot>& slots) const noexcept {
        const auto* src = static_cast<const uint8_t*>(task.src_pages);
        for (size_t i = 0; i < slots.size(); ++i) {
            const auto& slot = slots[i];
            if (slot.flags == kProtoSlotReserved)
                std::memcpy(supervisor.shm_data() + slot.offset, src + (i * task.page_bytes),
                            task.page_bytes);
        }
    }

    int32_t store_pages(Connection& conn, const AsyncTask& task, uint32_t& completed) {
        if (task.wait_ready != nullptr) {
            SglangErrorV1 werr{};
            if (task.wait_ready(task.wait_ctx, &werr) != SGLANG_KVCACHE_OK)
                return SGLANG_KVCACHE_ERROR;
        }
        std::string err;
        StorePrepareReply prep;
        const auto before = directory.revision();
        const auto count = static_cast<uint32_t>(task.keys.size());
        if (!connect(conn, cfg.rpc_timeout_ms, err) ||
            !conn.client.store_prepare(task.page_bytes, task.keys.data(), count, prep, err))
            return SGLANG_KVCACHE_ERROR;
        StoreCounts counts;
        const bool valid = valid_store(prep, count, counts);
        uint64_t claim = 0;
        bool commit = valid;
        if (valid && counts.reserved != 0) {
            claim = directory.reserve(task.keys.data(), prep.slots);
            if (const int error = populate_reserved(prep.slots); error != 0) {
                stats.last_shm_errno.store(error, std::memory_order_relaxed);
                stats.shm_population_failures.fetch_add(1, std::memory_order_relaxed);
                counts.present = directory.abort(task.keys.data(), prep.slots, claim);
                commit = false;
            } else {
                copy_reserved(task, prep.slots);
            }
        }
        uint32_t committed = 0;
        if (prep.txn_id != 0 && !conn.client.store_commit(prep.txn_id, commit, committed, err))
            return SGLANG_KVCACHE_ERROR;
        if (!valid || committed != (commit ? counts.reserved : 0U))
            return SGLANG_KVCACHE_ERROR;
        const uint32_t done = committed + counts.present;
        if (done < count)
            stats.pages_not_admitted.fetch_add(count - done, std::memory_order_relaxed);
        if (done == 0)
            return SGLANG_KVCACHE_BUSY;
        if (commit)
            directory.publish(task.keys.data(), prep.slots, before, claim);
        stats.pages_stored.fetch_add(committed, std::memory_order_relaxed);
        stats.pages_present.fetch_add(counts.present, std::memory_order_relaxed);
        if (done != count)
            stats.stores_partial.fetch_add(1, std::memory_order_relaxed);
        completed = done;
        return SGLANG_KVCACHE_OK;
    }

    bool valid_load(const LoadPrepareReply& prep) const noexcept {
        return std::ranges::all_of(prep.slots, [this](const ShmSlot& slot) {
            return (slot.flags == kProtoSlotHitL1 || slot.flags == kProtoSlotHitL2) &&
                   valid_slot(slot);
        });
    }

    int32_t copy_load(UnixClient& client, const LoadPrepareReply& prep, RpcDeadline deadline,
                      uint8_t* dst, uint32_t& loaded, std::string& err) const {
        for (const auto& slot : prep.slots) {
            if (SteadyClock::now() >= deadline)
                return err = "LMCache load timed out", SGLANG_KVCACHE_TIMEOUT;
            std::memcpy(dst, supervisor.shm_data() + slot.offset, cfg.page_bytes);
            ++loaded;
            dst += cfg.page_bytes;
        }
        uint32_t released = 0;
        if (!client.load_commit(prep.txn_id, deadline, released, err))
            return client.timed_out() ? SGLANG_KVCACHE_TIMEOUT : SGLANG_KVCACHE_ERROR;
        if (released != prep.slots.size())
            return err = "Invalid LMCache read release count", SGLANG_KVCACHE_ERROR;
        return SGLANG_KVCACHE_OK;
    }

    int32_t load_pages(Connection& conn, const SglangKvLoadReqV1& req, RpcDeadline deadline,
                       uint32_t& loaded, std::string& err) {
        const auto left =
            std::chrono::ceil<std::chrono::milliseconds>(deadline - SteadyClock::now());
        if (left.count() <= 0)
            return err = "LMCache load timed out", SGLANG_KVCACHE_TIMEOUT;
        if (!conn.client.connected() && !connect(conn, static_cast<uint32_t>(left.count()), err))
            return conn.client.timed_out() ? SGLANG_KVCACHE_TIMEOUT : SGLANG_KVCACHE_ERROR;
        const auto window = supervisor.shm_size() / slot_bytes;
        auto* dst = static_cast<uint8_t*>(req.host_pages);
        LoadPrepareReply prep;
        while (loaded < req.page_count) {
            const auto remaining = std::min<size_t>(req.page_count - loaded, window);
            const auto count = static_cast<uint32_t>(remaining);
            const auto before = directory.revision();
            int32_t status = SGLANG_KVCACHE_OK;
            stats.load_prepares.fetch_add(1, std::memory_order_relaxed);
            if (!conn.client.load_prepare(req.page_bytes, deadline, req.keys + loaded, count, prep,
                                          status, err)) {
                if (status == SGLANG_KVCACHE_BUSY && loaded != 0)
                    break;
                return status;
            }
            if (!valid_load(prep))
                return err = "Invalid LMCache read slot", SGLANG_KVCACHE_ERROR;
            if (!prep.slots.empty()) {
                status = copy_load(conn.client, prep, deadline, dst, loaded, err);
                if (status != SGLANG_KVCACHE_OK)
                    return status;
                dst += prep.slots.size() * req.page_bytes;
            }
            if (prep.terminal_miss) {
                directory.miss(req.keys[loaded], before);
                break;
            }
        }
        return loaded == 0 ? SGLANG_KVCACHE_NOT_FOUND : SGLANG_KVCACHE_OK;
    }

    int32_t execute_load(Connection& conn, const SglangKvLoadReqV1& req,
                         SteadyClock::time_point submitted, uint32_t& loaded, std::string& err) {
        const auto t0 = SteadyClock::now();
        const uint32_t timeout = req.timeout_ms != 0 ? req.timeout_ms : cfg.rpc_timeout_ms;
        const auto deadline = submitted + std::chrono::milliseconds(timeout);
        const int32_t rc = load_pages(conn, req, deadline, loaded, err);
        if (rc == SGLANG_KVCACHE_OK) {
            stats.loads_ok.fetch_add(1, std::memory_order_relaxed);
            stats.pages_loaded.fetch_add(loaded, std::memory_order_relaxed);
            stats.load_total_ns.fetch_add(elapsed_ns(t0), std::memory_order_relaxed);
        } else if (rc == SGLANG_KVCACHE_NOT_FOUND) {
            stats.loads_miss.fetch_add(1, std::memory_order_relaxed);
        } else if (rc == SGLANG_KVCACHE_BUSY) {
            stats.loads_busy.fetch_add(1, std::memory_order_relaxed);
        } else {
            conn.client.close();
            stats.loads_err.fetch_add(1, std::memory_order_relaxed);
        }
        return rc;
    }

    void execute_task(Connection& conn, const AsyncTask& task) noexcept {
        int32_t rc = SGLANG_KVCACHE_ERROR;
        uint32_t completed = 0;
        try {
            if (task.kind == TaskKind::store) {
                const auto t0 = SteadyClock::now();
                rc = store_pages(conn, task, completed);
                if (rc == SGLANG_KVCACHE_OK) {
                    stats.stores_ok.fetch_add(1, std::memory_order_relaxed);
                    stats.store_total_ns.fetch_add(elapsed_ns(t0), std::memory_order_relaxed);
                } else if (rc == SGLANG_KVCACHE_BUSY) {
                    stats.stores_dropped.fetch_add(1, std::memory_order_relaxed);
                }
            } else {
                std::string err;
                const SglangKvLoadReqV1 req{
                    task.keys.data(), task.dst_pages,  static_cast<uint32_t>(task.keys.size()),
                    task.page_bytes,  task.timeout_ms, 0,
                };
                rc = execute_load(conn, req, task.submitted, completed, err);
            }
        } catch (...) {
            conn.client.close();
            if (task.kind == TaskKind::load)
                stats.loads_err.fetch_add(1, std::memory_order_relaxed);
        }
        if (task.kind == TaskKind::store && rc == SGLANG_KVCACHE_ERROR) {
            conn.client.close();
            stats.stores_err.fetch_add(1, std::memory_order_relaxed);
        }
        if (task.on_done != nullptr)
            task.on_done(task.user_ctx, rc, completed);
    }

    size_t queued() const noexcept {
        return loads.size() + stores.size();
    }

    int32_t admit(std::string& err) const {
        if (clearing)
            return err = "LMCache clear is in progress", SGLANG_KVCACHE_BUSY;
        if (!ready_locked())
            return err = "LMCache daemon is unavailable", SGLANG_KVCACHE_ERROR;
        return SGLANG_KVCACHE_OK;
    }

    int32_t submit(AsyncTask&& task, const SglangKvKeyV1* keys, uint32_t count, std::string& err) {
        {
            const std::scoped_lock lk(q_mu);
            if (const auto rc = admit(err); rc != SGLANG_KVCACHE_OK)
                return rc;
            if (queued() >= cfg.max_queue_depth) {
                if (task.kind == TaskKind::store) {
                    stats.stores_dropped.fetch_add(1, std::memory_order_relaxed);
                    stats.pages_not_admitted.fetch_add(count, std::memory_order_relaxed);
                }
                return err = "LMCache async queue is full", SGLANG_KVCACHE_BUSY;
            }
            task.keys.assign(keys, keys + count);
            auto& queue = task.kind == TaskKind::load ? loads : stores;
            queue.push_back(std::move(task));
        }
        q_cv.notify_one();
        return SGLANG_KVCACHE_OK;
    }

    void finish_locked() noexcept {
        --active_tasks;
        if (active_tasks == 0 && queued() == 0)
            drain_cv.notify_all();
    }

    void worker_loop() {
        Connection store_conn;
        Connection load_conn;
        for (;;) {
            AsyncTask task;
            {
                std::unique_lock lk(q_mu);
                q_cv.wait(lk, [this] { return stopping || queued() != 0; });
                if (queued() == 0)
                    return;
                const bool load = !loads.empty() && (prefer_load || stores.empty());
                auto& queue = load ? loads : stores;
                task = std::move(queue.front());
                queue.pop_front();
                prefer_load = !load || stores.empty();
                ++active_tasks;
            }
            execute_task(task.kind == TaskKind::load ? load_conn : store_conn, task);
            const std::scoped_lock lk(q_mu);
            finish_locked();
        }
    }

    bool start_workers(std::string& err) {
        std::unique_lock lk(q_mu);
        const bool fresh = clearing || !daemon_healthy();
        if (fresh) {
            healthy.store(false, std::memory_order_release);
            session = {};
            lk.unlock();
            directory.clear();
            if (!supervisor.start(cfg, err))
                return false;
            lk.lock();
        }
        try {
            workers.reserve(cfg.io_threads);
            load_clients.reserve(cfg.io_threads);
            for (uint32_t i = 0; i < cfg.io_threads; ++i)
                workers.emplace_back([this] { worker_loop(); });
        } catch (...) {
            healthy.store(false, std::memory_order_release);
            session = {};
            lk.unlock();
            workers.clear();
            supervisor.stop();
            directory.clear();
            throw;
        }
        session = supervisor.status();
        if (fresh) {
            salt_gen = 0;
            reset_populated_slots(supervisor.shm_size() / slot_bytes);
        }
        healthy.store(!clearing.load(std::memory_order_acquire), std::memory_order_release);
        stopping.store(false, std::memory_order_release);
        return true;
    }

    void stop_workers() noexcept {
        {
            const std::scoped_lock lk(q_mu);
            stopping.store(true, std::memory_order_release);
        }
        q_cv.notify_all();
        workers.clear();
        std::unique_lock lk(q_mu);
        drain_cv.wait(lk, [this] { return active_tasks == 0; });
        load_clients.clear();
    }
};

LmcacheService::LmcacheService(LmcacheConfig cfg) : impl_(std::make_unique<Impl>(std::move(cfg))) {
}

LmcacheService::~LmcacheService() {
    quiesce();
}

bool LmcacheService::activate(std::string& err) {
    auto& state = *impl_;
    if (state.cfg.disabled)
        return true;
    const std::scoped_lock control(state.lifecycle_mu);
    if (state.activated) {
        if (ready())
            return true;
        err = "LMCache daemon is unavailable";
        return false;
    }
    if (!state.start_workers(err))
        return false;
    state.activated = true;
    return true;
}

void LmcacheService::quiesce() noexcept {
    const std::scoped_lock control(impl_->lifecycle_mu);
    impl_->activated = false;
    impl_->stop_workers();
}

void LmcacheService::info(SglangKvCacheInfoV1* out) const noexcept {
    if (out == nullptr)
        return;
    const std::scoped_lock lk(impl_->q_mu);
    out->enabled = impl_->cfg.disabled ? 0 : 1;
    out->ready = impl_->ready_locked() ? 1 : 0;
    out->page_bytes = impl_->cfg.page_bytes;
    out->min_load_pages = impl_->cfg.min_load_pages;
    out->io_threads = impl_->cfg.io_threads;
    out->reserved = 0;
    out->disk_capacity_bytes = impl_->session.disk.capacity_bytes;
    out->staging_capacity_bytes = impl_->session.dram.capacity_bytes;
}

bool LmcacheService::ready() const noexcept {
    return impl_->ready_locked();
}

uint32_t LmcacheService::lookup_prefix_hint(const SglangKvKeyV1* keys,
                                            uint32_t key_count) const noexcept {
    const std::scoped_lock lk(impl_->q_mu);
    if (keys == nullptr || key_count == 0 || !impl_->ready_locked())
        return 0;
    const auto matched = impl_->directory.prefix(keys, key_count);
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
        req->page_count == 0 || req->page_count > kProtoMaxPages ||
        req->page_bytes != impl_->cfg.page_bytes)
        return err = "Invalid store_async request", SGLANG_KVCACHE_INVALID;
    AsyncTask task;
    task.kind = TaskKind::store;
    task.src_pages = req->host_pages;
    task.page_bytes = req->page_bytes;
    task.wait_ready = req->wait_ready;
    task.wait_ctx = req->wait_ctx;
    task.on_done = on_done;
    task.user_ctx = user_ctx;
    return impl_->submit(std::move(task), req->keys, req->page_count, err);
}

int32_t LmcacheService::load_sync(const SglangKvLoadReqV1* req, uint32_t* loaded_pages_out,
                                  std::string& err) {
    if (loaded_pages_out != nullptr)
        *loaded_pages_out = 0;
    if (impl_->cfg.disabled)
        return err = "LMCache is disabled", SGLANG_KVCACHE_DISABLED;
    if (req == nullptr || req->keys == nullptr || req->host_pages == nullptr ||
        req->page_count == 0 || req->page_count > kProtoMaxPages ||
        req->page_bytes != impl_->cfg.page_bytes)
        return err = "Invalid load_sync request", SGLANG_KVCACHE_INVALID;
    const auto submitted = SteadyClock::now();
    auto& state = *impl_;
    Connection conn;
    {
        const std::scoped_lock lk(state.q_mu);
        if (const auto rc = state.admit(err); rc != SGLANG_KVCACHE_OK)
            return rc;
        if (!state.load_clients.empty()) {
            conn = std::move(state.load_clients.back());
            state.load_clients.pop_back();
        }
        ++state.active_tasks;
    }
    uint32_t loaded = 0;
    int32_t rc = SGLANG_KVCACHE_ERROR;
    try {
        rc = state.execute_load(conn, *req, submitted, loaded, err);
    } catch (...) {
        if (loaded_pages_out != nullptr)
            *loaded_pages_out = loaded;
        state.stats.loads_err.fetch_add(1, std::memory_order_relaxed);
        conn.client.close();
        const std::scoped_lock lk(state.q_mu);
        state.finish_locked();
        throw;
    }
    if (loaded_pages_out != nullptr)
        *loaded_pages_out = loaded;
    const std::scoped_lock lk(state.q_mu);
    if (conn.client.connected() && state.load_clients.size() < state.cfg.io_threads)
        state.load_clients.push_back(std::move(conn));
    else
        conn.client.close();
    state.finish_locked();
    return rc;
}

int32_t LmcacheService::load_async(const SglangKvLoadReqV1* req, SglangKvDoneFnV1 on_done,
                                   void* user_ctx, std::string& err) {
    if (impl_->cfg.disabled)
        return err = "LMCache is disabled", SGLANG_KVCACHE_DISABLED;
    if (req == nullptr || req->keys == nullptr || req->host_pages == nullptr ||
        req->page_count == 0 || req->page_count > kProtoMaxPages ||
        req->page_bytes != impl_->cfg.page_bytes)
        return err = "Invalid load_async request", SGLANG_KVCACHE_INVALID;
    AsyncTask task;
    task.kind = TaskKind::load;
    task.submitted = SteadyClock::now();
    task.dst_pages = req->host_pages;
    task.page_bytes = req->page_bytes;
    task.timeout_ms = req->timeout_ms;
    task.on_done = on_done;
    task.user_ctx = user_ctx;
    return impl_->submit(std::move(task), req->keys, req->page_count, err);
}

int32_t LmcacheService::drain(uint32_t timeout_ms, std::string& err) {
    std::unique_lock lk(impl_->q_mu);
    const auto idle = [this] { return impl_->queued() == 0 && impl_->active_tasks == 0; };
    if (timeout_ms == 0) {
        impl_->drain_cv.wait(lk, idle);
        return SGLANG_KVCACHE_OK;
    }
    if (!impl_->drain_cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), idle)) {
        err = "Timed out draining LMCache requests";
        return SGLANG_KVCACHE_TIMEOUT;
    }
    return SGLANG_KVCACHE_OK;
}

int32_t LmcacheService::clear(std::string& err) {
    if (impl_->cfg.disabled)
        return SGLANG_KVCACHE_OK;
    const std::unique_lock control(impl_->lifecycle_mu, std::try_to_lock);
    if (!control.owns_lock())
        return err = "LMCache lifecycle transition in progress", SGLANG_KVCACHE_BUSY;
    if (!impl_->activated)
        return err = "LMCache is not active", SGLANG_KVCACHE_ERROR;
    {
        const std::scoped_lock lk(impl_->q_mu);
        impl_->clearing.store(true, std::memory_order_release);
    }
    struct ClearGuard {
        Impl& state;
        explicit ClearGuard(Impl& impl) : state(impl) {
        }
        ClearGuard(const ClearGuard&) = delete;
        ClearGuard& operator=(const ClearGuard&) = delete;
        ClearGuard(ClearGuard&&) = delete;
        ClearGuard& operator=(ClearGuard&&) = delete;
        ~ClearGuard() {
            const std::scoped_lock lk(state.q_mu);
            state.clearing.store(false, std::memory_order_release);
        }
    };
    const ClearGuard guard{*impl_};
    if (const auto rc = drain(impl_->cfg.rpc_timeout_ms, err); rc != SGLANG_KVCACHE_OK)
        return rc;
    if (!impl_->daemon_healthy()) {
        impl_->stop_workers();
        if (!impl_->start_workers(err))
            return SGLANG_KVCACHE_ERROR;
    }
    impl_->healthy.store(false, std::memory_order_release);
    UnixClient client;
    HelloInfo hello;
    if (!client.connect(impl_->supervisor.socket_path(), impl_->cfg.rpc_timeout_ms, err) ||
        !client.hello(hello, err)) {
        impl_->directory.clear();
        return client.timed_out() ? SGLANG_KVCACHE_TIMEOUT : SGLANG_KVCACHE_ERROR;
    }
    if (!impl_->supervisor.matches(hello)) {
        impl_->directory.clear();
        return err = "LMCache session changed before clear", SGLANG_KVCACHE_ERROR;
    }
    const ClearRequest request{
        impl_->salt_gen,
        impl_->supervisor.disk_capacity_bytes() / impl_->slot_bytes,
        impl_->supervisor.shm_size() / impl_->slot_bytes,
        impl_->cfg.rpc_timeout_ms,
    };
    const auto result = client.clear(request, err);
    if (result == ClearResult::retry)
        impl_->directory.unpublish_all();
    else
        impl_->directory.clear(),
            impl_->reset_populated_slots(impl_->supervisor.shm_size() / impl_->slot_bytes);
    if (result == ClearResult::uncertain)
        return client.timed_out() ? SGLANG_KVCACHE_TIMEOUT : SGLANG_KVCACHE_ERROR;
    if (!impl_->supervisor.alive())
        return err = "LMCache daemon exited during clear", SGLANG_KVCACHE_ERROR;
    const std::scoped_lock lk(impl_->q_mu);
    impl_->healthy.store(true, std::memory_order_release);
    if (result == ClearResult::retry)
        return SGLANG_KVCACHE_ERROR;
    ++impl_->salt_gen;
    ++impl_->stats.clears;
    return SGLANG_KVCACHE_OK;
}

std::string LmcacheService::query_json(const char* topic) const {
    (void)topic;
    std::string out;
    out.reserve(2048);
    {
        std::unique_lock lk(impl_->q_mu);
        const bool available = impl_->ready_locked();
        out += R"({"storage":"dram_disk","enabled":)";
        out += impl_->cfg.disabled ? "false" : "true";
        out += ",\"ready\":";
        out += available ? "true" : "false";
        impl_->session.append_json(out);
        out += ",\"queue_depth\":";
        out += std::to_string(impl_->queued());
        out += ",\"active_tasks\":";
        out += std::to_string(impl_->active_tasks);
        out += ",\"salt_gen\":";
        out += std::to_string(impl_->salt_gen);
        out += ",\"directory_entries\":";
        out += std::to_string(available ? impl_->directory.size() : 0);
        out += ",\"clears\":";
        out += std::to_string(impl_->stats.clears);
        out += ",\"daemon\":";
        if (available) {
            ++impl_->active_tasks;
            lk.unlock();
            try {
                append_daemon(out, impl_->supervisor.socket_path());
            } catch (...) {
                lk.lock();
                impl_->finish_locked();
                throw;
            }
            lk.lock();
            impl_->finish_locked();
        } else {
            out += "null";
        }
    }
    out += ",\"min_load_pages\":";
    out += std::to_string(impl_->cfg.min_load_pages);
    out += ",\"io_threads\":";
    out += std::to_string(impl_->cfg.io_threads);
    const auto& s = impl_->stats;
    out += ",\"stores_ok\":";
    out += std::to_string(s.stores_ok.load(std::memory_order_relaxed));
    out += ",\"stores_err\":";
    out += std::to_string(s.stores_err.load(std::memory_order_relaxed));
    out += ",\"stores_dropped\":";
    out += std::to_string(s.stores_dropped.load(std::memory_order_relaxed));
    out += ",\"stores_partial\":";
    out += std::to_string(s.stores_partial.load(std::memory_order_relaxed));
    out += ",\"pages_present\":";
    out += std::to_string(s.pages_present.load(std::memory_order_relaxed));
    out += ",\"pages_not_admitted\":";
    out += std::to_string(s.pages_not_admitted.load(std::memory_order_relaxed));
    out += ",\"shm_population_failures\":";
    out += std::to_string(s.shm_population_failures.load(std::memory_order_relaxed));
    out += ",\"last_shm_errno\":";
    out += std::to_string(s.last_shm_errno.load(std::memory_order_relaxed));
    out += ",\"load_prepares\":";
    out += std::to_string(s.load_prepares.load(std::memory_order_relaxed));
    out += ",\"loads_ok\":";
    out += std::to_string(s.loads_ok.load(std::memory_order_relaxed));
    out += ",\"loads_miss\":";
    out += std::to_string(s.loads_miss.load(std::memory_order_relaxed));
    out += ",\"loads_busy\":";
    out += std::to_string(s.loads_busy.load(std::memory_order_relaxed));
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
    out += ",\"store_total_ns\":";
    out += std::to_string(s.store_total_ns.load(std::memory_order_relaxed));
    out += ",\"load_total_ns\":";
    out += std::to_string(s.load_total_ns.load(std::memory_order_relaxed));
    out += '}';
    return out;
}
}
