#include "sglang/inference_engine/detail/dep_lmcache.h"
#include "sglang/json.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>
namespace sglang::engine {
namespace {
using Lock = std::scoped_lock<std::mutex>;
using ULock = std::unique_lock<std::mutex>;
using namespace std::chrono_literals;
constexpr uint32_t kMaxChunkPages = 64;
constexpr uint32_t kCoalesceMinPages = 32;
constexpr uint32_t kCoalesceMaxWaves = 16;
constexpr uint32_t kMaxInflightOffloadPagesPerRank = 256;
constexpr uint32_t kLoadTimeoutMs = 5000;
constexpr uint32_t kDrainTimeoutMs = 10000;
constexpr int kMaxStagingAcquireRetries = 100;
constexpr std::size_t kDedupSets = std::size_t{1} << 19;
struct DedupKey {
    uint64_t lo = 0;
    uint64_t hi = 0;
    bool valid = false;
};
DedupKey make_dedup_key(const SglangKvKeyV1& key) noexcept {
    DedupKey out{};
    std::memcpy(&out.lo, key.bytes, sizeof(out.lo));
    std::memcpy(&out.hi, key.bytes + sizeof(out.lo), sizeof(out.hi));
    out.valid = true;
    return out;
}
class OffloadDedup {
    struct Bucket {
        std::array<DedupKey, 2> ways{};
        uint8_t next_way = 0;
    };
    mutable std::mutex mu_;
    std::vector<Bucket> table_;

  public:
    void init() {
        table_.assign(kDedupSets, Bucket{});
    }
    bool try_mark(const SglangKvKeyV1& raw) {
        if (table_.empty())
            return true;
        const DedupKey key = make_dedup_key(raw);
        const Lock lk(mu_);
        auto& b = table_[static_cast<std::size_t>(key.lo & (kDedupSets - 1U))];
        for (const auto& w : b.ways)
            if (w.valid && w.lo == key.lo && w.hi == key.hi)
                return false;
        if (!b.ways[0].valid) {
            b.ways[0] = key;
        } else if (!b.ways[1].valid) {
            b.ways[1] = key;
        } else {
            b.ways[b.next_way & 1U] = key;
            b.next_way ^= 1U;
        }
        return true;
    }
    void mark_known(const SglangKvKeyV1& raw) {
        (void)try_mark(raw);
    }
    void unmark(const SglangKvKeyV1& raw) {
        if (table_.empty())
            return;
        const DedupKey key = make_dedup_key(raw);
        const Lock lk(mu_);
        auto& b = table_[static_cast<std::size_t>(key.lo & (kDedupSets - 1U))];
        for (auto& w : b.ways)
            if (w.valid && w.lo == key.lo && w.hi == key.hi)
                w.valid = false;
    }
    void clear() {
        if (table_.empty())
            return;
        const Lock lk(mu_);
        std::ranges::fill(table_, Bucket{});
    }
};
struct PendingRun {
    std::size_t begin = 0;
    std::size_t end = 0;
    int32_t leaf = 0;
};
struct PendingRankOffload {
    std::vector<cache::DepPublishedPage> pages;
    std::vector<PendingRun> runs;
    uint32_t age_waves = 0;
};
int append_kv_bytes(void* ctx, SglangStringV1 data) noexcept {
    try {
        if (data.data != nullptr && data.size != 0)
            static_cast<std::string*>(ctx)->append(data.data, data.size);
        return 0;
    } catch (...) {
        return 1;
    }
}
std::string query_kv_json(KvCacheProvider kv, const char* topic) {
    if (kv.api == nullptr || kv.ctx == nullptr || kv.api->query_json == nullptr)
        return {};
    std::string out;
    SglangErrorV1 err{};
    if (kv.api->query_json(kv.ctx, topic, append_kv_bytes, &out, &err) != SGLANG_KVCACHE_OK)
        return {};
    return out;
}
std::string merge_lmcache_json(const std::string& base, uint64_t offload_pages,
                               uint64_t offload_skipped, uint64_t load_hit_pages,
                               uint64_t load_miss_pages, uint64_t load_errors, int staging_active,
                               bool enabled, bool ready) {
    std::ostringstream o;
    bool valid_obj = false;
    if (!base.empty()) {
        try {
            const auto parsed = json::parse(base);
            valid_obj = parsed.object() != nullptr;
        } catch (...) {
            valid_obj = false;
        }
    }
    if (valid_obj) {
        const auto pos = base.rfind('}');
        if (pos != std::string::npos) {
            o << base.substr(0, pos);
            const auto first_non_ws = base.find_first_not_of(" \t\r\n", 1);
            if (first_non_ws != pos)
                o << ',';
        } else {
            o << '{';
        }
    } else {
        o << R"({"enabled":)" << (enabled ? "true" : "false") << R"(,"ready":)"
          << (ready ? "true" : "false") << ',';
    }
    o << R"("lmcache_offload_pages":)" << offload_pages << R"(,"lmcache_offload_skipped":)"
      << offload_skipped << R"(,"lmcache_load_hit_pages":)" << load_hit_pages
      << R"(,"lmcache_load_miss_pages":)" << load_miss_pages << R"(,"lmcache_load_errors":)"
      << load_errors << R"(,"lmcache_staging_active":)" << staging_active << '}';
    return o.str();
}
bool has_kv_api(KvCacheProvider kv) noexcept {
    return kv.api != nullptr && kv.ctx != nullptr &&
           kv.api->struct_size >= sizeof(SglangKvCacheExternalV1) && kv.api->info != nullptr &&
           kv.api->ready != nullptr && kv.api->lookup_prefix_hint != nullptr &&
           kv.api->store_async != nullptr && kv.api->load_sync != nullptr &&
           kv.api->drain != nullptr && kv.api->clear != nullptr;
}
std::vector<int32_t> take_chunk_leaves(cache::DepPageCache& cache, std::span<const PendingRun> runs,
                                       std::size_t start, std::size_t end) {
    std::vector<int32_t> leaves;
    for (const auto& run : runs) {
        if (run.end <= start || run.begin >= end)
            continue;
        if (run.end > end)
            cache.pin_chain(run.leaf);
        leaves.push_back(run.leaf);
    }
    return leaves;
}
}
struct DepLmcache::Impl {
    struct OffloadCtx {
        Impl* owner = nullptr;
        int rank = 0;
        uint64_t staging_handle = 0;
        uint32_t page_count = 0;
        std::vector<SglangKvKeyV1> keys;
        std::vector<int32_t> pin_leaves;
    };
    KvCacheProvider kv{};
    DepModel& model;
    int dp_ranks = 1;
    int decode_headroom = 128;
    bool present = false;
    bool active = false;
    SglangKvCacheInfoV1 info{};
    std::function<void()> wake;
    mutable std::mutex mu;
    std::condition_variable load_cv;
    std::atomic<bool> stopping{false};
    std::deque<DepLoadRequest> pending_loads;
    std::vector<DepOffloadDone> completed_offloads;
    std::vector<DepLoadDone> completed_loads;
    std::atomic<bool> has_done{false};
    std::array<PendingRankOffload, SGLANG_MODEL_DEP_RANKS_V2> pending_offloads{};
    std::atomic<uint32_t> pending_buffered_pages{0};
    OffloadDedup dedup;
    std::array<uint32_t, SGLANG_MODEL_DEP_RANKS_V2> inflight_offload_pages{};
    std::atomic<uint32_t> inflight_offloads{0};
    std::atomic<uint32_t> inflight_loads{0};
    std::atomic<uint64_t> offload_pages{0};
    std::atomic<uint64_t> offload_skipped{0};
    std::atomic<uint64_t> load_hit_pages{0};
    std::atomic<uint64_t> load_miss_pages{0};
    std::atomic<uint64_t> load_errors{0};
    std::vector<std::jthread> load_workers;
    Impl(KvCacheProvider kv_in, DepModel& m, DepLmcacheOptions opts, std::function<void()> wake_fn)
        : kv(kv_in), model(m), dp_ranks(std::clamp(opts.dp_ranks, 1, SGLANG_MODEL_DEP_RANKS_V2)),
          decode_headroom(std::max(1, 2 * opts.max_lanes)), present(has_kv_api(kv_in)),
          wake(std::move(wake_fn)) {
        if (present && kv.api->info(kv.ctx, &info) != SGLANG_KVCACHE_OK)
            info = {};
        active = present && opts.prefix_cache_enabled && info.enabled != 0 &&
                 model.has_kv_transfer() &&
                 info.page_bytes == static_cast<uint32_t>(cache::dep_page_bytes);
        if (active) {
            dedup.init();
            const int nthreads = std::min(SGLANG_MODEL_DEP_RANKS_V2, std::max(1, dp_ranks));
            load_workers.reserve(static_cast<std::size_t>(nthreads));
            for (int i = 0; i < nthreads; ++i)
                load_workers.emplace_back([this] { run_load_worker(); });
        }
    }
    static int32_t offload_wait_ready(void* wait_ctx, SglangErrorV1* err) noexcept {
        const auto* ctx = static_cast<const OffloadCtx*>(wait_ctx);
        if (ctx == nullptr || ctx->owner == nullptr)
            return SGLANG_KVCACHE_INVALID;
        int32_t ready = 0;
        const int32_t rc = ctx->owner->model.kv_transfer_wait(ctx->staging_handle, -1, &ready, err);
        return (rc == SGLANG_MODEL_V2_OK && ready != 0) ? SGLANG_KVCACHE_OK : SGLANG_KVCACHE_ERROR;
    }
    struct OffloadResult {
        bool ok = false;
        uint32_t completed_pages = 0;
    };
    void complete_offload(std::unique_ptr<OffloadCtx> ctx, OffloadResult res) noexcept {
        model.kv_staging_release(ctx->staging_handle);
        if (res.ok) {
            offload_pages.fetch_add(res.completed_pages, std::memory_order_relaxed);
        } else {
            for (const auto& k : ctx->keys)
                dedup.unmark(k);
            offload_skipped.fetch_add(ctx->page_count, std::memory_order_relaxed);
        }
        {
            const Lock lk(mu);
            completed_offloads.push_back(
                DepOffloadDone{ctx->rank, ctx->page_count, std::move(ctx->pin_leaves)});
            has_done.store(true, std::memory_order_release);
        }
        inflight_offloads.fetch_sub(1, std::memory_order_release);
        if (wake)
            wake();
    }
    static void offload_on_done(void* user_ctx, int32_t status, uint32_t completed) noexcept {
        const uint32_t done_pages = status == SGLANG_KVCACHE_OK ? completed : 0U;
        std::unique_ptr<OffloadCtx> owned(static_cast<OffloadCtx*>(user_ctx));
        if (owned && owned->owner != nullptr) {
            auto* owner = owned->owner;
            owner->complete_offload(std::move(owned),
                                    OffloadResult{status == SGLANG_KVCACHE_OK, done_pages});
        }
    }
    bool acquire_staging_for_load(int rank, uint32_t want, const DepLoadRequest& req,
                                  SglangModelKvStagingV2& staging) const {
        for (int attempt = 0; attempt < kMaxStagingAcquireRetries; ++attempt) {
            if (stopping.load(std::memory_order_acquire) ||
                (req.is_cancelled && req.is_cancelled()))
                return false;
            SglangErrorV1 err{};
            const int32_t rc = model.kv_staging_acquire(rank, want, staging, &err);
            if (rc == SGLANG_MODEL_V2_OK)
                return staging.max_pages > 0 && staging.host_ptr != nullptr;
            if (rc != SGLANG_MODEL_V2_RETRY && rc != SGLANG_MODEL_V2_CAPACITY)
                return false;
            std::this_thread::sleep_for(500us);
        }
        return false;
    }
    struct LoadProgress {
        uint32_t offset = 0;
        bool had_error = false;
    };
    bool load_chunk(const DepLoadRequest& req, const std::vector<uint32_t>& u32_ids, uint32_t total,
                    LoadProgress& prog) const {
        const uint32_t want = std::min(total - prog.offset, kMaxChunkPages);
        SglangModelKvStagingV2 staging{};
        if (!acquire_staging_for_load(req.rank, want, req, staging)) {
            prog.had_error = !(stopping.load(std::memory_order_acquire) ||
                               (req.is_cancelled && req.is_cancelled()));
            return false;
        }
        const uint32_t chunk = std::min(want, staging.max_pages);
        const SglangKvLoadReqV1 lreq{
            req.keys.data() + prog.offset,
            staging.host_ptr,
            chunk,
            static_cast<uint32_t>(cache::dep_page_bytes),
            kLoadTimeoutMs,
            0,
        };
        uint32_t got = 0;
        SglangErrorV1 err{};
        const int32_t lrc = kv.api->load_sync(kv.ctx, &lreq, &got, &err);
        if (lrc != SGLANG_KVCACHE_OK || got == 0) {
            model.kv_staging_release(staging.handle);
            if (lrc != SGLANG_KVCACHE_OK && lrc != SGLANG_KVCACHE_NOT_FOUND)
                prog.had_error = true;
            return false;
        }
        got = std::min(got, chunk);
        SglangErrorV1 ierr{};
        const int32_t irc = model.kv_pages_import_async(req.rank, u32_ids.data() + prog.offset, got,
                                                        staging.handle, &ierr);
        int32_t ready = 0;
        SglangErrorV1 werr{};
        const int32_t wrc = irc == SGLANG_MODEL_V2_OK
                                ? model.kv_transfer_wait(staging.handle, -1, &ready, &werr)
                                : irc;
        model.kv_staging_release(staging.handle);
        if (irc != SGLANG_MODEL_V2_OK || wrc != SGLANG_MODEL_V2_OK || ready == 0) {
            prog.had_error = true;
            return false;
        }
        prog.offset += got;
        return got == chunk;
    }
    DepLoadDone execute_load(DepLoadRequest& req) {
        DepLoadDone done{};
        done.rank = req.rank;
        done.base = req.base;
        done.phys_ids = std::move(req.phys_ids);
        done.job = std::move(req.job);
        const uint32_t total =
            static_cast<uint32_t>(std::min<std::size_t>(req.keys.size(), done.phys_ids.size()));
        std::vector<uint32_t> u32_ids(done.phys_ids.size());
        for (std::size_t i = 0; i < done.phys_ids.size(); ++i)
            u32_ids[i] = static_cast<uint32_t>(done.phys_ids[i]);
        LoadProgress prog{};
        while (prog.offset < total) {
            if (stopping.load(std::memory_order_acquire) ||
                (req.is_cancelled && req.is_cancelled()))
                break;
            if (!load_chunk(req, u32_ids, total, prog))
                break;
        }
        done.had_error = prog.had_error;
        for (uint32_t i = 0; i < prog.offset; ++i)
            dedup.mark_known(req.keys[i]);
        done.loaded_pages = static_cast<int>(prog.offset);
        load_hit_pages.fetch_add(prog.offset, std::memory_order_relaxed);
        load_miss_pages.fetch_add(total - prog.offset, std::memory_order_relaxed);
        if (done.had_error)
            load_errors.fetch_add(1, std::memory_order_relaxed);
        return done;
    }
    void run_load_worker() {
        for (;;) {
            DepLoadRequest req;
            {
                ULock lk(mu);
                load_cv.wait(lk, [&] {
                    return stopping.load(std::memory_order_acquire) || !pending_loads.empty();
                });
                if (stopping.load(std::memory_order_acquire) && pending_loads.empty())
                    return;
                req = std::move(pending_loads.front());
                pending_loads.pop_front();
            }
            auto done = execute_load(req);
            {
                const Lock lk(mu);
                completed_loads.push_back(std::move(done));
                has_done.store(true, std::memory_order_release);
            }
            inflight_loads.fetch_sub(1, std::memory_order_release);
            if (wake)
                wake();
        }
    }
    void release_skipped_chunk(cache::DepPageCache& cache,
                               std::span<const cache::DepPublishedPage> pages,
                               std::span<const PendingRun> runs, std::size_t start,
                               std::size_t end) {
        for (std::size_t i = start; i < end; ++i)
            dedup.unmark(pages[i].ext_key);
        for (const auto& run : runs)
            if (run.end > start && run.end <= end)
                cache.unpin_chain(run.leaf);
        offload_skipped.fetch_add(end - start, std::memory_order_relaxed);
    }
    void submit_offload_chunk(int rank, cache::DepPageCache& cache,
                              std::span<const cache::DepPublishedPage> pages,
                              std::span<const PendingRun> runs, std::size_t start,
                              std::size_t& next_start) {
        const uint32_t want = static_cast<uint32_t>(
            std::min<std::size_t>(pages.size() - start, static_cast<std::size_t>(kMaxChunkPages)));
        next_start = start + want;
        if (kv.api->ready(kv.ctx) == 0) {
            release_skipped_chunk(cache, pages, runs, start, next_start);
            return;
        }
        {
            const Lock lk(mu);
            if (inflight_offload_pages[static_cast<std::size_t>(rank)] + want >
                kMaxInflightOffloadPagesPerRank) {
                release_skipped_chunk(cache, pages, runs, start, next_start);
                return;
            }
        }
        const auto st = cache.stats();
        if (st.capacity - st.pinned_pages < decode_headroom) {
            release_skipped_chunk(cache, pages, runs, start, next_start);
            return;
        }
        SglangModelKvStagingV2 staging{};
        SglangErrorV1 err{};
        if (model.kv_staging_acquire(rank, want, staging, &err) != SGLANG_MODEL_V2_OK ||
            staging.max_pages == 0 || staging.host_ptr == nullptr) {
            release_skipped_chunk(cache, pages, runs, start, next_start);
            return;
        }
        const uint32_t count = std::min(want, staging.max_pages);
        next_start = start + count;
        auto leaves = take_chunk_leaves(cache, runs, start, next_start);
        std::array<uint32_t, kMaxChunkPages> page_ids{};
        std::vector<SglangKvKeyV1> keys;
        keys.reserve(count);
        for (uint32_t i = 0; i < count; ++i) {
            page_ids[i] = static_cast<uint32_t>(pages[start + i].page_id);
            keys.push_back(pages[start + i].ext_key);
        }
        SglangErrorV1 eerr{};
        if (model.kv_pages_export_async(rank, page_ids.data(), count, staging.handle, &eerr) !=
            SGLANG_MODEL_V2_OK) {
            model.kv_staging_release(staging.handle);
            for (const auto& k : keys)
                dedup.unmark(k);
            for (const int32_t leaf : leaves)
                cache.unpin_chain(leaf);
            offload_skipped.fetch_add(count, std::memory_order_relaxed);
            return;
        }
        auto ctx = std::make_unique<OffloadCtx>(OffloadCtx{
            this,
            rank,
            staging.handle,
            count,
            std::move(keys),
            std::move(leaves),
        });
        {
            const Lock lk(mu);
            inflight_offload_pages[static_cast<std::size_t>(rank)] += count;
        }
        inflight_offloads.fetch_add(1, std::memory_order_acq_rel);
        const SglangKvStoreReqV1 sreq{
            ctx->keys.data(),
            staging.host_ptr,
            count,
            static_cast<uint32_t>(cache::dep_page_bytes),
            offload_wait_ready,
            ctx.get(),
        };
        SglangErrorV1 serr{};
        OffloadCtx* raw = ctx.release();
        if (kv.api->store_async(kv.ctx, &sreq, offload_on_done, raw, &serr) != SGLANG_KVCACHE_OK) {
            std::unique_ptr<OffloadCtx> owned(raw);
            model.kv_staging_release(owned->staging_handle);
            inflight_offloads.fetch_sub(1, std::memory_order_release);
            {
                const Lock lk(mu);
                inflight_offload_pages[static_cast<std::size_t>(rank)] -= count;
            }
            for (const auto& k : owned->keys)
                dedup.unmark(k);
            for (const int32_t leaf : owned->pin_leaves)
                cache.unpin_chain(leaf);
            offload_skipped.fetch_add(count, std::memory_order_relaxed);
        }
    }
    void flush_rank(int rank, cache::DepPageCache& cache) {
        auto& pend = pending_offloads[static_cast<std::size_t>(rank)];
        if (pend.pages.empty())
            return;
        const auto buffered = static_cast<uint32_t>(pend.pages.size());
        pending_buffered_pages.fetch_sub(buffered, std::memory_order_release);
        std::size_t start = 0;
        while (start < pend.pages.size()) {
            std::size_t next = pend.pages.size();
            submit_offload_chunk(rank, cache, pend.pages, pend.runs, start, next);
            start = next;
        }
        pend.pages.clear();
        pend.runs.clear();
        pend.age_waves = 0;
    }
    void stage_rank(int rank, cache::DepPageCache& cache, std::vector<DepStagedOffload>& out) {
        auto& pend = pending_offloads[static_cast<std::size_t>(rank)];
        if (pend.pages.empty())
            return;
        const auto buffered = static_cast<uint32_t>(pend.pages.size());
        pending_buffered_pages.fetch_sub(buffered, std::memory_order_release);
        std::size_t start = 0;
        while (start < pend.pages.size()) {
            const uint32_t want = static_cast<uint32_t>(std::min<std::size_t>(
                pend.pages.size() - start, static_cast<std::size_t>(kMaxChunkPages)));
            const std::size_t next = start + want;
            const auto st = cache.stats();
            bool reserved = false;
            if (kv.api->ready(kv.ctx) != 0 && st.capacity - st.pinned_pages >= decode_headroom) {
                const Lock lk(mu);
                auto& infl = inflight_offload_pages[static_cast<std::size_t>(rank)];
                if (infl + want <= kMaxInflightOffloadPagesPerRank) {
                    infl += want;
                    reserved = true;
                }
            }
            if (!reserved) {
                release_skipped_chunk(cache, pend.pages, pend.runs, start, next);
                start = next;
                continue;
            }
            inflight_offloads.fetch_add(1, std::memory_order_acq_rel);
            DepStagedOffload chunk{};
            chunk.rank = rank;
            chunk.pin_leaves = take_chunk_leaves(cache, pend.runs, start, next);
            chunk.page_ids.reserve(want);
            chunk.keys.reserve(want);
            for (uint32_t i = 0; i < want; ++i) {
                chunk.page_ids.push_back(static_cast<uint32_t>(pend.pages[start + i].page_id));
                chunk.keys.push_back(pend.pages[start + i].ext_key);
            }
            out.push_back(std::move(chunk));
            start = next;
        }
        pend.pages.clear();
        pend.runs.clear();
        pend.age_waves = 0;
    }
    void fail_staged(DepStagedOffload& chunk) noexcept {
        const auto count = static_cast<uint32_t>(chunk.keys.size());
        for (const auto& k : chunk.keys)
            dedup.unmark(k);
        offload_skipped.fetch_add(count, std::memory_order_relaxed);
        {
            const Lock lk(mu);
            completed_offloads.push_back(
                DepOffloadDone{chunk.rank, count, std::move(chunk.pin_leaves)});
            has_done.store(true, std::memory_order_release);
        }
        inflight_offloads.fetch_sub(1, std::memory_order_release);
        if (wake)
            wake();
    }
    void dispatch_staged_chunk(DepStagedOffload& chunk) {
        const auto want = static_cast<uint32_t>(chunk.page_ids.size());
        SglangModelKvStagingV2 staging{};
        SglangErrorV1 err{};
        if (model.kv_staging_acquire(chunk.rank, want, staging, &err) != SGLANG_MODEL_V2_OK ||
            staging.max_pages == 0 || staging.host_ptr == nullptr) {
            fail_staged(chunk);
            return;
        }
        const uint32_t count = std::min(want, staging.max_pages);
        if (count < want) {
            for (uint32_t i = count; i < want; ++i)
                dedup.unmark(chunk.keys[i]);
            offload_skipped.fetch_add(want - count, std::memory_order_relaxed);
            chunk.keys.resize(count);
            const Lock lk(mu);
            auto& infl = inflight_offload_pages[static_cast<std::size_t>(chunk.rank)];
            infl = infl >= (want - count) ? infl - (want - count) : 0;
        }
        SglangErrorV1 eerr{};
        if (model.kv_pages_export_async(chunk.rank, chunk.page_ids.data(), count, staging.handle,
                                        &eerr) != SGLANG_MODEL_V2_OK) {
            model.kv_staging_release(staging.handle);
            fail_staged(chunk);
            return;
        }
        auto ctx = std::make_unique<OffloadCtx>(OffloadCtx{
            this,
            chunk.rank,
            staging.handle,
            count,
            std::move(chunk.keys),
            std::move(chunk.pin_leaves),
        });
        const SglangKvStoreReqV1 sreq{
            ctx->keys.data(),
            staging.host_ptr,
            count,
            static_cast<uint32_t>(cache::dep_page_bytes),
            offload_wait_ready,
            ctx.get(),
        };
        SglangErrorV1 serr{};
        OffloadCtx* raw = ctx.release();
        if (kv.api->store_async(kv.ctx, &sreq, offload_on_done, raw, &serr) != SGLANG_KVCACHE_OK)
            complete_offload(std::unique_ptr<OffloadCtx>(raw), OffloadResult{false, 0});
    }
    void buffer_wave_pages(int rank, cache::DepPageCache& cache,
                           std::span<const cache::DepPublishedPage> pages,
                           std::span<const std::size_t> run_ends) {
        auto& pend = pending_offloads[static_cast<std::size_t>(rank)];
        std::size_t run_begin = 0;
        uint32_t added = 0;
        uint64_t dups = 0;
        const auto push_run = [&](std::size_t run_end) {
            if (run_end <= run_begin)
                return;
            const std::size_t out_begin = pend.pages.size();
            for (std::size_t i = run_begin; i < run_end; ++i) {
                if (dedup.try_mark(pages[i].ext_key))
                    pend.pages.push_back(pages[i]);
                else
                    ++dups;
            }
            if (pend.pages.size() > out_begin) {
                const int32_t leaf = pages[run_end - 1].page_id;
                cache.pin_chain(leaf);
                pend.runs.push_back(PendingRun{out_begin, pend.pages.size(), leaf});
                added += static_cast<uint32_t>(pend.pages.size() - out_begin);
            }
            run_begin = run_end;
        };
        for (const std::size_t re : run_ends)
            if (re <= pages.size())
                push_run(re);
        if (run_begin < pages.size())
            push_run(pages.size());
        if (dups != 0)
            offload_skipped.fetch_add(dups, std::memory_order_relaxed);
        if (added != 0)
            pending_buffered_pages.fetch_add(added, std::memory_order_release);
    }
    void discard_rank(int rank, cache::DepPageCache& cache) noexcept {
        auto& pend = pending_offloads[static_cast<std::size_t>(rank)];
        if (pend.pages.empty())
            return;
        const auto buffered = static_cast<uint32_t>(pend.pages.size());
        pending_buffered_pages.fetch_sub(buffered, std::memory_order_release);
        for (const auto& p : pend.pages)
            dedup.unmark(p.ext_key);
        for (const auto& run : pend.runs)
            cache.unpin_chain(run.leaf);
        pend.pages.clear();
        pend.runs.clear();
        pend.age_waves = 0;
    }
    bool should_flush_rank(const PendingRankOffload& pend,
                           const cache::DepPageCache& cache) const noexcept {
        if (pend.pages.size() >= kCoalesceMinPages || pend.age_waves >= kCoalesceMaxWaves)
            return true;
        const auto st = cache.stats();
        return st.capacity - st.pinned_pages < decode_headroom + static_cast<int>(kMaxChunkPages);
    }
    void shutdown() noexcept {
        {
            const Lock lk(mu);
            stopping.store(true, std::memory_order_release);
        }
        load_cv.notify_all();
        for (auto& w : load_workers)
            if (w.joinable())
                w.join();
        load_workers.clear();
        if (active && kv.api != nullptr && kv.ctx != nullptr) {
            SglangErrorV1 err{};
            (void)kv.api->drain(kv.ctx, 0, &err);
        }
    }
};
DepLmcache::DepLmcache(KvCacheProvider kv, DepModel& model, DepLmcacheOptions opts,
                       std::function<void()> wake_fn)
    : impl_(std::make_unique<Impl>(kv, model, opts, std::move(wake_fn))) {
}
DepLmcache::~DepLmcache() {
    shutdown();
}
bool DepLmcache::present() const noexcept {
    return impl_->present;
}
bool DepLmcache::active() const noexcept {
    return impl_->active;
}
uint32_t DepLmcache::min_load_pages() const noexcept {
    return std::max<uint32_t>(1, impl_->info.min_load_pages);
}
int DepLmcache::decode_headroom() const noexcept {
    return impl_->decode_headroom;
}
uint32_t DepLmcache::lookup_prefix_hint(std::span<const SglangKvKeyV1> keys) const noexcept {
    if (!impl_->active || keys.empty())
        return 0;
    uint32_t matched = 0;
    if (impl_->kv.api->lookup_prefix_hint(impl_->kv.ctx, keys.data(),
                                          static_cast<uint32_t>(keys.size()),
                                          &matched) != SGLANG_KVCACHE_OK)
        return 0;
    return matched;
}
void DepLmcache::record_hint_miss_pages(uint64_t pages) noexcept {
    if (pages != 0)
        impl_->load_miss_pages.fetch_add(pages, std::memory_order_relaxed);
}
void DepLmcache::submit_offload_wave(int rank, cache::DepPageCache& cache,
                                     std::span<const cache::DepPublishedPage> pages,
                                     std::span<const std::size_t> run_ends) {
    if (!impl_->active || pages.empty())
        return;
    impl_->buffer_wave_pages(rank, cache, pages, run_ends);
    auto& pend = impl_->pending_offloads[static_cast<std::size_t>(rank)];
    if (!pend.pages.empty()) {
        ++pend.age_waves;
        if (impl_->should_flush_rank(pend, cache))
            impl_->flush_rank(rank, cache);
    }
}
void DepLmcache::tick_offload_age(int rank, cache::DepPageCache& cache) {
    if (!impl_->active)
        return;
    auto& pend = impl_->pending_offloads[static_cast<std::size_t>(rank)];
    if (pend.pages.empty())
        return;
    ++pend.age_waves;
    if (impl_->should_flush_rank(pend, cache))
        impl_->flush_rank(rank, cache);
}
void DepLmcache::stage_offload_wave(int rank, cache::DepPageCache& cache,
                                    std::span<const cache::DepPublishedPage> pages,
                                    std::span<const std::size_t> run_ends,
                                    std::vector<DepStagedOffload>& out) {
    if (!impl_->active || pages.empty())
        return;
    impl_->buffer_wave_pages(rank, cache, pages, run_ends);
    auto& pend = impl_->pending_offloads[static_cast<std::size_t>(rank)];
    if (!pend.pages.empty()) {
        ++pend.age_waves;
        if (impl_->should_flush_rank(pend, cache))
            impl_->stage_rank(rank, cache, out);
    }
}
void DepLmcache::tick_offload_age_staged(int rank, cache::DepPageCache& cache,
                                         std::vector<DepStagedOffload>& out) {
    if (!impl_->active)
        return;
    auto& pend = impl_->pending_offloads[static_cast<std::size_t>(rank)];
    if (pend.pages.empty())
        return;
    ++pend.age_waves;
    if (impl_->should_flush_rank(pend, cache))
        impl_->stage_rank(rank, cache, out);
}
void DepLmcache::dispatch_offload_batch(std::vector<DepStagedOffload>& batch) {
    if (!impl_->active) {
        batch.clear();
        return;
    }
    for (auto& chunk : batch)
        impl_->dispatch_staged_chunk(chunk);
    batch.clear();
}
void DepLmcache::stage_flush_offload_rank(int rank, cache::DepPageCache& cache,
                                          std::vector<DepStagedOffload>& out) {
    if (!impl_->active)
        return;
    impl_->stage_rank(rank, cache, out);
}
void DepLmcache::flush_offload_rank(int rank, cache::DepPageCache& cache) {
    if (!impl_->active)
        return;
    impl_->flush_rank(rank, cache);
}
void DepLmcache::discard_pending_offloads(int rank, cache::DepPageCache& cache) noexcept {
    if (!impl_->active)
        return;
    impl_->discard_rank(rank, cache);
}
void DepLmcache::submit_load(DepLoadRequest req) {
    impl_->inflight_loads.fetch_add(1, std::memory_order_acq_rel);
    {
        const Lock lk(impl_->mu);
        impl_->pending_loads.push_back(std::move(req));
    }
    impl_->load_cv.notify_one();
}
void DepLmcache::drain_completions(std::vector<DepOffloadDone>& offloads_out,
                                   std::vector<DepLoadDone>& loads_out) {
    offloads_out.clear();
    loads_out.clear();
    const Lock lk(impl_->mu);
    for (const auto& d : impl_->completed_offloads) {
        auto& infl = impl_->inflight_offload_pages[static_cast<std::size_t>(d.rank)];
        infl = infl >= d.page_count ? infl - d.page_count : 0;
    }
    offloads_out.swap(impl_->completed_offloads);
    loads_out.swap(impl_->completed_loads);
    impl_->has_done.store(false, std::memory_order_release);
}
bool DepLmcache::has_completions() const noexcept {
    return impl_->has_done.load(std::memory_order_acquire);
}
bool DepLmcache::is_idle() const noexcept {
    if (impl_->pending_buffered_pages.load(std::memory_order_acquire) != 0 ||
        impl_->inflight_offloads.load(std::memory_order_acquire) != 0 ||
        impl_->inflight_loads.load(std::memory_order_acquire) != 0)
        return false;
    const Lock lk(impl_->mu);
    return impl_->pending_loads.empty() && impl_->completed_offloads.empty() &&
           impl_->completed_loads.empty();
}
void DepLmcache::drain_external(bool clear_external) {
    if (!impl_->active)
        return;
    SglangErrorV1 err{};
    if (impl_->kv.api->drain(impl_->kv.ctx, kDrainTimeoutMs, &err) != SGLANG_KVCACHE_OK)
        throw std::runtime_error(err.message[0] != '\0' ? err.message : "LMCache drain failed");
    if (clear_external) {
        SglangErrorV1 clear_err{};
        if (impl_->kv.api->clear(impl_->kv.ctx, &clear_err) != SGLANG_KVCACHE_OK)
            throw std::runtime_error(clear_err.message[0] != '\0' ? clear_err.message
                                                                  : "LMCache clear failed");
        impl_->dedup.clear();
    }
}
void DepLmcache::shutdown() noexcept {
    impl_->shutdown();
}
std::string DepLmcache::query_config_json() const {
    if (!impl_->present)
        return {};
    return query_kv_json(impl_->kv, "config");
}
std::string DepLmcache::query_metrics_json(int staging_active) const {
    if (!impl_->present)
        return {};
    const auto base = query_kv_json(impl_->kv, "metrics");
    const bool ready = impl_->kv.api->ready(impl_->kv.ctx) != 0;
    return merge_lmcache_json(base, impl_->offload_pages.load(std::memory_order_relaxed),
                              impl_->offload_skipped.load(std::memory_order_relaxed),
                              impl_->load_hit_pages.load(std::memory_order_relaxed),
                              impl_->load_miss_pages.load(std::memory_order_relaxed),
                              impl_->load_errors.load(std::memory_order_relaxed), staging_active,
                              impl_->active, ready);
}
}
