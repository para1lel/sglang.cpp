#pragma once
#include "sglang/abi/kvcache.h"
#include "sglang/inference_engine/dep_page_cache.h"
#include "sglang/inference_engine/detail/engine.h"
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>
namespace sglang::engine {
struct DepOffloadDone {
    int rank = 0;
    uint32_t page_count = 0;
    std::vector<int32_t> pin_leaves;
};
struct DepStagedOffload {
    int rank = 0;
    std::vector<uint32_t> page_ids;
    std::vector<SglangKvKeyV1> keys;
    std::vector<int32_t> pin_leaves;
};
struct DepLoadRequest {
    int rank = 0;
    cache::DepPrefix base{};
    std::vector<SglangKvKeyV1> keys;
    std::vector<int32_t> phys_ids;
    std::shared_ptr<void> job;
    std::function<bool()> is_cancelled;
};
struct DepLoadDone {
    int rank = 0;
    cache::DepPrefix base{};
    std::vector<int32_t> phys_ids;
    int loaded_pages = 0;
    bool had_error = false;
    std::shared_ptr<void> job;
};
struct DepLmcacheOptions {
    int dp_ranks = 1;
    int max_lanes = 64;
    bool prefix_cache_enabled = true;
};
class DepLmcache {
  public:
    DepLmcache(KvCacheProvider kv, DepModel& model, DepLmcacheOptions opts,
               std::function<void()> wake_fn);
    ~DepLmcache();
    DepLmcache(const DepLmcache&) = delete;
    DepLmcache& operator=(const DepLmcache&) = delete;
    DepLmcache(DepLmcache&&) = delete;
    DepLmcache& operator=(DepLmcache&&) = delete;
    bool present() const noexcept;
    bool active() const noexcept;
    uint32_t min_load_pages() const noexcept;
    int decode_headroom() const noexcept;
    uint32_t lookup_prefix_hint(std::span<const SglangKvKeyV1> keys) const noexcept;
    void record_hint_miss_pages(uint64_t pages) noexcept;
    void submit_offload_wave(int rank, cache::DepPageCache& cache,
                             std::span<const cache::DepPublishedPage> pages,
                             std::span<const std::size_t> run_ends);
    void tick_offload_age(int rank, cache::DepPageCache& cache);
    void stage_offload_wave(int rank, cache::DepPageCache& cache,
                            std::span<const cache::DepPublishedPage> pages,
                            std::span<const std::size_t> run_ends,
                            std::vector<DepStagedOffload>& out);
    void tick_offload_age_staged(int rank, cache::DepPageCache& cache,
                                 std::vector<DepStagedOffload>& out);
    void dispatch_offload_batch(std::vector<DepStagedOffload>& batch);
    void stage_flush_offload_rank(int rank, cache::DepPageCache& cache,
                                  std::vector<DepStagedOffload>& out);
    void flush_offload_rank(int rank, cache::DepPageCache& cache);
    void discard_pending_offloads(int rank, cache::DepPageCache& cache) noexcept;
    void submit_load(DepLoadRequest req);
    void drain_completions(std::vector<DepOffloadDone>& offloads_out,
                           std::vector<DepLoadDone>& loads_out);
    bool has_completions() const noexcept;
    bool is_idle() const noexcept;
    void drain_external(bool clear_external);
    void shutdown() noexcept;
    std::string query_config_json() const;
    std::string query_metrics_json(int staging_active) const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
