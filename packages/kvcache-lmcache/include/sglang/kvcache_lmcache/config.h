#pragma once
#include "sglang/core/plugin_api.h"
#include <cstdint>
#include <string>
namespace sglang::kvcache_lmcache {
inline constexpr uint32_t kLmcacheAlignment = 4096;
struct DramBudget {
    uint64_t mem_available_bytes = 0;
    uint64_t shm_available_bytes = 0;
    uint64_t capacity_bytes = 0;
};
struct DiskBudget {
    uint64_t available_bytes = 0;
    uint64_t capacity_bytes = 0;
};
struct LmcacheConfig {
    bool disabled = false;
    uint64_t dram_limit_bytes = UINT64_MAX;
    std::string disk_dir = "/data0/shared/dongwu.chen/tmp";
    uint64_t disk_limit_bytes = UINT64_MAX;
    std::string python_bin = "/data1/shared/dongwu.chen/environments/lmcache-0.5.9/bin/python";
    std::string socket_path;
    uint32_t min_load_pages = 4;
    uint32_t io_threads = 2;
    uint32_t page_bytes = 227840;
    uint32_t max_queue_depth = 128;
    uint32_t startup_timeout_ms = 30000;
    uint32_t rpc_timeout_ms = 30000;
};
LmcacheConfig parse_lmcache_config(const SglangPluginArgsV1* args);
DramBudget dram_budget(const LmcacheConfig& cfg, uint64_t mem_bytes, uint64_t shm_bytes);
DiskBudget disk_budget(const LmcacheConfig& cfg, uint64_t available_bytes);
DramBudget startup_dram_budget(const LmcacheConfig& cfg);
DiskBudget startup_disk_budget(const LmcacheConfig& cfg, int directory_fd);
uint64_t lmcache_slot_bytes(uint32_t page_bytes) noexcept;
uint64_t shm_available_bytes();
const char* lmcache_plugin_usage() noexcept;
}
