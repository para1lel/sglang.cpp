#pragma once
#include "sglang/core/plugin_api.h"
#include <cstdint>
#include <string>
namespace sglang::kvcache_lmcache {
struct LmcacheConfig {
    bool disabled = false;
    std::string disk_dir = "/data0/shared/dongwu.chen/tmp";
    double disk_gb = 0.0;
    double staging_gb = 2.0;
    std::string python_bin = "/data1/shared/dongwu.chen/environments/lmcache-0.5.9/bin/python";
    std::string socket_path;
    uint32_t min_load_pages = 4;
    uint32_t io_threads = 2;
    uint32_t page_bytes = 227840;
    uint32_t max_queue_depth = 64;
    uint32_t startup_timeout_ms = 30000;
    uint32_t rpc_timeout_ms = 30000;
};
LmcacheConfig parse_lmcache_config(const SglangPluginArgsV1* args);
uint64_t compute_disk_capacity_bytes(const std::string& disk_root, double override_gb);
uint64_t compute_staging_capacity_bytes(double requested_gb);
const char* lmcache_plugin_usage() noexcept;
}
