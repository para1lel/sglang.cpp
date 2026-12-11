#include "sglang/kvcache_lmcache/config.h"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/statvfs.h>
namespace sglang::kvcache_lmcache {
namespace {
constexpr uint64_t kGiB = uint64_t{1} << 30;
constexpr uint64_t kAlignBytes = uint64_t{4096};
constexpr uint64_t kMinStagingBytes = uint64_t{64} << 20;
constexpr uint64_t kMinDiskBytes = uint64_t{64} << 20;
constexpr uint32_t kMaxIoThreads = 16;

bool match_flag(std::string_view arg, std::string_view name, int& i, int argc,
                const char* const* argv, std::string_view& out) {
    if (arg == name) {
        if (i + 1 >= argc)
            throw std::invalid_argument(std::string("Missing value for ") + std::string(name));
        out = argv[++i];
        return true;
    }
    if (arg.size() > name.size() && arg.starts_with(name) && arg[name.size()] == '=') {
        out = arg.substr(name.size() + 1);
        return true;
    }
    return false;
}

struct FlagArg {
    std::string_view name;
    std::string_view raw;
};

struct U32Bounds {
    uint32_t lo;
    uint32_t hi;
};

double parse_double(FlagArg flag, bool allow_zero) {
    const std::string s(flag.raw);
    char* end = nullptr;
    const double val = std::strtod(s.c_str(), &end);
    if (end == s.c_str() || *end != '\0' || !std::isfinite(val) ||
        (allow_zero ? val < 0.0 : val <= 0.0))
        throw std::invalid_argument(std::string("Invalid numeric value for ") +
                                    std::string(flag.name));
    return val;
}

uint32_t parse_u32(FlagArg flag, U32Bounds bounds) {
    uint32_t val = 0;
    const auto [ptr, ec] = std::from_chars(flag.raw.data(), flag.raw.data() + flag.raw.size(), val);
    if (ec != std::errc{} || ptr != flag.raw.data() + flag.raw.size() || val < bounds.lo ||
        val > bounds.hi)
        throw std::invalid_argument(std::string("Invalid integer value for ") +
                                    std::string(flag.name));
    return val;
}

bool parse_bool_str(FlagArg flag) {
    if (flag.raw == "1" || flag.raw == "true" || flag.raw == "yes" || flag.raw == "on")
        return true;
    if (flag.raw == "0" || flag.raw == "false" || flag.raw == "no" || flag.raw == "off")
        return false;
    throw std::invalid_argument(std::string("Invalid boolean value for ") + std::string(flag.name));
}

uint64_t statvfs_available(const std::filesystem::path& target) {
    std::error_code ec;
    auto probe = target;
    while (!probe.empty() && !std::filesystem::exists(probe, ec)) {
        auto parent = probe.parent_path();
        if (parent == probe)
            break;
        probe = std::move(parent);
    }
    if (probe.empty())
        probe = "/";
    struct statvfs st{};
    if (statvfs(probe.c_str(), &st) != 0)
        throw std::runtime_error("statvfs failed for " + probe.string());
    return static_cast<uint64_t>(st.f_bavail) * static_cast<uint64_t>(st.f_frsize);
}

uint64_t read_mem_available_bytes() {
    std::ifstream in("/proc/meminfo");
    std::string line;
    while (std::getline(in, line)) {
        if (!line.starts_with("MemAvailable:"))
            continue;
        const std::size_t pos = line.find_first_of("0123456789");
        if (pos == std::string::npos)
            break;
        uint64_t kb = 0;
        const auto [ptr, ec] = std::from_chars(line.data() + pos, line.data() + line.size(), kb);
        if (ec == std::errc{})
            return kb * uint64_t{1024};
    }
    return uint64_t{0};
}
}

LmcacheConfig parse_lmcache_config(const SglangPluginArgsV1* args) {
    LmcacheConfig cfg;
    if (args == nullptr || args->argv == nullptr || args->argc <= 0)
        return cfg;
    for (int i = 0; i < args->argc; ++i) {
        const std::string_view arg(args->argv[i]);
        std::string_view val;
        if (arg == "--lmcache-disable") {
            cfg.disabled = true;
        } else if (arg.starts_with("--lmcache-disable=")) {
            cfg.disabled = parse_bool_str({"--lmcache-disable", arg.substr(18)});
        } else if (match_flag(arg, "--lmcache-disk-dir", i, args->argc, args->argv, val)) {
            if (val.empty())
                throw std::invalid_argument("--lmcache-disk-dir must not be empty");
            cfg.disk_dir = std::string(val);
        } else if (match_flag(arg, "--lmcache-disk-gb", i, args->argc, args->argv, val)) {
            cfg.disk_gb = parse_double({"--lmcache-disk-gb", val}, true);
        } else if (match_flag(arg, "--lmcache-staging-gb", i, args->argc, args->argv, val)) {
            cfg.staging_gb = parse_double({"--lmcache-staging-gb", val}, false);
        } else if (match_flag(arg, "--lmcache-python", i, args->argc, args->argv, val)) {
            if (val.empty())
                throw std::invalid_argument("--lmcache-python must not be empty");
            cfg.python_bin = std::string(val);
        } else if (match_flag(arg, "--lmcache-socket", i, args->argc, args->argv, val)) {
            cfg.socket_path = std::string(val);
        } else if (match_flag(arg, "--lmcache-min-load-pages", i, args->argc, args->argv, val)) {
            cfg.min_load_pages = parse_u32({"--lmcache-min-load-pages", val}, {1, 65536});
        } else if (match_flag(arg, "--lmcache-io-threads", i, args->argc, args->argv, val)) {
            cfg.io_threads = parse_u32({"--lmcache-io-threads", val}, {1, kMaxIoThreads});
        }
    }
    return cfg;
}

uint64_t compute_disk_capacity_bytes(const std::string& disk_root, double override_gb) {
    const uint64_t avail = statvfs_available(disk_root);
    const uint64_t half_avail = avail / uint64_t{2};
    uint64_t cap = half_avail;
    if (override_gb > 0.0) {
        const double raw = std::floor(override_gb * static_cast<double>(kGiB));
        const auto req = static_cast<uint64_t>(std::max(0.0, raw));
        cap = std::min(req, avail);
        cap = (cap / kAlignBytes) * kAlignBytes;
        constexpr uint64_t kFloorBytes = uint64_t{1} << 20;
        if (cap < kFloorBytes && avail >= kFloorBytes)
            cap = kFloorBytes;
        return cap;
    }
    cap = (cap / kAlignBytes) * kAlignBytes;
    if (cap < kMinDiskBytes && avail >= kMinDiskBytes)
        cap = kMinDiskBytes;
    return cap;
}

uint64_t compute_staging_capacity_bytes(double requested_gb) {
    const double req_raw = std::floor(requested_gb * static_cast<double>(kGiB));
    uint64_t cap = static_cast<uint64_t>(std::max(0.0, req_raw));
    const uint64_t shm_avail = statvfs_available("/dev/shm");
    const uint64_t shm_limit = shm_avail / uint64_t{4};
    cap = std::min(cap, shm_limit);
    const uint64_t mem_avail = read_mem_available_bytes();
    if (mem_avail > 0) {
        const uint64_t mem_limit = mem_avail / uint64_t{10};
        cap = std::min(cap, mem_limit);
    }
    cap = (cap / kAlignBytes) * kAlignBytes;
    if (cap < kMinStagingBytes && shm_limit >= kMinStagingBytes)
        cap = kMinStagingBytes;
    return cap;
}

const char* lmcache_plugin_usage() noexcept {
    return "  --lmcache-disable             Disable standalone LMCache external KV pool\n"
           "  --lmcache-disk-dir <path>     Parent dir for per-run L2 disk cache\n"
           "  --lmcache-disk-gb <float>     Override L2 disk cap in GiB (0 = free/2)\n"
           "  --lmcache-staging-gb <float>  Transient POSIX SHM bounce buffer in GiB (default 2)\n"
           "  --lmcache-python <path>       Python binary for standalone LMCache v0.5.9\n"
           "  --lmcache-socket <path>       Override AF_UNIX control socket path\n"
           "  --lmcache-min-load-pages <n>  Minimum prefix pages to load from L2 (default 4)\n"
           "  --lmcache-io-threads <n>      Async store/load worker threads (default 2)\n";
}
}
