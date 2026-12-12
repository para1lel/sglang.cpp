#include "sglang/kvcache_lmcache/config.h"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <linux/magic.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/statfs.h>
#include <sys/statvfs.h>
namespace sglang::kvcache_lmcache {
namespace {
constexpr uint64_t kGiB = uint64_t{1} << 30;
constexpr uint64_t kMaxDiskSlots = 262144;
namespace fs = std::filesystem;
constexpr uint32_t kMaxIoThreads = 16;

bool match_flag(std::string_view arg, std::string_view name, int& i, int argc,
                const char* const* argv, std::string_view& out) {
    if (arg == name) {
        if (i + 1 >= argc || std::string_view(argv[i + 1]).starts_with("--"))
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

uint64_t parse_limit(FlagArg flag, uint32_t page_bytes) {
    const auto raw = flag.raw;
    double gib = 0;
    const auto [ptr, ec] = std::from_chars(raw.data(), raw.data() + raw.size(), gib);
    if (ec != std::errc{} || ptr != raw.data() + raw.size() || !std::isfinite(gib) || gib <= 0)
        throw std::invalid_argument(std::string(flag.name) + " requires positive finite GiB");
    if (gib >= 0x1p34)
        return UINT64_MAX;
    const auto bytes = static_cast<uint64_t>(gib * kGiB);
    if (bytes < lmcache_slot_bytes(page_bytes))
        throw std::invalid_argument(std::string(flag.name) + " must fit one aligned KV page");
    return bytes;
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

uint64_t read_mem_available_bytes() {
    std::ifstream in("/proc/meminfo");
    std::string line;
    constexpr std::string_view label = "MemAvailable:";
    while (std::getline(in, line)) {
        if (!line.starts_with(label))
            continue;
        const auto start = line.find_first_not_of(" \t", label.size());
        if (start == std::string::npos)
            break;
        uint64_t kib = 0;
        const auto* end = line.data() + line.size();
        const auto [ptr, ec] = std::from_chars(line.data() + start, end, kib);
        if (ec == std::errc{} && std::string_view(ptr, end) == " kB" && kib <= UINT64_MAX / 1024)
            return kib * 1024;
        break;
    }
    throw std::runtime_error("LMCache cannot determine MemAvailable from /proc/meminfo");
}

uint64_t read_cgroup_bytes(const fs::path& path, bool allow_max = false) {
    std::ifstream input(path);
    std::string value;
    if (std::getline(input, value)) {
        if (allow_max && value == "max")
            return UINT64_MAX;
        uint64_t bytes = 0;
        const auto* end = value.data() + value.size();
        const auto [ptr, ec] = std::from_chars(value.data(), end, bytes);
        if (ec == std::errc{} && ptr == end)
            return bytes;
    }
    throw std::runtime_error("LMCache cannot read memory accounting from " + path.string());
}

bool has_memory_controller(std::string_view names) {
    for (;;) {
        const size_t sep = names.find(',');
        if (names.substr(0, sep) == "memory")
            return true;
        if (sep == std::string_view::npos)
            return false;
        names.remove_prefix(sep + 1);
    }
}

struct CgroupMount {
    fs::path root;
    fs::path directory;
};

CgroupMount memory_mount(bool unified) {
    std::ifstream mounts("/proc/self/mountinfo");
    std::string line;
    while (std::getline(mounts, line)) {
        const auto sep = line.find(" - cgroup");
        if (sep == std::string::npos)
            continue;
        std::istringstream fields(line.substr(sep + 3));
        std::string type;
        std::string source;
        std::string options;
        if (!(fields >> type >> source >> options) || type != (unified ? "cgroup2" : "cgroup") ||
            (!unified && !has_memory_controller(options)))
            continue;
        std::istringstream paths(line);
        std::string ignored;
        std::string root;
        std::string directory;
        if (paths >> ignored >> ignored >> ignored >> root >> directory)
            return {root, directory};
    }
    throw std::runtime_error("LMCache cannot locate the memory cgroup mount");
}

uint64_t cgroup_headroom(const fs::path& group, bool unified) {
    const auto mount = memory_mount(unified);
    const auto relative = group.lexically_relative(mount.root);
    if (relative.empty() || *relative.begin() == "..")
        throw std::runtime_error("LMCache cannot resolve the memory cgroup path");
    auto dir = relative == "." ? mount.directory : mount.directory / relative;
    if (!fs::is_directory(dir))
        throw std::runtime_error("LMCache cannot access " + dir.string());
    const char* limit_name = unified ? "memory.max" : "memory.limit_in_bytes";
    const char* usage_name = unified ? "memory.current" : "memory.usage_in_bytes";
    uint64_t headroom = UINT64_MAX;
    for (;;) {
        const auto limit_path = dir / limit_name;
        if (!unified || fs::exists(limit_path)) {
            const auto limit = read_cgroup_bytes(limit_path, unified);
            if (limit != UINT64_MAX) {
                const auto usage = read_cgroup_bytes(dir / usage_name);
                headroom = std::min(headroom, limit > usage ? limit - usage : uint64_t{0});
            }
        }
        if (dir == mount.directory)
            return headroom;
        dir = dir.parent_path();
    }
}

uint64_t available_ram() {
    uint64_t available = read_mem_available_bytes();
    std::ifstream cgroups("/proc/self/cgroup");
    std::string line;
    while (std::getline(cgroups, line)) {
        const std::string_view entry(line);
        const auto first = entry.find(':');
        const auto last = entry.find(':', first + 1);
        if (first == std::string_view::npos || last == std::string_view::npos)
            throw std::runtime_error("LMCache cannot parse /proc/self/cgroup");
        const auto names = entry.substr(first + 1, last - first - 1);
        if (names.empty() || has_memory_controller(names)) {
            const auto headroom = cgroup_headroom(entry.substr(last + 1), names.empty());
            available = std::min(available, headroom);
        }
    }
    if (!cgroups.eof())
        throw std::runtime_error("LMCache cannot read /proc/self/cgroup");
    return available;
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
        } else if (arg.substr(0, arg.find('=')) == "--lmcache-staging-gb") {
            throw std::invalid_argument(
                "--lmcache-staging-gb is retired. Use --lmcache-dram-gb for the DRAM pool");
        } else if (match_flag(arg, "--lmcache-dram-gb", i, args->argc, args->argv, val)) {
            cfg.dram_limit_bytes = parse_limit({"--lmcache-dram-gb", val}, cfg.page_bytes);
        } else if (match_flag(arg, "--lmcache-disk-gb", i, args->argc, args->argv, val)) {
            cfg.disk_limit_bytes = parse_limit({"--lmcache-disk-gb", val}, cfg.page_bytes);
        } else if (match_flag(arg, "--lmcache-disk-dir", i, args->argc, args->argv, val)) {
            if (val.empty())
                throw std::invalid_argument("--lmcache-disk-dir must not be empty");
            cfg.disk_dir = std::string(val);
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

uint64_t shm_available_bytes() {
    struct statfs fs_info{};
    struct statvfs space{};
    if (::statfs("/dev/shm", &fs_info) != 0 || fs_info.f_type != TMPFS_MAGIC ||
        ::statvfs("/dev/shm", &space) != 0 || space.f_frsize == 0 ||
        space.f_bavail > UINT64_MAX / space.f_frsize)
        throw std::runtime_error("LMCache requires an accessible tmpfs at /dev/shm");
    return space.f_bavail * space.f_frsize;
}

DramBudget dram_budget(const LmcacheConfig& cfg, uint64_t mem_bytes, uint64_t shm_bytes) {
    const auto reserve = std::min(kGiB, shm_bytes / 20);
    const auto limit = std::min({mem_bytes / 2, shm_bytes - reserve, cfg.dram_limit_bytes});
    const auto capacity = limit / kLmcacheAlignment * kLmcacheAlignment;
    const auto slot = lmcache_slot_bytes(cfg.page_bytes);
    if (slot == 0 || capacity < slot)
        throw std::runtime_error(
            "LMCache has insufficient RAM or /dev/shm for one aligned KV page");
    return {mem_bytes, shm_bytes, capacity};
}

DramBudget startup_dram_budget(const LmcacheConfig& cfg) {
    const auto mem_bytes = available_ram();
    return dram_budget(cfg, mem_bytes, shm_available_bytes());
}

uint64_t lmcache_slot_bytes(uint32_t page_bytes) noexcept {
    const uint64_t bytes = page_bytes;
    return (bytes + kLmcacheAlignment - 1) / kLmcacheAlignment * kLmcacheAlignment;
}

DiskBudget disk_budget(const LmcacheConfig& cfg, uint64_t available_bytes) {
    const auto limit = std::min(available_bytes / 2, cfg.disk_limit_bytes);
    const auto slot = lmcache_slot_bytes(cfg.page_bytes);
    if (slot == 0 || limit < slot)
        throw std::runtime_error("LMCache has insufficient disk space for one aligned KV page");
    return {available_bytes, std::min(limit / slot, kMaxDiskSlots) * slot};
}

DiskBudget startup_disk_budget(const LmcacheConfig& cfg, int directory_fd) {
    struct statfs fs_info{};
    struct statvfs space{};
    if (::fstatfs(directory_fd, &fs_info) != 0 || fs_info.f_type == TMPFS_MAGIC ||
        fs_info.f_type == RAMFS_MAGIC || ::fstatvfs(directory_fd, &space) != 0 ||
        space.f_frsize == 0 || space.f_bavail > UINT64_MAX / space.f_frsize)
        throw std::runtime_error("LMCache requires a disk filesystem at " + cfg.disk_dir);
    return disk_budget(cfg, space.f_bavail * space.f_frsize);
}

const char* lmcache_plugin_usage() noexcept {
    return "  --lmcache-disable             Disable standalone LMCache external KV pool\n"
           "  --lmcache-dram-gb <float>     Limit DRAM in GiB (at most half available RAM, "
           "reserving 5% of free /dev/shm up to 1 GiB)\n"
           "  --lmcache-disk-dir <path>     Disk root (default /data0/shared/dongwu.chen/tmp)\n"
           "  --lmcache-disk-gb <float>     Limit disk in GiB (at most half available disk "
           "space and 262144 slots)\n"
           "  --lmcache-python <path>       Python binary for standalone LMCache v0.5.9\n"
           "  --lmcache-socket <path>       Override AF_UNIX control socket path\n"
           "  --lmcache-min-load-pages <n>  Minimum prefix pages to load (default 4)\n"
           "  --lmcache-io-threads <n>      Async store/load worker threads (default 2)\n";
}
}
