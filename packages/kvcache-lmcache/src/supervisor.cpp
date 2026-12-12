#include "sglang/kvcache_lmcache/supervisor.h"
#include "sglang/json.h"
#include "sglang/kvcache_lmcache/protocol.h"
#include <algorithm>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <random>
#include <sstream>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>
namespace sglang::kvcache_lmcache {
namespace {
namespace fs = std::filesystem;
constexpr double kGiB = 1073741824.0;
constexpr const char* kPrefix = "sglang-lmcache-";
constexpr const char* kBridgeFile = "sglang_lmcache_v059.py";
constexpr uint32_t kStopTimeoutMs = 5000;
constexpr uint32_t kPollIntervalMs = 25;

using PrctlFn = int (*)(int, unsigned long, unsigned long, unsigned long, unsigned long);
using CloseRangeFn = int (*)(unsigned int, unsigned int, unsigned int);

struct SessionPaths {
    std::string session_dir;
    std::string data_dir;
    std::string shm_name;
    std::FILE* lock_fp = nullptr;
};

struct WaitTarget {
    pid_t pid = -1;
    std::string socket_path;
    std::string log_path;
    uint32_t timeout_ms = 0;
};

std::string random_hex(size_t num_bytes) {
    std::vector<uint8_t> buf(num_bytes, 0);
    std::ifstream urandom("/dev/urandom", std::ios::binary);
    bool filled = false;
    if (urandom) {
        urandom.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(num_bytes));
        filled = (urandom.gcount() == static_cast<std::streamsize>(num_bytes));
    }
    if (!filled) {
        std::random_device rd;
        for (auto& b : buf)
            b = static_cast<uint8_t>(rd() & 0xFFU);
    }
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(num_bytes * 2);
    for (const uint8_t b : buf) {
        out.push_back(kHex[b >> 4]);
        out.push_back(kHex[b & 0x0FU]);
    }
    return out;
}

std::string format_gb(uint64_t bytes) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4) << (static_cast<double>(bytes) / kGiB);
    return oss.str();
}

bool parse_session_pid(std::string_view name, pid_t& pid_out) {
    const std::string_view pfx(kPrefix);
    if (!name.starts_with(pfx))
        return false;
    const std::string_view rest = name.substr(pfx.size());
    const size_t dash = rest.find('-');
    if (dash == std::string_view::npos || dash == 0)
        return false;
    const std::string_view num = rest.substr(0, dash);
    int64_t val = 0;
    const auto [ptr, ec] = std::from_chars(num.data(), num.data() + num.size(), val);
    if (ec != std::errc{} || ptr != num.data() + num.size() || val <= 1)
        return false;
    pid_out = static_cast<pid_t>(val);
    return true;
}

void sweep_dead_sessions(const fs::path& root) {
    std::error_code ec;
    if (!fs::is_directory(root, ec))
        return;
    for (const auto& entry : fs::directory_iterator(root, ec)) {
        if (!entry.is_directory(ec))
            continue;
        const std::string name = entry.path().filename().string();
        pid_t owner_pid = -1;
        if (!parse_session_pid(name, owner_pid))
            continue;
        if (::kill(owner_pid, 0) == 0 || errno != ESRCH)
            continue;
        const fs::path lock_path = entry.path() / "pid.lock";
        if (FILE* fp = std::fopen(lock_path.c_str(), "r+be"); fp != nullptr) {
            const bool locked = (::flock(::fileno(fp), LOCK_EX | LOCK_NB) == 0);
            (void)std::fclose(fp);
            if (!locked)
                continue;
        }
        std::string shm_tag = name;
        std::replace(shm_tag.begin(), shm_tag.end(), '-', '_');
        (void)::shm_unlink(("/" + shm_tag).c_str());
        fs::remove_all(entry.path(), ec);
    }
}

std::string resolve_tools_dir() {
    std::vector<fs::path> candidates;
    Dl_info dl_info{};
    if (::dladdr(reinterpret_cast<const void*>(&resolve_tools_dir), &dl_info) != 0 &&
        dl_info.dli_fname != nullptr) {
        const fs::path so_dir = fs::path(dl_info.dli_fname).parent_path();
        candidates.push_back(so_dir);
        candidates.push_back(so_dir / "tools");
        candidates.push_back(so_dir / "../packages/kvcache-lmcache");
        candidates.push_back(so_dir / "../share/sglang/kvcache-lmcache");
        candidates.push_back(so_dir / "../../../packages/kvcache-lmcache/tools");
    }
    std::error_code ec;
    const fs::path cwd = fs::current_path(ec);
    if (!ec)
        candidates.push_back(cwd / "packages/kvcache-lmcache/tools");
    for (const auto& dir : candidates) {
        if (fs::is_regular_file(dir / kBridgeFile, ec))
            return fs::weakly_canonical(dir, ec).string();
    }
    return {};
}

std::string build_l2_adapter_json(const std::string& data_dir, uint64_t disk_cap_bytes) {
    std::string out = R"({"type":"fs_native","base_path":)";
    json::append_quoted(out, data_dir);
    out += R"(,"use_odirect":true,"num_workers":4,"num_read_workers":64,"max_capacity_gb":)";
    out += format_gb(disk_cap_bytes);
    out += R"(,"eviction":{"eviction_policy":"LRU"}})";
    return out;
}

std::string build_server_module_json(const std::string& socket_path, const std::string& data_dir,
                                     uint32_t page_bytes) {
    std::string out = R"({"module_path":"sglang_lmcache_v059","config":{"socket_path":)";
    json::append_quoted(out, socket_path);
    out += R"(,"disk_dir":)";
    json::append_quoted(out, data_dir);
    out += R"(,"model_name":"deepseek-v41","page_bytes":)";
    out += std::to_string(page_bytes);
    out += "}}";
    return out;
}

std::vector<std::string> build_child_env(const std::string& tools_dir, const std::string& api_key) {
    std::vector<std::string> env;
    std::string old_pypath;
    if (environ != nullptr) {
        for (const char* const* p = environ; *p != nullptr; ++p) {
            const std::string_view item(*p);
            if (item.starts_with("CUDA_VISIBLE_DEVICES=") || item.starts_with("LMCACHE_API_KEY="))
                continue;
            if (item.starts_with("PYTHONPATH=")) {
                old_pypath = std::string(item.substr(11));
                continue;
            }
            env.emplace_back(item);
        }
    }
    env.emplace_back("CUDA_VISIBLE_DEVICES=");
    env.emplace_back("LMCACHE_API_KEY=" + api_key);
    env.emplace_back(old_pypath.empty() ? ("PYTHONPATH=" + tools_dir)
                                        : ("PYTHONPATH=" + tools_dir + ":" + old_pypath));
    return env;
}

std::vector<std::string> build_child_argv(const LmcacheConfig& cfg, const std::string& shm_name,
                                          uint64_t staging_bytes, const std::string& l2_json,
                                          const std::string& mod_json) {
    return {
        cfg.python_bin,
        "-m",
        "lmcache.v1.multiprocess.server",
        "--transport",
        "grpc",
        "--host",
        "127.0.0.1",
        "--port",
        "0",
        "--no-run-script-api-enabled",
        "--disable-metrics",
        "--kv-event-log-size",
        "0",
        "--supported-transfer-mode",
        "engine_driven",
        "--no-l1-use-lazy",
        "--shm-name",
        shm_name,
        "--l1-size-gb",
        format_gb(staging_bytes),
        "--l1-align-bytes",
        "4096",
        "--l2-store-policy",
        "skip_l1",
        "--l2-prefetch-policy",
        "skip_l1",
        "--eviction-policy",
        "LRU",
        "--l2-adapter",
        l2_json,
        "--server-module",
        mod_json,
    };
}

std::string read_log_tail(const std::string& log_path) {
    std::ifstream in(log_path);
    if (!in)
        return {};
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (text.size() > 360)
        text = text.substr(text.size() - 360);
    return text;
}

void close_fds_from(int min_fd, CloseRangeFn close_range_fn, int max_fd) noexcept {
    if (close_range_fn != nullptr &&
        close_range_fn(static_cast<unsigned int>(min_fd), ~0U, 0U) == 0)
        return;
    for (int fd = min_fd; fd < max_fd; ++fd)
        ::close(fd);
}

pid_t spawn_child(const std::string& python_bin, std::vector<std::string>& argv_s,
                  std::vector<std::string>& env_s, const std::string& log_path, std::string& err) {
    std::vector<char*> argv_p;
    argv_p.reserve(argv_s.size() + 1);
    for (auto& s : argv_s)
        argv_p.push_back(s.data());
    argv_p.push_back(nullptr);
    std::vector<char*> env_p;
    env_p.reserve(env_s.size() + 1);
    for (auto& s : env_s)
        env_p.push_back(s.data());
    env_p.push_back(nullptr);
    const auto prctl_fn = reinterpret_cast<PrctlFn>(::dlsym(RTLD_DEFAULT, "prctl"));
    const auto close_range_fn =
        reinterpret_cast<CloseRangeFn>(::dlsym(RTLD_DEFAULT, "close_range"));
    long raw_max_fd = ::sysconf(_SC_OPEN_MAX);
    if (raw_max_fd < 3 || raw_max_fd > 65536)
        raw_max_fd = 4096;
    const int max_fd = static_cast<int>(raw_max_fd);
    const pid_t parent_pid = ::getpid();
    const pid_t child = ::fork();
    if (child < 0) {
        err = std::string("fork() failed: ") + std::strerror(errno);
        return -1;
    }
    if (child == 0) {
        sigset_t empty{};
        sigemptyset(&empty);
        (void)::sigprocmask(SIG_SETMASK, &empty, nullptr);
        (void)::signal(SIGTERM, SIG_DFL);
        (void)::signal(SIGINT, SIG_DFL);
        (void)::signal(SIGHUP, SIG_DFL);
        (void)::signal(SIGPIPE, SIG_DFL);
        if (prctl_fn != nullptr)
            (void)prctl_fn(PR_SET_PDEATHSIG, static_cast<unsigned long>(SIGTERM), 0UL, 0UL, 0UL);
        if (::getppid() != parent_pid)
            ::_exit(127);
        const int log_fd = ::creat(log_path.c_str(), 0600);
        if (log_fd >= 0) {
            (void)::dup2(log_fd, STDOUT_FILENO);
            (void)::dup2(log_fd, STDERR_FILENO);
            if (log_fd > STDERR_FILENO)
                ::close(log_fd);
        }
        close_fds_from(3, close_range_fn, max_fd);
        ::execve(python_bin.c_str(), argv_p.data(), env_p.data());
        ::_exit(127);
    }
    return child;
}

bool create_session_dir(const std::string& root, SessionPaths& out, std::string& err) {
    std::error_code ec;
    fs::create_directories(root, ec);
    if (ec) {
        err = "Failed to create LMCache disk root " + root + ": " + ec.message();
        return false;
    }
    sweep_dead_sessions(root);
    const pid_t self = ::getpid();
    const std::string tag = std::to_string(self) + "-" + random_hex(6);
    out.session_dir = (fs::path(root) / (std::string(kPrefix) + tag)).string();
    out.data_dir = (fs::path(out.session_dir) / "data").string();
    if (::mkdir(out.session_dir.c_str(), 0700) != 0) {
        err = "mkdir(" + out.session_dir + ") failed: " + std::strerror(errno);
        return false;
    }
    if (::mkdir(out.data_dir.c_str(), 0700) != 0) {
        err = "mkdir(" + out.data_dir + ") failed: " + std::strerror(errno);
        return false;
    }
    const std::string lock_path = (fs::path(out.session_dir) / "pid.lock").string();
    std::FILE* fp = std::fopen(lock_path.c_str(), "wbe");
    if (fp == nullptr) {
        err = "Failed to create session PID file: " + std::string(std::strerror(errno));
        return false;
    }
    (void)::chmod(lock_path.c_str(), 0600);
    if (::flock(::fileno(fp), LOCK_EX | LOCK_NB) != 0) {
        (void)std::fclose(fp);
        err = "Failed to lock session PID file: " + std::string(std::strerror(errno));
        return false;
    }
    const std::string pid_str = std::to_string(self) + "\n";
    (void)std::fwrite(pid_str.data(), 1, pid_str.size(), fp);
    (void)std::fflush(fp);
    out.lock_fp = fp;
    out.shm_name = "sglang_lmcache_" + tag;
    std::replace(out.shm_name.begin(), out.shm_name.end(), '-', '_');
    return true;
}

bool wait_for_daemon(const WaitTarget& target, HelloInfo& hello_out, std::string& err) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(target.timeout_ms);
    std::string last_err = "Timed out waiting for LMCache daemon";
    while (std::chrono::steady_clock::now() < deadline) {
        int wstatus = 0;
        const pid_t r = ::waitpid(target.pid, &wstatus, WNOHANG);
        if (r == target.pid) {
            err = "LMCache daemon exited during startup (status=" + std::to_string(wstatus) +
                  "): " + read_log_tail(target.log_path);
            return false;
        }
        UnixClient probe;
        if (probe.connect(target.socket_path, 500, last_err) && probe.hello(hello_out, last_err))
            return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(kPollIntervalMs));
    }
    err = last_err + " | log: " + read_log_tail(target.log_path);
    return false;
}
}

DaemonSupervisor::DaemonSupervisor() = default;

DaemonSupervisor::~DaemonSupervisor() {
    stop();
}

bool DaemonSupervisor::start(const LmcacheConfig& cfg, std::string& err) {
    stop();
    if (::access(cfg.python_bin.c_str(), X_OK) != 0) {
        err = "LMCache Python executable not found or not executable: " + cfg.python_bin;
        return false;
    }
    const std::string tools_dir = resolve_tools_dir();
    if (tools_dir.empty()) {
        err = "Could not locate sglang_lmcache_v059.py";
        return false;
    }
    try {
        disk_cap_bytes_ = compute_disk_capacity_bytes(cfg.disk_dir, cfg.disk_gb);
        staging_cap_bytes_ = compute_staging_capacity_bytes(cfg.staging_gb);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    SessionPaths paths;
    if (!create_session_dir(cfg.disk_dir, paths, err)) {
        session_dir_ = std::move(paths.session_dir);
        lock_fp_ = paths.lock_fp;
        stop();
        return false;
    }
    session_dir_ = std::move(paths.session_dir);
    data_dir_ = std::move(paths.data_dir);
    shm_name_ = std::move(paths.shm_name);
    lock_fp_ = paths.lock_fp;
    socket_path_ =
        cfg.socket_path.empty() ? (fs::path(session_dir_) / "ctrl.sock").string() : cfg.socket_path;
    if (socket_path_.empty() || socket_path_.size() >= sizeof(sockaddr_un{}.sun_path)) {
        err = "LMCache AF_UNIX socket path is empty or exceeds sun_path limit: " + socket_path_;
        stop();
        return false;
    }
    owns_socket_ = true;
    const std::string log_path = (fs::path(session_dir_) / "lmcache.log").string();
    const std::string l2_json = build_l2_adapter_json(data_dir_, disk_cap_bytes_);
    const std::string mod_json = build_server_module_json(socket_path_, data_dir_, cfg.page_bytes);
    auto argv_s = build_child_argv(cfg, shm_name_, staging_cap_bytes_, l2_json, mod_json);
    auto env_s = build_child_env(tools_dir, random_hex(16));
    pid_ = spawn_child(cfg.python_bin, argv_s, env_s, log_path, err);
    if (pid_ < 0) {
        stop();
        return false;
    }
    HelloInfo hello;
    if (!wait_for_daemon({pid_, socket_path_, log_path, cfg.startup_timeout_ms}, hello, err)) {
        stop();
        return false;
    }
    if (hello.shm_name.empty() || hello.pool_size == 0) {
        err = "LMCache daemon reported empty POSIX SHM pool";
        stop();
        return false;
    }
    std::string posix_shm = hello.shm_name;
    if (!posix_shm.starts_with('/'))
        posix_shm.insert(posix_shm.begin(), '/');
    shm_name_ = posix_shm;
    const int shm_fd = ::shm_open(shm_name_.c_str(), O_RDWR | O_CLOEXEC, 0);
    if (shm_fd < 0) {
        err = "shm_open(" + shm_name_ + ") failed: " + std::strerror(errno);
        stop();
        return false;
    }
    void* mapped = ::mmap(nullptr, static_cast<size_t>(hello.pool_size), PROT_READ | PROT_WRITE,
                          MAP_SHARED, shm_fd, 0);
    ::close(shm_fd);
    if (mapped == MAP_FAILED) {
        err = std::string("mmap POSIX SHM failed: ") + std::strerror(errno);
        stop();
        return false;
    }
    shm_ptr_ = static_cast<uint8_t*>(mapped);
    shm_size_ = static_cast<size_t>(hello.pool_size);
    return true;
}

void DaemonSupervisor::unmap_shm() noexcept {
    if (shm_ptr_ != nullptr && shm_size_ > 0)
        (void)::munmap(shm_ptr_, shm_size_);
    shm_ptr_ = nullptr;
    shm_size_ = 0;
}

void DaemonSupervisor::terminate_child() noexcept {
    if (pid_ <= 0)
        return;
    int wstatus = 0;
    if (::waitpid(pid_, &wstatus, WNOHANG) == pid_) {
        pid_ = -1;
        return;
    }
    (void)::kill(pid_, SIGTERM);
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(kStopTimeoutMs);
    while (std::chrono::steady_clock::now() < deadline) {
        if (::waitpid(pid_, &wstatus, WNOHANG) == pid_) {
            pid_ = -1;
            return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(kPollIntervalMs));
    }
    (void)::kill(pid_, SIGKILL);
    (void)::waitpid(pid_, &wstatus, 0);
    pid_ = -1;
}

void DaemonSupervisor::cleanup_files() noexcept {
    if (!shm_name_.empty()) {
        std::string posix_shm = shm_name_;
        if (!posix_shm.starts_with('/'))
            posix_shm.insert(posix_shm.begin(), '/');
        (void)::shm_unlink(posix_shm.c_str());
        shm_name_.clear();
    }
    if (owns_socket_ && !socket_path_.empty())
        (void)::unlink(socket_path_.c_str());
    owns_socket_ = false;
    socket_path_.clear();
    if (lock_fp_ != nullptr) {
        (void)std::fclose(lock_fp_);
        lock_fp_ = nullptr;
    }
    if (!session_dir_.empty()) {
        std::error_code ec;
        fs::remove_all(session_dir_, ec);
        session_dir_.clear();
    }
    data_dir_.clear();
}

void DaemonSupervisor::stop() noexcept {
    unmap_shm();
    terminate_child();
    cleanup_files();
}

bool DaemonSupervisor::alive() const noexcept {
    if (pid_ <= 0)
        return false;
    return ::kill(pid_, 0) == 0;
}

uint8_t* DaemonSupervisor::shm_data() const noexcept {
    return shm_ptr_;
}

size_t DaemonSupervisor::shm_size() const noexcept {
    return shm_size_;
}

const std::string& DaemonSupervisor::socket_path() const noexcept {
    return socket_path_;
}

const std::string& DaemonSupervisor::session_dir() const noexcept {
    return session_dir_;
}

const std::string& DaemonSupervisor::disk_data_dir() const noexcept {
    return data_dir_;
}

const std::string& DaemonSupervisor::shm_name() const noexcept {
    return shm_name_;
}

pid_t DaemonSupervisor::child_pid() const noexcept {
    return pid_;
}

uint64_t DaemonSupervisor::disk_capacity_bytes() const noexcept {
    return disk_cap_bytes_;
}

uint64_t DaemonSupervisor::staging_capacity_bytes() const noexcept {
    return staging_cap_bytes_;
}
}
