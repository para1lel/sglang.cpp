#include "sglang/kvcache_lmcache/supervisor.h"
#include "sglang/json.h"
#include "sglang/kvcache_lmcache/protocol.h"
#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>
namespace sglang::kvcache_lmcache {
namespace {
namespace fs = std::filesystem;
constexpr double kGiB = 1073741824.0;
constexpr const char* kSessionRoot = "/tmp";
constexpr std::string_view kPrefix = "sglang-lmcache-";
constexpr const char* kBridgeFile = "sglang_lmcache_v059.py";
constexpr uint32_t kStopTimeoutMs = 5000;
constexpr uint32_t kPollIntervalMs = 25;

using PrctlFn = int (*)(int, unsigned long, unsigned long, unsigned long, unsigned long);
using CloseRangeFn = int (*)(unsigned int, unsigned int, unsigned int);

struct ScopedFd {
    explicit ScopedFd(int fd) noexcept : value(fd) {
    }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
    ScopedFd(ScopedFd&&) = delete;
    ScopedFd& operator=(ScopedFd&&) = delete;
    ~ScopedFd() {
        if (value >= 0)
            (void)::close(value);
    }
    int value;
};

struct WaitTarget {
    pid_t pid = -1;
    std::reference_wrapper<const std::string> socket_path;
    std::reference_wrapper<const std::string> log_path;
    uint32_t timeout_ms;
    uint64_t capacity_bytes;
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
    std::array<char, 48> text{};
    const auto [ptr, ec] =
        std::to_chars(text.data(), text.data() + text.size(), static_cast<double>(bytes) / kGiB,
                      std::chars_format::general, std::numeric_limits<double>::max_digits10);
    if (ec != std::errc{})
        throw std::runtime_error("Cannot encode LMCache DRAM capacity");
    return {text.data(), ptr};
}

std::string pool_name(std::string_view session_name) {
    std::string name = "lmcache_l1_pool_";
    name += session_name;
    std::replace(name.begin(), name.end(), '-', '_');
    return name;
}

bool dead_session_owner(std::string_view name) {
    if (!name.starts_with(kPrefix))
        return false;
    name.remove_prefix(kPrefix.size());
    const auto dash = name.find('-');
    if (dash == std::string_view::npos || name.size() - dash != 13 ||
        name.find_first_not_of("0123456789abcdef", dash + 1) != std::string_view::npos)
        return false;
    const auto digits = name.substr(0, dash);
    pid_t pid = 0;
    const auto [ptr, ec] = std::from_chars(digits.data(), digits.data() + digits.size(), pid);
    return ec == std::errc{} && ptr == digits.data() + digits.size() && pid > 1 &&
           ::kill(pid, 0) == -1 && errno == ESRCH;
}

bool private_file(const struct stat& info) noexcept {
    return S_ISREG(info.st_mode) && info.st_uid == ::geteuid() && info.st_nlink == 1 &&
           (info.st_mode & 0777) == 0600;
}

void unlink_pool(const std::string& posix_name, dev_t device, ino_t inode) noexcept {
    if (inode == 0)
        return;
    const ScopedFd fd(::shm_open(posix_name.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK, 0));
    struct stat info{};
    if (fd.value >= 0 && ::fstat(fd.value, &info) == 0 && private_file(info) &&
        info.st_dev == device && info.st_ino == inode)
        (void)::shm_unlink(posix_name.c_str());
}

void unlink_socket(const std::string& path, dev_t device, ino_t inode) noexcept {
    struct stat info{};
    if (inode != 0 && ::lstat(path.c_str(), &info) == 0 && S_ISSOCK(info.st_mode) &&
        info.st_uid == ::geteuid() && info.st_dev == device && info.st_ino == inode)
        (void)::unlink(path.c_str());
}

void remove_controls(const std::string& dir, int lock_fd, bool had_socket) noexcept {
    if (lock_fd < 0) {
        (void)::rmdir(dir.c_str());
        return;
    }
    const ScopedFd fd(
        std::invoke(::open, dir.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_DIRECTORY));
    struct stat lock{};
    struct stat file{};
    if (fd.value < 0 || ::fstat(lock_fd, &lock) != 0 ||
        ::fstatat(fd.value, "pid.lock", &file, AT_SYMLINK_NOFOLLOW) != 0 ||
        file.st_dev != lock.st_dev || file.st_ino != lock.st_ino)
        return;
    if (!had_socket && ::fstatat(fd.value, "ctrl.sock", &file, AT_SYMLINK_NOFOLLOW) == 0 &&
        S_ISSOCK(file.st_mode) && file.st_uid == ::geteuid())
        (void)::unlinkat(fd.value, "ctrl.sock", 0);
    (void)::unlinkat(fd.value, "lmcache.log", 0);
    (void)::unlinkat(fd.value, "pid.lock", 0);
    (void)::rmdir(dir.c_str());
}

void sweep_session(const fs::path& path, const std::string& name,
                   const std::string& socket_override) {
    struct stat info{};
    if (::lstat(path.c_str(), &info) != 0 || !S_ISDIR(info.st_mode) || info.st_uid != ::geteuid() ||
        (info.st_mode & 0777) != 0700)
        return;
    const ScopedFd lock(std::invoke(::open, (path / "pid.lock").c_str(),
                                    O_RDONLY | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK));
    if (lock.value < 0 || ::fstat(lock.value, &info) != 0 || !private_file(info) ||
        ::flock(lock.value, LOCK_EX | LOCK_NB) != 0)
        return;
    std::array<char, 512> contents{};
    const auto bytes = ::read(lock.value, contents.data(), contents.size());
    if (bytes <= 0)
        return;
    std::istringstream marker(std::string(contents.data(), static_cast<size_t>(bytes)));
    std::string tag;
    if (!(marker >> tag) || tag != name)
        return;
    dev_t shm_dev = 0;
    ino_t shm_ino = 0;
    dev_t sock_dev = 0;
    ino_t sock_ino = 0;
    if (marker >> shm_dev >> shm_ino >> sock_dev >> sock_ino) {
        unlink_pool("/" + pool_name(name), shm_dev, shm_ino);
        unlink_socket((path / "ctrl.sock").string(), sock_dev, sock_ino);
        std::string original_path;
        if (!socket_override.empty() && std::getline(marker >> std::ws, original_path) &&
            original_path == socket_override)
            unlink_socket(socket_override, sock_dev, sock_ino);
    }
    remove_controls(path.string(), lock.value, sock_ino != 0);
}

void sweep_dead_sessions(const std::string& socket_override) {
    struct stat root{};
    if (::lstat(kSessionRoot, &root) != 0 || !S_ISDIR(root.st_mode) || root.st_uid != 0 ||
        (root.st_mode & S_ISVTX) == 0)
        throw std::runtime_error("LMCache requires a root-owned sticky /tmp directory");
    for (const auto& entry : fs::directory_iterator(kSessionRoot)) {
        const auto name = entry.path().filename().string();
        if (dead_session_owner(name))
            sweep_session(entry.path(), name, socket_override);
    }
}

std::string resolve_tools_dir() {
    Dl_info dl_info{};
    if (::dladdr(reinterpret_cast<const void*>(&resolve_tools_dir), &dl_info) == 0 ||
        dl_info.dli_fname == nullptr)
        throw std::runtime_error("Cannot locate LMCache plugin");
    const auto dir = fs::canonical(dl_info.dli_fname).parent_path();
    if (!fs::is_regular_file(dir / kBridgeFile) || dir.native().find(':') != std::string::npos)
        throw std::runtime_error("Cannot load sglang_lmcache_v059.py beside the LMCache plugin");
    return dir.string();
}

std::string build_server_module_json(const std::string& socket_path, uint32_t page_bytes) {
    std::string out = R"({"module_path":"sglang_lmcache_v059","config":{"socket_path":)";
    json::append_quoted(out, socket_path);
    out += R"(,"model_name":"deepseek-v41","page_bytes":)";
    out += std::to_string(page_bytes);
    out += "}}";
    return out;
}

std::vector<std::string> build_child_env(const std::string& tools_dir, const std::string& api_key) {
    std::vector<std::string> env;
    if (environ != nullptr) {
        for (const char* const* p = environ; *p != nullptr; ++p) {
            const std::string_view item(*p);
            if (item.starts_with("CUDA_VISIBLE_DEVICES=") || item.starts_with("LMCACHE_API_KEY=") ||
                item.starts_with("PYTHONPATH=") || item.starts_with("PYTHONHOME="))
                continue;
            env.emplace_back(item);
        }
    }
    env.emplace_back("CUDA_VISIBLE_DEVICES=");
    env.emplace_back("LMCACHE_API_KEY=" + api_key);
    env.emplace_back("PYTHONPATH=" + tools_dir);
    return env;
}

std::vector<std::string> build_child_argv(const LmcacheConfig& cfg, const std::string& shm_name,
                                          uint64_t capacity_bytes, const std::string& mod_json) {
    return {
        cfg.python_bin,
        "-sBP",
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
        format_gb(capacity_bytes),
        "--l1-align-bytes",
        std::to_string(kLmcacheAlignment),
        "--eviction-policy",
        "LRU",
        "--server-module",
        mod_json,
    };
}

std::string read_log_tail(const std::string& log_path) {
    std::ifstream in(log_path, std::ios::ate);
    if (!in)
        return {};
    std::array<char, 360> text{};
    const std::streamoff size = in.tellg();
    in.seekg(std::max<std::streamoff>(0, size - static_cast<std::streamoff>(text.size())));
    in.read(text.data(), text.size());
    return {text.data(), static_cast<size_t>(in.gcount())};
}

void close_fds_from(int min_fd, CloseRangeFn close_range_fn, int max_fd) noexcept {
    if (close_range_fn != nullptr &&
        close_range_fn(static_cast<unsigned int>(min_fd), ~0U, 0U) == 0)
        return;
    for (int fd = min_fd; fd < max_fd; ++fd)
        ::close(fd);
}

using ControlFile = std::unique_ptr<std::FILE, int (*)(std::FILE*)>;

ControlFile create_control_file(const std::string& path) {
    ControlFile stream(std::fopen(path.c_str(), "wbxe"), std::fclose);
    if (!stream)
        throw std::runtime_error("Cannot create " + path);
    if (::fchmod(::fileno(stream.get()), 0600) != 0) {
        (void)::unlink(path.c_str());
        throw std::runtime_error("Cannot secure " + path);
    }
    return stream;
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
    const long raw_max_fd = ::sysconf(_SC_OPEN_MAX);
    if (raw_max_fd < 3 || raw_max_fd > std::numeric_limits<int>::max()) {
        err = "Cannot determine LMCache child descriptor limit";
        return -1;
    }
    const int max_fd = static_cast<int>(raw_max_fd);
    const auto log = create_control_file(log_path);
    const int log_fd = ::fileno(log.get());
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
        if (prctl_fn == nullptr ||
            prctl_fn(PR_SET_PDEATHSIG, static_cast<unsigned long>(SIGTERM), 0UL, 0UL, 0UL) != 0 ||
            ::getppid() != parent_pid)
            ::_exit(127);
        (void)::umask(0077);
        if (::dup2(log_fd, STDOUT_FILENO) < 0 || ::dup2(log_fd, STDERR_FILENO) < 0)
            ::_exit(127);
        close_fds_from(3, close_range_fn, max_fd);
        ::execve(python_bin.c_str(), argv_p.data(), env_p.data());
        ::_exit(127);
    }
    return child;
}

bool child_running(pid_t pid) noexcept {
    if (pid <= 0)
        return false;
    siginfo_t status{};
    while (::waitid(P_PID, static_cast<id_t>(pid), &status, WEXITED | WNOHANG | WNOWAIT) != 0) {
        if (errno != EINTR)
            return false;
    }
    return status.si_pid == 0;
}

void check_absent(const std::string& path) {
    struct stat info{};
    if (::lstat(path.c_str(), &info) == 0 || errno != ENOENT)
        throw std::runtime_error("LMCache requires an unused path at " + path);
}

void write_marker(int fd, const std::string& text) {
    const auto written = ::write(fd, text.data(), text.size());
    if (written != static_cast<ssize_t>(text.size()))
        throw std::runtime_error("Failed to record LMCache session ownership");
}

HelloInfo wait_for_daemon(const WaitTarget& target) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(target.timeout_ms);
    std::string last_err = "Timed out waiting for LMCache daemon";
    while (std::chrono::steady_clock::now() < deadline) {
        if (!child_running(target.pid))
            throw std::runtime_error("LMCache daemon exited during startup: " +
                                     read_log_tail(target.log_path.get()));
        if (shm_available_bytes() < target.capacity_bytes)
            throw std::runtime_error("LMCache lost /dev/shm capacity during startup");
        UnixClient probe;
        if (probe.connect(target.socket_path.get(), 500, last_err)) {
            HelloInfo hello;
            if (probe.hello(hello, last_err))
                return hello;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(kPollIntervalMs));
    }
    throw std::runtime_error(last_err + " | log: " + read_log_tail(target.log_path.get()));
}

bool daemon_maps_pool(pid_t pid, const std::string& posix_name, const struct stat& info) {
    std::ifstream maps("/proc/" + std::to_string(pid) + "/maps");
    const auto path = "/dev/shm" + posix_name;
    std::string line;
    while (std::getline(maps, line)) {
        if (!line.ends_with(path))
            continue;
        std::istringstream mapping(line);
        uintptr_t start = 0;
        uintptr_t end = 0;
        uint64_t offset = 0;
        unsigned major_id = 0;
        unsigned minor_id = 0;
        ino_t inode = 0;
        char dash = 0;
        char colon = 0;
        std::string permissions;
        if (mapping >> std::hex >> start >> dash >> end >> permissions >> offset >> major_id >>
                colon >> minor_id >> std::dec >> inode &&
            dash == '-' && colon == ':' && permissions == "rw-s" && offset == 0 && end > start &&
            end - start == static_cast<uint64_t>(info.st_size) && major_id == major(info.st_dev) &&
            minor_id == minor(info.st_dev) && inode == info.st_ino)
            return true;
    }
    return false;
}
}

DaemonSupervisor::DaemonSupervisor() = default;

DaemonSupervisor::~DaemonSupervisor() {
    stop();
}

bool DaemonSupervisor::start(const LmcacheConfig& cfg, std::string& err) {
    stop();
    if (cfg.disabled)
        return true;
    try {
        launch(cfg);
        return true;
    } catch (const std::exception& e) {
        stop();
        err = e.what();
        return false;
    }
}

void DaemonSupervisor::create_session(const std::string& socket_override) {
    const auto name = std::string(kPrefix) + std::to_string(::getpid()) + "-" + random_hex(6);
    auto dir = (fs::path(kSessionRoot) / name).string();
    if (::mkdir(dir.c_str(), 0700) != 0)
        throw std::runtime_error("Cannot create LMCache control directory " + dir);
    session_dir_ = std::move(dir);
    lock_fp_ = create_control_file(session_dir_ + "/pid.lock").release();
    if (::flock(::fileno(lock_fp_), LOCK_EX | LOCK_NB) != 0)
        throw std::runtime_error("Cannot lock the LMCache control directory");
    write_marker(::fileno(lock_fp_), name + "\n");
    shm_name_ = pool_name(name);
    posix_name_ = "/" + shm_name_;
    check_absent("/dev/shm" + posix_name_);
    socket_path_ = socket_override.empty() ? session_dir_ + "/ctrl.sock" : socket_override;
    if (socket_path_.size() >= sizeof(sockaddr_un{}.sun_path))
        throw std::runtime_error("LMCache AF_UNIX socket path exceeds sun_path limit");
    check_absent(socket_path_);
}

void DaemonSupervisor::launch(const LmcacheConfig& cfg) {
    if (::access(cfg.python_bin.c_str(), X_OK) != 0)
        throw std::runtime_error("Invalid LMCache Python executable: " + cfg.python_bin);
    const auto tools_dir = resolve_tools_dir();
    sweep_dead_sessions(cfg.socket_path);
    create_session(cfg.socket_path);
    const auto log_path = session_dir_ + "/lmcache.log";
    const auto mod_json = build_server_module_json(socket_path_, cfg.page_bytes);
    auto env = build_child_env(tools_dir, random_hex(16));
    budget_ = startup_dram_budget(cfg);
    auto argv = build_child_argv(cfg, shm_name_, budget_.capacity_bytes, mod_json);
    std::string err;
    pid_ = spawn_child(cfg.python_bin, argv, env, log_path, err);
    if (pid_ < 0)
        throw std::runtime_error(err);
    const auto hello = wait_for_daemon(
        {pid_, socket_path_, log_path, cfg.startup_timeout_ms, budget_.capacity_bytes});
    struct stat socket_info{};
    if (::lstat(socket_path_.c_str(), &socket_info) != 0 || !S_ISSOCK(socket_info.st_mode) ||
        socket_info.st_uid != ::geteuid() || (socket_info.st_mode & 0777) != 0600)
        throw std::runtime_error("LMCache control socket is not private");
    socket_inode_ = socket_info.st_ino;
    socket_device_ = socket_info.st_dev;
    if (hello.shm_name != shm_name_ || hello.pool_size != budget_.capacity_bytes ||
        hello.align_bytes != kLmcacheAlignment)
        throw std::runtime_error("LMCache HELLO differs from the requested DRAM pool");
    map_shm();
    write_marker(::fileno(lock_fp_),
                 std::to_string(shm_device_) + " " + std::to_string(shm_inode_) + " " +
                     std::to_string(socket_device_) + " " + std::to_string(socket_inode_) + "\n" +
                     cfg.socket_path + "\n");
    if (!alive())
        throw std::runtime_error("LMCache daemon exited before activation");
}

void DaemonSupervisor::map_shm() {
    const ScopedFd fd(::shm_open(posix_name_.c_str(), O_RDWR | O_CLOEXEC | O_NONBLOCK, 0));
    struct stat info{};
    if (fd.value < 0 || ::fstat(fd.value, &info) != 0 || !private_file(info) || info.st_size <= 0 ||
        static_cast<uint64_t>(info.st_size) != budget_.capacity_bytes ||
        !daemon_maps_pool(pid_, posix_name_, info))
        throw std::runtime_error("LMCache daemon does not map the expected private SHM pool");
    shm_device_ = info.st_dev;
    shm_inode_ = info.st_ino;
    const auto size = static_cast<size_t>(info.st_size);
    void* mapped = ::mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd.value, 0);
    if (mapped == MAP_FAILED)
        throw std::runtime_error("LMCache cannot map the DRAM pool");
    shm_ptr_ = static_cast<uint8_t*>(mapped);
    shm_size_ = size;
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
    if (alive()) {
        (void)::kill(pid_, SIGTERM);
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(kStopTimeoutMs);
        while (alive() && std::chrono::steady_clock::now() < deadline)
            std::this_thread::sleep_for(std::chrono::milliseconds(kPollIntervalMs));
        if (alive())
            (void)::kill(pid_, SIGKILL);
    }
    while (::waitpid(pid_, nullptr, 0) < 0) {
        if (errno != EINTR)
            break;
    }
    pid_ = -1;
}

void DaemonSupervisor::cleanup_files() noexcept {
    unlink_pool(posix_name_, shm_device_, shm_inode_);
    unlink_socket(socket_path_, socket_device_, socket_inode_);
    if (!session_dir_.empty())
        remove_controls(session_dir_, lock_fp_ == nullptr ? -1 : ::fileno(lock_fp_),
                        socket_inode_ != 0);
    if (lock_fp_ != nullptr)
        (void)std::fclose(lock_fp_);
    lock_fp_ = nullptr;
    socket_device_ = 0;
    socket_inode_ = 0;
    shm_device_ = 0;
    shm_inode_ = 0;
    shm_name_.clear();
    posix_name_.clear();
    socket_path_.clear();
    session_dir_.clear();
    budget_ = {};
}

void DaemonSupervisor::stop() noexcept {
    terminate_child();
    cleanup_files();
    unmap_shm();
}

bool DaemonSupervisor::alive() const noexcept {
    return child_running(pid_);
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

const std::string& DaemonSupervisor::shm_name() const noexcept {
    return shm_name_;
}

pid_t DaemonSupervisor::child_pid() const noexcept {
    return pid_;
}

uint64_t DaemonSupervisor::dram_capacity_bytes() const noexcept {
    return shm_size_;
}

uint64_t DaemonSupervisor::startup_mem_available_bytes() const noexcept {
    return budget_.mem_available_bytes;
}

uint64_t DaemonSupervisor::startup_shm_available_bytes() const noexcept {
    return budget_.shm_available_bytes;
}
}
