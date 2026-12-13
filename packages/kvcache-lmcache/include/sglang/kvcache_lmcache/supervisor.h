#pragma once
#include "sglang/kvcache_lmcache/config.h"
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <semaphore>
#include <string>
#include <string_view>
#include <sys/types.h>
#include <thread>
namespace sglang::kvcache_lmcache {
struct HelloInfo;
struct DaemonStatus {
    pid_t pid = -1;
    std::string_view session_dir;
    std::string_view disk_dir;
    std::string_view shm_name;
    DramBudget dram;
    DiskBudget disk;
    void append_json(std::string& out) const;
};
class DaemonSupervisor {
  public:
    DaemonSupervisor();
    ~DaemonSupervisor();
    DaemonSupervisor(const DaemonSupervisor&) = delete;
    DaemonSupervisor& operator=(const DaemonSupervisor&) = delete;
    DaemonSupervisor(DaemonSupervisor&&) = delete;
    DaemonSupervisor& operator=(DaemonSupervisor&&) = delete;
    bool start(const LmcacheConfig& cfg, std::string& err);
    void stop() noexcept;
    bool alive() const noexcept;
    uint8_t* shm_data() const noexcept;
    size_t shm_size() const noexcept;
    const std::string& socket_path() const noexcept;
    uint64_t disk_capacity_bytes() const noexcept;
    const std::string& disk_dir() const noexcept;
    DaemonStatus status() const noexcept;
    bool matches(const HelloInfo& hello) const noexcept;

  private:
    struct DiskSession;
    struct ControlSocket;
    void launch(const LmcacheConfig& cfg);
    void create_session(const std::string& socket_override);
    void map_shm();
    void unmap_shm() noexcept;
    void cleanup_files() noexcept;
    void terminate_child() noexcept;
    std::jthread owner_;
    std::binary_semaphore started_{0};
    std::binary_semaphore retired_{0};
    pid_t pid_ = -1;
    std::FILE* lock_fp_ = nullptr;
    uint8_t* shm_ptr_ = nullptr;
    size_t shm_size_ = 0;
    DramBudget budget_;
    DiskBudget disk_budget_;
    std::unique_ptr<DiskSession> disk_;
    std::string disk_dir_;
    std::string session_dir_;
    std::string socket_path_;
    std::string shm_name_;
    std::string posix_name_;
    std::unique_ptr<ControlSocket> socket_;
    ino_t shm_inode_ = 0;
    dev_t shm_device_ = 0;
};
}
