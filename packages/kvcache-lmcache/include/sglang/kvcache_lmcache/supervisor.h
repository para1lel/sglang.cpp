#pragma once
#include "sglang/kvcache_lmcache/config.h"
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <sys/types.h>
namespace sglang::kvcache_lmcache {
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
    const std::string& session_dir() const noexcept;
    const std::string& shm_name() const noexcept;
    pid_t child_pid() const noexcept;
    uint64_t dram_capacity_bytes() const noexcept;
    uint64_t disk_capacity_bytes() const noexcept;
    const std::string& disk_dir() const noexcept;
    uint64_t startup_disk_available_bytes() const noexcept;
    uint64_t startup_mem_available_bytes() const noexcept;
    uint64_t startup_shm_available_bytes() const noexcept;

  private:
    struct DiskSession;
    void launch(const LmcacheConfig& cfg);
    void create_session(const std::string& socket_override);
    void map_shm();
    void unmap_shm() noexcept;
    void cleanup_files() noexcept;
    void terminate_child() noexcept;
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
    ino_t socket_inode_ = 0;
    dev_t socket_device_ = 0;
    ino_t shm_inode_ = 0;
    dev_t shm_device_ = 0;
};
}
