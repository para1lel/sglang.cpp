#pragma once

#include "sglang/execution/cuda_api.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace sglang::deepseek_v41 {

void check_cuda(cudaError_t result, std::string_view operation);

class DeviceGuard {
  public:
    explicit DeviceGuard(int device);
    ~DeviceGuard();
    DeviceGuard(const DeviceGuard&) = delete;
    DeviceGuard& operator=(const DeviceGuard&) = delete;
    DeviceGuard(DeviceGuard&&) = delete;
    DeviceGuard& operator=(DeviceGuard&&) = delete;

  private:
    int previous_ = -1;
    bool changed_ = false;
};

struct DevicePool;

class DevicePools {
  public:
    DevicePools(SglangCapabilityV1 execution, std::span<const int> devices, double utilization);
    void commit(size_t bytes, std::span<const cudaStream_t> streams);
    size_t available(size_t rank) const;
    void quarantine() const noexcept;

  private:
    friend class DeviceBuffer;
    const std::shared_ptr<DevicePool>& for_device(int device) const;
    std::vector<std::shared_ptr<DevicePool>> pools_;
};

class DevicePoolScope {
  public:
    explicit DevicePoolScope(const DevicePools& pools) noexcept;
    ~DevicePoolScope();
    DevicePoolScope(const DevicePoolScope&) = delete;
    DevicePoolScope& operator=(const DevicePoolScope&) = delete;
    DevicePoolScope(DevicePoolScope&&) = delete;
    DevicePoolScope& operator=(DevicePoolScope&&) = delete;

  private:
    const DevicePools* previous_;
};

size_t workspace_backing_bytes(size_t bytes) noexcept;

class DeviceBuffer {
  public:
    DeviceBuffer();
    DeviceBuffer(int device, size_t bytes);
    ~DeviceBuffer();
    DeviceBuffer(DeviceBuffer&& other) noexcept;
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    void* data() const noexcept;
    size_t size() const noexcept;
    void reserve(int device, size_t bytes);

  private:
    void release() noexcept;
    void* data_ = nullptr;
    size_t size_ = 0;
    std::shared_ptr<DevicePool> pool_;
};

class DeviceStream {
  public:
    explicit DeviceStream(int device);
    ~DeviceStream();
    DeviceStream(const DeviceStream&) = delete;
    DeviceStream& operator=(const DeviceStream&) = delete;
    DeviceStream(DeviceStream&&) = delete;
    DeviceStream& operator=(DeviceStream&&) = delete;

    cudaStream_t get() const noexcept;
    void synchronize() const;

  private:
    int device_;
    cudaStream_t stream_ = nullptr;
};

}
