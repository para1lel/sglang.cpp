#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <string_view>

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
    int device_ = -1;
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
