#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <vector>

namespace cuda_fixture {

void check(cudaError_t status);

template <typename Value> class DeviceBuffer {
  public:
    explicit DeviceBuffer(std::size_t size);
    ~DeviceBuffer();
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&&) = delete;
    DeviceBuffer& operator=(DeviceBuffer&&) = delete;

    void upload(const Value* values) const;
    void upload(const Value* values, std::size_t size) const;
    void upload(const std::vector<Value>& values) const;
    void download(Value* values, std::size_t size) const;
    void download(std::vector<Value>& values) const;
    std::vector<Value> read() const;

    Value* data = nullptr;
    const std::size_t count;
};

}
