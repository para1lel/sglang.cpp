#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <vector>

namespace cuda_fixture {

void check(cudaError_t status, const char* operation = nullptr);

class Stream {
  public:
    explicit Stream(unsigned flags = cudaStreamNonBlocking, const char* operation = nullptr);
    ~Stream();
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    Stream(Stream&&) = delete;
    Stream& operator=(Stream&&) = delete;

    cudaStream_t get() const;
    void close();

  private:
    cudaStream_t stream_ = nullptr;
};

template <typename Value> class DeviceBuffer {
  public:
    explicit DeviceBuffer(std::size_t size, const char* operation = nullptr);
    ~DeviceBuffer();
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&&) = delete;
    DeviceBuffer& operator=(DeviceBuffer&&) = delete;

    void upload(const Value* values) const;
    void upload(const Value* values, std::size_t size) const;
    void upload(const std::vector<Value>& values) const;
    void upload_async(const Value* values, std::size_t size, cudaStream_t stream,
                      const char* operation = nullptr) const;
    void download(Value* values, std::size_t size) const;
    void download(std::vector<Value>& values) const;
    void download_async(Value* values, std::size_t size, cudaStream_t stream,
                        const char* operation = nullptr) const;
    std::vector<Value> read() const;
    std::vector<Value> read(std::size_t size) const;

    Value* data = nullptr;
    const std::size_t count;
};

}
