#include "sglang/ops_sm100/testing/cuda_fixture.h"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace cuda_fixture {
void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        const auto* error = cudaGetErrorString(status);
        throw std::runtime_error(operation != nullptr ? std::string(operation) + ": " + error
                                                      : error);
    }
}

Stream::Stream(unsigned flags, const char* operation) {
    check(flags == cudaStreamDefault ? cudaStreamCreate(&stream_)
                                     : cudaStreamCreateWithFlags(&stream_, flags),
          operation);
}

Stream::~Stream() {
    if (stream_ != nullptr)
        cudaStreamDestroy(stream_);
}

cudaStream_t Stream::get() const {
    return stream_;
}

void Stream::close() {
    check(cudaStreamDestroy(std::exchange(stream_, nullptr)));
}

template <typename Value>
DeviceBuffer<Value>::DeviceBuffer(std::size_t size, const char* operation) : count(size) {
    void* allocation = nullptr;
    check(cudaMalloc(&allocation, count * sizeof(Value)), operation);
    data = static_cast<Value*>(allocation);
}

template <typename Value> DeviceBuffer<Value>::~DeviceBuffer() {
    cudaFree(data);
}

template <typename Value> void DeviceBuffer<Value>::upload(const Value* values) const {
    upload(values, count);
}

template <typename Value>
void DeviceBuffer<Value>::upload(const Value* values, std::size_t size) const {
    if (size > count)
        throw std::length_error("Fixture exceeds device allocation");
    check(cudaMemcpy(data, values, size * sizeof(Value), cudaMemcpyHostToDevice));
}

template <typename Value> void DeviceBuffer<Value>::upload(const std::vector<Value>& values) const {
    upload(values.data(), values.size());
}

template <typename Value>
void DeviceBuffer<Value>::upload_async(const Value* values, std::size_t size, cudaStream_t stream,
                                       const char* operation) const {
    if (size > count)
        throw std::length_error("Fixture exceeds device allocation");
    check(cudaMemcpyAsync(data, values, size * sizeof(Value), cudaMemcpyHostToDevice, stream),
          operation);
}

template <typename Value>
void DeviceBuffer<Value>::download(Value* values, std::size_t size) const {
    check(cudaMemcpy(values, data, size * sizeof(Value), cudaMemcpyDeviceToHost));
}

template <typename Value> void DeviceBuffer<Value>::download(std::vector<Value>& values) const {
    download(values.data(), values.size());
}

template <typename Value>
void DeviceBuffer<Value>::download_async(Value* values, std::size_t size, cudaStream_t stream,
                                         const char* operation) const {
    if (size > count)
        throw std::length_error("Readback exceeds device allocation");
    check(cudaMemcpyAsync(values, data, size * sizeof(Value), cudaMemcpyDeviceToHost, stream),
          operation);
}

template <typename Value> std::vector<Value> DeviceBuffer<Value>::read() const {
    return read(count);
}

template <typename Value> std::vector<Value> DeviceBuffer<Value>::read(std::size_t size) const {
    if (size > count)
        throw std::length_error("Readback exceeds device allocation");
    std::vector<Value> host(size);
    download(host);
    return host;
}

template class DeviceBuffer<__nv_bfloat16>;
template class DeviceBuffer<float>;
template class DeviceBuffer<float2>;
template class DeviceBuffer<int>;
template class DeviceBuffer<std::byte>;
template class DeviceBuffer<std::uint8_t>;
template class DeviceBuffer<std::uint16_t>;

}
