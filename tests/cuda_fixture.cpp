#include "cuda_fixture.h"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>

namespace cuda_fixture {
void check(cudaError_t status) {
    if (status != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(status));
    }
}

template <typename Value> DeviceBuffer<Value>::DeviceBuffer(std::size_t size) : count(size) {
    void* allocation = nullptr;
    check(cudaMalloc(&allocation, count * sizeof(Value)));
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
    check(cudaMemcpy(data, values, size * sizeof(Value), cudaMemcpyHostToDevice));
}

template <typename Value> void DeviceBuffer<Value>::upload(const std::vector<Value>& values) const {
    upload(values.data(), values.size());
}

template <typename Value>
void DeviceBuffer<Value>::download(Value* values, std::size_t size) const {
    check(cudaMemcpy(values, data, size * sizeof(Value), cudaMemcpyDeviceToHost));
}

template <typename Value> void DeviceBuffer<Value>::download(std::vector<Value>& values) const {
    download(values.data(), values.size());
}

template <typename Value> std::vector<Value> DeviceBuffer<Value>::read() const {
    std::vector<Value> host(count);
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
