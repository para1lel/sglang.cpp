#include "sglang/model_deepseek_v41/device.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace sglang::deepseek_v41 {

void check_cuda(cudaError_t result, std::string_view operation) {
    if (result != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(result));
    }
}

DeviceGuard::DeviceGuard(int device) {
    check_cuda(cudaGetDevice(&previous_), "Get current CUDA device");
    if (previous_ != device) {
        check_cuda(cudaSetDevice(device), "Select CUDA device");
        changed_ = true;
    }
}

DeviceGuard::~DeviceGuard() {
    if (changed_)
        static_cast<void>(cudaSetDevice(previous_));
}

DeviceBuffer::DeviceBuffer() = default;

DeviceBuffer::DeviceBuffer(int device, size_t bytes) {
    reserve(device, bytes);
}

DeviceBuffer::~DeviceBuffer() {
    release();
}

DeviceBuffer::DeviceBuffer(DeviceBuffer&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0)),
      device_(std::exchange(other.device_, -1)) {
}

DeviceBuffer& DeviceBuffer::operator=(DeviceBuffer&& other) noexcept {
    std::swap(data_, other.data_);
    std::swap(size_, other.size_);
    std::swap(device_, other.device_);
    return *this;
}

void* DeviceBuffer::data() const noexcept {
    return data_;
}

size_t DeviceBuffer::size() const noexcept {
    return size_;
}

void DeviceBuffer::reserve(int device, size_t bytes) {
    if (device == device_ && size_ >= bytes)
        return;
    if (bytes == 0)
        return;
    release();
    const DeviceGuard guard(device);
    void* next = nullptr;
    check_cuda(cudaMalloc(&next, bytes), "Allocate model device storage");
    data_ = next;
    size_ = bytes;
    device_ = device;
}

void DeviceBuffer::release() noexcept {
    if (data_ == nullptr)
        return;
    int previous = -1;
    if (cudaGetDevice(&previous) == cudaSuccess && cudaSetDevice(device_) == cudaSuccess) {
        static_cast<void>(cudaFree(data_));
        static_cast<void>(cudaSetDevice(previous));
    }
    data_ = nullptr;
    size_ = 0;
    device_ = -1;
}

DeviceStream::DeviceStream(int device) : device_(device) {
    const DeviceGuard guard(device_);
    check_cuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "Create model stream");
}

DeviceStream::~DeviceStream() {
    int previous = -1;
    if (cudaGetDevice(&previous) == cudaSuccess && cudaSetDevice(device_) == cudaSuccess) {
        static_cast<void>(cudaStreamDestroy(stream_));
        static_cast<void>(cudaSetDevice(previous));
    }
}

cudaStream_t DeviceStream::get() const noexcept {
    return stream_;
}

void DeviceStream::synchronize() const {
    const DeviceGuard guard(device_);
    check_cuda(cudaStreamSynchronize(stream_), "Synchronize model stream");
}

}
