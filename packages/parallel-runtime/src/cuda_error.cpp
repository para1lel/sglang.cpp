#include "sglang/parallel/detail/cuda_error.h"

#include <string>

namespace sglang::decoder::parallel {

CudaError::CudaError(cudaError_t code, const char* operation)
    : std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(code)), status(code) {
}

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw CudaError(status, operation);
}

CallerDevice::CallerDevice() {
    check(cudaGetDevice(&previous_), "Read the current CUDA device");
}

CallerDevice::~CallerDevice() {
    (void)cudaSetDevice(previous_);
}

void select_device(int device, const char* operation) {
    check(cudaSetDevice(device), operation);
}

}
