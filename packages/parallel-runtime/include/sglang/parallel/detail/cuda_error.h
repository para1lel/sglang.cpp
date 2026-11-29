#pragma once

#include <cuda_runtime_api.h>

#include <stdexcept>

namespace sglang::decoder::parallel {

struct CudaError : std::runtime_error {
    CudaError(cudaError_t code, const char* operation);
    cudaError_t status;
};

void check(cudaError_t status, const char* operation);

class CallerDevice {
  public:
    CallerDevice();
    ~CallerDevice();
    CallerDevice(const CallerDevice&) = delete;
    CallerDevice& operator=(const CallerDevice&) = delete;
    CallerDevice(CallerDevice&&) = delete;
    CallerDevice& operator=(CallerDevice&&) = delete;

  private:
    int previous_ = 0;
};

void select_device(int device, const char* operation);

}
