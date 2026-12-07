#pragma once
#include <optional>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime_api.h>
namespace sglang::sm100_host {
struct DeviceInfo {
    int device = -1;
    int sm_count = 0;
    int max_smem_optin = 0;
};
cudaError_t stream_device(cudaStream_t stream, int& device);
std::optional<cudaError_t> query_device(int device, DeviceInfo& info);
std::optional<cudaError_t> stream_info(cudaStream_t stream, DeviceInfo& info);
std::optional<cudaError_t> tma_encoder(PFN_cuTensorMapEncodeTiled_v12000& encode);
cudaError_t configure_dynamic_smem(const void* kernel, int shared_bytes);
std::optional<cudaError_t> configure_dynamic_smem(const void* kernel, int shared_bytes,
                                                  int max_smem_optin);
cudaError_t take_launch_status(cudaError_t direct);
std::optional<cudaError_t> driver_status_or_skip(CUresult result);
}
