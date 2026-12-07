#include "sglang/runtime/backend/cuda_backend_policy.h"

#include "sglang/runtime/backend/cuda_resources.h"

#include <stdexcept>

namespace sglang::decoder {

std::string require_sm100_device_name(int device) {
    cudaDeviceProp properties{};
    check(cudaGetDeviceProperties(&properties, device), "Read decoder CUDA device properties");
    if (properties.major != 10 || properties.minor != 0) {
        throw std::invalid_argument("The decoder requires an sm_100 CUDA device");
    }
    return properties.name;
}

bool wide_mtp_width(int lanes) {
    return lanes == wide_mtp_lanes || lanes == 2 * wide_mtp_lanes || lanes == max_wide_mtp_lanes;
}

}
