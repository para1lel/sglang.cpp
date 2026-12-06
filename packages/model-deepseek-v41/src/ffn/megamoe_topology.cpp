#include "sglang/model_deepseek_v41/detail/megamoe.h"

namespace sglang::deepseek_v41 {

TargetFfn select_target_ffn(const std::array<int, dep_ranks>& devices) {
    for (const int device : devices) {
        cudaDeviceProp properties{};
        check_cuda(cudaGetDeviceProperties(&properties, device), "Query DeepSeek MegaMoE device");
        if (properties.major != 10 || properties.minor != 0 ||
            properties.multiProcessorCount != target_mega_sms)
            return TargetFfn::nccl;
        for (const int peer : devices) {
            if (device == peer)
                continue;
            int access = 0;
            check_cuda(cudaDeviceCanAccessPeer(&access, device, peer),
                       "Query DeepSeek MegaMoE peer access");
            if (access == 0)
                return TargetFfn::nccl;
            int atomic = 0;
            check_cuda(cudaDeviceGetP2PAttribute(&atomic, cudaDevP2PAttrNativeAtomicSupported,
                                                 device, peer),
                       "Query DeepSeek MegaMoE peer atomics");
            if (atomic == 0)
                return TargetFfn::nccl;
        }
    }
    for (const int device : devices) {
        const DeviceGuard guard(device);
        for (const int peer : devices) {
            if (device == peer)
                continue;
            const auto status = cudaDeviceEnablePeerAccess(peer, 0);
            if (status == cudaErrorPeerAccessAlreadyEnabled)
                static_cast<void>(cudaGetLastError());
            else
                check_cuda(status, "Enable DeepSeek MegaMoE peer access");
        }
    }
    return TargetFfn::mega_moe;
}

}
