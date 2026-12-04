#include "sglang/model_deepseek_v41/detail/megamoe.h"

#include <array>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

namespace model = sglang::deepseek_v41;

constexpr std::array devices{1, 4, 5, 7};
constexpr int initial_device = 0;
constexpr int last_device = devices.back();
constexpr int first_device = devices.front();
constexpr int visible_devices = 8;

struct Topology {
    std::array<std::array<bool, visible_devices>, visible_devices> enabled{};
    int current_device = initial_device;
    int last_device_sms = 148;
    int last_device_major = 10;
    bool last_peer_access = true;
    bool last_peer_atomics = true;
    cudaError_t last_enable = cudaSuccess;
};

Topology& topology() {
    static Topology state;
    return state;
}

void require(bool condition, std::string_view message) {
    if (!condition)
        throw std::runtime_error(std::string(message));
}

void check_peers_enabled(bool wanted) {
    const auto& state = topology();
    for (const int device : devices) {
        for (const int peer : devices) {
            const bool enabled = state.enabled.at(device).at(peer);
            require(enabled == (wanted && device != peer), "Unexpected directed peer enablement");
        }
    }
    require(state.current_device == initial_device, "Selection changed the caller CUDA device");
}

void unavailable() {
    require(model::select_target_ffn(devices) == model::TargetFfn::nccl,
            "Unsupported topology must select native NCCL");
    check_peers_enabled(false);
}

}

extern "C" cudaError_t cudaGetDeviceProperties(cudaDeviceProp* properties, int device) {
    const auto& state = topology();
    *properties = {};
    properties->major = device == last_device ? state.last_device_major : 10;
    properties->multiProcessorCount = device == last_device ? state.last_device_sms : 148;
    return cudaSuccess;
}

extern "C" cudaError_t cudaDeviceCanAccessPeer(int* access, int source_device, int peer_device) {
    *access = static_cast<int>(source_device != last_device || peer_device != first_device ||
                               topology().last_peer_access);
    return cudaSuccess;
}

extern "C" cudaError_t cudaDeviceGetP2PAttribute(int* atomic, cudaDeviceP2PAttr attribute,
                                                 int source_device, int peer_device) {
    *atomic = static_cast<int>(attribute == cudaDevP2PAttrNativeAtomicSupported &&
                               (source_device != last_device || peer_device != first_device ||
                                topology().last_peer_atomics));
    return cudaSuccess;
}

extern "C" cudaError_t cudaGetDevice(int* device) {
    *device = topology().current_device;
    return cudaSuccess;
}

extern "C" cudaError_t cudaSetDevice(int device) {
    topology().current_device = device;
    return cudaSuccess;
}

extern "C" cudaError_t cudaDeviceEnablePeerAccess(int peer, unsigned int flags) {
    if (peer < 0 || flags != 0)
        return cudaErrorInvalidValue;
    auto& state = topology();
    if (state.current_device == last_device && peer == first_device &&
        state.last_enable != cudaSuccess)
        return state.last_enable;
    auto& enabled = state.enabled.at(state.current_device).at(peer);
    if (enabled)
        return cudaErrorPeerAccessAlreadyEnabled;
    enabled = true;
    return cudaSuccess;
}

extern "C" cudaError_t cudaGetLastError() {
    return cudaErrorPeerAccessAlreadyEnabled;
}

int main() {
    try {
        require(model::select_target_ffn(devices) == model::TargetFfn::mega_moe,
                "Supported B200 topology must select MegaMoE");
        check_peers_enabled(true);
        require(model::select_target_ffn(devices) == model::TargetFfn::mega_moe,
                "Existing peer mappings must retain MegaMoE");
        check_peers_enabled(true);
        topology() = {.last_device_sms = 147};
        unavailable();
        topology() = {.last_device_major = 9};
        unavailable();
        topology() = {.last_peer_access = false};
        unavailable();
        topology() = {.last_peer_atomics = false};
        unavailable();
        topology() = {.last_enable = cudaErrorTooManyPeers};
        bool rejected = false;
        try {
            static_cast<void>(model::select_target_ffn(devices));
        } catch (const std::runtime_error& error) {
            rejected = std::string_view(error.what()).starts_with("Enable DeepSeek MegaMoE");
        }
        require(rejected, "Enablement error on supported topology must fail startup");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    std::cout << "MegaMoE topology selection passed\n";
    return 0;
}
