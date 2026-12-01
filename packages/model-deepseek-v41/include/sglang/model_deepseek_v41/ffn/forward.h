#pragma once

#include "sglang/model_deepseek_v41/checkpoint.h"
#include "sglang/model_deepseek_v41/device.h"
#include "sglang/parallel/dep_api.h"

#include <array>
#include <memory>
#include <string_view>

namespace sglang::deepseek_v41 {

struct ExpertWeights {
    Matrix gate;
    Matrix up;
    Matrix down;
};

struct FfnWeights {
    Matrix router;
    const float* bias;
    DeviceBuffer routed;
    int local_experts;
    ExpertWeights shared;
    int top_k;
    const MegaMoeWeights* mega = nullptr;
};

class FfnStaging;
class MegaMoeWorkspace;

struct FfnWorkspace {
    FfnWorkspace();
    ~FfnWorkspace();
    FfnWorkspace(FfnWorkspace&&) noexcept;
    FfnWorkspace& operator=(FfnWorkspace&&) noexcept;
    FfnWorkspace(const FfnWorkspace&) = delete;
    FfnWorkspace& operator=(const FfnWorkspace&) = delete;

    size_t device_bytes() const noexcept;

    DeviceBuffer logits;
    DeviceBuffer routing;
    DeviceBuffer indices;
    DeviceBuffer outgoing;
    DeviceBuffer incoming;
    DeviceBuffer expert_input;
    DeviceBuffer expert_weights;
    DeviceBuffer gate;
    DeviceBuffer up;
    std::unique_ptr<FfnStaging> staging;
    std::unique_ptr<MegaMoeWorkspace> mega;
};

struct FfnRank {
    const FfnWeights* weights;
    FfnWorkspace* workspace;
    int device;
    cudaStream_t stream;
    int rows;
    const void* input;
    void* output;
};

FfnWeights load_ffn(const RankWeights& weights, std::string_view layer_prefix, int rank);
void forward_ffn(const SglangDepV1& dep, SglangDepGroupV1* group,
                 const std::array<FfnRank, dep_ranks>& ranks);

}
