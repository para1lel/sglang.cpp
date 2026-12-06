#pragma once

#include "sglang/model_deepseek_v41/checkpoint.h"
#include "sglang/model_deepseek_v41/device.h"
#include "sglang/parallel/dep_api.h"

#include <array>
#include <memory>
#include <string_view>

namespace sglang::deepseek_v41 {

class Operators;

struct ExpertWeights {
    Matrix gate;
    Matrix up;
    Matrix down;
};

struct FfnWeights {
    Matrix router;
    const float* bias;
    const float* image_bias;
    DeviceBuffer routed;
    DeviceBuffer routed_maps;
    int local_experts;
    ExpertWeights shared;
    int top_k;
    const MegaMoeWeights* packed{};
};

class FfnStaging;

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
    DeviceBuffer expert_weights;
    DeviceBuffer gate;
    DeviceBuffer up;
    std::unique_ptr<FfnStaging> staging;
    DeviceBuffer activation;
    DeviceBuffer intermediate;
    DeviceBuffer expert_output;
};

struct FfnRank {
    const FfnWeights* weights;
    FfnWorkspace* workspace;
    int device;
    cudaStream_t stream;
    int rows;
    const void* input;
    void* output;
    const Operators* ops;
    const uint16_t* image_mask = nullptr;
    int output_capacity = 0;
};

struct FfnRoutes {
    int32_t* ids;
    float* weights;
};

void launch_ffn_gate(const FfnRank& rank, FfnRoutes routes);
void reserve_ffn_gate(const FfnRank& rank);

FfnWeights load_ffn(const RankWeights& weights, std::string_view layer_prefix, int rank,
                    const Operators* operators);
struct FfnWorkspaceCapacity {
    int device;
    int32_t rows;
};

void reserve_ffn_workspace(FfnWorkspace& ws, const FfnWeights& weights,
                           FfnWorkspaceCapacity capacity);
void forward_ffn(const SglangDepV1& dep, SglangDepGroupV1* group,
                 const std::array<FfnRank, dep_ranks>& ranks);

}
