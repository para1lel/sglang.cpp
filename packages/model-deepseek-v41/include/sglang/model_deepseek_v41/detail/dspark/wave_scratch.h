#pragma once

#include "sglang/model_deepseek_v41/device.h"

namespace sglang::deepseek_v41::detail {

struct WaveScratch {
    static constexpr int32_t query_rank = 1280;
    static constexpr int32_t heads = 64;

    void reserve(int32_t device, size_t requests);
    size_t device_bytes() const noexcept;

    DeviceBuffer draws;
    DeviceBuffer anchors;
    DeviceBuffer input_ids;
    DeviceBuffer positions;
    DeviceBuffer spans;
    DeviceBuffer head_order;
    DeviceBuffer proposals;
    DeviceBuffer input;
    DeviceBuffer output;
    DeviceBuffer residual;
    DeviceBuffer pre;
    DeviceBuffer mix;
    DeviceBuffer query_latent;
    DeviceBuffer query;
    DeviceBuffer attended;
    DeviceBuffer kv;
    DeviceBuffer packed;
    DeviceBuffer grouped_output;
    DeviceBuffer grouped_weight;
    DeviceBuffer probabilities;
};

}
