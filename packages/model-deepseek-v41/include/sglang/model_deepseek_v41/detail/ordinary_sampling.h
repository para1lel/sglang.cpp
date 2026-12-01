#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace sglang::deepseek_v41 {

inline constexpr int32_t ordinary_sample_host = -2;

struct OrdinarySample {
    double uniform;
    int32_t score_offset;
    bool greedy;
};

struct OrdinarySampling {
    const uint16_t* logits;
    const OrdinarySample* inputs;
    int32_t* tokens;
    void* tiles;
    float* weights;
};

size_t ordinary_sampling_tile_bytes(int32_t rows) noexcept;
cudaError_t sample_ordinary(const OrdinarySampling& batch, int32_t rows, cudaStream_t stream);

struct Request;
class Sampler;

int32_t finish_ordinary_sample(Sampler& sampler, Request& request, const OrdinarySample& sample,
                               int32_t token, std::span<const float> fallback_logits);

}
