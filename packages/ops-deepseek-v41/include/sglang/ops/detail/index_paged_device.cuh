#pragma once

#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace sglang::deepseek_v41::detail {

struct PagedScoreMaps {
    CUtensorMap q;
    CUtensorMap q_scales;
    CUtensorMap k;
    CUtensorMap k_scales;
    CUtensorMap weights;
};

struct PagedScoreLaunch {
    uint32_t rows;
    uint32_t stride;
    uint32_t subpages;
    const uint32_t* ends;
    float* scores;
    const uint32_t* page_ids;
    const uint32_t* starts;
    uint32_t* schedule;
    float weight_scale;
};

cudaError_t configure_paged_scores();
void compute_paged_scores(PagedScoreLaunch launch, const PagedScoreMaps& maps, cudaStream_t stream);

}
