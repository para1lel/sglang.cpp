#pragma once
#include "sglang/ops/text_types.h"
#include "sglang/text/text_cuda_primitives.cuh"
namespace sglang::fp8_projection {
constexpr int fp8_pack_bytes = sizeof(uint4);
constexpr int fp8_packed_warps = 8;
constexpr int fp8_groups_per_warp =
    (text_kernel::warp_width * fp8_pack_bytes) / text_fp8_group_size;
__device__ uint4 load_fp8_weight(const void* address);
}
