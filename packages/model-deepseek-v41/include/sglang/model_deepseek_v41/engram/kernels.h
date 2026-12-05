#pragma once

#include "sglang/model_deepseek_v41/engram/hash.h"
#include "sglang/ops/deepseek_v41.h"

#include <cuda_runtime_api.h>

namespace sglang::deepseek_v41 {

struct alignas(8) EngramPackedRow {
    uint64_t values[engram_row_width / sizeof(uint64_t)];
    uint64_t scales;
};

struct EngramOffsets {
    int start[SGLANG_DEP_RANKS];
};

struct EngramRoutes {
    uint32_t* requests;
    uint32_t* rows;
    uint32_t* counts;
};

cudaError_t engram_pack_requests(const int32_t* history, const uint32_t* token_map,
                                 EngramHashLayout layout, int rows, int rank, EngramRoutes routes,
                                 cudaStream_t stream);
cudaError_t engram_pack_responses(const uint32_t* requests, Matrix shard, EngramPackedRow* results,
                                  int count, cudaStream_t stream);
cudaError_t engram_unpack(const uint32_t* routes, int stride, EngramOffsets offsets, Matrix shard,
                          const EngramPackedRow* result, void* output, int rows,
                          cudaStream_t stream);
cudaError_t engram_gate(void* residual, const void* projection, const Matrix& q_weight,
                        const Matrix& k_weight, const uint16_t* image_mask, int rows,
                        cudaStream_t stream);
}
