#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

namespace sglang::deepseek_v41::detail {

struct PagedLaunchShape {
    unsigned rows;
    unsigned pages;
    unsigned score_stride;
};

struct SelectLaunchShape {
    unsigned rows;
    unsigned width;
    unsigned stride;
    unsigned topk;
};

size_t aot_sparse_metadata_bytes(unsigned rows);
size_t aot_sparse_work_bytes(unsigned rows);
size_t aot_paged_schedule_bytes();

cudaError_t aot_paged(const uint8_t* q, const uint32_t* sq, const uint8_t* k, const float* weights,
                      const uint32_t* end, const uint32_t* pages, const uint32_t* lanes,
                      uint32_t* schedule, float* logits, PagedLaunchShape shape,
                      cudaStream_t stream);
cudaError_t aot_sparse_paged(const uint8_t* q, const uint32_t* sq, const uint8_t* k,
                             const __nv_bfloat16* weights, const uint32_t* end,
                             const uint32_t* pages, const uint32_t* lanes, const uint32_t* blocks,
                             __nv_bfloat16* logits, uint8_t* metadata, uint8_t* workspace,
                             PagedLaunchShape shape, cudaStream_t stream);
cudaError_t aot_deepselect_bf16(__nv_bfloat16* scores, int* ends, int* output,
                                SelectLaunchShape shape, cudaStream_t stream);
cudaError_t aot_deepselect_candidates(float* scores, int* ends, int* output,
                                      SelectLaunchShape shape, cudaStream_t stream);

}
