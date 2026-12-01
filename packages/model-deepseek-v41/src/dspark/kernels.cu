#include "sglang/model_deepseek_v41/detail/dspark/kernels.h"

#include "sglang/model_deepseek_v41/checkpoint.h"

#include <cuda_runtime.h>

namespace sglang::deepseek_v41 {
namespace {

constexpr int32_t threads = 256;

__global__ void context_inputs(const uint16_t* tap0, const uint16_t* tap1, const uint16_t* tap2,
                               uint16_t* context, int32_t* positions, int64_t* slots, int32_t lane,
                               int32_t first) {
    const auto row = static_cast<int32_t>(blockIdx.x);
    const int32_t position = first + row;
    if (threadIdx.x == 0) {
        positions[row] = position;
        slots[row] = (static_cast<int64_t>(lane) * draft_window) + (position % draft_window);
    }
    for (auto col = static_cast<int32_t>(threadIdx.x); col < hidden_width; col += threads) {
        const int32_t source = (row * hidden_width) + col;
        const int32_t destination = (row * 3 * hidden_width) + col;
        context[destination] = tap0[source];
        context[destination + hidden_width] = tap1[source];
        context[destination + (2 * hidden_width)] = tap2[source];
    }
}

}

cudaError_t draft_context_inputs(const void* tap0, const void* tap1, const void* tap2,
                                 void* context, int32_t* positions, int64_t* slots, int32_t lane,
                                 int32_t first, int32_t rows, cudaStream_t stream) {
    context_inputs<<<rows, threads, 0, stream>>>(
        static_cast<const uint16_t*>(tap0), static_cast<const uint16_t*>(tap1),
        static_cast<const uint16_t*>(tap2), static_cast<uint16_t*>(context), positions, slots, lane,
        first);
    return cudaGetLastError();
}
}
