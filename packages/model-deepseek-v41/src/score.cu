#include "sglang/model_deepseek_v41/detail/score.h"

#include "sglang/model_deepseek_v41/checkpoint.h"

#include <cuda_runtime.h>

namespace sglang::deepseek_v41 {
namespace {

constexpr int block_threads = 256;
static_assert(vocabulary % 2 == 0);

__global__ void widen(const ushort2* input, float2* output, int pairs) {
    const auto index = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    if (index < pairs) {
        const auto bits = input[index];
        output[index] = make_float2(__uint_as_float(static_cast<uint32_t>(bits.x) << 16U),
                                    __uint_as_float(static_cast<uint32_t>(bits.y) << 16U));
    }
}

}

cudaError_t widen_target_scores(const void* input, float* output, int32_t rows,
                                cudaStream_t stream) {
    const int pairs = rows * (vocabulary / 2);
    const int blocks = (pairs + block_threads - 1) / block_threads;
    widen<<<blocks, block_threads, 0, stream>>>(static_cast<const ushort2*>(input),
                                                reinterpret_cast<float2*>(output), pairs);
    return cudaGetLastError();
}

}
