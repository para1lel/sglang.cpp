#include "sglang/decoder_cuda.cuh"
#include "sglang/text/text_cuda_primitives.cuh"
#include "sglang/text_ops.h"

#include <algorithm>

namespace sglang {
namespace {

using text_kernel::block_threads;
using text_kernel::divide_up;

__device__ void copy_columns(const __nv_bfloat16* source, __nv_bfloat16* destination, int width) {
    const auto column = (static_cast<std::size_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (column < static_cast<std::size_t>(width)) {
        destination[column] = source[column];
    }
}

__global__ void embedding_kernel(const __nv_bfloat16* row, int width, __nv_bfloat16* output) {
    copy_columns(row, output, width);
}

struct EmbeddingTokens {
    int ids[text_embedding_max_rows];
};

__global__ void embedding_rows_kernel(const __nv_bfloat16* weight, int width,
                                      const __grid_constant__ EmbeddingTokens tokens,
                                      __nv_bfloat16* output) {
    const auto output_offset = static_cast<std::size_t>(blockIdx.y) * width;
    const auto input_offset = static_cast<std::size_t>(tokens.ids[blockIdx.y]) * width;
    copy_columns(weight + input_offset, output + output_offset, width);
}

struct EmbeddingShape {
    int vocab_size;
    int width;
};

__global__ void decode_embedding_kernel(const __nv_bfloat16* weight, EmbeddingShape shape,
                                        const TextLogitCandidate* previous, __nv_bfloat16* output) {
    const int token = previous->token_id;
    const int row = token >= 0 && token < shape.vocab_size ? token : 0;
    const auto offset = static_cast<std::size_t>(row) * shape.width;
    copy_columns(weight + offset, output, shape.width);
}

}

cudaError_t text_embedding(const __nv_bfloat16* weight, int vocabulary, int width, int token_id,
                           __nv_bfloat16* output, cudaStream_t stream) {
    if (weight == nullptr || output == nullptr || width <= 0 || token_id < 0 ||
        token_id >= vocabulary) {
        return cudaErrorInvalidValue;
    }
    const auto* row = weight + (static_cast<std::size_t>(token_id) * width);
    embedding_kernel<<<divide_up(width, block_threads), block_threads, 0, stream>>>(row, width,
                                                                                    output);
    return cudaGetLastError();
}

cudaError_t text_embedding_rows(const __nv_bfloat16* weight, int vocabulary, int width,
                                const int* tokens, int count, __nv_bfloat16* output,
                                cudaStream_t stream) {
    if (weight == nullptr || tokens == nullptr || output == nullptr || vocabulary <= 0 ||
        width <= 0 || count <= 0 || count > text_embedding_max_rows) {
        return cudaErrorInvalidValue;
    }
    EmbeddingTokens batch{};
    std::copy_n(tokens, count, batch.ids);
    if (std::any_of(batch.ids, batch.ids + count,
                    [vocabulary](int token) { return token < 0 || token >= vocabulary; })) {
        return cudaErrorInvalidValue;
    }
    embedding_rows_kernel<<<dim3(divide_up(width, block_threads), count), block_threads, 0,
                            stream>>>(weight, width, batch, output);
    return cudaGetLastError();
}

cudaError_t decoder::decode_embedding(const __nv_bfloat16* weight, int vocabulary, int width,
                                      const TextLogitCandidate* previous, __nv_bfloat16* output,
                                      cudaStream_t stream) {
    if (weight == nullptr || previous == nullptr || output == nullptr || vocabulary <= 0 ||
        width <= 0) {
        return cudaErrorInvalidValue;
    }
    decode_embedding_kernel<<<divide_up(width, block_threads), block_threads, 0, stream>>>(
        weight, EmbeddingShape{vocabulary, width}, previous, output);
    return cudaGetLastError();
}

}
