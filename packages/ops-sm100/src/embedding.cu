#include "sglang/decoder_cuda.cuh"
#include "sglang/text/text_cuda_primitives.cuh"
#include "sglang/text_ops.h"

#include <algorithm>

#ifndef SGLANG_OPS_SM100_PAIRED_EMBEDDING
    #define SGLANG_OPS_SM100_PAIRED_EMBEDDING 0
#endif

namespace sglang {
namespace {

using text_kernel::block_threads;
using text_kernel::divide_up;

constexpr int columns_per_thread = SGLANG_OPS_SM100_PAIRED_EMBEDDING ? 2 : 1;

template <int Columns>
__device__ void copy_columns(const __nv_bfloat16* source, __nv_bfloat16* destination, int width) {
    const auto thread = (static_cast<std::size_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    const auto column = thread * Columns;
    const auto limit = static_cast<std::size_t>(width);
    if (column < limit) {
        destination[column] = source[column];
        if constexpr (Columns == 2) {
            if (column + 1 < limit) {
                destination[column + 1] = source[column + 1];
            }
        }
    }
}

template <int Columns>
__global__ void embedding_kernel(const __nv_bfloat16* row, int width, __nv_bfloat16* output) {
    copy_columns<Columns>(row, output, width);
}

struct EmbeddingTokens {
    int ids[text_embedding_max_rows];
};

template <int Columns>
__global__ void embedding_rows_kernel(const __nv_bfloat16* weight, int width,
                                      const __grid_constant__ EmbeddingTokens tokens,
                                      __nv_bfloat16* output) {
    const auto output_offset = static_cast<std::size_t>(blockIdx.y) * width;
    const auto input_offset = static_cast<std::size_t>(tokens.ids[blockIdx.y]) * width;
    copy_columns<Columns>(weight + input_offset, output + output_offset, width);
}

struct EmbeddingShape {
    int vocab_size;
    int width;
};

template <int Columns>
__global__ void decode_embedding_kernel(const __nv_bfloat16* weight, EmbeddingShape shape,
                                        const TextLogitCandidate* previous, __nv_bfloat16* output) {
    const int token = previous->token_id;
    const int row = token >= 0 && token < shape.vocab_size ? token : 0;
    const auto offset = static_cast<std::size_t>(row) * shape.width;
    copy_columns<Columns>(weight + offset, output, shape.width);
}

auto embedding_blocks(int width) {
    return divide_up(width, block_threads * columns_per_thread);
}

}

cudaError_t text_embedding(const __nv_bfloat16* weight, int vocabulary, int width, int token_id,
                           __nv_bfloat16* output, cudaStream_t stream) {
    if (weight == nullptr || output == nullptr || width <= 0 || token_id < 0 ||
        token_id >= vocabulary) {
        return cudaErrorInvalidValue;
    }
    const auto* row = weight + (static_cast<std::size_t>(token_id) * width);
    void* args[] = {static_cast<void*>(&row), &width, static_cast<void*>(&output)};
    return cudaLaunchKernel(embedding_kernel<columns_per_thread>, embedding_blocks(width),
                            block_threads, args, 0, stream);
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
    void* args[] = {static_cast<void*>(&weight), &width, &batch, static_cast<void*>(&output)};
    return cudaLaunchKernel(embedding_rows_kernel<columns_per_thread>,
                            dim3(embedding_blocks(width), count), block_threads, args, 0, stream);
}

cudaError_t decoder::decode_embedding(const __nv_bfloat16* weight, int vocabulary, int width,
                                      const TextLogitCandidate* previous, __nv_bfloat16* output,
                                      cudaStream_t stream) {
    EmbeddingShape shape{.vocab_size = vocabulary, .width = width};
    void* arguments[] = {
        static_cast<void*>(&weight),
        &shape,
        static_cast<void*>(&previous),
        static_cast<void*>(&output),
    };
    return cudaLaunchKernel(decode_embedding_kernel<columns_per_thread>, embedding_blocks(width),
                            block_threads, arguments, 0, stream);
}

}
