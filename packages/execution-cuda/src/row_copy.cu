#include "sglang/execution_cuda/detail/row_copy.h"
#include <cuda_runtime.h>

#include <cstring>

namespace sglang::execution {
namespace {

constexpr unsigned int threads = 128;
constexpr std::size_t block_bytes = threads * sizeof(uint4);

struct Rows {
    void* destination[SGLANG_CUDA_ROW_CAPACITY];
};

struct Tokens {
    int32_t id[SGLANG_CUDA_ROW_CAPACITY];
};

__device__ int embedding_token(const Tokens& tokens, unsigned int row) {
    return tokens.id[row];
}

__device__ int embedding_token(const int32_t* tokens, unsigned int row) {
    return tokens[row];
}

template <typename TokenSource>
__global__ void gather_embeddings(const uint4* weight, const __grid_constant__ TokenSource tokens,
                                  const __grid_constant__ Rows output) {
    const auto row = blockIdx.x;
    const auto column = (blockIdx.y * blockDim.x) + threadIdx.x;
    const auto token = static_cast<std::size_t>(embedding_token(tokens, row));
    auto* destination = static_cast<uint4*>(output.destination[row]);
    destination[column] = weight[(token * gridDim.y * blockDim.x) + column];
}

__global__ void scatter_hidden(const uint4* source, const __grid_constant__ Rows output) {
    const auto row = blockIdx.x;
    const auto column = (blockIdx.y * blockDim.x) + threadIdx.x;
    auto* destination = static_cast<uint4*>(output.destination[row]);
    destination[column] = source[(std::size_t{row} * gridDim.y * blockDim.x) + column];
}

__device__ void copy_vectors(void* destination, std::size_t vectors, const void* source) {
    auto* target = static_cast<uint4*>(destination);
    const auto* input = static_cast<const uint4*>(source);
    for (std::size_t index = threadIdx.x; index < vectors; index += blockDim.x)
        target[index] = input[index];
}

__global__ void copy_paired(const SglangCudaRowPairV1* source,
                            const SglangCudaRowPairV1* destination, std::size_t vectors,
                            bool copy_first) {
    const auto row = blockIdx.x;
    if (copy_first)
        copy_vectors(destination[row].first, vectors, source[row].first);
    copy_vectors(destination[row].second, vectors, source[row].second);
}

bool valid_copy(const void* input, void* const* destinations, int32_t count, std::size_t bytes) {
    return input != nullptr && destinations != nullptr && count > 0 &&
           count <= SGLANG_CUDA_ROW_CAPACITY && bytes >= block_bytes && bytes % block_bytes == 0 &&
           bytes / block_bytes <= 65535;
}

Rows make_rows(void* const* destinations, int32_t count) {
    Rows output{};
    std::memcpy(static_cast<void*>(output.destination), static_cast<const void*>(destinations),
                sizeof(void*) * static_cast<std::size_t>(count));
    return output;
}

template <typename TokenSource>
int32_t gather_rows(const void* weights, TokenSource tokens, const Rows& output, int32_t count,
                    std::size_t bytes, void* stream) {
    const dim3 grid(static_cast<unsigned int>(count),
                    static_cast<unsigned int>(bytes / block_bytes));
    gather_embeddings<<<grid, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint4*>(weights), tokens, output);
    return cudaGetLastError();
}

int32_t gather(const void* weights, int32_t vocabulary, const int32_t* tokens,
               void* const* destinations, int32_t count, std::size_t bytes, void* stream) {
    if (tokens == nullptr || !valid_copy(weights, destinations, count, bytes))
        return cudaErrorInvalidValue;
    const auto output = make_rows(destinations, count);
    Tokens selected{};
    for (int row = 0; row < count; ++row) {
        if (tokens[row] < 0 || tokens[row] >= vocabulary || output.destination[row] == nullptr)
            return cudaErrorInvalidValue;
        selected.id[row] = tokens[row];
    }
    return gather_rows(weights, selected, output, count, bytes, stream);
}

int32_t gather_device(const void* weights, const int32_t* tokens, void* const* destinations,
                      int32_t count, std::size_t bytes, void* stream) {
    if (tokens == nullptr || !valid_copy(weights, destinations, count, bytes))
        return cudaErrorInvalidValue;
    return gather_rows(weights, tokens, make_rows(destinations, count), count, bytes, stream);
}

int32_t scatter(const void* source, void* const* destinations, int32_t count, std::size_t bytes,
                void* stream) {
    if (!valid_copy(source, destinations, count, bytes))
        return cudaErrorInvalidValue;
    const dim3 grid(static_cast<unsigned int>(count),
                    static_cast<unsigned int>(bytes / block_bytes));
    scatter_hidden<<<grid, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint4*>(source), make_rows(destinations, count));
    return cudaGetLastError();
}

int32_t copy_paired_device(const SglangCudaRowPairV1* source,
                           const SglangCudaRowPairV1* destination, int32_t count,
                           std::size_t row_bytes, int32_t copy_first, void* stream) {
    if (source == nullptr || destination == nullptr || count < 1 ||
        count > SGLANG_CUDA_ROW_CAPACITY || row_bytes == 0 || row_bytes % sizeof(uint4) != 0)
        return cudaErrorInvalidValue;
    copy_paired<<<count, threads, 0, static_cast<cudaStream_t>(stream)>>>(
        source, destination, row_bytes / sizeof(uint4), copy_first != 0);
    return cudaPeekAtLastError();
}

constexpr SglangCudaRowsV1 api{
    sizeof(SglangCudaRowsV1), gather, gather_device, scatter, copy_paired_device,
};

}

const SglangCudaRowsV1& row_copy_api() noexcept {
    return api;
}

}
