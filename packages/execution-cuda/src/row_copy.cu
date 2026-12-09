#include "sglang/execution/cuda_api.h"

#include <cuda_runtime.h>

#include <cstring>
#include <type_traits>

namespace sglang::execution {
namespace {
constexpr unsigned int kThreads = 128;
constexpr std::size_t kBlk = kThreads * sizeof(uint4);
struct Rows {
    void* dst[SGLANG_CUDA_ROW_CAPACITY];
};
struct Toks {
    int32_t id[SGLANG_CUDA_ROW_CAPACITY];
};
template <typename Src>
__global__ void row_k(const uint4* src, const __grid_constant__ Src t,
                      const __grid_constant__ Rows out) {
    const auto col = (blockIdx.y * blockDim.x) + threadIdx.x;
    std::size_t row = blockIdx.x;
    if constexpr (std::is_pointer_v<Src>)
        row = static_cast<std::size_t>(t[blockIdx.x]);
    else if constexpr (std::is_same_v<Src, Toks>)
        row = static_cast<std::size_t>(t.id[blockIdx.x]);
    static_cast<uint4*>(out.dst[blockIdx.x])[col] = src[((row * gridDim.y) * blockDim.x) + col];
}
__global__ void copy_paired_k(const SglangCudaRowPairV1* src, const SglangCudaRowPairV1* dst,
                              std::size_t n, bool first) {
    for (std::size_t i = threadIdx.x; i < n; i += blockDim.x) {
        if (first)
            static_cast<uint4*>(dst[blockIdx.x].first)[i] =
                static_cast<const uint4*>(src[blockIdx.x].first)[i];
        static_cast<uint4*>(dst[blockIdx.x].second)[i] =
            static_cast<const uint4*>(src[blockIdx.x].second)[i];
    }
}
template <typename Src>
int32_t launch_rows(const void* src, Src t, void* const* d, int32_t n, std::size_t b, void* s) {
    if (src == nullptr || d == nullptr || n < 1 || n > SGLANG_CUDA_ROW_CAPACITY || b < kBlk ||
        (b % kBlk) != 0 || (b / kBlk) > 65535)
        return cudaErrorInvalidValue;
    Rows o{};
    std::memcpy(static_cast<void*>(o.dst), static_cast<const void*>(d),
                sizeof(void*) * static_cast<std::size_t>(n));
    row_k<<<dim3(n, b / kBlk), kThreads, 0, static_cast<cudaStream_t>(s)>>>(
        static_cast<const uint4*>(src), t, o);
    return cudaGetLastError();
}
int32_t c_gather(const void* w, int32_t v, const int32_t* t, void* const* d, int32_t n,
                 std::size_t b, void* s) {
    if (t == nullptr || d == nullptr || n < 1 || n > SGLANG_CUDA_ROW_CAPACITY)
        return cudaErrorInvalidValue;
    Toks k{};
    for (int i = 0; i < n; ++i) {
        if (t[i] < 0 || t[i] >= v || d[i] == nullptr)
            return cudaErrorInvalidValue;
        k.id[i] = t[i];
    }
    return launch_rows(w, k, d, n, b, s);
}
int32_t c_gather_dev(const void* w, const int32_t* t, void* const* d, int32_t n, std::size_t b,
                     void* s) {
    return t != nullptr ? launch_rows(w, t, d, n, b, s) : cudaErrorInvalidValue;
}
int32_t c_scatter(const void* src, void* const* d, int32_t n, std::size_t b, void* s) {
    return launch_rows(src, 0, d, n, b, s);
}
int32_t c_paired(const SglangCudaRowPairV1* src, const SglangCudaRowPairV1* dst, int32_t n,
                 std::size_t b, int32_t first, void* s) {
    if (src == nullptr || dst == nullptr || n < 1 || n > SGLANG_CUDA_ROW_CAPACITY || b == 0 ||
        (b % sizeof(uint4)) != 0)
        return cudaErrorInvalidValue;
    copy_paired_k<<<n, kThreads, 0, static_cast<cudaStream_t>(s)>>>(src, dst, b / sizeof(uint4),
                                                                    first != 0);
    return cudaPeekAtLastError();
}
}
extern "C" const SglangCudaRowsV1 sglang_row_copy_api_v1{
    sizeof(SglangCudaRowsV1), c_gather, c_gather_dev, c_scatter, c_paired,
};
}
