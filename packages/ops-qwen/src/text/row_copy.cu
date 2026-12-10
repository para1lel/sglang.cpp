#include "sglang/text/row_copy.h"

#include <cuda_runtime.h>

#include <cstring>
#include <type_traits>

namespace sglang::decoder {
namespace {

constexpr unsigned int kThreads = 128;
constexpr std::size_t kBlk = kThreads * sizeof(uint4);

struct Rows {
    void* dst[row_copy_capacity];
};

struct Toks {
    std::int32_t id[row_copy_capacity];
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

__global__ void copy_paired_k(const RowCopyPair* src, const RowCopyPair* dst, std::size_t n,
                              bool first) {
    for (std::size_t i = threadIdx.x; i < n; i += blockDim.x) {
        if (first)
            static_cast<uint4*>(dst[blockIdx.x].first)[i] =
                static_cast<const uint4*>(src[blockIdx.x].first)[i];
        static_cast<uint4*>(dst[blockIdx.x].second)[i] =
            static_cast<const uint4*>(src[blockIdx.x].second)[i];
    }
}

template <typename Src>
cudaError_t launch_rows(const void* src, Src t, void* const* d, std::int32_t n, std::size_t b,
                        cudaStream_t s) {
    if (src == nullptr || d == nullptr || n < 1 || n > row_copy_capacity || b < kBlk ||
        (b % kBlk) != 0 || (b / kBlk) > 65535)
        return cudaErrorInvalidValue;
    Rows o{};
    std::memcpy(static_cast<void*>(o.dst), static_cast<const void*>(d),
                sizeof(void*) * static_cast<std::size_t>(n));
    row_k<<<dim3(n, b / kBlk), kThreads, 0, s>>>(static_cast<const uint4*>(src), t, o);
    return cudaGetLastError();
}

}

cudaError_t row_copy_gather(const void* w, std::int32_t v, const std::int32_t* t, void* const* d,
                            std::int32_t n, std::size_t b, cudaStream_t s) {
    if (t == nullptr || d == nullptr || n < 1 || n > row_copy_capacity)
        return cudaErrorInvalidValue;
    Toks k{};
    for (int i = 0; i < n; ++i) {
        if (t[i] < 0 || t[i] >= v || d[i] == nullptr)
            return cudaErrorInvalidValue;
        k.id[i] = t[i];
    }
    return launch_rows(w, k, d, n, b, s);
}

cudaError_t row_copy_gather_device(const void* w, const std::int32_t* t, void* const* d,
                                   std::int32_t n, std::size_t b, cudaStream_t s) {
    return t != nullptr ? launch_rows(w, t, d, n, b, s) : cudaErrorInvalidValue;
}

cudaError_t row_copy_scatter(const void* src, void* const* d, std::int32_t n, std::size_t b,
                             cudaStream_t s) {
    return launch_rows(src, 0, d, n, b, s);
}

cudaError_t row_copy_paired_device(const RowCopyPair* src, const RowCopyPair* dst, std::int32_t n,
                                   std::size_t b, bool first, cudaStream_t s) {
    if (src == nullptr || dst == nullptr || n < 1 || n > row_copy_capacity || b == 0 ||
        (b % sizeof(uint4)) != 0)
        return cudaErrorInvalidValue;
    copy_paired_k<<<n, kThreads, 0, s>>>(src, dst, b / sizeof(uint4), first);
    return cudaPeekAtLastError();
}

}
