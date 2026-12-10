#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace sglang::decoder {

inline constexpr int row_copy_capacity = 160;

struct RowCopyPair {
    void* first;
    void* second;
};

cudaError_t row_copy_gather(const void* w, std::int32_t v, const std::int32_t* t, void* const* d,
                            std::int32_t n, std::size_t b, cudaStream_t s);
cudaError_t row_copy_gather_device(const void* w, const std::int32_t* t, void* const* d,
                                   std::int32_t n, std::size_t b, cudaStream_t s);
cudaError_t row_copy_scatter(const void* src, void* const* d, std::int32_t n, std::size_t b,
                             cudaStream_t s);
cudaError_t row_copy_paired_device(const RowCopyPair* src, const RowCopyPair* dst, std::int32_t n,
                                   std::size_t b, bool first, cudaStream_t s);

}
